// Copyright 2026 Cisco Systems, Inc. and its affiliates
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

//! Tier 1 (S-H-7 to S-H-18): the unified in-process result store,
//! shared by every thread, scanner and handle of the process generation, keyed by content
//! (S-H-9).
//!
//! Every cross-scan cached entry kind (model replies, token counts, token encodings, cut
//! results, part transform results, and pattern-bank jobs) lives in this one [`Tier1`] store
//! under one `model_cache` budget (`max_bytes`, `max_entries`, `ttl_seconds`) and one
//! `clear_result_cache()`. Scan-local working memory (including per-scan pins of token
//! encodings and cuts) stays on [`crate::eval::ScanState`] and is dropped when its scan
//! returns.
//!
//! One `RwLock<Store>` holds two bounded tables (`kept` and `spare`) plus an active in-flight
//! map under one global byte and entry budget. Live reads update exact recency under the
//! store lock. A read that leaves the order unchanged can renew TTLs under a shared lock:
//! - Kept entries live `ttl` after their last read (S-H-10); refusals live 10 minutes from
//!   when their call finished (S-H-11).
//! - Spare entries (token encodings and cut plans) live 300 seconds from storing (S-H-8). When
//!   `max_entries >= 8`, Tier 1 reserves a bounded spare slice (`(max_entries / 8).min(4_096)`
//!   slots and 25% of `max_bytes`; at defaults, kept entries cap at 95,904 entries and 384 MiB
//!   for ordinary inserts, while a single kept entry larger than 75% of `max_bytes` may borrow
//!   up to `max_bytes`) so warm token-count traffic does not starve encodings and cut plans;
//!   spare entries may also expand into all unused capacity above that slice and evict before
//!   kept entries when kept grows (S-H-18).
//! - Oversized entries are rejected before evicting any resident entry.
//! - Compute-once slots publish completed values directly to concurrent waiters even when
//!   Tier 1 declines retention.

use std::any::Any;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use indexmap::IndexMap;

use super::cached_reply::RetainedReply;
use super::effect::Admission;
use super::flight::Flights;
use super::shared;
use crate::config::{ConfigurationError, ModelCacheConfig};
use crate::foundation::once::Claim;
use crate::foundation::process::PerProcess;
use crate::foundation::{arc_bytes, vec_bytes};
use crate::pattern::bank::{PatternPass, PatternResult};
use crate::services::call::CallKey;
use crate::services::shared::TierError;
use crate::services::value::Value;
use crate::tokens::Encoding;
use crate::transform::Applied;

/// A refusal's fixed lifetime (S-H-11).
pub const REFUSAL_LIFETIME: Duration = Duration::from_secs(600);

/// A spare entry's fixed lifetime: encodings with offsets and cut results (S-H-8, S-H-18).
pub const SPARE_LIFETIME: Duration = Duration::from_secs(300);

/// `model_cache`'s tier-1 settings (S-H-10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    /// `ttl_seconds`: a kept entry's life after its last read.
    pub ttl: Duration,
    /// `max_entries`.
    pub max_entries: u64,
    /// `max_bytes`.
    pub max_bytes: u64,
}

impl Default for Bounds {
    /// 12 hours, 100,000 entries, 512 MiB.
    fn default() -> Bounds {
        Self::from_model_cache(&ModelCacheConfig::default())
    }
}

impl Bounds {
    /// Tier 1 bounds from a configuration's `model_cache` block (S-H-10).
    #[must_use]
    pub fn from_model_cache(cache: &ModelCacheConfig) -> Bounds {
        Bounds {
            ttl: Duration::try_from_secs_f64(cache.ttl_seconds).unwrap_or(Duration::MAX),
            max_entries: cache.max_entries,
            max_bytes: cache.max_bytes,
        }
    }
}

/// An immutable result cache handle: its bounds are fixed
/// at construction and never reconfigured at run time. Each process generation builds its own
/// [`Tier1`] store and in-flight call table on first use, so a `Cache` inherited across
/// `fork()` starts empty in the child without touching any parent lock while keeping its
/// configured bounds (S-H-35, S-H-36).
pub struct Cache {
    bounds: Bounds,
    tier1: PerProcess<Arc<Tier1>>,
    calls: PerProcess<Arc<dyn Any + Send + Sync>>,
    frame_reads: PerProcess<Arc<Flights<CallKey, shared::FrameRead>>>,
    shared_factory: Option<SharedFactory>,
    shared: PerProcess<crate::foundation::once::Cell<shared::Tier>>,
}

type SharedFactory = Box<dyn Fn() -> Result<shared::Tier, TierError> + Send + Sync>;

impl Cache {
    /// A new immutable cache with fixed `bounds`.
    #[must_use]
    pub fn new(bounds: Bounds) -> Arc<Cache> {
        Arc::new(Self::with_bounds(bounds))
    }

    fn with_bounds(bounds: Bounds) -> Cache {
        Cache {
            bounds,
            tier1: PerProcess::new(),
            calls: PerProcess::new(),
            frame_reads: PerProcess::new(),
            shared_factory: None,
            shared: PerProcess::new(),
        }
    }

    /// A cache sized from `model_cache`, with its configured shared tier.
    ///
    /// # Errors
    ///
    /// A `DynamoDB` tier requires the engine to be built with the `aws` feature.
    pub fn from_model_cache(
        model_cache: &ModelCacheConfig,
    ) -> Result<Arc<Cache>, ConfigurationError> {
        let bounds = Bounds::from_model_cache(model_cache);
        let settings = match &model_cache.tier {
            Some(crate::config::Tier::DynamoDb(settings)) => settings,
            Some(crate::config::Tier::Registered { name, .. }) => {
                return Err(ConfigurationError::at(
                    format!("model_cache.{name}"),
                    "The host must build the registered result cache tier",
                ));
            }
            None => return Ok(Cache::new(bounds)),
        };
        #[cfg(feature = "aws")]
        {
            let settings = settings.clone();
            Ok(Self::with_shared_factory(bounds, move || {
                let runtime = super::root::root()
                    .runtime()
                    .map_err(|_| TierError::Transport)?;
                Ok(Arc::new(shared::dynamodb::DynamoDb::new(
                    settings.clone(),
                    runtime.handle().clone(),
                )))
            }))
        }
        #[cfg(not(feature = "aws"))]
        {
            let _ = settings;
            Err(ConfigurationError::at(
                "model_cache.dynamodb",
                "The DynamoDB result cache requires the Quarry aws feature",
            ))
        }
    }

    /// A cache whose host builds the shared store once in each process generation.
    #[must_use]
    pub fn with_shared_factory(
        bounds: Bounds,
        build: impl Fn() -> Result<shared::Tier, TierError> + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Cache {
            shared_factory: Some(Box::new(build)),
            ..Self::with_bounds(bounds)
        })
    }

    pub(crate) fn has_shared_tier(&self) -> bool {
        self.shared_factory.is_some()
    }

    pub(crate) fn shared(&self) -> Result<Option<shared::Tier>, TierError> {
        let Some(make) = self.shared_factory.as_ref() else {
            return Ok(None);
        };
        let tier = self.shared.get(crate::foundation::once::Cell::default);
        tier.get_or_try_init(None, || make().map(shared::measured))
            .map(|tier| Some(Arc::clone(tier)))
            .map_err(crate::foundation::once::Unfilled::failure)
    }

    /// The process's shared default cache (`Bounds::default()`).
    #[must_use]
    pub fn default_shared() -> Arc<Cache> {
        super::root::root().default_cache()
    }

    /// The fixed bounds this cache was constructed with.
    #[must_use]
    pub fn bounds(&self) -> Bounds {
        self.bounds
    }

    /// This process generation's Tier 1 store.
    #[must_use]
    pub fn tier1(&self) -> Arc<Tier1> {
        Arc::clone(self.tier1.get(|| Arc::new(Tier1::new(self.bounds))))
    }

    /// This process generation's in-flight call table, shared by every scan using this cache
    /// (S-H-19).
    #[must_use]
    pub(crate) fn calls<T: Clone + Send + Sync + 'static>(&self) -> Arc<Flights<CallKey, T>> {
        let calls = Arc::clone(self.calls.get(|| Flights::<CallKey, T>::new()));
        calls
            .downcast()
            .expect("one model settlement type per cache")
    }

    pub(crate) fn frame_reads(&self) -> Arc<Flights<CallKey, shared::FrameRead>> {
        Arc::clone(self.frame_reads.get(Flights::new))
    }

    /// Empties this cache's Tier 1 contents for the current process generation.
    pub fn clear(&self) {
        self.tier1().clear();
    }
}

/// Returns the default process Tier 1 store for standalone helpers outside a scan.
pub(crate) fn tier1() -> Arc<Tier1> {
    super::root::root().tier1()
}

/// Lifetime and admission policy for an entry stored in [`Tier1`] (S-H-10, S-H-11, S-H-18).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lifetime {
    /// Kept entry: lives `bounds.ttl` after its last live read (S-H-10).
    Kept,
    /// Spare entry with a fixed duration from storing (encodings and cuts, S-H-18): admitted
    /// into unused capacity (including the reserved spare slice) and evicted before kept
    /// entries.
    Spare(Duration),
}

impl Lifetime {
    fn fixed(self) -> Option<Duration> {
        match self {
            Lifetime::Kept => None,
            Lifetime::Spare(life) => Some(life),
        }
    }

    fn is_spare(self) -> bool {
        matches!(self, Lifetime::Spare(_))
    }
}

/// Content-addressed key for an entry in [`Tier1`], namespaced by entry kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tier1Key {
    /// Model call reply (version prefix + 32-byte digest, S-H-9).
    Call(CallKey),
    /// A result the current process rejected from its shared store.
    RejectedShared(CallKey),
    /// Counts of the texts of a stable host-wire block.
    WireCounts(CallKey),
    /// Token count, cover floor, special count, encoding, or cut result (`tokens::cache::Key`).
    Token([u8; 32]),
    /// Part transform result: `(transform_identity, part_sha256)`.
    Transform([u8; 32], [u8; 32]),
    /// Pattern-bank pass result: `(bank_fingerprint, text_sha256, pass)`.
    Pattern([u8; 32], [u8; 32], PatternPass),
}

/// Typed value stored in [`Tier1`].
#[derive(Clone)]
pub enum Tier1Value {
    /// Settled model call reply or refusal.
    Call(RetainedReply),
    /// A marker for a rejected shared result.
    RejectedShared,
    /// Exact or capped counts, in the order the whole block sent its texts.
    WireCounts(Arc<[usize]>),
    /// Token count or cover bound.
    TokenCount(usize),
    /// Token encoding with offsets (spare).
    TokenEncoding(Arc<Encoding>),
    /// Token IDs without offsets (spare).
    TokenIds(Arc<Vec<u32>>),
    /// Split plan or window cut result (spare).
    TokenCut(Arc<dyn Any + Send + Sync>),
    /// Part transform output.
    Transform(Arc<Applied>),
    /// Immutable pattern-bank pass result for a text.
    Pattern(PatternResult),
}

/// The fixed bytes an entry holds besides its value: key, timestamps and bookkeeping.
const ENTRY_BYTES: u64 = (size_of::<(Tier1Key, TableSlot)>()
    + 2 * size_of::<usize>() // Cached hash and index.
    + 1) as u64; // Hash table control byte.

/// A shared allocation may outlive the entry that first charged it. These owners only
/// contain Rust buffers, so releasing the last pin cannot run an application destructor.
#[derive(Clone)]
pub(crate) enum SharedAllocation {
    Encoding(Arc<Encoding>),
    Ids(Arc<Vec<u32>>),
    Scope(Arc<str>),
}

impl SharedAllocation {
    pub(crate) fn encoding(value: &Arc<Encoding>) -> Self {
        Self::Encoding(Arc::clone(value))
    }

    pub(crate) fn ids(value: &Arc<Vec<u32>>) -> Self {
        Self::Ids(Arc::clone(value))
    }

    fn address(&self) -> usize {
        match self {
            Self::Encoding(value) => Arc::as_ptr(value) as usize,
            Self::Ids(value) => Arc::as_ptr(value) as usize,
            Self::Scope(value) => Arc::as_ptr(value).cast::<()>() as usize,
        }
    }

    fn bytes(&self) -> u64 {
        let heap = match self {
            Self::Encoding(value) => {
                arc_bytes(value.as_ref()) + vec_bytes(&value.ids) + vec_bytes(&value.offsets)
            }
            Self::Ids(value) => arc_bytes(value.as_ref()) + vec_bytes(value),
            Self::Scope(value) => arc_bytes(value.as_ref()),
        };
        heap + SHARED_OWNER_BYTES
    }
}

impl PartialEq for SharedAllocation {
    fn eq(&self, other: &Self) -> bool {
        self.address() == other.address()
    }
}

/// The bytes a value holds: its texts and nested items.
fn value_bytes(value: &Value) -> u64 {
    use crate::services::value::Scalar;

    match value {
        Value::Text(text) => text.text.retained_bytes(),
        Value::Int(value) | Value::PlacedScalar(Scalar::Int(value), _) => value.heap_bytes() as u64,
        Value::List(items) => {
            arc_bytes(items.as_ref()) + items.iter().map(value_bytes).sum::<u64>()
        }
        Value::Json(json, _) => json.retained_bytes(),
        Value::Unreadable(reason) | Value::Item(reason, _) => arc_bytes(reason.as_ref()),
        Value::Span(span) => {
            arc_bytes(span.as_ref())
                + arc_bytes(span.field.as_ref())
                + if Arc::ptr_eq(&span.field, &span.end_field) {
                    0
                } else {
                    arc_bytes(span.end_field.as_ref())
                }
                + span.label.as_deref().map_or(0, arc_bytes)
        }
        Value::Refused(refusal) => {
            arc_bytes(refusal.as_ref()) + refusal.alias().map_or(0, arc_bytes)
        }
        _ => 0,
    }
}

fn retained_encoding(reply: &super::effect::Reply) -> Option<SharedAllocation> {
    let kept = reply.kept.as_ref()?;
    if let Some(encoding) = kept.value.downcast_ref::<Arc<Encoding>>() {
        Some(SharedAllocation::encoding(encoding))
    } else {
        kept.value
            .downcast_ref::<Arc<Vec<u32>>>()
            .map(SharedAllocation::ids)
    }
}

fn settled_bytes(settled: &RetainedReply) -> u64 {
    let reply = &settled.reply;
    let answer = match &reply.answer {
        Ok(value) => value_bytes(value),
        Err(fault) => {
            arc_bytes(fault.message.as_ref())
                + arc_bytes(fault.at.as_ref())
                + fault
                    .application
                    .as_deref()
                    .map_or(0, |error| size_of_val(error) as u64)
                + fault.model_calls.as_ref().map_or(0, |calls| {
                    arc_bytes(calls.as_ref())
                        + calls
                            .iter()
                            .map(|call| arc_bytes(call.alias.as_ref()))
                            .sum::<u64>()
                })
        }
    };
    let note = reply.note.as_ref().map_or(0, |note| {
        arc_bytes(note.as_ref()) + note.reason.as_deref().map_or(0, arc_bytes)
    });
    let completion = reply.completion.as_ref().map_or(0, |completion| {
        arc_bytes(completion.as_ref())
            + completion.shared_wire_bytes()
            + completion.cached().map_or(0, value_bytes)
    });
    settled
        .retained_bytes()
        .saturating_add(answer)
        .saturating_add(reply.usage.heap_bytes())
        .saturating_add(
            reply
                .kept
                .as_ref()
                .map_or(0, super::effect::Kept::retained_bytes),
        )
        .saturating_add(reply.cause.as_deref().map_or(0, arc_bytes))
        .saturating_add(note)
        .saturating_add(completion)
}

/// One stored result.
struct Entry {
    value: Tier1Value,
    expiry: Expiry,
    weight: EntryWeight,
}

impl Entry {
    #[cfg(test)]
    fn new(value: Tier1Value, expiry: Expiry, bytes: u64, shared: Vec<SharedAllocation>) -> Self {
        let weight = EntryWeight::new(&value, bytes, shared);
        Self {
            value,
            expiry,
            weight,
        }
    }

    fn own_bytes(&self) -> u64 {
        self.weight
            .owned
            .saturating_add(size_of_val(self.weight.shared.as_ref()) as u64)
    }
}

/// Prepared before taking the cache write lock, including for transforms and encodings.
struct EntryWeight {
    owned: u64,
    shared: Box<[SharedAllocation]>,
}

impl EntryWeight {
    fn new(value: &Tier1Value, bytes: u64, mut shared: Vec<SharedAllocation>) -> Self {
        let payload = match value {
            Tier1Value::TokenEncoding(value) => {
                shared.push(SharedAllocation::encoding(value));
                0
            }
            Tier1Value::TokenIds(value) => {
                shared.push(SharedAllocation::ids(value));
                0
            }
            Tier1Value::TokenCut(value) => arc_bytes(value.as_ref()),
            Tier1Value::WireCounts(values) => arc_bytes(values.as_ref()),
            Tier1Value::Pattern(result) => result.retained_bytes(),
            Tier1Value::Transform(result) => result.retained_bytes(),
            _ => 0,
        };
        Self {
            owned: ENTRY_BYTES.saturating_add(bytes).saturating_add(payload),
            shared: shared.into_boxed_slice(),
        }
    }
}

/// Unlinked bytes shared by concurrent writers. The wide path handles reported weights
/// near `u64::MAX` with a lock owned by this Tier 1, including after a fork.
enum PendingReclamation {
    Ordinary(AtomicU64),
    Wide(Mutex<u128>),
}

impl PendingReclamation {
    fn new(max_bytes: u64) -> Self {
        if max_bytes <= u64::MAX / 2 {
            Self::Ordinary(AtomicU64::new(0))
        } else {
            Self::Wide(Mutex::new(0))
        }
    }

    fn bytes(&self) -> u128 {
        match self {
            Self::Ordinary(bytes) => u128::from(bytes.load(Ordering::Acquire)),
            Self::Wide(bytes) => *bytes.lock().unwrap_or_else(PoisonError::into_inner),
        }
    }

    fn charge(&self, weight: u64) {
        match self {
            Self::Ordinary(bytes) => {
                bytes.fetch_add(weight, Ordering::Relaxed);
            }
            Self::Wide(bytes) => {
                *bytes.lock().unwrap_or_else(PoisonError::into_inner) += u128::from(weight);
            }
        }
    }

    fn release(&self, weight: u128) {
        match self {
            Self::Ordinary(bytes) => {
                let weight = u64::try_from(weight).expect("ordinary reclamation fits u64");
                bytes.fetch_sub(weight, Ordering::Release);
            }
            Self::Wide(bytes) => {
                *bytes.lock().unwrap_or_else(PoisonError::into_inner) -= weight;
            }
        }
    }
}

/// Bytes still owned by one writer after unlinking entries.
struct Reclamation<'a> {
    pending: &'a PendingReclamation,
    bytes: u128,
}

impl<'a> Reclamation<'a> {
    fn new(pending: &'a PendingReclamation) -> Self {
        Self { pending, bytes: 0 }
    }

    fn charge(&mut self, bytes: u64) {
        if bytes != 0 {
            self.pending.charge(bytes);
            self.bytes += u128::from(bytes);
        }
    }
}

impl Drop for Reclamation<'_> {
    fn drop(&mut self) {
        if self.bytes != 0 {
            self.pending.release(self.bytes);
        }
    }
}

struct RetiredShared<'a> {
    allocations: Box<[SharedAllocation]>,
    store: &'a RwLock<Store>,
    pending: &'a PendingReclamation,
}

impl Drop for RetiredShared<'_> {
    fn drop(&mut self) {
        let mut store = self.store.write().unwrap_or_else(PoisonError::into_inner);
        let bytes = self
            .allocations
            .iter()
            .map(|allocation| store.release_retired_allocation(allocation))
            .sum();
        // The pins prevent address reuse until the ledger is updated. They hold only
        // Rust token buffers and are dropped under the lock, before releasing the bytes.
        drop(std::mem::take(&mut self.allocations));
        if bytes != 0 {
            self.pending.release(bytes);
        }
    }
}

struct RetiredEntry<'a> {
    // Drop the reply outside the lock, before releasing the shared allocation's pin.
    _entry: Entry,
    _shared: Option<RetiredShared<'a>>,
}

struct DropBatch<'a> {
    // Drop values before releasing their budget, including on unwinding.
    discarded: Vec<Entry>,
    entries: Vec<RetiredEntry<'a>>,
    retired: Reclamation<'a>,
    store: Option<&'a RwLock<Store>>,
    candidates: Option<&'a HashMap<CallKey, Option<CallAdmission>>>,
    replay_fits: bool,
}

impl<'a> DropBatch<'a> {
    fn new(pending: &'a PendingReclamation, store: Option<&'a RwLock<Store>>) -> Self {
        Self {
            discarded: Vec::new(),
            entries: Vec::new(),
            retired: Reclamation::new(pending),
            store,
            candidates: None,
            replay_fits: false,
        }
    }

    fn for_tier(tier: &'a Tier1) -> Self {
        Self::new(&tier.pending_reclamation, Some(&tier.store))
    }

    fn retire(&mut self, key: Tier1Key, mut entry: Entry, released: u64) {
        // The replay owns a separate pin until after this batch drops. Removing its cache
        // reference cannot prolong the payload's lifetime or call its destructor.
        let pinned_by_replay = self.candidates.is_some_and(|candidates| {
            let (Tier1Key::Call(key), Tier1Value::Call(settled)) = (key, &entry.value) else {
                return false;
            };
            candidates
                .get(&key)
                .and_then(Option::as_ref)
                .is_some_and(|call| call.settled.same_reply(settled))
        });
        if !pinned_by_replay && !matches!(entry.value, Tier1Value::RejectedShared) {
            self.retired.charge(released);
        }
        let shared = self
            .store
            .filter(|_| !entry.weight.shared.is_empty())
            .map(|store| RetiredShared {
                allocations: std::mem::take(&mut entry.weight.shared),
                store,
                pending: self.retired.pending,
            });
        self.entries.push(RetiredEntry {
            _entry: entry,
            _shared: shared,
        });
    }

    // Rejected inputs were never cache-owned, but their destruction must also run unlocked.
    fn discard(&mut self, entry: Entry) {
        self.discarded.push(entry);
    }
}

enum Expiry {
    /// The last live read in nanoseconds from the store's origin.
    Sliding(AtomicU64),
    Fixed {
        since: Instant,
        ttl: Duration,
    },
}

#[derive(Clone, Copy)]
struct ReadTime {
    now: Instant,
    tick: u64,
    expired_through: Option<u64>,
}

fn nanos(elapsed: Duration) -> u64 {
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

impl Expiry {
    fn new(read: ReadTime, fixed: Option<(Instant, Duration)>) -> Self {
        match fixed {
            Some((since, ttl)) => Self::Fixed { since, ttl },
            None => Self::Sliding(AtomicU64::new(read.tick)),
        }
    }

    /// Renews a kept entry's life without moving back to an earlier read (S-H-10).
    fn renew(&self, read: ReadTime) {
        if let Self::Sliding(last_read) = self
            && last_read.load(Ordering::Relaxed) < read.tick
        {
            last_read.fetch_max(read.tick, Ordering::Relaxed);
        }
    }

    fn deadline(&self, origin: Instant, ttl: Duration) -> Option<Instant> {
        match self {
            Self::Sliding(last_read) => origin
                .checked_add(Duration::from_nanos(last_read.load(Ordering::Relaxed)))?
                .checked_add(ttl),
            Self::Fixed { since, ttl } => since.checked_add(*ttl),
        }
    }

    fn is_expired(&self, read: ReadTime) -> bool {
        match self {
            Self::Sliding(last_read) => read
                .expired_through
                .is_some_and(|cutoff| last_read.load(Ordering::Relaxed) <= cutoff),
            Self::Fixed { since, ttl } => read.now.saturating_duration_since(*since) >= *ttl,
        }
    }
}

/// Maximum number of oldest kept entries probed for expiry before rejecting a spare admission.
const EXPIRED_RECLAIM_PROBE: usize = 64;

struct TableSlot {
    entry: Entry,
    prev: usize,
    next: usize,
}

/// A dense slot ring ordered from least to most recently read. The map stores each key
/// once, and swapping its last slot into a gap only changes that slot's two links.
struct LruTable {
    slots: IndexMap<Tier1Key, TableSlot>,
    // IndexMap's reported capacity can fall as tombstones accumulate. Keep the
    // previous capacity until shrinking so reclaimed indices do not hide old slots.
    reserved_slots: usize,
    oldest: Option<usize>,
    weight: u64,
    sweep: usize,
    sweep_at: Option<Instant>,
    next_expiry: Option<Instant>,
}

impl LruTable {
    fn new() -> Self {
        Self {
            slots: IndexMap::new(),
            reserved_slots: 0,
            oldest: None,
            weight: 0,
            sweep: 0,
            sweep_at: None,
            next_expiry: None,
        }
    }

    fn len(&self) -> usize {
        self.slots.len()
    }

    fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    fn touch(&mut self, idx: usize, read: ReadTime) {
        let slot = self.slot_at(idx);
        slot.entry.expiry.renew(read);
        if Some(slot.next) != self.oldest {
            self.unlink(idx);
            self.link_newest(idx);
        }
    }

    fn peek(&self, key: &Tier1Key) -> Option<&Entry> {
        self.slots.get(key).map(|slot| &slot.entry)
    }

    fn newest(&self) -> Option<usize> {
        self.oldest.map(|oldest| self.slot_at(oldest).prev)
    }

    fn slot_at(&self, idx: usize) -> &TableSlot {
        self.slots.get_index(idx).expect("ring slot exists").1
    }

    fn slot_mut(&mut self, idx: usize) -> &mut TableSlot {
        self.slots.get_index_mut(idx).expect("ring slot exists").1
    }

    /// Proves that reading the entire batch leaves this ring in the same order.
    fn read_suffix<T>(
        &self,
        keys: impl DoubleEndedIterator<Item = Tier1Key> + ExactSizeIterator,
        read: ReadTime,
        project: &impl Fn(&Tier1Value) -> Option<T>,
        output: &mut Vec<Option<T>>,
    ) -> bool {
        if keys.len() > self.len() {
            return false;
        }
        let Some(newest) = self.newest() else {
            return false;
        };
        let mut idx = newest;
        for key in keys.rev() {
            let (stored, slot) = self.slots.get_index(idx).expect("ring slot exists");
            if *stored != key || slot.entry.expiry.is_expired(read) {
                output.clear();
                return false;
            }
            output.push(project(&slot.entry.value));
            idx = slot.prev;
        }
        // A failed proof must leave every TTL unchanged.
        idx = newest;
        for _ in 0..output.len() {
            let slot = self.slot_at(idx);
            slot.entry.expiry.renew(read);
            idx = slot.prev;
        }
        output.reverse();
        true
    }

    fn link_newest(&mut self, idx: usize) {
        if let Some(oldest) = self.oldest {
            let tail = self.slot_at(oldest).prev;
            let slot = self.slot_mut(idx);
            slot.prev = tail;
            slot.next = oldest;
            self.slot_mut(tail).next = idx;
            self.slot_mut(oldest).prev = idx;
        } else {
            let slot = self.slot_mut(idx);
            slot.prev = idx;
            slot.next = idx;
            self.oldest = Some(idx);
        }
    }

    fn unlink(&mut self, idx: usize) {
        let slot = self.slot_at(idx);
        let (prev, next) = (slot.prev, slot.next);
        if prev == idx {
            self.oldest = None;
            return;
        }
        self.slot_mut(prev).next = next;
        self.slot_mut(next).prev = prev;
        if self.oldest == Some(idx) {
            self.oldest = Some(next);
        }
    }

    fn remove(
        &mut self,
        idx: usize,
        origin: Instant,
        ttl: Duration,
        refilling: bool,
    ) -> (Tier1Key, Entry) {
        self.unlink(idx);
        let last = self.len() - 1;
        let (key, slot) = self.slots.swap_remove_index(idx).expect("slot exists");
        if idx != last {
            let moved = self.slot_mut(idx);
            if moved.prev == last {
                moved.prev = idx;
                moved.next = idx;
            } else {
                let (prev, next) = (moved.prev, moved.next);
                self.slot_mut(prev).next = idx;
                self.slot_mut(next).prev = idx;
            }
            if self.oldest == Some(last) {
                self.oldest = Some(idx);
            }
        }
        // The last slot may have moved behind the sweep cursor. Use its actual
        // deadline so a swap of live entries does not keep the sweep running.
        if idx < self.sweep
            && self.sweep <= last
            && let Some(at) = self.slot_at(idx).entry.expiry.deadline(origin, ttl)
        {
            self.next_expiry = Some(self.next_expiry.map_or(at, |next| next.min(at)));
        }
        if self.is_empty() {
            self.sweep = 0;
            self.sweep_at = None;
            self.next_expiry = None;
        }
        if self.reserved_slots > self.len().saturating_mul(4).max(16)
            || (self.is_empty() && !refilling)
        {
            self.shrink_to_fit();
        }
        self.weight -= slot.entry.own_bytes();
        (key, slot.entry)
    }

    fn insert(&mut self, key: Tier1Key, entry: Entry, read: ReadTime, ttl: Duration) {
        let deadline = match entry.expiry {
            Expiry::Sliding(_) => read.now.checked_add(ttl),
            Expiry::Fixed { since, ttl } => since.checked_add(ttl),
        };
        self.note_expiry(deadline);
        self.weight += entry.own_bytes();
        let idx = self.len();
        let (_, previous) = self.slots.insert_full(
            key,
            TableSlot {
                entry,
                prev: idx,
                next: idx,
            },
        );
        debug_assert!(previous.is_none(), "the store removes a replacement first");
        self.reserved_slots = self.reserved_slots.max(self.slots.capacity());
        self.link_newest(idx);
    }

    fn note_expiry(&mut self, expires: Option<Instant>) {
        if let Some(expires) = expires {
            self.sweep_at = Some(self.sweep_at.map_or(expires, |at| at.min(expires)));
            self.next_expiry = Some(self.next_expiry.map_or(expires, |at| at.min(expires)));
        }
    }

    fn shrink_to_fit(&mut self) {
        self.slots.shrink_to_fit();
        self.reserved_slots = self.slots.capacity();
    }

    fn unused_slot_bytes(&self) -> u64 {
        (self.reserved_slots.saturating_sub(self.len()) as u64).saturating_mul(ENTRY_BYTES)
    }
}

/// One in-flight compute-once fill, publishing its completed value to all waiters even when
/// Tier 1 declines retention.
struct InFlight {
    state: Mutex<InFlightState>,
}

struct InFlightState {
    done: bool,
    value: Option<Tier1Value>,
    waiters: Vec<Thread>,
}

impl InFlight {
    fn new() -> Arc<InFlight> {
        Arc::new(InFlight {
            state: Mutex::new(InFlightState {
                done: false,
                value: None,
                waiters: Vec::new(),
            }),
        })
    }

    fn finish(&self, value: Option<Tier1Value>) {
        let waiters = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if state.done {
                return;
            }
            state.value = value;
            state.done = true;
            std::mem::take(&mut state.waiters)
        };
        for waiter in waiters {
            waiter.unpark();
        }
    }

    /// Waits for this fill until `deadline` (`None` waits indefinitely).
    fn wait(&self, deadline: Option<Instant>) -> WaitResult {
        loop {
            let remaining = {
                let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                if state.done {
                    return match &state.value {
                        Some(value) => WaitResult::Value(value.clone()),
                        None => WaitResult::Abandoned,
                    };
                }
                let remaining = match deadline {
                    Some(until) => {
                        let now = Instant::now();
                        if now >= until {
                            return WaitResult::TimedOut;
                        }
                        Some(until - now)
                    }
                    None => None,
                };
                let me = thread::current();
                if !state.waiters.iter().any(|w| w.id() == me.id()) {
                    state.waiters.push(me);
                }
                remaining
            };
            match remaining {
                Some(duration) => thread::park_timeout(duration),
                None => thread::park(),
            }
        }
    }
}

enum WaitResult {
    Value(Tier1Value),
    Abandoned,
    TimedOut,
}

/// Maximum number of entry slots reserved for spare entries when `max_entries >= 8`.
const MAX_SPARE_RESERVED_ENTRIES: usize = 4_096;

/// The unified Tier 1 store: kept table, spare table, and in-flight compute-once fills under
/// one global byte and entry budget.
// The shared owner registry retains one address, one pair of owner counts, and a
// control byte per tracked allocation. Its charge travels with the allocation.
const SHARED_OWNER_BYTES: u64 = (size_of::<(usize, AllocationOwners)>() + 1) as u64;

#[derive(Default)]
struct AllocationOwners {
    kept: usize,
    spare: usize,
    retired: usize,
}

impl AllocationOwners {
    fn resident(&self) -> bool {
        self.kept != 0 || self.spare != 0
    }
}

struct Store {
    allocations: HashMap<usize, AllocationOwners>,
    kept_shared: u64,
    spare_shared: u64,
    kept: LruTable,
    spare: LruTable,
    inflight: HashMap<Tier1Key, Arc<InFlight>>,
    max_bytes: u64,
    max_entries: usize,
    ttl: Duration,
    origin: Instant,
}

impl Store {
    fn new(bounds: Bounds) -> Store {
        let max_entries = usize::try_from(bounds.max_entries).unwrap_or(usize::MAX);
        Store {
            allocations: HashMap::new(),
            kept_shared: 0,
            spare_shared: 0,
            kept: LruTable::new(),
            spare: LruTable::new(),
            inflight: HashMap::new(),
            max_bytes: bounds.max_bytes,
            max_entries,
            ttl: bounds.ttl,
            origin: Instant::now(),
        }
    }

    fn read_time(&self, now: Instant) -> ReadTime {
        let elapsed = now.saturating_duration_since(self.origin);
        ReadTime {
            now,
            tick: nanos(elapsed),
            expired_through: elapsed.checked_sub(self.ttl).map(nanos),
        }
    }

    fn spare_min_entries(&self) -> usize {
        if self.max_entries >= 8 {
            (self.max_entries / 8).min(MAX_SPARE_RESERVED_ENTRIES)
        } else {
            0
        }
    }

    fn kept_max_entries(&self) -> usize {
        self.max_entries.saturating_sub(self.spare_min_entries())
    }

    fn kept_soft_bytes(&self) -> u64 {
        if self.max_entries >= 8 {
            self.max_bytes.saturating_sub(self.max_bytes / 4)
        } else {
            self.max_bytes
        }
    }

    fn peek(&self, key: &Tier1Key) -> Option<&Entry> {
        self.kept.peek(key).or_else(|| self.spare.peek(key))
    }

    fn newest_entry(&self, key: &Tier1Key) -> Option<&Entry> {
        [&self.kept, &self.spare].into_iter().find_map(|table| {
            let (stored, slot) = table.slots.get_index(table.newest()?)?;
            (stored == key).then_some(&slot.entry)
        })
    }

    fn read_newest(&self, key: &Tier1Key, read: ReadTime) -> Option<Tier1Value> {
        let entry = self.newest_entry(key)?;
        if entry.expiry.is_expired(read) {
            return None;
        }
        entry.expiry.renew(read);
        Some(entry.value.clone())
    }

    fn table(&self, spare: bool) -> &LruTable {
        if spare { &self.spare } else { &self.kept }
    }

    fn table_mut(&mut self, spare: bool) -> &mut LruTable {
        if spare {
            &mut self.spare
        } else {
            &mut self.kept
        }
    }

    fn read<T>(
        &mut self,
        key: &Tier1Key,
        read: ReadTime,
        project: impl FnOnce(&Tier1Value) -> Option<T>,
        dropped: &mut DropBatch<'_>,
    ) -> Option<T> {
        let (spare, idx) = if let Some(idx) = self.kept.slots.get_index_of(key) {
            (false, idx)
        } else {
            (true, self.spare.slots.get_index_of(key)?)
        };
        let entry = &self.table(spare).slot_at(idx).entry;
        if entry.expiry.is_expired(read) {
            self.remove_idx(spare, idx, false, dropped);
            return None;
        }
        let value = project(&entry.value)?;
        self.table_mut(spare).touch(idx, read);
        Some(value)
    }

    fn remove_if(
        &mut self,
        key: &Tier1Key,
        predicate: impl Fn(&Entry) -> bool,
        refill_spare: Option<bool>,
        dropped: &mut DropBatch<'_>,
    ) {
        for spare in [false, true] {
            if let Some((idx, _, slot)) = self.table(spare).slots.get_full(key)
                && predicate(&slot.entry)
            {
                self.remove_idx(spare, idx, refill_spare == Some(spare), dropped);
            }
        }
    }

    fn track(&mut self, entry: &Entry, spare: bool, pending: &PendingReclamation) {
        for allocation in &*entry.weight.shared {
            let address = allocation.address();
            let bytes = allocation.bytes();
            let owners = self.allocations.entry(address).or_default();
            if !owners.resident() && owners.retired != 0 {
                pending.release(u128::from(bytes));
            }
            if spare {
                if !owners.resident() {
                    self.spare_shared += bytes;
                }
                owners.spare += 1;
            } else {
                if owners.kept == 0 {
                    self.kept_shared += bytes;
                    if owners.spare != 0 {
                        self.spare_shared -= bytes;
                    }
                }
                owners.kept += 1;
            }
        }
    }

    fn remove_idx(
        &mut self,
        spare: bool,
        idx: usize,
        refilling: bool,
        dropped: &mut DropBatch<'_>,
    ) {
        let (origin, ttl) = (self.origin, self.ttl);
        let (key, entry) = self.table_mut(spare).remove(idx, origin, ttl, refilling);
        self.retire_entry(spare, key, entry, dropped);
    }

    fn retire_entry(
        &mut self,
        spare: bool,
        key: Tier1Key,
        entry: Entry,
        dropped: &mut DropBatch<'_>,
    ) {
        let mut released = entry.own_bytes();
        for allocation in &*entry.weight.shared {
            let address = allocation.address();
            let bytes = allocation.bytes();
            let owners = self
                .allocations
                .get_mut(&address)
                .expect("tracked allocation");
            if dropped.store.is_some() {
                owners.retired += 1;
            }
            if spare {
                owners.spare -= 1;
                if !owners.resident() {
                    self.spare_shared -= bytes;
                }
            } else {
                owners.kept -= 1;
                if owners.kept == 0 {
                    self.kept_shared -= bytes;
                    if owners.spare != 0 {
                        self.spare_shared += bytes;
                    }
                }
            }
            if !owners.resident() {
                if owners.retired == 0 {
                    self.allocations.remove(&address);
                    released += bytes;
                } else {
                    dropped.retired.pending.charge(bytes);
                }
            }
        }
        self.compact_allocations();
        if let Tier1Value::Call(settled) = &entry.value {
            settled.retire();
        }
        dropped.retire(key, entry, released);
    }

    fn release_retired_allocation(&mut self, allocation: &SharedAllocation) -> u128 {
        let address = allocation.address();
        let owners = self
            .allocations
            .get_mut(&address)
            .expect("tracked retired allocation");
        owners.retired -= 1;
        if owners.resident() || owners.retired != 0 {
            return 0;
        }
        self.allocations.remove(&address);
        self.compact_allocations();
        u128::from(allocation.bytes())
    }

    fn compact_allocations(&mut self) {
        if self.allocations.capacity() > self.allocations.len().saturating_mul(4).max(16)
            || self.allocations.is_empty()
        {
            self.allocations.shrink_to_fit();
        }
    }

    fn kept_bytes(&self) -> u64 {
        self.kept.weight.saturating_add(self.kept_shared)
    }

    fn spare_bytes(&self) -> u64 {
        self.spare.weight.saturating_add(self.spare_shared)
    }

    fn entry_bytes(&self) -> u64 {
        self.kept_bytes() + self.spare_bytes()
    }

    fn unused_slot_bytes(&self) -> u64 {
        self.kept.unused_slot_bytes() + self.spare.unused_slot_bytes()
    }

    fn resident_bytes(&self) -> u64 {
        self.entry_bytes().saturating_add(self.unused_slot_bytes())
    }

    fn compact_if_over_budget(&mut self) {
        if self.unused_slot_bytes() > self.max_bytes - self.entry_bytes() {
            // Prefer giving up allocation headroom before spending bytes on eviction.
            self.kept.shrink_to_fit();
            self.spare.shrink_to_fit();
        }
    }

    fn trim(
        &mut self,
        spare: bool,
        bytes: u64,
        entries: usize,
        refilling: bool,
        dropped: &mut DropBatch<'_>,
    ) {
        while self.table(spare).len() > entries
            || (if spare {
                self.spare_bytes()
            } else {
                self.kept_bytes()
            }) > bytes
        {
            let Some(oldest) = self.table(spare).oldest else {
                break;
            };
            self.remove_idx(spare, oldest, refilling, dropped);
        }
    }

    fn sweep_expired(&mut self, spare: bool, read: ReadTime, dropped: &mut DropBatch<'_>) {
        const SWEEP_LIMIT: usize = 8;
        let (origin, ttl) = (self.origin, self.ttl);
        for _ in 0..SWEEP_LIMIT {
            let table = self.table_mut(spare);
            if table.sweep_at.is_none_or(|at| at > read.now) {
                break;
            }
            if table.sweep >= table.len() {
                table.sweep = 0;
                table.sweep_at = table.next_expiry.take();
                break;
            }
            let idx = table.sweep;
            let expiry = &table.slot_at(idx).entry.expiry;
            if expiry.is_expired(read) {
                self.remove_idx(spare, idx, false, dropped);
            } else {
                let deadline = expiry.deadline(origin, ttl);
                if let Some(at) = deadline {
                    table.next_expiry = Some(table.next_expiry.map_or(at, |next| at.min(next)));
                }
                table.sweep += 1;
            }
        }
    }

    fn reclamation_headroom(&self, dropped: &DropBatch<'_>) -> u128 {
        // Keep the resident limit and one bounded overlap for eviction and clear.
        (2 * u128::from(self.max_bytes))
            .saturating_sub(u128::from(self.resident_bytes()))
            .saturating_sub(dropped.retired.pending.bytes())
    }

    /// Bytes the reply would add to the store, or to the spare budget when kept owners
    /// already cover some of its shared allocations.
    fn additional_bytes(&self, entry: &Entry, spare: bool) -> u64 {
        entry
            .weight
            .shared
            .iter()
            .filter(|allocation| {
                self.allocations
                    .get(&allocation.address())
                    .is_none_or(|owners| {
                        owners.kept == 0 && (spare || (owners.spare == 0 && owners.retired == 0))
                    })
            })
            .fold(entry.own_bytes(), |total, item| {
                total.saturating_add(item.bytes())
            })
    }

    fn spare_has_room(&self, entry: &Entry, standalone: u64) -> bool {
        let available = self.max_bytes - self.kept_bytes();
        self.kept.len() < self.max_entries
            && (standalone <= available || self.additional_bytes(entry, true) <= available)
    }

    fn reclaim_for_spare(
        &mut self,
        key: &Tier1Key,
        entry: &Entry,
        standalone: u64,
        read: ReadTime,
        dropped: &mut DropBatch<'_>,
    ) -> bool {
        if self
            .kept
            .peek(key)
            .is_some_and(|item| !item.expiry.is_expired(read))
        {
            return false;
        }
        self.remove_if(key, |item| item.expiry.is_expired(read), None, dropped);
        if self.spare_has_room(entry, standalone) {
            return true;
        }
        // A long-lived fixed entry can precede expired entries in the LRU ring.
        // Search a bounded prefix before rejecting a spare fill.
        let Some(mut idx) = self.kept.oldest else {
            return false;
        };
        for _ in 0..self.kept.len().min(EXPIRED_RECLAIM_PROBE) {
            let slot = self.kept.slot_at(idx);
            let following = slot.next;
            if slot.entry.expiry.is_expired(read) {
                let last = self.kept.len() - 1;
                self.remove_idx(false, idx, false, dropped);
                if self.spare_has_room(entry, standalone) {
                    return true;
                }
                idx = if following == last { idx } else { following };
            } else {
                idx = following;
            }
        }
        false
    }

    fn insert(
        &mut self,
        key: Tier1Key,
        entry: Entry,
        spare: bool,
        read: ReadTime,
        dropped: &mut DropBatch<'_>,
    ) -> bool {
        if self.kept.sweep_at.is_some_and(|at| at <= read.now) {
            self.sweep_expired(false, read, dropped);
        }
        if self.spare.sweep_at.is_some_and(|at| at <= read.now) {
            self.sweep_expired(true, read, dropped);
        }
        let standalone = entry
            .weight
            .shared
            .iter()
            .fold(entry.own_bytes(), |total, item| {
                total.saturating_add(item.bytes())
            });
        if self.max_entries == 0 || standalone > self.max_bytes {
            dropped.discard(entry);
            return false;
        }
        if !dropped.replay_fits && !matches!(entry.value, Tier1Value::RejectedShared) {
            let headroom = self.reclamation_headroom(dropped);
            if u128::from(standalone) > headroom
                && u128::from(self.additional_bytes(&entry, false)) > headroom
            {
                dropped.discard(entry);
                return false;
            }
        }

        if spare && !self.reclaim_for_spare(&key, &entry, standalone, read, dropped) {
            dropped.discard(entry);
            return false;
        }

        // Reserve the incoming shared owners before unlinking victims that might own
        // the same allocation. Those victims do not release the shared bytes.
        self.track(&entry, spare, dropped.retired.pending);
        self.remove_if(&key, |_| true, Some(spare), dropped);
        let ttl = self.ttl;
        let own = entry.own_bytes();
        if spare {
            self.trim(
                true,
                self.max_bytes.saturating_sub(self.kept_bytes() + own),
                self.max_entries - self.kept.len() - 1,
                true,
                dropped,
            );
            self.spare.insert(key, entry, read, ttl);
        } else {
            let soft = self.kept_soft_bytes();
            let max = if standalone <= soft {
                soft
            } else {
                self.max_bytes
            };
            self.trim(false, max - own, self.kept_max_entries() - 1, true, dropped);
            self.kept.insert(key, entry, read, ttl);
            self.trim(
                true,
                self.max_bytes - self.kept_bytes(),
                self.max_entries - self.kept.len(),
                false,
                dropped,
            );
        }
        self.compact_if_over_budget();
        true
    }

    fn len(&self) -> usize {
        self.kept.len() + self.spare.len()
    }

    fn is_empty(&self) -> bool {
        self.kept.is_empty() && self.spare.is_empty()
    }
}

/// Handle to another thread's active compute-once fill, returned by [`Slot::Busy`].
///
/// Waiting on it receives the peer's published value even when Tier 1 declines retention.
pub struct Waiter(Arc<InFlight>);

impl Waiter {
    pub(crate) fn wait_watching(
        &self,
        watch: &crate::services::stop::StopView,
    ) -> Result<Option<Tier1Value>, crate::foundation::fault::Fault> {
        loop {
            if let Some(stop) = watch.stopped() {
                return Err(stop);
            }
            let poll = Instant::now() + Duration::from_millis(10);
            let deadline = watch.deadline().map_or(poll, |deadline| deadline.min(poll));
            match self.0.wait(Some(deadline)) {
                WaitResult::Value(value) => return watch.stopped().map_or(Ok(Some(value)), Err),
                WaitResult::Abandoned => return Ok(None),
                WaitResult::TimedOut => {}
            }
        }
    }

    /// Blocks until the peer publishes a value or abandons the fill.
    #[must_use]
    pub fn wait(&self) -> Option<Tier1Value> {
        match self.0.wait(None) {
            WaitResult::Value(value) => Some(value),
            WaitResult::Abandoned | WaitResult::TimedOut => None,
        }
    }
}

/// Result of probing a compute-once slot in [`Tier1`].
pub enum Slot<'a> {
    /// Its live cached value (renewed when kept), or a value published by a concurrent peer.
    Found(Tier1Value),
    /// This thread holds the key's fill slot and should store its value (or drop to hand off).
    Fill(Filling<'a>),
    /// Another thread fills the key and the caller asked not to wait (or timed out); holds a
    /// waiter on that peer's flight.
    Busy(Waiter),
}

/// A key this thread fills in [`Tier1`]: storing its value retains it when capacity allows and
/// always publishes it to waiting peers; dropped unfilled, it wakes waiters to try again. Counts
/// as one compute-once [`Claim`] while held.
pub struct Filling<'a> {
    tier1: &'a Tier1,
    key: Tier1Key,
    inflight: Arc<InFlight>,
    lifetime: Lifetime,
    finished: bool,
    _claim: Claim,
}

impl Filling<'_> {
    /// Publishes `value` to waiting peers and retains it in [`Tier1`] under its lifetime policy
    /// and byte/entry bounds. `size_bytes` adds the allocations that only an opaque value's
    /// producer can measure.
    pub fn store(self, value: Tier1Value, size_bytes: u64) {
        self.store_shared(value, size_bytes, Vec::new());
    }

    pub(crate) fn store_shared(
        mut self,
        value: Tier1Value,
        size_bytes: u64,
        shared: Vec<SharedAllocation>,
    ) {
        let weight = EntryWeight::new(&value, size_bytes, shared);
        self.finished = true;
        let now = Instant::now();
        let mut dropped = DropBatch::for_tier(self.tier1);
        {
            let mut store = self
                .tier1
                .store
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            let read = store.read_time(now);
            let entry = Entry {
                value: value.clone(),
                expiry: Expiry::new(read, self.lifetime.fixed().map(|ttl| (now, ttl))),
                weight,
            };
            if let std::collections::hash_map::Entry::Occupied(slot) =
                store.inflight.entry(self.key)
                && Arc::ptr_eq(slot.get(), &self.inflight)
            {
                slot.remove();
            }
            let _ = store.insert(
                self.key,
                entry,
                self.lifetime.is_spare(),
                read,
                &mut dropped,
            );
        }
        self.inflight.finish(Some(value));
        // A completed fill must not pin the replacement for the lifetime of a victim's
        // destructor. Waiters still own their own handles.
        drop(self);
        drop(dropped);
    }
}

impl Drop for Filling<'_> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        {
            let mut store = self
                .tier1
                .store
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            if let std::collections::hash_map::Entry::Occupied(slot) =
                store.inflight.entry(self.key)
                && Arc::ptr_eq(slot.get(), &self.inflight)
            {
                slot.remove();
            }
        }
        self.inflight.finish(None);
    }
}

/// The lifetime selected by the engine after a reader accepts a model reply.
#[derive(Clone, Copy)]
pub(crate) enum ReplyLifetime {
    Sliding,
    Fixed(Duration),
}

struct CallAdmission {
    settled: RetainedReply,
    size: u64,
    shared: Option<SharedAllocation>,
    fixed: Option<Duration>,
    // Set by the first event for a key. Only replies published in this replay may move.
    published: Cell<Option<bool>>,
}

impl CallAdmission {
    fn new(settled: &RetainedReply, lifetime: ReplyLifetime) -> Self {
        Self {
            settled: settled.clone(),
            size: settled_bytes(settled).saturating_add(settled.retained_bookkeeping_bytes()),
            shared: retained_encoding(&settled.reply),
            fixed: match lifetime {
                ReplyLifetime::Sliding => None,
                ReplyLifetime::Fixed(ttl) => Some(ttl),
            },
            published: Cell::new(None),
        }
    }
}

impl Store {
    fn admit_call(
        &mut self,
        key: Tier1Key,
        call: &CallAdmission,
        read: ReadTime,
        dropped: &mut DropBatch<'_>,
    ) -> bool {
        if call.settled.is_retired() {
            return false;
        }
        if let Some(present) = self.kept.peek(&key) {
            if !present.expiry.is_expired(read) {
                return false;
            }
            self.remove_if(&key, |_| true, None, dropped);
            if call.settled.is_retired() {
                return false;
            }
        }
        let value = Tier1Value::Call(call.settled.clone());
        let entry = Entry {
            weight: EntryWeight::new(&value, call.size, call.shared.iter().cloned().collect()),
            value,
            expiry: Expiry::new(read, call.fixed.map(|ttl| (call.settled.finished, ttl))),
        };
        if entry.expiry.is_expired(read) {
            dropped.discard(entry);
            return false;
        }
        self.insert(key, entry, false, read, dropped)
    }

    fn touch_call(
        &mut self,
        key: Tier1Key,
        settled: &RetainedReply,
        read: ReadTime,
        dropped: &mut DropBatch<'_>,
    ) {
        let _ = self.read(
            &key,
            read,
            |value| {
                matches!(value, Tier1Value::Call(existing) if existing.same_reply(settled))
                    .then_some(())
            },
            dropped,
        );
    }
}

/// Tier 1: the single in-process result cache for this process generation.
pub struct Tier1 {
    store: RwLock<Store>,
    bounds: Bounds,
    pending_reclamation: PendingReclamation,
}

impl Tier1 {
    /// Its bounds.
    #[must_use]
    pub fn bounds(&self) -> Bounds {
        self.bounds
    }

    /// An empty tier 1 with `bounds`.
    #[must_use]
    pub fn new(bounds: Bounds) -> Tier1 {
        Tier1 {
            store: RwLock::new(Store::new(bounds)),
            bounds,
            pending_reclamation: PendingReclamation::new(bounds.max_bytes),
        }
    }

    /// Reads the live value of `key` without waiting or installing a placeholder; renews a
    /// kept entry's lifetime and removes an expired entry under the store lock.
    #[must_use]
    pub fn read_value(&self, key: &Tier1Key) -> Option<(Tier1Value, Instant)> {
        {
            let store = self.store.read().unwrap_or_else(PoisonError::into_inner);
            let now = Instant::now();
            if let Some(value) = store.read_newest(key, store.read_time(now)) {
                return Some((value, now));
            }
            store.peek(key)?;
        }
        let mut dropped = DropBatch::for_tier(self);
        let value = {
            let mut store = self.store.write().unwrap_or_else(PoisonError::into_inner);
            let now = Instant::now();
            let read = store.read_time(now);
            store.read(key, read, |value| Some((value.clone(), now)), &mut dropped)
        };
        drop(dropped);
        value
    }

    /// Reads the live values of `keys` in order.
    #[must_use]
    pub fn read_values(&self, keys: &[Tier1Key]) -> Vec<Option<Tier1Value>> {
        self.read_batch(keys.iter().copied(), |value| Some(value.clone()))
    }

    pub(crate) fn read_token_counts(&self, keys: &[[u8; 32]]) -> Vec<Option<usize>> {
        self.read_batch(
            keys.iter().copied().map(Tier1Key::Token),
            |value| match value {
                Tier1Value::TokenCount(count) => Some(*count),
                _ => None,
            },
        )
    }

    fn read_batch<T>(
        &self,
        keys: impl DoubleEndedIterator<Item = Tier1Key> + ExactSizeIterator + Clone,
        project: impl Fn(&Tier1Value) -> Option<T>,
    ) -> Vec<Option<T>> {
        let mut values = Vec::with_capacity(keys.len());
        if keys.len() == 0 {
            return values;
        }
        {
            let store = self.store.read().unwrap_or_else(PoisonError::into_inner);
            let read = store.read_time(Instant::now());
            if store
                .kept
                .read_suffix(keys.clone(), read, &project, &mut values)
                || store
                    .spare
                    .read_suffix(keys.clone(), read, &project, &mut values)
            {
                return values;
            }
        }
        let mut dropped = DropBatch::for_tier(self);
        {
            let mut store = self.store.write().unwrap_or_else(PoisonError::into_inner);
            let read = store.read_time(Instant::now());
            values.extend(keys.map(|key| {
                store
                    .read(&key, read, |value| Some(project(value)), &mut dropped)
                    .flatten()
            }));
        }
        drop(dropped);
        values
    }

    /// Probes `key` for a live value or acquires its compute-once fill slot.
    ///
    /// With `timeout = None`, waits until a peer publishes a value or drops its slot; with
    /// `timeout = Some(Duration::ZERO)`, returns [`Slot::Busy`] immediately with a handle to
    /// the peer's active flight.
    #[must_use]
    pub fn slot(&self, key: Tier1Key, lifetime: Lifetime, timeout: Option<Duration>) -> Slot<'_> {
        let deadline = timeout.map(|t| Instant::now() + t);
        loop {
            {
                let store = self.store.read().unwrap_or_else(PoisonError::into_inner);
                if let Some(value) = store.read_newest(&key, store.read_time(Instant::now())) {
                    return Slot::Found(value);
                }
            }
            let mut dropped = DropBatch::for_tier(self);
            let outcome = {
                let mut store = self.store.write().unwrap_or_else(PoisonError::into_inner);
                let read = store.read_time(Instant::now());
                if let Some(value) =
                    store.read(&key, read, |value| Some(value.clone()), &mut dropped)
                {
                    Err(Slot::Found(value))
                } else if !dropped.entries.is_empty() {
                    // A destructor can fill this key itself. Destroy the expired value
                    // outside the lock before looking up or creating a flight.
                    continue;
                } else if let Some(peer) = store.inflight.get(&key) {
                    Ok(Arc::clone(peer))
                } else {
                    let inflight = InFlight::new();
                    store.inflight.insert(key, Arc::clone(&inflight));
                    Err(Slot::Fill(Filling {
                        tier1: self,
                        key,
                        inflight,
                        lifetime,
                        finished: false,
                        _claim: Claim::taken(),
                    }))
                }
            };
            drop(dropped);
            let wait_on = match outcome {
                Ok(wait_on) => wait_on,
                Err(slot) => return slot,
            };
            if timeout == Some(Duration::ZERO) {
                return Slot::Busy(Waiter(wait_on));
            }
            match wait_on.wait(deadline) {
                WaitResult::Value(value) => return Slot::Found(value),
                WaitResult::Abandoned => {}
                WaitResult::TimedOut => return Slot::Busy(Waiter(wait_on)),
            }
        }
    }

    pub(crate) fn contains_live(&self, key: &Tier1Key) -> bool {
        let store = self.store.read().unwrap_or_else(PoisonError::into_inner);
        store
            .peek(key)
            .is_some_and(|entry| !entry.expiry.is_expired(store.read_time(Instant::now())))
    }

    pub(crate) fn rejected_shared(&self, key: CallKey) -> bool {
        self.read_value(&Tier1Key::RejectedShared(key)).is_some()
    }

    pub(crate) fn reject_shared(&self, key: CallKey) {
        self.insert_value(
            Tier1Key::RejectedShared(key),
            Tier1Value::RejectedShared,
            0,
            Lifetime::Kept,
        );
    }

    pub(crate) fn replace_shared(&self, key: CallKey) {
        self.remove_value_if(&Tier1Key::RejectedShared(key), |_| true);
    }

    /// Inserts `value` under `key` with `lifetime`. `size_bytes` adds the allocations that
    /// only an opaque value's producer can measure.
    pub fn insert_value(
        &self,
        key: Tier1Key,
        value: Tier1Value,
        size_bytes: u64,
        lifetime: Lifetime,
    ) {
        let weight = EntryWeight::new(&value, size_bytes, Vec::new());
        let now = Instant::now();
        let mut dropped = DropBatch::for_tier(self);
        {
            let mut store = self.store.write().unwrap_or_else(PoisonError::into_inner);
            let read = store.read_time(now);
            let entry = Entry {
                value,
                expiry: Expiry::new(read, lifetime.fixed().map(|ttl| (now, ttl))),
                weight,
            };
            let _ = store.insert(key, entry, lifetime.is_spare(), read, &mut dropped);
        }
        drop(dropped);
    }

    /// Removes `key` if `predicate` matches the currently stored value, so removal never deletes
    /// a newer entry or another thread's filling.
    pub fn remove_value_if(&self, key: &Tier1Key, predicate: impl Fn(&Tier1Value) -> bool) {
        let mut dropped = DropBatch::for_tier(self);
        {
            let mut store = self.store.write().unwrap_or_else(PoisonError::into_inner);
            store.remove_if(key, |stored| predicate(&stored.value), None, &mut dropped);
        }
        drop(dropped);
    }

    /// The model-call result of `key`, when one is stored and has not expired; a read renews a
    /// kept entry's life, never a fixed one's.
    #[must_use]
    pub fn get(&self, key: &CallKey) -> Option<RetainedReply> {
        self.read(key).map(|(settled, _)| settled)
    }

    /// As [`Tier1::get`], with the instant of the read, which a scan's pin carries to its
    /// admission ([`Tier1::admit`]).
    #[must_use]
    pub fn read(&self, key: &CallKey) -> Option<(RetainedReply, Instant)> {
        let (value, now) = self.read_value(&Tier1Key::Call(*key))?;
        let Tier1Value::Call(settled) = value else {
            return None;
        };
        Some((settled, now))
    }

    /// Stops cross-scan reuse of this reply and evicts it if it is still the cached instance.
    /// Retire it under the store's write lock so a stale pin cannot publish it again.
    pub(crate) fn discard_call(&self, key: CallKey, settled: &RetainedReply) {
        let mut dropped = DropBatch::for_tier(self);
        {
            let mut store = self.store.write().unwrap_or_else(PoisonError::into_inner);
            settled.retire();
            store.remove_if(
                &Tier1Key::Call(key),
                |entry| {
                    matches!(&entry.value, Tier1Value::Call(reply) if reply.same_reply(settled))
                },
                None,
                &mut dropped,
            );
        }
        drop(dropped);
    }

    pub(crate) fn publish_call(
        &self,
        key: CallKey,
        settled: &RetainedReply,
        lifetime: ReplyLifetime,
    ) {
        let call = CallAdmission::new(settled, lifetime);
        let mut dropped = DropBatch::for_tier(self);
        {
            let mut store = self.store.write().unwrap_or_else(PoisonError::into_inner);
            let read = store.read_time(Instant::now());
            let _ = store.admit_call(Tier1Key::Call(key), &call, read, &mut dropped);
        }
        drop(dropped);
    }

    /// Publishes a scan's new replies in read order as one store transaction.
    pub(crate) fn publish_calls(
        &self,
        events: impl IntoIterator<Item = (CallKey, RetainedReply, Admission)>,
        lifetime: impl Fn(&RetainedReply, Admission) -> Option<ReplyLifetime>,
    ) {
        let mut candidates = HashMap::new();
        let mut order = Vec::new();
        for (key, settled, admission) in events {
            let call = candidates.entry(key).or_insert_with(|| {
                lifetime(&settled, admission).map(|policy| CallAdmission::new(&settled, policy))
            });
            if call.is_some() {
                order.push(key);
            }
        }
        if order.is_empty() {
            return;
        }
        let mut dropped = DropBatch::for_tier(self);
        {
            let mut store = self.store.write().unwrap_or_else(PoisonError::into_inner);
            let read = store.read_time(Instant::now());
            dropped.candidates = Some(&candidates);
            dropped.replay_fits =
                store.reclamation_headroom(&dropped) >= u128::from(store.max_bytes);
            for key in order {
                let call = candidates
                    .get(&key)
                    .and_then(Option::as_ref)
                    .expect("an eligible call");
                let key = Tier1Key::Call(key);
                match call.published.get() {
                    None => {
                        call.published
                            .set(Some(store.admit_call(key, call, read, &mut dropped)));
                    }
                    Some(true) => store.touch_call(key, &call.settled, read, &mut dropped),
                    Some(false) => {}
                }
            }
        }
        drop(dropped);
    }

    pub(crate) fn touch_live_call(&self, key: &CallKey, settled: &RetainedReply) {
        let key = Tier1Key::Call(*key);
        {
            let store = self.store.read().unwrap_or_else(PoisonError::into_inner);
            if let Some(entry) = store.newest_entry(&key) {
                let read = store.read_time(Instant::now());
                if !entry.expiry.is_expired(read) {
                    if let Tier1Value::Call(existing) = &entry.value
                        && existing.same_reply(settled)
                    {
                        entry.expiry.renew(read);
                    }
                    return;
                }
            } else if store.peek(&key).is_none() {
                return;
            }
        }
        let mut dropped = DropBatch::for_tier(self);
        {
            let mut store = self.store.write().unwrap_or_else(PoisonError::into_inner);
            let read = store.read_time(Instant::now());
            store.touch_call(key, settled, read, &mut dropped);
        }
        drop(dropped);
    }

    /// Checks whether a live call is present without renewing it or moving it in the ring.
    pub(crate) fn has_live_call(&self, key: &CallKey) -> bool {
        self.contains_live(&Tier1Key::Call(*key))
    }

    /// Admission and speculative work can see a reply without recording a read on it.
    pub(crate) fn probe_call(&self, key: &CallKey) -> Option<(RetainedReply, Instant)> {
        let store = self.store.read().unwrap_or_else(PoisonError::into_inner);
        let entry = store.kept.peek(&Tier1Key::Call(*key))?;
        let now = Instant::now();
        if entry.expiry.is_expired(store.read_time(now)) {
            return None;
        }
        let Tier1Value::Call(settled) = &entry.value else {
            return None;
        };
        Some((settled.clone(), now))
    }

    /// Drops every stored result across all entry kinds.
    pub fn clear(&self) {
        let mut dropped = DropBatch::for_tier(self);
        {
            let mut store = self.store.write().unwrap_or_else(PoisonError::into_inner);
            // The slot arrays are freed under this lock. Only retired entries leave it.
            let kept = std::mem::replace(&mut store.kept, LruTable::new());
            let spare = std::mem::replace(&mut store.spare, LruTable::new());
            for (table, is_spare) in [(kept, false), (spare, true)] {
                for (key, slot) in table.slots {
                    store.retire_entry(is_spare, key, slot.entry, &mut dropped);
                }
            }
        }
        drop(dropped);
    }

    /// The number of stored results.
    #[must_use]
    pub fn len(&self) -> usize {
        self.store
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Whether no result is stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.store
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foundation::fault::Refusal;
    use crate::services::effect::{Reply, Usage};
    use crate::services::json::Json;
    use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

    const WATCHDOG: Duration = Duration::from_secs(5);

    struct Cut {
        number: usize,
        on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
    }

    impl Drop for Cut {
        fn drop(&mut self) {
            self.on_drop.take().expect("one destructor")();
        }
    }

    fn cut(number: usize, on_drop: impl FnOnce() + Send + Sync + 'static) -> Tier1Value {
        Tier1Value::TokenCut(Arc::new(Cut {
            number,
            on_drop: Some(Box::new(on_drop)),
        }))
    }

    fn cut_number(value: Option<Tier1Value>) -> Option<usize> {
        let Some(Tier1Value::TokenCut(cut)) = value else {
            return None;
        };
        Some(cut.downcast_ref::<Cut>().expect("a test cut").number)
    }

    fn blocked_cut(
        tier1: &Arc<Tier1>,
        dropped: Arc<AtomicU64>,
    ) -> (Tier1Value, Receiver<()>, Sender<()>) {
        let (dropping, started) = channel();
        let (release, released) = channel();
        let owner = Arc::clone(tier1);
        let released = Mutex::new(released);
        let value = cut(7, move || {
            assert!(
                owner.store.try_write().is_ok(),
                "eviction held the store lock"
            );
            dropping.send(()).unwrap();
            // Dropping the sender also releases the destructor if the test unwinds.
            let _ = released.into_inner().unwrap().recv();
            dropped.fetch_add(1, Ordering::Relaxed);
        });
        (value, started, release)
    }

    #[test]
    fn expiry_releases_the_store_and_drops_before_claiming_the_key() {
        let tier1 = Arc::new(Tier1::new(Bounds {
            max_entries: 4,
            max_bytes: 4096,
            ..Bounds::default()
        }));
        let drops = Arc::new(AtomicU64::new(0));
        let expired = [1, 2, 3].map(|id| Tier1Key::Token([id; 32]));
        let live = Tier1Key::Token([4; 32]);
        let mut dropped = DropBatch::for_tier(&tier1);
        let mut store = tier1.store.write().unwrap();
        let inserted = Instant::now().checked_sub(SPARE_LIFETIME).unwrap();
        let read = store.read_time(inserted);
        for (index, key) in expired.into_iter().enumerate() {
            let owner = Arc::clone(&tier1);
            let drops = Arc::clone(&drops);
            let value = cut(0, move || {
                assert!(
                    owner.store.try_write().is_ok(),
                    "expiry held the store lock"
                );
                drops.fetch_add(1, Ordering::Relaxed);
                if index == 2 {
                    let Slot::Fill(fill) = owner.slot(key, Lifetime::Kept, Some(Duration::ZERO))
                    else {
                        panic!("the destructor must be able to fill its own expired key");
                    };
                    fill.store(Tier1Value::TokenCount(41), 0);
                }
            });
            let entry = Entry::new(
                value,
                Expiry::new(read, Some((inserted, SPARE_LIFETIME))),
                0,
                Vec::new(),
            );
            assert!(store.insert(key, entry, true, read, &mut dropped));
        }
        let entry = Entry::new(
            Tier1Value::TokenCount(7),
            Expiry::new(read, None),
            0,
            Vec::new(),
        );
        assert!(store.insert(live, entry, false, read, &mut dropped));
        drop(store);
        drop(dropped);
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        assert!(tier1.read_value(&expired[0]).is_none());
        assert_eq!(drops.load(Ordering::Relaxed), 1);
        assert!(matches!(
            tier1.read_values(&[live, expired[1]]).as_slice(),
            [Some(Tier1Value::TokenCount(7)), None]
        ));
        assert_eq!(drops.load(Ordering::Relaxed), 2);
        assert!(matches!(
            tier1.slot(expired[2], Lifetime::Kept, None),
            Slot::Found(Tier1Value::TokenCount(41))
        ));
        assert_eq!(drops.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn eviction_publishes_the_fill_and_bounds_overlapping_reclamation() {
        for max_bytes in [1024, u64::MAX] {
            verify_overlapping_reclamation(max_bytes);
        }
    }

    fn verify_overlapping_reclamation(max_bytes: u64) {
        let tier1 = Arc::new(Tier1::new(Bounds {
            max_entries: 1,
            max_bytes,
            ..Bounds::default()
        }));
        let [victim, replacement, incoming] = [1, 2, 3].map(|id| Tier1Key::Token([id; 32]));
        let payload_bytes = tier1.bounds().max_bytes
            - ENTRY_BYTES
            - (size_of::<Cut>() + 2 * size_of::<usize>()) as u64;
        let dropped = Arc::new(AtomicU64::new(0));
        let (value, started, release) = blocked_cut(&tier1, Arc::clone(&dropped));
        tier1.insert_value(victim, value, payload_bytes, Lifetime::Kept);
        thread::scope(|threads| {
            let release_victim = release;
            let (claimed, filling) = channel();
            let (store, ready) = channel();
            let (notify_drop, replacement_dropped) = channel();
            let owner = &tier1;
            threads.spawn(move || {
                let Slot::Fill(fill) = owner.slot(replacement, Lifetime::Kept, None) else {
                    panic!("cold slot should fill");
                };
                claimed.send(()).unwrap();
                ready.recv().unwrap();
                fill.store(
                    cut(11, move || {
                        let _ = notify_drop.send(());
                    }),
                    payload_bytes,
                );
            });
            filling.recv().unwrap();
            let Slot::Busy(waiter) = tier1.slot(replacement, Lifetime::Kept, Some(Duration::ZERO))
            else {
                panic!("the second reader should wait on the fill");
            };
            store.send(()).unwrap();
            started.recv().unwrap();
            assert!(tier1.read_value(&victim).is_none());
            assert_eq!(
                cut_number(tier1.read_value(&replacement).map(|(value, _)| value)),
                Some(11)
            );
            let (published, answer) = channel();
            let (release_waiter, waiter_released) = channel();
            threads.spawn(move || {
                published.send(cut_number(waiter.wait())).unwrap();
                let _ = waiter_released.recv();
                drop(waiter);
            });
            assert_eq!(answer.recv().unwrap(), Some(11));
            let rejected = Arc::clone(&dropped);
            threads
                .spawn(|| {
                    tier1.insert_value(
                        incoming,
                        cut(13, move || {
                            rejected.fetch_add(1, Ordering::Relaxed);
                        }),
                        payload_bytes,
                        Lifetime::Kept,
                    );
                })
                .join()
                .unwrap();
            assert_eq!(
                dropped.load(Ordering::Relaxed),
                1,
                "only the input was discarded"
            );
            assert_eq!(tier1.len(), 1);
            assert_eq!(tier1.pending_reclamation.bytes(), u128::from(max_bytes));
            assert!(tier1.read_value(&incoming).is_none());
            assert_eq!(
                cut_number(tier1.read_value(&replacement).map(|(value, _)| value)),
                Some(11)
            );
            // A shared rejection is cache metadata. Retaining it still displaces the
            // least-recent resident, even while a full payload is being reclaimed.
            let rejected_shared = key(7);
            tier1.reject_shared(rejected_shared);
            assert!(tier1.rejected_shared(rejected_shared));
            assert!(tier1.read_value(&replacement).is_none());
            // The fill waiter can retain the published value after the entry is gone.
            assert_eq!(replacement_dropped.try_recv(), Err(TryRecvError::Empty));
            release_waiter.send(()).unwrap();
            replacement_dropped.recv().unwrap();
            release_victim.send(()).unwrap();
        });
        assert_eq!(dropped.load(Ordering::Relaxed), 2);
        assert_eq!(tier1.pending_reclamation.bytes(), 0);
        tier1.insert_value(
            incoming,
            Tier1Value::TokenCount(13),
            payload_bytes,
            Lifetime::Kept,
        );
        assert!(tier1.read_value(&replacement).is_none());
        assert!(matches!(
            tier1.read_value(&incoming),
            Some((Tier1Value::TokenCount(13), _))
        ));
    }

    #[test]
    fn a_replay_accounts_for_its_pins_only_once_while_a_victim_is_destroyed() {
        use crate::services::effect::Kept;

        let tier1 = Arc::new(Tier1::new(Bounds {
            max_entries: 1,
            max_bytes: 1024,
            ..Bounds::default()
        }));
        let victim = Tier1Key::Token([1; 32]);
        let payload_bytes = tier1.bounds().max_bytes
            - ENTRY_BYTES
            - (size_of::<Cut>() + 2 * size_of::<usize>()) as u64;
        let dropped = Arc::new(AtomicU64::new(0));
        let (value, started, release) = blocked_cut(&tier1, Arc::clone(&dropped));
        tier1.insert_value(victim, value, payload_bytes, Lifetime::Kept);
        let events = [2_u8, 3, 4].map(|id| {
            let stamp = Instant::now();
            let mut reply = Reply::value(Value::Float(f64::from(id)), Usage::default());
            reply.kept = Some(Kept {
                value: Arc::new(Box::new(id)),
                bytes: tier1.bounds().max_bytes
                    - ENTRY_BYTES
                    - (crate::services::cached_reply::RETENTION_BYTES
                        + size_of::<u8>()
                        + size_of::<Box<dyn Any + Send + Sync>>()
                        + 4 * size_of::<usize>()) as u64,
                cacheable: true,
            });
            (
                key(id),
                RetainedReply::new(reply, stamp, stamp),
                Admission::Kept,
            )
        });

        thread::scope(|threads| {
            let release_victim = release;
            let owner = &tier1;
            threads.spawn(move || owner.admit_in_order(events));
            started.recv_timeout(WATCHDOG).unwrap();
            assert_eq!(tier1.pending_reclamation.bytes(), 1024);
            assert!(tier1.get(&key(2)).is_none() && tier1.get(&key(3)).is_none());
            assert!(matches!(
                tier1.get(&key(4)).unwrap().reply.answer,
                Ok(Value::Float(4.0))
            ));
            assert_eq!(dropped.load(Ordering::Relaxed), 0);
            release_victim.send(()).unwrap();
        });
        assert_eq!(tier1.pending_reclamation.bytes(), 0);
        assert_eq!(dropped.load(Ordering::Relaxed), 1);
    }

    fn key(byte: u8) -> CallKey {
        CallKey([byte; 37])
    }

    fn settled(answer: Value, finished: Instant) -> RetainedReply {
        RetainedReply::new(Reply::value(answer, Usage::default()), finished, finished)
    }

    fn refusal(finished: Instant) -> RetainedReply {
        settled(Refusal::value("refusal_field"), finished)
    }

    fn peek_present(tier1: &Tier1, key: &Tier1Key) -> bool {
        tier1
            .store
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .peek(key)
            .is_some()
    }

    fn resident(tier1: &Tier1) -> u64 {
        tier1.store.read().unwrap().entry_bytes()
    }

    #[test]
    fn tier_one_charges_the_retained_bytes_of_each_entry_kind() {
        use crate::foundation::numbers::Int;
        use crate::services::effect::VerdictNote;
        use crate::services::value::Place;

        let tier1 = Tier1::new(Bounds::default());
        let header = (2 * size_of::<usize>()) as u64;
        let (mut ids, mut offsets) = (Vec::with_capacity(16), Vec::with_capacity(8));
        ids.push(3);
        offsets.push((0, 1));
        let id_bytes = (ids.capacity() * size_of::<u32>()) as u64;
        let offset_bytes = (offsets.capacity() * size_of::<(usize, usize)>()) as u64;
        let encoding = Arc::new(Encoding {
            ids: ids.clone(),
            offsets,
        });
        let triples = [
            ("count", Tier1Value::TokenCount(42), 0, 0),
            ("rejected shared", Tier1Value::RejectedShared, 0, 0),
            (
                "wire counts",
                Tier1Value::WireCounts(Arc::from([3, 4])),
                0,
                header + size_of::<[usize; 2]>() as u64,
            ),
            (
                "encoding",
                Tier1Value::TokenEncoding(Arc::clone(&encoding)),
                0,
                header
                    + size_of::<Encoding>() as u64
                    + (encoding.ids.capacity() * size_of::<u32>()) as u64
                    + offset_bytes
                    + size_of::<SharedAllocation>() as u64
                    + SHARED_OWNER_BYTES,
            ),
            (
                "ids",
                Tier1Value::TokenIds(Arc::new(ids)),
                0,
                header
                    + size_of::<Vec<u32>>() as u64
                    + id_bytes
                    + size_of::<SharedAllocation>() as u64
                    + SHARED_OWNER_BYTES,
            ),
            (
                "cut",
                Tier1Value::TokenCut(Arc::new((vec![Vec::<usize>::with_capacity(8)], false))),
                (size_of::<Vec<usize>>() + size_of::<[usize; 8]>()) as u64,
                header
                    + (size_of::<(Vec<Vec<usize>>, bool)>()
                        + size_of::<Vec<usize>>()
                        + size_of::<[usize; 8]>()) as u64,
            ),
            (
                "unchanged transform",
                Tier1Value::Transform(Arc::new(Applied::Unchanged)),
                0,
                header + size_of::<Applied>() as u64,
            ),
            (
                "pattern flags",
                Tier1Value::Pattern(PatternResult::Flags(Arc::from([true, false, true]))),
                0,
                (header + 3).next_multiple_of(align_of::<usize>() as u64),
            ),
        ];
        for (name, value, extra, bytes) in triples {
            tier1.insert_value(Tier1Key::Token([0; 32]), value, extra, Lifetime::Kept);
            assert_eq!(resident(&tier1), ENTRY_BYTES + bytes, "{name}");
            tier1.clear();
        }

        let big = Int::from_words(false, &[1, 2, 3]);
        let limbs = big.heap_bytes() as u64;
        let json = Json::Array(Arc::from([Json::Int(big)]));
        let reply = Reply {
            note: Some(Arc::new(VerdictNote::default())),
            cause: Some(Arc::from("cause")),
            ..Reply::value(Value::Json(json, Place::Built), Usage::default())
        };
        let at = Instant::now();
        let call = RetainedReply::new(reply, at, at);
        tier1.admit(key(1), &call, Admission::Kept, None);
        let reply_bytes = 4 * header
            + (crate::services::cached_reply::RETENTION_BYTES
                + size_of::<VerdictNote>()
                + size_of::<Json>()) as u64
            + 5_u64.next_multiple_of(align_of::<usize>() as u64)
            + limbs;
        assert_eq!(resident(&tier1), ENTRY_BYTES + reply_bytes);
        tier1.clear();

        let refused = refusal(at);
        tier1.admit(key(2), &refused, Admission::ScanOnly, None);
        assert_eq!(
            resident(&tier1),
            ENTRY_BYTES
                + 2 * header
                + (crate::services::cached_reply::RETENTION_BYTES + size_of::<Refusal>()) as u64
        );
    }

    #[test]
    fn cut_host_reply_and_spare_encoding_share_one_charge_until_the_last_owner_leaves() {
        let tier1 = Tier1::new(Bounds::default());
        let mut encoding = Encoding {
            ids: Vec::with_capacity(64),
            offsets: Vec::with_capacity(32),
        };
        encoding.ids.push(1);
        encoding.offsets.push((0, 1));
        let allocated = (size_of::<Encoding>()
            + 2 * size_of::<usize>()
            + encoding.ids.capacity() * size_of::<u32>()
            + encoding.offsets.capacity() * size_of::<(usize, usize)>())
            as u64
            + SHARED_OWNER_BYTES;
        let reply = Reply::encoding(encoding, Usage::default());
        let held = reply.kept.as_ref().unwrap();
        let encoding = Arc::clone(held.value.downcast_ref::<Arc<Encoding>>().unwrap());
        let at = Instant::now();
        let keys = [
            Tier1Key::Token([1; 32]),
            Tier1Key::Token([2; 32]),
            Tier1Key::Call(key(3)),
        ];
        let spare = Lifetime::Spare(SPARE_LIFETIME);
        tier1.insert_value(
            keys[0],
            Tier1Value::TokenEncoding(encoding.clone()),
            0,
            spare,
        );
        let Slot::Fill(fill) = tier1.slot(keys[1], spare, None) else {
            panic!("vacant cut slot");
        };
        fill.store_shared(
            Tier1Value::TokenCut(Arc::new(encoding.clone())),
            0,
            vec![SharedAllocation::encoding(&encoding)],
        );
        let settled = RetainedReply::new(reply, at, at);
        tier1.admit(key(3), &settled, Admission::Kept, None);

        let slot = ENTRY_BYTES + size_of::<SharedAllocation>() as u64;
        let cut = slot + 3 * size_of::<usize>() as u64;
        assert_eq!(
            resident(&tier1),
            slot + cut + slot + settled_bytes(&settled) + allocated
        );
        tier1.remove_value_if(&keys[2], |_| true);
        assert_eq!(resident(&tier1), slot + cut + allocated);
        tier1.remove_value_if(&keys[0], |_| true);
        assert_eq!(resident(&tier1), cut + allocated);
        tier1.remove_value_if(&keys[1], |_| true);
        assert_eq!(resident(&tier1), 0);
    }

    #[test]
    fn a_shared_encoding_stays_charged_while_its_retired_cut_waits_to_drop() {
        let tier1 = Arc::new(Tier1::new(Bounds {
            max_entries: 3,
            max_bytes: 4096,
            ..Bounds::default()
        }));
        let [victim, cut, encoding_key, replacement] =
            [11, 12, 13, 14].map(|index| Tier1Key::Token([index; 32]));
        let (blocked, started, release) = blocked_cut(&tier1, Arc::new(AtomicU64::new(0)));
        tier1.insert_value(victim, blocked, 0, Lifetime::Kept);
        let encoding = Arc::new(Encoding {
            ids: Vec::with_capacity(64),
            offsets: Vec::with_capacity(16),
        });
        let allocated = SharedAllocation::encoding(&encoding).bytes();
        let Slot::Fill(fill) = tier1.slot(cut, Lifetime::Kept, None) else {
            panic!("vacant cut");
        };
        fill.store_shared(
            Tier1Value::TokenCut(Arc::new(Arc::clone(&encoding))),
            768,
            vec![SharedAllocation::encoding(&encoding)],
        );
        let spare = Lifetime::Spare(SPARE_LIFETIME);
        tier1.insert_value(
            encoding_key,
            Tier1Value::TokenEncoding(encoding.clone()),
            0,
            spare,
        );

        thread::scope(|threads| {
            let release_victim = release;
            let cache = &tier1;
            threads.spawn(move || {
                cache.insert_value(
                    replacement,
                    Tier1Value::TokenCount(1),
                    4096 - 1000 - ENTRY_BYTES,
                    Lifetime::Kept,
                );
            });
            started.recv_timeout(WATCHDOG).unwrap();
            assert!(tier1.read_value(&cut).is_none());
            assert!(tier1.read_value(&encoding_key).is_some());
            let pending = tier1.pending_reclamation.bytes();
            tier1.remove_value_if(&encoding_key, |_| true);
            assert_eq!(
                tier1.pending_reclamation.bytes(),
                pending + u128::from(allocated)
            );

            tier1.insert_value(
                encoding_key,
                Tier1Value::TokenEncoding(encoding.clone()),
                0,
                spare,
            );
            assert!(tier1.read_value(&encoding_key).is_some());
            assert_eq!(tier1.pending_reclamation.bytes(), pending);
            release_victim.send(()).unwrap();
        });
        assert_eq!(tier1.pending_reclamation.bytes(), 0);
        assert!(tier1.read_value(&encoding_key).is_some());
    }

    #[test]
    fn unrelated_inserts_sweep_expired_spares_and_release_their_slots() {
        let bounds = Bounds::default();
        let mut store = Store::new(bounds);
        let pending = PendingReclamation::new(bounds.max_bytes);
        let mut dropped = DropBatch::new(&pending, None);
        let start = store.origin;
        let read = store.read_time(start);
        for i in 0..40_u8 {
            let entry = Entry::new(
                Tier1Value::TokenCount(1),
                Expiry::new(read, Some((start, SPARE_LIFETIME))),
                0,
                Vec::new(),
            );
            assert!(store.insert(Tier1Key::Token([i; 32]), entry, true, read, &mut dropped));
        }
        let capacity = store.spare.slots.capacity();
        let expired = store.read_time(start + SPARE_LIFETIME);
        for (i, remaining) in (40..45_u8).zip([32, 24, 16, 8, 0]) {
            let entry = Entry::new(
                Tier1Value::TokenCount(2),
                Expiry::new(expired, None),
                0,
                Vec::new(),
            );
            assert!(store.insert(
                Tier1Key::Token([i; 32]),
                entry,
                false,
                expired,
                &mut dropped
            ));
            assert_eq!(store.spare.len(), remaining);
            if remaining == 8 {
                assert!(store.spare.slots.capacity() < capacity);
            }
        }
        assert!(capacity >= 40);
        assert_eq!(
            (
                store.spare.slots.capacity(),
                store.spare.unused_slot_bytes()
            ),
            (0, 0)
        );
    }

    fn lru_key(byte: u8) -> Tier1Key {
        Tier1Key::Token([byte; 32])
    }

    fn assert_lru_order(table: &LruTable, expected: impl IntoIterator<Item = u8>) {
        let expected: Vec<_> = expected.into_iter().collect();
        assert_eq!(table.len(), expected.len());
        let mut current = table.oldest;
        for byte in expected {
            let (stored, slot) = table.slots.get_index(current.unwrap()).unwrap();
            assert_eq!(*stored, lru_key(byte));
            current = Some(slot.next);
        }
        assert_eq!(current, table.oldest);
    }

    #[test]
    fn tier_one_preserves_reference_lru_order_after_slot_swaps() {
        let tier1 = Tier1::new(Bounds {
            max_entries: 6,
            ..Bounds::default()
        });
        let mut reference = Vec::<(u8, usize)>::new();
        let mut seed = 37_u64;
        let random = (0..1024).map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let sample = seed >> 32;
            ((sample >> 4) % 3, u8::try_from(sample & 15).unwrap())
        });
        // Touch the oldest, then remove from the middle while the last dense slot is occupied.
        let operations = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (2, 2)];
        for (value, (action, byte)) in operations.into_iter().chain(random).enumerate() {
            let existing = reference
                .iter()
                .position(|(known, _)| *known == byte)
                .map(|index| reference.remove(index));
            match action {
                0 => {
                    tier1.insert_value(
                        lru_key(byte),
                        Tier1Value::TokenCount(value),
                        0,
                        Lifetime::Kept,
                    );
                    reference.push((byte, value));
                    if reference.len() > 6 {
                        reference.remove(0);
                    }
                }
                1 => {
                    let actual = tier1.read_value(&lru_key(byte)).map(|(value, _)| {
                        let Tier1Value::TokenCount(count) = value else {
                            panic!("expected a token count");
                        };
                        (byte, count)
                    });
                    assert_eq!(actual, existing);
                    reference.extend(existing);
                }
                _ => tier1.remove_value_if(&lru_key(byte), |_| true),
            }
            assert_lru_order(
                &tier1.store.read().unwrap().kept,
                reference.iter().map(|(byte, _)| *byte),
            );
        }

        check_expiry_slot_swaps();
    }

    fn check_expiry_slot_swaps() {
        let bounds = Bounds {
            max_entries: 16,
            max_bytes: 16 * ENTRY_BYTES,
            ..Bounds::default()
        };
        let pending = PendingReclamation::new(bounds.max_bytes);
        let mut store = Store::new(bounds);
        let mut dropped = DropBatch::new(&pending, None);
        let start = store.origin;
        let fixed = |read: ReadTime, expires_after, bytes| {
            Entry::new(
                Tier1Value::TokenCount(0),
                Expiry::new(read, Some((start, Duration::from_secs(expires_after)))),
                bytes,
                Vec::new(),
            )
        };
        for byte in 0..10 {
            let now = store.read_time(start);
            let ttl = match byte {
                8 => 1,
                9 => 2,
                _ => 10,
            };
            assert!(store.insert(lru_key(byte), fixed(now, ttl, 0), false, now, &mut dropped));
        }
        // A rejected insert still sweeps eight slots. On the next pass the last slot
        // moves behind the cursor, and its expiry must schedule a new pass.
        let mut advance = |store: &mut Store, seconds| {
            let read = store.read_time(start + Duration::from_secs(seconds));
            assert!(!store.insert(
                lru_key(99),
                fixed(read, 10, bounds.max_bytes),
                false,
                read,
                &mut dropped
            ));
        };
        for _ in 0..3 {
            advance(&mut store, 1);
        }
        store.remove_if(
            &lru_key(3),
            |_| true,
            None,
            &mut DropBatch::new(&pending, None),
        );
        advance(&mut store, 1);
        advance(&mut store, 2);
        assert_lru_order(&store.kept, [0, 1, 2, 4, 5, 6, 7]);
        drop(dropped);

        let mut store = Store::new(bounds);
        let mut dropped = DropBatch::new(&pending, None);
        let now = store.read_time(start);
        for byte in 0..12 {
            let ttl = if matches!(byte, 8 | 11) { 1 } else { 10 };
            assert!(store.insert(lru_key(byte), fixed(now, ttl, 0), false, now, &mut dropped));
        }
        for byte in [9, 10] {
            assert!(
                store
                    .read(&lru_key(byte), now, |_| Some(()), &mut dropped)
                    .is_some()
            );
        }
        // The spare needs two expired kept slots. After the sweep checks slots 0–7,
        // the forced probe removes slot 8 and follows slot 11 into the swapped index.
        let later = store.read_time(start + Duration::from_secs(1));
        assert!(store.insert(
            lru_key(99),
            fixed(later, 10, 5 * ENTRY_BYTES),
            true,
            later,
            &mut dropped
        ));
        assert_lru_order(&store.kept, (0..8).chain([9, 10]));
        assert_lru_order(&store.spare, [99]);
    }

    #[test]
    fn a_kept_value_lives_until_ttl_after_its_last_read() {
        let bounds = Bounds {
            ttl: Duration::from_secs(4),
            ..Bounds::default()
        };
        let mut store = Store::new(bounds);
        let start = store.origin;
        let value = settled(Value::Float(0.9), start);
        let call = CallAdmission::new(&value, ReplyLifetime::Sliding);
        let pending = PendingReclamation::new(bounds.max_bytes);
        let mut dropped = DropBatch::new(&pending, None);
        let key = Tier1Key::Call(key(1));
        assert!(store.admit_call(key, &call, store.read_time(start), &mut dropped));

        let last = start + Duration::from_secs(5);
        for at in [
            start + Duration::from_millis(20),
            start + Duration::from_secs(2),
            last,
        ] {
            let read = store.read_time(at);
            assert!(store.read_newest(&key, read).is_some());
            let Expiry::Sliding(last_read) = &store.peek(&key).unwrap().expiry else {
                panic!("a kept call expires from its last read");
            };
            assert_eq!(last_read.load(Ordering::Relaxed), read.tick);
        }
        let expired = store.read_time(last + bounds.ttl);
        assert!(
            store
                .read(&key, expired, |_| Some(()), &mut dropped)
                .is_none(),
            "expires exactly four seconds after the last read"
        );
    }

    #[test]
    fn a_refusal_expires_from_its_call_and_neither_reads_nor_admissions_renew_it() {
        let bounds = Bounds::default();
        let mut store = Store::new(bounds);
        let start = store.origin;
        let refused = refusal(start);
        let call = CallAdmission::new(&refused, ReplyLifetime::Fixed(REFUSAL_LIFETIME));
        let pending = PendingReclamation::new(bounds.max_bytes);
        let mut dropped = DropBatch::new(&pending, None);
        let key = Tier1Key::Call(key(2));

        let almost_expired = REFUSAL_LIFETIME
            .checked_sub(Duration::from_secs(1))
            .unwrap();
        let before = store.read_time(start + almost_expired);
        assert!(store.admit_call(key, &call, before, &mut dropped));
        assert!(store.read_newest(&key, before).is_some());
        let expired = store.read_time(start + REFUSAL_LIFETIME);
        assert!(
            store
                .read(&key, expired, |_| Some(()), &mut dropped)
                .is_none()
        );
        assert!(!store.admit_call(key, &call, expired, &mut dropped));
    }

    #[test]
    fn an_admission_keeps_a_live_entry_and_its_life_s_h_10() {
        let bounds = Bounds {
            ttl: Duration::from_secs(4),
            ..Bounds::default()
        };
        let mut store = Store::new(bounds);
        let start = store.origin;
        let first = settled(Value::Float(0.1), start);
        let second = settled(Value::Float(0.2), start);
        let pending = PendingReclamation::new(bounds.max_bytes);
        let mut dropped = DropBatch::new(&pending, None);
        let key = Tier1Key::Call(key(4));
        let first = CallAdmission::new(&first, ReplyLifetime::Sliding);
        let second = CallAdmission::new(&second, ReplyLifetime::Sliding);

        assert!(store.admit_call(key, &first, store.read_time(start), &mut dropped));
        let before = store.read_time(start + Duration::from_secs(2));
        assert!(!store.admit_call(key, &second, before, &mut dropped));
        let expired = store.read_time(start + bounds.ttl);
        assert!(
            store
                .read(&key, expired, |_| Some(()), &mut dropped)
                .is_none(),
            "the second admission did not renew the first entry"
        );
    }

    #[test]
    fn a_hit_whose_entry_went_meanwhile_keeps_the_life_its_read_gave_it_s_h_10() {
        let tier1 = Tier1::new(Bounds {
            ttl: Duration::from_secs(4),
            ..Bounds::default()
        });
        let value = settled(Value::Float(0.5), Instant::now());
        let key = key(6);
        let call_key = Tier1Key::Call(key);
        let call = CallAdmission::new(&value, ReplyLifetime::Sliding);
        let mut dropped = DropBatch::for_tier(&tier1);
        let at = {
            let mut store = tier1.store.write().unwrap_or_else(PoisonError::into_inner);
            let at = store.origin;
            let read = store.read_time(at);
            assert!(store.admit_call(call_key, &call, read, &mut dropped));
            assert!(store.read_newest(&call_key, read).is_some());
            let expired = store.read_time(at + tier1.bounds().ttl);
            assert!(
                store
                    .read(&call_key, expired, |_| Some(()), &mut dropped)
                    .is_none(),
                "expired, and removed by its reader"
            );
            at
        };
        tier1.admit(key, &value, Admission::Kept, Some(at));
        assert!(
            !peek_present(&tier1, &call_key),
            "the hit is not stored again with a fresh life"
        );
    }

    #[test]
    fn an_evicted_reply_does_not_return_when_its_readers_finish_s_h_10() {
        let tier1 = Tier1::new(Bounds {
            ttl: Duration::MAX,
            ..Bounds::default()
        });
        let value = settled(Value::Float(0.5), Instant::now());
        tier1.admit(key(7), &value, Admission::Kept, None);
        // Two scans read the entry, then it is evicted before either ends.
        let (_, first) = tier1.read(&key(7)).expect("stored");
        let (_, second) = tier1.read(&key(7)).expect("still live");
        tier1.remove_value_if(&Tier1Key::Call(key(7)), |_| true);
        // The earlier reader admits first, then the later one.
        tier1.admit(key(7), &value, Admission::Kept, Some(first));
        tier1.admit(key(7), &value, Admission::Kept, Some(second));
        assert!(tier1.get(&key(7)).is_none());
    }

    #[test]
    fn a_result_admitted_again_after_it_expired_stays_expired_s_h_10() {
        let bounds = Bounds {
            ttl: Duration::from_secs(4),
            ..Bounds::default()
        };
        let mut store = Store::new(bounds);
        let at = store.origin;
        let value = settled(Value::Float(0.5), at);
        let call = CallAdmission::new(&value, ReplyLifetime::Sliding);
        let pending = PendingReclamation::new(bounds.max_bytes);
        let mut dropped = DropBatch::new(&pending, None);
        let key = Tier1Key::Call(key(5));
        let read = store.read_time(at);
        assert!(store.admit_call(key, &call, read, &mut dropped));
        assert!(store.read_newest(&key, read).is_some());
        let expired = store.read_time(at + bounds.ttl);
        assert!(!store.admit_call(key, &call, expired, &mut dropped));
        assert!(
            store.peek(&key).is_none(),
            "the pin's admission does not renew it"
        );
    }

    #[test]
    fn spare_entries_never_evict_kept_entries_and_evict_first_s_h_18() {
        let tier1 = Tier1::new(Bounds {
            max_entries: 2,
            max_bytes: 4096,
            ..Bounds::default()
        });
        let r1 = settled(Value::Float(0.9), Instant::now());
        let r2 = settled(Value::Float(0.8), Instant::now());
        tier1.admit(key(1), &r1, Admission::Kept, None);
        tier1.admit(key(2), &r2, Admission::Kept, None);
        assert_eq!(tier1.len(), 2);

        // Table is full of kept replies: a spare entry must not evict either reply.
        let spare_key = Tier1Key::Token([10; 32]);
        let encoding = Arc::new(Encoding {
            ids: vec![1, 2, 3],
            offsets: vec![(0, 1), (1, 2), (2, 3)],
        });
        match tier1.slot(spare_key, Lifetime::Spare(SPARE_LIFETIME), None) {
            Slot::Fill(fill) => fill.store(Tier1Value::TokenEncoding(Arc::clone(&encoding)), 120),
            Slot::Found(_) | Slot::Busy(_) => panic!("cold spare slot should fill"),
        }
        assert!(tier1.read_value(&spare_key).is_none());
        assert!(tier1.get(&key(1)).is_some());
        assert!(tier1.get(&key(2)).is_some());

        // With 1 kept reply + 1 spare entry filling the table, a 2nd kept reply evicts the
        // spare entry first and keeps both replies.
        tier1.clear();
        let r1 = settled(Value::Float(0.9), Instant::now());
        let r2 = settled(Value::Float(0.8), Instant::now());
        tier1.admit(key(1), &r1, Admission::Kept, None);
        tier1.insert_value(
            spare_key,
            Tier1Value::TokenEncoding(encoding),
            120,
            Lifetime::Spare(SPARE_LIFETIME),
        );
        assert!(tier1.read_value(&spare_key).is_some());
        tier1.admit(key(2), &r2, Admission::Kept, None);
        assert!(tier1.read_value(&spare_key).is_none());
        assert!(tier1.get(&key(1)).is_some());
        assert!(tier1.get(&key(2)).is_some());
    }

    #[test]
    fn default_bounds_admit_long_token_encodings_and_large_items_across_budget() {
        let tier1 = Tier1::new(Bounds {
            max_bytes: 64 << 20,
            ..Bounds::default()
        });
        // A 40 MiB item must fit in a 64 MiB cache without shard-partitioning rejection.
        let large_key = Tier1Key::Token([42; 32]);
        let sample = Arc::new(Encoding {
            ids: vec![1, 2],
            offsets: vec![(0, 1), (1, 2)],
        });
        match tier1.slot(large_key, Lifetime::Spare(SPARE_LIFETIME), None) {
            Slot::Fill(fill) => fill.store(Tier1Value::TokenEncoding(sample), 40 << 20),
            Slot::Found(_) | Slot::Busy(_) => panic!("cold encoding slot should fill"),
        }
        assert!(
            tier1.read_value(&large_key).is_some(),
            "40 MiB entry must fit inside a 64 MiB Tier1"
        );
    }

    #[test]
    fn near_capacity_entry_is_admitted_without_evicting_and_dropping() {
        let tier1 = Tier1::new(Bounds {
            max_entries: 1,
            max_bytes: 1024,
            ..Bounds::default()
        });
        let r1 = settled(Value::Float(0.5), Instant::now());
        tier1.admit(key(1), &r1, Admission::Kept, None);
        let k2 = Tier1Key::Token([55; 32]);
        tier1.insert_value(
            k2,
            Tier1Value::TokenCount(7),
            1024 - ENTRY_BYTES,
            Lifetime::Kept,
        );
        assert!(tier1.read_value(&k2).is_some());
    }

    #[test]
    fn unretained_spare_fill_still_publishes_to_concurrent_waiter() {
        let tier1 = Tier1::new(Bounds {
            max_entries: 1,
            max_bytes: 1024,
            ..Bounds::default()
        });
        // Fill the single slot with a kept reply so spare entries cannot be retained.
        let r1 = settled(Value::Float(0.9), Instant::now());
        tier1.admit(key(1), &r1, Admission::Kept, None);

        let spare_key = Tier1Key::Token([77; 32]);
        let encoding = Arc::new(Encoding {
            ids: vec![9, 8, 7],
            offsets: vec![(0, 1), (1, 2), (2, 3)],
        });
        let Slot::Fill(fill) = tier1.slot(spare_key, Lifetime::Spare(SPARE_LIFETIME), None) else {
            panic!("first caller should claim the slot");
        };
        let tier1_ref = &tier1;
        std::thread::scope(|scope| {
            let expected = Arc::clone(&encoding);
            let waiter = scope.spawn(move || {
                match tier1_ref.slot(spare_key, Lifetime::Spare(SPARE_LIFETIME), None) {
                    Slot::Found(Tier1Value::TokenEncoding(found)) => Arc::ptr_eq(&found, &expected),
                    _ => false,
                }
            });
            // Wait deterministically until the peer has registered as a waiter on this fill.
            loop {
                let waiting = {
                    let store = tier1_ref
                        .store
                        .read()
                        .unwrap_or_else(PoisonError::into_inner);
                    store.inflight.get(&spare_key).is_some_and(|flight| {
                        !flight
                            .state
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .waiters
                            .is_empty()
                    })
                };
                if waiting {
                    break;
                }
                std::thread::yield_now();
            }
            fill.store(Tier1Value::TokenEncoding(Arc::clone(&encoding)), 120);
            assert!(
                waiter.join().expect("waiter finished"),
                "waiter must receive published encoding even when unretained"
            );
        });
        assert!(tier1.read_value(&spare_key).is_none());
        assert!(tier1.get(&key(1)).is_some());
    }

    #[test]
    fn oversized_kept_entry_does_not_evict_resident_entries() {
        let tier1 = Tier1::new(Bounds {
            max_entries: 2,
            max_bytes: 1024,
            ..Bounds::default()
        });
        // Fill both kept slots, then reject an oversized kept entry without evicting either.
        let k1 = Tier1Key::Token([34; 32]);
        let k2 = Tier1Key::Token([35; 32]);
        tier1.insert_value(k1, Tier1Value::TokenCount(1), 48, Lifetime::Kept);
        tier1.insert_value(k2, Tier1Value::TokenCount(2), 48, Lifetime::Kept);
        assert_eq!(tier1.len(), 2);
        tier1.insert_value(
            Tier1Key::Token([36; 32]),
            Tier1Value::TokenCount(3),
            2048,
            Lifetime::Kept,
        );
        assert!(tier1.read_value(&Tier1Key::Token([36; 32])).is_none());
        assert_eq!(tier1.len(), 2);
        assert!(tier1.read_value(&k1).is_some());
        assert!(tier1.read_value(&k2).is_some());
    }

    #[test]
    fn max_entries_enforces_exact_cap_and_reserves_spare_slice_under_warm_kept_churn() {
        let tier1 = Tier1::new(Bounds {
            max_entries: 300,
            max_bytes: 256 * 1024,
            ..Bounds::default()
        });
        // Fill kept well past max_entries=300; kept caps at 300 - (300 / 8) = 263, reserving 37
        // slots for spare entries.
        for i in 0u32..360 {
            let mut k = [0u8; 32];
            k[..4].copy_from_slice(&i.to_le_bytes());
            tier1.insert_value(
                Tier1Key::Token(k),
                Tier1Value::TokenCount(i as usize),
                48,
                Lifetime::Kept,
            );
        }
        assert_eq!(tier1.len(), 263);

        // Spare encodings must still be admitted and readable after warm kept churn, and total
        // resident entries must hit max_entries=300 exactly without exceeding it.
        for i in 0u32..50 {
            let mut k = [0xFFu8; 32];
            k[..4].copy_from_slice(&i.to_le_bytes());
            let sample = Arc::new(Encoding {
                ids: vec![i],
                offsets: vec![(0, 1)],
            });
            tier1.insert_value(
                Tier1Key::Token(k),
                Tier1Value::TokenEncoding(sample),
                64,
                Lifetime::Spare(SPARE_LIFETIME),
            );
            assert!(
                tier1.read_value(&Tier1Key::Token(k)).is_some(),
                "spare encoding {i} must remain readable under warm kept churn"
            );
        }
        assert_eq!(tier1.len(), 300);
    }

    #[test]
    fn an_offset_encoding_expires_after_five_minutes_even_when_read() {
        let tier1 = Tier1::new(Bounds::default());
        let key = Tier1Key::Token([97; 32]);
        let encoding = Arc::new(Encoding {
            ids: vec![1],
            offsets: vec![(0, 1)],
        });
        tier1.insert_value(
            key,
            Tier1Value::TokenEncoding(Arc::clone(&encoding)),
            64,
            Lifetime::Spare(SPARE_LIFETIME),
        );
        let mut dropped = DropBatch::for_tier(&tier1);
        let mut store = tier1.store.write().unwrap_or_else(PoisonError::into_inner);
        let Expiry::Fixed { since, .. } = store.peek(&key).expect("stored encoding").expiry else {
            panic!("an offset encoding keeps a fixed lifetime");
        };
        for seconds in [0, 290, 299, 300, 301] {
            let read = store.read_time(since + Duration::from_secs(seconds));
            let found = store.read(
                &key,
                read,
                |value| match value {
                    Tier1Value::TokenEncoding(found) => Some(Arc::ptr_eq(found, &encoding)),
                    _ => None,
                },
                &mut dropped,
            );
            assert_eq!(found, (seconds < 300).then_some(true), "at {seconds}s");
        }
    }

    #[test]
    fn expired_kept_entry_is_reclaimed_before_rejecting_spare_admission() {
        let bounds = Bounds {
            ttl: Duration::from_secs(4),
            max_entries: 1,
            max_bytes: 1024,
        };
        let mut store = Store::new(bounds);
        let at = store.origin;
        let kept = settled(Value::Float(0.9), at);
        let call = CallAdmission::new(&kept, ReplyLifetime::Sliding);
        let pending = PendingReclamation::new(bounds.max_bytes);
        let mut dropped = DropBatch::new(&pending, None);
        assert!(store.admit_call(
            Tier1Key::Call(key(1)),
            &call,
            store.read_time(at),
            &mut dropped
        ));

        // Spare admission reclaims the expired kept entry without waiting for a read.
        let spare_key = Tier1Key::Token([99; 32]);
        let at = at + bounds.ttl;
        let read = store.read_time(at);
        let sample = Arc::new(Encoding {
            ids: vec![1],
            offsets: vec![(0, 1)],
        });
        let entry = Entry::new(
            Tier1Value::TokenEncoding(sample),
            Expiry::new(read, Some((at, SPARE_LIFETIME))),
            0,
            Vec::new(),
        );
        assert!(store.insert(spare_key, entry, true, read, &mut dropped));
        assert!(store.read_newest(&spare_key, read).is_some());
    }

    #[test]
    fn busy_waiter_receives_published_value_when_retention_is_declined() {
        let tier1 = Tier1::new(Bounds {
            max_entries: 1,
            max_bytes: 1,
            ..Bounds::default()
        });
        let count_key = Tier1Key::Token([88; 32]);
        let Slot::Fill(fill) = tier1.slot(count_key, Lifetime::Kept, None) else {
            panic!("first caller should claim the slot");
        };
        let Slot::Busy(waiter) = tier1.slot(count_key, Lifetime::Kept, Some(Duration::ZERO)) else {
            panic!("second caller with zero timeout should receive Busy(waiter)");
        };
        std::thread::scope(|scope| {
            let handle = scope.spawn(move || waiter.wait());
            fill.store(Tier1Value::TokenCount(42), 16);
            assert!(matches!(
                handle.join().expect("waiter joined"),
                Some(Tier1Value::TokenCount(42))
            ));
        });
        assert!(tier1.read_value(&count_key).is_none());
    }

    #[test]
    fn saturated_hot_kept_table_maintains_cap_with_bounded_eviction() {
        let tier1 = Tier1::new(Bounds {
            max_entries: 64,
            max_bytes: 1024 * 1024,
            ..Bounds::default()
        });
        // kept_max_entries = 64 - 8 = 56. Fill and read all 56 kept slots.
        for i in 0u32..56 {
            let mut k = [0u8; 32];
            k[..4].copy_from_slice(&i.to_le_bytes());
            tier1.insert_value(
                Tier1Key::Token(k),
                Tier1Value::TokenCount(i as usize),
                48,
                Lifetime::Kept,
            );
            assert!(tier1.read_value(&Tier1Key::Token(k)).is_some());
        }
        assert_eq!(tier1.len(), 56);
        // Insert 200 more entries while keeping all residents hot; cap stays exact.
        for i in 56u32..256 {
            let mut k = [0u8; 32];
            k[..4].copy_from_slice(&i.to_le_bytes());
            tier1.insert_value(
                Tier1Key::Token(k),
                Tier1Value::TokenCount(i as usize),
                48,
                Lifetime::Kept,
            );
            assert!(tier1.read_value(&Tier1Key::Token(k)).is_some());
        }
        assert_eq!(tier1.len(), 56);
    }
}
