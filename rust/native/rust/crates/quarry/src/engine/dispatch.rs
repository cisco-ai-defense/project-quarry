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

//! Dispatch (S-B-13 to S-B-22): one rule binding's effects. Each
//! round of the binding's evaluation asks for its paid leaves in canonical order; the
//! dispatcher answers a settled reply, and otherwise admits the call or leaves it waiting:
//!
//! - prefix admission (S-B-15): a call is admitted only when every paid leaf before it this
//!   round was admitted, and fewer than its alias's window W of them are unsettled; a leaf
//!   asked after an unsettled one is unsettled itself (S-B-12);
//! - the cap (S-B-18, S-B-19): `max_model_calls` counts the distinct calls the binding asks
//!   for per alias, sent, joined or answered by the cache; a call past it is deferred while a
//!   leaf before it is unsettled, and once every leaf before it has settled it reads the stop
//!   `model_call_limit` without being sent;
//! - after the binding's deadline or the scan's cancellation, every unresolved ask reads that
//!   stop (S-B-24, S-B-28);
//! - a call its transport finds before admission to send nothing settles at once as a missing
//!   value, as an unsent reply: it is neither admitted nor counted (S-E-3).
//!
//! The calls admitted in a round are started after it by the scan engine. Billing (S-B-21,
//! S-B-22) is read from the calls the binding sent, their reported replies, and which replies
//! the binding read.

use crate::foundation::failure_type::FailureType;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::hash_map::Entry;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::OnceLock;
use std::sync::PoisonError;
use std::sync::Weak;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Instant;

use crate::services::effect::{Turn, TurnOrder};
use ahash::RandomState;
use indexmap::{IndexMap, IndexSet};
use smallvec::SmallVec;
use tokio::sync::Notify;
use tokio::sync::futures::OwnedNotified;

use super::call_policy::{
    AliasPolicy, CallPolicy, admits_reference, admits_speculation, estimate, is_tokenizer_op,
};
use super::report::WindowClassification;
use super::scan::Launch;
use super::scan::UsageKey;
use super::scan::guardrail::Input as GuardrailInput;
use super::scan::guardrail::Read as GuardrailRead;
use crate::engine::scan::Settled;
use crate::eval::effects::Answered;
use crate::eval::effects::Asked;
use crate::eval::effects::Effect;
use crate::eval::effects::Effects;
use crate::eval::effects::FoldAdmissions;
use crate::eval::effects::PendingAdmission;
use crate::eval::effects::ReadSite;
use crate::eval::effects::Request;
use crate::eval::effects::ScheduledRead;
use crate::eval::effects::ScopeCursor;
use crate::eval::effects::SpeculativeMember;
use crate::eval::value::TextBytes;
use crate::foundation::fault::FailedModelCall;
use crate::foundation::fault::Fault;
use crate::foundation::ir::{Cost, NodeId};
use crate::foundation::once::OnceMap;
use crate::foundation::once::Unfilled;
use crate::foundation::scheduling::Speculation;
use crate::load::Policy;
use crate::providers::request::Prepared;
use crate::providers::request::Request as ProviderRequest;
use crate::services::cache::Tier1;
use crate::services::call::Call;
use crate::services::call::CallKey;
use crate::services::call::Payload;
use crate::services::call::WindowDecoderKey;
use crate::services::conversation::Input;
use crate::services::effect::Alias;
use crate::services::effect::ApplicationCall;
use crate::services::effect::Attempt;
use crate::services::effect::PartialRead;
use crate::services::effect::Reply;
use crate::services::effect::ReplyFormat;
use crate::services::effect::ScoreCalibration;
use crate::services::effect::Services;
use crate::services::effect::Transport;
use crate::services::effect::UsageCount;
use crate::services::effect::VerdictNote;
use crate::services::flight::Slot;
use crate::services::json::Json;
use crate::services::value::Key;
use crate::services::value::Value;
use crate::services::value::WindowCut;
use crate::services::value::WindowPayload;
use crate::services::value::WindowReadSource;

/// The start order of one scan's provider calls (S-H-30): each call's [`Turn`] begins once
/// every call started before it has started or ended, so a call whose request takes time to
/// build (a host's builder, S-E-30) still starts in admission order, and a call that ends
/// before it waits (one that sends nothing) lets no later call pass an earlier one.
#[derive(Debug, Default)]
pub struct Turns {
    order: Arc<Order>,
    next: u64,
}

/// The turns of one scan that have passed.
#[derive(Debug, Default)]
struct Order {
    passed: Mutex<Passed>,
}

#[derive(Debug, Default)]
struct Passed {
    /// The first turn not yet passed: every turn before it has.
    front: u64,
    /// The turns after `front` that have passed.
    ahead: BTreeSet<u64>,
    /// Notifications for turns that had to wait for an earlier start.
    waiters: HashMap<u64, Arc<Notify>>,
}

impl Turns {
    /// Reserves the next call's place in this scan.
    pub fn turn(&mut self) -> Turn {
        let place = self.next;
        self.next += 1;
        Turn::ordered(self.order.clone(), place)
    }
}

impl TurnOrder for Order {
    fn wait_for(&self, place: u64) -> Option<OwnedNotified> {
        let mut passed = lock(&self.passed);
        if passed.front >= place {
            return None;
        }
        // Subscribe before releasing the lock so an immediate advance cannot be missed.
        Some(Arc::clone(passed.waiters.entry(place).or_default()).notified_owned())
    }

    fn started(&self, place: u64) {
        let mut guard = lock(&self.passed);
        let passed = &mut *guard;
        if place != passed.front {
            passed.ahead.insert(place);
            passed.waiters.remove(&place);
            return;
        }
        passed.front += 1;
        while passed.ahead.remove(&passed.front) {
            passed.front += 1;
        }
        let ready = passed.waiters.remove(&passed.front);
        drop(guard);
        if let Some(ready) = ready {
            ready.notify_waiters();
        }
    }
}

pub(crate) type BuildKey = (Arc<str>, CallKey);
pub(crate) type Built = Result<Arc<ProviderRequest>, Fault>;

pub(crate) struct Build {
    pub(crate) key: BuildKey,
    pub(crate) call: Call,
    pub(crate) prepared: Arc<Prepared>,
}

struct PreparationReader {
    ordinal: u32,
    scopes: SmallVec<[u32; 4]>,
}

struct QueuedBuild {
    build: Build,
    ordinal: u32,
    readers: SmallVec<[PreparationReader; 1]>,
    owed: bool,
}

/// One binding's dispatcher.
pub(crate) struct Dispatcher<'s> {
    services: &'s Services,
    call_policy: &'s CallPolicy,
    policy: &'s Policy,
    tier1: &'s Tier1,
    launch: &'s Launch,
    rule: &'s str,
    keeps_results: bool,
    /// `max_model_calls`, or `None` under `enforce_limits: false` (S-B-30).
    limit: Option<usize>,
    scan: u64,
    requests: &'s Requests,
    state: Arc<Mutex<State>>,
    has_preparations: AtomicBool,
    raw_classifier: Option<&'s std::sync::OnceLock<crate::services::effect::Kept>>,
}

/// Records calls started for this binding, including starts on an asynchronous waiter.
#[derive(Clone)]
pub(crate) struct Sending(Arc<Mutex<State>>, pub(crate) CallKey);

/// The attempts of one flight share a first submission and a reporting identity.
#[derive(Debug)]
pub(super) struct Submission {
    pub(super) id: u64,
    started: OnceLock<Instant>,
    pending_native: Mutex<Option<Instant>>,
    /// Preparing an attempt for a Tier 2 lookup is not a send.
    awaiting_shared: AtomicBool,
    shared_call: AtomicBool,
    finder_batch: AtomicU64,
    attempts: AtomicU64,
}

impl Submission {
    pub(super) fn new(fallback: Option<Instant>, awaiting_shared: bool) -> Arc<Self> {
        static NEXT_FLIGHT: AtomicU64 = AtomicU64::new(1);
        Arc::new(Self {
            id: NEXT_FLIGHT.fetch_add(1, Ordering::Relaxed),
            started: fallback.map_or_else(OnceLock::new, OnceLock::from),
            pending_native: Mutex::default(),
            awaiting_shared: AtomicBool::new(awaiting_shared),
            shared_call: AtomicBool::new(false),
            finder_batch: AtomicU64::new(0),
            attempts: AtomicU64::new(0),
        })
    }

    pub(super) fn sent_at(&self) -> Option<Instant> {
        self.started.get().copied().or_else(|| {
            let pending = lock(&self.pending_native);
            self.started.get().copied().or(*pending)
        })
    }

    pub(super) fn shared_call(&self) -> bool {
        self.shared_call.load(Ordering::Acquire)
    }
}

impl crate::services::execution::Flight for Submission {
    fn id(&self) -> u64 {
        self.id
    }

    fn submitted(&self) -> bool {
        self.sent_at().is_some() && !self.shared_call()
    }

    fn attempt_count(&self) -> u64 {
        self.attempts.load(Ordering::Relaxed)
    }

    fn shared_miss(&self) {
        self.awaiting_shared.store(false, Ordering::Release);
    }
}

struct LiveAttempt {
    alias: Arc<str>,
    operation: &'static str,
    record: crate::services::effect::AttemptRecord,
}

#[derive(Debug)]
struct AttemptRegistration {
    // The dispatch state owns the intervals and may itself retain a host Cancel.
    state: Weak<Mutex<State>>,
    alias: Arc<str>,
    operation: &'static str,
    flight: Arc<Submission>,
}

impl crate::services::effect::RegisterAttempt for AttemptRegistration {
    fn start(&self, tentative: bool) -> Option<crate::services::effect::AttemptRecord> {
        let start = Instant::now();
        if tentative {
            *lock(&self.flight.pending_native) = Some(start);
        } else {
            let _ = self.flight.started.set(start);
        }
        self.flight.attempts.fetch_add(1, Ordering::Relaxed);
        let state = self.state.upgrade()?;
        let record = crate::services::effect::AttemptRecord::new(start);
        lock(&state).attempts.push(LiveAttempt {
            alias: Arc::clone(&self.alias),
            operation: self.operation,
            record: record.clone(),
        });
        Some(record)
    }

    fn finish_native(&self, submitted: bool) {
        let mut pending = lock(&self.flight.pending_native);
        if let Some(start) = pending.take()
            && submitted
        {
            let _ = self.flight.started.set(start);
        }
    }

    fn mark_shared_call(&self) {
        self.flight.shared_call.store(true, Ordering::Relaxed);
    }

    fn sent_finder_batch(&self, batch: u64) {
        self.flight.finder_batch.store(batch, Ordering::Relaxed);
        self.flight.shared_call.store(false, Ordering::Release);
    }
}

pub(crate) type AttemptInterval = (Arc<str>, &'static str, Instant, Instant);

impl Sending {
    // A live attachment keeps its reservation through reply delivery.
    pub(super) fn joined_in_flight(&self) {
        lock(&self.0).joined_in_flight.insert(self.1);
    }

    pub(super) fn attempts(
        &self,
        alias: &Arc<str>,
        operation: &'static str,
        usage: Option<crate::services::accounting::FlightUsage>,
        flight: &Arc<Submission>,
        context: Option<crate::providers::ScanContext>,
    ) -> crate::services::effect::AttemptObserver {
        crate::services::effect::AttemptObserver::new(
            Arc::new(AttemptRegistration {
                state: Arc::downgrade(&self.0),
                alias: Arc::clone(alias),
                operation,
                flight: Arc::clone(flight),
            }),
            usage,
            context,
        )
    }

    pub(super) fn sent(
        &self,
        alias: &Arc<str>,
        flight: Arc<Submission>,
        finder: bool,
        attempt: Option<Attempt>,
        tokenizer: Option<Arc<Slot<Settled>>>,
    ) {
        let send = SendRecord {
            alias: Arc::clone(alias),
            flight,
            finder,
            attempt,
            tokenizer: tokenizer.map(TokenizerUsage::Sent),
        };
        let mut state = lock(&self.0);
        if let Some(previous) = state.sent.insert(self.1, send) {
            state.earlier_sends.push((self.1, previous));
        }
    }
}

impl crate::services::execution::Dispatch for Sending {
    fn key(&self) -> CallKey {
        self.1
    }

    fn unsent(&self) {
        uncount(&mut lock(&self.0), self.1);
    }

    fn shared_hit(&self, flight: u64) {
        let mut state = lock(&self.0);
        if state
            .sent
            .get(&self.1)
            .is_some_and(|send| send.flight.id == flight)
        {
            state.sent.remove(&self.1);
        }
    }
}

struct SendRecord {
    alias: Arc<str>,
    flight: Arc<Submission>,
    finder: bool,
    attempt: Option<Attempt>,
    tokenizer: Option<TokenizerUsage>,
}

/// The exact tokenizer flight this binding sent, or its reported reply after the phase ends.
enum TokenizerUsage {
    Sent(Arc<Slot<Settled>>),
    Reported(Settled),
}

impl SendRecord {
    fn sent_at(&self) -> Option<Instant> {
        if self.flight.awaiting_shared.load(Ordering::Acquire) {
            return None;
        }
        if let Some(attempt) = &self.attempt {
            return attempt.sent_at();
        }
        self.flight
            .sent_at()
            .filter(|_| !self.finder || !self.flight.shared_call())
    }

    fn usage_key(&self, scan: u64) -> UsageKey {
        let batch = self.flight.finder_batch.load(Ordering::Relaxed);
        if !self.finder || batch == 0 {
            UsageKey::Flight(self.flight.id)
        } else {
            UsageKey::Finder((scan, batch))
        }
    }

    fn reported_tokenizer_reply(&self) -> Option<&Settled> {
        match &self.tokenizer {
            Some(TokenizerUsage::Reported(reply)) => Some(reply),
            _ => None,
        }
    }
}

/// A call the binding asked for: its alias and key.
type Asking = Result<(Arc<str>, CallKeys, Arc<Call>), Fault>;

#[derive(Clone, Copy)]
pub(crate) struct CallKeys {
    /// The alias's admission and per-binding usage key.
    pub(crate) logical: CallKey,
    /// The content key for the shared result and the scan's pin.
    pub(crate) physical: CallKey,
}

/// A request as the evaluator asks it: the effect and its arguments.
type RequestKey = (Effect, Box<[Key]>);

/// A spans read: its call, alias, threshold, private window geometry and whether its
/// ordinary classifier input was structured.
type DecodeKey = (CallKey, Option<u64>, Option<WindowDecoderKey>, bool);

/// The exact classification replies rejected by a reader in this scan.
type RejectedClassifications = HashMap<(CallKey, usize), Settled>;

#[derive(Clone, Copy)]
struct CountedEntry {
    usage: CallKey,
    charged: bool,
    tokenizer: bool,
}

impl CountedEntry {
    fn of(keys: CallKeys, call: &Call) -> Self {
        let tokenizer = is_tokenizer_op(call.op);
        Self {
            usage: keys.physical,
            charged: !tokenizer,
            tokenizer,
        }
    }
}

type WindowClassifications = BTreeMap<Arc<str>, IndexMap<CallKey, WindowClassification>>;

struct WindowRead {
    // Keep the allocation live while the binding uses its address.
    payload: Arc<WindowPayload>,
    tokens: usize,
    source: Arc<WindowReadSource>,
}

fn sum_window_reads(cuts: IndexMap<usize, WindowRead>, input: &Input) -> (usize, usize) {
    if let Some((_, only)) = cuts.first().filter(|_| cuts.len() == 1) {
        return (only.tokens, only.source.chars(input));
    }
    // The same allocation is counted once. Distinct allocations can still contain the
    // same encoding and window ranges, even if their source texts differ.
    let mut seen = HashSet::with_capacity(cuts.len());
    cuts.into_values()
        .filter(|read| seen.insert(read.payload.cut.read_digest()))
        .fold((0, 0), |(tokens, chars), read| {
            (tokens + read.tokens, chars + read.source.chars(input))
        })
}

/// The scan's requests, each rendered and keyed once for all its bindings (PM-85): N rules
/// asking one model about one long conversation hash it once per scan, not once per rule. A
/// binding asking a request another binding is rendering waits for it rather than hashing the
/// same conversation again: rendered by both, the long benchmark's scans hashed about 1.75
/// times as much at the default pool as at one thread (P1, PM-166).
#[derive(Default)]
pub(crate) struct Requests {
    #[cfg(test)]
    pub(super) transcripts: AtomicU64,
    window_heads: super::window_heads::Reads,
    table: OnceMap<RequestKey, Asking>,
    /// Each spans read's spans, by call, alias and threshold bits: the spans reads of one
    /// request share its reply, and the scan decodes it once for each alias and threshold
    /// that reads it, for all its bindings (S-E-2, S-E-9, S-E-62).
    decoded: OnceMap<DecodeKey, Result<Value, Fault>>,
    rejected_classifications: Mutex<RejectedClassifications>,
    window_classifications: OnceLock<Mutex<WindowClassifications>>,
}

impl Requests {
    fn window_classification_read(
        &self,
        alias: &Arc<str>,
        model: &str,
        key: CallKey,
        settled: &Settled,
        scan: u64,
    ) {
        if settled.reply.unsent {
            return;
        }
        let Ok(Value::Json(Json::Array(windows), _)) = &settled.reply.answer else {
            return;
        };
        let cached = settled.starter != Some(scan);
        lock(self.window_classifications.get_or_init(Mutex::default))
            .entry(Arc::clone(alias))
            .or_default()
            .entry(key)
            .and_modify(|read| read.cached &= cached)
            .or_insert_with(|| WindowClassification {
                model: model.to_owned(),
                windows: Arc::clone(windows),
                cached,
            });
    }

    pub(crate) fn take_window_classifications(
        &self,
    ) -> BTreeMap<String, Vec<WindowClassification>> {
        let Some(reads) = self.window_classifications.get() else {
            return BTreeMap::new();
        };
        std::mem::take(&mut *lock(reads))
            .into_iter()
            .map(|(alias, reads)| (alias.to_string(), reads.into_values().collect()))
            .collect()
    }

    /// Releases the prepared requests after the final evidence pass.
    pub(crate) fn release_inputs(&self) {
        self.table.clear();
    }

    fn classification_read(&self, key: CallKey, settled: &Settled, accepted: bool) {
        if !accepted {
            lock(&self.rejected_classifications)
                .entry((key, settled.retained().identity()))
                .or_insert_with(|| settled.clone());
        }
    }

    /// A rejection leaves the answer pinned for this scan but discards the exact result
    /// from cross-scan reuse (S-H-12).
    pub(crate) fn discard_rejected_classifications(&self, tier1: &Tier1) {
        for ((key, _), settled) in lock(&self.rejected_classifications).drain() {
            tier1.discard_call(key, settled.retained());
            if let Some(shared_key) = settled.tier_key() {
                tier1.reject_shared(shared_key);
            }
        }
    }

    fn get(&self, key: &RequestKey, render: impl FnOnce() -> Asking) -> Asking {
        // Rendering is CPU work on a live thread that ends, so a wait needs no deadline. It
        // runs no pool work and asks for no request, so its filler never waits on another
        // claim or on its own cell.
        self.table
            .get_or_try_init(key, None, || match render() {
                Err(fault) if fault.is_stop() => Err(Err(fault)),
                value => Ok(value),
            })
            .unwrap_or_else(Unfilled::failure)
    }

    /// The spans of `key`, decoded by `decode` when no other binding is decoding them;
    /// otherwise waited for until the reading binding stops (`stopped`, asked about every
    /// configured wait slice). `None` once it stops first. A decode its own binding's stop ended stores
    /// nothing, so the next reader decodes the key again under its own deadline.
    fn decoded(
        &self,
        key: &DecodeKey,
        stopped: &dyn Fn() -> bool,
        decode: impl FnOnce() -> Option<Result<Value, Fault>>,
    ) -> Option<Result<Value, Fault>> {
        let poll = crate::config::timing().wait_slice;
        let mut decode = Some(decode);
        loop {
            // A decoder runs on its adapter's loop, which runs no pool work and asks for no
            // request, so a waiter waits for live work.
            let decoding = || decode.take().and_then(|decode| decode()).ok_or(());
            match self
                .decoded
                .get_or_try_init(key, Some(Instant::now() + poll), decoding)
            {
                Ok(decoded) => return Some(decoded),
                Err(Unfilled::Failed(())) => return None,
                Err(Unfilled::TimedOut) if stopped() => return None,
                Err(Unfilled::TimedOut) => {}
            }
        }
    }
}

#[derive(Default)]
struct State {
    /// Each request the binding asked, as the scan's [`Requests`] keyed it. Equal requests
    /// of two bindings hold separate values, such as each binding's own window cut, so a
    /// lookup in the scan's table compares them whole; the binding's own values match its
    /// keys here by pointer, and the table is read once per request and binding (PM-166).
    asked: HashMap<RequestKey, Asking>,
    /// The replies that reached the binding.
    replies: HashMap<CallKey, Settled>,
    /// Admitted calls not answered yet. Spare-only calls have no failure provenance.
    waiting: HashMap<CallKey, Option<(FailedModelCall, CallKey)>>,
    /// The distinct calls asked by this binding, by alias (S-B-18). Charged entries count
    /// toward `max_model_calls`; tokenizer requests are exempt. A call its transport finds to
    /// send nothing before admission is never counted (`Dispatcher::settled_unsent`); one whose
    /// emptiness only its attempt finds, a host builder's, leaves it when its reply arrives
    /// ([`Reply::unsent`]).
    counted: BTreeMap<Arc<str>, BTreeMap<CallKey, CountedEntry>>,
    /// The binding is reading window positions after its verdict.
    placing_windows: bool,
    /// Number of charged (`entry.charged == true`) entries in `counted` per alias, maintained in
    /// O(1) so cap checks do not scan exempt tokenizer entries.
    charged: HashMap<Arc<str>, usize>,
    /// The charged calls counted before the explanation pass began, by alias, a subset of
    /// `counted`: the pass has its own allowance (S-G-40).
    base: BTreeMap<Arc<str>, BTreeSet<CallKey>>,
    /// The calls this binding sent itself, with when each started (S-B-21).
    sent: HashMap<CallKey, SendRecord>,
    /// Reissued calls have a new physical flight even under the same binding and key.
    earlier_sends: Vec<(CallKey, SendRecord)>,
    attempts: Vec<LiveAttempt>,
    usage_replies: BTreeMap<CallKey, crate::services::accounting::FlightUsage>,
    /// The replies its evaluation read as settled values (S-B-22).
    read: HashSet<CallKey>,
    /// The input of each window cut the binding asked to classify or read spans from.
    window_reads: BTreeMap<String, IndexMap<usize, WindowRead>>,
    /// Physical call keys read as settled replies by this binding, in evaluation order, for
    /// canonical end-of-scan tier 1 admission (S-H-1, S-H-10, S-H-17).
    reads: Vec<CallKey>,
    guardrail_reads: BTreeMap<(CallKey, crate::tokens::cache::Key), BindingGuardrailRead>,
    finders: FinderState,
    /// The binding’s host conversions by call and alias, so another round can reuse the read.
    application_reads: HashMap<CallKey, Result<Value, Fault>>,
    /// Already admitted chunk calls whose replies the verdict evidence is waiting to project.
    score_evidence_waits: Option<HashSet<CallKey>>,
    cache_failures: HashMap<CallKey, Fault>,
    /// The calls it still waited for when a deadline or a cancellation stopped it: never
    /// `speculative_unused`, since no decision made them irrelevant (S-B-22).
    cut: HashSet<CallKey>,
    /// Calls admitted this round, to start.
    admitted: Vec<AdmittedCall>,
    /// Host builder work requested by this binding, outside the model-call budget.
    builds: HashMap<BuildKey, Option<Built>>,
    build_queue: Vec<QueuedBuild>,
    /// Preparations reached this round with first claim on their alias's available calls.
    classifiers: HashSet<BuildKey>,
    /// The stop every unresolved ask reads.
    stop: Option<Fault>,
    /// The binding's current deadline and its stop (S-B-26).
    deadline: Option<(Instant, Fault)>,
    /// Admission decisions in the current round, in the order the walk reached them.
    admissions: Vec<AdmissionRecord>,
    /// Binding-local sequence of logical admissions, retained across rounds so a memo hit
    /// keeps its original position even when the evaluator visits it in a different order.
    committed_admissions: HashMap<CallKey, u32>,
    #[cfg(test)]
    logical_admissions: HashSet<CallKey>,
    physical_admissions: HashMap<CallKey, u32>,
    joined_in_flight: HashSet<CallKey>,
    /// The paths that still account for each physical send. A send can be joined again
    /// after its last path is dropped, until the prefix consumes its reply.
    unreleased_sends: Vec<Option<LiveSend>>,
    /// Live reservations, indexed by stable fold occurrence. Scope zero is the root.
    scope_sends: HashMap<u32, ScopeSends, RandomState>,
    // Retained visits are valid until a projection leaves or a local window can join a
    // previously unavailable request. Ordinary replies do neither while behind the prefix.
    speculation_watches: HashMap<CallKey, HashSet<u32>>,
    /// Starts counting when the first speculative member takes a checkpoint.
    speculation_changes: Option<usize>,
    #[cfg(test)]
    first_admissions: Option<Vec<AdmissionRecord>>,
    first_unsettled: Option<u32>,
    /// A hold can stop the settled prefix without affecting admission or call attribution.
    first_release_hold: Option<u32>,
    /// Interned for the lifetime of this binding. Records only keep the index.
    admission_aliases: IndexSet<Arc<str>>,
    /// Whether this walk has an unresolved request.
    unsettled: bool,
    /// Number of surrounding fold operands being read after an unknown operand.
    unknown_predecessors: usize,
    root: Scope,
    scopes: Vec<Scope>,
    /// Whether the asks are spare: the remaining operands of a fold a settled paid leaf just
    /// decided, offered to the window as the window offered them while that leaf was
    /// unsettled (S-B-15: a call is admitted once every leaf up to W before it has resolved
    /// without deciding).
    spare: bool,
    spare_split: Option<SpareSplit>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SpareSplit {
    OfferingPeers,
    PreparingPeer,
}

impl State {
    fn preparation_reader(&self, ordinal: u32) -> PreparationReader {
        PreparationReader {
            ordinal,
            scopes: self
                .scopes
                .iter()
                .filter_map(|scope| scope.cursor.map(|at| at.scope))
                .collect(),
        }
    }

    fn retire_preparations(&mut self, scope: Option<u32>) -> bool {
        let mut retired = SmallVec::<[u32; 4]>::new();
        let drops =
            |reader: &PreparationReader| scope.is_none_or(|scope| reader.scopes.contains(&scope));
        self.build_queue.retain_mut(|queued| {
            if queued.owed {
                return true;
            }
            let starting = retired.len();
            queued.readers.retain(|reader| {
                let drop = drops(reader);
                if drop {
                    retired.push(reader.ordinal);
                }
                !drop
            });
            if !queued.readers.is_empty() {
                retired.truncate(starting);
                return true;
            }
            retired.push(queued.ordinal);
            let key = &queued.build.key;
            self.builds.remove(key);
            self.classifiers.remove(key);
            false
        });
        self.finders.queued_preflight.retain(|reader| {
            let drop = drops(reader);
            if drop {
                retired.push(reader.ordinal);
            }
            !drop
        });
        if retired.is_empty() {
            return false;
        }
        for scope in std::iter::once(&mut self.root).chain(&mut self.scopes) {
            for window in [&mut scope.regular, &mut scope.owed] {
                if window.blocked.is_some_and(|at| retired.contains(&at)) {
                    window.blocked = None;
                }
                if window
                    .preparation
                    .is_some_and(|(at, _)| retired.contains(&at))
                {
                    window.preparation = None;
                }
            }
        }
        if self.first_unsettled.is_some_and(|at| retired.contains(&at))
            && !self.unsettled
            && self.waiting.is_empty()
            && self.finders.preflight().is_none()
            && self.builds.values().all(Option::is_some)
        {
            self.first_unsettled = None;
            return true;
        }
        false
    }

    fn take_read_totals(
        &mut self,
        input: &Input,
    ) -> (BTreeMap<String, UsageCount>, BTreeMap<String, usize>) {
        let mut read_tokens = BTreeMap::<String, UsageCount>::new();
        let mut read_chars = BTreeMap::new();
        for (alias, cuts) in std::mem::take(&mut self.window_reads) {
            let (tokens, chars) = sum_window_reads(cuts, input);
            read_tokens.insert(alias.clone(), UsageCount::from(tokens as u64));
            read_chars.insert(alias, chars);
        }
        let mut inputs = HashSet::new();
        for ((_, input), read) in &self.guardrail_reads {
            if read.accepted
                && let Some(count) = read.count.tokens()
                && inputs.insert((read.alias.as_ref(), *input))
            {
                let total = read_tokens.entry(read.alias.to_string()).or_default();
                *total = total.plus(&UsageCount::from(count as u64));
            }
        }
        (read_tokens, read_chars)
    }

    fn record_attempts(&self, cutoff: Instant, attempts: &mut Vec<AttemptInterval>) {
        attempts.extend(
            self.attempts
                .iter()
                .filter(|attempt| attempt.record.start <= cutoff)
                .map(|attempt| {
                    let end = attempt
                        .record
                        .end
                        .get()
                        .copied()
                        .map_or(cutoff, |end| end.min(cutoff));
                    (
                        Arc::clone(&attempt.alias),
                        attempt.operation,
                        attempt.record.start,
                        end,
                    )
                }),
        );
    }

    fn deadline(&self) -> Option<Instant> {
        self.deadline.as_ref().map(|(at, _)| *at)
    }

    fn stop_at(&self, now: Instant) -> Option<&Fault> {
        self.stop.as_ref().or_else(|| {
            self.deadline
                .as_ref()
                .and_then(|(at, stop)| (now >= *at).then_some(stop))
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HoldReason {
    Window,
    Prefix,
    Cap,
    Build,
    ClassifierPrep,
    FinderPreflight,
    DataDependency,
    SettledBehindPrefix,
    Speculation,
    AnswersOnly,
    Stop,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Decision {
    Settled,
    Admitted,
    Joined,
    Owed,
    Held(HoldReason),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum AdmissionKind {
    Finder,
    Paid,
    Tokenizer,
    Dependency,
    // A memo replay can restore a mix of finder and paid places as one count.
}

#[derive(Clone, Copy)]
pub(super) struct AdmissionRecord {
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "phase 3 will consume walk ordinals")
    )]
    ordinal: u32,
    key: Option<CallKey>,
    committed: Option<u32>,
    alias: Option<u32>,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "phase 3 will consume occurrence kinds")
    )]
    kind: AdmissionKind,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "phase 3 will consume gate decisions")
    )]
    decision: Decision,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "phase 3 will consume mandatory reads")
    )]
    mandatory: bool,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "phase 3 will consume wake ordinals")
    )]
    wake: Option<u32>,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "phase 3 will consume evaluator sites")
    )]
    site: Option<NodeId>,
}

#[cfg(test)]
impl AdmissionRecord {
    pub(super) fn admitted(&self) -> bool {
        self.decision == Decision::Admitted
    }

    pub(super) fn mandatory(&self) -> bool {
        self.mandatory
    }

    pub(super) fn site(&self) -> Option<NodeId> {
        self.site
    }

    pub(super) fn is_tokenizer(&self) -> bool {
        self.kind == AdmissionKind::Tokenizer
    }

    pub(super) fn lacks_tokenizer_site(&self) -> bool {
        self.is_tokenizer() && self.site.is_none()
    }

    pub(super) fn held_at_window(&self) -> Option<(u32, Option<u32>)> {
        (self.decision == Decision::Held(HoldReason::Window)).then_some((self.ordinal, self.wake))
    }
}

#[derive(Clone, Copy)]
struct ReadOccurrence<'a> {
    request: AdmissionRequest<'a>,
    physical: &'a CallKey,
    call: &'a Call,
    mode: crate::services::effect::Mode,
    rate: f64,
    admit: bool,
    finder_search: bool,
    binding_limit: Option<usize>,
    speculation: Option<Speculation>,
}

pub(super) struct AdmittedCall {
    pub(super) keys: CallKeys,
    pub(super) call: Arc<Call>,
    /// A paid site whose start priority may change independently of its commitment.
    pub(super) rank_site: Option<NodeId>,
}

impl AdmittedCall {
    fn new(keys: CallKeys, call: Arc<Call>, rank_site: Option<NodeId>) -> Self {
        Self {
            keys,
            call,
            rank_site,
        }
    }
}

impl ReadOccurrence<'_> {
    fn rank_site(&self, state: &State) -> Option<NodeId> {
        self.request.site.filter(|_| {
            self.binding_limit.is_none()
                && self.request.kind == AdmissionKind::Paid
                && !state.scopes.iter().any(Scope::is_split)
        })
    }

    fn call_limit(&self) -> Option<usize> {
        self.binding_limit
            .filter(|_| self.request.kind != AdmissionKind::Tokenizer)
    }

    fn waiting_call(&self, required: bool) -> (FailedModelCall, CallKey) {
        (
            FailedModelCall {
                alias: Arc::clone(self.request.alias),
                stage: self.request.operation,
                required,
            },
            *self.physical,
        )
    }
}

#[derive(Clone, Copy)]
struct AdmissionRequest<'a> {
    key: CallKey,
    alias: &'a Arc<str>,
    kind: AdmissionKind,
    site: Option<NodeId>,
    operation: &'static str,
    width: usize,
}

enum ReadGate {
    Reply(Settled),
    Held,
    Pending,
    Admit(bool),
    Owed,
    Cap(usize),
    Stopped(Box<Fault>),
}

const ROOT_CURSOR: ScopeCursor = ScopeCursor {
    scope: 0,
    member: 0,
    split: false,
};

/// A send usually has one path. Shared reads can add any number without a linear scan.
#[derive(Default)]
enum SendPaths {
    #[default]
    Empty,
    One(ScopeCursor),
    Shared(Box<IndexSet<ScopeCursor>>),
}

impl SendPaths {
    fn insert(&mut self, leaf: ScopeCursor) -> bool {
        match self {
            Self::Empty => {
                *self = Self::One(leaf);
                true
            }
            Self::One(current) if *current == leaf => false,
            Self::One(current) => {
                *self = Self::Shared(Box::new(IndexSet::from([*current, leaf])));
                true
            }
            Self::Shared(paths) => paths.insert(leaf),
        }
    }

    fn remove(&mut self, leaf: ScopeCursor) {
        match self {
            Self::One(current) if *current == leaf => *self = Self::Empty,
            Self::Shared(paths) => assert!(paths.swap_remove(&leaf), "a charged path"),
            _ => unreachable!("a charged path"),
        }
    }

    fn iter(&self) -> impl Iterator<Item = ScopeCursor> + '_ {
        let (first, shared) = match self {
            Self::Empty => (None, None),
            Self::One(leaf) => (Some(*leaf), None),
            Self::Shared(paths) => (None, Some(paths.iter().copied())),
        };
        first.into_iter().chain(shared.into_iter().flatten())
    }

    fn is_empty(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::One(_) => false,
            Self::Shared(paths) => paths.is_empty(),
        }
    }
}

#[derive(Default)]
struct LiveSend {
    paths: SendPaths,
    settled: bool,
}

struct WindowSend {
    width: usize,
    settled: bool,
    owner: u32,
    shared: BTreeSet<u32>,
}

#[derive(Default)]
struct MemberSends {
    /// Most members have only one physical send. Keep its paths inline.
    first: Option<(u32, SendPaths)>,
    more: HashMap<u32, SendPaths, RandomState>,
    charged: usize,
}

impl MemberSends {
    /// Whether the member gained its first path to this physical send.
    fn project(&mut self, slot: u32, leaf: ScopeCursor) -> bool {
        if let Some((first, paths)) = &mut self.first {
            if *first == slot {
                paths.insert(leaf);
                return false;
            }
        } else if self.more.is_empty() {
            self.first = Some((slot, SendPaths::One(leaf)));
            return true;
        }
        match self.more.entry(slot) {
            Entry::Occupied(mut paths) => {
                paths.get_mut().insert(leaf);
                false
            }
            Entry::Vacant(paths) => {
                paths.insert(SendPaths::One(leaf));
                true
            }
        }
    }

    /// Whether the member lost its final path to this physical send.
    fn unproject(&mut self, slot: u32, leaf: ScopeCursor) -> bool {
        if let Some((first, paths)) = &mut self.first
            && *first == slot
        {
            paths.remove(leaf);
            if paths.is_empty() {
                self.first = None;
                return true;
            }
            return false;
        }
        let paths = self.more.get_mut(&slot).expect("a projected send");
        paths.remove(leaf);
        if paths.is_empty() {
            self.more.remove(&slot);
            return true;
        }
        false
    }

    fn paths(&self) -> impl Iterator<Item = (u32, ScopeCursor)> + '_ {
        self.first
            .iter()
            .map(|(slot, paths)| (slot, paths))
            .chain(self.more.iter())
            .flat_map(|(&slot, paths)| paths.iter().map(move |path| (slot, path)))
    }

    fn is_empty(&self) -> bool {
        self.first.is_none() && self.more.is_empty()
    }
}

/// Coalesced half-open ranges of members that only offered already projected work.
#[derive(Default)]
struct RetainedMembers(BTreeMap<u32, u32>);

impl RetainedMembers {
    fn end(&self, member: u32) -> Option<u32> {
        self.0
            .range(..=member)
            .next_back()
            .and_then(|(_, &end)| (member < end).then_some(end))
    }

    fn insert(&mut self, member: u32) {
        let mut from = member;
        if let Some((&start, &end)) = self.0.range(..=member).next_back() {
            if member < end {
                return;
            }
            if member == end {
                self.0.remove(&start);
                from = start;
            }
        }
        let end = self.0.remove(&(member + 1)).unwrap_or(member + 1);
        self.0.insert(from, end);
    }

    fn remove(&mut self, member: u32) {
        if let Some((&start, &end)) = self.0.range(..=member).next_back()
            && member < end
        {
            self.0.remove(&start);
            if start < member {
                self.0.insert(start, member);
            }
            if member + 1 < end {
                self.0.insert(member + 1, end);
            }
        }
    }
}

struct ScopeSends {
    parent: Option<ScopeCursor>,
    members: HashMap<u32, MemberSends, RandomState>,
    sends: HashMap<u32, WindowSend, RandomState>,
    primary_width: (usize, usize),
    other_widths: BTreeMap<usize, usize>,
    charged_members: usize,
    pending: usize,
    retained: RetainedMembers,
    frontier: Option<(CallKey, CallKey)>,
}

impl ScopeSends {
    fn new(parent: Option<ScopeCursor>) -> Self {
        Self {
            parent,
            members: HashMap::default(),
            sends: HashMap::default(),
            primary_width: (0, 0),
            other_widths: BTreeMap::new(),
            charged_members: 0,
            pending: 0,
            retained: RetainedMembers::default(),
            frontier: None,
        }
    }

    fn project(&mut self, member: u32, slot: u32, width: usize, leaf: ScopeCursor, settled: bool) {
        let places = self.members.entry(member).or_default();
        if !places.project(slot, leaf) {
            return;
        }
        match self.sends.entry(slot) {
            Entry::Occupied(mut send) => {
                send.get_mut().shared.insert(member);
            }
            Entry::Vacant(send) => {
                send.insert(WindowSend {
                    owner: member,
                    width,
                    shared: BTreeSet::new(),
                    settled,
                });
                self.pending += usize::from(!settled);
                let (primary, count) = &mut self.primary_width;
                if *primary == width || (*count == 0 && self.other_widths.is_empty()) {
                    *primary = width;
                    *count += 1;
                } else {
                    *self.other_widths.entry(width).or_default() += 1;
                }
                self.charged_members += usize::from(places.charged == 0);
                places.charged += 1;
            }
        }
    }

    fn unproject(&mut self, member: u32, slot: u32, leaf: ScopeCursor) {
        self.retained.remove(member);
        let places = self.members.get_mut(&member).expect("a projected member");
        if !places.unproject(slot, leaf) {
            return;
        }
        let send = self.sends.get_mut(&slot).expect("a projected send");
        if send.owner == member {
            places.charged -= 1;
            self.charged_members -= usize::from(places.charged == 0);
            if let Some(next) = send.shared.pop_first() {
                send.owner = next;
                let owner = self.members.get_mut(&next).expect("a sharing member");
                self.charged_members += usize::from(owner.charged == 0);
                owner.charged += 1;
            } else {
                let width = send.width;
                self.pending -= usize::from(!send.settled);
                self.sends.remove(&slot);
                let (primary, count) = &mut self.primary_width;
                if *primary == width {
                    *count -= 1;
                } else {
                    let count = self
                        .other_widths
                        .get_mut(&width)
                        .expect("a projected width");
                    *count -= 1;
                    if *count == 0 {
                        self.other_widths.remove(&width);
                    }
                }
            }
        } else {
            send.shared.remove(&member);
        }
        if self.members[&member].is_empty() {
            self.members.remove(&member);
        }
    }

    fn charged(&self, member: u32) -> usize {
        self.members.get(&member).map_or(0, |places| places.charged)
    }

    fn cohort_width(&self, width: usize, head: bool) -> usize {
        if head {
            let (primary, count) = self.primary_width;
            let width = if count > 0 { width.max(primary) } else { width };
            self.other_widths
                .last_key_value()
                .map_or(width, |(&live, _)| width.max(live))
        } else {
            width
        }
    }
}

/// The prefix and the deciding member of one walk through a fold occurrence.
#[derive(Default)]
struct ScopeWindow {
    first_unsettled: Option<u32>,
    blocked: Option<u32>,
    deciding: Option<u32>,
    preparation: Option<(u32, ScopeCursor)>,
}

/// The active occurrence of a fold. A member gets one place even when several descendants
/// send, and an inner window never changes any sibling scope's places.
#[derive(Default)]
struct Scope {
    cursor: Option<ScopeCursor>,
    regular: ScopeWindow,
    owed: ScopeWindow,
}

impl Scope {
    fn window(&self, spare: bool) -> &ScopeWindow {
        if spare { &self.owed } else { &self.regular }
    }

    fn window_mut(&mut self, spare: bool) -> &mut ScopeWindow {
        if spare {
            &mut self.owed
        } else {
            &mut self.regular
        }
    }

    fn is_split(&self) -> bool {
        self.cursor.is_some_and(|cursor| cursor.split)
    }
}

impl State {
    fn head_admission(&self) -> Option<&AdmissionRecord> {
        self.admissions.get(self.first_unsettled? as usize)
    }

    fn next_ordinal(&self) -> u32 {
        u32::try_from(self.admissions.len()).expect("admission ordinal fits in u32")
    }

    fn shared_admission(&self, physical: &CallKey) -> Option<u32> {
        self.physical_admissions
            .get(physical)
            .copied()
            .filter(|&slot| self.unreleased_sends[slot as usize].is_some())
    }

    fn send_slot(&self, logical: &CallKey, physical: &CallKey) -> Option<u32> {
        self.committed_admissions
            .get(logical)
            .copied()
            .or_else(|| self.shared_admission(physical))
    }

    fn reserve_send(&mut self, key: CallKey, physical: CallKey, width: usize, shared: Option<u32>) {
        self.wake_frontiers(key);
        self.wake_frontiers(physical);
        if let Some(slot) = shared {
            self.project_send(slot, width);
            return;
        }
        let Entry::Vacant(entry) = self.committed_admissions.entry(key) else {
            return;
        };
        let slot =
            u32::try_from(self.unreleased_sends.len()).expect("committed admission fits in u32");
        self.unreleased_sends.push(Some(LiveSend::default()));
        entry.insert(slot);
        self.physical_admissions.insert(physical, slot);
        self.project_send(slot, width);
    }

    // Each scope counts a physical send once. Record all the paths that use it so
    // retiring one member leaves the send available to any other live member.
    fn project_send(&mut self, slot: u32, width: usize) {
        let leaf = if self.scopes.is_empty() {
            ROOT_CURSOR
        } else {
            let Some(leaf) = self
                .scopes
                .iter()
                .rev()
                .find(|scope| !scope.is_split())
                .and_then(|scope| scope.cursor)
            else {
                return;
            };
            leaf
        };
        let Some(send) = &mut self.unreleased_sends[slot as usize] else {
            return;
        };
        if !send.paths.insert(leaf) {
            return;
        }
        let settled = send.settled;
        if leaf == ROOT_CURSOR {
            self.scope_sends
                .entry(0)
                .or_insert_with(|| ScopeSends::new(None))
                .project(0, slot, width, leaf, settled);
            return;
        }
        let mut parent = None;
        for scope in &self.scopes {
            if scope.is_split() {
                continue;
            }
            let cursor = scope.cursor.expect("an active fold");
            self.scope_sends
                .entry(cursor.scope)
                .or_insert_with(|| ScopeSends::new(parent))
                .project(cursor.member, slot, width, leaf, settled);
            parent = Some(cursor);
        }
    }

    // A held leaf is visited normally when its fold is active. Its ancestors may have
    // retained that visit, though, since the blocker did not pass their charged member.
    fn watch_frontier(&mut self, scope: u32, logical: CallKey, physical: CallKey) {
        let Some(sends) = self.scope_sends.get(&scope) else {
            return;
        };
        if sends.parent.is_none() || sends.frontier == Some((logical, physical)) {
            return;
        }
        if sends.frontier.is_some() {
            self.dirty_frontier(scope);
        }
        self.forget_frontier(scope);
        self.scope_sends
            .get_mut(&scope)
            .expect("watched scope")
            .frontier = Some((logical, physical));
        for key in [logical, physical] {
            self.speculation_watches
                .entry(key)
                .or_default()
                .insert(scope);
        }
    }

    fn forget_frontier(&mut self, scope: u32) {
        let Some((logical, physical)) = self
            .scope_sends
            .get_mut(&scope)
            .and_then(|sends| sends.frontier.take())
        else {
            return;
        };
        for key in [logical, physical] {
            if let Entry::Occupied(mut watchers) = self.speculation_watches.entry(key) {
                watchers.get_mut().remove(&scope);
                if watchers.get().is_empty() {
                    watchers.remove();
                }
            }
        }
    }

    fn wake_frontiers(&mut self, key: CallKey) {
        let Some(watchers) = self.speculation_watches.remove(&key) else {
            return;
        };
        for scope in watchers {
            self.dirty_frontier(scope);
            self.forget_frontier(scope);
        }
    }

    fn dirty_frontier(&mut self, scope: u32) {
        self.speculation_changed();
        let mut parent = self.scope_sends.get(&scope).and_then(|sends| sends.parent);
        while let Some(cursor) = parent {
            // A settled ancestor can already have dropped its table along with its range.
            let Some(ancestor) = self.scope_sends.get_mut(&cursor.scope) else {
                break;
            };
            ancestor.retained.remove(cursor.member);
            parent = ancestor.parent;
        }
    }

    fn can_release(&self) -> bool {
        !self.spare && self.first_release_hold.is_none() && self.first_unsettled.is_none()
    }

    fn speculation_changed(&mut self) {
        if let Some(changes) = &mut self.speculation_changes {
            *changes += 1;
        }
    }

    fn settle_scope(&mut self, scope_id: u32, member: Option<u32>) {
        if !self.can_release() {
            return;
        }
        let Some(scope) = self.scope_sends.get(&scope_id) else {
            return;
        };
        let mut paths = Vec::new();
        let mut add = |sends: &MemberSends| paths.extend(sends.paths());
        if let Some(member) = member {
            if let Some(sends) = scope.members.get(&member) {
                add(sends);
            }
        } else {
            scope.members.values().for_each(add);
        }
        for (slot, leaf) in paths {
            let send = self.unreleased_sends[slot as usize]
                .as_mut()
                .expect("a charged send");
            send.paths.remove(leaf);
            self.unproject_path(slot, leaf);
        }
        // Keep the tables of an active fold for the next admission in that fold.
        if member.is_none() {
            if !self.speculation_watches.is_empty() {
                self.forget_frontier(scope_id);
            }
            self.scope_sends.remove(&scope_id);
        }
    }

    fn unproject_path(&mut self, slot: u32, leaf: ScopeCursor) {
        self.speculation_changed();
        let mut next = Some(leaf);
        while let Some(cursor) = next {
            let scope = self
                .scope_sends
                .get_mut(&cursor.scope)
                .expect("a charged scope");
            scope.unproject(cursor.member, slot, leaf);
            next = scope.parent;
            if scope.frontier.is_some() && scope.sends.is_empty() {
                self.forget_frontier(cursor.scope);
            }
        }
    }

    fn settle_send(&mut self, key: CallKey) {
        let Some(&slot) = self.committed_admissions.get(&key) else {
            return;
        };
        let Some(send) = &mut self.unreleased_sends[slot as usize] else {
            return;
        };
        if std::mem::replace(&mut send.settled, true) {
            return;
        }
        for leaf in send.paths.iter() {
            let mut next = Some(leaf);
            while let Some(cursor) = next {
                let scope = self
                    .scope_sends
                    .get_mut(&cursor.scope)
                    .expect("a charged scope");
                let projected = scope.sends.get_mut(&slot).expect("a charged send");
                if std::mem::replace(&mut projected.settled, true) {
                    break;
                }
                scope.pending -= 1;
                next = scope.parent;
            }
        }
    }

    fn release_slot(&mut self, slot: u32) {
        if let Some(send) = self.unreleased_sends[slot as usize].take() {
            for leaf in send.paths.iter() {
                self.unproject_path(slot, leaf);
            }
        }
    }

    fn forget_send(&mut self, key: CallKey) {
        if let Some(slot) = self.committed_admissions.remove(&key) {
            self.release_slot(slot);
        }
    }

    fn mark_unsettled(&mut self) {
        let ordinal = self.next_ordinal();
        if self.scopes.is_empty() {
            self.root
                .window_mut(self.spare)
                .first_unsettled
                .get_or_insert(ordinal);
        } else {
            for scope in &mut self.scopes {
                scope
                    .window_mut(self.spare)
                    .first_unsettled
                    .get_or_insert(ordinal);
            }
        }
        if !self.spare {
            self.unsettled = true;
        }
    }

    fn scope_blocker(&self) -> Option<u32> {
        self.root.window(self.spare).blocked.or_else(|| {
            self.scopes.iter().find_map(|scope| {
                let window = scope.window(self.spare);
                window
                    .blocked
                    .or_else(|| window.preparation.map(|(at, _)| at))
            })
        })
    }

    /// Earlier peers may prepare together, but admission keeps their source order.
    fn preparation_blocker(&self) -> Option<u32> {
        self.root.window(self.spare).blocked.or_else(|| {
            self.scopes.iter().find_map(|scope| {
                let window = scope.window(self.spare);
                window.blocked.or_else(|| {
                    let (at, group) = window.preparation?;
                    let next_peer = self.scopes.iter().any(|scope| {
                        scope.cursor.is_some_and(|cursor| {
                            cursor.scope == group.scope && cursor.member != group.member
                        })
                    });
                    (!next_peer).then_some(at)
                })
            })
        })
    }

    fn preparation_room(&mut self, width: usize, blocker: Option<u32>) -> Result<(), HoldReason> {
        if blocker.is_some() {
            return Err(HoldReason::Prefix);
        }
        if let Err(blocked) = self.scope_window(width) {
            self.block_window(blocked, self.next_ordinal());
            return Err(HoldReason::Window);
        }
        Ok(())
    }

    /// Outstanding peers keep their places even if this walk starts new work before visiting
    /// them. Within a fold, descendant sends only charge their containing member.
    fn scope_window(&self, width: usize) -> Result<(), Option<usize>> {
        // A newly exposed mandatory head may use capacity in the cohort already admitted
        // at a wider width. Otherwise the later replies would wait for a head that cannot
        // start until those same replies enter the prefix.
        let head = !self.spare && self.first_unsettled.is_none();
        // Shared sends can leave a newly reachable head behind a full cohort of later
        // members. Wait for that whole cohort before reusing its capacity for the head.
        // Its places remain charged, so no sibling can bypass the settled prefix.
        let head_can_reuse = |sends: &ScopeSends| self.can_release() && sends.pending == 0;
        let root_spare = usize::from(self.spare && self.scopes.is_empty());
        if self
            .scope_sends
            .get(&0)
            .map_or(root_spare >= width, |root| {
                root.sends.len() + root_spare >= root.cohort_width(width, head)
                    && !head_can_reuse(root)
            })
        {
            return Err(None);
        }
        let last = self.scopes.len().checked_sub(1);
        for (depth, scope) in self.scopes.iter().enumerate() {
            if scope.is_split() {
                continue;
            }
            let cursor = scope.cursor.expect("an active fold");
            let deciding = scope.window(self.spare).deciding;
            let Some(sends) = self.scope_sends.get(&cursor.scope) else {
                if width == 1 && deciding.is_some_and(|member| member != cursor.member) {
                    return Err(Some(depth));
                }
                continue;
            };
            let owns = sends.charged(cursor.member);
            let current_decides = deciding == Some(cursor.member);
            let spare = deciding.is_some_and(|member| sends.charged(member) == 0);
            let extras = if Some(depth) == last && !current_decides {
                owns.saturating_sub(1)
            } else {
                0
            };
            let used = sends.charged_members + usize::from(spare) + extras;
            if used >= sends.cohort_width(width, head)
                && (Some(depth) == last || (owns == 0 && !current_decides))
                && !head_can_reuse(sends)
            {
                return Err(Some(depth));
            }
        }
        Ok(())
    }

    fn sync_scopes(&mut self, scopes: &[ScopeCursor]) {
        let mut shared = 0;
        for (active, cursor) in self.scopes.iter_mut().zip(scopes) {
            let Some(previous) = &mut active.cursor else {
                break;
            };
            if previous.scope != cursor.scope {
                break;
            }
            if previous.member != cursor.member {
                previous.member = cursor.member;
            }
            shared += 1;
        }
        self.scopes.truncate(shared);
        self.scopes
            .extend(scopes[shared..].iter().map(|&cursor| Scope {
                cursor: Some(cursor),
                ..Scope::default()
            }));
    }

    fn scope_head(&self) -> Option<u32> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.window(self.spare).first_unsettled)
            .or(self.root.window(self.spare).first_unsettled)
    }

    fn block_scope(&mut self, depth: Option<usize>, ordinal: u32) {
        self.hold_prefix(depth, ordinal, false);
    }

    fn hold_prefix(&mut self, depth: Option<usize>, ordinal: u32, waits_for_input: bool) {
        let Some(depth) = depth else {
            self.root
                .window_mut(self.spare)
                .blocked
                .get_or_insert(ordinal);
            return;
        };
        let (ancestors, at) = self.scopes.split_at_mut(depth);
        at[0].window_mut(self.spare).blocked.get_or_insert(ordinal);
        // A held descendant can block an ancestor's member before that member has been
        // admitted. An ancestor already holding a place stays open to its next member.
        let split = ancestors.iter().rposition(Scope::is_split);
        for (depth, scope) in ancestors.iter_mut().enumerate().rev() {
            let cursor = scope.cursor.expect("an active fold");
            let owns = self
                .scope_sends
                .get(&cursor.scope)
                .is_some_and(|sends| sends.charged(cursor.member) != 0);
            let window = scope.window_mut(self.spare);
            // An input's send does not admit the enclosing call. Its data hold still
            // fences the callers waiting for that call. A split retains its group boundary.
            let can_advance = split.map_or(!waits_for_input, |split| depth < split);
            if can_advance && (owns || window.deciding == Some(cursor.member)) {
                break;
            }
            window.blocked.get_or_insert(ordinal);
        }
    }

    fn block_window(&mut self, depth: Option<usize>, ordinal: u32) {
        let blocked = depth.map_or(&self.root, |at| &self.scopes[at]);
        let wake = blocked
            .window(self.spare)
            .first_unsettled
            .unwrap_or(ordinal);
        self.block_scope(depth, wake);
    }

    fn block_preparation(&mut self, depth: Option<usize>, ordinal: u32) {
        let Some((group_depth, group)) =
            self.scopes
                .iter()
                .enumerate()
                .rev()
                .find_map(|(depth, scope)| {
                    scope
                        .cursor
                        .filter(|cursor| cursor.split)
                        .map(|cursor| (depth, cursor))
                })
        else {
            self.block_scope(depth, ordinal);
            return;
        };
        for depth in (0..self.scopes.len()).rev() {
            let owns = self.owns_send(&self.scopes[depth]);
            let scope = &mut self.scopes[depth];
            let window = scope.window_mut(self.spare);
            if depth < group_depth && owns {
                break;
            }
            window.preparation.get_or_insert((ordinal, group));
        }
    }

    fn owns_send(&self, scope: &Scope) -> bool {
        let cursor = scope.cursor.expect("an active fold");
        scope.window(self.spare).deciding == Some(cursor.member)
            || self
                .scope_sends
                .get(&cursor.scope)
                .is_some_and(|sends| sends.charged(cursor.member) != 0)
    }
}

#[derive(Default)]
struct FinderState {
    fault: Option<Fault>,
    partial_reads: BTreeMap<(Arc<str>, u64), PartialRead>,
    reads_finished: bool,
    queued_preflight: SmallVec<[PreparationReader; 1]>,
}

impl FinderState {
    fn preflight(&self) -> Option<u32> {
        self.queued_preflight.first().map(|reader| reader.ordinal)
    }
}

/// A binding's usage of one alias (S-G-48), in the record's field order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UsageRecord {
    /// Sent requests (retried attempts are one request).
    pub calls: u64,
    /// Input tokens the provider reported for them.
    pub input_tokens: UsageCount,
    /// Output tokens.
    pub output_tokens: UsageCount,
    /// Provider cache reads.
    pub provider_cache_read_input_tokens: UsageCount,
    /// Provider cache writes.
    pub provider_cache_write_input_tokens: UsageCount,
    /// Calls Quarry's cache or another request answered.
    pub quarry_cache_hits: u64,
    /// The input tokens those would have sent.
    pub quarry_cached_input_tokens: UsageCount,
    /// Their output tokens.
    pub quarry_cached_output_tokens: UsageCount,
    /// Reported sends whose replies the binding never read (S-B-22).
    pub speculative_unused: u64,
}

impl UsageRecord {
    pub(crate) fn sent(&mut self, tokens: Option<[UsageCount; 4]>, speculative: bool) {
        self.calls += 1;
        if let Some([input, output, read, write]) = tokens {
            self.speculative_unused += u64::from(speculative);
            self.input_tokens = self.input_tokens.plus(&input);
            self.output_tokens = self.output_tokens.plus(&output);
            self.provider_cache_read_input_tokens =
                self.provider_cache_read_input_tokens.plus(&read);
            self.provider_cache_write_input_tokens =
                self.provider_cache_write_input_tokens.plus(&write);
        }
    }

    pub(crate) fn hit(&mut self, tokens: Option<[UsageCount; 4]>) {
        self.quarry_cache_hits += 1;
        if let Some([input, output, _, _]) = tokens {
            self.quarry_cached_input_tokens = self.quarry_cached_input_tokens.plus(&input);
            self.quarry_cached_output_tokens = self.quarry_cached_output_tokens.plus(&output);
        }
    }

    /// Whether the report observed a send or a reused reply.
    #[must_use]
    pub fn has_reported_usage(&self) -> bool {
        self.calls != 0 || self.quarry_cache_hits != 0
    }

    /// Public usage fields in report order.
    #[must_use]
    pub fn fields(&self) -> [(&'static str, UsageCount); 8] {
        [
            ("calls", self.calls.into()),
            ("input_tokens", self.input_tokens.clone()),
            ("output_tokens", self.output_tokens.clone()),
            (
                "provider_cache_read_input_tokens",
                self.provider_cache_read_input_tokens.clone(),
            ),
            (
                "provider_cache_write_input_tokens",
                self.provider_cache_write_input_tokens.clone(),
            ),
            ("quarry_cache_hits", self.quarry_cache_hits.into()),
            (
                "quarry_cached_input_tokens",
                self.quarry_cached_input_tokens.clone(),
            ),
            (
                "quarry_cached_output_tokens",
                self.quarry_cached_output_tokens.clone(),
            ),
        ]
    }

    /// Adds the exact usage of another evaluation to this record.
    pub fn merge(&mut self, other: &Self) {
        self.calls += other.calls;
        self.quarry_cache_hits += other.quarry_cache_hits;
        self.input_tokens = self.input_tokens.plus(&other.input_tokens);
        self.output_tokens = self.output_tokens.plus(&other.output_tokens);
        self.provider_cache_read_input_tokens = self
            .provider_cache_read_input_tokens
            .plus(&other.provider_cache_read_input_tokens);
        self.provider_cache_write_input_tokens = self
            .provider_cache_write_input_tokens
            .plus(&other.provider_cache_write_input_tokens);
        self.quarry_cached_input_tokens = self
            .quarry_cached_input_tokens
            .plus(&other.quarry_cached_input_tokens);
        self.quarry_cached_output_tokens = self
            .quarry_cached_output_tokens
            .plus(&other.quarry_cached_output_tokens);
        self.speculative_unused += other.speculative_unused;
    }
}

/// What a binding asked for and sent, read when it ends.
pub(crate) struct Ledger {
    /// Each counted call the binding sent or read.
    pub calls: Vec<Counted>,
    pub read_tokens: BTreeMap<String, UsageCount>,
    pub read_chars: BTreeMap<String, usize>,
}

struct BindingGuardrailRead {
    alias: Arc<str>,
    count: Arc<GuardrailRead>,
    accepted: bool,
}

/// A counted call of a binding.
pub(crate) struct Counted {
    /// Its alias.
    pub alias: Arc<str>,
    /// Its scan-wide usage key. A failed finder lookup only names the model that failed.
    pub key: Option<UsageKey>,
    /// Whether this call is a tokenizer request (whose `models_called` entry names the
    /// effective tokenizer model).
    pub tokenizer: bool,
    /// Whether this binding sent it.
    pub sent: bool,
    /// The binding sent it and finished without reading or timing out on it.
    pub speculative: bool,
    /// Its reply, if one reached the binding.
    pub reply: Option<Settled>,
}

fn lock<T>(state: &Mutex<T>) -> MutexGuard<'_, T> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Requests {
    pub(super) fn with_window_heads(
        reads: &[super::window_heads::Reads],
        rules: &[(usize, &str)],
    ) -> Self {
        let mut window_heads = super::window_heads::Reads::default();
        for rule in rules.iter().filter_map(|(index, _)| reads.get(*index)) {
            for (name, readers) in &rule.messages {
                let inputs = window_heads.messages.entry(name.clone()).or_default();
                for (&input, calls) in readers {
                    inputs.entry(input).or_default().extend(calls);
                }
            }
            for (windowing, inputs) in &rule.windows {
                window_heads
                    .windows
                    .entry(windowing.clone())
                    .or_default()
                    .extend(inputs);
            }
        }
        Self {
            window_heads,
            ..Self::default()
        }
    }
}

/// Outcome of committing a settled reply to a binding's dispatcher.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Resolved {
    /// Reply was rejected because the binding has stopped or its deadline elapsed.
    Rejected,
    /// Reply was accepted, but the binding still waits on classifier builds before resuming.
    Accepted,
    /// Reply was accepted and the binding can evaluate its next round immediately.
    Wake,
}

impl<'s> Dispatcher<'s> {
    #[expect(
        clippy::too_many_arguments,
        reason = "each reference is borrowed from the scan context for the binding's lifetime"
    )]
    pub(super) fn new(
        services: &'s Services,
        call_policy: &'s CallPolicy,
        policy: &'s Policy,
        tier1: &'s Tier1,
        launch: &'s Launch,
        keeps_results: bool,
        limit: Option<usize>,
        requests: &'s Requests,
        scan: u64,
        deadline: Option<(Instant, Fault)>,
        rule: &'s str,
    ) -> Dispatcher<'s> {
        let state = State {
            deadline,
            ..State::default()
        };
        Dispatcher {
            services,
            call_policy,
            policy,
            tier1,
            launch,
            rule,
            keeps_results,
            limit,
            scan,
            requests,
            state: Arc::new(Mutex::new(state)),
            has_preparations: AtomicBool::new(false),
            raw_classifier: None,
        }
    }

    pub(crate) fn with_direct(mut self, direct: Option<&'s super::api::DirectRead<'_>>) -> Self {
        self.raw_classifier = direct
            .filter(|read| read.request.raw_classifier)
            .map(|read| &read.classifier);
        self
    }

    /// Starts a round of the binding's evaluation.
    pub(crate) fn begin_round(&self) {
        let mut state = lock(&self.state);
        #[cfg(test)]
        if state.first_admissions.is_none() && !state.admissions.is_empty() {
            state.first_admissions = Some(state.admissions.clone());
        }
        if self.has_preparations.load(Ordering::Relaxed) {
            state.retire_preparations(None);
        }
        state.admissions.clear();
        state.first_unsettled = None;
        state.first_release_hold = None;
        state.unsettled = false;
        state.root = Scope::default();
        state.scopes.clear();
        self.has_preparations
            .store(!state.build_queue.is_empty(), Ordering::Relaxed);
        state.spare = false;
    }

    #[cfg(test)]
    pub(super) fn first_admissions(&self) -> Vec<AdmissionRecord> {
        let state = lock(&self.state);
        state
            .first_admissions
            .as_ref()
            .unwrap_or(&state.admissions)
            .clone()
    }

    #[cfg(test)]
    pub(super) fn logical_admissions(&self) -> HashSet<CallKey> {
        lock(&self.state).logical_admissions.clone()
    }

    /// The calls admitted since the last take.
    pub(super) fn take_admitted(&self) -> Vec<AdmittedCall> {
        let mut state = lock(&self.state);
        if state.classifiers.is_empty() {
            std::mem::take(&mut state.admitted)
        } else {
            Vec::new()
        }
    }

    pub(crate) fn take_builds(&self, pending: bool) -> impl Iterator<Item = Build> {
        let mut state = lock(&self.state);
        if !pending {
            state.retire_preparations(None);
        }
        let queued = std::mem::take(&mut state.build_queue);
        self.has_preparations.store(
            !state.finders.queued_preflight.is_empty(),
            Ordering::Relaxed,
        );
        queued.into_iter().map(|queued| queued.build)
    }

    pub(crate) fn resolve_build(&self, key: &BuildKey, result: Built) -> bool {
        let mut state = lock(&self.state);
        if state.stop.is_some() {
            return false;
        }
        let Some(slot @ None) = state.builds.get_mut(key) else {
            return false;
        };
        *slot = Some(result);
        state.classifiers.remove(key);
        state.classifiers.is_empty()
    }

    pub(super) fn binding_deadline(&self) -> Option<(Instant, Fault)> {
        lock(&self.state).deadline.clone()
    }

    pub(crate) fn sending(&self, key: CallKey) -> Sending {
        Sending(Arc::clone(&self.state), key)
    }

    /// Records `key`'s reply; true when it answers a call the binding still waits for. Once
    /// the binding is stopped or the reply missed the binding's deadline no reply is recorded,
    /// so what the stop round reads does not depend on when a late reply arrived (S-H-1,
    /// S-B-26, S-E-29). Unsent replies are uncounted regardless (S-E-3).
    pub(super) fn resolve(
        &self,
        key: CallKey,
        settled: Settled,
        usage: Option<crate::services::accounting::FlightUsage>,
    ) -> bool {
        matches!(
            commit_reply(&mut lock(&self.state), key, settled, None, None, usage),
            Resolved::Wake
        )
    }

    /// Records an already-settled reply directly when the binding has not stopped and its
    /// deadline has not elapsed, applying the same acceptance and unsent bookkeeping as
    /// [`Self::resolve`].
    pub(super) fn resolve_if_timely(
        &self,
        key: CallKey,
        settled: Settled,
        usage: Option<crate::services::accounting::FlightUsage>,
        now: impl FnOnce() -> Instant,
    ) -> Resolved {
        commit_reply(
            &mut lock(&self.state),
            key,
            settled,
            None,
            Some(now()),
            usage,
        )
    }

    /// Uncounts `key`, an admitted call whose attempt sent no request ([`Reply::unsent`]), as
    /// a host's builder finds only in the attempt: it uses none of the cap, bills nothing and
    /// names no model (S-E-3, S-G-48, S-G-50), whether or not the binding reads its reply.
    pub(crate) fn unsent(&self, key: CallKey) {
        uncount(&mut lock(&self.state), key);
    }

    /// Every unresolved ask from now on reads `stop` (S-B-24, S-B-28).
    pub(crate) fn stop(&self, stop: Fault) {
        let mut state = lock(&self.state);
        let capture = state.stop.is_none() && stop.is_verdict_timeout();
        if state.stop.is_none() {
            state.stop = Some(stop);
        }
        let mut waiting = std::mem::take(&mut state.waiting);
        state.cut.extend(waiting.keys().copied());
        for admitted in &state.admitted {
            waiting.remove(&admitted.keys.logical);
        }
        let deadline = state.deadline();
        drop(state);
        if capture && let Some(deadline) = deadline {
            let calls = self.unfinished_model_calls(waiting.into_values().flatten(), deadline);
            lock(&self.state)
                .stop
                .as_mut()
                .expect("binding stopped")
                .model_calls = calls;
        }
    }

    /// Attach the snapshot to a timeout found on a worker, even if it observed its own
    /// clock before the driver stopped the binding.
    pub(super) fn attribute_timeout(&self, fault: &mut Fault) {
        if !fault.is_verdict_timeout() || fault.model_calls.is_some() {
            return;
        }
        let state = lock(&self.state);
        if let Some(stop) = &state.stop {
            fault.model_calls.clone_from(&stop.model_calls);
        } else if let Some(deadline) = state.deadline() {
            let waiting: Vec<_> = state
                .waiting
                .iter()
                .filter(|(key, _)| !state.admitted.iter().any(|call| call.keys.logical == **key))
                .filter_map(|(_, call)| call.clone())
                .collect();
            drop(state);
            fault.model_calls = self.unfinished_model_calls(waiting, deadline);
        }
    }

    fn unfinished_model_calls(
        &self,
        waiting: impl IntoIterator<Item = (FailedModelCall, CallKey)>,
        deadline: Instant,
    ) -> Option<Arc<[FailedModelCall]>> {
        let mut calls: Vec<_> = waiting
            .into_iter()
            .filter_map(|(call, key)| self.launch.call_pending_at(key, deadline).then_some(call))
            .collect();
        calls.sort_unstable_by(|a, b| {
            (&a.alias, a.stage, !a.required).cmp(&(&b.alias, b.stage, !b.required))
        });
        calls.dedup_by(|a, b| a.alias == b.alias && a.stage == b.stage);
        (!calls.is_empty()).then(|| calls.into())
    }

    /// Narrow the deadline for split completion without granting a second call allowance.
    pub(crate) fn limit_completion(&self, deadline: Option<(Instant, Fault)>) {
        lock(&self.state).deadline = deadline;
    }

    /// Starts the explanation pass (S-G-40): the verdict's stop no longer applies and the
    /// pass's calls count toward an allowance of their own; what the verdict sent and read
    /// stays billed.
    ///
    /// The verdict's waits ended with it, so no key is waited for any more: a call the pass
    /// reads again is admitted again and joins the call in flight, or starts it again.
    pub(crate) fn explore(&self, deadline: Option<(Instant, Fault)>) {
        let mut state = lock(&self.state);
        state.stop = None;
        state.deadline = deadline;
        state
            .replies
            .retain(|_, reply| reply.deadline_stop().is_none());
        state.guardrail_reads.retain(|_, read| read.accepted);
        state.waiting.clear();
        state.joined_in_flight.clear();
        state.admissions.clear();
        state.first_unsettled = None;
        state.first_release_hold = None;
        for AdmittedCall { keys, .. } in std::mem::take(&mut state.admitted) {
            let key = keys.logical;
            if !state.replies.contains_key(&key) && !state.sent.contains_key(&key) {
                uncount(&mut state, key);
            }
        }
        let unstarted = {
            let state = &mut *state;
            state
                .committed_admissions
                .extract_if(|key, _| !state.sent.contains_key(key))
                .map(|(_, slot)| slot)
                .collect::<Vec<_>>()
        };
        for slot in unstarted {
            state.release_slot(slot);
        }
        state.build_queue.clear();
        state.classifiers.clear();
        state.builds.retain(|_, result| result.is_some());
        state.base = state
            .counted
            .iter()
            .map(|(alias, keys)| {
                (
                    Arc::clone(alias),
                    keys.iter()
                        .filter_map(|(key, entry)| entry.charged.then_some(*key))
                        .collect(),
                )
            })
            .collect();
    }

    /// Takes the binding's settled call reads in evaluation order for canonical end-of-scan
    /// tier 1 admission (S-H-1, S-H-10, S-H-17).
    pub(crate) fn take_reads(&self) -> Vec<CallKey> {
        std::mem::take(&mut lock(&self.state).reads)
    }

    /// Whether the binding waits for an admitted call.
    pub(crate) fn waits(&self) -> bool {
        let state = lock(&self.state);
        !state.waiting.is_empty() || state.builds.values().any(Option::is_none)
    }

    /// Captures a published usage-bearing reply before the verdict releases its waiters.
    /// The reply is kept on the sender's ledger, independently of evaluation reads.
    pub(crate) fn keep_reported_tokenizer_usage(&self, finished: Instant) {
        let mut state = lock(&self.state);
        let deadline = state.deadline();
        let State { waiting, sent, .. } = &mut *state;
        for key in waiting.keys() {
            if let Some(send) = sent.get_mut(key)
                && send.sent_at().is_some()
                && let Some(TokenizerUsage::Sent(slot)) = &send.tokenizer
                && let Some(answer) = slot.value()
                && !answer.reply.unsent
                && answer.finished <= finished
                && reply_is_timely(deadline, &answer)
                && answer.reported_usage().is_some()
            {
                send.tokenizer = Some(TokenizerUsage::Reported(answer));
            }
        }
    }

    /// The binding's usage and calls, when it ends.
    pub(crate) fn ledger(
        &self,
        input: &Input,
        unsent: &HashSet<CallKey>,
        cutoff: Instant,
        attempts: &mut Vec<AttemptInterval>,
    ) -> Ledger {
        let mut state = lock(&self.state);
        state.asked.clear();
        state.builds.clear();
        state.record_attempts(cutoff, attempts);
        let mut calls = Vec::new();
        for (alias, keys) in &state.counted {
            for (key, entry) in keys {
                let send = state.sent.get(key);
                let reply = state.replies.get(key);
                let read = state.read.contains(key);
                let origin = reply.and_then(Settled::usage_key);
                let send_origin = send.and_then(|send| {
                    send.sent_at().filter(|&at| at <= cutoff)?;
                    Some(send.usage_key(self.scan))
                });
                if let Some(sent) = send_origin {
                    let answer = reply
                        .filter(|_| origin == Some(sent))
                        .or_else(|| send?.reported_tokenizer_reply());
                    calls.push(Counted {
                        alias: Arc::clone(alias),
                        key: Some(sent),
                        tokenizer: entry.tokenizer,
                        sent: true,
                        speculative: !read && !state.cut.contains(key),
                        reply: answer.cloned(),
                    });
                }
                if let Some(origin) = origin
                    && Some(origin) != send_origin
                    && reply.is_some_and(|reply| !reply.reply.past_deadline)
                {
                    calls.push(Counted {
                        alias: Arc::clone(alias),
                        key: Some(origin),
                        tokenizer: entry.tokenizer,
                        sent: false,
                        speculative: false,
                        reply: reply.filter(|_| read).cloned(),
                    });
                } else if reply.is_none()
                    && send.is_none()
                    && !unsent.contains(&entry.usage)
                    && !state.admitted.iter().any(|call| call.keys.logical == *key)
                {
                    // A call joined without a reply bills nothing, but its model was
                    // called (S-G-50).
                    calls.push(Counted {
                        alias: Arc::clone(alias),
                        key: None,
                        tokenizer: entry.tokenizer,
                        sent: false,
                        speculative: false,
                        reply: None,
                    });
                }
            }
        }
        for (key, send) in &state.earlier_sends {
            if send.sent_at().is_none_or(|at| at > cutoff) {
                continue;
            }
            // Reissuing displaced an unanswered flight. Only a tokenizer may have
            // reported a timely result after the binding released its wait.
            calls.push(Counted {
                alias: Arc::clone(&send.alias),
                key: Some(send.usage_key(self.scan)),
                tokenizer: send.tokenizer.is_some(),
                sent: true,
                speculative: !state.cut.contains(key),
                reply: send.reported_tokenizer_reply().cloned(),
            });
        }
        let (read_tokens, read_chars) = state.take_read_totals(input);
        Ledger {
            calls,
            read_tokens,
            read_chars,
        }
    }

    pub(super) fn pending_guardrail_reads(&self) -> Vec<Arc<GuardrailRead>> {
        lock(&self.state)
            .guardrail_reads
            .values()
            .filter(|read| read.accepted && read.count.pending())
            .map(|read| Arc::clone(&read.count))
            .collect()
    }

    pub(super) fn start_guardrail_read(&self, key: CallKey, call: &Call) {
        if self.launch.counts_guardrail_source(call) {
            self.guardrail_read(&mut lock(&self.state), key, call, false);
        }
    }

    /// The finder reads in the binding's verdict pass.
    pub(crate) fn finder_reads(&self) -> (Option<Fault>, BTreeMap<String, PartialRead>) {
        let state = lock(&self.state);
        let mut reads: BTreeMap<String, PartialRead> = BTreeMap::new();
        for ((alias, _), read) in &state.finders.partial_reads {
            let sum = reads.entry(alias.to_string()).or_default();
            sum.pieces = sum.pieces.saturating_add(read.pieces);
            for (kind, count) in &read.missing {
                let total = sum.missing.entry(kind.clone()).or_default();
                *total = total.saturating_add(*count);
            }
        }
        (state.finders.fault.clone(), reads)
    }

    fn entry(
        &self,
        request: &Request,
        input: &Input,
        admit: bool,
        scopes: &[ScopeCursor],
    ) -> Asking {
        let key = request_key(request);
        let cached = lock(&self.state).asked.get(&key).cloned();
        let prepare = |policy: &AliasPolicy, op| self.admit_render(policy, op, admit, scopes);
        let asking = cached.unwrap_or_else(|| {
            let asking = self
                .requests
                .get(&key, || self.asking(request, input, prepare));
            if !asking.as_ref().is_err_and(Fault::is_stop) {
                lock(&self.state).asked.insert(key, asking.clone());
            }
            asking
        });
        // A cached call may still lack its prompt. Both counting and a split that
        // already proved the prompt fits must acquire room before the first build.
        if let Ok((alias, _, call)) = &asking
            && call.op == "score"
            && call.built.request().is_none()
            && let Some(tokens) = self.policy.tokens().get(alias.as_ref())
            && tokens.input_limit("score").is_some()
            && !tokens.request.hosts("score")
        {
            prepare(self.call_policy.for_call(call), call.op)?;
        }
        asking
    }

    /// Synchronous preparation needs room but does not reserve a send. The rendered
    /// identity may still join an existing call or read a settled reply.
    fn admit_render(
        &self,
        policy: &AliasPolicy,
        op: &'static str,
        admit: bool,
        scopes: &[ScopeCursor],
    ) -> Result<(), Fault> {
        let mut state = lock(&self.state);
        if let Some(stop) = state.stop_at(Instant::now()) {
            return Err(stop.clone());
        }
        if !admit && !state.spare {
            return Err(Fault::waiting(Cost::Paid));
        }
        state.sync_scopes(scopes);
        let operation = policy.operation(op);
        let width = policy.window(operation, self.limit.is_some()).get();
        // Only queued builders can prepare split peers in parallel. A synchronous
        // renderer must respect the same prefix as the read that immediately follows.
        let blocker = state.scope_blocker();
        if let Err(reason) = state.preparation_room(width, blocker) {
            Self::record_occurrence(
                &mut state,
                None,
                operation.kind,
                Decision::Held(reason),
                None,
                false,
                false,
                false,
            );
            return Err(Fault::waiting(Cost::Paid));
        }
        Ok(())
    }

    fn asking(
        &self,
        request: &Request,
        input: &Input,
        prepare: impl FnOnce(&AliasPolicy, &'static str) -> Result<(), Fault>,
    ) -> Asking {
        let Effect::Model { alias, operation } = &request.effect;
        let Some((interned, windows)) = self.call_policy.alias(alias) else {
            return Err(Fault::error(
                FailureType::Configuration,
                format!("Inference model '{alias}' is not configured"),
            ));
        };
        let service = &windows.service;
        let tokens = self.policy.tokens().get(alias);
        if matches!(*operation, "classify" | "compiler_form:model.classify")
            && tokens.is_some_and(|tokens| tokens.request.indexed_messages)
        {
            let call = Call::of_indexed_messages(interned, &request.arguments, input)?;
            return self.keyed(windows, call);
        }
        let classifier_positions = tokens.is_some_and(|tokens| tokens.request.hosts("classify"));
        let mut call =
            Call::of_provider(request, input, classifier_positions, Some(interned), |op| {
                match service.transport_for(op) {
                    Transport::Provider(provider) => provider.sends_message_parts(op),
                }
            })?;
        if call.op == "window_spans"
            && matches!(
                service.transport_for(call.op),
                Transport::Provider(provider) if !provider.window_spans()
            )
        {
            return Err(Fault::unsupported(
                &format!("Inference model '{alias}' reading spans of token windows"),
                "use an application adapter that defines classify_windows and decode_window_spans",
            ));
        }
        if service.transport.native_token_heads() && call.op == "window_spans" {
            call.keep_window_head();
        }
        let message_head = service.transport.native_token_heads()
            && match call.op {
                "classify" => call.keeps_message_head(),
                "spans" => self
                    .policy
                    .tokens()
                    .get(alias)
                    .is_some_and(|tokens| tokens.spans_class_index.is_some()),
                _ => false,
            };
        if call.op == "classify" {
            self.render_classification(alias, service, &mut call, || prepare(windows, "classify"))?;
        }
        if message_head {
            if call.op == "spans"
                && let Payload::Text(text) = &call.input
            {
                call.input = classification_message(text.clone());
            }
            call.keep_message_head();
        }
        self.keyed(windows, call)
    }

    fn keyed(&self, windows: &AliasPolicy, mut call: Call) -> Asking {
        let alias = call.service.as_ref();
        let service = &windows.service;
        let physical = if call.op == crate::services::call::BYTE_BOUND_PROBE {
            let tokens = self.policy.tokens().get(alias).ok_or_else(|| {
                Fault::error(
                    FailureType::Internal,
                    "a byte-bound probe has no tokenizer configuration",
                )
            })?;
            let model = tokens.host_tokenizer.as_deref().ok_or_else(|| {
                Fault::error(
                    FailureType::Internal,
                    "a byte-bound probe has no host tokenizer",
                )
            })?;
            CallKey::host_byte_bound(model, tokens.host_tokenizer_revision.as_deref())
        } else {
            call.flight_key(service)
        };
        let physical = physical.with_execution_policy(service, call.op);
        let keys = CallKeys {
            physical,
            logical: call.logical_key(physical),
        };
        call.built.scheduling_alias = Some(windows.index);
        Ok((Arc::clone(&call.service), keys, Arc::new(call)))
    }

    fn render_classification(
        &self,
        alias: &str,
        service: &Alias,
        call: &mut Call,
        prepare: impl FnOnce() -> Result<(), Fault>,
    ) -> Result<(), Fault> {
        let Some(tokens) = self.policy.tokens().get(alias) else {
            return Ok(());
        };
        call.built.custom_classifier = tokens.request.hosts(call.op);
        if matches!(service.transport_for(call.op), Transport::Provider(provider) if provider.uses_message_wire_builder())
            && !call.built.custom_classifier
            && let Some(builder) = tokens.classify_builder.as_deref()
            && !matches!(call.input, Payload::Text(_))
            && crate::template::builders::is_built_in(builder)
        {
            prepare()?;
            let rendered = ProviderRequest::built(call, &tokens.request).map_err(|error| {
                Fault::error(FailureType::registered(error.code), error.message(alias))
            })?;
            let text = rendered.text.clone().ok_or_else(|| {
                Fault::error(
                    FailureType::Internal,
                    "the classification builder returned no text input",
                )
            })?;
            // Preserve the reader shape. Providers retain the prepared request so their
            // builder never renders the normalized key input a second time.
            call.input = classification_message(text);
            call.args.clear();
        }
        Ok(())
    }
}

fn classification_message(content: TextBytes) -> Payload {
    Payload::Message {
        role: Arc::from("user"),
        content,
        links: None,
    }
}

/// The key the scan's [`Requests`] find `request` by.
fn request_key(request: &Request) -> RequestKey {
    (
        request.effect.clone(),
        request.arguments.iter().cloned().map(Key).collect(),
    )
}

impl Dispatcher<'_> {
    pub(crate) fn score_evidence_waits<T>(
        &self,
        project: impl FnOnce() -> T,
    ) -> (T, HashSet<CallKey>, Option<Instant>) {
        lock(&self.state).score_evidence_waits = Some(HashSet::new());
        let evidence = project();
        let mut state = lock(&self.state);
        let waits = state
            .score_evidence_waits
            .take()
            .expect("collecting waits for one evidence projection");
        (evidence, waits, state.deadline())
    }

    /// Counts still address the original request while they build it. Once the limit
    /// admits a score, its reply is addressed by the prompt that was measured.
    fn reply_keys(&self, alias: &str, keys: CallKeys, call: &Call) -> Result<CallKeys, Fault> {
        if call.op != "score" {
            return Ok(keys);
        }
        let Some(tokens) = self
            .policy
            .tokens()
            .get(alias)
            .filter(|tokens| tokens.input_limit("score").is_some())
        else {
            return Ok(keys);
        };
        let physical = if let Some((key, _)) = call.built.score_key() {
            key
        } else {
            let prompt = match call.built.request() {
                Some(ready) => ready,
                None if tokens.request.hosts("score") => {
                    return Err(Fault::error(
                        FailureType::Internal,
                        "a counted score reached admission before its host built the prompt",
                    ));
                }
                // A split can prove its built-in prompt fits without rendering it here.
                None => ProviderRequest::built(call, &tokens.request),
            }
            .map_err(|error| {
                Fault::error(FailureType::registered(error.code), error.message(alias))
            })?;
            let service = &self.services.aliases[alias];
            let messages = match service.transport_for("score") {
                Transport::Provider(provider) => provider.score_key_messages(&prompt),
            };
            call.rendered_score_key(service, messages).ok_or_else(|| {
                Fault::error(
                    FailureType::Internal,
                    "a counted score has no prepared prompt",
                )
            })?
        };
        let physical = physical.with_execution_policy(&self.services.aliases[alias], call.op);
        Ok(CallKeys {
            physical,
            logical: call.logical_key(physical),
        })
    }

    /// Answers `request`; a call not resolved yet is admitted only with `admit`
    /// ([`Effects::answered`]).
    fn asked(
        &self,
        request: &Request,
        input: &Input,
        site: ReadSite<'_>,
        answered: Option<&mut Answered>,
    ) -> ScheduledRead {
        let Effect::Model { alias, operation } = &request.effect;
        let asking = self.entry(request, input, site.admit, site.scopes);
        let (mut answer, stage) = match asking {
            Ok((alias, keys, call)) => {
                let stage = call.op;
                (self.read_call(alias, keys, call, site, answered), stage)
            }
            Err(fault) if fault.is_pending() => return ScheduledRead::Held,
            Err(fault) => (
                ScheduledRead::Ready(Err(fault)),
                operation
                    .strip_prefix("compiler_form:model.")
                    .unwrap_or(operation),
            ),
        };
        if let ScheduledRead::Ready(Err(fault)) = &mut answer {
            fault.note_model_call(alias, stage);
        }
        answer
    }

    fn read_call(
        &self,
        alias: Arc<str>,
        keys: CallKeys,
        call: Arc<Call>,
        site: ReadSite<'_>,
        answered: Option<&mut Answered>,
    ) -> ScheduledRead {
        let admit = site.admit;
        let keys = match self.reply_keys(&alias, keys, &call) {
            Ok(keys) => keys,
            Err(fault) => return ScheduledRead::Ready(Err(fault)),
        };
        let policy = self.call_policy.for_call(&call);
        let operation = policy.operation(call.op);
        if self.limit.is_none()
            && site.waits_for_finder
            && operation.kind == AdmissionKind::Tokenizer
        {
            return self.hold_tokenizer_for_finder(site.scopes);
        }
        let key = keys.logical;
        let mut state = self.settled_unsent(&alias, keys, &call);
        state.sync_scopes(site.scopes);
        let finder_search = operation.kind == AdmissionKind::Finder && call.op == "spans";
        let request = AdmissionRequest {
            key,
            alias: &alias,
            site: site.node,
            kind: operation.kind,
            operation: call.op,
            width: policy.window(operation, self.limit.is_some()).get(),
        };
        let mut state = self.resolve_settled_tokenizer(state, admit, &alias, keys, &call);
        let read = ReadOccurrence {
            request,
            physical: &keys.physical,
            call: &call,
            mode: policy.mode,
            rate: operation.rate,
            admit,
            finder_search,
            binding_limit: self.limit,
            speculation: site.speculation,
        };
        let decision = Self::admit_read(&mut state, &read, site.retain);
        if let Some(committed) = site.committed {
            *committed = state.admissions.last().and_then(|record| record.committed);
        }
        if let Some(pending) = site.pending
            && matches!(
                decision,
                ReadGate::Held | ReadGate::Owed | ReadGate::Pending | ReadGate::Admit(_)
            )
            && let Some(slot) = state.send_slot(&key, &keys.physical)
            && state.unreleased_sends[slot as usize].is_some()
        {
            *pending = Some(PendingAdmission {
                slot,
                width: request.width,
            });
        }
        match decision {
            ReadGate::Held => ScheduledRead::Held,
            ReadGate::Stopped(fault) => ScheduledRead::Ready(Err(*fault)),
            ReadGate::Cap(_) if let Some(wait) = site.strict_predecessor => {
                ScheduledRead::Ready(Err(Fault::suspended(wait)))
            }
            ReadGate::Cap(limit) => {
                self.launch.trace_call_limit(&alias);
                ScheduledRead::Ready(Err(call_limit(&alias, limit)))
            }
            ReadGate::Owed => {
                record_counted(&mut state, alias, key, CountedEntry::of(keys, &call));
                state.waiting.insert(key, None);
                state.admitted.push(AdmittedCall::new(keys, call, None));
                ScheduledRead::InFlight
            }
            ReadGate::Pending => ScheduledRead::InFlight,
            ReadGate::Admit(required) => {
                let rank_site = read.rank_site(&state);
                state.waiting.insert(key, Some(read.waiting_call(required)));
                record_counted(&mut state, alias, key, CountedEntry::of(keys, &call));
                state
                    .admitted
                    .push(AdmittedCall::new(keys, call, rank_site));
                ScheduledRead::InFlight
            }
            ReadGate::Reply(settled) => {
                if let Some(stop) = settled.deadline_stop() {
                    return ScheduledRead::Ready(Err(site
                        .strict_predecessor
                        .map_or_else(|| stop.clone(), Fault::suspended)));
                }
                self.read_ready_call(state, &alias, keys, &call, &settled, answered)
            }
        }
    }

    fn hold_tokenizer_for_finder(&self, scopes: &[ScopeCursor]) -> ScheduledRead {
        let mut state = lock(&self.state);
        state.sync_scopes(scopes);
        self.hold_scope(
            &mut state,
            AdmissionKind::Tokenizer,
            HoldReason::Prefix,
            false,
        );
        ScheduledRead::Held
    }

    fn read_ready_call(
        &self,
        mut state: MutexGuard<'_, State>,
        alias: &Arc<str>,
        keys: CallKeys,
        call: &Call,
        settled: &Settled,
        answered: Option<&mut Answered>,
    ) -> ScheduledRead {
        let key = keys.logical;
        let unsent_value = settled.reply.is_unsent_value();
        let uncalled = unsent_value && settled.usage_key().is_none();
        if let Some(answered) = answered {
            *answered = self.reply_owner(&state, key, settled);
        }
        if unsent_value {
            let answer = settled.reply.for_alias(alias);
            // The final attempt can send nothing after an earlier attempt submitted.
            if !uncalled {
                self.record_reply_read(&mut state, key);
            }
            return ScheduledRead::Ready(answer);
        }
        if call.op == "window_spans" {
            self.window_classification_read(alias, keys.physical, settled);
        }
        if matches!(call.op, "spans" | "window_spans") {
            return self.spans_read(state, keys, alias, call);
        }
        let raw_classifier = self.raw_classifier.filter(|_| call.op == "classify");
        if raw_classifier.is_none()
            && let Some(heads) = &settled.reply.classifier_heads
            && settled.reply.answer.is_ok()
            && let Some(index) = self.classifier_head(alias, call)
            && heads.contains(index)
        {
            return self.application_head(state, keys, alias, call, index, settled);
        }
        let answer = match (raw_classifier, &settled.reply.kept) {
            (Some(raw), Some(kept)) => {
                let _ = raw.set(kept.clone());
                Ok(Value::Null)
            }
            (Some(_), None) => settled.reply.for_alias(alias),
            (None, _) => self.headed(alias, call, settled.reply.for_alias(alias)),
        };
        if call.op == "classify"
            && (matches!(&settled.reply.answer, Ok(Value::List(_)))
                || settled.reply.has_unreadable_chunks())
        {
            self.requests
                .classification_read(keys.physical, settled, answer.is_ok());
        }
        if (answer.is_ok() && !settled.reply.unsent) || settled.byte_bound_cooldown().is_some() {
            self.record_call_read(&mut state, keys.physical, settled);
        }
        if !settled.reply.unsent
            && (answer.is_ok() || settled.reply.refused())
            && self.launch.counts_guardrail_source(call)
        {
            self.guardrail_read(&mut state, key, call, true);
        }
        self.calibrated_read(state, keys, alias, call, answer)
    }

    fn reply_owner(&self, state: &State, key: CallKey, settled: &Settled) -> Answered {
        let Some(origin) = settled.usage_key() else {
            return Answered::Uncalled;
        };
        if state
            .sent
            .get(&key)
            .is_some_and(|send| send.sent_at().is_some() && send.usage_key(self.scan) == origin)
        {
            Answered::Own
        } else {
            Answered::Shared
        }
    }

    fn guardrail_read(&self, state: &mut State, key: CallKey, call: &Call, accepted: bool) {
        let Some(input) = GuardrailInput::of(call) else {
            return;
        };
        let deadline = state.deadline();
        let key = (key, input.digest);
        match state.guardrail_reads.entry(key) {
            std::collections::btree_map::Entry::Occupied(mut entry) => {
                entry.get_mut().accepted |= accepted;
            }
            std::collections::btree_map::Entry::Vacant(entry) => {
                if let Some(count) =
                    self.launch
                        .start_guardrail_count(&call.service, input, deadline)
                {
                    entry.insert(BindingGuardrailRead {
                        alias: Arc::clone(&call.service),
                        count,
                        accepted,
                    });
                }
            }
        }
    }

    /// Read an application classifier head outside the binding lock. Window columns are
    /// shared for the scan, while a scalar head is read once per reply in this binding.
    fn application_head(
        &self,
        mut state: MutexGuard<'_, State>,
        keys: CallKeys,
        alias: &Arc<str>,
        call: &Call,
        index: usize,
        settled: &Settled,
    ) -> ScheduledRead {
        if let Some(stop) = &state.stop {
            return ScheduledRead::Ready(Err(stop.clone()));
        }
        let key = keys.logical;
        let windows = call.op == "classify_windows";
        if !windows && let Some(fault) = character_window_chunks(alias, call, &settled.reply.answer)
        {
            self.record_reply_read(&mut state, key);
            return ScheduledRead::Ready(Err(fault));
        }
        if let Some(answer) = state.application_reads.get(&key) {
            return ScheduledRead::Ready(answer.clone());
        }
        let heads = settled
            .reply
            .classifier_heads
            .as_ref()
            .expect("a Python head");
        drop(state);
        let read = || heads.read(alias, index, windows);
        let answer = if windows {
            self.requests.decoded(
                &(key, None, None, false),
                &|| lock(&self.state).stop.is_some(),
                || Some(read()),
            )
        } else {
            Some(read())
        };
        let mut state = lock(&self.state);
        if let Some(stop) = &state.stop {
            return ScheduledRead::Ready(Err(stop.clone()));
        }
        let answer = answer.expect("a classifier head read ends unless its binding stopped");
        if answer.is_ok() {
            self.record_call_read(&mut state, keys.physical, settled);
            if windows {
                self.window_classification_read(alias, keys.physical, settled);
            }
        }
        self.record_reply_read(&mut state, key);
        state.application_reads.insert(key, answer.clone());
        ScheduledRead::Ready(answer)
    }

    fn calibrated_read(
        &self,
        state: MutexGuard<'_, State>,
        keys: CallKeys,
        alias: &str,
        call: &Call,
        answer: Result<Value, Fault>,
    ) -> ScheduledRead {
        let key = keys.logical;
        let (Some(calibration), Ok(Value::Float(score))) = (self.calibration(alias, call), &answer)
        else {
            return self.finish_read(state, keys, call.op != "classify_windows", answer);
        };
        let score = *score;
        if let ScoreCalibration::Table(_) = calibration {
            return self.finish_read(
                state,
                keys,
                true,
                calibration.apply(alias, score).map(Value::Float),
            );
        }
        if let Some(calibrated) = state.application_reads.get(&key) {
            let calibrated = calibrated.clone();
            return self.finish_read(state, keys, true, calibrated);
        }
        // The calibration remains unresolved while the host's callback runs outside the
        // lock. The driver may not process the deadline before the callback returns (S-B-26).
        if let Some(stop) = state.stop_at(Instant::now()) {
            return ScheduledRead::Ready(Err(stop.clone()));
        }
        drop(state);
        let calibrated = calibration.apply(alias, score).map(Value::Float);
        let finished = Instant::now();
        let mut state = lock(&self.state);
        if let Some(stop) = state.stop_at(finished) {
            return ScheduledRead::Ready(Err(stop.clone()));
        }
        state.application_reads.insert(key, calibrated.clone());
        self.finish_read(state, keys, true, calibrated)
    }

    fn finish_read(
        &self,
        mut state: MutexGuard<'_, State>,
        keys: CallKeys,
        accepted: bool,
        answer: Result<Value, Fault>,
    ) -> ScheduledRead {
        self.record_reply_read(&mut state, keys.logical);
        if accepted && answer.is_ok() && self.launch.writes_application_tier() {
            drop(state);
            if let Err(fault) = self.accept_application_reply(keys) {
                return ScheduledRead::Ready(Err(fault));
            }
            if let Some(stop) = &lock(&self.state).stop {
                return ScheduledRead::Ready(Err(stop.clone()));
            }
        }
        ScheduledRead::Ready(answer)
    }

    /// Synchronously resolves an already-settled tokenizer call (`input_tokens` or `encode`)
    /// inside the current evaluation round so a warm `split`/`trim` completes in one
    /// `with_calls` pass instead of restarting from the first message on every cached token
    /// count. Ordinary model calls go through `admit` and `start_calls` so dispatch-window
    /// admission stays independent of cache warmth and thread scheduling (S-B-16, S-H-1).
    fn resolve_settled_tokenizer<'a>(
        &'a self,
        state: MutexGuard<'a, State>,
        admit: bool,
        alias: &Arc<str>,
        keys: CallKeys,
        call: &Call,
    ) -> MutexGuard<'a, State> {
        let key = keys.logical;
        if !matches!(call.op, "input_tokens" | "encode" | "encode_ids") {
            return state;
        }
        // A tokenizer cache probe does not create a second admission record.
        if !admit
            || state.spare
            || state.stop.is_some()
            || state.deadline().is_some_and(|at| Instant::now() >= at)
            || state.unsettled
            || state.scope_blocker().is_some()
            || state.replies.contains_key(&key)
            || state.waiting.contains_key(&key)
        {
            return state;
        }
        let Some(service) = self.services.aliases.get(&**alias) else {
            return state;
        };
        drop(state);
        self.launch.resolve_settled(
            keys.physical,
            call,
            service,
            self.keeps_results,
            |settled, usage| {
                let mut state = lock(&self.state);
                commit_reply(
                    &mut state,
                    key,
                    settled,
                    Some((alias, CountedEntry::of(keys, call))),
                    Some(Instant::now()),
                    usage,
                )
            },
        );
        lock(&self.state)
    }

    fn admit_read(state: &mut State, read: &ReadOccurrence<'_>, retain: bool) -> ReadGate {
        let ordinal = state.next_ordinal();
        let (gate, decision) = Self::offer(state, read, ordinal);
        if retain
            && !state.spare
            && decision == Decision::Held(HoldReason::Window)
            && let Some(cursor) = state
                .scopes
                .iter()
                .rev()
                .find_map(|scope| scope.regular.blocked.and(scope.cursor))
        {
            state.watch_frontier(cursor.scope, read.request.key, *read.physical);
        }
        let committed = state.send_slot(&read.request.key, read.physical);
        let pending = matches!(gate, ReadGate::Admit(_) | ReadGate::Pending);
        if pending {
            state.mark_unsettled();
        }
        Self::record_occurrence(
            state,
            Some(read.request),
            read.request.kind,
            decision,
            committed,
            pending,
            false,
            read.speculation.is_some(),
        );
        gate
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one admission record with its prefix facts"
    )]
    fn record_occurrence(
        state: &mut State,
        request: Option<AdmissionRequest<'_>>,
        kind: AdmissionKind,
        decision: Decision,
        committed: Option<u32>,
        occupied: bool,
        starts_build: bool,
        conditional: bool,
    ) {
        let ordinal = state.next_ordinal();
        let mandatory = !conditional && !state.spare && state.first_unsettled.is_none();
        let wake = if starts_build {
            Some(ordinal)
        } else {
            Self::admission_wake(state, decision, ordinal)
        };
        if !state.spare
            && (occupied
                || matches!(
                    decision,
                    Decision::Held(
                        HoldReason::Build | HoldReason::ClassifierPrep | HoldReason::DataDependency
                    )
                ))
        {
            state.first_unsettled.get_or_insert(ordinal);
        }
        if !state.spare
            && matches!(
                decision,
                Decision::Held(
                    HoldReason::Window
                        | HoldReason::Prefix
                        | HoldReason::FinderPreflight
                        | HoldReason::AnswersOnly
                        | HoldReason::SettledBehindPrefix
                        | HoldReason::Speculation
                )
            )
        {
            state.first_release_hold.get_or_insert(ordinal);
        }
        #[cfg(test)]
        if matches!(decision, Decision::Admitted | Decision::Owed)
            && let Some(request) = request
        {
            state.logical_admissions.insert(request.key);
        }
        // A retained visit may replay only placement-neutral reads and local window
        // blockers. Preparations, caps and other dependency holds still need real walks.
        if let Some(changes) = &mut state.speculation_changes {
            let retained = request.is_some_and(|request| request.operation == "classify")
                && match decision {
                    Decision::Held(HoldReason::Window) => true,
                    Decision::Admitted
                    | Decision::Joined
                    | Decision::Held(HoldReason::SettledBehindPrefix) => committed
                        .is_some_and(|slot| state.unreleased_sends[slot as usize].is_some()),
                    _ => false,
                };
            *changes += usize::from(!retained);
        }
        let record = AdmissionRecord {
            ordinal,
            key: request.map(|request| request.key),
            committed,
            alias: None,
            kind,
            decision,
            mandatory,
            wake,
            site: request.and_then(|request| request.site),
        };
        Self::record_admission(state, record, request.map(|request| request.alias));
    }

    fn queue_preflight(&self, state: &mut State, ordinal: u32) {
        let reader = state.preparation_reader(ordinal);
        state.finders.queued_preflight.push(reader);
        self.has_preparations.store(true, Ordering::Relaxed);
    }

    fn hold_scope(
        &self,
        state: &mut State,
        kind: AdmissionKind,
        reason: HoldReason,
        waits_for_input: bool,
    ) {
        let ordinal = state.next_ordinal();
        if reason == HoldReason::FinderPreflight && !state.spare {
            self.queue_preflight(state, ordinal);
        }
        state.hold_prefix(state.scopes.len().checked_sub(1), ordinal, waits_for_input);
        Self::record_occurrence(
            state,
            None,
            kind,
            Decision::Held(reason),
            None,
            false,
            false,
            false,
        );
    }

    fn prepare_admission(
        state: &mut State,
        request: AdmissionRequest<'_>,
        classifier: bool,
    ) -> bool {
        let ordinal = state.next_ordinal();
        let depth = state.scopes.len().checked_sub(1);
        let reason = if classifier {
            HoldReason::ClassifierPrep
        } else {
            HoldReason::Build
        };
        let blocker = state.preparation_blocker();
        let ready = state.preparation_room(request.width, blocker).is_ok()
            && (!state.spare || state.spare_split.is_some());
        if ready {
            if state.spare {
                state.spare_split = Some(SpareSplit::PreparingPeer);
            }
            state.block_preparation(depth, ordinal);
        } else {
            state.block_scope(depth, ordinal);
        }
        Self::record_occurrence(
            state,
            Some(request),
            request.kind,
            Decision::Held(reason),
            None,
            false,
            ready,
            false,
        );
        ready
    }

    fn admission_wake(state: &State, decision: Decision, ordinal: u32) -> Option<u32> {
        match decision {
            Decision::Held(HoldReason::Stop) => None,
            Decision::Held(HoldReason::FinderPreflight) => state
                .finders
                .preflight()
                .filter(|&source| source < ordinal)
                .or(state.first_unsettled),
            Decision::Held(_) => state
                .scope_blocker()
                .filter(|&source| source < ordinal)
                .or_else(|| state.scope_head().filter(|&source| source < ordinal))
                .or(state.first_unsettled),
            _ => None,
        }
    }

    fn record_admission(state: &mut State, mut record: AdmissionRecord, alias: Option<&Arc<str>>) {
        record.alias = alias.map(|alias| {
            if let Some(last) = state.admissions.last().and_then(|record| record.alias)
                && state
                    .admission_aliases
                    .get_index(last as usize)
                    .is_some_and(|prior| Arc::ptr_eq(prior, alias))
            {
                return last;
            }
            let index = state
                .admission_aliases
                .get_index_of(alias)
                .unwrap_or_else(|| state.admission_aliases.insert_full(Arc::clone(alias)).0);
            u32::try_from(index).expect("alias index fits in u32")
        });
        state.admissions.push(record);
    }

    fn offer(state: &mut State, read: &ReadOccurrence<'_>, ordinal: u32) -> (ReadGate, Decision) {
        let ReadOccurrence {
            request,
            physical,
            admit,
            finder_search,
            ..
        } = *read;
        if state.spare {
            return Self::offer_owed(state, read, ordinal);
        }
        let settled = state.replies.get(&request.key);
        let depth = state.scopes.len().checked_sub(1);
        if !admit && settled.is_none() {
            return if state.waiting.contains_key(&request.key) {
                (ReadGate::Pending, Decision::Joined)
            } else {
                (ReadGate::Held, Decision::Held(HoldReason::AnswersOnly))
            };
        }
        if let Some(reply) = settled {
            let uncalled = reply.reply.is_unsent_value() && reply.usage_key().is_none();
            if !uncalled && state.first_unsettled.is_some() {
                if let Some(slot) = state.send_slot(&request.key, physical) {
                    state.project_send(slot, request.width);
                }
                return (
                    ReadGate::Pending,
                    Decision::Held(HoldReason::SettledBehindPrefix),
                );
            }
            let reply = reply.clone();
            if state.can_release()
                && let Some(slot) = state.send_slot(&request.key, physical)
            {
                state.release_slot(slot);
            }
            return (ReadGate::Reply(reply), Decision::Settled);
        }
        if let Some(stop) = &state.stop {
            return (
                ReadGate::Stopped(Box::new(stop.clone())),
                Decision::Held(HoldReason::Stop),
            );
        }
        let required = state.first_unsettled.is_none() && state.unknown_predecessors == 0;
        if let Some(waiting) = state.waiting.get_mut(&request.key) {
            waiting
                .get_or_insert_with(|| read.waiting_call(required))
                .0
                .required |= required;
            if let Some(slot) = state.send_slot(&request.key, physical) {
                state.project_send(slot, request.width);
            }
            return (ReadGate::Pending, Decision::Joined);
        }
        if state.scope_blocker().is_some() {
            return (ReadGate::Held, Decision::Held(HoldReason::Prefix));
        }
        if state.finders.preflight().is_some() && finder_search {
            state.block_scope(depth, ordinal);
            return (ReadGate::Held, Decision::Held(HoldReason::FinderPreflight));
        }
        let capped = read
            .call_limit()
            .filter(|&limit| at_cap(state, request.alias, &request.key, limit));
        if let Some(limit) = capped
            && state.first_unsettled.is_none()
        {
            return (ReadGate::Cap(limit), Decision::Held(HoldReason::Cap));
        }
        let width = request.width;
        let shared = state.shared_admission(physical);
        if shared.is_none()
            && let Err(blocked) = state.scope_window(width)
        {
            state.block_window(blocked, ordinal);
            return (ReadGate::Held, Decision::Held(HoldReason::Window));
        }
        if capped.is_some() {
            state.block_scope(depth, ordinal);
            return (ReadGate::Held, Decision::Held(HoldReason::Cap));
        }
        if !Self::reserve_read(state, read, width, shared, ordinal) {
            return (ReadGate::Held, Decision::Held(HoldReason::Speculation));
        }
        (ReadGate::Admit(required), Decision::Admitted)
    }

    fn offer_owed(
        state: &mut State,
        read: &ReadOccurrence<'_>,
        ordinal: u32,
    ) -> (ReadGate, Decision) {
        let ReadOccurrence {
            request, physical, ..
        } = *read;
        let settled = state.replies.get(&request.key);
        let waiting = state.waiting.contains_key(&request.key);
        let depth = state.scopes.len().checked_sub(1);
        if waiting || settled.is_some() {
            return (ReadGate::Held, Decision::Settled);
        }
        if state.stop.is_some() || state.scope_blocker().is_some() {
            return (ReadGate::Held, Decision::Held(HoldReason::Prefix));
        }
        let width = request.width;
        let shared = state.shared_admission(physical);
        if shared.is_none()
            && let Err(blocked) = state.scope_window(width)
        {
            state.block_window(blocked, ordinal);
            return (ReadGate::Held, Decision::Held(HoldReason::Window));
        }
        if read
            .call_limit()
            .is_some_and(|limit| at_cap(state, request.alias, &request.key, limit))
        {
            state.block_scope(depth, ordinal);
            return (ReadGate::Held, Decision::Held(HoldReason::Cap));
        }
        if !Self::reserve_read(state, read, width, shared, ordinal) {
            return (ReadGate::Held, Decision::Held(HoldReason::Speculation));
        }
        (ReadGate::Owed, Decision::Owed)
    }

    fn reserve_read(
        state: &mut State,
        read: &ReadOccurrence<'_>,
        width: usize,
        shared: Option<u32>,
        ordinal: u32,
    ) -> bool {
        if shared.is_none() && !Self::allows_new_reservation(state, read, width) {
            state.block_scope(state.scopes.len().checked_sub(1), ordinal);
            return false;
        }
        state.reserve_send(read.request.key, *read.physical, width, shared);
        true
    }

    fn allows_new_reservation(state: &State, read: &ReadOccurrence<'_>, width: usize) -> bool {
        if read.binding_limit.is_some() {
            return read.speculation.is_none_or(|prefix| {
                read.call_limit().is_some_and(|limit| {
                    limit.saturating_sub(used_calls(state, read.request.alias)) <= width
                }) || admits_reference(
                    prefix,
                    read.request.kind != AdmissionKind::Finder,
                    read.rate,
                )
            });
        }
        let split = state.scopes.iter().any(Scope::is_split);
        if state.spare {
            return split;
        }
        if read.speculation.is_none() && (state.first_unsettled.is_none() || split) {
            return true;
        }
        admits_speculation(
            read.mode,
            read.speculation,
            read.request.kind == AdmissionKind::Paid,
            || estimate(read.call, read.rate).unwrap_or(read.rate),
        )
    }
}

impl Dispatcher<'_> {
    fn kept_token_reply<T: 'static>(&self, request: &Request) -> Option<Arc<T>> {
        let state = lock(&self.state);
        let (_, keys, _) = state.asked.get(&request_key(request))?.as_ref().ok()?;
        state
            .replies
            .get(&keys.logical)?
            .reply
            .kept
            .as_ref()?
            .value
            .downcast_ref::<Arc<T>>()
            .cloned()
    }
}

impl Effects for Dispatcher<'_> {
    fn window_read(&self, alias: &str, cut: &WindowCut) {
        let Some(source) = &cut.read_source else {
            return;
        };
        let allocation = Arc::as_ptr(&cut.payload) as usize;
        let read = || WindowRead {
            payload: Arc::clone(&cut.payload),
            tokens: cut.covered_tokens,
            source: Arc::clone(source),
        };
        let mut state = lock(&self.state);
        if let Some(cuts) = state.window_reads.get_mut(alias) {
            cuts.entry(allocation).or_insert_with(read);
        } else {
            state
                .window_reads
                .insert(alias.to_owned(), IndexMap::from([(allocation, read())]));
        }
    }

    fn match_budget_exhausted(&self) {
        self.launch.trace_match_budget();
    }

    fn placing_windows(&self, active: bool) {
        lock(&self.state).placing_windows = active;
    }

    fn reads_native_window_geometry(&self, alias: &str) -> bool {
        self.services.aliases.get(alias).is_some_and(|service| {
            match service.transport_for("window_spans") {
                Transport::Provider(provider) => provider.reads_native_window_geometry(),
            }
        })
    }

    fn packed_window_ids(&self, alias: &str) -> bool {
        self.services
            .aliases
            .get(alias)
            .is_some_and(|service| match &service.transport {
                Transport::Provider(provider) => provider.packed_window_ids(),
            })
    }

    fn keeps_window_head(&self, alias: &str, input: Option<crate::foundation::ir::NodeId>) -> bool {
        let Some(service) = self.services.aliases.get(alias) else {
            return false;
        };
        service.transport.native_token_heads()
            && service
                .windowing
                .as_ref()
                .and_then(|windowing| self.requests.window_heads.windows.get(windowing))
                .is_some_and(|inputs| inputs.contains(&None) || inputs.contains(&input))
    }

    fn message_head_readers(
        &self,
        alias: &str,
        input: crate::foundation::ir::NodeId,
    ) -> Option<&HashSet<NodeId>> {
        self.requests.window_heads.messages.get(alias)?.get(&input)
    }

    fn model_reply_read(
        &self,
        request: &Request,
        _input: &Input,
        accepted: bool,
    ) -> Result<(), Fault> {
        let window = accepted
            && matches!(
                &request.effect,
                Effect::Model {
                    operation: "classify_windows",
                    ..
                }
            );
        if accepted && !window && !self.launch.has_shared_tier() {
            return Ok(());
        }
        let state = lock(&self.state);
        if let Some(Ok((alias, keys, _))) = state.asked.get(&request_key(request)).cloned()
            && let Some(settled) = state.replies.get(&keys.logical)
        {
            self.requests
                .classification_read(keys.physical, settled, accepted);
            if window {
                self.window_classification_read(&alias, keys.physical, settled);
            }
            if accepted {
                settled.accept_shared_spans();
            }
            drop(state);
            if accepted {
                self.accept_application_reply(keys)?;
            }
        }
        Ok(())
    }

    fn score_note(&self, request: &Request) -> Option<Arc<VerdictNote>> {
        let state = lock(&self.state);
        let (_, keys, call) = state.asked.get(&request_key(request))?.as_ref().ok()?;
        let logical = call
            .built
            .score_key()
            .map_or(keys.logical, |(physical, _)| {
                let service = &self.services.aliases[call.service.as_ref()];
                call.logical_key(physical.with_execution_policy(service, call.op))
            });
        state.replies.get(&logical)?.reply.note.clone()
    }

    fn host_token_ids(&self, request: &Request) -> Option<Arc<Vec<u32>>> {
        self.kept_token_reply(request)
    }

    fn host_encoding(&self, request: &Request) -> Option<Arc<crate::tokens::Encoding>> {
        self.kept_token_reply(request)
    }

    fn native_finder(&self, alias: &str) -> bool {
        self.policy.finders().contains_key(alias)
            && self.services.aliases.get(alias).is_some_and(|service| {
                matches!(&service.transport, Transport::Provider(provider)
                    if crate::pii::is_native_provider(&**provider))
            })
    }

    fn finish_finder_reads(&self) {
        lock(&self.state).finders.reads_finished = true;
    }

    fn finder_preflight_pending(&self) {
        self.hold_scope(
            &mut lock(&self.state),
            AdmissionKind::Finder,
            HoldReason::FinderPreflight,
            false,
        );
    }

    fn call(
        &self,
        request: &Request,
        input: &Input,
        admit: bool,
        scopes: &[ScopeCursor],
    ) -> Option<Result<(CallKey, Arc<Call>), Fault>> {
        Some(
            self.entry(request, input, admit, scopes)
                .map(|(_, keys, call)| (keys.physical, call)),
        )
    }

    fn build(
        &self,
        call: &Call,
        key: Option<CallKey>,
        prepared: &Arc<Prepared>,
        admit: bool,
        scopes: &[ScopeCursor],
    ) -> Result<Option<Arc<ProviderRequest>>, Fault> {
        let key = (
            Arc::clone(&call.service),
            key.expect("the dispatcher keys the call before its build"),
        );
        let mut state = lock(&self.state);
        if let Some(Some(result)) = state.builds.get(&key) {
            return result.clone().map(Some);
        }
        if let Some(stop) = &state.stop {
            return Err(stop.clone());
        }
        if !admit {
            return Ok(None);
        }
        state.sync_scopes(scopes);
        let policy = self.call_policy.for_call(call);
        let request = AdmissionRequest {
            key: call.logical_key(key.1),
            alias: &key.0,
            kind: AdmissionKind::Paid,
            site: None,
            operation: call.op,
            width: policy
                .window(policy.operation(call.op), self.limit.is_some())
                .get(),
        };
        let classifier = call.op == "classify" && prepared.hosts("classify");
        let pending = state.builds.contains_key(&key);
        let ordinal = state.next_ordinal();
        let ready = Self::prepare_admission(&mut state, request, classifier);
        if pending || ready {
            let reader = state.preparation_reader(ordinal);
            let owed = state.spare && ready;
            if pending {
                if let Some(queued) = state
                    .build_queue
                    .iter_mut()
                    .find(|queued| queued.build.key == key)
                {
                    queued.readers.push(reader);
                    queued.owed |= owed;
                }
            } else {
                if classifier {
                    state.classifiers.insert(key.clone());
                }
                state.builds.insert(key.clone(), None);
                state.build_queue.push(QueuedBuild {
                    build: Build {
                        key,
                        call: call.clone(),
                        prepared: Arc::clone(prepared),
                    },
                    ordinal,
                    readers: SmallVec::from_buf([reader]),
                    owed,
                });
                self.has_preparations.store(true, Ordering::Relaxed);
            }
        }
        Ok(None)
    }

    fn ask(&self, request: &Request, input: &Input) -> Asked {
        self.asked(
            request,
            input,
            ReadSite {
                admit: true,
                ..ReadSite::default()
            },
            None,
        )
        .into()
    }

    fn recorded_score_reply(&self, request: &Request) -> Option<Result<Value, Fault>> {
        let state = lock(&self.state);
        let (alias, keys, call) = state.asked.get(&request_key(request))?.as_ref().ok()?;
        let (physical, logical) =
            call.built
                .score_key()
                .map_or((keys.physical, keys.logical), |(key, _)| {
                    let service = &self.services.aliases[alias.as_ref()];
                    let key = key.with_execution_policy(service, call.op);
                    (key, call.logical_key(key))
                });
        if let Some(value) = state.application_reads.get(&logical) {
            return Some(value.clone());
        }
        let resolved = state
            .replies
            .get(&logical)
            .map(|reply| (reply.clone(), state.usage_replies.get(&logical).cloned()));
        let admitted = state.waiting.contains_key(&logical) || sent_at(&state, &logical).is_some();
        let deadline = state.deadline();
        let (alias, call) = (Arc::clone(alias), Arc::clone(call));
        drop(state);
        // A completed speculative reply may be pinned before its binding receives it.
        let resolved = resolved.or_else(|| {
            admitted
                .then(|| self.launch.pinned_reply(physical))
                .flatten()
        });
        let Some((settled, usage)) = resolved else {
            if admitted && let Some(waits) = &mut lock(&self.state).score_evidence_waits {
                waits.insert(physical);
            }
            return None;
        };
        if settled.reply.unsent || !reply_is_timely(deadline, &settled) {
            return None;
        }
        let read_usage = || {
            {
                let mut state = lock(&self.state);
                state.read.insert(logical);
                state
                    .replies
                    .entry(logical)
                    .or_insert_with(|| settled.clone());
            }
            if let Some(usage) = &usage {
                self.launch.record_usage_read(self.rule, usage);
            }
        };
        let answer = settled.reply.for_alias(&alias);
        if let Some(heads) = &settled.reply.classifier_heads
            && answer.is_ok()
            && let Some(index) = self.classifier_head(&alias, &call)
            && heads.contains(index)
        {
            read_usage();
            let windows = call.op == "classify_windows";
            if !windows && let Some(fault) = character_window_chunks(&alias, &call, &answer) {
                return Some(Err(fault));
            }
            return Some(heads.read(&alias, index, windows));
        }
        let answer = self.headed(&alias, &call, answer);
        let result = match (self.calibration(&alias, &call), answer) {
            (Some(calibration @ ScoreCalibration::Table(_)), Ok(Value::Float(score))) => {
                Some(calibration.apply(&alias, score).map(Value::Float))
            }
            (Some(ScoreCalibration::Callback(_)), Ok(Value::Float(_))) => None,
            (_, answer) => Some(answer),
        };
        if result.is_some() {
            read_usage();
        }
        result
    }

    fn scheduled_read(
        &self,
        request: &Request,
        input: &Input,
        site: ReadSite<'_>,
        attribution: Option<&mut Answered>,
    ) -> ScheduledRead {
        self.asked(request, input, site, attribution)
    }

    fn admission_scope(&self, scopes: &[ScopeCursor]) {
        lock(&self.state).sync_scopes(scopes);
    }

    fn admission_head(&self) -> Option<CallKey> {
        let state = lock(&self.state);
        state.head_admission()?.key
    }

    fn admits_more(&self, scopes: &[ScopeCursor]) -> bool {
        let mut state = lock(&self.state);
        state.sync_scopes(scopes);
        state.preparation_blocker().is_none() && state.stop.is_none()
    }

    fn temporal_width(&self) -> u32 {
        self.call_policy.widest(self.limit.is_some())
    }

    fn caps_temporal_waves(&self) -> bool {
        self.limit.is_some()
    }

    fn offers_settled_spares(&self) -> bool {
        self.limit.is_some()
    }

    fn temporal_room(&self, scopes: &[ScopeCursor], width: usize) -> bool {
        let mut state = lock(&self.state);
        state.sync_scopes(scopes);
        state.stop.is_none() && state.scope_blocker().is_none() && state.scope_window(width).is_ok()
    }

    fn retire_preparations(&self, scope: u32) -> bool {
        if !self.has_preparations.load(Ordering::Relaxed) {
            return false;
        }
        let mut state = lock(&self.state);
        let retired = state.retire_preparations(Some(scope));
        self.has_preparations.store(
            !state.build_queue.is_empty() || !state.finders.queued_preflight.is_empty(),
            Ordering::Relaxed,
        );
        retired
    }

    fn fold_admissions(&self) -> Option<&dyn FoldAdmissions> {
        Some(self)
    }

    fn defer(&self) {
        self.hold_scope(
            &mut lock(&self.state),
            AdmissionKind::Dependency,
            HoldReason::DataDependency,
            false,
        );
    }

    fn defer_input(&self) {
        self.hold_scope(
            &mut lock(&self.state),
            AdmissionKind::Dependency,
            HoldReason::DataDependency,
            true,
        );
    }

    fn project_pending(&self, scopes: &[ScopeCursor], pending: &[PendingAdmission]) {
        let mut state = lock(&self.state);
        state.speculation_changed();
        state.sync_scopes(scopes);
        for &PendingAdmission { slot, width } in pending {
            state.project_send(slot, width);
        }
    }

    fn settle_member(&self, cursor: ScopeCursor) {
        lock(&self.state).settle_scope(cursor.scope, Some(cursor.member));
    }

    fn settle_scope(&self, scope: u32) {
        lock(&self.state).settle_scope(scope, None);
    }

    fn release_send(&self, slot: u32) {
        let mut state = lock(&self.state);
        if state.can_release() {
            state.release_slot(slot);
        }
    }

    fn spare(&self, on: bool) -> bool {
        let mut state = lock(&self.state);
        state.spare = on;
        let previous = state.spare_split.take();
        if on {
            if state.scopes.last().is_some_and(Scope::is_split) {
                state.spare_split = Some(SpareSplit::OfferingPeers);
            }
            state.root.owed = ScopeWindow::default();
            for scope in &mut state.scopes {
                scope.owed = ScopeWindow {
                    deciding: scope.cursor.map(|cursor| cursor.member),
                    ..ScopeWindow::default()
                };
            }
        }
        previous == Some(SpareSplit::PreparingPeer)
    }

    fn after_unknown(&self, enter: bool) {
        let mut state = lock(&self.state);
        if enter {
            state.unknown_predecessors += 1;
        } else {
            state.unknown_predecessors -= 1;
        }
    }
}

impl FoldAdmissions for Dispatcher<'_> {
    fn speculative_member(&self, scopes: &[ScopeCursor]) -> SpeculativeMember {
        let mut state = lock(&self.state);
        state.sync_scopes(scopes);
        if state.stop.is_some() || state.scope_blocker().is_some() {
            return SpeculativeMember::Blocked;
        }
        if state.first_unsettled.is_none() {
            return SpeculativeMember::Walk(None);
        }
        let cursor = scopes.last().expect("a speculative fold");
        if let Some(end) = state
            .scope_sends
            .get(&cursor.scope)
            .and_then(|sends| sends.retained.end(cursor.member))
        {
            return SpeculativeMember::Retained(end);
        }
        SpeculativeMember::Walk(Some(*state.speculation_changes.get_or_insert(0)))
    }

    fn retain_member(&self, scopes: &[ScopeCursor], checkpoint: usize) {
        let mut state = lock(&self.state);
        if state.speculation_changes != Some(checkpoint) {
            return;
        }
        state.sync_scopes(scopes);
        if state.scope_blocker().is_some() {
            return;
        }
        let cursor = scopes.last().expect("a speculative fold");
        if let Some(sends) = state.scope_sends.get_mut(&cursor.scope)
            && sends.charged(cursor.member) != 0
        {
            sends.retained.insert(cursor.member);
        }
    }

    fn reset_speculation(&self, scope: u32) {
        let mut state = lock(&self.state);
        if let Some(sends) = state.scope_sends.get_mut(&scope)
            && (!sends.retained.0.is_empty() || sends.frontier.is_some())
        {
            sends.retained.0.clear();
            state.dirty_frontier(scope);
            state.forget_frontier(scope);
        }
    }

    fn at_settled_prefix(&self) -> bool {
        lock(&self.state).can_release()
    }
}

impl Dispatcher<'_> {
    /// The binding's state, locked, once `key`, a call of `alias` not yet answered or
    /// admitted, is settled as an unsent reply when its transport finds before admission that
    /// it sends nothing ([`Provider::sends_nothing`](crate::services::effect::Provider::sends_nothing)): the
    /// call is read as a missing value, as any settled reply is read, and is never admitted or
    /// counted, so it uses none of the cap, bills nothing and names no model (S-E-3, S-B-18,
    /// S-G-48), as Quarry decides that a call applies before its budget. The transport
    /// is asked outside the binding's lock, since a classification's builder renders its input
    /// to tell; a binding stopped meanwhile records nothing.
    fn settled_unsent(&self, alias: &str, keys: CallKeys, call: &Call) -> MutexGuard<'_, State> {
        let key = keys.logical;
        let state = lock(&self.state);
        let Some(transport) = self
            .services
            .aliases
            .get(alias)
            .map(|alias| alias.transport_for(call.op))
        else {
            return state;
        };
        if state.stop.is_some()
            || state.replies.contains_key(&key)
            || state.waiting.contains_key(&key)
        {
            return state;
        }
        drop(state);
        let nothing = match transport {
            // Skip inspecting a provider request if the program's tier 1 already has its answer.
            Transport::Provider(provider) => {
                let empty_text = call.op == "classify"
                    && call.built.request().is_some_and(|ready| {
                        ready.is_ok_and(|request| request.text.as_deref() == Some(""))
                    });
                empty_text
                    || (!self.tier1.has_live_call(&keys.physical) && provider.sends_nothing(call))
            }
        };
        let mut state = lock(&self.state);
        if nothing && state.stop.is_none() {
            state.wake_frontiers(key);
            let now = Instant::now();
            state
                .replies
                .entry(key)
                .or_insert_with(|| Settled::new(Reply::unsent(), now, now));
        }
        state
    }

    /// The configured head of a scalar or token-window classification.
    fn classifier_head(&self, alias: &str, call: &Call) -> Option<usize> {
        match call.op {
            "classify" => self.services.aliases.get(alias)?.head,
            "classify_windows" => Some(self.policy.tokens().get(alias)?.class_index),
            _ => None,
        }
    }

    /// A scalar classification answer read at the alias's head (S-E-2).
    fn headed(
        &self,
        alias: &str,
        call: &Call,
        answer: Result<Value, Fault>,
    ) -> Result<Value, Fault> {
        if call.op != "classify" {
            return answer;
        }
        let Some(index) = self.classifier_head(alias, call) else {
            return answer;
        };
        if let Some(fault) = character_window_chunks(alias, call, &answer) {
            return Err(fault);
        }
        crate::providers::read::read_head(&answer?, index).map_err(|cause| {
            Fault::error(
                FailureType::InvalidOutput,
                format!("Inference model '{alias}' {cause}"),
            )
        })
    }

    /// The spans the spans read `call` of `alias` reads in reply `key`, decoded by the alias's
    /// transport with the call's threshold once per scan (S-E-9, S-E-62). A decoder runs
    /// outside the binding's lock, as a calibration callback does, so the driver can stop the
    /// binding meanwhile: its deadline or cancellation cancels the decoder, and a stopped
    /// binding reads its stop, not spans decoded after it (S-B-24, S-B-28).
    fn spans_read(
        &self,
        state: MutexGuard<'_, State>,
        keys: CallKeys,
        alias: &Arc<str>,
        call: &Call,
    ) -> ScheduledRead {
        let key = keys.logical;
        if let Some(stop) = state.stop_at(Instant::now()) {
            return ScheduledRead::Ready(Err(stop.clone()));
        }
        let settled = state.replies[&key].clone();
        drop(state);
        let threshold_index = if call.op == "window_spans" { 2 } else { 0 };
        let threshold = match call.args.get(threshold_index) {
            Some(Payload::Float(value)) => Some(value.to_bits()),
            Some(Payload::Int(text)) => text.parse::<f64>().ok().map(f64::to_bits),
            _ => None,
        };
        // The serial driver cannot dispatch its own cancellation message while decoding.
        let stopped =
            || self.launch.is_cancelled() || lock(&self.state).stop_at(Instant::now()).is_some();
        let structured =
            call.op == "spans" && matches!(call.args.get(1), Some(Payload::Bool(false)));
        let decoded = self.requests.decoded(
            &(key, threshold, call.window_decoder_key(), structured),
            &stopped,
            || match self.services.aliases.get(&**alias).map(|a| &a.transport) {
                Some(route) if route.native_token_heads() && call.op == "window_spans" => {
                    let class = self.policy.tokens()[&**alias]
                        .spans_class_index
                        .expect("a window spans call has a checked head");
                    super::window_heads::decode(alias, class, call, &settled.reply, &stopped)
                }
                Some(route) if route.native_token_heads() && call.keeps_message_head() => {
                    if structured {
                        if settled.reply.window_token_head().is_none() && settled.reply.answer.is_err() {
                            return Some(settled.reply.for_alias(alias));
                        }
                        return Some(Err(Fault::error(
                            FailureType::Configuration,
                            format!("Inference model '{alias}' finds spans in one text, but was sent messages: configure spans.input.builder"),
                        )));
                    }
                    let class = self.policy.tokens()[&**alias].spans_class_index
                        .expect("a message span read has a checked head");
                    super::window_heads::decode_messages(alias, class, call, &settled.reply, &stopped)
                }
                Some(Transport::Provider(provider)) => {
                    let application = self.launch.application.as_ref().map(|scan| ApplicationCall {
                        scan,
                        rule: self.rule,
                    });
                    provider.decode_spans_in_scan(alias, call, &settled.reply, &stopped, application)
                }
                _ => Some(settled.reply.for_alias(alias)),
            },
        );
        let mut state = lock(&self.state);
        if let Some(stop) = state.stop_at(Instant::now()) {
            return ScheduledRead::Ready(Err(stop.clone()));
        }
        if self.launch.is_cancelled() {
            return ScheduledRead::Ready(Err(Fault::stop(
                crate::foundation::fault::StopKind::Cancelled,
                "the scan was cancelled",
            )));
        }
        let Some(decoded) = decoded else {
            return ScheduledRead::Ready(Err(Fault::error(
                FailureType::Internal,
                "the span decoder ended without a reply",
            )));
        };
        if !state.finders.reads_finished && call.op == "spans" {
            if let Some(read) = settled.reply.finder_read()
                && let Some(partial) = &read.partial
            {
                state
                    .finders
                    .partial_reads
                    .entry((Arc::clone(alias), read.batch))
                    .or_insert_with(|| partial.clone());
            }
            if let Err(fault) = &decoded
                && !fault.is_pending()
                && !fault.is_stop()
                && fault.failure_type != FailureType::SizeLimit
                && let Some(service) = self.services.aliases.get(&**alias)
                && matches!(&service.transport, Transport::Provider(provider)
                    if provider.reads_finder_text() && !provider.in_process())
            {
                state.finders.fault.get_or_insert_with(|| fault.clone());
            }
        }
        if settled.reply.format == ReplyFormat::ClassifierChunks
            || (call.op == "window_spans" && settled.reply.answer.is_ok())
        {
            self.requests
                .classification_read(keys.physical, &settled, decoded.is_ok());
        }
        if decoded.is_ok() && !settled.reply.unsent {
            self.record_call_read(&mut state, keys.physical, &settled);
        }
        self.record_reply_read(&mut state, key);
        ScheduledRead::Ready(decoded)
    }

    fn accept_application_reply(&self, keys: CallKeys) -> Result<(), Fault> {
        if !self.launch.writes_application_tier() {
            return Ok(());
        }
        if let Some(fault) = lock(&self.state).cache_failures.get(&keys.logical).cloned() {
            return Err(fault);
        }
        self.launch
            .accept_application_reply(keys.physical)
            .inspect_err(|fault| {
                lock(&self.state)
                    .cache_failures
                    .insert(keys.logical, fault.clone());
            })
    }

    fn record_reply_read(&self, state: &mut State, key: CallKey) {
        state.read.insert(key);
        self.record_usage_read(state, key);
    }

    fn record_usage_read(&self, state: &mut State, key: CallKey) {
        if let Some(flight) = state.usage_replies.remove(&key) {
            self.launch.record_usage_read(self.rule, &flight);
        }
    }

    fn record_call_read(&self, state: &mut State, key: CallKey, settled: &Settled) {
        state.reads.push(key);
        self.tier1
            .touch_live_call(&key, settled.physical().retained());
    }

    fn window_classification_read(&self, alias: &Arc<str>, key: CallKey, settled: &Settled) {
        self.requests.window_classification_read(
            alias,
            &self.services.aliases[&**alias].model,
            key,
            settled,
            self.scan,
        );
    }

    /// The calibration alias `alias`'s reads of `call` apply: its score calibration, for a
    /// `score` call (S-E-19).
    fn calibration(&self, alias: &str, call: &Call) -> Option<&ScoreCalibration> {
        if call.op != "score" {
            return None;
        }
        self.services
            .aliases
            .get(alias)
            .and_then(|service| service.calibration.as_ref())
    }
}

/// Quarry cuts the input of a character-window classification itself (S-E-56).
fn character_window_chunks(
    alias: &str,
    call: &Call,
    answer: &Result<Value, Fault>,
) -> Option<Fault> {
    if let (Payload::Text(_), Ok(Value::List(chunks))) = (&call.input, answer)
        && chunks.len() != 1
    {
        return Some(Fault::error(
            FailureType::InvalidOutput,
            format!(
                "Inference model '{alias}' cut a character window into {} chunks; Quarry cuts its input",
                chunks.len()
            ),
        ));
    }
    None
}

fn record_counted(state: &mut State, alias: Arc<str>, key: CallKey, entry: CountedEntry) {
    if state.placing_windows {
        debug_assert!(entry.tokenizer, "placement only asks for tokenizer replies");
        return;
    }
    let previous = state
        .counted
        .entry(Arc::clone(&alias))
        .or_default()
        .insert(key, entry);
    let was_charged = previous.is_some_and(|old| old.charged);
    match (was_charged, entry.charged) {
        (false, true) => *state.charged.entry(alias).or_default() += 1,
        (true, false) => {
            if let Some(count) = state.charged.get_mut(&alias) {
                *count = count.saturating_sub(1);
            }
        }
        _ => {}
    }
}

fn at_cap(state: &State, alias: &Arc<str>, key: &CallKey, limit: usize) -> bool {
    let known = state
        .counted
        .get(alias)
        .is_some_and(|keys| keys.contains_key(key));
    !known && used_calls(state, alias) >= limit
}

fn used_calls(state: &State, alias: &Arc<str>) -> usize {
    let charged = state.charged.get(alias).copied().unwrap_or(0);
    let base = state.base.get(alias).map_or(0, BTreeSet::len);
    charged.saturating_sub(base)
}

fn call_limit(alias: &str, limit: usize) -> Fault {
    Fault::stop(
        crate::foundation::fault::StopKind::ModelCallLimit,
        format!("Inference model '{alias}' reached its model-call limit (max_model_calls={limit})"),
    )
}

fn sent_at(state: &State, key: &CallKey) -> Option<Instant> {
    state.sent.get(key)?.sent_at()
}

fn reply_is_timely(deadline: Option<Instant>, settled: &Settled) -> bool {
    on_time(
        deadline,
        settled.finished,
        settled.reply.past_deadline,
        None,
    )
}

/// A reply counts only when it finished strictly before the deadline, was not marked past
/// it, and is committed strictly before it (S-B-26).
pub(super) fn on_time(
    deadline: Option<Instant>,
    finished: Instant,
    past_deadline: bool,
    now: Option<Instant>,
) -> bool {
    deadline.is_none_or(|at| !past_deadline && finished < at && now.is_none_or(|now| now < at))
}

fn commit_reply(
    state: &mut State,
    key: CallKey,
    settled: Settled,
    count: Option<(&Arc<str>, CountedEntry)>,
    now: Option<Instant>,
    usage: Option<crate::services::accounting::FlightUsage>,
) -> Resolved {
    if settled.never_sent() {
        uncount(state, key);
    }
    if state.stop.is_some()
        || !on_time(
            state.deadline(),
            settled.finished,
            settled.reply.past_deadline,
            now,
        )
    {
        return Resolved::Rejected;
    }
    if let Some((alias, entry)) = count
        && !settled.never_sent()
    {
        record_counted(state, Arc::clone(alias), key, entry);
    }
    let joined_send = state.joined_in_flight.remove(&key)
        && matches!(
            settled.usage_key(),
            Some(UsageKey::Flight(_) | UsageKey::Finder(_))
        );
    if !joined_send && state.sent.get(&key).and_then(SendRecord::sent_at).is_none() {
        state.forget_send(key);
    }
    let waited = state.waiting.remove(&key).is_some();
    state.settle_send(key);
    if let Entry::Vacant(entry) = state.replies.entry(key) {
        entry.insert(settled);
        if let Some(usage) = usage {
            state.usage_replies.insert(key, usage);
        }
    }
    if waited && state.classifiers.is_empty() {
        Resolved::Wake
    } else {
        Resolved::Accepted
    }
}

fn uncount(state: &mut State, key: CallKey) {
    state.forget_send(key);
    for (alias, keys) in &mut state.counted {
        if keys.remove(&key).is_some_and(|entry| entry.charged)
            && let Some(count) = state.charged.get_mut(alias)
        {
            *count = count.saturating_sub(1);
        }
    }
    for keys in state.base.values_mut() {
        keys.remove(&key);
    }
}
