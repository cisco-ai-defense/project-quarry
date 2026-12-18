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

//! Typed tokenization facade over [`crate::services::cache::Tier1`] (S-H-8, S-H-10, S-H-18):
//! token counts per rendered block (kept, `bounds.ttl` after last use), encodings with offsets
//! (spare, 300 seconds from storing), and cut results (spare, 300 seconds from storing). Keys
//! are SHA-256 of a typed encoding of everything that decides the value: the tokenizer file's
//! digest, and the block's text digest or the cut's arguments.
//!
//! All entries live in [`crate::services::cache::tier1`]'s unified [`Tier1`], governed by
//! `model_cache` bounds and cleared by `clear_result_cache()`. Within one scan, encodings and
//! cuts read or computed inside [`with_scan_pins`] are also pinned on [`ScanPins`] (owned by
//! [`crate::eval::ScanState`]) so mid-scan eviction or `clear_result_cache()` never forces a
//! second encode in the same scan (S-H-17).
//!
//! A count or an encoding, a leaf, is computed once per process generation (S-H-33): a reader
//! that misses gets the key's [`Filling`], and readers of a key another thread is filling wait
//! for it, except in the first pass of the tokens' parallel map, which skips the key and waits
//! for it last (`tokens::at_once`). A filling counts as one compute-once claim of its thread
//! while it lives (`foundation::once::Claim`). A filling dropped unfilled, by an error or a panic,
//! hands the key to the next waiter. A filler holds its key only for one tokenizer call, which
//! runs no pool work, so a waiter always waits for a running thread. A cut, made from many
//! leaves and perhaps by parallel work, is a composite: it is stored if absent and nobody waits
//! for it, so a reader that misses makes it again from the cached leaves.

use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use super::tokenizer::Encoding;
use crate::foundation::key_hash::KeyHasher;
use crate::foundation::key_hash::text_digest;
use crate::services::cache;
use crate::services::cache::Filling as Tier1Filling;
use crate::services::cache::Lifetime;
use crate::services::cache::SPARE_LIFETIME;
use crate::services::cache::Slot as Tier1Slot;
use crate::services::cache::Tier1;
use crate::services::cache::Tier1Key;
use crate::services::cache::Tier1Value;

#[cfg(kani)]
mod kani_proofs;

/// A cache key: SHA-256 of a typed encoding.
pub type Key = [u8; 32];

/// A typed key: each part length-prefixed, so no two different inputs share an encoding.
#[must_use]
pub fn key(kind: &str, tokenizer: [u8; 32], parts: &[&[u8]]) -> Key {
    let mut hash = KeyHasher::new();
    encode_key(kind, &tokenizer, parts, |bytes| hash.update(bytes));
    hash.finish()
}

fn encode_key(kind: &str, tokenizer: &Key, parts: &[&[u8]], mut update: impl FnMut(&[u8])) {
    key_header(kind, tokenizer, &mut update);
    for part in parts {
        key_part(part, &mut update);
    }
}

fn key_header(kind: &str, tokenizer: &Key, update: &mut impl FnMut(&[u8])) {
    key_part(kind.as_bytes(), update);
    key_part(tokenizer, update);
}

fn key_part(part: &[u8], update: &mut impl FnMut(&[u8])) {
    update(&(part.len() as u64).to_le_bytes());
    update(part);
}

/// A cut result of any kind: a split plan, a token cut.
type Cut = Arc<dyn Any + Send + Sync>;

/// Scan-local pins for spare token encodings and cut results (S-H-17), owned by
/// [`crate::eval::ScanState`] and dropped when its scan returns so mid-scan eviction or
/// `clear_result_cache()` never forces re-tokenization inside the same scan. Also carries
/// the [`Tier1`] store that this scan reads and writes.
pub(crate) struct ScanPins {
    tier1: Arc<Tier1>,
    shared: Option<crate::services::shared::Tier>,
    encodings: Mutex<HashMap<Key, Arc<Encoding>>>,
    cuts: Mutex<HashMap<Key, Cut>>,
    shared_plans: Mutex<HashMap<crate::services::call::CallKey, Option<super::TokenError>>>,
}

impl Default for ScanPins {
    fn default() -> ScanPins {
        ScanPins::new(cache::tier1())
    }
}

impl ScanPins {
    /// Scan-local pins backed by `tier1`.
    #[must_use]
    pub fn new(tier1: Arc<Tier1>) -> ScanPins {
        Self::with_shared(tier1, None)
    }

    pub(crate) fn with_shared(
        tier1: Arc<Tier1>,
        shared: Option<crate::services::shared::Tier>,
    ) -> Self {
        ScanPins {
            tier1,
            shared,
            encodings: Mutex::default(),
            cuts: Mutex::default(),
            shared_plans: Mutex::default(),
        }
    }

    /// The Tier 1 store this scan reads and writes.
    #[must_use]
    pub(crate) fn tier1(&self) -> Arc<Tier1> {
        Arc::clone(&self.tier1)
    }

    fn get_encoding(&self, key: &Key) -> Option<Arc<Encoding>> {
        self.encodings
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(key)
            .cloned()
    }

    fn insert_encoding(&self, key: Key, encoding: Arc<Encoding>) {
        self.encodings
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(key)
            .or_insert(encoding);
    }

    fn get_cut(&self, key: &Key) -> Option<Cut> {
        self.cuts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(key)
            .cloned()
    }

    fn insert_cut(&self, key: Key, cut: Cut) {
        self.cuts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(key)
            .or_insert(cut);
    }

    fn remove_cut<T: Send + Sync + 'static>(&self, key: &Key, found: &Arc<T>) {
        let mut cuts = self.cuts.lock().unwrap_or_else(PoisonError::into_inner);
        if cuts
            .get(key)
            .is_some_and(|cut| std::ptr::addr_eq(Arc::as_ptr(cut), Arc::as_ptr(found)))
        {
            cuts.remove(key);
        }
    }
}

thread_local! {
    static ACTIVE_PINS: RefCell<Option<Arc<ScanPins>>> = const { RefCell::new(None) };
}

/// Returns the active scan's [`ScanPins`], when running inside [`with_scan_pins`].
pub(crate) fn current_scan_pins() -> Option<Arc<ScanPins>> {
    ACTIVE_PINS.with(|cell| cell.borrow().clone())
}

/// Returns the active scan's [`Tier1`] store when inside [`with_scan_pins`], else the default
/// process Tier 1 store.
pub(crate) fn active_tier1() -> Arc<Tier1> {
    current_scan_pins().map_or_else(cache::tier1, |pins| pins.tier1())
}

pub(crate) fn active_shared() -> Option<crate::services::shared::Tier> {
    ACTIVE_PINS.with(|cell| cell.borrow().as_ref()?.shared.clone())
}

pub(super) fn shared_missed(key: crate::services::call::CallKey) -> bool {
    current_scan_pins().is_some_and(|pins| {
        pins.shared_plans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .is_some_and(Option::is_none)
    })
}

pub(super) fn mark_shared_miss(key: crate::services::call::CallKey) {
    if let Some(pins) = current_scan_pins() {
        pins.shared_plans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(key)
            .or_insert(None);
    }
}

pub(super) fn shared_plan_fault(
    key: crate::services::call::CallKey,
) -> Result<(), super::TokenError> {
    if let Some(fault) = current_scan_pins().and_then(|pins| {
        pins.shared_plans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned()
            .flatten()
    }) {
        return Err(fault);
    }
    Ok(())
}

pub(super) fn reject_shared_plan(
    key: crate::services::call::CallKey,
    error: super::TokenError,
) -> super::TokenError {
    if let Some(pins) = current_scan_pins() {
        pins.shared_plans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, Some(error.clone()));
    }
    active_tier1().reject_shared(key);
    error
}

pub(super) fn shared_plan_rejected(
    tier1: &Tier1,
    key: crate::services::call::CallKey,
) -> Result<bool, super::TokenError> {
    shared_plan_fault(key)?;
    Ok(tier1.rejected_shared(key) && !crate::services::shared_reads::requested(key))
}

pub(super) fn shared_counts(
    tier: &crate::services::shared::Tier,
    keys: &[Key],
) -> Result<Vec<Option<usize>>, super::TokenError> {
    use crate::services::shared;
    let keys: Vec<_> = keys
        .iter()
        .map(|key| shared::key(b"token-count/1", &[key]))
        .collect();
    shared::read_frames(tier, &keys)
        .map_err(super::TokenError::tier)?
        .into_iter()
        .map(|result| {
            result
                .map(|frame| frame.as_deref().and_then(shared_count))
                .map_err(super::TokenError::tier)
        })
        .collect()
}

pub(super) fn shared_count(frame: &crate::services::shared::Frame) -> Option<usize> {
    use crate::services::shared;
    let count = shared::decompressed::<usize>(frame)?;
    // A tokenizer's token vector cannot exceed the allocation limit for its u32 IDs.
    if count <= (isize::MAX as usize) / size_of::<u32>() {
        Some(count)
    } else {
        shared::report("read", &shared::TierError::InvalidFrame);
        None
    }
}

pub(super) fn store_shared_count(
    tier: &crate::services::shared::Tier,
    key: &Key,
    count: usize,
) -> Result<(), super::TokenError> {
    use crate::services::shared;
    shared::put(tier, shared::key(b"token-count/1", &[key]), &count)
        .map_err(super::TokenError::tier)?;
    Ok(())
}

impl ScanPins {
    pub(crate) fn has_shared(&self) -> bool {
        self.shared.is_some()
    }
}

/// Runs `work` with `pins` installed as the thread's active scan-local pin table, restoring the
/// previous binding on return or panic.
pub(crate) fn with_scan_pins<T>(pins: &Arc<ScanPins>, work: impl FnOnce() -> T) -> T {
    struct Reset(Option<Arc<ScanPins>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE_PINS.with(|cell| *cell.borrow_mut() = self.0.take());
        }
    }
    let previous = ACTIVE_PINS.with(|cell| cell.borrow_mut().replace(Arc::clone(pins)));
    let _reset = Reset(previous);
    work()
}

/// Runs `work` with `pins` installed when `Some`, otherwise directly.
pub(crate) fn with_optional_scan_pins<T>(
    pins: Option<&Arc<ScanPins>>,
    work: impl FnOnce() -> T,
) -> T {
    match pins {
        Some(pins) => with_scan_pins(pins, work),
        None => work(),
    }
}

/// A key's state for one reader.
pub enum Slot<V, F> {
    /// Its live value.
    Found(V),
    /// The key is this reader's to fill; readers that come meanwhile wait for it.
    Fill(F),
    /// Another thread fills the key and this reader asked not to wait (carrying a waiter on
    /// that peer's flight so the caller can read the published value even when retention is
    /// declined), or the key holds a value of another kind (`None`).
    Busy(Option<crate::services::cache::Waiter>),
}

/// A key this thread fills in [`Tier1`]: storing its value wakes readers waiting for it;
/// dropped unfilled, it hands the key to one of them.
pub struct Filling<'a, V> {
    inner: Tier1Filling<'a>,
    key: Key,
    _marker: PhantomData<V>,
}

impl Filling<'_, usize> {
    /// Stores a count.
    pub fn count(self, count: usize) {
        self.inner.store(Tier1Value::TokenCount(count), 0);
    }
}

impl Filling<'_, Arc<Encoding>> {
    /// Stores an encoding, a spare entry, and pins it for the active scan if any.
    pub fn encoding(self, encoding: Arc<Encoding>) {
        if let Some(pins) = current_scan_pins() {
            pins.insert_encoding(self.key, Arc::clone(&encoding));
        }
        self.inner.store(Tier1Value::TokenEncoding(encoding), 0);
    }
}

fn timeout(wait: bool) -> Option<Duration> {
    if wait { None } else { Some(Duration::ZERO) }
}

/// The key of a block's count, computed once per block and check.
#[must_use]
pub fn block_count_key(tokenizer: [u8; 32], block: &str) -> Key {
    block_count_digest_key(tokenizer, &text_digest(block))
}

pub(super) fn block_count_digest_key(tokenizer: [u8; 32], digest: &Key) -> Key {
    key("block-count-v1", tokenizer, &[digest])
}

pub(super) fn block_count_keys(tokenizer: [u8; 32], blocks: &[&str]) -> Vec<Key> {
    let mut header = KeyHasher::new();
    key_header("block-count-v1", &tokenizer, &mut |bytes| {
        header.update(bytes);
    });
    header.update(32u64.to_le_bytes());
    blocks
        .iter()
        .map(|block| {
            let mut hash = header.clone();
            hash.update(text_digest(block));
            hash.finish()
        })
        .collect()
}

/// A block's cached count in `tier1`, by its key, without filling or waiting.
#[must_use]
pub fn block_count(tier1: &Tier1, key: &Key) -> Option<usize> {
    match tier1.read_value(&Tier1Key::Token(*key))?.0 {
        Tier1Value::TokenCount(count) => Some(count),
        _ => None,
    }
}

/// Cached counts for a batch of block keys in Tier 1.
#[must_use]
pub fn block_counts(tier1: &Tier1, keys: &[Key]) -> Vec<Option<usize>> {
    tier1.read_token_counts(keys)
}

/// A count's slot in `tier1` by its key: a block's count, or its cover bound under
/// [`block_floor_key`]. With `wait` false, a key another thread fills is [`Slot::Busy`].
#[must_use]
pub fn count_slot<'a>(tier1: &'a Tier1, key: &Key, wait: bool) -> Slot<usize, Filling<'a, usize>> {
    match tier1.slot(Tier1Key::Token(*key), Lifetime::Kept, timeout(wait)) {
        Tier1Slot::Found(Tier1Value::TokenCount(count)) => Slot::Found(count),
        Tier1Slot::Found(_) => Slot::Busy(None),
        Tier1Slot::Busy(waiter) => Slot::Busy(Some(waiter)),
        Tier1Slot::Fill(inner) => Slot::Fill(Filling {
            inner,
            key: *key,
            _marker: PhantomData,
        }),
    }
}

/// The key of a block's cover bound (S-E-44), from the block's count key: a block the cover
/// proof settles is never encoded, so its count never reaches the cache, and without the floor
/// every later check spells it again.
#[must_use]
pub fn block_floor_key(tokenizer: [u8; 32], count: &Key) -> Key {
    key("block-floor-v1", tokenizer, &[&count[..]])
}

/// The slot for a count with special tokens, addressed by the prepared text digest.
pub(super) fn special_count_digest_slot<'a>(
    tier1: &'a Tier1,
    tokenizer: [u8; 32],
    digest: &Key,
    wait: bool,
) -> Slot<usize, Filling<'a, usize>> {
    let key = key("special-count-v1", tokenizer, &[digest]);
    count_slot(tier1, &key, wait)
}

/// A text's cached encoding, without filling or waiting.
#[must_use]
pub fn encoding(tokenizer: [u8; 32], text: &str) -> Option<Arc<Encoding>> {
    encoding_digest(tokenizer, &text_digest(text))
}

pub(super) fn encoding_digest(tokenizer: [u8; 32], digest: &Key) -> Option<Arc<Encoding>> {
    let key = key("encoding-v1", tokenizer, &[digest]);
    let pins = current_scan_pins();
    if let Some(found) = pins.as_ref().and_then(|pins| pins.get_encoding(&key)) {
        return Some(found);
    }
    match active_tier1().read_value(&Tier1Key::Token(key))?.0 {
        Tier1Value::TokenEncoding(encoding) => {
            if let Some(pins) = pins {
                pins.insert_encoding(key, Arc::clone(&encoding));
            }
            Some(encoding)
        }
        _ => None,
    }
}

/// The spare slot for an encoding, addressed by the prepared text digest.
pub(super) fn encoding_digest_slot<'a>(
    tier1: &'a Tier1,
    tokenizer: [u8; 32],
    digest: &Key,
    wait: bool,
) -> Slot<Arc<Encoding>, Filling<'a, Arc<Encoding>>> {
    let key = key("encoding-v1", tokenizer, &[digest]);
    let pins = current_scan_pins();
    if let Some(found) = pins.as_ref().and_then(|pins| pins.get_encoding(&key)) {
        return Slot::Found(found);
    }
    match tier1.slot(
        Tier1Key::Token(key),
        Lifetime::Spare(SPARE_LIFETIME),
        timeout(wait),
    ) {
        Tier1Slot::Found(Tier1Value::TokenEncoding(encoding)) => {
            if let Some(pins) = pins {
                pins.insert_encoding(key, Arc::clone(&encoding));
            }
            Slot::Found(encoding)
        }
        Tier1Slot::Found(_) => Slot::Busy(None),
        Tier1Slot::Busy(waiter) => Slot::Busy(Some(waiter)),
        Tier1Slot::Fill(inner) => Slot::Fill(Filling {
            inner,
            key,
            _marker: PhantomData,
        }),
    }
}

pub(super) fn token_ids(
    tokenizer: Key,
    digest: &Key,
    encode: impl FnOnce() -> Result<Arc<Vec<u32>>, super::TokenError>,
) -> Result<Arc<Vec<u32>>, super::TokenError> {
    let key = key("token-ids-v1", tokenizer, &[digest]);
    let pins = current_scan_pins();
    if let Some(ids) = pins
        .as_ref()
        .and_then(|pins| pins.get_cut(&key))
        .and_then(|value| value.downcast::<Vec<u32>>().ok())
    {
        return Ok(ids);
    }
    let tier = active_tier1();
    let ids = match tier.slot(Tier1Key::Token(key), Lifetime::Spare(SPARE_LIFETIME), None) {
        Tier1Slot::Found(Tier1Value::TokenIds(ids)) => ids,
        Tier1Slot::Fill(filling) => {
            let ids = encode()?;
            filling.store(Tier1Value::TokenIds(Arc::clone(&ids)), 0);
            ids
        }
        _ => encode()?,
    };
    if let Some(pins) = pins {
        pins.insert_cut(key, Arc::clone(&ids) as Cut);
    }
    Ok(ids)
}

/// The cut kept under `key` (PM-92, PM-93, PM-98), without filling or waiting: a split plan,
/// a token cut or a message's cut positions, whose key names its kind, so a key never reads a
/// value of another type; a value of another type is a miss.
#[must_use]
pub fn cut<T: Send + Sync + 'static>(key: &Key) -> Option<Arc<T>> {
    let pins = current_scan_pins();
    if let Some(found) = pins.as_ref().and_then(|pins| pins.get_cut(key)) {
        return found.downcast::<T>().ok();
    }
    match active_tier1().read_value(&Tier1Key::Token(*key))?.0 {
        Tier1Value::TokenCut(found) => {
            if let Some(pins) = pins {
                pins.insert_cut(*key, Arc::clone(&found));
            }
            found.downcast::<T>().ok()
        }
        _ => None,
    }
}

/// Keeps a cut's `value` under `key`, charging its owned heap bytes, unless the key holds a
/// live entry or another thread is storing one: a cut is stored if absent and never waited for.
pub fn store_cut<T: Send + Sync + 'static>(key: &Key, value: Arc<T>, heap_bytes: u64) {
    store_cut_sized(key, value, |_| (heap_bytes, Vec::new()));
}

/// Measures a cut only when this thread owns the spare entry's fill.
pub(super) fn store_cut_sized<T: Send + Sync + 'static>(
    key: &Key,
    value: Arc<T>,
    storage: impl FnOnce(&T) -> (u64, Vec<crate::services::cache::SharedAllocation>),
) {
    if let Some(pins) = current_scan_pins() {
        pins.insert_cut(*key, value.clone());
    }
    let tier1 = active_tier1();
    if let Tier1Slot::Fill(filling) = tier1.slot(
        Tier1Key::Token(*key),
        Lifetime::Spare(SPARE_LIFETIME),
        Some(Duration::ZERO),
    ) {
        let (heap_bytes, shared) = storage(&value);
        filling.store_shared(Tier1Value::TokenCut(value), heap_bytes, shared);
    }
}

/// Removes `key`'s cut if it is still `found`, so a removal never deletes a newer entry or
/// another thread's filling.
pub fn remove_cut<T: Send + Sync + 'static>(key: &Key, found: &Arc<T>) {
    if let Some(pins) = current_scan_pins() {
        pins.remove_cut(key, found);
    }
    active_tier1().remove_value_if(&Tier1Key::Token(*key), |stored| {
        matches!(stored, Tier1Value::TokenCut(cut) if std::ptr::addr_eq(Arc::as_ptr(cut), Arc::as_ptr(found)))
    });
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::time::Duration;

    use sha2::{Digest, Sha256};

    use super::*;
    use crate::services::cache::Bounds;

    #[test]
    fn token_keys_keep_the_old_content_equality() {
        fn old(kind: &str, tokenizer: Key, parts: &[&[u8]]) -> Key {
            let mut hash = Sha256::new();
            for part in [kind.as_bytes(), b"tokenizers=0.23.2", &tokenizer[..]]
                .into_iter()
                .chain(parts.iter().copied())
            {
                hash.update((part.len() as u64).to_le_bytes());
                hash.update(part);
            }
            hash.finalize().into()
        }

        let mut pairs = Vec::new();
        for tokenizer in [[0; 32], [1; 32]] {
            for parts in [
                vec![""],
                vec!["", ""],
                vec!["a"],
                vec!["a", ""],
                vec!["é💬"],
                vec!["é", "💬"],
                vec!["é", "💭"],
            ] {
                let text = parts.concat();
                let digest = text_digest(&text);
                let wire = format!("message:{text}");
                let wire_digest = text_digest(&wire);
                let raw = text.as_bytes();
                let mut compare = |kind: &str, before: &[&[u8]], after: &[&[u8]]| {
                    pairs.push((old(kind, tokenizer, before), key(kind, tokenizer, after)));
                };
                compare("block-count-v1", &[raw], &[&digest]);
                compare("special-count-v1", &[raw], &[&digest]);
                compare("encoding-v1", &[raw], &[&digest]);
                for after_space in [b"\0", b"\x01"] {
                    compare(
                        "split-boundaries-v2",
                        &[raw, after_space],
                        &[&digest, after_space],
                    );
                }
                for kind in ["split-cut-v5", "split-plan-v5"] {
                    compare(
                        kind,
                        &[b"args", b"user", raw, b"\x01", wire.as_bytes()],
                        &[b"args", b"user", &digest, b"\x01", &wire_digest],
                    );
                }
                compare(
                    "window-cut-v2",
                    &[b"geometry", wire.as_bytes(), raw],
                    &[b"geometry", &wire_digest, &digest],
                );
                compare("window-cut-read-v1", &[raw], &[&digest]);
                let old_block = old("block-count-v1", tokenizer, &[raw]);
                let new_block = block_count_key(tokenizer, &text);
                pairs.push((
                    old("block-floor-v1", tokenizer, &[&old_block]),
                    block_floor_key(tokenizer, &new_block),
                ));
            }
        }
        for (old_left, new_left) in &pairs {
            for (old_right, new_right) in &pairs {
                assert_eq!(old_left == old_right, new_left == new_right);
            }
        }
    }

    /// How a reader met a key: 0 found, 1 filled, 2 busy.
    fn met(tier1: &Tier1, key: &Key, hold: Duration) -> u8 {
        match count_slot(tier1, key, true) {
            Slot::Found(_) => 0,
            Slot::Fill(filling) => {
                std::thread::sleep(hold);
                filling.count(1);
                1
            }
            Slot::Busy(_) => 2,
        }
    }

    #[test]
    fn an_expired_entry_read_by_two_threads_is_filled_once() {
        let tier1 = Tier1::new(Bounds {
            ttl: Duration::from_millis(80),
            ..Bounds::default()
        });
        let key = key("test-expired", [1; 32], &[b"one"]);
        assert_eq!(met(&tier1, &key, Duration::ZERO), 1);
        std::thread::sleep(Duration::from_millis(120));
        let barrier = Barrier::new(2);
        let filled: u8 = std::thread::scope(|scope| {
            let readers = [(); 2].map(|()| {
                scope.spawn(|| {
                    barrier.wait();
                    met(&tier1, &key, Duration::from_millis(50))
                })
            });
            readers
                .map(|reader| reader.join().expect("a reader"))
                .iter()
                .sum()
        });
        assert_eq!(
            filled, 1,
            "one reader filled the key, the other found its value"
        );
    }

    #[test]
    fn a_filler_that_fails_hands_the_key_to_a_waiter() {
        let tier1 = Tier1::new(Bounds::default());
        let key = key("test-handed", [2; 32], &[b"two"]);
        let Slot::Fill(first) = count_slot(&tier1, &key, true) else {
            panic!("a cold key is the first reader's to fill");
        };
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| match count_slot(&tier1, &key, true) {
                Slot::Fill(filling) => {
                    filling.count(7);
                    true
                }
                _ => false,
            });
            std::thread::sleep(Duration::from_millis(50));
            assert!(!waiter.is_finished(), "the waiter waits for the filler");
            // The filler fails: its filling is dropped unfilled.
            drop(first);
            assert!(
                waiter.join().expect("the waiter"),
                "the key was handed over"
            );
        });
        assert!(matches!(
            tier1.read_value(&Tier1Key::Token(key)).map(|(v, _)| v),
            Some(Tier1Value::TokenCount(7))
        ));
    }

    #[test]
    fn warm_kept_churn_admits_spare_encodings_and_dedups_batch_under_max_bytes_one() {
        let dir =
            std::env::temp_dir().join(format!("quarry_tokens_cache_unit_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let mut vocab = serde_json::Map::new();
        vocab.insert("\u{0000}".into(), 0.into());
        for (id, c) in (' '..='~').enumerate() {
            vocab.insert(c.to_string(), (id + 1).into());
        }
        let spec = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [], "normalizer": null, "pre_tokenizer": null,
            "post_processor": null, "decoder": null,
            "model": {
                "type": "BPE", "vocab": vocab, "merges": [],
                "byte_fallback": true, "fuse_unk": false, "unk_token": "\u{0000}"
            }
        });
        std::fs::write(dir.join("tokenizer.json"), spec.to_string()).expect("tokenizer.json");
        let tokenizer = crate::tokens::LocalTokenizer::load(dir.to_str().expect("utf8 path"), None)
            .expect("loads");

        // Kept churn past max_entries=32 reserves 4 spare slots for encodings.
        let tier1 = Arc::new(Tier1::new(Bounds {
            max_entries: 32,
            max_bytes: 64 * 1024,
            ..Bounds::default()
        }));
        let texts: Vec<String> = (0..40).map(|i| format!("kept-block-{i:04}")).collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let spare_text = "spare encoding under warm kept churn";
        let pins = Arc::new(ScanPins::new(Arc::clone(&tier1)));
        with_scan_pins(&pins, || {
            let _ = tokenizer.block_counts(&refs).unwrap();
            assert_eq!(tier1.len(), 28);
            let first = tokenizer.encode_cached(spare_text).unwrap();
            let stored = encoding(tokenizer.digest(), spare_text)
                .expect("spare encoding must remain readable in Tier 1 after kept fills its cap");
            assert!(Arc::ptr_eq(&first, &stored));
            let cut_key = [44u8; 32];
            let cut_val = Arc::new(vec![7usize, 8]);
            store_cut(&cut_key, Arc::clone(&cut_val), 32);
            assert!(cut::<Vec<usize>>(&cut_key).is_some());
            remove_cut(&cut_key, &cut_val);
            assert!(cut::<Vec<usize>>(&cut_key).is_none());
        });

        // Under max_bytes=1 Tier 1 retains nothing, so duplicate keys in one block_counts() batch
        // must be deduplicated in-batch (M12).
        let tiny = Arc::new(Tier1::new(Bounds {
            max_entries: 1,
            max_bytes: 1,
            ..Bounds::default()
        }));
        let tiny_pins = Arc::new(ScanPins::new(Arc::clone(&tiny)));
        with_scan_pins(&tiny_pins, || {
            let (before_dup, _) = tokenizer.encoded();
            assert_eq!(
                tokenizer
                    .block_counts(&["dedup batch block", "dedup batch block"])
                    .unwrap(),
                [17, 17]
            );
            assert_eq!(tokenizer.encoded().0 - before_dup, 1);
        });
        assert!(tiny.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
