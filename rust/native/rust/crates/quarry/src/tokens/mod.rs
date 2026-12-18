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

//! Tokenization (S-E-38 to S-E-60): declared local tokenizers, text and request counts summed
//! from cached blocks where the seam check passes, encodings, the fit proofs (capped sums, the
//! width and the cover proof), the remote count interface, splits, trims and window cuts.

pub mod alias;
pub mod answered;
pub mod cache;
mod cover;
pub(crate) mod points;
pub mod remote;
pub mod split;
pub mod tokenizer;
pub mod windows;
pub(crate) mod wire_cache;

pub(crate) use cover::CandidateSeams;
pub use cover::CoverMemo;
pub(crate) use points::PointIndex;
pub(crate) use tokenizer::PinnedTokenizer;
pub use tokenizer::{Encoding, LocalTokenizer, Margins};

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

/// Reference milliseconds for token requests.
pub(crate) const COSTS: &[&str] = &["tokens.local", "tokens.remote"];

/// The last `keep` code points, or the entire text if it has no more than that.
pub(crate) fn tail(text: &str, mut keep: usize) -> &str {
    let mut start = text.len();
    while keep != 0 && start != 0 {
        if keep >= start {
            return text;
        }
        // Read up to `keep` bytes plus the rest of a straddling code point. The block
        // has at most `keep` code points, so this never reads past the requested tail.
        let next = text.floor_char_boundary(start - keep);
        keep -= text[next..start].chars().count();
        start = next;
    }
    &text[start..]
}

/// Below this many bytes of text, independent encodes run in order on this thread: a pool job
/// costs more than encoding so little.
pub(crate) const AT_ONCE_BYTES: usize = 1 << 14;

/// Whether independent encodes of `bytes` of text run at once ([`at_once`]): from
/// [`AT_ONCE_BYTES`], on a pool thread of a pool of more than one thread. Where they do not, a
/// split measures one at a time, with the fit proofs that spare encodes (S-E-44).
pub(crate) fn parallel(bytes: usize) -> bool {
    bytes >= AT_ONCE_BYTES && pooled()
}

/// Whether this thread works for a pool of more than one thread, where [`at_once`] can run
/// items at once.
pub(crate) fn pooled() -> bool {
    rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1
}

/// The items of one [`at_once`] map, shared with its helpers.
struct Map<I, W> {
    items: Vec<I>,
    work: W,
    next: AtomicUsize,
}

impl<I, W> Map<I, W> {
    /// The next item no thread has taken.
    fn take(&self) -> Option<usize> {
        let index = self.next.fetch_add(1, Ordering::Relaxed);
        (index < self.items.len()).then_some(index)
    }
}

/// `work` of each item, results in item order: the independent encodes of one split or cut,
/// `bytes` of text in all, run at once on the pool this thread works for (the scan pool,
/// C-159), as Python runs them concurrently. Below [`AT_ONCE_BYTES`], for one item, or where
/// [`parallel`] says no, the items run here in order.
///
/// `work(item, wait)` makes one item through its count or encoding entries. With `wait` false
/// it returns `None` at a key another thread is filling, so each thread takes the items no
/// other thread works on, and the caller waits for the skipped ones only after the map's own
/// are stored; with `wait` true it always returns a value. Up to one helper per other pool
/// thread is spawned, and the caller takes items too, so the map never waits for a helper that
/// has not started. The caller never runs pool jobs while it waits: it waits only for items
/// running on live threads, and then for the skipped keys, so no other scan's round runs under
/// its frame (S-H-33). A caller must hold no unfilled cache entry to avoid waiting on itself.
pub(crate) fn at_once<I, R, W>(bytes: usize, items: Vec<I>, work: W) -> Vec<R>
where
    I: Send + Sync + 'static,
    R: Send + 'static,
    W: Fn(&I, bool) -> Option<R> + Send + Sync + 'static,
{
    debug_assert_eq!(
        crate::foundation::once::claims_held(),
        0,
        "a caller of tokens::at_once holds an unfilled cache entry"
    );
    let count = items.len();
    if count < 2 || !parallel(bytes) {
        return items.iter().map(|item| waited(work(item, true))).collect();
    }
    let map = Arc::new(Map {
        items,
        work,
        next: AtomicUsize::new(0),
    });
    let pins = cache::current_scan_pins();
    let shared_scope = pins
        .as_ref()
        .filter(|pins| pins.has_shared())
        .and_then(|_| crate::services::shared_reads::current());
    let pins = pins.as_ref().map(Arc::downgrade);
    let (sender, made) = mpsc::channel();
    for _ in 0..(rayon::current_num_threads() - 1).min(count - 1) {
        let map = Arc::clone(&map);
        let sender = sender.clone();
        let pins = pins.clone();
        let shared_scope = shared_scope.clone();
        rayon::spawn(move || {
            while let Some(index) = map.take() {
                let active = pins.as_ref().and_then(std::sync::Weak::upgrade);
                // The item's CPU goes with it, for the caller's work clock (S-G-52).
                let began = crate::foundation::clock::work_cpu();
                let found = catch_unwind(AssertUnwindSafe(|| {
                    let work = || {
                        cache::with_optional_scan_pins(active.as_ref(), || {
                            (map.work)(&map.items[index], false)
                        })
                    };
                    if let Some(scope) = &shared_scope {
                        crate::services::shared_reads::with_scope(scope.clone(), work)
                    } else {
                        work()
                    }
                }));
                let cpu = crate::foundation::clock::work_cpu().saturating_sub(began);
                if sender.send((index, found, cpu)).is_err() {
                    return;
                }
            }
        });
    }
    drop(sender);
    let mut found: Vec<Option<Option<R>>> = (0..count).map(|_| None).collect();
    let mut mine = 0;
    while let Some(index) = map.take() {
        found[index] = Some((map.work)(&map.items[index], false));
        mine += 1;
    }
    // Every other item was taken by a running helper, which sends it.
    for _ in mine..count {
        let Ok((index, item, cpu)) = made.recv() else {
            unreachable!("a helper sends every item it takes");
        };
        crate::foundation::clock::lend(cpu);
        match item {
            Ok(item) => found[index] = Some(item),
            Err(panic) => resume_unwind(panic),
        }
    }
    found
        .into_iter()
        .zip(&map.items)
        .map(|(item, input)| match item.flatten() {
            Some(item) => item,
            None => waited((map.work)(input, true)),
        })
        .collect()
}

/// The value of a read or a map item made with `wait` true, which never ends busy.
pub(crate) fn waited<R>(found: Option<R>) -> R {
    found.unwrap_or_else(|| unreachable!("a read made with wait ends with a value"))
}

/// A tokenization failure: its failure type (`invalid_input`, `token_count_unavailable`,
/// `configuration`, `conversation_too_large`, `size_limit`, `invalid_output`, or
/// [`answered::PENDING`] for a read that waits for calls of the alias) and message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenError {
    /// The failure type.
    pub code: &'static str,
    /// The message.
    pub message: String,
    /// Whether `message` is a whole fault message already, as an evaluator fault carried
    /// through a cut is ([`TokenError::whole`]), which the alias's prefix must not wrap again.
    pub whole: bool,
    pub(crate) tier_fault: Option<Box<crate::foundation::fault::Fault>>,
}

impl TokenError {
    /// A failure of `code`.
    #[must_use]
    pub fn new(code: &'static str, message: impl Into<String>) -> TokenError {
        TokenError {
            code,
            message: message.into(),
            whole: false,
            tier_fault: None,
        }
    }

    pub(crate) fn tier(error: crate::services::shared::TierError) -> Self {
        let fault = error.into_fault();
        Self {
            tier_fault: Some(Box::new(fault)),
            ..Self::whole("internal", "")
        }
    }

    pub(crate) fn from_stop(fault: crate::foundation::fault::Fault) -> Self {
        let kind = fault.stop_kind.expect("a tokenization stop");
        Self::whole(kind.failure_type().as_str(), fault.message.to_string()).with_fault(fault)
    }

    fn with_fault(mut self, fault: crate::foundation::fault::Fault) -> Self {
        self.tier_fault = Some(Box::new(fault));
        self
    }

    /// A failure of `code` whose `message` is a whole fault message already.
    #[must_use]
    pub fn whole(code: &'static str, message: impl Into<String>) -> TokenError {
        TokenError {
            whole: true,
            ..TokenError::new(code, message)
        }
    }

    /// `invalid_input`.
    #[must_use]
    pub fn invalid_input(message: impl Into<String>) -> TokenError {
        TokenError::new("invalid_input", message)
    }

    /// `configuration`.
    #[must_use]
    pub fn configuration(message: impl Into<String>) -> TokenError {
        TokenError::new("configuration", message)
    }
}

impl std::fmt::Display for TokenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for TokenError {}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::time::Duration;

    use super::*;

    #[test]
    fn a_map_on_the_pool_runs_its_items_at_once_c_159() {
        let overlapped = crate::services::root::on_pool(|| {
            if !pooled() {
                return None;
            }
            // Item 0 waits for item 1 to start: made in order, it would wait in vain.
            let (started, starts) = mpsc::channel::<()>();
            let starts = Mutex::new(starts);
            Some(at_once(AT_ONCE_BYTES, vec![0_u8, 1], move |item, _| {
                Some(if *item == 1 {
                    started.send(()).is_ok()
                } else {
                    starts
                        .lock()
                        .expect("one reader")
                        .recv_timeout(Duration::from_secs(30))
                        .is_ok()
                })
            }))
        })
        .expect("the pool");
        if let Some(overlapped) = overlapped {
            assert_eq!(overlapped, [true, true], "the two items ran at once");
        }
    }

    #[test]
    fn a_map_lends_its_caller_the_cpu_of_its_helpers_s_g_52() {
        let measured = crate::services::root::on_pool(|| {
            if !pooled() {
                return None;
            }
            let spent = Arc::new(Mutex::new(Duration::ZERO));
            let log = Arc::clone(&spent);
            let began = crate::foundation::clock::work_cpu();
            at_once(AT_ONCE_BYTES, (0..8_u64).collect(), move |&item, _| {
                let start = crate::foundation::clock::thread_cpu();
                let mut x = item;
                for i in 0..2_000_000_u64 {
                    x = std::hint::black_box(x.wrapping_mul(31).wrapping_add(i));
                }
                let cpu = crate::foundation::clock::thread_cpu().saturating_sub(start);
                *log.lock().expect("one writer") += cpu;
                Some(x)
            });
            let used = crate::foundation::clock::work_cpu().saturating_sub(began);
            let spent = *spent.lock().expect("no writer");
            Some((used, spent))
        })
        .expect("the pool");
        // Every item's CPU, whichever thread made it, is in the caller's work clock.
        if let Some((used, spent)) = measured {
            assert!(used >= spent, "{used:?} < {spent:?}");
        }
    }

    #[test]
    fn a_busy_item_is_waited_for_after_the_others_in_order() {
        let made = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&made);
        let found = crate::services::root::on_pool(move || {
            pooled().then(|| {
                at_once(AT_ONCE_BYTES, (0..6_usize).collect(), move |&item, wait| {
                    // Item 2's key is another thread's until the map's own items are made.
                    if item == 2 && !wait {
                        return None;
                    }
                    log.lock().expect("the log").push((item, wait));
                    Some(item * 10)
                })
            })
        })
        .expect("the pool");
        let Some(found) = found else {
            return;
        };
        assert_eq!(found, [0, 10, 20, 30, 40, 50], "results in item order");
        let made = made.lock().expect("the log");
        assert_eq!(made.last(), Some(&(2, true)), "{made:?}");
        assert_eq!(made.iter().filter(|(_, wait)| *wait).count(), 1, "{made:?}");
    }
}
