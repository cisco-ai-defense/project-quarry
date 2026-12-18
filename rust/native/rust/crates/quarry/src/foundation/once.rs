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

//! Compute-once cells and maps of them (S-H-33): the first caller
//! of a key computes its value while the others wait, each until its own deadline at most. A
//! caller whose deadline passes returns without the value and the computation goes on for its
//! other readers. A computation that fails, stops or panics leaves the key empty and wakes the
//! waiters, so the next one computes it.
//!
//! A waiter parks its own thread; the lock of a cell is held only to change who fills it and
//! who waits, never while the value is computed, so no thread holds it across a wait.

use std::borrow::Borrow;
use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasher, Hash, RandomState};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::Thread;
use std::time::Instant;

/// Why a caller got no value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unfilled<E> {
    /// Its `until` passed while another thread computed the value.
    TimedOut,
    /// Its own computation failed.
    Failed(E),
}

impl<E> Unfilled<E> {
    /// The failure of a caller that gave no `until`: such a caller waits until the value is
    /// stored or the key is handed to it, so it never times out.
    ///
    /// # Panics
    ///
    /// On [`Unfilled::TimedOut`], which a caller without `until` never receives.
    pub fn failure(self) -> E {
        match self {
            Unfilled::Failed(error) => error,
            Unfilled::TimedOut => unreachable!("a wait without a deadline never times out"),
        }
    }
}

/// Who fills a cell and who waits for it.
#[derive(Default)]
struct Fill {
    filling: bool,
    waiters: Vec<Thread>,
}

/// A value computed once by its first caller.
pub struct Cell<V> {
    value: OnceLock<V>,
    fill: Mutex<Fill>,
}

impl<V: fmt::Debug> fmt::Debug for Cell<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Cell").field(&self.value.get()).finish()
    }
}

impl<V> Default for Cell<V> {
    fn default() -> Cell<V> {
        Cell {
            value: OnceLock::new(),
            fill: Mutex::default(),
        }
    }
}

thread_local! {
    /// The compute-once claims this thread holds unfilled: its cache fillings, its once-cell
    /// fills and its transform guards.
    static CLAIMS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// One compute-once claim this thread holds, counted while it lives, so the tokens' parallel
/// map can check that its caller holds none: a caller that waited
/// for a key it holds would wait for itself. A claim stays on the thread that took it.
pub(crate) struct Claim(std::marker::PhantomData<*const ()>);

impl Claim {
    /// A claim taken now.
    pub(crate) fn taken() -> Claim {
        CLAIMS.with(|claims| claims.set(claims.get() + 1));
        Claim(std::marker::PhantomData)
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        CLAIMS.with(|claims| claims.set(claims.get() - 1));
    }
}

/// How many compute-once claims this thread holds.
pub(crate) fn claims_held() -> usize {
    CLAIMS.with(std::cell::Cell::get)
}

/// The filler's hold on a cell: dropped when it stores the value, fails, stops or panics, and
/// then it wakes every waiter.
struct Filling<'c, V> {
    cell: &'c Cell<V>,
    _claim: Claim,
}

impl<V> Drop for Filling<'_, V> {
    fn drop(&mut self) {
        let waiters = {
            let mut fill = self.cell.lock();
            fill.filling = false;
            std::mem::take(&mut fill.waiters)
        };
        for waiter in waiters {
            waiter.unpark();
        }
    }
}

impl<V> Cell<V> {
    fn lock(&self) -> MutexGuard<'_, Fill> {
        self.fill.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The value, when it is stored.
    #[must_use]
    pub fn get(&self) -> Option<&V> {
        self.value.get()
    }

    /// The value, computed by `init` when no other thread is computing it; otherwise waited
    /// for until `until` (with `None`, until it is stored or the key is handed over). A waiter
    /// woken after its `until` takes no fill over: it returns without the value.
    ///
    /// # Errors
    ///
    /// [`Unfilled::TimedOut`] when `until` passes first, [`Unfilled::Failed`] with `init`'s
    /// error, which leaves the cell empty.
    pub fn get_or_try_init<E>(
        &self,
        until: Option<Instant>,
        init: impl FnOnce() -> Result<V, E>,
    ) -> Result<&V, Unfilled<E>> {
        let mut init = Some(init);
        let mut waited = false;
        loop {
            if let Some(value) = self.value.get() {
                return Ok(value);
            }
            let wait = {
                let mut fill = self.lock();
                if self.value.get().is_some() {
                    continue;
                }
                let remaining = until.map(|until| until.saturating_duration_since(Instant::now()));
                if (fill.filling || waited) && remaining.is_some_and(|r| r.is_zero()) {
                    let me = std::thread::current().id();
                    fill.waiters.retain(|waiter| waiter.id() != me);
                    return Err(Unfilled::TimedOut);
                }
                if fill.filling {
                    let me = std::thread::current();
                    if !fill.waiters.iter().any(|waiter| waiter.id() == me.id()) {
                        fill.waiters.push(me);
                    }
                    remaining
                } else {
                    fill.filling = true;
                    drop(fill);
                    let filling = Filling {
                        cell: self,
                        _claim: Claim::taken(),
                    };
                    let Some(init) = init.take() else {
                        unreachable!("a caller fills a cell at most once")
                    };
                    let value = init().map_err(Unfilled::Failed)?;
                    let stored = self.value.get_or_init(|| value);
                    drop(filling);
                    return Ok(stored);
                }
            };
            // A wake-up, the deadline or a spurious return: the loop looks again.
            waited = true;
            match wait {
                Some(remaining) => std::thread::park_timeout(remaining),
                None => std::thread::park(),
            }
        }
    }

    /// As [`Cell::get_or_try_init`] for a computation that cannot fail: the value, or `None`
    /// when `until` passes first.
    pub fn get_or_init(&self, until: Option<Instant>, init: impl FnOnce() -> V) -> Option<&V> {
        self.get_or_try_init(until, || Ok::<V, std::convert::Infallible>(init()))
            .ok()
    }
}

/// The shards of a [`OnceMap`].
const SHARDS: usize = 16;

/// A table of [`Cell`]s by key: the key's cell is found or inserted under its shard's lock
/// and computed outside it, so callers of other keys never wait for a computation.
pub struct OnceMap<K, V> {
    hasher: RandomState,
    shards: [Mutex<HashMap<K, Arc<Cell<V>>>>; SHARDS],
}

impl<K, V> Default for OnceMap<K, V> {
    fn default() -> OnceMap<K, V> {
        OnceMap {
            hasher: RandomState::new(),
            shards: std::array::from_fn(|_| Mutex::default()),
        }
    }
}

impl<K: Hash + Eq, V: Clone> OnceMap<K, V> {
    /// The shard of `key`, locked.
    fn shard<Q>(&self, key: &Q) -> MutexGuard<'_, HashMap<K, Arc<Cell<V>>>>
    where
        Q: Hash + ?Sized,
    {
        let shard = usize::try_from(self.hasher.hash_one(key) % SHARDS as u64).unwrap_or(0);
        self.shards[shard]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The cell of `key`, inserted when it has none.
    fn cell<Q>(&self, key: &Q) -> Arc<Cell<V>>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ToOwned<Owned = K> + ?Sized,
    {
        let mut cells = self.shard(key);
        if let Some(cell) = cells.get(key) {
            return Arc::clone(cell);
        }
        Arc::clone(cells.entry(key.to_owned()).or_default())
    }

    /// The value of `key`, as [`Cell::get_or_try_init`] gives it.
    ///
    /// # Errors
    ///
    /// As [`Cell::get_or_try_init`].
    pub fn get_or_try_init<Q, E>(
        &self,
        key: &Q,
        until: Option<Instant>,
        init: impl FnOnce() -> Result<V, E>,
    ) -> Result<V, Unfilled<E>>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ToOwned<Owned = K> + ?Sized,
    {
        let cell = self.cell(key);
        let got = cell.get_or_try_init(until, init).cloned();
        if matches!(got, Err(Unfilled::Failed(_))) {
            // A key whose load failed keeps no cell unless another caller holds it, so
            // failing keys leave nothing behind; callers clone a cell under its shard's lock.
            let mut cells = self.shard(key);
            if cells.get(key).is_some_and(|kept| {
                Arc::ptr_eq(kept, &cell) && kept.get().is_none() && Arc::strong_count(kept) == 2
            }) {
                cells.remove(key);
            }
        }
        got
    }

    /// The value of `key`, as [`Cell::get_or_init`] gives it.
    pub fn get_or_init<Q>(
        &self,
        key: &Q,
        until: Option<Instant>,
        init: impl FnOnce() -> V,
    ) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ToOwned<Owned = K> + ?Sized,
    {
        self.cell(key).get_or_init(until, init).cloned()
    }

    /// Releases a table whose readers have finished.
    pub(crate) fn clear(&self) {
        for shard in &self.shards {
            shard.lock().unwrap_or_else(PoisonError::into_inner).clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;

    #[test]
    fn concurrent_callers_of_one_key_compute_it_once_and_share_it() {
        let map: OnceMap<u32, Arc<u64>> = OnceMap::default();
        let runs = AtomicUsize::new(0);
        let barrier = Barrier::new(8);
        let values: Vec<Arc<u64>> = std::thread::scope(|scope| {
            let callers: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        map.get_or_init(&7, None, || {
                            runs.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(Duration::from_millis(20));
                            Arc::new(49)
                        })
                        .expect("no deadline")
                    })
                })
                .collect();
            callers.into_iter().map(|c| c.join().unwrap()).collect()
        });
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        assert!(values.iter().all(|v| Arc::ptr_eq(v, &values[0])));
    }

    #[test]
    fn a_failed_computation_leaves_the_key_to_the_next_caller() {
        let map: OnceMap<String, Arc<u64>> = OnceMap::default();
        let failed = map.get_or_try_init("k", None, || Err::<Arc<u64>, _>("no"));
        assert_eq!(failed, Err(Unfilled::Failed("no")));
        let cells: usize = map
            .shards
            .iter()
            .map(|shard| shard.lock().unwrap().len())
            .sum();
        assert_eq!(cells, 0, "a failed key keeps no cell");
        let first = map
            .get_or_try_init("k", None, || Ok::<_, &str>(Arc::new(1)))
            .unwrap();
        let second = map
            .get_or_try_init("k", None, || Ok::<_, &str>(Arc::new(2)))
            .unwrap();
        assert!(Arc::ptr_eq(&first, &second));
    }

    #[test]
    fn a_failing_filler_hands_the_key_to_a_waiter() {
        let cell: Cell<u64> = Cell::default();
        let started = Barrier::new(2);
        std::thread::scope(|scope| {
            let filler = scope.spawn(|| {
                cell.get_or_try_init(None, || {
                    started.wait();
                    std::thread::sleep(Duration::from_millis(50));
                    Err::<u64, _>("failed")
                })
            });
            started.wait();
            let waited = cell.get_or_try_init(None, || Ok::<_, &str>(5));
            assert_eq!(waited, Ok(&5));
            assert_eq!(filler.join().unwrap(), Err(Unfilled::Failed("failed")));
        });
    }

    #[test]
    fn a_waiter_returns_at_its_deadline_and_the_filler_still_stores_its_value() {
        let cell: Cell<u64> = Cell::default();
        let started = Barrier::new(2);
        std::thread::scope(|scope| {
            let filler = scope.spawn(|| {
                cell.get_or_init(None, || {
                    started.wait();
                    std::thread::sleep(Duration::from_millis(300));
                    9
                })
                .copied()
            });
            started.wait();
            let asked = Instant::now();
            let until = asked + Duration::from_millis(50);
            assert_eq!(cell.get_or_init(Some(until), || 1), None);
            // macOS wakes a timed park up to 10 ms after its timeout (its timer leeway, the
            // same for a sleep), and the tests run niced on a loaded machine, so the bound is
            // 100 ms: still well before the filler's 300 ms.
            let late = Instant::now().saturating_duration_since(until);
            assert!(late < Duration::from_millis(100), "returned {late:?} late");
            assert_eq!(filler.join().unwrap(), Some(9));
        });
        assert_eq!(cell.get(), Some(&9));
    }
}
