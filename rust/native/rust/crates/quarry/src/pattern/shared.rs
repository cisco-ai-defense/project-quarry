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

//! What the programs of a process share by key (PM-160): each regex and `fullword` search,
//! each regex set and each literal automaton is built once while any program holds it, from
//! source or from an archive, and freed with the last program that holds it.
//!
//! [`shared`] finds or inserts a key's cell under its lock and builds the value outside it,
//! so the first caller of a key builds it while later callers of that key wait, and callers
//! of other keys never wait for a build. A build's outcome is a function of its key alone
//! (the pattern text, its flags and the dialect's fixed size limits), so a later build of a
//! key that failed cannot succeed. Every waiter gets the same error, and later callers get it
//! without building again while the failure is kept. Each store keeps up to 1,024 failures,
//! evicting the oldest failure first. Each store is held per process generation
//! ([`PerProcess`]), so a forked child never takes the parent's lock or waits on a build a
//! parent thread had under way at the fork (S-H-35).

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use crate::foundation::once;
use crate::foundation::process::Owned;
use crate::foundation::process::PerProcess;

/// A value of a [`Store`], built; the store keeps it while any clone lives.
pub struct Shared<T>(Owned<Arc<T>>);

impl<T> Shared<T> {
    /// Whether `a` and `b` are one shared value.
    #[must_use]
    pub fn ptr_eq(a: &Shared<T>, b: &Shared<T>) -> bool {
        Arc::ptr_eq(&a.0, &b.0)
    }
}

impl<T> Clone for Shared<T> {
    fn clone(&self) -> Shared<T> {
        Shared(Owned::new(Arc::clone(&self.0)))
    }
}

impl<T> std::fmt::Debug for Shared<T> {
    // An automaton's tables are no reading matter.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shared").finish_non_exhaustive()
    }
}

impl<T> std::ops::Deref for Shared<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

type Build<T, E> = once::Cell<Result<Arc<T>, E>>;

/// A build under way, a value held weakly, or the error its build gave.
enum Held<T, E> {
    Building(Weak<Build<T, E>>),
    Built(Weak<T>),
    Failed(E),
}

/// The entries of one generation's store, and the size at which the next insert first drops
/// the values no program holds.
struct Cells<K, T, E> {
    by_key: HashMap<K, Held<T, E>>,
    failures: VecDeque<K>,
    sweep_at: usize,
}

impl<K, T, E> Default for Cells<K, T, E> {
    fn default() -> Cells<K, T, E> {
        Cells {
            by_key: HashMap::new(),
            failures: VecDeque::new(),
            sweep_at: SWEEP_FLOOR,
        }
    }
}

/// The entries a store holds before an insert first drops the dead ones; each sweep sets the
/// next at twice the entries kept, so sweeps cost a constant per insert.
const SWEEP_FLOOR: usize = 64;
const FAILURE_LIMIT: usize = 1024;

/// Values of one kind, and the build errors of keys that failed, shared by key across the
/// programs of a process; a static holds one per process generation, as
/// `PerProcess<Store<K, T, E>>`.
pub struct Store<K, T, E>(Mutex<Cells<K, T, E>>);

impl<K, T, E> Default for Store<K, T, E> {
    fn default() -> Store<K, T, E> {
        Store(Mutex::default())
    }
}

impl<K: Hash + Eq + Clone, T, E: Clone> Store<K, T, E> {
    fn cells(&self) -> MutexGuard<'_, Cells<K, T, E>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The error `key`'s build gave, when it failed.
    #[cfg(test)]
    pub(super) fn failure(&self, key: &K) -> Option<E> {
        match self.cells().by_key.get(key) {
            Some(Held::Failed(error)) => Some(error.clone()),
            _ => None,
        }
    }
}

/// The value of `key` in this generation's `store`: the one a program holds, else the one
/// `build` builds now, which later callers of `key` wait for.
///
/// # Errors
///
/// The error `key`'s build gave, now or at an earlier call whose failure is still kept.
///
/// # Panics
///
/// A panic in `build` propagates to its caller.
pub fn shared<K: Hash + Eq + Clone, T, E: Clone>(
    store: &PerProcess<Store<K, T, E>>,
    key: &K,
    build: impl FnOnce() -> Result<T, E>,
) -> Result<Shared<T>, E> {
    let store = store.get(Store::default);
    let cell = {
        let mut cells = store.cells();
        let held = match cells.by_key.get(key) {
            Some(Held::Failed(error)) => return Err(error.clone()),
            Some(Held::Building(cell)) => cell.upgrade(),
            Some(Held::Built(value)) => {
                if let Some(value) = value.upgrade() {
                    return Ok(Shared(Owned::new(value)));
                }
                None
            }
            None => None,
        };
        if let Some(cell) = held {
            cell
        } else {
            if cells.by_key.len() >= cells.sweep_at {
                cells.by_key.retain(|_, held| match held {
                    Held::Built(value) => value.strong_count() > 0,
                    Held::Building(cell) => cell.strong_count() > 0,
                    Held::Failed(_) => true,
                });
                cells.sweep_at = (cells.by_key.len() * 2).max(SWEEP_FLOOR);
            }
            let cell = Arc::default();
            cells
                .by_key
                .insert(key.clone(), Held::Building(Arc::downgrade(&cell)));
            cell
        }
    };
    // The cell gives every waiter the outcome, even if the store has evicted the failure.
    cell.get_or_init(None, || {
        let outcome = build().map(Arc::new);
        let mut cells = store.cells();
        let held = match &outcome {
            Ok(value) => Held::Built(Arc::downgrade(value)),
            Err(error) => {
                if cells.failures.len() == FAILURE_LIMIT
                    && let Some(oldest) = cells.failures.pop_front()
                {
                    cells.by_key.remove(&oldest);
                }
                cells.failures.push_back(key.clone());
                Held::Failed(error.clone())
            }
        };
        cells.by_key.insert(key.clone(), held);
        outcome
    })
    .expect("a wait without a deadline yields a value")
    .as_ref()
    .map(|value| Shared(Owned::new(Arc::clone(value))))
    .map_err(Clone::clone)
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;

    #[test]
    fn callers_of_one_key_at_once_build_it_once_and_the_last_holder_frees_it() {
        static STORE: PerProcess<Store<u8, u64, ()>> = PerProcess::new();
        let builds = AtomicUsize::new(0);
        let build = || {
            builds.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(20));
            Ok::<_, ()>(7)
        };
        let barrier = Barrier::new(8);
        let held: Vec<Shared<u64>> = std::thread::scope(|scope| {
            let callers: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        shared(&STORE, &1, build).expect("it builds")
                    })
                })
                .collect();
            callers
                .into_iter()
                .map(|caller| caller.join().expect("no panic"))
                .collect()
        });
        assert_eq!(builds.load(Ordering::SeqCst), 1);
        assert!(held.iter().all(|shared| Shared::ptr_eq(shared, &held[0])));
        assert_eq!(*held[0], 7);
        drop(held);
        shared(&STORE, &1, build).expect("it builds");
        assert_eq!(builds.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_caller_of_another_key_never_waits_for_a_build_under_way() {
        static STORE: PerProcess<Store<u8, u64, ()>> = PerProcess::new();
        let (release, released) = std::sync::mpsc::channel::<()>();
        let (started, building) = std::sync::mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let slow = scope.spawn(move || {
                shared(&STORE, &2, move || {
                    started.send(()).expect("the test waits");
                    // The other key's build ends while this one is under way, or it fails.
                    released
                        .recv_timeout(Duration::from_secs(30))
                        .map_err(|_| ())?;
                    Ok::<_, ()>(2)
                })
            });
            building.recv().expect("the slow build starts");
            assert_eq!(shared(&STORE, &3, || Ok::<_, ()>(3)).as_deref(), Ok(&3));
            release.send(()).expect("the slow build waits");
            assert_eq!(slow.join().expect("no panic").as_deref(), Ok(&2));
        });
    }

    #[test]
    fn a_failed_build_is_built_once_and_every_waiter_and_later_caller_gets_its_error() {
        static STORE: PerProcess<Store<u8, u64, &str>> = PerProcess::new();
        let builds = AtomicUsize::new(0);
        let build = || {
            builds.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(20));
            Err::<u64, _>("no")
        };
        let barrier = Barrier::new(8);
        std::thread::scope(|scope| {
            let callers: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        shared(&STORE, &4, build).err()
                    })
                })
                .collect();
            for caller in callers {
                assert_eq!(caller.join().expect("no panic"), Some("no"));
            }
        });
        assert_eq!(
            shared(&STORE, &4, || Ok::<_, &str>(4)).err(),
            Some("no"),
            "a later caller gets the kept error and does not build"
        );
        assert_eq!(builds.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn the_store_keeps_only_the_newest_failures() {
        let store = PerProcess::<Store<usize, (), usize>>::new();
        for key in 0..=FAILURE_LIMIT {
            assert_eq!(shared(&store, &key, || Err(key)).err(), Some(key));
        }
        let stored = store.get(Store::default);
        assert_eq!(stored.cells().by_key.len(), FAILURE_LIMIT);
        assert_eq!(stored.failure(&0), None);
        assert_eq!(stored.failure(&1), Some(1));
        assert_eq!(
            shared(&store, &FAILURE_LIMIT, || panic!(
                "the newest failure is kept"
            ))
            .err(),
            Some(FAILURE_LIMIT)
        );
    }
}
