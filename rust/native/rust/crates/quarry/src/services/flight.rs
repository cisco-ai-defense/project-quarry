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

//! In-flight sharing (S-H-19 to S-H-24): one primitive
//! for the scan memo and the result cache. While a computation runs, every other request for
//! its key waits on it instead of starting another.
//!
//! - A computation belongs to its waiters: the [`Starter`] that runs it is apart from the
//!   [`Waiter`] of the reader that started it, so that reader may leave while it runs on.
//! - When the last waiter leaves a running computation, its cancel is called, and the key
//!   stays reserved until the starter has finished (dropped or completed): a request arriving
//!   during the teardown waits for it, then starts anew, so two computations of one key never
//!   overlap (S-H-24).
//! - A starter that ends without a value abandons the computation: its waiters read
//!   [`Read::Abandoned`] and ask again, the first of them starting it (S-H-21, S-B-25).
//! - A [`Hold`] keeps a finished computation in the table: a scan holds each call it read until
//!   it ends, so a request arriving after the call finished, and before the reading scans
//!   admitted its result to tier 1, reads it instead of starting another (S-H-17, S-H-18). A
//!   hold is no waiter: it never keeps a running computation from being cancelled.
//!
//! Joining never blocks: a key being torn down is [`Joined::Busy`], and the caller waits for
//! the teardown by blocking ([`Busy::wait`], for the memo, whose computations run on the
//! thread of the binding that started them) or by awaiting ([`Busy::wait_async`], for calls).

use std::collections::HashMap;
use std::hash::Hash;
#[expect(
    clippy::disallowed_types,
    reason = "a blocking waiter of a computation in flight waits on its slot's Condvar until \
              it ends; phase 3.7 of the threading design deletes the blocking API"
)]
use std::sync::Condvar;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Instant;

use tokio::sync::Notify;

use crate::foundation::cancel::Cancel;
use crate::services::effect::Attempt;

/// The computations in flight, by key. Single-slot entries (every memo entry and normal
/// call) stay inline without a `Vec` allocation; concurrent foreign-failure reissues
/// (S-H-22) spill into sibling slots so each stays tracked through teardown (S-H-24) and
/// any held reusable success stays visible (S-H-18).
pub struct Flights<K, V> {
    table: Mutex<HashMap<K, Slots<V>>>,
}

enum Slots<V> {
    One(Arc<Slot<V>>),
    Many(Vec<Arc<Slot<V>>>),
}

impl<V> Slots<V> {
    fn as_slice(&self) -> &[Arc<Slot<V>>] {
        match self {
            Self::One(slot) => std::slice::from_ref(slot),
            Self::Many(slots) => slots,
        }
    }

    fn push(&mut self, slot: Arc<Slot<V>>) {
        match self {
            Self::One(first) => {
                let first = Arc::clone(first);
                *self = Self::Many(vec![first, slot]);
            }
            Self::Many(slots) => slots.push(slot),
        }
    }

    /// Retains matching slots and returns whether any slot remains.
    fn retain(&mut self, mut keep: impl FnMut(&Arc<Slot<V>>) -> bool) -> bool {
        match self {
            Self::One(slot) => keep(slot),
            Self::Many(slots) => {
                slots.retain(keep);
                if slots.len() == 1 {
                    let only = slots.pop().expect("len == 1");
                    *self = Self::One(only);
                    true
                } else {
                    !slots.is_empty()
                }
            }
        }
    }
}

/// One computation's state, shared by its starter, its waiters and its holds.
pub struct Slot<V> {
    state: Mutex<State<V>>,
    application: OnceLock<Attempt>,
    pub(crate) usage: OnceLock<crate::services::accounting::FlightUsage>,
    stop_admission: AtomicBool,
    // A starter wakes readers without keeping the finished value alive.
    wake: Option<Arc<Wake>>,
}

struct Wake {
    #[expect(
        clippy::disallowed_types,
        reason = "the blocking waiters' wake-up, deleted with the blocking API (phase 3.7)"
    )]
    changed: Condvar,
    notify: Notify,
}

struct State<V> {
    phase: Phase<V>,
    /// The holds that keep the finished computation in the table.
    holds: usize,
}

enum Phase<V> {
    /// Running for `waiters` readers; `cancel` stops it when the last one leaves.
    Running {
        waiters: usize,
        cancel: Option<Box<dyn FnOnce() + Send>>,
    },
    /// Every waiter left; the starter is finishing its cancellation.
    TearingDown,
    /// Finished with a value.
    Done(V),
    /// Finished with a value only the already attached readers can read.
    ReadersOnly(V),
    /// Finished without one.
    Abandoned,
}

/// What joining a key gives.
pub enum Joined<K: Hash + Eq + Clone, V: Clone> {
    /// No computation of the key ran: the caller runs it with the starter, and reads it with
    /// the waiter.
    Start(Starter<K, V>, Waiter<V>),
    /// A computation runs, or finished and is held: the caller reads it with the waiter.
    Wait(Waiter<V>),
    /// The key is being torn down ([`Flights::try_join`] only): wait for the teardown, then
    /// join again.
    Busy(Busy<V>),
}

/// A key's teardown, to wait for.
pub struct Busy<V> {
    slot: Arc<Slot<V>>,
}

/// A reader's result.
#[derive(Debug)]
pub enum Read<V> {
    /// The computation's value.
    Done(V),
    /// The computation ended without a value: ask again.
    Abandoned,
    /// The reader's deadline passed first.
    TimedOut,
}

/// The right and duty to finish one computation.
pub struct Starter<K: Hash + Eq + Clone, V: Clone> {
    flights: Arc<Flights<K, V>>,
    key: K,
    slot: Option<Arc<Slot<V>>>,
}

/// One reader of a computation; dropping it leaves the computation.
pub struct Waiter<V> {
    slot: Arc<Slot<V>>,
    left: bool,
    departure: Option<Departure>,
}

/// The departing scan can revoke an unsent admission only when its reader leaves last.
#[derive(Clone)]
pub(crate) struct Departure {
    pub(crate) stop: Cancel,
    pub(crate) deadline: Option<Instant>,
}

impl Departure {
    fn stops_admission(&self) -> bool {
        self.stop.is_cancelled() || self.deadline.is_some_and(|at| at <= Instant::now())
    }
}

/// Keeps a computation in its table once it has finished with a value, until dropped.
pub struct Hold<K: Hash + Eq + Clone, V> {
    flights: Arc<Flights<K, V>>,
    key: K,
    slot: Arc<Slot<V>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<V> Slot<V> {
    pub(crate) fn track_submission(&self, attempt: &Attempt) {
        assert!(
            self.application.set(attempt.clone()).is_ok(),
            "one starter per flight"
        );
        if self.stop_admission.load(Ordering::SeqCst) {
            attempt.stop();
        }
    }

    pub(crate) fn submitted(&self) -> bool {
        self.application
            .get()
            .is_some_and(|attempt| attempt.sent_at().is_some())
    }

    /// A scan abandoning the last waiter at its deadline can stop an admission still queued.
    fn revoke_admission(&self) {
        self.stop_admission.store(true, Ordering::SeqCst);
        if let Some(attempt) = self.application.get()
            && attempt.sent_at().is_none()
        {
            attempt.stop();
        }
    }

    /// Wait for cleanup when the last reader has already left this slot.
    pub(crate) async fn finish_teardown(&self) {
        self.wait_while(|phase| matches!(phase, Phase::TearingDown))
            .await;
    }

    /// Observes settlement without joining the flight as a reader.
    pub(crate) async fn wait_for_settlement(&self) {
        self.wait_while(|phase| matches!(phase, Phase::Running { .. } | Phase::TearingDown))
            .await;
    }

    async fn wait_while(&self, pending: impl Fn(&Phase<V>) -> bool) {
        let Some(wake) = &self.wake else { return };
        loop {
            let notified = wake.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if !pending(&lock(&self.state).phase) {
                return;
            }
            notified.await;
        }
    }

    /// Stops an application flight whose owning scan was cancelled even if readers remain.
    /// New readers wait for the starter to acknowledge cleanup before starting again.
    pub(crate) fn retire(&self) {
        let cancel = {
            let mut state = lock(&self.state);
            match &mut state.phase {
                Phase::Running { cancel, .. } => {
                    let cancel = cancel.take();
                    state.phase = Phase::TearingDown;
                    cancel
                }
                Phase::TearingDown => None,
                Phase::Done(_) | Phase::ReadersOnly(_) | Phase::Abandoned => return,
            }
        };
        self.revoke_admission();
        if let Some(cancel) = cancel {
            cancel();
        }
    }

    #[expect(
        clippy::disallowed_types,
        reason = "the blocking waiters' wake-up, deleted with the blocking API (phase 3.7)"
    )]
    fn running() -> Arc<Slot<V>> {
        Arc::new(Slot {
            state: Mutex::new(State {
                phase: Phase::Running {
                    waiters: 1,
                    cancel: None,
                },
                holds: 0,
            }),
            wake: Some(Arc::new(Wake {
                changed: Condvar::new(),
                notify: Notify::new(),
            })),
            application: OnceLock::new(),
            usage: OnceLock::new(),
            stop_admission: AtomicBool::new(false),
        })
    }

    /// A computation already finished with `value`, for a value read from elsewhere.
    #[must_use]
    pub fn settled(value: V) -> Arc<Slot<V>> {
        Arc::new(Slot {
            state: Mutex::new(State {
                phase: Phase::Done(value),
                holds: 0,
            }),
            wake: None,
            application: OnceLock::new(),
            usage: OnceLock::new(),
            stop_admission: AtomicBool::new(false),
        })
    }

    fn wake(&self) -> &Arc<Wake> {
        self.wake
            .as_ref()
            .expect("a running flight has a wake signal")
    }

    /// A new reader of this computation while it runs or once it has its value; `None` once
    /// it was abandoned or is being torn down, when the key must be joined again.
    #[must_use]
    pub fn attach(self: &Arc<Self>) -> Option<Waiter<V>> {
        self.attach_reader(false)
    }

    /// Continues a read already pinned by a scan, including a readers-only result.
    pub(crate) fn attach_held(self: &Arc<Self>) -> Option<Waiter<V>> {
        self.attach_reader(true)
    }

    fn attach_reader(self: &Arc<Self>, already_reading: bool) -> Option<Waiter<V>> {
        let mut state = lock(&self.state);
        let left = match &mut state.phase {
            Phase::Running { waiters, .. } => {
                *waiters += 1;
                false
            }
            Phase::Done(_) => true,
            Phase::ReadersOnly(_) if already_reading => true,
            Phase::TearingDown | Phase::ReadersOnly(_) | Phase::Abandoned => return None,
        };
        Some(Waiter {
            slot: Arc::clone(self),
            left,
            departure: None,
        })
    }
}

impl<V: Clone> Slot<V> {
    /// The value, once the computation has finished with one.
    #[must_use]
    pub fn value(&self) -> Option<V> {
        match &lock(&self.state).phase {
            Phase::Done(value) => Some(value.clone()),
            _ => None,
        }
    }
}

impl<K: Hash + Eq + Clone, V: Clone> Flights<K, V> {
    /// No computation in flight.
    #[must_use]
    pub fn new() -> Arc<Flights<K, V>> {
        Arc::new(Flights {
            table: Mutex::new(HashMap::new()),
        })
    }

    /// Joins the computation of `key` without waiting: a held finished one whose value `reuse`
    /// accepts, a running one, a teardown barrier, or a new one when none runs. A finished
    /// value `reuse` refuses, such as a failure of another scan, is replaced by a new
    /// computation.
    pub fn try_join(self: &Arc<Self>, key: &K, reuse: impl Fn(&V) -> bool) -> Joined<K, V> {
        let mut table = lock(&self.table);
        Self::find_locked(&table, key, &reuse)
            .unwrap_or_else(|| self.reserve_locked(&mut table, key, reuse))
    }

    /// Atomically checks `cached` under the flight table lock before joining or reserving a
    /// flight for `key`. If `cached` returns `Some(hit)`, returns `Ok(hit)` without modifying
    /// any flight. Calls `may_start` only when a new slot would be created.
    ///
    /// # Errors
    ///
    /// Returns `Err(Some(joined))` for a join and `Err(None)` when a new slot is declined.
    pub fn try_join_or<H>(
        self: &Arc<Self>,
        key: &K,
        cached: impl FnOnce() -> Option<H>,
        reuse: impl Fn(&V) -> bool,
        may_start: impl FnOnce() -> bool,
    ) -> Result<H, Option<Joined<K, V>>> {
        let mut table = lock(&self.table);
        if let Some(hit) = cached() {
            return Ok(hit);
        }
        let joined = Self::find_locked(&table, key, &reuse)
            .or_else(|| may_start().then(|| self.reserve_locked(&mut table, key, reuse)));
        Err(joined)
    }

    fn find_locked(
        table: &HashMap<K, Slots<V>>,
        key: &K,
        reuse: impl Fn(&V) -> bool,
    ) -> Option<Joined<K, V>> {
        if let Some(slots) = table.get(key) {
            for slot in slots.as_slice() {
                if let Phase::Done(value) = &lock(&slot.state).phase
                    && reuse(value)
                {
                    return Some(Joined::Wait(Waiter {
                        slot: Arc::clone(slot),
                        left: true,
                        departure: None,
                    }));
                }
            }
            let mut busy = None;
            for slot in slots.as_slice() {
                let mut state = lock(&slot.state);
                match &mut state.phase {
                    Phase::Running { waiters, .. } => {
                        *waiters += 1;
                        drop(state);
                        return Some(Joined::Wait(Waiter {
                            slot: Arc::clone(slot),
                            left: false,
                            departure: None,
                        }));
                    }
                    Phase::TearingDown if busy.is_none() => {
                        busy = Some(Arc::clone(slot));
                    }
                    Phase::TearingDown
                    | Phase::Done(_)
                    | Phase::ReadersOnly(_)
                    | Phase::Abandoned => {}
                }
            }
            if let Some(slot) = busy {
                return Some(Joined::Busy(Busy { slot }));
            }
        }
        None
    }

    fn reserve_locked(
        self: &Arc<Self>,
        table: &mut HashMap<K, Slots<V>>,
        key: &K,
        reuse: impl Fn(&V) -> bool,
    ) -> Joined<K, V> {
        let slot = Slot::running();
        if let Some(slots) = table.get_mut(key) {
            if slots.retain(|existing| {
                let state = lock(&existing.state);
                state.holds > 0 && matches!(&state.phase, Phase::Done(value) if reuse(value))
            }) {
                slots.push(Arc::clone(&slot));
            } else {
                *slots = Slots::One(Arc::clone(&slot));
            }
        } else {
            table.insert(key.clone(), Slots::One(Arc::clone(&slot)));
        }
        Joined::Start(
            Starter {
                flights: Arc::clone(self),
                key: key.clone(),
                slot: Some(Arc::clone(&slot)),
            },
            Waiter {
                slot,
                left: false,
                departure: None,
            },
        )
    }

    /// Reuses any held finished computation of `key` that `reuse` accepts (S-H-18), waits on
    /// any cancellation teardown still draining for `key` (S-H-24), or starts a new
    /// computation without joining another scan's in-flight call (S-H-22). The new slot stays
    /// registered in `table` alongside any sibling slots until it finishes and its holds end.
    pub(crate) fn start_own(
        self: &Arc<Self>,
        key: &K,
        reuse: impl Fn(&V) -> bool,
        may_start: impl FnOnce() -> bool,
    ) -> Option<Joined<K, V>> {
        let mut table = lock(&self.table);
        let mut remove_key = false;
        if let Some(slots) = table.get_mut(key) {
            let mut busy = None;
            let mut reused = None;
            let kept = slots.retain(|slot| {
                let state = lock(&slot.state);
                match &state.phase {
                    Phase::Done(value) if reuse(value) => {
                        if reused.is_none() {
                            reused = Some(Arc::clone(slot));
                        }
                        state.holds > 0
                    }
                    Phase::TearingDown => {
                        if busy.is_none() {
                            busy = Some(Arc::clone(slot));
                        }
                        true
                    }
                    Phase::Running { .. } => true,
                    Phase::Done(_) | Phase::ReadersOnly(_) | Phase::Abandoned => false,
                }
            });
            if !kept {
                remove_key = true;
            }
            if let Some(slot) = reused {
                if remove_key {
                    table.remove(key);
                }
                return Some(Joined::Wait(Waiter {
                    slot,
                    left: true,
                    departure: None,
                }));
            }
            if let Some(slot) = busy {
                return Some(Joined::Busy(Busy { slot }));
            }
        }
        if !may_start() {
            if remove_key {
                table.remove(key);
            }
            return None;
        }
        let slot = Slot::running();
        if remove_key {
            table.insert(key.clone(), Slots::One(Arc::clone(&slot)));
        } else if let Some(slots) = table.get_mut(key) {
            slots.push(Arc::clone(&slot));
        } else {
            table.insert(key.clone(), Slots::One(Arc::clone(&slot)));
        }
        Some(Joined::Start(
            Starter {
                flights: Arc::clone(self),
                key: key.clone(),
                slot: Some(Arc::clone(&slot)),
            },
            Waiter {
                slot,
                left: false,
                departure: None,
            },
        ))
    }

    /// [`Flights::try_join`] reusing any finished value, blocking through a teardown: never
    /// [`Joined::Busy`].
    pub fn join(self: &Arc<Self>, key: &K) -> Joined<K, V> {
        loop {
            match self.try_join(key, |_| true) {
                Joined::Busy(busy) => busy.wait(),
                joined => return joined,
            }
        }
    }

    /// [`Flights::try_join`], awaiting a teardown: never [`Joined::Busy`].
    pub async fn join_async(self: &Arc<Self>, key: &K, reuse: impl Fn(&V) -> bool) -> Joined<K, V> {
        loop {
            match self.try_join(key, &reuse) {
                Joined::Busy(busy) => busy.wait_async().await,
                joined => return joined,
            }
        }
    }

    /// Holds `slot`, the computation of `key`, in the table once it finishes with a value.
    #[must_use]
    pub fn hold(self: &Arc<Self>, key: K, slot: Arc<Slot<V>>) -> Hold<K, V> {
        self.hold_reading(key, slot, None).0
    }

    /// Pins a result and, for a live scan that can still read it, keeps the flight running.
    pub(crate) fn hold_reading(
        self: &Arc<Self>,
        key: K,
        slot: Arc<Slot<V>>,
        reader: Option<&Departure>,
    ) -> (Hold<K, V>, Option<Waiter<V>>) {
        let reading = {
            let mut state = lock(&slot.state);
            state.holds += 1;
            match (&mut state.phase, reader) {
                (Phase::Running { waiters, .. }, Some(reader)) if !reader.stops_admission() => {
                    *waiters += 1;
                    Some(Waiter {
                        slot: Arc::clone(&slot),
                        left: false,
                        departure: Some(reader.clone()),
                    })
                }
                _ => None,
            }
        };
        (
            Hold {
                flights: Arc::clone(self),
                key,
                slot,
            },
            reading,
        )
    }

    /// The number of keys in flight, held or being torn down.
    #[must_use]
    pub fn len(&self) -> usize {
        lock(&self.table).len()
    }

    /// Whether no key is in flight or held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<V> Busy<V> {
    /// Blocks until the teardown has ended.
    pub fn wait(&self) {
        let mut state = lock(&self.slot.state);
        while matches!(state.phase, Phase::TearingDown) {
            state = self
                .slot
                .wake()
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Awaits the end of the teardown.
    pub async fn wait_async(&self) {
        self.slot.finish_teardown().await;
    }
}

impl<K: Hash + Eq + Clone, V: Clone> Starter<K, V> {
    pub(crate) fn slot(&self) -> &Arc<Slot<V>> {
        self.slot.as_ref().expect("the starter has not finished")
    }

    /// Sets what stops the computation when its last waiter leaves. If every waiter has
    /// already left, it runs at once.
    pub fn on_cancel(&self, cancel: impl FnOnce() + Send + 'static) {
        let mut state = lock(&self.slot().state);
        match &mut state.phase {
            Phase::Running { cancel: slot, .. } => *slot = Some(Box::new(cancel)),
            Phase::TearingDown => {
                drop(state);
                cancel();
            }
            Phase::Done(_) | Phase::ReadersOnly(_) | Phase::Abandoned => {}
        }
    }

    /// Whether every waiter has left, so the value would reach no one (S-H-26).
    #[must_use]
    pub fn unwanted(&self) -> bool {
        matches!(lock(&self.slot().state).phase, Phase::TearingDown)
    }

    /// Finishes with `value`, which every waiter reads, unless every waiter has left: then the
    /// value is discarded (S-H-26). Returns whether a waiter received it.
    pub fn complete(mut self, value: V) -> bool {
        self.finish(Some(value), false)
    }

    /// Publishes to joined waiters and releases the key without retaining the value.
    pub(crate) fn complete_for_readers(mut self, value: V) {
        self.finish(Some(value), true);
    }

    /// Finishes without a value: the waiters ask again.
    pub fn abandon(mut self) {
        self.finish(None, false);
    }

    fn finish(&mut self, mut value: Option<V>, readers_only: bool) -> bool {
        let slot = self.slot.take().expect("one completion per starter");
        let wake = Arc::clone(slot.wake());
        let mut table = lock(&self.flights.table);
        let mut state = lock(&slot.state);
        let delivered = matches!(state.phase, Phase::Running { .. }) && value.is_some();
        state.phase = match value.take_if(|_| delivered) {
            Some(value) if readers_only => Phase::ReadersOnly(value),
            Some(value) => Phase::Done(value),
            _ => Phase::Abandoned,
        };
        if (!delivered || readers_only || state.holds == 0)
            && let Some(slots) = table.get_mut(&self.key)
            && !slots.retain(|registered| !Arc::ptr_eq(registered, &slot))
        {
            table.remove(&self.key);
        }
        drop(state);
        // A reader may already see the value, but releasing its hold takes the table lock.
        // Relinquish our slot before that can happen. If we were its sole owner, move the
        // slot out of the Arc and destroy it outside the lock, where its value can reenter.
        let last = Arc::into_inner(slot);
        drop(table);
        drop(last);
        wake.changed.notify_all();
        wake.notify.notify_waiters();
        delivered
    }
}

impl<K: Hash + Eq + Clone, V: Clone> Drop for Starter<K, V> {
    fn drop(&mut self) {
        if self.slot.is_some() {
            self.finish(None, false);
        }
    }
}

impl<K: Hash + Eq + Clone, V> Hold<K, V> {
    /// The held computation.
    #[must_use]
    pub fn slot(&self) -> &Arc<Slot<V>> {
        &self.slot
    }
}

impl<K: Hash + Eq + Clone, V> Drop for Hold<K, V> {
    fn drop(&mut self) {
        let mut table = lock(&self.flights.table);
        let mut state = lock(&self.slot.state);
        state.holds -= 1;
        if state.holds == 0
            && matches!(state.phase, Phase::Done(_))
            && let Some(slots) = table.get_mut(&self.key)
            && !slots.retain(|slot| !Arc::ptr_eq(slot, &self.slot))
        {
            table.remove(&self.key);
        }
    }
}

impl<V> Waiter<V> {
    /// Whether the slot was still running when this reader attached.
    pub(crate) fn joined_running(&self) -> bool {
        !self.left
    }

    pub(crate) fn set_departure(&mut self, departure: &Departure) {
        self.departure = Some(departure.clone());
    }

    /// The computation this waiter reads.
    #[must_use]
    pub fn slot(&self) -> Arc<Slot<V>> {
        Arc::clone(&self.slot)
    }

    /// Leaves the computation: the last waiter to leave a running one cancels it (S-H-24).
    pub fn leave(mut self) {
        self.depart();
    }

    fn depart(&mut self) {
        if self.left {
            return;
        }
        self.left = true;
        let cancel = {
            let mut state = lock(&self.slot.state);
            match &mut state.phase {
                Phase::Running { waiters, cancel } => {
                    *waiters -= 1;
                    if *waiters > 0 {
                        return;
                    }
                    let cancel = cancel.take();
                    state.phase = Phase::TearingDown;
                    cancel
                }
                Phase::TearingDown | Phase::Done(_) | Phase::ReadersOnly(_) | Phase::Abandoned => {
                    return;
                }
            }
        };
        if self
            .departure
            .as_ref()
            .is_some_and(Departure::stops_admission)
        {
            self.slot.revoke_admission();
        }
        if let Some(cancel) = cancel {
            cancel();
        }
    }
}

impl<V: Clone> Waiter<V> {
    /// Blocks until the computation finishes, or `deadline` passes.
    #[must_use]
    pub fn wait(&self, deadline: Option<Instant>) -> Read<V> {
        self.wait_until(deadline, || false)
    }

    /// [`Waiter::wait`], also ending with [`Read::TimedOut`] once `stopped` returns true.
    /// Check the reader's stop while waiting and before accepting the published value.
    #[must_use]
    pub fn wait_until(&self, deadline: Option<Instant>, stopped: impl Fn() -> bool) -> Read<V> {
        const POLL: std::time::Duration = std::time::Duration::from_millis(10);
        let mut state = lock(&self.slot.state);
        loop {
            match &state.phase {
                Phase::Done(value) | Phase::ReadersOnly(value) => {
                    let value = value.clone();
                    drop(state);
                    return if stopped() {
                        Read::TimedOut
                    } else {
                        Read::Done(value)
                    };
                }
                Phase::Abandoned => return Read::Abandoned,
                Phase::Running { .. } | Phase::TearingDown => {}
            }
            if stopped() {
                return Read::TimedOut;
            }
            let mut wait = POLL;
            if let Some(deadline) = deadline {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Read::TimedOut;
                }
                wait = wait.min(left);
            }
            state = self
                .slot
                .wake()
                .changed
                .wait_timeout(state, wait)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// Awaits the computation's end. A reader that stops waiting drops the future and then the
    /// waiter, which leaves the computation.
    pub async fn wait_async(&self) -> Read<V> {
        let Some(wake) = &self.slot.wake else {
            return self.wait(None);
        };
        loop {
            let notified = wake.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            match &lock(&self.slot.state).phase {
                Phase::Done(value) | Phase::ReadersOnly(value) => return Read::Done(value.clone()),
                Phase::Abandoned => return Read::Abandoned,
                Phase::Running { .. } | Phase::TearingDown => {}
            }
            notified.await;
        }
    }
}

impl<V> Drop for Waiter<V> {
    fn drop(&mut self) {
        self.depart();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn a_second_reader_waits_on_the_first_computation() {
        let flights: Arc<Flights<u32, u32>> = Flights::new();
        let Joined::Start(starter, first) = flights.join(&1) else {
            panic!("nothing ran");
        };
        let Joined::Wait(second) = flights.join(&1) else {
            panic!("one runs");
        };
        assert!(starter.complete(7));
        assert!(matches!(first.wait(None), Read::Done(7)));
        assert!(matches!(second.wait(None), Read::Done(7)));
        let stopped = crate::services::stop::StopView {
            deadline: Some((
                Instant::now(),
                crate::foundation::fault::Fault::stop(
                    crate::foundation::fault::StopKind::RuleTimeout,
                    "the binding stopped",
                ),
            )),
            ..crate::services::stop::StopView::default()
        };
        assert!(matches!(
            second.wait_until(None, || stopped.stopped().is_some()),
            Read::TimedOut
        ));
        assert!(flights.is_empty());
    }

    #[test]
    fn the_last_waiter_cancels_and_the_key_stays_reserved() {
        let flights: Arc<Flights<u32, u32>> = Flights::new();
        let cancelled = Arc::new(AtomicUsize::new(0));
        let Joined::Start(starter, reader) = flights.join(&1) else {
            panic!("nothing ran");
        };
        let seen = Arc::clone(&cancelled);
        starter.on_cancel(move || {
            seen.fetch_add(1, Ordering::SeqCst);
        });
        drop(reader);
        assert_eq!(cancelled.load(Ordering::SeqCst), 1);
        assert!(starter.unwanted());
        // A request during the teardown waits for it, then starts anew.
        let late = {
            let flights = Arc::clone(&flights);
            std::thread::spawn(move || matches!(flights.join(&1), Joined::Start(..)))
        };
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(
            !starter.complete(5),
            "a value nobody waits for is discarded"
        );
        assert!(late.join().expect("the late request ends"));
    }

    #[test]
    fn an_abandoned_computation_is_asked_again() {
        let flights: Arc<Flights<u32, u32>> = Flights::new();
        let Joined::Start(starter, reader) = flights.join(&1) else {
            panic!("nothing ran");
        };
        let Joined::Wait(other) = flights.join(&1) else {
            panic!("one runs");
        };
        drop(reader);
        starter.abandon();
        assert!(matches!(other.wait(None), Read::Abandoned));
        assert!(matches!(flights.join(&1), Joined::Start(..)));
    }

    #[test]
    fn a_held_value_is_read_after_its_computation_ends() {
        let flights: Arc<Flights<u32, u32>> = Flights::new();
        let Joined::Start(starter, reader) = flights.join(&1) else {
            panic!("nothing ran");
        };
        let hold = flights.hold(1, reader.slot());
        assert!(starter.complete(7));
        drop(reader);
        // Held: a late request reads the value instead of starting again.
        let Joined::Wait(late) = flights.try_join(&1, |_| true) else {
            panic!("the held value is read");
        };
        assert!(matches!(late.wait(None), Read::Done(7)));
        // A value the request refuses is replaced by a new computation.
        assert!(matches!(flights.try_join(&1, |_| false), Joined::Start(..)));
        drop(hold);
        assert!(flights.is_empty());
    }

    #[test]
    fn a_teardown_is_busy_for_a_try_and_a_hold_keeps_no_waiter() {
        let flights: Arc<Flights<u32, u32>> = Flights::new();
        let Joined::Start(starter, reader) = flights.join(&1) else {
            panic!("nothing ran");
        };
        let cancelled = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&cancelled);
        starter.on_cancel(move || {
            seen.fetch_add(1, Ordering::SeqCst);
        });
        let hold = flights.hold(1, reader.slot());
        drop(reader);
        assert_eq!(cancelled.load(Ordering::SeqCst), 1, "a hold is no waiter");
        assert!(matches!(flights.try_join(&1, |_| true), Joined::Busy(_)));
        starter.abandon();
        assert!(
            flights.is_empty(),
            "an abandoned computation leaves the table"
        );
        drop(hold);
        assert!(matches!(flights.try_join(&1, |_| true), Joined::Start(..)));
    }
}
