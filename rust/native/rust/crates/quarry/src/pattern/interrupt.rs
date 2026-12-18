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

//! The stop a long search observes (S-H-33): an evaluation enters a [`Scope`] with its
//! binding's stop check and deadline, and every search charges the bytes it scans with
//! [`scanned`], which asks for the stop once per [`INTERVAL`] bytes the thread has scanned
//! since the last check. A search over a long text charges as it goes, in steps no longer
//! than the thread's [`allowance`], so it stops within one interval of its stop counted
//! across searches; a short one charges its text when it ends, so a run of short searches
//! stops too. A search that stops returns what it has found so far and marks the
//! thread interrupted; its caller keeps none of it (S-B-25), and the evaluation reads the mark
//! with [`take_interrupted`] and takes the binding's stop in place of the value. A wait for a
//! part another thread computes ([`wait_for`]) ends at the scope's stop or its deadline
//! ([`until`]), whichever comes first, and marks the thread the same way ([`mark`]).

use std::cell::Cell;
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;
use std::time::Instant;

use crate::foundation::fault::Fault;
use crate::foundation::fault::Stopped;
use crate::foundation::once;
use crate::foundation::once::Unfilled;
use crate::services::stop::StopView as BindingWatch;

/// The bytes a thread scans between two stop checks (S-H-33).
pub const INTERVAL: usize = 64 * 1024;

/// A scope's stop check and the deadline that bounds its waits.
#[derive(Clone)]
struct StopView {
    stop: Stop,
    until: Option<Instant>,
}

#[derive(Clone)]
enum Stop {
    Probe(Rc<dyn Fn() -> bool>),
    Binding(Rc<BindingWatch>),
}

impl Stop {
    fn reached(&self) -> bool {
        match self {
            Self::Probe(stop) => stop(),
            Self::Binding(watch) => watch.stopped().is_some(),
        }
    }
}

thread_local! {
    // The shipped interval is immutable. Copy it once per worker instead of checking the
    // process generation each time a binding tries to read a shared pattern pass.
    static WAIT_SLICE: Duration = crate::config::timing().wait_slice;
    static WATCH: RefCell<Option<StopView>> = const { RefCell::new(None) };
    static INTERRUPTED: Cell<bool> = const { Cell::new(false) };
    static SCANNED: Cell<usize> = const { Cell::new(0) };
}

/// Registers the Rayon worker's search scope before it runs its first binding.
pub(crate) fn prepare_thread() {
    WATCH.with(|_| ());
}

#[cfg(feature = "fakes")]
thread_local! {
    static ON_CHECKPOINT: RefCell<Option<CheckpointObserver>> = const { RefCell::new(None) };
    static ON_WAIT_SLICE: RefCell<Option<Box<dyn Fn()>>> = const { RefCell::new(None) };
}

/// Observes the bytes charged at a checkpoint and provides a probe for the scope's stop.
#[cfg(feature = "fakes")]
pub type CheckpointObserver = Box<dyn Fn(usize, &dyn Fn() -> bool)>;

/// Sets the checkpoint observer of the current test thread.
#[cfg(feature = "fakes")]
pub fn observe_checkpoints(observer: Option<CheckpointObserver>) {
    ON_CHECKPOINT.replace(observer);
}

/// Observes an expired wait slice after waiting for an in-flight value on this thread.
#[cfg(feature = "fakes")]
#[doc(hidden)]
pub fn observe_wait_slices(observer: Option<Box<dyn Fn()>>) {
    ON_WAIT_SLICE.replace(observer);
}

/// The stop check of the evaluation running on this thread, restored to the one before it
/// when dropped, so a pool thread that runs another binding's work while it waits keeps
/// each binding's own check.
pub struct Scope {
    previous: Option<StopView>,
    interrupted: bool,
    scanned: usize,
}

/// Enters a scope whose searches stop once `stop` returns true, and whose waits for a part
/// another thread computes end at `until`, the instant from which `stop` holds.
#[must_use]
pub fn enter(stop: Rc<dyn Fn() -> bool>, until: Option<Instant>) -> Scope {
    enter_watch(Stop::Probe(stop), until)
}

pub(crate) fn enter_binding(watch: BindingWatch) -> Scope {
    let until = watch.deadline();
    enter_watch(Stop::Binding(Rc::new(watch)), until)
}

fn enter_watch(stop: Stop, until: Option<Instant>) -> Scope {
    let previous = WATCH.with(|current| current.replace(Some(StopView { stop, until })));
    Scope {
        previous,
        interrupted: INTERRUPTED.with(|flag| flag.replace(false)),
        scanned: SCANNED.with(|bytes| bytes.replace(0)),
    }
}

pub(crate) fn binding_watch() -> Option<Rc<BindingWatch>> {
    WATCH.with_borrow(|current| match &current.as_ref()?.stop {
        Stop::Binding(watch) => Some(Rc::clone(watch)),
        Stop::Probe(_) => None,
    })
}

impl Drop for Scope {
    fn drop(&mut self) {
        WATCH.with(|current| *current.borrow_mut() = self.previous.take());
        INTERRUPTED.with(|flag| flag.set(self.interrupted));
        SCANNED.with(|bytes| bytes.set(self.scanned));
    }
}

/// Whether a search on this thread observes a stop: a scope is entered.
#[must_use]
pub fn active() -> bool {
    WATCH.with(|current| current.borrow().is_some())
}

/// The scope's deadline, which ends a wait for a part another thread computes.
#[must_use]
pub fn until() -> Option<Instant> {
    WATCH.with(|current| current.borrow().as_ref().and_then(|watch| watch.until))
}

/// The bytes this thread may still scan before its next stop check: a search that scans in
/// steps sizes each step by it, so no more than [`INTERVAL`] bytes pass between two checks
/// across the searches of a scope. At least 1; [`INTERVAL`] outside a scope.
#[must_use]
pub fn allowance() -> usize {
    if !active() {
        return INTERVAL;
    }
    INTERVAL.saturating_sub(SCANNED.with(Cell::get)).max(1)
}

/// Checks cancellation and the wall deadline, as a wait between two slices does.
///
/// # Errors
///
/// [`Stopped`] when the stop has come; the thread is marked interrupted.
pub fn check() -> Result<(), Stopped> {
    if interrupted() || stopped() {
        return Err(Stopped);
    }
    Ok(())
}

/// Charges `bytes` a search scanned and, once the thread has scanned [`INTERVAL`] bytes
/// since the last check, asks for the stop.
///
/// # Errors
///
/// [`Stopped`] when the stop has come, now or at an earlier search since the mark was last
/// taken; the thread is marked interrupted.
pub fn scanned(bytes: usize) -> Result<(), Stopped> {
    if interrupted() {
        return Err(Stopped);
    }
    #[cfg(feature = "fakes")]
    crate::services::work::record(crate::services::work::Work::PatternCharge, bytes);
    let total = SCANNED.with(|scanned| {
        let total = scanned.get().saturating_add(bytes);
        scanned.set(if total >= INTERVAL { 0 } else { total });
        total
    });
    #[cfg(feature = "fakes")]
    if total >= INTERVAL {
        ON_CHECKPOINT.with_borrow(|observer| {
            if let Some(observe) = observer
                && let Some(watch) = WATCH.with_borrow(Clone::clone)
            {
                observe(total, &|| watch.stop.reached());
            }
        });
    }
    if total >= INTERVAL && stopped() {
        return Err(Stopped);
    }
    Ok(())
}

/// Whether the scope's stop has come; when it has, the thread is marked interrupted.
fn stopped() -> bool {
    let stop = WATCH.with_borrow(|current| current.as_ref().map(|watch| watch.stop.clone()));
    let stopped = stop.is_some_and(|stop| stop.reached());
    if stopped {
        mark();
    }
    stopped
}

/// The value of `cell`, computed by `init` on this thread when no other thread is computing
/// it; otherwise waited for, in a scope in slices of the configured wait interval with a stop check between
/// them and until the scope's deadline at most, and outside a scope until it is stored.
///
/// # Errors
///
/// [`Stopped`] when the stop or the deadline comes first (the thread is marked interrupted),
/// or `init`'s own.
pub fn wait_for<V>(
    cell: &once::Cell<V>,
    init: impl FnOnce() -> Result<V, Stopped>,
) -> Result<&V, Stopped> {
    wait_in_slices(cell, init, || {
        if until().is_some_and(|until| Instant::now() >= until) {
            mark();
            return Err(Stopped);
        }
        check()
    })
}

/// Wait for an evaluation's shared build, preserving the binding's own typed stop.
pub(crate) fn wait_for_binding<V>(
    cell: &once::Cell<V>,
    init: impl FnOnce() -> Result<V, Fault>,
) -> Result<&V, Fault> {
    let Some(watch) = binding_watch() else {
        return cell.get_or_try_init(None, init).map_err(Unfilled::failure);
    };
    let check = || watch.stopped().map_or(Ok(()), Err);
    check()?;
    let value = wait_in_slices(
        cell,
        || {
            check()?;
            init()
        },
        || {
            check()?;
            if let Some((at, stop)) = &watch.deadline
                && Instant::now() >= *at
            {
                return Err(stop.clone());
            }
            Ok(())
        },
    )?;
    // A peer can publish between checking the stop and waking. The value remains available
    // to other readers, while this reader takes its own stop.
    check()?;
    Ok(value)
}

fn wait_in_slices<V, E>(
    cell: &once::Cell<V>,
    init: impl FnOnce() -> Result<V, E>,
    check_after_slice: impl Fn() -> Result<(), E>,
) -> Result<&V, E> {
    let mut init = Some(init);
    loop {
        let until = active().then(|| {
            let slice = Instant::now() + WAIT_SLICE.with(|slice| *slice);
            self::until().map_or(slice, |until| until.min(slice))
        });
        let filled = cell.get_or_try_init(until, || {
            let Some(init) = init.take() else {
                unreachable!("a waiter computes a cell at most once")
            };
            init()
        });
        match filled {
            Ok(value) => return Ok(value),
            Err(Unfilled::Failed(stopped)) => return Err(stopped),
            Err(Unfilled::TimedOut) => {
                #[cfg(feature = "fakes")]
                ON_WAIT_SLICE.with_borrow(|observe| {
                    if let Some(observe) = observe {
                        observe();
                    }
                });
                check_after_slice()?;
            }
        }
    }
}

/// Marks the thread interrupted: a wait for a part another thread computes outlasted the
/// scope's deadline.
pub fn mark() {
    INTERRUPTED.with(|flag| flag.set(true));
}

/// Whether a search stopped since the last call, clearing the mark.
#[must_use]
pub fn take_interrupted() -> bool {
    INTERRUPTED.with(|flag| flag.replace(false))
}

/// Whether a search stopped since the last [`take_interrupted`], leaving the mark.
#[must_use]
pub fn interrupted() -> bool {
    INTERRUPTED.with(Cell::get)
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use super::INTERVAL;
    use super::allowance;
    use super::enter;
    use super::interrupted;
    use super::scanned;
    use super::take_interrupted;
    use crate::foundation::fault::Stopped;

    #[test]
    fn short_searches_ask_for_the_stop_once_per_interval_and_a_scope_restores_the_mark() {
        let checks = Rc::new(std::cell::Cell::new(0usize));
        let seen = Rc::clone(&checks);
        let outer = enter(
            Rc::new(move || {
                seen.set(seen.get() + 1);
                seen.get() >= 2
            }),
            None,
        );
        for _ in 0..(INTERVAL / 1000) {
            assert_eq!(scanned(1000), Ok(()));
        }
        assert_eq!(checks.get(), 0);
        assert_eq!(allowance(), INTERVAL - (INTERVAL / 1000) * 1000);
        assert_eq!(scanned(1000), Ok(()));
        assert_eq!(checks.get(), 1);
        assert_eq!(allowance(), INTERVAL);
        // The second check stops; every later charge stops without asking again.
        assert_eq!(scanned(INTERVAL), Err(Stopped));
        assert_eq!(scanned(1), Err(Stopped));
        assert_eq!(checks.get(), 2);
        {
            let _inner = enter(Rc::new(|| false), None);
            assert!(!interrupted());
            assert_eq!(scanned(INTERVAL), Ok(()));
        }
        assert!(take_interrupted());
        drop(outer);
        // Without a scope nothing stops.
        assert_eq!(scanned(10 * INTERVAL), Ok(()));
        assert!(!interrupted());
    }
}
