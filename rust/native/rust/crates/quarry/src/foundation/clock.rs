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

//! The calling thread's CPU clock uses `CLOCK_THREAD_CPUTIME_ID` on Unix and `GetThreadTimes` on Windows. The
//! work clock a scan's `cpu_ms` reads (S-G-52), which adds the CPU of the pool helpers this
//! thread waited for.

use std::cell::Cell;
use std::time::Duration;

#[cfg(all(unix, not(miri)))]
use rustix::time::{ClockId, clock_gettime};

/// The CPU time the calling thread has used.
#[cfg(all(unix, not(miri)))]
#[must_use]
pub fn thread_cpu() -> Duration {
    let now = clock_gettime(ClockId::ThreadCPUTime);
    // The thread clock starts at 0 and only grows, so both fields are non-negative.
    Duration::new(
        u64::try_from(now.tv_sec).unwrap_or(0),
        u32::try_from(now.tv_nsec).unwrap_or(0),
    )
}

/// The calling thread's user and kernel CPU time, as Python reads on Windows.
#[cfg(all(windows, not(miri)))]
#[must_use]
pub fn thread_cpu() -> Duration {
    use winsafe::prelude::*;

    const TICKS_PER_SECOND: u64 = 10_000_000;
    let (_, _, kernel, user) = winsafe::HTHREAD::GetCurrentThread()
        .GetThreadTimes()
        .expect("GetThreadTimes failed for the calling thread");
    let ticks = u64::from(kernel) + u64::from(user);
    let nanos = (ticks % TICKS_PER_SECOND) * 100;
    Duration::new(
        ticks / TICKS_PER_SECOND,
        u32::try_from(nanos).expect("less than one second of nanoseconds"),
    )
}

/// Miri cannot read the thread CPU clock. Its scan tests exercise evaluation without CPU metering.
#[cfg(miri)]
#[must_use]
pub fn thread_cpu() -> Duration {
    Duration::ZERO
}

thread_local! {
    /// The CPU that pool helpers spent on work this thread waited for ([`lend`]).
    static LENT: Cell<Duration> = const { Cell::new(Duration::ZERO) };
}

/// Adds `cpu`, which a pool helper spent on an item this thread waits for, to this thread's
/// work clock: the helper's thread clock is not this one's, so a task that hands items to
/// helpers would otherwise report only its own share (`tokens::at_once`).
pub fn lend(cpu: Duration) {
    LENT.with(|lent| lent.set(lent.get().saturating_add(cpu)));
}

/// The CPU this thread's work has used: its own thread clock and what helpers lent it. Like the
/// thread clock it only grows, so a task's CPU is the difference of two readings (S-G-52).
#[must_use]
pub fn work_cpu() -> Duration {
    thread_cpu().saturating_add(LENT.with(Cell::get))
}

#[cfg(test)]
mod tests {
    use super::{lend, thread_cpu, work_cpu};

    #[test]
    fn the_thread_clock_moves_forward_with_work() {
        let before = thread_cpu();
        let mut x = 0u64;
        for i in 0..2_000_000u64 {
            x = std::hint::black_box(x.wrapping_mul(31).wrapping_add(i));
        }
        std::hint::black_box(x);
        assert!(thread_cpu() > before);
    }

    #[test]
    fn the_work_clock_adds_what_helpers_lend() {
        let before = work_cpu();
        lend(std::time::Duration::from_secs(3));
        assert!(work_cpu() >= before + std::time::Duration::from_secs(3));
    }
}
