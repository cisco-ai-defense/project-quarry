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

//! Storage and sizing for a process generation's worker handles.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::ThreadId;

use super::generation::generation;

/// The pool size a host asked for and whether a pool has read it, in one word (S-H-39): the
/// size in the low 32 bits (0 for one thread per CPU the process may use), and in the high 32
/// bits the generation whose pool read it, plus one, or 0 while no pool has. A forked child
/// sees its parent's seal as another generation's, so its own pool is unsealed and starts from
/// the size its parent asked for.
static THREADS: AtomicU64 = AtomicU64::new(0);

/// Lazy, per-generation handles for the CPU pool and async runtimes.
#[derive(Default)]
pub(crate) struct PoolHandles {
    pub(crate) cpu: OnceLock<Result<rayon::ThreadPool, String>>,
    pub(crate) effects: OnceLock<Result<tokio::runtime::Runtime, String>>,
    pub(crate) drivers: OnceLock<Result<tokio::runtime::Runtime, String>>,
}

pub(crate) fn pool_size(generation: usize) -> u32 {
    seal(&THREADS, generation)
}

/// Sets the CPU pool's size for this process and the children it forks later; 0 restores
/// one thread per CPU the process may use (`available_parallelism`, which reads the cgroup
/// quota and CPU affinity on Linux). A host that runs several Quarry processes on one pod
/// passes a smaller size before loading its first engine.
///
/// # Errors
///
/// This process's pool has already read its size, so the size would not apply to it
/// (S-H-39).
pub fn set_threads(threads: u32) -> Result<(), &'static str> {
    ask(&THREADS, generation(), threads)
}

/// The high 32 bits of a word sealed by `generation`'s pool.
fn seal_of(generation: usize) -> u64 {
    u64::try_from(generation)
        .unwrap_or(u64::MAX)
        .saturating_add(1)
        .min(u64::from(u32::MAX))
        << 32
}

/// Writes `threads` into `word` unless `generation`'s pool has read it.
fn ask(word: &AtomicU64, generation: usize, threads: u32) -> Result<(), &'static str> {
    let sealed = seal_of(generation);
    let mut current = word.load(Ordering::SeqCst);
    loop {
        if current & !u64::from(u32::MAX) == sealed {
            return Err("set_threads must be called before Quarry starts the CPU pool");
        }
        match word.compare_exchange(
            current,
            u64::from(threads),
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            Ok(_) => return Ok(()),
            Err(seen) => current = seen,
        }
    }
}

/// Seals `word` for `generation`'s pool and returns the size it holds: later [`ask`]s in this
/// generation fail, and a size an `ask` wrote before is the size returned.
fn seal(word: &AtomicU64, generation: usize) -> u32 {
    let sealed = seal_of(generation);
    let mut current = word.load(Ordering::SeqCst);
    loop {
        let size = current & u64::from(u32::MAX);
        if current & !u64::from(u32::MAX) == sealed {
            return u32::try_from(size).unwrap_or(u32::MAX);
        }
        match word.compare_exchange(current, sealed | size, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return u32::try_from(size).unwrap_or(u32::MAX),
            Err(seen) => current = seen,
        }
    }
}

/// Whether work is running on the host thread that drives the scan.
pub(crate) fn on_caller(thread: Option<ThreadId>) -> bool {
    thread.is_some_and(|thread| thread == std::thread::current().id())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;

    use super::{ask, seal};

    #[test]
    fn the_size_word_applies_a_size_asked_before_its_seal_s_h_39() {
        let word = AtomicU64::new(0);
        assert_eq!(ask(&word, 0, 3), Ok(()));
        // A repeat before the seal replaces the size.
        assert_eq!(ask(&word, 0, 4), Ok(()));
        assert_eq!(seal(&word, 0), 4);
        assert_eq!(seal(&word, 0), 4, "a second read keeps the size");
        assert!(
            ask(&word, 0, 8).is_err(),
            "a size after the seal would not apply"
        );
        assert_eq!(seal(&word, 0), 4);
        // A forked child, the next generation, is unsealed and starts from the parent's size.
        assert_eq!(
            seal(
                &AtomicU64::new(word.load(std::sync::atomic::Ordering::SeqCst)),
                1
            ),
            4
        );
        assert_eq!(ask(&word, 1, 2), Ok(()));
        assert_eq!(seal(&word, 1), 2);
        assert!(ask(&word, 1, 1).is_err());
    }
}
