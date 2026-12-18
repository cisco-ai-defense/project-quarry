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

//! The process root: per process generation, the
//! CPU pool rule bindings run on, the tokio runtime calls run on, and the shared default
//! result cache (`Bounds::default()`). An engine load starts the workers. A forked child's
//! first entry builds a fresh root (S-H-35); the parent's is never touched or dropped there
//! (S-H-36).

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use super::cache::{Bounds, Cache, Tier1};
use crate::foundation::generation::generation;
use crate::foundation::panic::EVALUATION_STACK;
use crate::foundation::panic::panic_text;
use crate::foundation::pools::{PoolHandles, pool_size};
use crate::foundation::process::PerProcess;

/// The worker threads of the effects runtime: calls wait on I/O, so two serve every scan.
const EFFECT_THREADS: usize = 2;

/// The stack of the effects runtime's threads, its blocking threads included.
const BLOCKING_STACK: usize = 8 * 1024 * 1024;

/// At least two drivers can advance scans independently. More workers serve wider CPU pools,
/// with a cap for processes that see many cores.
const MAX_DRIVER_THREADS: usize = 8;
const INPUT_THREADS: usize = 4;

/// Runs `work` on this process's CPU pool while the calling thread waits, so the pool's size
/// bounds its CPU (S-H-39); on a pool thread it runs there.
///
/// # Errors
///
/// The operating system's refusal of the pool's threads.
#[expect(
    clippy::disallowed_methods,
    reason = "the entry into the pool for callers outside it"
)]
pub fn on_pool<R: Send>(work: impl FnOnce() -> R + Send) -> Result<R, String> {
    Ok(root().pool().map_err(str::to_owned)?.install(work))
}

/// One generation's root.
pub struct Root {
    /// The generation it belongs to.
    pub generation: usize,
    pools: PoolHandles,
    adapters: OnceLock<Result<AdapterWorkers, String>>,
    /// The shared default result cache (`Bounds::default()`), immutable once built.
    default_cache: Arc<Cache>,
}

static ROOTS: PerProcess<Root> = PerProcess::new();

/// This process generation's root.
pub fn root() -> &'static Root {
    ROOTS.get(|| {
        crate::tokens::tokenizer::warm_dependency_statics_without_fork_hook();
        Root {
            generation: generation(),
            pools: PoolHandles::default(),
            adapters: OnceLock::new(),
            default_cache: Cache::new(Bounds::default()),
        }
    })
}

impl Root {
    /// Starts this generation's workers before a loaded engine becomes available. Each
    /// initializer retains its startup error for the scan interfaces to report (S-H-39).
    pub(crate) fn prepare(&self) -> Result<(), &str> {
        self.pool()?;
        self.runtime()?;
        Ok(())
    }

    /// The CPU pool: a private `rayon` pool, never the global one, whose threads have the
    /// evaluator's stack (`eval::EVALUATION_STACK`).
    ///
    /// # Errors
    ///
    /// The operating system's refusal of the pool's threads, for the generation's life.
    pub fn pool(&self) -> Result<&rayon::ThreadPool, &str> {
        let built = self.pools.cpu.get_or_init(|| {
            let threads = match pool_size(self.generation) {
                0 => std::thread::available_parallelism().map_or(1, std::num::NonZero::get),
                threads => usize::try_from(threads).unwrap_or(usize::MAX),
            };
            let startup = Arc::new(WorkerStartup::default());
            let starting = Arc::clone(&startup);
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .stack_size(EVALUATION_STACK)
                .thread_name(|index| format!("quarry-{index}"))
                .start_handler(move |_| {
                    crate::pattern::interrupt::prepare_thread();
                    starting.started();
                })
                .build()
                .map_err(|error| format!("Quarry's CPU pool did not start: {error}"))?;
            startup.wait(pool.current_num_threads());
            Ok(pool)
        });
        built.as_ref().map_err(String::as_str)
    }

    /// The effects runtime.
    ///
    /// # Errors
    ///
    /// The operating system's refusal of the runtime's threads, for the generation's life.
    pub fn runtime(&self) -> Result<&tokio::runtime::Runtime, &str> {
        let built = self.pools.effects.get_or_init(|| {
            let refused = |error: &dyn std::fmt::Display| {
                format!("Quarry's effects runtime did not start: {error}")
            };
            // tokio panics instead of returning an error when the operating system refuses a
            // worker that no thread of the runtime can stand in for (`OS can't spawn worker
            // thread`), so the workers' threads are started once first, and a refusal is the
            // startup error with the OS's text (S-H-39). A refusal that lands between the two,
            // which only another thread's use of the same limit can cause, is caught.
            threads_start(EFFECT_THREADS, BLOCKING_STACK).map_err(|error| refused(&error))?;
            let startup = Arc::new(WorkerStartup::default());
            let starting = Arc::clone(&startup);
            let runtime = catch_unwind(AssertUnwindSafe(|| {
                tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(EFFECT_THREADS)
                    .thread_stack_size(BLOCKING_STACK)
                    .enable_time()
                    .enable_io()
                    .thread_name("quarry-effects")
                    .on_thread_start(move || {
                        RUNTIME_THREAD.set(RuntimeThread::Effects);
                        starting.started();
                    })
                    .build()
            }))
            .map_err(|panic| refused(&panic_text(&*panic)))?
            .map_err(|error| refused(&error))?;
            startup.wait(EFFECT_THREADS);
            Ok(runtime)
        });
        built.as_ref().map_err(String::as_str)
    }

    /// The Python scan scheduler, separate from the effects runtime and model builders.
    ///
    /// # Errors
    /// The operating system refused to start the scheduler in this process generation.
    #[doc(hidden)]
    pub fn drivers(&self) -> Result<&tokio::runtime::Runtime, &str> {
        self.prepare()?;
        self.pools
            .drivers
            .get_or_init(|| {
                let refused = |error: &dyn std::fmt::Display| {
                    format!("Quarry's scan driver thread did not start: {error}")
                };
                let threads = self.pool()?.current_num_threads();
                let workers = threads.clamp(2, MAX_DRIVER_THREADS);
                let stack = if threads == 1 {
                    EVALUATION_STACK
                } else {
                    BLOCKING_STACK
                };
                threads_start(workers, stack).map_err(|error| refused(&error))?;
                let startup = Arc::new(WorkerStartup::default());
                let starting = Arc::clone(&startup);
                let runtime = catch_unwind(AssertUnwindSafe(|| {
                    tokio::runtime::Builder::new_multi_thread()
                        .worker_threads(workers)
                        .thread_stack_size(stack)
                        .thread_name("quarry-scan")
                        .enable_time()
                        .on_thread_start(move || {
                            RUNTIME_THREAD.set(RuntimeThread::Driver);
                            starting.started();
                        })
                        .build()
                }))
                .map_err(|panic| refused(&panic_text(&*panic)))?
                .map_err(|error| refused(&error))?;
                startup.wait(workers);
                Ok(runtime)
            })
            .as_ref()
            .map_err(String::as_str)
    }

    pub(crate) fn on_driver(&self) -> bool {
        if RUNTIME_THREAD.get() != RuntimeThread::Driver {
            return false;
        }
        let Some(Ok(runtime)) = self.pools.drivers.get() else {
            return false;
        };
        tokio::runtime::Handle::try_current()
            .is_ok_and(|handle| handle.id() == runtime.handle().id())
    }

    /// The workers that run synchronous input adaptation for an async Python scan. Only
    /// an engine with Python input adapters prepares this pool.
    ///
    /// # Errors
    /// The operating system refused to start the adapter workers.
    #[doc(hidden)]
    pub fn adapters(&self) -> Result<&AdapterWorkers, &str> {
        self.adapters
            .get_or_init(|| {
                let startup = Arc::new(WorkerStartup::default());
                let starting = Arc::clone(&startup);
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(INPUT_THREADS)
                    .stack_size(BLOCKING_STACK)
                    .thread_name(|index| format!("quarry-input-{index}"))
                    .start_handler(move |_| starting.started())
                    .build()
                    .map_err(|error| {
                        format!("Quarry's input adapter workers did not start: {error}")
                    })?;
                startup.wait(pool.current_num_threads());
                Ok(AdapterWorkers {
                    pool,
                    occupied: AtomicUsize::new(0),
                })
            })
            .as_ref()
            .map_err(String::as_str)
    }

    /// The process generation's shared default cache (`Bounds::default()`).
    #[must_use]
    pub fn default_cache(&self) -> Arc<Cache> {
        Arc::clone(&self.default_cache)
    }

    /// The default cache's Tier 1 store.
    #[must_use]
    pub fn tier1(&self) -> Arc<Tier1> {
        self.default_cache.tier1()
    }
}

/// Separate execution for Python input converters, which are synchronous application code.
#[doc(hidden)]
pub struct AdapterWorkers {
    pool: rayon::ThreadPool,
    occupied: AtomicUsize,
}

impl AdapterWorkers {
    /// Submits a converter. A host callback can synchronously wait for another scan's
    /// converter, so a full input pool cannot queue a potentially dependent conversion.
    ///
    /// # Errors
    /// The operating system refused a worker when all resident workers were occupied.
    pub fn submit(&'static self, work: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
        let reserved = self
            .occupied
            .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                (used < INPUT_THREADS).then_some(used + 1)
            });
        if reserved.is_ok() {
            struct Reservation(&'static AtomicUsize);
            impl Drop for Reservation {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::Release);
                }
            }
            let reservation = Reservation(&self.occupied);
            self.pool.spawn(move || {
                let _reservation = reservation;
                work();
            });
        } else {
            std::thread::Builder::new()
                .name("quarry-input-overflow".to_owned())
                .stack_size(BLOCKING_STACK)
                .spawn(work)?;
        }
        Ok(())
    }
}

/// Engine load waits for the workers it actually started to touch their allocator.
#[derive(Default)]
#[expect(
    clippy::disallowed_types,
    reason = "engine load waits for already-started workers"
)]
struct WorkerStartup {
    started: Mutex<usize>,
    ready: std::sync::Condvar,
}

impl WorkerStartup {
    fn started(&self) {
        // glibc can reserve a new arena on a worker's first allocation. Do it before
        // returning from load, so the first scan uses the worker's existing arena.
        #[cfg(target_os = "linux")]
        drop(std::hint::black_box(Box::new(0_u8)));
        *self.started.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        self.ready.notify_one();
    }

    fn wait(&self, workers: usize) {
        let started = self.started.lock().unwrap_or_else(PoisonError::into_inner);
        drop(
            self.ready
                .wait_while(started, |started| *started < workers)
                .unwrap_or_else(PoisonError::into_inner),
        );
    }
}

/// Starts `count` threads with `stack`-byte stacks, all alive at once, then ends them: whether
/// the operating system takes that many such threads now.
///
/// # Errors
///
/// The operating system's refusal of one of them.
fn threads_start(count: usize, stack: usize) -> std::io::Result<()> {
    let mut started = Vec::with_capacity(count);
    let mut refused = Ok(());
    for _ in 0..count {
        let (keep, kept) = std::sync::mpsc::channel::<()>();
        match std::thread::Builder::new()
            .name("quarry-effects-check".to_owned())
            .stack_size(stack)
            .spawn(move || {
                // Ends when `keep` is dropped.
                let _ = kept.recv();
            }) {
            Ok(thread) => started.push((Some(keep), thread)),
            Err(error) => {
                refused = Err(error);
                break;
            }
        }
    }
    // Every started probe stays alive through the spawn attempts. Release them all before waiting.
    for (keep, _) in &mut started {
        drop(keep.take());
    }
    for (_, thread) in started {
        let _ = thread.join();
    }
    refused
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RuntimeThread {
    Outside,
    Effects,
    Driver,
}

thread_local! {
    /// Which Quarry runtime started this thread, regardless of the entered handle.
    static RUNTIME_THREAD: Cell<RuntimeThread> = const { Cell::new(RuntimeThread::Outside) };
}

/// Whether this thread is one an effects runtime started, a worker or a blocking thread: a
/// thread of another runtime that has entered the effects runtime's handle is not one. tokio
/// starts both kinds through one hook and offers no stable way to tell them apart, so a
/// blocking thread counts too (S-H-27 states what that leaves unsupported).
pub(crate) fn on_effects_thread() -> bool {
    RUNTIME_THREAD.get() == RuntimeThread::Effects
}
