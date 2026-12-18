// Copyright 2026 Cisco Systems, Inc. and its affiliates
// SPDX-License-Identifier: Apache-2.0

//! The contract between the scan engine and its drivers.

use std::any::Any;
use std::collections::BTreeMap;
use std::future::{Future, poll_fn};
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::task::{Context, Poll, Waker};
use std::thread::ThreadId;

use super::report::ScanReport;
use super::scan::{self, PreparedState, ScanError, ScanHandle, ScanOptions};
use crate::config::costs::Overrides;
use crate::load::compiled::CompiledProgram;
use crate::services::cache::Cache;
use crate::services::direct::{DirectAnswer, DirectRequest};
use crate::services::effect::{Kept, Services};
use crate::services::json::Json;
use crate::services::telemetry::ScanTrace;

/// A verified program with its bindings and the engine state needed to scan it.
pub struct Prepared {
    pub(super) compiled: Arc<CompiledProgram>,
    pub(super) bound: BoundServices,
    pub(super) state: PreparedState,
}

/// The resolved services and cache used by a prepared program.
#[derive(Clone)]
pub struct BoundServices {
    pub(crate) services: Arc<Services>,
    pub(crate) cache: Arc<Cache>,
}

impl BoundServices {
    /// Uses a caller-selected result cache.
    #[must_use]
    pub fn with_cache(services: Services, cache: Arc<Cache>) -> Self {
        Self {
            services: Arc::new(services),
            cache,
        }
    }
}

impl From<Services> for BoundServices {
    fn from(services: Services) -> Self {
        Self::with_cache(services, Cache::default_shared())
    }
}

/// Prepares a compiled policy and its resolved services for scanning.
#[must_use]
pub fn prepare(program: Arc<CompiledProgram>, services: BoundServices) -> Prepared {
    prepare_with_costs(program, services, &Overrides::default())
}

pub(crate) fn prepare_with_costs(
    program: Arc<CompiledProgram>,
    services: BoundServices,
    operation_costs: &Overrides,
) -> Prepared {
    Prepared::from_compiled(program, services, operation_costs)
}

impl Prepared {
    pub(crate) fn result_cache(&self) -> &Cache {
        &self.bound.cache
    }

    pub(crate) fn set_result_cache(&mut self, cache: Arc<Cache>) {
        self.bound.cache = cache;
    }
}

/// Readiness of the prepared policy's privacy signatures.
pub struct GateReport {
    /// Whether each signature has its required gate.
    pub signature_gates: BTreeMap<String, bool>,
}

/// The input and scan options selected by the facade.
pub struct ScanRequest<'a> {
    /// The input view prepared by the facade.
    pub input: &'a Json,
    /// The selected bindings, limits, and requested evidence.
    pub options: &'a ScanOptions,
}

/// Driver capabilities for one scan.
pub struct ScanEnvironment<'a> {
    /// The thread and suspension behavior of this driver.
    pub driver: Driver<'a>,
    /// The facade's trace for this scan, if enabled.
    pub trace: Option<&'a Arc<ScanTrace>>,
}

/// How this task runs its rounds.
pub enum Driver<'a> {
    /// Waits synchronously on its driver thread.
    Caller {
        /// An optional borrowed signal check on the driver thread.
        check_interrupt: Option<&'a (dyn Fn() -> bool + Sync)>,
    },
    /// Yields at asynchronous effect and teardown boundaries.
    Scheduled {
        /// The thread eligible to poll the initial host work.
        caller: Option<ThreadId>,
        /// Records the evidence wait for drivers with an external release gate.
        trace_evidence_wait: bool,
    },
}

/// A failure before progression begins.
pub type ScanRejection = ScanError;
/// A process-checked handle on a task's cancellation signal.
pub type CancelHandle = ScanHandle;
/// The detached result of the bindings, evidence and accounting.
pub struct ScanOutcome {
    /// Binding outcomes, evidence, and usage.
    pub report: ScanReport,
    /// The typed detached reply of a direct model binding.
    pub answer: Option<DirectAnswer>,
}

pub(crate) struct DirectRead<'a> {
    pub(crate) request: &'a DirectRequest,
    pub(crate) classifier: OnceLock<Kept>,
    pub(crate) answer: OnceLock<DirectAnswer>,
}

impl<'a> DirectRead<'a> {
    pub(super) fn new(request: &'a DirectRequest) -> Self {
        Self {
            request,
            classifier: OnceLock::new(),
            answer: OnceLock::new(),
        }
    }

    pub(super) fn into_answer(self) -> Option<DirectAnswer> {
        self.classifier
            .into_inner()
            .map(DirectAnswer::Classifier)
            .or_else(|| self.answer.into_inner())
    }
}

type Progression<'a> = Pin<Box<dyn Future<Output = Result<ScanOutcome, ScanError>> + Send + 'a>>;

/// Starts a scan's progression. The driver polls it through cleanup and final recording.
///
/// # Errors
///
/// Returns a rejection if the cancellation handle belongs to a different process.
pub fn start<'a>(
    prepared: &'a Prepared,
    request: ScanRequest<'a>,
    env: ScanEnvironment<'a>,
) -> Result<ScanTask<'a>, ScanRejection> {
    begin(prepared, request, env, None)
}

/// Starts one direct binding through the same task progression as a rule scan.
/// Its typed reply is carried by the finished task alongside the binding outcome.
///
/// # Errors
///
/// Returns the same early rejections as [`start`].
pub fn direct<'a>(
    prepared: &'a Prepared,
    request: ScanRequest<'a>,
    env: ScanEnvironment<'a>,
    read: &'a DirectRequest,
) -> Result<ScanTask<'a>, ScanRejection> {
    begin(prepared, request, env, Some(read))
}

/// Polls the same progression on a synchronous driver's stack. It runs through teardown
/// in one poll and needs no shared verdict gate or owned cancellation handle.
pub(crate) fn run_caller(
    prepared: &Prepared,
    request: ScanRequest<'_>,
    env: ScanEnvironment<'_>,
) -> Result<ScanReport, ScanError> {
    let cancel = request.options.cancel.as_ref();
    let gate = VerdictGate {
        state: AtomicU8::new(VerdictGate::RELEASED),
        inner: Mutex::default(),
    };
    let mut progression = pin!(scan::advance(prepared, request, env, &gate, cancel, None));
    let mut cx = Context::from_waker(Waker::noop());
    match progression.as_mut().poll(&mut cx) {
        Poll::Ready(outcome) => outcome.map(|outcome| outcome.report),
        Poll::Pending => unreachable!("the caller-thread driver waits synchronously"),
    }
}

#[expect(
    clippy::large_futures,
    reason = "the task pins all scan progression state in one allocation"
)]
fn begin<'a>(
    prepared: &'a Prepared,
    request: ScanRequest<'a>,
    env: ScanEnvironment<'a>,
    direct: Option<&'a DirectRequest>,
) -> Result<ScanTask<'a>, ScanRejection> {
    if let Some(handle) = &request.options.cancel {
        handle.check()?;
    }
    let cancel = request.options.cancel.clone();
    let gate = Arc::new(VerdictGate::default());
    let progress = Arc::clone(&gate);
    let task_cancel = cancel.clone();
    let future = Box::pin(async move {
        scan::advance(prepared, request, env, &progress, cancel.as_ref(), direct).await
    });
    Ok(ScanTask {
        future,
        gate,
        cancel: task_cancel,
    })
}

/// One pinned scan progression that the facade may transfer between threads.
pub struct ScanTask<'a> {
    future: Progression<'a>,
    gate: Arc<VerdictGate>,
    cancel: Option<CancelHandle>,
}

/// An observable boundary of one task.
#[expect(
    clippy::large_enum_variant,
    reason = "moving the finished report avoids a separate allocation on every scan"
)]
pub enum Step {
    /// Progress is suspended and the driver will be woken to poll again.
    Pending,
    /// Verdicts have settled. Evidence and final recording can still be pending.
    VerdictReady,
    /// Cleanup and recording are complete.
    Done(Result<ScanOutcome, ScanError>),
}

impl ScanTask<'_> {
    /// Advances the scan until it suspends, has verdicts, or finishes.
    ///
    /// Drivers stop polling after receiving `Done`.
    pub fn poll(&mut self, cx: &mut Context<'_>) -> Step {
        match self.future.as_mut().poll(cx) {
            Poll::Ready(outcome) => Step::Done(outcome),
            Poll::Pending
                if self
                    .gate
                    .state
                    .compare_exchange(
                        VerdictGate::READY,
                        VerdictGate::OBSERVED,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_ok() =>
            {
                Step::VerdictReady
            }
            Poll::Pending => Step::Pending,
        }
    }

    /// Returns the process-checked cancellation handle.
    #[must_use]
    pub fn cancel_handle(&self) -> Option<CancelHandle> {
        self.cancel.clone()
    }

    /// Lets evidence and recording proceed on the next poll.
    pub fn release(&mut self) {
        self.gate.release(VerdictGate::RELEASED);
    }

    pub(crate) fn cancelled(&self) -> bool {
        self.cancel.as_ref().is_some_and(ScanHandle::is_cancelled)
    }

    pub(crate) fn fail_evidence(&mut self, panic: Box<dyn Any + Send>) {
        self.gate.inner.lock().expect("verdict gate lock").panic = Some(panic);
        self.gate.release(VerdictGate::FAILED);
    }
}

#[derive(Default)]
pub(super) struct VerdictGate {
    state: AtomicU8,
    inner: Mutex<VerdictWaiter>,
}

#[derive(Default)]
struct VerdictWaiter {
    panic: Option<Box<dyn Any + Send>>,
    wake: Option<Waker>,
}

impl VerdictGate {
    const INITIAL: u8 = 0;
    const READY: u8 = 1;
    const OBSERVED: u8 = 2;
    const WAITING: u8 = 3;
    const RELEASED: u8 = 4;
    const FAILED: u8 = 5;

    fn release(&self, state: u8) {
        if self.state.swap(state, Ordering::Relaxed) == Self::WAITING {
            let wake = self.inner.lock().expect("verdict gate lock").wake.take();
            if let Some(wake) = wake {
                wake.wake();
            }
        }
    }

    pub(super) fn is_released(&self) -> bool {
        self.state.load(Ordering::Relaxed) == Self::RELEASED
    }

    pub(super) async fn wait(&self) {
        let _ = self.state.compare_exchange(
            Self::INITIAL,
            Self::READY,
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
        poll_fn(|cx| match self.state.load(Ordering::Relaxed) {
            Self::RELEASED => Poll::Ready(()),
            Self::FAILED => {
                let panic = self.inner.lock().expect("verdict gate lock").panic.take();
                std::panic::resume_unwind(panic.expect("driver reported an evidence panic"));
            }
            Self::OBSERVED | Self::WAITING => {
                let mut inner = self.inner.lock().expect("verdict gate lock");
                match &mut inner.wake {
                    Some(wake) => wake.clone_from(cx.waker()),
                    None => inner.wake = Some(cx.waker().clone()),
                }
                self.state.store(Self::WAITING, Ordering::Relaxed);
                Poll::Pending
            }
            _ => Poll::Pending,
        })
        .await;
    }
}
