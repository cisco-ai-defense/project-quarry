// Copyright 2026 Cisco Systems, Inc. and its affiliates
// SPDX-License-Identifier: Apache-2.0

//! Scan task drivers shared by the SDKs and the CLI.

use std::cell::Cell;
use std::future::{Future, poll_fn};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;
use std::thread::ThreadId;
use std::time::Instant;

use crate::engine::api::{self, Driver, Prepared, ScanEnvironment, ScanRequest, Step};
use crate::engine::{ScanError, ScanOptions, ScanReport};
use crate::services::direct::{DirectAnswer, DirectRequest};
use crate::services::json::Json;
use crate::services::root::{on_effects_thread, root};
use crate::services::telemetry::{Boundary, ScanSpan, ScanTrace};

/// A scheduled driver may defer evidence until its host releases the verdict.
pub type EvidenceGate = Pin<Box<dyn Future<Output = ()> + Send>>;

/// Inputs owned by the scheduled driver.
#[derive(Default)]
pub struct ScheduledScan<'a> {
    /// The thread eligible to poll initial work.
    pub caller: Option<ThreadId>,
    /// An optional external release gate for evidence.
    pub evidence: Option<EvidenceGate>,
    /// A typed direct read for a single prepared binding.
    pub direct: Option<&'a DirectRequest>,
}

fn environment<'a>(driver: Driver<'a>, trace: Option<&'a Arc<ScanTrace>>) -> ScanEnvironment<'a> {
    ScanEnvironment { driver, trace }
}

/// Runs the caller-thread scan task.
///
/// # Errors
///
/// Returns the same typed failures as [`scan_interruptible`].
pub fn scan(
    prepared: &Prepared,
    input: &Json,
    options: &ScanOptions,
) -> Result<ScanReport, ScanError> {
    scan_interruptible(prepared, input, options, None)
}

/// Runs the caller-thread scan task with a borrowed signal check.
///
/// # Errors
///
/// Returns typed startup, cancellation, fork, configuration, deadline and cache failures.
pub fn scan_interruptible(
    prepared: &Prepared,
    input: &Json,
    options: &ScanOptions,
    check_interrupt: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<ScanReport, ScanError> {
    let span = engine_span(options);
    let trace = binding_trace(options, span.as_ref());
    let run = || {
        api::run_caller(
            prepared,
            ScanRequest { input, options },
            environment(Driver::Caller { check_interrupt }, trace),
        )
    };
    let outcome = if on_effects_runtime() {
        // Release the effects worker while a nested scan waits for calls on that runtime.
        let ran = Cell::new(false);
        match catch_unwind(AssertUnwindSafe(|| {
            tokio::task::block_in_place(|| {
                ran.set(true);
                run()
            })
        })) {
            Ok(outcome) => outcome,
            // Tokio can reject blocking on a blocking thread inside another runtime.
            // The scan can wait there without occupying an effects worker.
            Err(_) if !ran.get() => run(),
            Err(panic) => resume_unwind(panic),
        }
    } else {
        run()
    };
    if let Some(trace) = trace {
        trace.outcome(outcome.as_ref());
    }
    outcome
}

fn engine_span(options: &ScanOptions) -> Option<ScanSpan> {
    matches!(options.trace_boundary, Boundary::Engine).then(|| {
        ScanSpan::start(
            || options.called.unwrap_or_else(Instant::now),
            options.traceparent.as_deref(),
            options.tracestate.as_deref(),
        )
    })
}

fn binding_trace<'a>(
    options: &'a ScanOptions,
    own: Option<&'a ScanSpan>,
) -> Option<&'a Arc<ScanTrace>> {
    match &options.trace_boundary {
        Boundary::Engine => own.and_then(ScanSpan::trace),
        Boundary::Binding(trace) => trace.as_ref(),
    }
}

fn on_effects_runtime() -> bool {
    on_effects_thread()
        && tokio::runtime::Handle::try_current().is_ok_and(|current| {
            root()
                .runtime()
                .is_ok_and(|runtime| runtime.handle().id() == current.id())
        })
}

/// Runs a scheduled task, yielding at its effect and evidence boundaries.
///
/// # Errors
///
/// Returns the same typed failures as [`scan_interruptible`].
pub async fn scan_scheduled(
    prepared: &Prepared,
    input: &Json,
    options: &ScanOptions,
    evidence: Option<EvidenceGate>,
    caller: Option<ThreadId>,
) -> Result<ScanReport, ScanError> {
    scan_scheduled_with_answer(
        prepared,
        input,
        options,
        ScheduledScan {
            caller,
            evidence,
            ..Default::default()
        },
    )
    .await
    .map(|(report, _)| report)
}

/// Runs a scheduled scan and keeps the typed reply of a direct binding.
///
/// # Errors
///
/// Returns the same typed failures as [`scan_interruptible`].
pub async fn scan_scheduled_with_answer(
    prepared: &Prepared,
    input: &Json,
    options: &ScanOptions,
    schedule: ScheduledScan<'_>,
) -> Result<(ScanReport, Option<DirectAnswer>), ScanError> {
    let span = engine_span(options);
    let trace = binding_trace(options, span.as_ref());
    let outcome = scheduled(prepared, input, options, schedule, trace).await;
    if let Some(trace) = trace {
        trace.outcome(outcome.as_ref().map(|(report, _)| report));
    }
    outcome
}

async fn scheduled(
    prepared: &Prepared,
    input: &Json,
    options: &ScanOptions,
    schedule: ScheduledScan<'_>,
    trace: Option<&Arc<ScanTrace>>,
) -> Result<(ScanReport, Option<DirectAnswer>), ScanError> {
    let ScheduledScan {
        caller,
        mut evidence,
        direct,
    } = schedule;
    let request = ScanRequest { input, options };
    let env = environment(
        Driver::Scheduled {
            caller,
            trace_evidence_wait: evidence.is_some(),
        },
        trace,
    );
    let mut task = match direct {
        Some(read) => api::direct(prepared, request, env, read),
        None => api::start(prepared, request, env),
    }?;
    if evidence.is_none() {
        task.release();
    }
    let mut at_verdict = false;
    poll_fn(|cx| {
        loop {
            match task.poll(cx) {
                Step::Done(outcome) => {
                    return Poll::Ready(outcome.map(|outcome| (outcome.report, outcome.answer)));
                }
                Step::VerdictReady => at_verdict = true,
                Step::Pending if !at_verdict => return Poll::Pending,
                Step::Pending => {}
            }
            if task.cancelled() {
                return Poll::Pending;
            }
            match catch_unwind(AssertUnwindSafe(|| {
                if let Some(gate) = &mut evidence
                    && gate.as_mut().poll(cx).is_pending()
                {
                    return Poll::Pending;
                }
                drop(evidence.take());
                Poll::Ready(())
            })) {
                Ok(Poll::Pending) => return Poll::Pending,
                Ok(Poll::Ready(())) => task.release(),
                Err(panic) => {
                    let _ = catch_unwind(AssertUnwindSafe(|| drop(evidence.take())));
                    task.fail_evidence(panic);
                }
            }
            at_verdict = false;
        }
    })
    .await
}

/// A scan's scheduling resources in the current process generation.
#[derive(Clone, Copy)]
pub struct Workers {
    scheduler: &'static tokio::runtime::Runtime,
    adapters: Option<&'static crate::services::root::AdapterWorkers>,
}

impl Workers {
    /// Schedule a scan after its host has registered cancellation.
    pub fn spawn<F: Future + Send + 'static>(self, work: F)
    where
        F::Output: Send + 'static,
    {
        self.scheduler.spawn(work);
    }

    /// Submit the input conversion to the dedicated blocking workers.
    ///
    /// # Errors
    ///
    /// Returns the worker failure or an error when no input adapter was planned.
    pub fn adapt(self, work: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
        self.adapters
            .ok_or_else(|| std::io::Error::other("no input adapter planned"))?
            .submit(work)
    }
}

/// Start the scheduled scan workers, including the input pool only when required.
///
/// # Errors
///
/// Returns the startup failure recorded for this process generation.
pub fn workers(adapt: bool) -> Result<Workers, &'static str> {
    let runtime = root();
    let scheduler = runtime.drivers()?;
    let adapters = adapt.then(|| runtime.adapters()).transpose()?;
    Ok(Workers {
        scheduler,
        adapters,
    })
}

/// Poll the first step on the caller thread in the effects runtime.
///
/// # Errors
///
/// Returns the current process generation's startup error.
pub fn poll_once<F: Future>(work: Pin<&mut F>) -> Result<Poll<F::Output>, &'static str> {
    let _entered = root().runtime()?.enter();
    Ok(work.poll(&mut std::task::Context::from_waker(std::task::Waker::noop())))
}
