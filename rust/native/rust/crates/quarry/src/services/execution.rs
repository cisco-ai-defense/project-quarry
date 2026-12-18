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

//! Physical model calls, from transport construction through flight settlement.

mod validation;
use super::cached_reply::{CachedReply, ReplyScope, RetainedReply, SharedCall, SharedPayload};
use super::call::{Call, CallKey};
use super::effect::{
    Alias, Answering, Application, Attempt, AttemptObserver, Reply, Transport, Turn,
};
use super::flight::Starter;
use super::telemetry::{ScanTrace, Wait, phase_name};
use super::value::Value;
use crate::foundation::cancel::Cancel;
use crate::foundation::deadlines::{Deadlines, Ended, Operation, PhaseDeadline, cleanup_at, first};
use crate::foundation::failure_type::FailureType;
use crate::foundation::fault::{FaultReason, StopKind};
use crate::foundation::pools::on_caller;
use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::task::Poll;
use std::thread::ThreadId;
use std::time::{Duration, Instant};
use validation::validated;

/// Submission facts survive release of the dispatch reservation. The retry observer
/// reads the final attempt count on drop, including on cancellation.
pub(crate) trait Flight: Send + Sync {
    fn id(&self) -> u64;
    fn submitted(&self) -> bool;
    fn attempt_count(&self) -> u64;
    fn shared_miss(&self);
}

/// A reservation stays alive until the flight is ready to wake its readers.
pub(crate) trait Dispatch {
    fn key(&self) -> CallKey;
    fn unsent(&self);
    fn shared_hit(&self, flight: u64);
}

/// Begins one attempt of `call` in `turn` (S-H-30): the transport's future, which fails with
/// `internal` when the transport panics while building or polling it, so a broken transport
/// ends its call once instead of being reissued without end. A transport that works in the
/// process also ends at `cancel`.
fn attempt(
    alias: &Alias,
    call: &Arc<Call>,
    _rule: &Arc<str>,
    cancel: &Cancel,
    deadline: Option<Instant>,
    turn: Turn,
) -> Answering {
    let name = Arc::clone(&call.service);
    let made = catch_unwind(AssertUnwindSafe(|| match alias.transport_for(call.op) {
        Transport::Provider(provider) if provider.in_process() => {
            provider.call_in_process(call, deadline, cancel, turn.attempts())
        }
        Transport::Provider(provider) => {
            provider.call_until(call, deadline, turn.with_route_settings(alias))
        }
    }));
    match made {
        Ok(future) => Box::pin(Unwinding {
            future: Some(future),
            name,
        }),
        Err(_) => Box::pin(std::future::ready(panicked(&name))),
    }
}

fn panicked(name: &str) -> Reply {
    Reply::model_failure("internal", name, "failed: its transport panicked", false)
}

fn tracked_attempt(
    alias: &Alias,
    call: &Call,
    deadline: Option<Instant>,
    turn: Turn,
    attempt: Attempt,
) -> Answering {
    let name = Arc::clone(&call.service);
    let Transport::Provider(provider) = alias.transport_for(call.op);
    match catch_unwind(AssertUnwindSafe(|| {
        provider.call_tracked(call, deadline, turn.with_route_settings(alias), attempt)
    })) {
        Ok(future) => Box::pin(Unwinding {
            future: Some(future),
            name,
        }),
        Err(_) => Box::pin(std::future::ready(panicked(&name))),
    }
}

pub(crate) struct Tracking {
    pub(crate) attempt: Attempt,
}

impl Tracking {
    pub(crate) fn new(
        alias: &Alias,
        call: &Call,
        cancel: &Cancel,
        operation: &Operation,
        shared: bool,
        application: Option<&Application>,
        rule: &Arc<str>,
    ) -> Option<Self> {
        match alias.transport_for(call.op) {
            Transport::Provider(provider) if provider.tracks_submission(call) => Some(Self {
                attempt: Attempt::new(
                    cancel.clone(),
                    operation.at,
                    operation.reader,
                    shared,
                    application,
                    rule,
                ),
            }),
            Transport::Provider(_) => None,
        }
    }

    fn record_submission(
        &self,
        mut reply: Reply,
        sending: &impl Dispatch,
        alias: &str,
        capped: bool,
    ) -> Reply {
        reply.unsent |= !self.attempt.attempt_submitted();
        if self.attempt.sent_at().is_none() {
            sending.unsent();
        }
        if reply.unsent {
            if capped
                && reply
                    .answer
                    .as_ref()
                    .is_err_and(|fault| fault.failure_type == FailureType::Timeout)
            {
                reply.past_deadline = true;
            }
            if matches!(&reply.answer, Ok(value) if !matches!(value, Value::Missing)) {
                reply = Reply {
                    unsent: true,
                    ..Reply::model_failure(
                        "internal",
                        alias,
                        "returned a value without submitting",
                        false,
                    )
                };
            }
        }
        reply
    }
}

impl Drop for Tracking {
    fn drop(&mut self) {
        self.attempt.finish();
    }
}

/// A transport's future whose panic is its call's `internal` failure.
struct Unwinding {
    future: Option<Answering>,
    name: Arc<str>,
}

impl Future for Unwinding {
    type Output = Reply;

    fn poll(mut self: Pin<&mut Self>, context: &mut std::task::Context<'_>) -> Poll<Reply> {
        let Some(future) = self.future.as_mut() else {
            return Poll::Ready(panicked(&self.name));
        };
        if let Ok(poll) = catch_unwind(AssertUnwindSafe(|| future.as_mut().poll(context))) {
            poll
        } else {
            self.future = None;
            Poll::Ready(panicked(&self.name))
        }
    }
}

pub(crate) struct SharedRequest {
    pub(crate) tier: crate::services::shared::Tier,
    pub(crate) key: CallKey,
    pub(crate) rejected: bool,
    pub(crate) pool: &'static rayon::ThreadPool,
    pub(crate) work: Arc<AtomicU64>,
}

impl SharedRequest {
    async fn read(
        &self,
        alias: &Alias,
        call: &Call,
        trace: Option<&Arc<ScanTrace>>,
        verdict: bool,
    ) -> Option<RetainedReply> {
        use crate::services::shared;
        use crate::services::shared::reply::StoredReply;
        if self.rejected {
            return None;
        }
        let shared_wait = trace.and_then(|trace| trace.wait(Wait::SharedCache));
        let result = self.tier.get(self.key).await;
        drop(shared_wait);
        if let Some(trace) = trace
            && result.as_ref().is_err_and(shared::TierError::timed_out)
        {
            trace.limit(
                FailureType::RuleTimeout,
                Some(FaultReason::SharedCacheTimeout),
                Some(&call.service),
                phase_name(verdict),
            );
        }
        let result = shared::get_frame(result);
        let reply = match result {
            Ok(Some(frame)) => {
                let (send, receive) = tokio::sync::oneshot::channel();
                let work = Arc::clone(&self.work);
                let operation = call.op;
                let (wire, schema) = match alias.transport_for(operation) {
                    Transport::Provider(provider) if operation == "complete" => (
                        provider.shared_completion_wire(),
                        provider.shared_completion_schema().cloned(),
                    ),
                    Transport::Provider(_) => (false, None),
                };

                let queued = trace.and_then(|trace| trace.wait(Wait::Pool));
                self.pool.spawn(move || {
                    drop(queued);
                    let began = crate::foundation::clock::work_cpu();
                    let reply = shared::decompressed::<StoredReply>(&frame)
                        .and_then(|stored| stored.thaw(operation, wire, schema));
                    work.fetch_add(
                        u64::try_from(
                            crate::foundation::clock::work_cpu()
                                .saturating_sub(began)
                                .as_nanos(),
                        )
                        .unwrap_or(u64::MAX),
                        Ordering::Relaxed,
                    );
                    let _ = send.send(reply);
                });
                let decoded = if let Ok(value) = receive.await {
                    value
                } else {
                    shared::report("read", &shared::TierError::Closed);
                    None
                };
                let answer = decoded.filter(|reply| {
                    !matches!(alias.transport_for(call.op), Transport::Provider(provider)
                        if provider.requires_shared_kept(call.op) && reply.kept.is_none())
                });
                let reply = answer
                    .map(|reply| validated(call, alias, reply))
                    .filter(|reply| reply.answer.is_ok() || reply.has_unreadable_chunks());
                if reply.is_none() {
                    shared::report("read", &shared::TierError::InvalidFrame);
                }
                reply?
            }
            Ok(None) => return None,
            Err(error) => {
                let now = Instant::now();
                return Some(RetainedReply::new(
                    Reply {
                        answer: Err(error.into_fault()),
                        ..Reply::unsent()
                    },
                    now,
                    now,
                ));
            }
        };
        let now = Instant::now();
        Some(RetainedReply::with_scope(
            CachedReply::new(reply, now, now),
            ReplyScope::Any,
            Some(Box::new(SharedCall::Hit(self.key))),
        ))
    }

    fn computed(self, alias: &Alias, call: &Call, reply: &Reply) -> Option<SharedCall> {
        if reply.refused()
            || reply.unsent
            || reply.classifier_heads.is_some()
            || (reply.answer.is_err() && !reply.has_unreadable_chunks())
        {
            return None;
        }
        let kept = match &reply.kept {
            Some(kept) if kept.cacheable => match alias.transport_for(call.op) {
                Transport::Provider(provider) => Some(provider.shared_kept(kept)?),
            },
            Some(_) => return None,
            None => None,
        };
        Some(SharedCall::Computed {
            key: self.key,
            spent: AtomicBool::new(false),
            pending: Mutex::new(Some(SharedPayload {
                kept,
                accepted: reply.answer.is_ok(),
            })),
        })
    }
}

pub(crate) fn shared_call(alias: &Alias, call: &Call) -> bool {
    if alias.revision.is_none()
        || call.keeps_message_head()
        || matches!(
            call.op,
            "encode" | "encode_ids" | crate::services::call::BYTE_BOUND_PROBE
        )
    {
        return false;
    }
    match alias.transport_for(call.op) {
        Transport::Provider(provider) => {
            !provider.scan_only()
                && provider.shared_cache_versioned()
                && !call.keeps_window_head()
                && (!provider.requests_token_head(call.op) || provider.shares_token_head())
        }
    }
}

/// Inputs that belong to a physical operation, independent of any reader's lifetime.
pub(crate) struct Execution {
    pub(crate) alias: Alias,
    pub(crate) call: Arc<Call>,
    pub(crate) rule: Arc<str>,
    pub(crate) operation: Operation,
    pub(crate) cleanup: Duration,
    pub(crate) cancel: Cancel,
    pub(crate) starter_scan: u64,
    pub(crate) caller_thread: Option<ThreadId>,
    pub(crate) attempts: AttemptObserver,
    pub(crate) trace: Option<Arc<ScanTrace>>,
    pub(crate) tracking: Option<Tracking>,
    pub(crate) shared: Option<SharedRequest>,
    pub(crate) flight: Arc<dyn Flight>,
}

/// Where the driver can start the first attempt.
#[derive(Clone, Copy)]
pub(crate) enum Placement<'a> {
    Local,
    Pool(&'static rayon::ThreadPool, &'a Arc<AtomicU64>),
    Provider,
}

impl Execution {
    fn first_attempt(&self, turn: Turn, placement: Placement<'_>) -> Answering {
        let Self {
            alias,
            call,
            rule,
            cancel,
            ..
        } = self;
        let deadline = self.operation.at;
        if let Some(tracked) = &self.tracking {
            tracked_attempt(alias, call, deadline, turn, tracked.attempt.clone())
        } else {
            match placement {
                Placement::Local => {
                    let (alias, call, rule, cancel) = (
                        alias.clone(),
                        Arc::clone(call),
                        Arc::clone(rule),
                        cancel.clone(),
                    );
                    Box::pin(
                        async move { attempt(&alias, &call, &rule, &cancel, deadline, turn).await },
                    )
                }
                Placement::Pool(pool, work) => self.on_pool(pool, work),
                Placement::Provider => attempt(alias, call, rule, cancel, deadline, turn),
            }
        }
    }

    /// The first attempt of `call`, work done in the process, run on the CPU pool, so neither
    /// the round nor the waiter that starts it holds its thread and the work stays within the
    /// pool's size (S-H-39). The work ends at `deadline` or at `cancel`, the call's own
    /// cancellation, which is set once its last waiter leaves (S-H-24), as a scan that is
    /// cancelled leaves it (S-H-33). Its time counts toward the scan's `cpu_ms` (S-G-52).
    fn on_pool(&self, pool: &'static rayon::ThreadPool, work: &Arc<AtomicU64>) -> Answering {
        let Self {
            alias,
            call,
            rule,
            cancel,
            attempts,
            ..
        } = self;
        let deadline = self.operation.at;
        let attempts = attempts.clone();
        let (sender, receiver) = tokio::sync::oneshot::channel();
        let name = Arc::clone(&call.service);
        let (alias, call, rule) = (alias.clone(), Arc::clone(call), Arc::clone(rule));
        let (cancel, work) = (cancel.clone(), Arc::clone(work));
        let queued = self.trace.as_ref().and_then(|trace| trace.wait(Wait::Pool));
        pool.spawn(move || {
            drop(queued);
            let began = crate::foundation::clock::work_cpu();
            let answering = attempt(
                &alias,
                &call,
                &rule,
                &cancel,
                deadline,
                Turn::default().with_attempts(attempts),
            );
            let spent = crate::foundation::clock::work_cpu().saturating_sub(began);
            work.fetch_add(
                u64::try_from(spent.as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            let _ = sender.send(answering);
        });
        Box::pin(async move {
            match receiver.await {
                Ok(answering) => answering.await,
                Err(_) => Reply::model_failure(
                    "internal",
                    &name,
                    "failed: its work ended without a reply",
                    false,
                ),
            }
        })
    }

    /// Build the first attempt synchronously for ordered starts and host staging.
    /// The returned future owns the flight, independent of the borrowed placement.
    /// Runs a call to its outcome for its waiters: attempts, each bounded by the call's operation
    /// deadline, retried with backoff while the failure is retryable and the next wait ends before
    /// the deadline (S-H-25). A cancelled call is abandoned; a reply nobody waits for any more is
    /// discarded (S-H-26). An attempt the operation deadline ends is the call's `timeout` for every
    /// waiter, including a provider call once its cancellation finishes (S-H-20, S-H-21).
    #[expect(
        clippy::too_many_lines,
        reason = "one flight owns lookup, retries and settlement"
    )]
    pub(crate) fn start<V: Clone + From<RetainedReply>, D: Dispatch>(
        self,
        starter: Starter<CallKey, V>,
        sending: D,
        turn: Turn,
        placement: Placement<'_>,
        admitted: Instant,
    ) -> impl Future<Output = ()> + use<V, D> {
        let turn_start = turn.begun();
        let first_attempt = self.first_attempt(turn, placement);
        async move {
            let Self {
                alias,
                call,
                rule,
                operation,
                cleanup,
                cancel,
                starter_scan,
                caller_thread,
                attempts,
                trace,
                mut tracking,
                shared,
                flight,
            } = self;
            let Operation {
                at: deadline,
                cut,
                verdict_phase,
                kind: deadline_kind,
                ..
            } = operation;
            let mut shared_late = false;
            if let Some(shared) = &shared {
                match first(
                    shared.read(&alias, &call, trace.as_ref(), verdict_phase),
                    cancel.cancelled(),
                    deadline,
                )
                .await
                {
                    Ended::Done(Some(settled)) => {
                        drop(first_attempt);
                        drop(tracking);
                        if settled.reply.unsent {
                            sending.unsent();
                        } else {
                            sending.shared_hit(flight.id());
                        }
                        drop(sending);
                        starter.complete(settled.into());
                        return;
                    }
                    Ended::Done(None) => {}
                    Ended::Late => shared_late = true,
                    Ended::Cancelled => return starter.abandon(),
                }
            }
            if shared_late || deadline.is_some_and(|at| Instant::now() >= at) {
                if let Some(trace) = trace.as_ref() {
                    trace.limit(
                        deadline_kind.failure_type(),
                        deadline_kind.reason(),
                        Some(&call.service),
                        if shared_late {
                            "shared_cache"
                        } else {
                            phase_name(verdict_phase)
                        },
                    );
                }
                drop(first_attempt);
                drop(tracking);
                sending.unsent();
                if starter.unwanted() {
                    drop(sending);
                    return starter.abandon();
                }
                let mut expired =
                    Reply::model_failure("timeout", &call.service, "timed out", false);
                expired.past_deadline = cut.is_some();
                let scope = if cut.is_some() {
                    ReplyScope::StarterDeadline
                } else if shared_late {
                    ReplyScope::Starter
                } else {
                    ReplyScope::Any
                };
                let finished = Instant::now();
                drop(sending);
                starter.complete(
                    RetainedReply::with_scope(
                        CachedReply {
                            starter: Some(starter_scan),
                            byte_bound_probe: call.op == crate::services::call::BYTE_BOUND_PROBE,
                            usage_missing: true,
                            ..CachedReply::new(expired, admitted, finished)
                        },
                        scope,
                        None,
                    )
                    .into(),
                );
                return;
            }
            if shared.is_some()
                && let Some(refusal) = rate_refusal(
                    &alias,
                    &call,
                    RateCheck::Shared(&operation),
                    starter_scan,
                    trace.as_ref(),
                    sending.key(),
                )
            {
                drop(first_attempt);
                drop(tracking);
                refusal.complete(starter, sending);
                return;
            }
            let mut starter_cut = false;
            let began = if shared.is_some() {
                flight.shared_miss();
                Instant::now()
            } else {
                admitted
            };
            let logical = trace
                .as_ref()
                .and_then(|trace| model_span(trace, sending.key(), &alias, &call, began));
            let name = &call.service;
            let byte_bound_probe = call.op == crate::services::call::BYTE_BOUND_PROBE;
            let mut next = Some(first_attempt);
            let observer = CallRetries {
                logical: logical.as_ref(),
                trace: trace.as_ref(),
                submitted: AtomicBool::new(false),
                flight: flight.as_ref(),
            };
            let await_one = |_: u32| {
                let answering = next.take().unwrap_or_else(|| {
                    let turn = Turn::default()
                        .with_retry()
                        .with_attempts(attempts.clone())
                        .with_wait_trace(trace.clone());
                    if let Some(tracked) = &mut tracking {
                        tracked.attempt = tracked.attempt.retry();
                        return tracked_attempt(
                            &alias,
                            &call,
                            deadline,
                            turn,
                            tracked.attempt.clone(),
                        );
                    }
                    attempt(&alias, &call, &rule, &cancel, deadline, turn)
                });
                let tracked = tracking.as_ref().map(|tracked| tracked.attempt.clone());
                let cancel = &cancel;
                let name = &call.service;
                let flight = flight.as_ref();
                async move {
                    let ended =
                        await_attempt(answering, tracked.as_ref(), cancel, deadline, cleanup).await;
                    classify_attempt(
                        ended,
                        name,
                        deadline,
                        caller_thread,
                        cancel,
                        flight,
                        byte_bound_probe,
                    )
                }
            };
            let outcome = quarry_retry::Retrier::run(
                alias.retry,
                deadline.map(Into::into),
                cancel.cancelled(),
                &observer,
                await_one,
            )
            .await;
            let deadline_name = match cut.map(|_| deadline_kind) {
                Some(StopKind::InspectionDeadline) => "inspection deadline",
                Some(StopKind::ExploreBudget) => "explanation deadline",
                _ => "rule_timeout",
            };
            let (reply, usage_missing) = match outcome {
                quarry_retry::Outcome::Done(reply) if reply.application_exit().is_some() => {
                    drop(sending);
                    starter.complete_for_readers(
                        RetainedReply::new(reply, began, Instant::now()).into(),
                    );
                    return;
                }
                quarry_retry::Outcome::Done(reply) => (reply, false),
                quarry_retry::Outcome::Cancelled => return starter.abandon(),
                quarry_retry::Outcome::Late(outcome, previous) => {
                    if starter.unwanted() {
                        return starter.abandon();
                    }
                    if let Some(trace) = &trace {
                        trace.limit(
                            deadline_kind.failure_type(),
                            deadline_kind.reason(),
                            Some(name),
                            phase_name(verdict_phase),
                        );
                    }
                    let rate_stopped_binding = outcome
                        .answer
                        .as_ref()
                        .is_err_and(|failure| failure.failure_type == FailureType::RuleTimeout);
                    starter_cut = cut.is_some()
                        && deadline.is_some_and(|at| tokio::time::Instant::now() >= at.into());
                    let mut expired = previous.map_or_else(
                        || Reply::model_failure("timeout", name, "timed out", false),
                        |stopped| stopped_reply(name, stopped, deadline_name),
                    );
                    expired.unsent = outcome.unsent;
                    expired.past_deadline = rate_stopped_binding || cut.is_some();
                    (expired, true)
                }
                quarry_retry::Outcome::Stopped(stopped) => {
                    starter_cut = cut
                        .zip(stopped.retry_at)
                        .is_some_and(|(cut, at)| cut.prevents_retry(at));
                    let deadline_stop = matches!(
                        stopped.reason,
                        quarry_retry::StopReason::Deadline
                            | quarry_retry::StopReason::HintPastDeadline
                    );
                    (stopped_reply(name, stopped, deadline_name), deadline_stop)
                }
            };
            let submitted_before_retry = observer.submitted.load(Ordering::Relaxed);
            drop(observer);
            if reply.unsent && tracking.is_none() && !submitted_before_retry {
                sending.unsent();
            }
            let reply = match &tracking {
                Some(tracked) => {
                    let cutoff = cut.is_some() && tracked.attempt.deadline_elapsed();
                    let reply = tracked.record_submission(reply, &sending, name, cutoff);
                    starter_cut |= cutoff && reply.unsent && reply.past_deadline;
                    reply
                }
                None => reply,
            };
            let scope = if starter_cut {
                ReplyScope::StarterDeadline
            } else if reply.past_deadline && verdict_phase {
                ReplyScope::VerdictDeadline
            } else {
                ReplyScope::Any
            };
            let finished = reply.host_finished.unwrap_or_else(Instant::now);
            let reply = validated(&call, &alias, reply);
            let submitted = tracking.as_ref().map_or_else(
                || submitted_before_retry || (!reply.unsent && flight.submitted()),
                |tracked| tracked.attempt.sent_at().is_some(),
            );
            if let Some(logical) = logical.as_ref() {
                let failure = reply
                    .answer
                    .as_ref()
                    .err()
                    .map(|fault| fault.failure_type.as_str())
                    .or_else(|| reply.refused().then_some("model_refused"));
                let reason = reply
                    .answer
                    .as_ref()
                    .err()
                    .and_then(|fault| fault.retry_reason)
                    .and_then(quarry_retry::StopReason::code);
                logical.outcome(reply.usage.clone(), failure, reason);
            }
            drop(logical);
            let shared = shared
                .and_then(|shared| shared.computed(&alias, &call, &reply))
                .map(Box::new);
            // A detached provider task must relinquish the dispatcher's reply table before waking
            // the scan that reads the reply.
            drop(sending);
            starter.complete(
                RetainedReply::with_scope(
                    CachedReply {
                        starter: Some(starter_scan),
                        byte_bound_probe,
                        usage_missing,
                        flight: submitted.then_some(flight.id()),
                        ..CachedReply::new(
                            reply,
                            // The logical call's submission, tracked separately from its attempt intervals.
                            tracking
                                .as_ref()
                                .and_then(|tracked| tracked.attempt.sent_at())
                                .or_else(|| turn_start.at())
                                .unwrap_or(began),
                            finished,
                        )
                    },
                    scope,
                    shared,
                )
                .into(),
            );
        }
    }
}

pub(crate) fn model_span(
    trace: &Arc<ScanTrace>,
    key: CallKey,
    alias: &Alias,
    call: &Call,
    began: Instant,
) -> Option<crate::services::telemetry::Calling> {
    let model = &alias.model;
    let (provider, generation, model) = match alias.transport_for(call.op) {
        Transport::Provider(provider) if provider.in_process() => return None,
        Transport::Provider(provider) => {
            let (name, generation) = provider.trace_provider();
            (
                name,
                generation,
                provider.trace_model(call.op).unwrap_or(model),
            )
        }
    };
    let operation = match call.op {
        "score" | "complete" => generation,
        "classify" | "classify_windows" => "classify",
        "spans" | "window_spans" => "spans",
        "input_tokens" | crate::services::call::COUNT_BUILT_REQUEST => "count_tokens",
        _ => return None,
    };
    trace.model(key, &call.service, model, operation, provider, began)
}

/// Translate one transport result into a driver decision. A completed batch already
/// owns its retries, and application exits take precedence over cancellation.
fn classify_attempt(
    ended: Ended<Reply>,
    name: &str,
    deadline: Option<Instant>,
    caller_thread: Option<ThreadId>,
    cancel: &Cancel,
    flight: &dyn Flight,
    byte_bound_probe: bool,
) -> quarry_retry::Attempt<Reply, (Reply, bool)> {
    let mut reply = match ended {
        Ended::Done(reply) => reply,
        Ended::Cancelled => return quarry_retry::Attempt::Cancelled,
        Ended::Late => {
            return quarry_retry::Attempt::Late(Reply::past_deadline(format!(
                "Inference model '{name}' timed out"
            )));
        }
    };
    if deadline.is_some_and(|at| {
        reply.host_finished.map_or_else(
            || on_caller(caller_thread) && Instant::now() >= at,
            |finished| finished >= at,
        )
    }) {
        return quarry_retry::Attempt::Late(Reply {
            unsent: reply.unsent,
            ..Reply::past_deadline(format!("Inference model '{name}' timed out"))
        });
    }
    if reply.application_exit().is_some() {
        return quarry_retry::Attempt::Done(reply);
    }
    if cancel.is_cancelled() {
        return quarry_retry::Attempt::Cancelled;
    }
    if reply.past_deadline {
        return quarry_retry::Attempt::Late(reply);
    }
    // A physical finder batch already ran its policy for all logical readers.
    if reply.finder_read().is_some() {
        return quarry_retry::Attempt::Done(reply);
    }
    let Err(fault) = &reply.answer else {
        return quarry_retry::Attempt::Done(reply);
    };
    let provider_class = fault.failure_type.retry_class();
    let retry = reply.take_native_retry();
    if retry.is_some_and(|retry| retry.budget_denied) {
        return quarry_retry::Attempt::BudgetExhausted(reply);
    }
    let class = if byte_bound_probe || (retry.is_none() && !reply.retryable) {
        quarry_retry::RetryClass::Terminal
    } else {
        provider_class
    };
    let submitted = !reply.unsent && flight.submitted();
    quarry_retry::Attempt::Failed(quarry_retry::AttemptFailure {
        error: (reply, submitted),
        class,
        replay_safe: retry.is_none_or(|retry| retry.replay_safe),
        suppressed: retry.is_some_and(|retry| retry.suppressed),
        hint: retry.and_then(|retry| retry.hint),
    })
}

/// Host and application attempts get a bounded window to acknowledge cancellation.
async fn await_attempt(
    mut answering: Answering,
    tracking: Option<&Attempt>,
    cancel: &Cancel,
    deadline: Option<Instant>,
    cleanup: Duration,
) -> Ended<Reply> {
    if tracking.is_none() {
        return first(answering, cancel.cancelled(), deadline).await;
    }
    let cancelled = async {
        if let Some(tracked) = tracking {
            tracked.cancelled().await;
        } else {
            cancel.cancelled().await;
        }
    };
    let ended = first(answering.as_mut(), cancelled, deadline).await;
    if !matches!(ended, Ended::Done(_)) {
        if let Some(tracked) = tracking {
            tracked.stop();
        } else {
            cancel.cancel();
        }
        let _ = tokio::time::timeout_at(cleanup_at(cleanup, deadline), answering).await;
    }
    ended
}

struct CallRetries<'a> {
    logical: Option<&'a crate::services::telemetry::Calling>,
    trace: Option<&'a Arc<ScanTrace>>,
    submitted: AtomicBool,
    flight: &'a dyn Flight,
}

impl Drop for CallRetries<'_> {
    fn drop(&mut self) {
        if let Some(logical) = self.logical {
            logical.attempt_count(self.flight.attempt_count());
        }
    }
}

impl quarry_retry::RetryObserver<(Reply, bool)> for CallRetries<'_> {
    type Waiting = Option<crate::services::telemetry::Waiting>;

    fn failed(&self, failure: &quarry_retry::AttemptFailure<(Reply, bool)>) {
        let (reply, submitted) = &failure.error;
        if *submitted {
            self.submitted.store(true, Ordering::Relaxed);
        }
        if let Some(logical) = self.logical
            && let Err(fault) = &reply.answer
        {
            logical.failed_attempt(fault.failure_type.as_str());
        }
    }

    fn waiting(&self) -> Self::Waiting {
        self.trace.and_then(|trace| trace.wait(Wait::Backoff))
    }
}

fn stopped_reply(
    name: &str,
    stopped: quarry_retry::Stopped<(Reply, bool)>,
    deadline_name: &str,
) -> Reply {
    let (mut reply, _) = stopped.error;
    let Err(fault) = &reply.answer else {
        return reply;
    };
    if let Some(mut cause) = crate::providers::error::retry_deadline_message(
        stopped.reason,
        stopped.failures,
        fault.failure_type.as_str(),
        reply.cause.as_deref(),
    ) {
        if fault.failure_type == FailureType::Connection {
            cause = format!("{cause} ({deadline_name})");
        }
        let unsent = reply.unsent;
        reply = Reply {
            unsent,
            ..Reply::model_failure("timeout", name, &cause, false)
        };
    }
    // A terminal reply can already carry the finder batch's retry outcome.
    if let Err(fault) = &mut reply.answer
        && let Some(reason) = fault.failure_type.retry_reason(stopped.reason)
    {
        fault.retry_reason = Some(reason);
    }
    reply
}

/// Direct verdict calls check before transport construction. Shared calls wait
/// for a cache miss and use the operation that was already started.
#[derive(Clone, Copy)]
pub(crate) enum RateCheck<'a> {
    Verdict(&'a Deadlines, Option<Instant>),
    Shared(&'a Operation),
}

pub(crate) struct RateRefusal(RetainedReply);

impl RateRefusal {
    /// Release the dispatch reservation before any joined reader can wake.
    pub(crate) fn complete<V: Clone + From<RetainedReply>>(
        self,
        starter: Starter<CallKey, V>,
        sending: impl Dispatch,
    ) -> V {
        let settled = V::from(self.0);
        sending.unsent();
        drop(sending);
        starter.complete_for_readers(settled.clone());
        settled
    }
}

/// Only skip the flight if its physical deadline rules out a ticket. The starter's
/// binding can stop sooner without cancelling a flight that another reader can use.
pub(crate) fn rate_refusal(
    alias: &Alias,
    call: &Call,
    check: RateCheck<'_>,
    scan: u64,
    trace: Option<&Arc<ScanTrace>>,
    key: CallKey,
) -> Option<RateRefusal> {
    if call.op != "score" {
        return None;
    }
    let (deadline, binding, verdict) = match check {
        RateCheck::Verdict(deadlines, reader) => (
            deadlines
                .operation(Instant::now(), PhaseDeadline::Verdict, false)
                .at?,
            reader?,
            true,
        ),
        RateCheck::Shared(operation) => (operation.at?, operation.reader?, operation.verdict_phase),
    };
    if binding > deadline {
        return None;
    }
    let Transport::Provider(provider) = alias.transport_for(call.op);
    if !provider.cannot_start_by(call, deadline) {
        return None;
    }
    let now = Instant::now();
    let mut reply = Reply::past_deadline(format!("Inference model '{}' timed out", call.service));
    reply.unsent = true;
    if let Some(span) = trace.and_then(|trace| model_span(trace, key, alias, call, now)) {
        span.outcome(
            crate::services::effect::ReportedUsage::Missing,
            Some("timeout"),
            None,
        );
    }
    Some(RateRefusal(RetainedReply::with_scope(
        CachedReply {
            starter: Some(scan),
            usage_missing: true,
            ..CachedReply::new(reply, now, now)
        },
        if verdict {
            ReplyScope::VerdictDeadline
        } else {
            ReplyScope::Any
        },
        None,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panicking_transport_fails_its_attempt_once() {
        struct Broken;
        impl crate::services::effect::Provider for Broken {
            fn call(&self, _: &Call) -> Answering {
                panic!("a broken transport")
            }
        }
        let alias = Alias::new("m", Transport::Provider(Arc::new(Broken)));
        let call = Arc::new(Call {
            service: Arc::from("pi"),
            op: "classify",
            input: crate::services::call::Payload::Null,
            args: Vec::new(),
            built: crate::providers::request::Built::default(),
        });
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime");
        let reply = runtime.block_on(attempt(
            &alias,
            &call,
            &Arc::from("R"),
            &Cancel::new(),
            None,
            Turn::default(),
        ));
        assert_eq!(
            reply.answer.unwrap_err().message.as_ref(),
            "Inference model 'pi' failed: its transport panicked"
        );
    }
}
