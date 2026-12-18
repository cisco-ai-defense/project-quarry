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

//! Optional scan traces and their elapsed-time observations.

use crate::foundation::failure_type::FailureType;
use crate::foundation::fault::{Fault, FaultReason};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use opentelemetry::propagation::{Extractor, TextMapPropagator};
use opentelemetry::trace::{Span as _, SpanKind, Status, TraceContextExt as _, Tracer as _};
use opentelemetry::{Context, KeyValue};
use opentelemetry_sdk::error::OTelSdkResult;
use opentelemetry_sdk::propagation::TraceContextPropagator;
use opentelemetry_sdk::trace::{SdkTracer, Span, SpanData, SpanProcessor};

use crate::services::call::CallKey;
use crate::services::effect::ReportedUsage;

struct Parent<'a> {
    traceparent: &'a str,
    tracestate: Option<&'a str>,
}

impl Extractor for Parent<'_> {
    fn get(&self, key: &str) -> Option<&str> {
        match key {
            "traceparent" => Some(self.traceparent),
            "tracestate" => self.tracestate,
            _ => None,
        }
    }

    fn keys(&self) -> Vec<&str> {
        vec!["traceparent", "tracestate"]
    }
}

fn parent_context(parent: Option<&str>, state: Option<&str>) -> Context {
    let Some(traceparent) = parent.filter(|value| {
        let bytes = value.as_bytes();
        bytes.len() <= 512
            && *value == value.trim()
            && (!bytes.starts_with(b"00")
                || (bytes.len() == 55
                    && bytes.iter().enumerate().all(|(i, &byte)| match i {
                        2 | 35 | 52 => byte == b'-',
                        _ => byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte),
                    })))
    }) else {
        return Context::new();
    };
    let carrier = Parent {
        traceparent,
        tracestate: state.filter(|value| value.len() <= 512),
    };
    TraceContextPropagator::new().extract_with_context(&Context::new(), &carrier)
}

pub(crate) const CHILDREN: usize = 8;
const EVENTS: usize = 16;

#[derive(Clone, Copy)]
pub(crate) enum Wait {
    Pool,
    Dispatch,
    RateLimit,
    SharedCache,
    InFlight,
    Backoff,
    Evidence,
    Model,
}

impl Wait {
    const ALL: [Self; 8] = [
        Self::Pool,
        Self::Dispatch,
        Self::RateLimit,
        Self::SharedCache,
        Self::InFlight,
        Self::Backoff,
        Self::Evidence,
        Self::Model,
    ];

    const fn attribute(self) -> &'static str {
        match self {
            Self::Pool => "quarry.pool_wait_ms",
            Self::Dispatch => "quarry.dispatch_wait_ms",
            Self::RateLimit => "quarry.rate_limit_wait_ms",
            Self::SharedCache => "quarry.shared_cache_wait_ms",
            Self::InFlight => "quarry.in_flight_wait_ms",
            Self::Backoff => "quarry.retry_backoff_ms",
            Self::Evidence => "quarry.evidence_wait_ms",
            Self::Model => "quarry.model_ms",
        }
    }
}

/// Which public boundary owns the scan span.
#[doc(hidden)]
#[derive(Clone, Default)]
pub enum Boundary {
    #[default]
    Engine,
    Binding(Option<Arc<ScanTrace>>),
}

/// Ends a scan at its public return boundary, including early exits.
#[doc(hidden)]
pub struct ScanSpan(Option<Arc<ScanTrace>>);

impl ScanSpan {
    pub(crate) fn off() -> Self {
        Self(None)
    }

    #[must_use]
    pub(crate) fn start_with(
        called: impl FnOnce() -> Instant,
        parent: Option<&str>,
        state: Option<&str>,
        handles: impl FnOnce() -> Option<(&'static SdkTracer, &'static dyn Delivery)>,
    ) -> Self {
        let called = called();
        let now = Instant::now();
        let called = called.min(now);
        let wall = SystemTime::now();
        let Some((tracer, delivery)) = handles() else {
            return Self::off();
        };
        let parent = parent_context(parent, state);
        let span = tracer
            .span_builder("quarry.scan")
            .with_kind(SpanKind::Internal)
            .with_start_time(wall - now.duration_since(called))
            .start_with_context(tracer, &parent);
        let context = parent.with_span(span);
        let sampled = context.span().span_context().is_sampled();
        Self(Some(Arc::new(ScanTrace {
            tracer,
            delivery,
            context,
            sampled,
            clock: (now, wall),
            called,
            data: Mutex::new(Observations::default()),
        })))
    }

    #[must_use]
    pub fn boundary(&self) -> Boundary {
        Boundary::Binding(self.0.clone())
    }

    #[must_use]
    pub fn trace(&self) -> Option<&Arc<ScanTrace>> {
        self.0.as_ref()
    }

    #[must_use]
    pub fn cpu(&self) -> Option<BoundaryCpu<'_>> {
        self.0.as_deref().and_then(ScanTrace::cpu)
    }

    /// Records a conversation rejected before the engine entered its scan.
    pub fn expired(&self) {
        if let Some(trace) = self.0.as_ref() {
            let reason = Some(FaultReason::CallerDeadline);
            trace.limit(FailureType::RuleTimeout, reason, None, "input");
            trace.fail_with_reason("rule_timeout", reason);
        }
    }

    pub fn fail(&self, code: &str) {
        if let Some(trace) = self.0.as_ref() {
            trace.fail(code);
        }
    }
}

impl Drop for ScanSpan {
    fn drop(&mut self) {
        if let Some(trace) = self.0.take() {
            trace.finish();
        }
    }
}

#[derive(Default)]
struct Observations {
    waits: [Vec<(Instant, Instant)>; Wait::ALL.len()],
    active_waits: BTreeMap<u64, (Wait, Instant)>,
    next_wait: u64,
    calls: Vec<ModelCall>,
    active_calls: BTreeMap<u64, ModelCall>,
    calls_seen: BTreeSet<(CallKey, String)>,
    next_call: u64,
    dropped_calls: u64,
    limits: Vec<Limit>,
    error_reason: Option<FaultReason>,
    rule_failures: Vec<RuleFailure>,
    cpu_ms: f64,
    boundary_cpu: Duration,
    queue_ms: f64,
    error: Option<&'static str>,
    finished: bool,
}

struct Limit {
    at: Instant,
    code: FailureType,
    reason: Option<FaultReason>,
    alias: Option<String>,
    phase: &'static str,
}

struct RuleFailure {
    at: Instant,
    name: String,
    code: &'static str,
    reason: Option<FaultReason>,
}

/// One scan's context shared by work on the caller, pool, and effects runtime.
#[doc(hidden)]
pub struct ScanTrace {
    tracer: &'static SdkTracer,
    delivery: &'static dyn Delivery,
    context: Context,
    sampled: bool,
    clock: (Instant, SystemTime),
    called: Instant,
    data: Mutex<Observations>,
}

impl std::fmt::Debug for ScanTrace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ScanTrace(..)")
    }
}

impl ScanTrace {
    pub(crate) fn sampled(&self) -> bool {
        self.sampled
    }

    fn observe<T>(&self, update: impl FnOnce(&mut Observations) -> T) -> Option<T> {
        if !self.sampled {
            return None;
        }
        let mut data = self
            .data
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (!data.finished).then(|| update(&mut data))
    }

    pub fn fail(&self, code: &str) {
        self.fail_with_reason(code, None);
    }

    pub(crate) fn fail_with_reason(&self, code: &str, reason: Option<FaultReason>) {
        self.observe(|data| {
            if data.error.is_none() {
                data.error = Some(failure_type(code));
                data.error_reason = reason;
            }
        });
    }

    pub(crate) fn timing(&self, cpu_ms: f64, queue_ms: f64) {
        self.observe(|data| {
            data.cpu_ms = cpu_ms;
            data.queue_ms = queue_ms;
        });
    }

    pub(crate) fn interval(&self, kind: Wait, start: Instant, end: Instant) {
        self.observe(|data| data.interval(kind, start, end));
    }

    pub(crate) fn wait(self: &Arc<Self>, kind: Wait) -> Option<Waiting> {
        let id = self.observe(|data| {
            let id = data.next_wait;
            data.next_wait += 1;
            data.active_waits.insert(id, (kind, Instant::now()));
            id
        })?;
        Some(Waiting {
            trace: Arc::clone(self),
            id,
        })
    }

    #[must_use]
    pub fn cpu(&self) -> Option<BoundaryCpu<'_>> {
        self.sampled.then(|| BoundaryCpu {
            trace: self,
            began: crate::foundation::clock::work_cpu(),
        })
    }

    pub fn boundary_cpu(&self, cpu: Duration) {
        self.observe(|data| data.boundary_cpu += cpu);
    }

    pub(crate) fn limit(
        &self,
        code: FailureType,
        reason: Option<FaultReason>,
        alias: Option<&str>,
        phase: &'static str,
    ) {
        self.observe(|data| {
            if data.limits.len() < EVENTS
                && !data.limits.iter().any(|limit| {
                    limit.code == code
                        && limit.reason == reason
                        && limit.alias.as_deref() == alias
                        && limit.phase == phase
                })
            {
                data.limits.push(Limit {
                    at: Instant::now(),
                    code,
                    reason,
                    alias: alias.map(|name| bounded(name, 64)),
                    phase,
                });
            }
        });
    }

    pub(crate) fn rule_failure(&self, name: &str, fault: &Fault) {
        self.observe(|data| {
            if data.rule_failures.len() < EVENTS {
                data.rule_failures.push(RuleFailure {
                    at: Instant::now(),
                    name: name.to_owned(),
                    code: failure_type(fault.failure_type.as_str()),
                    reason: fault.reason,
                });
            }
        });
    }

    pub(crate) fn model(
        self: &Arc<Self>,
        key: CallKey,
        alias: &str,
        model: &str,
        operation: &'static str,
        provider: &'static str,
        start: Instant,
    ) -> Option<Calling> {
        let id = self.observe(|data| {
            if !data.calls_seen.insert((key, alias.to_owned())) {
                return None;
            }
            let id = data.next_call;
            data.next_call += 1;
            data.active_calls.insert(
                id,
                ModelCall {
                    alias: bounded(alias, 64),
                    model: bounded(model, 128),
                    operation,
                    provider,
                    start,
                    end: start,
                    usage: ReportedUsage::Missing,
                    failure: None,
                    settled: false,
                    attempt_count: 0,
                    reason: None,
                    attempts: Vec::new(),
                },
            );
            Some(id)
        })??;
        Some(Calling {
            trace: Arc::clone(self),
            id,
        })
    }

    fn wall(&self, at: Instant) -> SystemTime {
        let (monotonic, wall) = self.clock;
        if at >= monotonic {
            wall + at.duration_since(monotonic)
        } else {
            wall - monotonic.duration_since(at)
        }
    }

    fn finish(&self) {
        if !self.sampled {
            self.context
                .span()
                .end_with_timestamp(self.wall(Instant::now()));
            return;
        }
        let (data, end) = {
            let mut data = self
                .data
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if data.finished {
                return;
            }
            let observed = std::mem::take(&mut *data);
            data.finished = true;
            (observed, Instant::now())
        };
        self.delivery.deliver(capture(|| self.end(data, end)));
    }

    fn end(&self, mut data: Observations, end: Instant) {
        for (_, (kind, began)) in std::mem::take(&mut data.active_waits) {
            data.interval(kind, began, end);
        }
        // A detached flight can outlive this scan. Its span ends with this scan's wait.
        for (_, mut call) in std::mem::take(&mut data.active_calls) {
            call.end = end;
            call.finish_unsettled(data.error);
            data.retain(call);
        }
        let span = self.context.span();
        span.set_attribute(KeyValue::new(
            "quarry.wall_ms",
            millis(end.duration_since(self.called)),
        ));
        span.set_attribute(KeyValue::new(
            "quarry.cpu_ms",
            data.cpu_ms + millis(data.boundary_cpu),
        ));
        span.set_attribute(KeyValue::new("quarry.queue_ms", data.queue_ms));
        for kind in Wait::ALL {
            let elapsed = data.waits[kind as usize]
                .iter()
                .map(|&(a, b)| b.min(end).saturating_duration_since(a.max(self.called)))
                .sum();
            span.set_attribute(KeyValue::new(kind.attribute(), millis(elapsed)));
        }
        if let Some(error) = data.error {
            span.set_status(Status::error(""));
            span.set_attribute(KeyValue::new("error.type", error));
            if let Some(reason) = data.error_reason {
                span.set_attribute(KeyValue::new("quarry.reason", reason.as_str()));
            }
        }
        span.set_attribute(KeyValue::new(
            "quarry.dropped_model_spans",
            signed(data.dropped_calls),
        ));
        for limit in data.limits {
            let mut fields = vec![
                KeyValue::new("error.type", limit.code.as_str()),
                KeyValue::new("quarry.phase", limit.phase),
            ];
            if let Some(reason) = limit.reason {
                fields.push(KeyValue::new("quarry.reason", reason.as_str()));
            }
            if let Some(alias) = limit.alias {
                fields.push(KeyValue::new("quarry.model.alias", alias));
            }
            span.add_event_with_timestamp("quarry.limit", self.wall(limit.at.min(end)), fields);
        }
        for failure in data.rule_failures {
            let mut fields = vec![
                KeyValue::new("error.type", failure.code),
                KeyValue::new("quarry.rule.name", failure.name),
            ];
            if let Some(reason) = failure.reason {
                fields.push(KeyValue::new("quarry.reason", reason.as_str()));
            }
            span.add_event_with_timestamp(
                "quarry.rule_failure",
                self.wall(failure.at.min(end)),
                fields,
            );
        }
        for call in data.calls {
            call.export(self, end);
        }
        span.end_with_timestamp(self.wall(end));
    }
}

fn bounded(value: &str, max: usize) -> String {
    value[..value.floor_char_boundary(max)].to_owned()
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn signed(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

#[doc(hidden)]
pub struct Waiting {
    trace: Arc<ScanTrace>,
    id: u64,
}

impl Drop for Waiting {
    fn drop(&mut self) {
        self.trace.observe(|data| {
            let (kind, start) = data.active_waits.remove(&self.id).expect("open wait");
            data.interval(kind, start, Instant::now());
        });
    }
}

#[doc(hidden)]
pub struct BoundaryCpu<'a> {
    trace: &'a ScanTrace,
    began: Duration,
}

impl Drop for BoundaryCpu<'_> {
    fn drop(&mut self) {
        self.trace
            .boundary_cpu(crate::foundation::clock::work_cpu().saturating_sub(self.began));
    }
}

struct ModelCall {
    alias: String,
    model: String,
    operation: &'static str,
    provider: &'static str,
    start: Instant,
    end: Instant,
    usage: ReportedUsage,
    failure: Option<&'static str>,
    settled: bool,
    attempt_count: u64,
    reason: Option<&'static str>,
    attempts: Vec<(Instant, &'static str)>,
}

impl ModelCall {
    fn finish_unsettled(&mut self, scan_error: Option<&'static str>) {
        if !self.settled {
            self.failure = Some(
                scan_error
                    .filter(|code| {
                        matches!(
                            *code,
                            "rule_timeout"
                                | "caller_deadline"
                                | "explanation_deadline"
                                | "shared_cache_timeout"
                        )
                    })
                    .unwrap_or("cancelled"),
            );
        }
    }

    fn rank(&self) -> (bool, Duration) {
        (
            self.failure.is_some() || !self.attempts.is_empty(),
            self.end.duration_since(self.start),
        )
    }

    fn export(self, trace: &ScanTrace, root_end: Instant) {
        let end = self.end.min(root_end);
        let name = format!("{} {}", self.operation, self.model);
        let [_, output, ..] = self.usage.counts().unwrap_or_default();
        let mut attrs = vec![
            KeyValue::new("gen_ai.operation.name", self.operation),
            KeyValue::new("gen_ai.provider.name", self.provider),
            KeyValue::new("gen_ai.request.model", self.model),
            KeyValue::new(
                "gen_ai.usage.output_tokens",
                signed(output.as_u64().unwrap_or(u64::MAX)),
            ),
            KeyValue::new("quarry.model.alias", self.alias),
            KeyValue::new("quarry.model.attempts", signed(self.attempt_count)),
        ];
        if let Some(input) = self.usage.input() {
            attrs.push(KeyValue::new(
                "gen_ai.usage.input_tokens",
                signed(input.as_u64().unwrap_or(u64::MAX)),
            ));
        }
        let mut span = trace
            .tracer
            .span_builder(name)
            .with_kind(SpanKind::Client)
            .with_start_time(trace.wall(self.start.clamp(trace.called, end)))
            .with_attributes(attrs)
            .start_with_context(trace.tracer, &trace.context);
        if let Some(failure) = self.failure {
            span.set_status(Status::error(""));
            span.set_attribute(KeyValue::new("error.type", failure));
        }
        if let Some(reason) = self.reason {
            span.set_attribute(KeyValue::new("quarry.error.reason", reason));
        }
        for (at, code) in self.attempts {
            span.add_event_with_timestamp(
                "quarry.attempt_failure",
                trace.wall(at.min(end)),
                vec![KeyValue::new("error.type", code)],
            );
        }
        span.end_with_timestamp(trace.wall(end));
    }
}

impl Observations {
    fn interval(&mut self, kind: Wait, start: Instant, end: Instant) {
        let intervals = &mut self.waits[kind as usize];
        let first = intervals.partition_point(|&(_, stop)| stop < start);
        let last = intervals.partition_point(|&(begin, _)| begin <= end);
        let start = intervals
            .get(first)
            .filter(|_| first < last)
            .map_or(start, |&(begin, _)| begin.min(start));
        let end = intervals
            .get(last.saturating_sub(1))
            .filter(|_| first < last)
            .map_or(end, |&(_, stop)| stop.max(end));
        intervals.splice(first..last, [(start, end)]);
    }

    fn retain(&mut self, call: ModelCall) {
        if self.calls.len() < CHILDREN {
            self.calls.push(call);
        } else {
            self.dropped_calls = self.dropped_calls.saturating_add(1);
            let weakest = self
                .calls
                .iter_mut()
                .min_by_key(|call| call.rank())
                .expect("full trace");
            if call.rank() > weakest.rank() {
                *weakest = call;
            }
        }
    }
}

pub(crate) struct Calling {
    trace: Arc<ScanTrace>,
    id: u64,
}

impl Calling {
    pub(crate) fn failed_attempt(&self, code: &str) {
        self.trace.observe(|data| {
            let call = data
                .active_calls
                .get_mut(&self.id)
                .expect("open model call");
            if call.attempts.len() < EVENTS {
                call.attempts.push((Instant::now(), failure_type(code)));
            }
        });
    }

    pub(crate) fn attempt_count(&self, count: u64) {
        self.trace.observe(|data| {
            let call = data
                .active_calls
                .get_mut(&self.id)
                .expect("open model call");
            call.attempt_count = count;
        });
    }

    pub(crate) fn outcome(
        &self,
        usage: ReportedUsage,
        failure: Option<&str>,
        reason: Option<&'static str>,
    ) {
        self.trace.observe(|data| {
            let call = data
                .active_calls
                .get_mut(&self.id)
                .expect("open model call");
            call.usage = usage;
            call.settled = true;
            call.failure = failure.map(failure_type);
            call.reason = reason;
        });
    }
}

impl Drop for Calling {
    fn drop(&mut self) {
        self.trace.observe(|data| {
            let mut call = data.active_calls.remove(&self.id).expect("open model call");
            call.end = Instant::now();
            call.finish_unsettled(data.error);
            data.retain(call);
        });
    }
}

fn failure_type(code: &str) -> &'static str {
    crate::foundation::failure_type::FailureType::from_code(code)
        .filter(|code| code.is_public())
        .map_or(
            "_OTHER",
            crate::foundation::failure_type::FailureType::as_str,
        )
}

/// Accepts span ends as one delivery, using the facade's capture and exporter.
pub(crate) trait Delivery: Send + Sync {
    fn deliver(&self, trace: Vec<SpanData>);
}

thread_local! {
    static ENDED: RefCell<Option<Vec<SpanData>>> = const { RefCell::new(None) };
}

// SpanProcessor runs synchronously when a span ends. End only this scan's spans
// inside the capture, then offer the whole trace to the exporter.
fn capture(end: impl FnOnce()) -> Vec<SpanData> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ENDED.with(|ended| ended.borrow_mut().take());
        }
    }

    ENDED.with(|ended| *ended.borrow_mut() = Some(Vec::with_capacity(CHILDREN + 1)));
    let _reset = Reset;
    end();
    ENDED.with(|ended| ended.borrow_mut().take().expect("span capture"))
}

#[derive(Debug)]
pub(crate) struct Capture;

impl SpanProcessor for Capture {
    fn on_start(&self, _: &mut Span, _: &Context) {}

    fn on_end(&self, span: SpanData) {
        if span.span_context.is_sampled() {
            let _ = ENDED.try_with(|ended| {
                if let Some(spans) = ended.borrow_mut().as_mut() {
                    spans.push(span);
                }
            });
        }
    }

    fn force_flush(&self) -> OTelSdkResult {
        Ok(())
    }

    fn shutdown_with_timeout(&self, _: Duration) -> OTelSdkResult {
        Ok(())
    }
}

pub(crate) fn phase_name(verdict: bool) -> &'static str {
    if verdict { "verdict" } else { "explanation" }
}
