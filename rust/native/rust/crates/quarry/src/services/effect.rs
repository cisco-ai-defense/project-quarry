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

//! Providers answer model calls under the engine-wide schedule (S-B-13).

use crate::foundation::failure_type::FailureType;
use crate::foundation::fault::FaultReason;
use std::any::Any;
use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use tokio::sync::Notify;
use tokio::sync::futures::OwnedNotified;

use super::call::Call;
use crate::foundation::cancel::Cancel;
use crate::foundation::fault::Fault;
use crate::services::value::Value;
use crate::tokens::Encoding;

pub use super::accounting::{
    AttemptUsage, InspectionUsage, ResponseAttribution, ResponseHeaders, UsageGroups,
};
pub use super::usage::{ReportedUsage, UsageCount};

/// The tokens a provider reported for one request (S-G-48).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    /// `input_tokens`.
    pub input_tokens: u64,
    /// `output_tokens`.
    pub output_tokens: u64,
    /// `provider_cache_read_input_tokens`.
    pub provider_cache_read_input_tokens: u64,
    /// `provider_cache_write_input_tokens`.
    pub provider_cache_write_input_tokens: u64,
}

impl Usage {
    /// The usage, or why a reply that reported it is `invalid_output` (S-E-26): provider-cache
    /// reads and writes above the input count. Every transport, an application adapter's
    /// included, reads its reply's usage through this check.
    ///
    /// # Errors
    ///
    /// The cause, for provider-cache counts whose sum exceeds the input count.
    pub fn checked(self) -> Result<Self, &'static str> {
        let cached = u128::from(self.provider_cache_read_input_tokens)
            + u128::from(self.provider_cache_write_input_tokens);
        if cached > u128::from(self.input_tokens) {
            return Err("reported provider-cache token counts above its input token count");
        }
        Ok(self)
    }
}

/// What a transport keeps of a reply beside its value, for the readers that read it after
/// the cache: an application adapter's classification as the adapter returned it, which each
/// spans read decodes with its own settings (S-E-9, S-E-62).
#[derive(Clone)]
pub struct Kept {
    /// What it keeps.
    pub value: Arc<Box<dyn std::any::Any + Send + Sync>>,
    /// Heap storage owned by the boxed value. Tier 1 also charges the Arc and box allocations.
    pub bytes: u64,
    /// Whether Tier 1 may retain this payload. Incomplete finder replies and opaque host
    /// objects that cannot be detached and sized stay scan-local.
    pub cacheable: bool,
}

impl Kept {
    /// The serialized classification when a shared cache supplied this reply.
    #[must_use]
    pub fn shared_classification(&self) -> Option<&str> {
        self.value
            .downcast_ref::<crate::services::shared::SharedKept>()
            .map(|raw| raw.0.as_str())
    }

    pub(crate) fn retained_bytes(&self) -> u64 {
        crate::foundation::arc_bytes(self.value.as_ref())
            .saturating_add(size_of_val(self.value.as_ref().as_ref()) as u64)
            .saturating_add(self.bytes)
    }
}

/// Missing pieces from one host finder batch (S-H-13, S-G-51).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PartialRead {
    /// Pieces the host considered, including the missing ones.
    pub pieces: u64,
    /// Missing pieces by failure type.
    pub missing: BTreeMap<String, u64>,
}

/// Scan-local evidence associated with a host finder reply.
#[derive(Debug)]
pub struct FinderRead {
    /// The scan-local identifier for the physical reply.
    pub batch: u64,
    /// Counts for a partial reply, if any.
    pub partial: Option<PartialRead>,
    /// Another logical reader sent the physical call.
    pub shared: bool,
    /// A partial or rejected batch cannot be shared across scans.
    pub scan_only: bool,
}

impl std::fmt::Debug for Kept {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("Kept(..)")
    }
}

/// How a transport represents the value of a reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplyFormat {
    /// A value ready for the operation's reader.
    Value,
    /// Whole classifier chunks, even when a spans read started the call.
    ClassifierChunks,
}

/// What the model wrote beside its score, independent of the numeric operand and calibration.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VerdictNote {
    /// The reason after the written verdict, or from its configured JSON field.
    pub reason: Option<Arc<str>>,
    /// The finite confidence from a configured JSON field.
    pub confidence: Option<f64>,
}

impl VerdictNote {
    /// The public fields of an evidence entry that asks for a reason.
    pub(crate) fn project(&self, entry: &mut serde_json::Map<String, serde_json::Value>) {
        entry.insert("reason".into(), serde_json::json!(self.reason.as_deref()));
        if let Some(confidence) = self.confidence {
            entry.insert("confidence".into(), serde_json::json!(confidence));
        }
    }
}

/// The application values of a classifier reply whose numeric conversion runs host code.
pub trait ClassifierHeads: std::fmt::Debug + Send + Sync {
    /// Whether the selected head needs the application's numeric conversion.
    fn contains(&self, index: usize) -> bool;

    /// Read one scalar head, or the column of that head across a token-window batch.
    ///
    /// # Errors
    /// The head is missing or its validation or conversion failed.
    fn read(&self, alias: &str, index: usize, windows: bool) -> Result<Value, Fault>;
}

/// What a transport answers to one attempt of a call.
#[derive(Clone, Debug)]
pub struct Reply {
    /// The value its reader read (a number, a text, a refused value), or the typed failure.
    pub answer: Result<Value, Fault>,
    /// The tokens the provider reported.
    pub usage: ReportedUsage,
    /// Whether the failure is one Quarry retries inside the shared call (S-H-25): `connection`,
    /// `provider_unavailable`, `rate_limit` or `timeout` from a provider, or an `LLMError` of
    /// such a code from the host (S-H-31).
    pub retryable: bool,
    /// Whether the attempt could not start before the call's deadline (S-E-29): the engine
    /// ends the call with that deadline's stop, as for an attempt the deadline ended.
    pub past_deadline: bool,
    /// The alias-independent cause of a model failure (S-E-25).
    pub cause: Option<Arc<str>>,
    /// What its transport kept of it for its spans reads ([`Provider::decode_spans`]).
    pub kept: Option<Kept>,
    /// The reply's transport format.
    pub format: ReplyFormat,
    /// Optional detached score metadata, kept with the reply in Tier 1.
    pub note: Option<Arc<VerdictNote>>,
    /// Detached application completion, read against each scan's bound before schema decoding.
    pub completion: Option<Arc<crate::providers::read::ApplicationCompletion>>,
    /// Classifier values that still need a host conversion after selecting a head.
    pub classifier_heads: Option<Arc<dyn ClassifierHeads>>,
    /// When the host handed its answer back, before the round resumed.
    #[doc(hidden)]
    pub host_finished: Option<Instant>,
    /// Whether this attempt sent no request ([`Reply::unsent`]). Earlier attempts may still
    /// have submitted the call (S-G-48, S-G-50).
    pub unsent: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct NativeRetry {
    pub(crate) replay_safe: bool,
    pub(crate) suppressed: bool,
    pub(crate) hint: Option<Duration>,
    pub(crate) budget_denied: bool,
}

pub use super::window_rows::WindowTokenRows;

type WindowTokenHead = Result<Vec<WindowTokenRows>, &'static str>;

/// An application exit delivered only to this flight's existing readers.
#[doc(hidden)]
pub trait ApplicationExit: Send + Sync {
    /// Records this exception on the application scan that read it.
    fn deliver(&self, scan: &Application);
}

impl Reply {
    /// Carries an adapter exit through transport teardown without making it cacheable.
    #[doc(hidden)]
    pub fn adapter_exit(exit: Arc<dyn ApplicationExit>) -> Self {
        Self {
            kept: Some(Kept {
                value: Arc::new(Box::new(exit)),
                bytes: 0,
                cacheable: false,
            }),
            ..Self::failure("adapter_exit", "its adapter interrupted the scan", false)
        }
    }

    pub(crate) fn application_exit(&self) -> Option<&Arc<dyn ApplicationExit>> {
        let fault = self.answer.as_ref().err()?;
        if fault.failure_type != FailureType::AdapterExit {
            return None;
        }
        self.kept.as_ref()?.value.downcast_ref()
    }

    /// Retain the validated IDs from an `encode_ids` reply.
    pub fn keep_host_token_ids(&mut self, ids: Vec<u32>) {
        self.kept = Some(Kept {
            value: Arc::new(Box::new(Arc::new(ids))),
            bytes: 0,
            cacheable: true,
        });
    }

    /// Keep a request-backed token head beside its scalar window classification. An
    /// unreadable token head fails only a spans reader of the reply.
    pub fn keep_window_token_head(&mut self, head: Result<Vec<WindowTokenRows>, &'static str>) {
        let bytes = head.as_ref().map_or(0, |rows| {
            rows.capacity()
                .saturating_mul(std::mem::size_of::<WindowTokenRows>())
                .saturating_add(rows.iter().map(WindowTokenRows::allocated_bytes).sum())
        });
        self.kept = Some(Kept {
            bytes: bytes as u64,
            cacheable: head.is_ok(),
            value: Arc::new(Box::new(head)),
        });
    }

    pub(crate) fn window_token_head(&self) -> Option<&WindowTokenHead> {
        self.kept.as_ref()?.value.downcast_ref()
    }

    /// The host finder evidence, when this reply came from a finder.
    #[must_use]
    pub fn finder_read(&self) -> Option<&FinderRead> {
        self.kept.as_ref()?.value.downcast_ref()
    }

    /// Retain the finder evidence and mark whether Tier 1 may admit the reply.
    pub fn keep_finder_read(&mut self, mut read: FinderRead) {
        read.scan_only |= read.partial.is_some();
        let cacheable = !read.scan_only;
        self.kept = Some(Kept {
            value: Arc::new(Box::new(read)),
            bytes: 0,
            cacheable,
        });
    }

    /// A value.
    #[must_use]
    pub fn value(value: Value, usage: impl Into<ReportedUsage>) -> Reply {
        Reply {
            answer: Ok(value),
            usage: usage.into(),
            retryable: false,
            past_deadline: false,
            kept: None,
            format: ReplyFormat::Value,
            note: None,
            completion: None,
            classifier_heads: None,
            host_finished: None,
            unsent: false,
            cause: None,
        }
    }

    /// A native tokenizer reply with validated IDs and offsets, shared by the call's readers.
    #[must_use]
    pub fn encoding(encoding: Encoding, usage: impl Into<ReportedUsage>) -> Reply {
        let mut reply = Self::value(Value::Null, usage);
        reply.kept = Some(Kept {
            value: Arc::new(Box::new(Arc::new(encoding))),
            bytes: 0,
            cacheable: true,
        });
        reply
    }

    /// All classifier probability chunks, checked at settlement and read by each alias.
    #[must_use]
    pub fn classification(chunks: &[Vec<f64>], usage: impl Into<ReportedUsage>) -> Reply {
        Reply {
            format: ReplyFormat::ClassifierChunks,
            ..Self::value(crate::providers::read::chunks_value(chunks), usage)
        }
    }

    /// Attach the metadata of a successful score, when its reply supplied any.
    #[must_use]
    pub fn with_note(mut self, mut note: VerdictNote) -> Self {
        if let Some(reason) = &mut note.reason {
            *reason = crate::pattern::redact::redact(reason).into();
        }
        if note.reason.is_some() || note.confidence.is_some() {
            self.note = Some(Arc::new(note));
        }
        self
    }

    /// The reply of a call whose input reads nothing, so no request is sent for it: it has no
    /// value (S-E-3), as an input of no message has.
    #[must_use]
    pub fn unsent() -> Reply {
        Reply {
            unsent: true,
            ..Reply::value(Value::Missing, ReportedUsage::Missing)
        }
    }

    /// Whether the attempt completed as a value without sending a request.
    pub(crate) fn is_unsent_value(&self) -> bool {
        self.unsent && self.answer.is_ok()
    }

    /// A failure of `failure_type`; retried when the type is a retryable model-call code
    /// and `retryable` is set.
    #[must_use]
    pub fn failure(failure_type: &str, message: impl Into<Arc<str>>, retryable: bool) -> Reply {
        Self::with_fault(
            Fault::error(FailureType::registered(failure_type), message),
            retryable,
        )
    }

    pub(crate) fn with_fault(fault: Fault, retryable: bool) -> Reply {
        Reply {
            answer: Err(fault),
            usage: ReportedUsage::Missing,
            retryable,
            past_deadline: false,
            kept: None,
            format: ReplyFormat::Value,
            note: None,
            completion: None,
            classifier_heads: None,
            host_finished: None,
            unsent: false,
            cause: None,
        }
    }

    // Carry evidence only on a failed transport reply. The flight takes it before settlement.
    pub(crate) fn with_native_retry(mut self, retry: NativeRetry) -> Self {
        self.kept = Some(Kept {
            value: Arc::new(Box::new(retry)),
            bytes: std::mem::size_of::<NativeRetry>() as u64,
            cacheable: false,
        });
        self
    }

    pub(crate) fn take_native_retry(&mut self) -> Option<NativeRetry> {
        let retry = *self.kept.as_ref()?.value.downcast_ref::<NativeRetry>()?;
        self.kept = None;
        Some(retry)
    }

    /// Add an upstream retry hint to a fake provider's failure.
    #[cfg(feature = "fakes")]
    #[must_use]
    pub fn with_retry_hint(self, hint: Duration) -> Self {
        self.with_native_retry(NativeRetry {
            replay_safe: true,
            suppressed: false,
            hint: Some(hint),
            budget_denied: false,
        })
    }

    /// A model failure, preserving its cause for each reader of a shared reply.
    #[must_use]
    pub fn model_failure(failure_type: &str, alias: &str, cause: &str, retryable: bool) -> Reply {
        Reply {
            cause: Some(Arc::from(cause)),
            ..Self::failure(
                failure_type,
                format!("Inference model '{alias}' {cause}"),
                retryable,
            )
        }
    }

    /// Project a shared model failure onto the alias that reads it.
    ///
    /// # Errors
    /// The reply's typed failure under the reading alias.
    pub fn for_alias(&self, alias: &str) -> Result<Value, Fault> {
        self.answer.clone().map_err(|mut fault| {
            if let Some(cause) = &self.cause {
                fault.message = Arc::from(format!("Inference model '{alias}' {cause}"));
            }
            fault
        })
    }

    /// An answer eligible for retention after any required reading checks.
    pub(crate) fn cache_answer(&self) -> Option<&Value> {
        if self.classifier_heads.is_some() {
            return None;
        }
        match &self.completion {
            Some(completion) => completion.cached(),
            None => self.answer.as_ref().ok(),
        }
    }

    /// A completed application classification whose score reader failed but whose separate
    /// spans decoder can still accept the raw response (S-E-62).
    pub(crate) fn has_unreadable_chunks(&self) -> bool {
        self.format == ReplyFormat::ClassifierChunks
            && self.kept.as_ref().is_some_and(|kept| kept.cacheable)
            && self.answer.is_err()
    }

    pub(crate) fn fits_completion(&self, limit: Option<u64>) -> bool {
        self.completion
            .as_ref()
            .is_none_or(|reply| reply.fits(limit))
    }

    pub(crate) fn read_completion(
        &self,
        alias: &str,
        limit: Option<u64>,
    ) -> Option<(Reply, Option<Instant>)> {
        let completion = self.completion.as_ref()?;
        if let Some(limit) = limit.filter(|&limit| !completion.fits(Some(limit))) {
            let fault = Fault::error(
                FailureType::InvalidOutput,
                format!(
                    "Inference model '{alias}' returned a completion over max_total_bytes {limit}"
                ),
            )
            .with_reason(FaultReason::MaxTotalSize);
            let mut failed = Self::with_fault(fault, false);
            failed.usage = self.usage.clone();
            return Some((failed, None));
        }
        let (read, finished) = completion.value();
        let reply = match read {
            Ok(read) => Self::value(read.clone(), self.usage.clone()),
            Err(cause) => {
                let mut failed = Self::model_failure("invalid_output", alias, cause, false);
                failed.usage = self.usage.clone();
                failed
            }
        };
        Some((reply, Some(*finished)))
    }

    /// An attempt that cannot start before the call's deadline, such as one whose rate-limit
    /// ticket frees only after it (S-E-29).
    #[must_use]
    pub fn past_deadline(message: impl Into<Arc<str>>) -> Reply {
        Reply {
            past_deadline: true,
            ..Reply::failure("timeout", message, false)
        }
    }

    /// A rate ticket was ruled out by the starter's binding deadline.
    #[must_use]
    pub fn binding_deadline(message: impl Into<Arc<str>>) -> Reply {
        Reply {
            past_deadline: true,
            unsent: true,
            ..Self::with_fault(
                Fault::stop(crate::foundation::fault::StopKind::RuleTimeout, message),
                false,
            )
        }
    }

    /// Whether this is a refusal (S-H-11).
    #[must_use]
    pub fn refused(&self) -> bool {
        matches!(self.cache_answer(), Some(Value::Refused(_)))
            || matches!(&self.answer, Err(fault) if fault.failure_type == FailureType::ModelRefused)
    }
}

/// A transport's answer in progress.
pub type Answering = Pin<Box<dyn Future<Output = Reply> + Send>>;

/// Scan-local state an application transport uses to schedule its callbacks.
#[derive(Clone)]
pub struct Application {
    /// The binding's context, kept out of cache keys and values.
    pub context: Arc<dyn Any + Send + Sync>,
    /// The adapter runs on the scan caller's loop.
    pub caller_loop: bool,
}

/// The scan and rule on whose behalf an application transport calls Python.
#[derive(Clone, Copy)]
pub struct ApplicationCall<'a> {
    /// The application scan's scheduling state.
    pub scan: &'a Application,
    /// The rule making or decoding the call.
    pub rule: &'a str,
}

/// Submission and cancellation of a provider call that acknowledges transport cleanup.
#[derive(Clone)]
pub struct Attempt {
    state: Arc<AttemptState>,
    application: Option<(Application, Arc<str>)>,
    retry_submitted: Option<Arc<AtomicBool>>,
}

struct AttemptState {
    submitted: OnceLock<Option<Instant>>,
    finished: AtomicBool,
    changed: Notify,
    left: Cancel,
    stop: Cancel,
    deadline: Option<Instant>,
    binding_deadline: Option<Instant>,
    shared_reply: bool,
}

impl Attempt {
    pub(crate) fn new(
        left: Cancel,
        deadline: Option<Instant>,
        binding_deadline: Option<Instant>,
        shared_reply: bool,
        application: Option<&Application>,
        rule: &Arc<str>,
    ) -> Self {
        Self {
            state: Arc::new(AttemptState {
                submitted: OnceLock::new(),
                finished: AtomicBool::new(false),
                changed: Notify::new(),
                left,
                stop: Cancel::new(),
                deadline,
                binding_deadline,
                shared_reply,
            }),
            application: application.map(|scan| (scan.clone(), Arc::clone(rule))),
            retry_submitted: None,
        }
    }

    /// Scheduling state and rule for the current application adapter.
    #[must_use]
    pub fn application(&self) -> Option<ApplicationCall<'_>> {
        self.application
            .as_ref()
            .map(|(scan, rule)| ApplicationCall { scan, rule })
    }

    /// The starter's binding deadline, independent of the shared operation's timeout.
    #[must_use]
    pub fn binding_deadline(&self) -> Option<Instant> {
        self.state.binding_deadline
    }

    /// An owning loop closed, or an adapter interrupted its scan. Other readers can start
    /// another attempt after this one ends.
    pub fn abandon(&self) {
        self.state.left.cancel();
        self.stop();
    }

    /// Keeps submission and stop state without holding the Python scan's context.
    #[must_use]
    pub fn for_reply(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
            application: None,
            retry_submitted: self.retry_submitted.clone(),
        }
    }

    /// Whether the scan may publish the detached application completion to its shared store.
    #[must_use]
    pub fn keeps_shared_reply(&self) -> bool {
        self.state.shared_reply
    }

    pub(crate) fn retry(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
            application: self.application.clone(),
            retry_submitted: Some(Arc::new(AtomicBool::new(false))),
        }
    }

    /// Records actual transport invocation. False when the effective deadline or a hard stop
    /// has revoked the admission, or the last reader left before a retry could start.
    #[must_use]
    pub fn submitted(&self) -> bool {
        let now = Instant::now();
        if self.state.deadline.is_some_and(|deadline| deadline <= now)
            || self.state.stop.is_cancelled()
            || (self.retry_submitted.is_some() && self.state.left.is_cancelled())
        {
            return false;
        }
        if self.state.submitted.set(Some(now)).is_ok() {
            self.state.changed.notify_waiters();
        }
        let submitted = self.sent_at().is_some();
        if submitted && let Some(retry) = &self.retry_submitted {
            retry.store(true, Ordering::Release);
        }
        submitted
    }

    pub(crate) fn attempt_submitted(&self) -> bool {
        self.retry_submitted.as_ref().map_or_else(
            || self.sent_at().is_some(),
            |retry| retry.load(Ordering::Acquire),
        )
    }

    pub(crate) fn sent_at(&self) -> Option<Instant> {
        self.state.submitted.get().copied().flatten()
    }

    pub(crate) fn deadline_elapsed(&self) -> bool {
        self.state.deadline.is_some_and(|at| at <= Instant::now())
    }

    pub(crate) fn finish(&self) {
        self.state.finished.store(true, Ordering::Release);
        self.state.changed.notify_waiters();
    }

    pub(crate) fn stop(&self) {
        let _ = self.state.submitted.set(None);
        self.state.stop.cancel();
    }

    pub(crate) async fn wait_for_submission(&self) {
        loop {
            let changed = self.state.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.sent_at().is_some() || self.state.finished.load(Ordering::Acquire) {
                return;
            }
            changed.await;
        }
    }

    /// Waits for a hard stop, which can end an attempt before it is submitted.
    pub async fn stopped(&self) {
        self.state.stop.cancelled().await;
    }

    /// Waits until cancellation applies. The first attempt keeps its admission through
    /// submission when its last reader leaves. A deadline can still stop it before then.
    pub async fn cancelled(&self) {
        let after_submission = async {
            if self.retry_submitted.is_none() {
                self.wait_for_submission().await;
            }
            self.state.left.cancelled().await;
        };
        let mut hard = std::pin::pin!(self.stopped());
        let mut left = std::pin::pin!(after_submission);
        core::future::poll_fn(|cx| {
            if hard.as_mut().poll(cx).is_ready() || left.as_mut().poll(cx).is_ready() {
                std::task::Poll::Ready(())
            } else {
                std::task::Poll::Pending
            }
        })
        .await;
    }
}

pub(crate) trait RegisterAttempt: std::fmt::Debug + Send + Sync {
    fn start(&self, tentative: bool) -> Option<AttemptRecord>;
    fn finish_native(&self, submitted: bool);
    fn mark_shared_call(&self);
    fn sent_finder_batch(&self, batch: u64);
}

/// The interval of one physical attempt, from submission to first completion.
#[derive(Clone, Debug)]
pub(crate) struct AttemptRecord {
    pub(crate) start: Instant,
    pub(crate) end: Arc<OnceLock<Instant>>,
}

impl AttemptRecord {
    pub(crate) fn new(start: Instant) -> Self {
        Self {
            start,
            end: Arc::new(OnceLock::new()),
        }
    }
}

/// Records the physical attempts started by a provider or host on behalf of one scan.
#[derive(Clone, Debug, Default)]
pub struct AttemptObserver {
    context: Option<crate::providers::ScanContext>,
    register: Option<Arc<dyn RegisterAttempt>>,
    usage: Option<super::accounting::FlightUsage>,
}

impl AttemptObserver {
    pub(crate) fn new(
        register: Arc<dyn RegisterAttempt>,
        usage: Option<super::accounting::FlightUsage>,
        context: Option<crate::providers::ScanContext>,
    ) -> Self {
        Self {
            context,
            register: Some(register),
            usage,
        }
    }

    /// The scan state of the sender, including on retries.
    #[must_use]
    pub fn context(&self) -> Option<&crate::providers::ScanContext> {
        self.context.as_ref()
    }

    /// Whether to collect extra transport usage for an inspection.
    #[must_use]
    pub fn accounts_usage(&self) -> bool {
        self.usage.is_some()
    }

    /// Marks a finder reader that shares a physical search or has yet to start one.
    pub fn mark_shared_call(&self) {
        if let Some(register) = &self.register {
            register.mark_shared_call();
        }
    }

    /// Records the physical finder batch started by this reader.
    pub fn sent_finder_batch(&self, batch: u64) {
        if let Some(register) = &self.register {
            register.sent_finder_batch(batch);
        }
    }

    /// Opens an interval just before sending an attempt, after preparation and admission.
    #[must_use]
    pub fn start(&self) -> AttemptGuard {
        self.start_attempt(false)
    }

    pub(crate) fn start_native(&self) -> AttemptGuard {
        self.start_attempt(true)
    }

    fn start_attempt(&self, tentative: bool) -> AttemptGuard {
        AttemptGuard {
            record: self
                .register
                .as_ref()
                .and_then(|register| register.start(tentative)),
            usage: self
                .usage
                .as_ref()
                .map(super::accounting::FlightUsage::start),
            native: tentative.then(|| self.register.clone()).flatten(),
        }
    }
}

/// A live physical attempt. Dropping the guard closes it, including on cancellation.
pub struct AttemptGuard {
    record: Option<AttemptRecord>,
    usage: Option<AttemptUsage>,
    native: Option<Arc<dyn RegisterAttempt>>,
}

impl AttemptGuard {
    /// The accounting record, when the caller requested inspection usage.
    #[must_use]
    pub fn usage(&self) -> Option<&AttemptUsage> {
        self.usage.as_ref()
    }

    /// Moves the attempt's accounting record to a transport that reads its reply later.
    pub fn take_usage(&mut self) -> Option<AttemptUsage> {
        self.usage.take()
    }

    pub(crate) fn note_unsent(&mut self) {
        self.end_native(false);
    }

    fn end_native(&mut self, submitted: bool) {
        if let Some(native) = self.native.take() {
            native.finish_native(submitted);
        }
    }

    /// Closes the interval at the first completion, before processing the reply.
    pub fn finish(&self) {
        if let Some(record) = &self.record {
            record.end.get_or_init(Instant::now);
        }
    }
}

impl Drop for AttemptGuard {
    fn drop(&mut self) {
        self.end_native(true);
        self.finish();
    }
}

/// The dispatch queue behind a transport-facing turn.
pub(crate) trait TurnOrder: std::fmt::Debug + Send + Sync {
    fn wait_for(&self, place: u64) -> Option<OwnedNotified>;
    fn started(&self, place: u64);
}

/// When a call's turn began ([`Turn::wait`] returned), if it has (S-H-30).
#[derive(Clone, Debug, Default)]
pub struct Begun(Arc<OnceLock<Instant>>);

impl Begun {
    /// When the turn began; None before.
    #[must_use]
    pub fn at(&self) -> Option<Instant> {
        self.0.get().copied()
    }
}

/// A call attempt's place in its scan's start order: the attempt waits for it
/// ([`Turn::wait`]) before it builds or sends anything, and passes it once it has started
/// ([`Turn::started`]) or ends, whichever is first, so a cancelled or late attempt never holds
/// back the calls after it. The default turn waits for nothing: a retry, or a call outside a
/// scan's dispatch.
#[derive(Debug, Default)]
pub struct Turn {
    at: Option<(Arc<dyn TurnOrder>, u64)>,
    begun: Begun,
    retry: bool,
    retry_policy: Option<quarry_retry::RetryPolicy>,
    transport_config: Option<crate::config::TransportConfig>,
    attempts: AttemptObserver,
    trace: Option<Arc<crate::services::telemetry::ScanTrace>>,
}

impl Turn {
    pub(crate) fn ordered(order: Arc<dyn TurnOrder>, place: u64) -> Self {
        Self {
            at: Some((order, place)),
            begun: Begun::default(),
            retry: false,
            retry_policy: None,
            transport_config: None,
            attempts: AttemptObserver::default(),
            trace: None,
        }
    }

    /// The observer for physical attempts owned by this call's starting scan.
    #[must_use]
    pub fn attempts(&self) -> &AttemptObserver {
        &self.attempts
    }

    pub(crate) fn with_retry(mut self) -> Self {
        self.retry = true;
        self
    }

    pub(crate) fn is_retry(&self) -> bool {
        self.retry
    }

    pub(crate) fn with_route_settings(mut self, alias: &Alias) -> Self {
        self.retry_policy = Some(alias.retry);
        self.transport_config = Some(alias.transport_config);
        self
    }

    pub(crate) fn retry_policy(&self) -> quarry_retry::RetryPolicy {
        self.retry_policy
            .unwrap_or_else(crate::config::default_retry_policy)
    }

    pub(crate) fn transport_config(&self) -> crate::config::TransportConfig {
        self.transport_config.unwrap_or_default()
    }

    pub(crate) fn with_attempts(mut self, attempts: AttemptObserver) -> Self {
        self.attempts = attempts;
        self
    }

    pub(crate) fn with_wait_trace(
        mut self,
        trace: Option<Arc<crate::services::telemetry::ScanTrace>>,
    ) -> Self {
        self.trace = trace;
        self
    }

    pub(crate) fn trace_wait(
        &self,
        kind: crate::services::telemetry::Wait,
    ) -> Option<crate::services::telemetry::Waiting> {
        self.trace.as_ref().and_then(|trace| trace.wait(kind))
    }

    /// Measures the elapsed request phase of an application adapter call.
    #[doc(hidden)]
    #[must_use]
    pub fn model_wait(&self) -> Option<crate::services::telemetry::Waiting> {
        self.trace_wait(crate::services::telemetry::Wait::Model)
    }

    /// When this turn begins.
    #[must_use]
    pub fn begun(&self) -> Begun {
        self.begun.clone()
    }

    /// Waits until every call before has started or ended.
    pub async fn wait(&self) {
        if let Some((order, place)) = &self.at {
            let mut waiting = None;
            while let Some(moved) = order.wait_for(*place) {
                if waiting.is_none() {
                    waiting = self.trace_wait(crate::services::telemetry::Wait::Dispatch);
                }
                moved.await;
            }
        }
        self.begun.0.get_or_init(Instant::now);
    }

    /// Lets the calls after start, once the calls before have.
    pub fn started(&mut self) {
        let Some((order, place)) = self.at.take() else {
            return;
        };
        order.started(place);
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        self.started();
    }
}

/// A provider client: one attempt of a call per `call`. Dropping
/// the future cancels the attempt.
pub trait Provider: Send + Sync {
    /// Sends one attempt of `call`.
    fn call(&self, call: &Call) -> Answering;

    /// Read placed finder text and return `extension::finder::span_reply`.
    /// Otherwise a supplied finder reads the original messages and returns message spans.
    fn reads_finder_text(&self) -> bool {
        false
    }

    /// Why an operation cannot be served by this transport, if it has a known restriction.
    fn lacks_operation(&self, _operation: &str) -> Option<String> {
        None
    }

    /// A registered application callback's declared version or its lookup error. Ordinary
    /// providers have no registration. A registered callback can omit its version.
    fn archive_version(&self) -> Option<Result<Option<String>, String>> {
        None
    }

    /// The response schema a restored completion must still satisfy.
    fn shared_completion_schema(&self) -> Option<&crate::services::json::Json> {
        None
    }

    /// Whether completion readers must recheck a detached application wire reply.
    fn shared_completion_wire(&self) -> bool {
        false
    }

    /// Whether this operation asks an opted-in adapter for a token head.
    fn requests_token_head(&self, _operation: &str) -> bool {
        false
    }

    /// Whether an opted-in token head can be persisted in a shared store.
    fn shares_token_head(&self) -> bool {
        true
    }

    /// Whether the transport declares a stable identity usable across processes.
    fn shared_cache_versioned(&self) -> bool {
        true
    }

    /// Versioned reader identity for replies shared across serving locations.
    fn shared_identity(&self) -> &str {
        self.identity()
    }

    /// The equivalent identity for whole classifications.
    fn shared_classify_identity(&self) -> &str {
        self.classify_identity()
    }

    /// The completion route before score and classifier settings are applied.
    fn completion_identity(&self, _shared: bool) -> Option<&str> {
        None
    }

    /// Whether the wire builder sends a message and a list holding just that message alike.
    fn flattens_message_lists(&self) -> bool {
        false
    }

    /// Whether this provider uses Quarry's message wire builder, including its normalization
    /// of empty tools.
    fn uses_message_wire_builder(&self) -> bool {
        false
    }

    /// The rendered messages as this adapter receives them after a score input check.
    fn score_key_messages<'a>(
        &self,
        request: &'a crate::providers::request::Request,
    ) -> &'a [crate::services::json::Json] {
        &request.messages
    }

    /// Whether the score builder receives empty text for null message content.
    fn normalizes_score_null(&self) -> bool {
        false
    }

    /// A JSON representation of a kept reply, when this transport can reconstruct it.
    fn shared_kept(&self, _kept: &Kept) -> Option<String> {
        None
    }

    /// Whether a shared reply needs the transport-specific spans payload.
    fn requires_shared_kept(&self, _operation: &str) -> bool {
        false
    }

    /// Sends one attempt of `call` that must end by `deadline`, the call's own (S-E-27), in
    /// `turn` (S-H-30): a provider transport starts the attempt only in its turn, bounds it by
    /// the time left and fails at once when its rate-limit ticket frees only after it (S-E-29).
    /// The default starts the attempt at once and ignores the deadline, which the engine
    /// enforces around every attempt.
    fn call_until(
        &self,
        call: &Call,
        deadline: Option<std::time::Instant>,
        turn: Turn,
    ) -> Answering {
        let _ = deadline;
        let attempts = turn.attempts().clone();
        drop(turn);
        let attempt = attempts.start();
        let answering = self.call(call);
        Box::pin(async move {
            let reply = answering.await;
            attempt.finish();
            if !reply.unsent
                && let Some(usage) = attempt.usage()
                && let Some(input) = reply.usage.input()
            {
                usage.input(&input);
            }
            reply
        })
    }

    /// Whether a cold call's throughput window already rules out starting by `deadline`.
    /// This check must not reserve a ticket, build a request, or run application code.
    fn cannot_start_by(&self, _call: &Call, _deadline: Instant) -> bool {
        false
    }

    /// Whether `call_tracked` acknowledges a request's actual submission and cleanup.
    fn tracks_submission(&self, _call: &Call) -> bool {
        false
    }

    /// Whether this transport runs a host application's model adapter.
    fn application_adapter(&self) -> bool {
        false
    }

    /// Whether the transport records an attempt only after its admission waits finish.
    fn observes_admission(&self, _call: &Call) -> bool {
        false
    }

    /// Runs an attempt that reports submission and ends only after its cleanup completes.
    /// Providers overriding this method also opt in through `tracks_submission`.
    fn call_tracked(
        &self,
        call: &Call,
        deadline: Option<Instant>,
        turn: Turn,
        _attempt: Attempt,
    ) -> Answering {
        self.call_until(call, deadline, turn)
    }

    /// Whether `call` sends no request, decided before the engine admits it: the engine reads
    /// it as a missing value at once, so it uses none of `max_model_calls`, bills nothing and
    /// names no model (S-E-3, S-B-18, S-G-48). False by default: a call whose emptiness only
    /// its attempt finds says so in its reply ([`Reply::unsent`]).
    fn sends_nothing(&self, call: &Call) -> bool {
        let _ = call;
        false
    }

    /// Whether this operation sends a message's wire content parts.
    fn sends_message_parts(&self, _operation: &str) -> bool {
        true
    }

    /// What, beside the request, determines the replies (the adapter, its version, the
    /// endpoint and the upstream model), appended to its alias's reader settings in every call
    /// key (S-H-8); empty for a transport the alias configuration describes whole.
    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "adapters return an identity they own"
    )]
    fn identity(&self) -> &str {
        ""
    }

    /// The bounded telemetry provider name and its generation operation.
    fn trace_provider(&self) -> (&'static str, &'static str) {
        ("quarry.application", "text_completion")
    }

    /// The model the transport actually sends for this operation.
    fn trace_model(&self, _operation: &str) -> Option<&str> {
        None
    }

    /// Whether this provider returns whole classifier chunks for readers to select after
    /// the cache. By default a provider returns the scalar for the requested head.
    fn reads_heads(&self) -> bool {
        false
    }

    /// Whether Quarry should request and decode native token probabilities for
    /// span readers. Return them through [`Reply::keep_window_token_head`] when
    /// [`Call::keeps_window_head`] or [`Call::keeps_message_head`] is set.
    fn native_token_heads(&self) -> bool {
        false
    }

    /// Whether this provider can decode spans of a shared token-window classification.
    fn window_spans(&self) -> bool {
        self.native_token_heads()
    }

    /// Whether the spans decoder reads token offsets directly from the cut.
    fn reads_native_window_geometry(&self) -> bool {
        self.native_token_heads()
    }

    /// Whether the classifier accepts ID rows through [`Call::packed_window_rows`].
    fn packed_window_ids(&self) -> bool {
        false
    }

    /// Whether this provider serves spans of ordinary messages.
    fn message_spans(&self) -> bool {
        true
    }

    /// Provider and registered builder identity for classifications (S-E-2).
    fn classify_identity(&self) -> &str {
        self.identity()
    }

    /// The spans `reply` holds for the spans read `call` of alias `alias`, as
    /// `[message, start, end, score, label]` rows of the messages the call sent (S-E-9): read
    /// after the cache with the call's threshold, so the spans reads of one request share its
    /// reply whatever threshold each writes (S-E-2, S-E-62). By default the reply's value as it
    /// is, for a transport whose spans replies are those rows.
    ///
    /// A decoder that runs past the reading binding's deadline or cancellation, which
    /// `stopped` reports, is cancelled: the read is `None` and takes the binding's stop, as an
    /// attempt does that its deadline ends (S-B-24, S-B-28).
    fn decode_spans(
        &self,
        alias: &str,
        call: &Call,
        reply: &Reply,
        stopped: &dyn Fn() -> bool,
    ) -> Option<Result<Value, Fault>> {
        let _ = (call, stopped);
        Some(reply.for_alias(alias))
    }

    /// Decodes spans with the reading scan's application scheduling state.
    #[doc(hidden)]
    fn decode_spans_in_scan(
        &self,
        alias: &str,
        call: &Call,
        reply: &Reply,
        stopped: &dyn Fn() -> bool,
        _application: Option<ApplicationCall<'_>>,
    ) -> Option<Result<Value, Fault>> {
        self.decode_spans(alias, call, reply, stopped)
    }

    /// Whether its replies are kept for the scans that read them alone, whatever the scan
    /// keeps (S-H-18): a search the process repeats as fast as a cache would answer, as
    /// Quarry keeps a PII pattern finder's reply for its scan alone.
    fn scan_only(&self) -> bool {
        false
    }

    /// Whether the transport does its whole work in the process, on the thread that starts
    /// the call ([`Provider::call_in_process`]), as a PII finder searches: a scan starts such
    /// a call on the CPU pool, with its launch free for its other calls, as no transport keeps
    /// their admission order (S-H-30).
    fn in_process(&self) -> bool {
        false
    }

    /// [`Provider::call_until`] for a transport that works [`Provider::in_process`], whose
    /// work also ends once its call is `cancelled`, when the call's last waiter leaves
    /// (S-H-24, S-H-33). The default reads only the deadline.
    fn call_in_process(
        &self,
        call: &Call,
        deadline: Option<std::time::Instant>,
        _cancelled: &Cancel,
        attempts: &AttemptObserver,
    ) -> Answering {
        self.call_until(
            call,
            deadline,
            Turn::default().with_attempts(attempts.clone()),
        )
    }
}

/// Admission mode of a model occurrence (S-B-13).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// One place per fold occurrence.
    Cost,
    /// The configured window for calls within the speculative cost ceiling.
    #[default]
    Balanced,
    /// The configured window for every call.
    Aggressive,
}

impl Mode {
    /// The configuration spelling of the mode.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Cost => "cost",
            Self::Balanced => "balanced",
            Self::Aggressive => "aggressive",
        }
    }
}

/// The resolved engine-wide `schedule` (S-B-13).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelCalls {
    /// The admission mode.
    pub mode: Mode,
    /// The configured window, at least one.
    pub window: usize,
    /// Inclusive speculative cost limit in balanced mode.
    pub balanced_cutoff_ms: f64,
}

impl Default for ModelCalls {
    fn default() -> Self {
        crate::config::default_schedule()
    }
}

/// Where an alias's calls go.
#[derive(Clone)]
pub enum Transport {
    /// A provider client Quarry calls itself.
    Provider(Arc<dyn Provider>),
}

impl Transport {
    pub(crate) fn native_token_heads(&self) -> bool {
        match self {
            Self::Provider(provider) => provider.native_token_heads(),
        }
    }

    /// Whether classification readers select a head from a reply with whole chunks.
    pub(crate) fn reads_heads(&self) -> bool {
        match self {
            Self::Provider(provider) => provider.reads_heads(),
        }
    }
}

impl std::fmt::Debug for Transport {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Transport::Provider(_) => "Provider",
        })
    }
}

/// A score calibration callback a host loaded for an alias (S-E-20), such as a Python
/// function from one float to one float.
pub trait Calibrator: Send + Sync {
    /// The registered calibrator's portable implementation version, when supplied.
    ///
    /// # Errors
    /// The host could not read the version.
    fn archive_version(&self) -> Result<Option<String>, String> {
        Ok(None)
    }

    /// The calibrated score of `score` for `alias`.
    ///
    /// # Errors
    ///
    /// A callback failure or a failure converting its result.
    fn calibrate(&self, alias: &str, score: f64) -> Result<f64, Fault>;
}

/// How an alias's scores are calibrated on every read, after the cache (S-E-19, S-E-20).
#[derive(Clone)]
pub enum ScoreCalibration {
    /// `[raw, calibrated]` points read by linear interpolation.
    Table(crate::config::CalibrationTable),
    /// A host's callback.
    Callback(Arc<dyn Calibrator>),
}

impl std::fmt::Debug for ScoreCalibration {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScoreCalibration::Table(table) => formatter.debug_tuple("Table").field(table).finish(),
            ScoreCalibration::Callback(_) => formatter.write_str("Callback"),
        }
    }
}

impl ScoreCalibration {
    /// The calibrated score of alias `alias`'s score `score` (S-E-19): both must be finite and
    /// in [0, 1], and a callback that fails is `invalid_output`.
    ///
    /// # Errors
    ///
    /// `invalid_output` for a score or calibrated score outside [0, 1] or a failed callback.
    /// A conversion failure retains its own type.
    pub fn apply(&self, alias: &str, score: f64) -> Result<f64, Fault> {
        let outside = |source: &str| {
            Fault::error(
                FailureType::InvalidOutput,
                format!("Inference model '{alias}' returned a {source} outside [0, 1]"),
            )
        };
        if !(0.0..=1.0).contains(&score) {
            return Err(outside("score"));
        }
        let calibrated = match self {
            ScoreCalibration::Table(table) => table.interpolate(score),
            ScoreCalibration::Callback(callback) => callback.calibrate(alias, score)?,
        };
        // A NaN is in no range, so a non-finite calibrated score fails here too.
        if (0.0..=1.0).contains(&calibrated) {
            Ok(calibrated)
        } else {
            Err(outside("calibrated score"))
        }
    }
}

/// A configured model alias, as the scan engine serves it. Its calls' keys hold what is sent
/// and how the reply is read (S-H-8): the transport, endpoint, model, revision and reader,
/// never the alias's name, so two aliases that send the same request to the same model and
/// read it the same way share one reply.
#[derive(Clone, Debug)]
pub struct Alias {
    /// The provider model it names (`models_called`, S-G-50).
    pub model: String,
    /// `revision`, part of its calls' keys.
    pub revision: Option<String>,
    /// Its transport.
    pub transport: Transport,
    /// Optional independently registered tokenizer.
    pub tokenizer: Option<Transport>,
    /// The endpoint a provider transport sends to; `None` for the provider's default or the
    /// host.
    pub endpoint: Option<String>,
    /// The canonical form of the configuration that shapes its replies' values: each
    /// operation's request and `output` settings (class index, answer tokens and the others),
    /// as the configuration loader writes it. Part of its calls' keys.
    pub reader: String,
    /// Only the alias and transport settings that shape a classification request.
    pub classify_reader: Option<String>,
    /// Only the settings that shape a completion request or its reply reader.
    pub completion_reader: Option<String>,
    /// Endpoint-free readers for results shared outside the process.
    pub shared_readers: Option<Box<SharedReaders>>,
    /// The retry policy selected before the engine admits any call.
    pub retry: quarry_retry::RetryPolicy,
    /// Timeouts for the configured provider transport.
    pub transport_config: crate::config::TransportConfig,
    /// Its score calibration, applied on every read after the cache and never part of its
    /// calls' keys (S-E-19).
    pub calibration: Option<ScoreCalibration>,
    /// What makes its windows its own, when it declares windows: the reader settings of its
    /// window classifications and encodings, so every head of one model shares them (S-E-56).
    pub windowing: Option<String>,
    /// The classifier head its classify replies are read at after the cache, outside the
    /// call's key (S-E-2).
    pub head: Option<usize>,
    /// Whether its spans reads send the classify request of what they send: its transport
    /// settles a classification whole and its classify requests send their input as it is,
    /// so a spans read and a classify of one input share one call (S-E-2, S-E-9).
    pub spans_classify: bool,
}

/// Reader identities for shared replies.
#[derive(Clone, Debug)]
pub struct SharedReaders {
    /// General reply reader.
    pub reader: String,
    /// Whole classification request reader.
    pub classify: Option<String>,
    /// Completion request and reader settings.
    pub completion: Option<String>,
    /// Window reply reader.
    pub windows: Option<String>,
}

impl Alias {
    /// A declared host tokenizer uses the scan's host even when a provider serves model calls.
    #[must_use]
    pub fn transport_for(&self, operation: &str) -> &Transport {
        if matches!(
            operation,
            "input_tokens"
                | "encode"
                | "encode_ids"
                | super::call::BYTE_BOUND_PROBE
                | super::call::COUNT_BUILT_REQUEST
        ) && let Some(route) = &self.tokenizer
        {
            return route;
        }
        &self.transport
    }

    /// An alias of `model` on `transport`, with no revision, endpoint or reader
    /// settings. A host alias defaults to classifier head 0.
    #[must_use]
    pub fn new(model: impl Into<String>, transport: Transport) -> Alias {
        Alias {
            model: model.into(),
            revision: None,
            transport,
            tokenizer: None,
            endpoint: None,
            reader: String::new(),
            classify_reader: None,
            completion_reader: None,
            shared_readers: None,
            retry: crate::config::default_retry_policy(),
            transport_config: crate::config::TransportConfig::default(),
            calibration: None,
            windowing: None,
            head: None,
            spans_classify: false,
        }
    }
}

/// The aliases of a loaded policy and the top-level `schedule`.
#[derive(Clone, Debug, Default)]
pub struct Services {
    /// The aliases, by name.
    pub aliases: BTreeMap<String, Alias>,
    /// The top-level `schedule`.
    pub schedule: ModelCalls,
}

/// How a result is admitted to tier 1 after its scan (S-H-18).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Admission {
    /// Released with the scans that read it.
    ScanOnly,
    /// Admitted only into unused capacity, evicted first, with a fixed lifetime.
    Spare,
    /// Kept under tier 1's bounds.
    Kept,
}
