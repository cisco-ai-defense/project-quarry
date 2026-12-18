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

//! Faults and non-value outcomes shared by scan operations.

use crate::foundation::failure_type::FailureType;
use std::num::NonZeroU32;
use std::sync::Arc;

use super::ir::Cost;
use super::scheduling::{Level, Wait};

/// A model operation associated with a failed rule binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailedModelCall {
    /// The binding's configured alias.
    pub alias: Arc<str>,
    /// The operation the engine dispatched, such as `classify` or `score`.
    pub stage: &'static str,
    /// The binding reached the call without an earlier pending or unknown operand.
    pub required: bool,
}

/// Why a scope stopped before computing a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopKind {
    /// The binding used its time allowance.
    RuleTimeout,
    /// The caller's inspection deadline ended the verdict pass.
    InspectionDeadline,
    /// The explanation pass used its available time.
    ExploreBudget,
    /// The caller cancelled the scan.
    Cancelled,
    /// The binding exhausted its match work allowance.
    MatchBudget,
    /// The alias exhausted the binding's model call budget.
    ModelCallLimit,
    /// A read will resume when its prerequisite is ready.
    Pending,
    /// An explanation read a part whose verdict has yet to settle.
    Unsettled,
}

impl StopKind {
    /// The failure type reported through the result API.
    #[must_use]
    pub const fn failure_type(self) -> FailureType {
        match self {
            Self::RuleTimeout | Self::InspectionDeadline => FailureType::RuleTimeout,
            Self::ExploreBudget => FailureType::BudgetExhausted,
            Self::Cancelled => FailureType::Cancelled,
            Self::MatchBudget => FailureType::MatchBudget,
            Self::ModelCallLimit => FailureType::ModelCallLimit,
            Self::Pending => FailureType::Pending,
            Self::Unsettled => FailureType::Unsettled,
        }
    }

    pub(crate) const fn reason(self) -> Option<FaultReason> {
        match self {
            Self::InspectionDeadline => Some(FaultReason::CallerDeadline),
            Self::ExploreBudget => Some(FaultReason::ExplanationDeadline),
            _ => None,
        }
    }
}

/// A stable refinement attached by the producer of a bounded failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FaultReason {
    /// The caller's inspection deadline expired.
    CallerDeadline,
    /// The explanation deadline expired.
    ExplanationDeadline,
    /// A shared-cache operation timed out.
    SharedCacheTimeout,
    /// The input, reply or computed value exceeded `max_total_bytes`.
    MaxTotalSize,
    /// A comprehension or capture exceeded `max_comprehension_items`.
    MaxComprehensionSize,
    /// The conversation exceeded `max_message_items`.
    MaxMessages,
    /// A message exceeded `max_message_bytes`.
    MaxMessageSize,
    /// The conversation exceeded `max_tool_call_items`.
    MaxToolCalls,
    /// A tool argument exceeded `max_tool_argument_bytes`.
    MaxToolArgumentSize,
    /// The timeline exceeded `max_timeline_items`.
    MaxTimelineItems,
}

impl FaultReason {
    /// The reason's wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CallerDeadline => "caller_deadline",
            Self::ExplanationDeadline => "explanation_deadline",
            Self::SharedCacheTimeout => "shared_cache_timeout",
            Self::MaxTotalSize => "max_total_bytes",
            Self::MaxComprehensionSize => "max_comprehension_items",
            Self::MaxMessages => "max_message_items",
            Self::MaxMessageSize => "max_message_bytes",
            Self::MaxToolCalls => "max_tool_call_items",
            Self::MaxToolArgumentSize => "max_tool_argument_bytes",
            Self::MaxTimelineItems => "max_timeline_items",
        }
    }
}

/// Why a value could not be computed: an error of the data or a provider, or a stop of a
/// scope (S-B-1). Two faults are equal when their type, message and kind are; where the
/// evaluation met them is provenance, not part of the fault.
#[derive(Clone, Debug)]
pub struct Fault {
    /// The failure type, such as `invalid_input`, `size_limit`, `unsupported` or the stop
    /// `match_budget`.
    pub failure_type: FailureType,
    /// The producer's bounded refinement, when known.
    pub reason: Option<FaultReason>,
    /// The model retry policy's public stop reason, if any.
    pub retry_reason: Option<quarry_retry::StopReason>,
    /// The message.
    pub message: Arc<str>,
    /// Whether it is a stop, which dominates every error and is never stored (S-B-6, S-B-25).
    pub stop_kind: Option<StopKind>,
    /// The kind of the operation that produced this error, for canonical fault ranking.
    pub origin: Option<Cost>,
    pending: Option<Wait>,
    /// One-based declaration index of the failing child in a sampled scan.
    pub(crate) rule_origin: Option<NonZeroU32>,
    /// The source path of the position that created the fault, relative to the value the
    /// fault was read from (S-B-6).
    pub at: Arc<[u32]>,
    /// The original exception from a registered application callback, when present.
    pub application: Option<Box<ApplicationError>>,
    /// The failed call, or the pending calls at a binding deadline.
    pub model_calls: Option<Arc<[FailedModelCall]>>,
}

impl PartialEq for Fault {
    fn eq(&self, other: &Fault) -> bool {
        self.failure_type == other.failure_type
            && self.reason == other.reason
            && self.retry_reason == other.retry_reason
            && self.message == other.message
            && self.stop_kind == other.stop_kind
    }
}

impl Eq for Fault {}

impl Fault {
    /// An error of `failure_type`.
    #[must_use]
    pub fn error(failure_type: FailureType, message: impl Into<Arc<str>>) -> Fault {
        Fault {
            failure_type,
            reason: None,
            retry_reason: None,
            message: message.into(),
            stop_kind: None,
            origin: None,
            pending: None,
            rule_origin: None,
            at: no_path(),
            application: None,
            model_calls: None,
        }
    }

    /// A stop of the given kind.
    #[must_use]
    pub fn stop(kind: StopKind, message: impl Into<Arc<str>>) -> Fault {
        Fault {
            stop_kind: Some(kind),
            reason: kind.reason(),
            ..Self::error(kind.failure_type(), message)
        }
    }

    /// Whether this fault stops evaluation.
    #[must_use]
    pub fn is_stop(&self) -> bool {
        self.stop_kind.is_some()
    }

    /// Whether this stop exhausts the time available for a binding's verdict.
    #[must_use]
    pub fn is_verdict_timeout(&self) -> bool {
        matches!(
            self.stop_kind,
            Some(StopKind::RuleTimeout | StopKind::InspectionDeadline)
        )
    }

    /// Attach the reason known at the failure's source.
    #[must_use]
    pub fn with_reason(mut self, reason: FaultReason) -> Fault {
        self.reason = Some(reason);
        self
    }

    /// The data error `invalid_input`.
    #[must_use]
    pub fn invalid_input(message: impl Into<Arc<str>>) -> Fault {
        Fault::error(FailureType::InvalidInput, message)
    }

    /// A byte limit breach keeps its public input error code.
    #[must_use]
    pub fn oversized_input(message: impl Into<Arc<str>>) -> Fault {
        Self::invalid_input(message).with_reason(FaultReason::MaxTotalSize)
    }

    pub(crate) fn oversized_text(message: impl Into<Arc<str>>) -> Fault {
        Self::error(FailureType::SizeLimit, message).with_reason(FaultReason::MaxTotalSize)
    }

    /// The typed error of `key`, a form or setting this version does not run yet, with
    /// `remedy`, a fix this version offers ([`unsupported_text`]).
    #[must_use]
    pub fn unsupported(key: &str, remedy: &str) -> Fault {
        Fault::error(FailureType::Unsupported, unsupported_text(key, remedy))
    }

    /// The internal suspension of a position waiting for evaluation to resume.
    pub(crate) fn suspended(wait: Wait) -> Fault {
        Self::pending_fault(None, Some(wait))
    }

    fn pending_fault(origin: Option<Cost>, pending: Option<Wait>) -> Fault {
        thread_local! {
            static MESSAGE: Arc<str> = Arc::from("waiting for a call");
        }
        Fault {
            failure_type: FailureType::Pending,
            reason: None,
            retry_reason: None,
            message: MESSAGE.with(Arc::clone),
            stop_kind: Some(StopKind::Pending),
            origin,
            pending,
            rule_origin: None,
            at: no_path(),
            application: None,
            model_calls: None,
        }
    }

    /// An effect adapter's pending read at the legacy level for `class`.
    #[must_use]
    pub fn waiting(class: Cost) -> Fault {
        Self::pending_fault(Some(class), None)
    }

    /// A scan-local operation has been started and must be polled again.
    pub(crate) fn waiting_for_local_work() -> Fault {
        Self::suspended(Wait::in_flight(Level::Local))
    }

    pub(crate) fn wait(&self) -> Wait {
        // Public adapters can suspend with a plain pending stop. Their admission is opaque.
        self.pending.unwrap_or_else(|| {
            let kind = self.origin.unwrap_or(Cost::Paid);
            Wait::held(Level::for_kind(kind)).with_kind(kind)
        })
    }

    /// Attributes a fault whose origin was not already recorded.
    pub(crate) fn attribute(&mut self, kind: Cost) {
        if self.pending.is_none() {
            self.origin.get_or_insert(kind);
        }
    }

    /// Whether the evaluator or an effect adapter suspended this read.
    #[must_use]
    pub fn is_pending(&self) -> bool {
        self.stop_kind == Some(StopKind::Pending)
    }

    /// Whether this is the error `unsupported`, which ranks first among errors and below
    /// every stop (S-B-6).
    #[must_use]
    pub fn is_unsupported(&self) -> bool {
        !self.is_stop() && self.failure_type == FailureType::Unsupported
    }
}

/// The empty source path, shared, so a fault made at the position it ranks at allocates none.
#[must_use]
pub fn no_path() -> Arc<[u32]> {
    thread_local! {
        static EMPTY: Arc<[u32]> = Arc::from([]);
    }
    EMPTY.with(Arc::clone)
}

/// The one text of every `unsupported` error (S-G-26): `key`, the form, setting or operation
/// this version does not run yet, and `remedy`, a fix it offers.
#[must_use]
pub fn unsupported_text(key: &str, remedy: &str) -> String {
    format!("{key} is not supported by this version of Quarry; {remedy}")
}

/// A callback failure retains the host exception for lifecycle calls and its rule projection.
#[derive(Clone)]
pub struct ApplicationError {
    code: Arc<str>,
    message: Arc<str>,
    exception: Arc<dyn std::error::Error + Send + Sync>,
    pub(crate) timed_out: bool,
}

impl ApplicationError {
    /// Records the host exception and its rule failure projection.
    pub fn new(
        code: String,
        message: String,
        exception: impl std::error::Error + Send + Sync + 'static,
        timed_out: bool,
    ) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            exception: Arc::new(exception),
            timed_out,
        }
    }

    /// The original host exception.
    #[must_use]
    pub fn exception(&self) -> &(dyn std::error::Error + Send + Sync + 'static) {
        &*self.exception
    }

    /// The callback's failure code.
    pub(crate) fn code(&self) -> &str {
        &self.code
    }

    /// The callback's fully rendered failure message.
    pub(crate) fn message(&self) -> &str {
        &self.message
    }

    /// The rule's typed failure as reported by the host.
    #[must_use]
    pub fn fault(&self) -> Fault {
        let mut fault = if self.timed_out {
            Fault::stop(StopKind::RuleTimeout, Arc::clone(&self.message))
                .with_reason(FaultReason::SharedCacheTimeout)
        } else {
            Fault::error(
                FailureType::public_code(&self.code),
                Arc::clone(&self.message),
            )
        };
        fault.application = Some(Box::new(self.clone()));
        fault
    }
}

impl std::fmt::Debug for ApplicationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApplicationError")
            .field("code", &FailureType::public_code(&self.code))
            .finish_non_exhaustive()
    }
}

impl std::fmt::Display for ApplicationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ApplicationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.exception())
    }
}

impl PartialEq for ApplicationError {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.exception, &other.exception)
    }
}

impl Eq for ApplicationError {}

/// The checks that refuse a model call (S-E-21), each with its reason and the fixed text an
/// error names it by (S-E-23): no provider or extension text is ever kept.
const CHECKS: [(&str, &str, &str); 13] = [
    (
        "provider_stop",
        "provider_stop",
        "had its reply stopped by the provider's guardrail",
    ),
    (
        "request_blocked",
        "request_blocked",
        "had its request blocked by the provider's guardrail",
    ),
    (
        "refusal_field",
        "refusal_field",
        "declined to answer: the model refused the request",
    ),
    (
        "invalid_output",
        "invalid_output",
        "returned a reply that is not in the requested format",
    ),
    (
        "completion_at_budget",
        "invalid_output",
        "stopped its completion at the token budget",
    ),
    (
        "score_at_budget",
        "invalid_output",
        "stopped its score reply at the token budget",
    ),
    (
        "no_score_token",
        "invalid_output",
        "returned a score reply without a token",
    ),
    (
        "unexpected_score_token",
        "invalid_output",
        "returned a score reply that is not a configured verdict token",
    ),
    (
        "verdict_not_first",
        "invalid_output",
        "did not begin its score reply with the verdict token",
    ),
    (
        "no_verdict_probability",
        "invalid_output",
        "wrote no verdict token and returned no usable probability for either at its first token",
    ),
    (
        "completion_no_text",
        "invalid_output",
        "returned a completion with no text",
    ),
    (
        "completion_not_json",
        "invalid_output",
        "returned completion text that is not JSON",
    ),
    (
        "completion_off_schema",
        "invalid_output",
        "returned JSON that does not match the response schema",
    ),
];

/// A refused model call (S-E-21, S-E-23): the check that refused it, and the alias of the
/// call, which the evaluator sets where the rule reads it (a cached refusal is shared by every
/// alias that sends the same request). It is built only by [`Refusal::of`] and
/// [`Refusal::named`], so its check is always one of S-E-21's.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Refusal {
    /// The check, one of S-E-21's.
    pub(crate) check: &'static str,
    /// The alias whose call was refused.
    pub(crate) alias: Option<Arc<str>>,
}

impl Refusal {
    /// The check that refused the call, one of S-E-21's.
    #[must_use]
    pub fn check(&self) -> &'static str {
        self.check
    }

    /// The alias whose call was refused, once the evaluator has read it.
    #[must_use]
    pub fn alias(&self) -> Option<&str> {
        self.alias.as_deref()
    }

    /// The refusal named by `check`: one of S-E-21's checks, else a reason when it is one,
    /// else `refusal_field` (S-E-23); the legacy code `guardrail_blocked` is
    /// `request_blocked` (S-E-21).
    #[must_use]
    pub fn of(check: &str) -> Refusal {
        let check = if check == "guardrail_blocked" {
            "request_blocked"
        } else {
            check
        };
        let check = CHECKS
            .iter()
            .find(|(known, _, _)| *known == check)
            .map_or("refusal_field", |(known, _, _)| *known);
        Refusal { check, alias: None }
    }

    /// The refusal an adapter's `model_refused` error names: its `check` when that is one of
    /// S-E-21's, else its `reason` when that is one, else `refusal_field`, so an adapter's
    /// own text never reaches an error or an explanation (S-E-23).
    #[must_use]
    pub fn named(check: Option<&str>, reason: Option<&str>) -> Refusal {
        let known = |name: &&str| CHECKS.iter().any(|(check, _, _)| check == name);
        Refusal::of(
            check
                .filter(known)
                .or(reason.filter(known))
                .unwrap_or("refusal_field"),
        )
    }

    fn entry(&self) -> &'static (&'static str, &'static str, &'static str) {
        CHECKS
            .iter()
            .find(|(known, _, _)| *known == self.check)
            .expect("a refusal's check is one of S-E-21's")
    }

    /// Its reason: `provider_stop`, `request_blocked`, `refusal_field` or `invalid_output`.
    #[must_use]
    pub fn reason(&self) -> &'static str {
        self.entry().1
    }

    /// The error text of an unhandled refusal (S-E-23): `Inference model '<alias>'`, the
    /// check's fixed text and the reason in parentheses.
    #[must_use]
    pub fn message(&self) -> String {
        let (_, reason, text) = self.entry();
        match &self.alias {
            Some(alias) => format!("Inference model '{alias}' {text} ({reason})"),
            None => format!("The inference model {text} ({reason})"),
        }
    }
}

/// A search ended by its scope's stop; the thread is marked interrupted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stopped;
