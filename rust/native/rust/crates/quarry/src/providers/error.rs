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

//! A provider call's typed failure (S-E-24): its code, the HTTP status when one is known, and
//! the message S-E-25 gives it. A provider's error body never reaches a message; it is read
//! only to tell a context-window rejection, or a request the provider's guardrail blocked,
//! from another bad request.
//!
//! [`normalize`] checks external codes against the failure registry. Retry eligibility
//! comes from the same registry. Native sends also need replay evidence (S-E-27).

use std::time::Duration;

use quarry_retry::RetryClass;

use crate::foundation::failure_type::FailureType;
use crate::foundation::fault::ApplicationError;
use crate::foundation::fault::Fault;
use crate::services::json::Json as ExactJson;

/// A failed attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderError {
    /// The registered model-call code (S-E-24).
    pub code: &'static str,
    /// The HTTP status, when the provider answered with one.
    pub status: Option<u16>,
    /// What the transport knows about writing the request and reading the response.
    pub delivery: Delivery,
    /// The provider's retry hint, read before the response body.
    pub retry_hint: Option<Duration>,
    /// The provider explicitly asked the client not to retry.
    pub retry_suppressed: bool,
    /// Whether the failure is missing or expired AWS credentials (no request was sent).
    pub aws_credentials: bool,
    /// Whether the provider's guardrail blocked the request before the model answered (a
    /// content-policy rejection): a `score` or `complete` call reads it as the refusal
    /// `request_blocked` (S-E-21); any other operation fails with `code`.
    pub blocked: bool,
    /// The text after the alias of a failure whose cause Quarry states itself (a connection's
    /// place and cause, `invalid_output`, `invalid_input`, `configuration`, `unsupported`),
    /// never text of the provider's.
    pub cause: Option<String>,
    /// A registered builder's original exception and rule failure projection.
    pub application: Option<Box<ApplicationError>>,
}

/// An adapter may report a registered model-call code. An unknown code is an internal
/// fault. An absent code or a code reserved for Quarry itself is a provider failure.
#[must_use]
pub fn normalize(code: Option<&str>) -> &'static str {
    let kind = match code.map(FailureType::from_code) {
        Some(None) => FailureType::Internal,
        Some(Some(kind)) if kind.metadata().model_call => kind,
        _ => FailureType::ProviderError,
    };
    kind.as_str()
}

/// Whether the registry allows a retry for this code (S-E-24).
#[must_use]
pub fn retryable(code: &str) -> bool {
    retry_class(code) != RetryClass::Terminal
}

/// Map model error codes to the common retry policy.
#[must_use]
pub fn retry_class(code: &str) -> RetryClass {
    FailureType::registered(code).retry_class()
}

/// Render the shared deadline-stop message (S-E-25). Other reasons retain the last message.
#[must_use]
pub fn retry_deadline_message(
    reason: quarry_retry::StopReason,
    failures: u32,
    code: &str,
    cause: Option<&str>,
) -> Option<String> {
    use quarry_retry::StopReason::{Deadline, HintPastDeadline};
    if !matches!(reason, Deadline | HintPastDeadline) {
        return None;
    }
    let last = match FailureType::registered(code) {
        FailureType::RateLimit => "rate limited",
        FailureType::Connection => cause
            .filter(|cause| cause.starts_with("could not connect to "))
            .unwrap_or("connection error"),
        FailureType::ProviderUnavailable => "provider unavailable",
        _ => "provider timeout",
    };
    let plural = if failures == 1 { "" } else { "s" };
    Some(format!(
        "ran out of time after {failures} failed attempt{plural}; last recorded failure: {last}"
    ))
}

/// What the native transport knows about the request and response.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Delivery {
    /// Local setup failed before a model send was attempted.
    #[default]
    Unsent,
    /// Connecting failed before the request could be written.
    BeforeWrite,
    /// The request may have been written and no complete response was received.
    Incomplete,
    /// A complete response was read.
    Complete,
    /// Retry admission denied this send before invoking the provider.
    BudgetDenied,
}

impl Delivery {
    pub(crate) fn replay_safe(self) -> bool {
        matches!(self, Self::BeforeWrite | Self::Complete)
    }

    pub(crate) fn unsent(self) -> bool {
        matches!(self, Self::Unsent | Self::BeforeWrite | Self::BudgetDenied)
    }
}

/// How a connection failed (S-E-25): the name could not be resolved, the server refused the
/// connection, TLS failed, or the connection was lost once made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lost {
    /// The endpoint's host name did not resolve.
    Dns,
    /// The server refused the connection.
    Refused,
    /// The TLS handshake or certificate check failed.
    Tls,
    /// The connection was reset or closed before the reply arrived.
    Reset,
}

impl Lost {
    fn name(self) -> &'static str {
        match self {
            Lost::Dns => "dns",
            Lost::Refused => "refused",
            Lost::Tls => "tls",
            Lost::Reset => "reset",
        }
    }
}

impl std::fmt::Display for ProviderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Provider call failed ({}): {}", self.code, self.reason())
    }
}

impl std::error::Error for ProviderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.application
            .as_deref()
            .map(|error| error as &dyn std::error::Error)
    }
}

impl ProviderError {
    fn of(code: &'static str, status: Option<u16>) -> ProviderError {
        ProviderError {
            code,
            status,
            delivery: Delivery::Unsent,
            retry_hint: None,
            retry_suppressed: false,
            aws_credentials: false,
            blocked: false,
            cause: None,
            application: None,
        }
    }

    /// The failure `code` (one of S-E-24's codes) with its cause.
    #[must_use]
    pub fn caused(code: &'static str, cause: impl Into<String>) -> ProviderError {
        ProviderError {
            cause: Some(cause.into()),
            ..ProviderError::of(code, None)
        }
    }

    /// A failure raised by a registered application builder before a provider request.
    /// A `cause` is projected onto the reading alias, while a builder's named error
    /// already has its complete message.
    #[must_use]
    pub fn application(error: ApplicationError, cause: Option<String>) -> ProviderError {
        let code = normalize(Some(error.code()));
        ProviderError {
            application: Some(Box::new(error)),
            cause,
            ..ProviderError::of(code, None)
        }
    }

    /// The failure an HTTP status other than 2xx means (S-E-24), reading `body` only to tell a
    /// context-window rejection, or a 400 the provider's guardrail gave (the refusal
    /// `request_blocked` of a `score` or `complete` call, S-E-21), from another bad request.
    #[must_use]
    pub fn from_status(status: u16, body: &[u8]) -> ProviderError {
        let parsed = if matches!(status, 400 | 413 | 422 | 429) {
            serde_json::from_slice(body).ok()
        } else {
            None
        };
        Self::from_parsed_status(status, body, parsed.as_ref())
    }

    pub(super) fn from_parsed_status(
        status: u16,
        body: &[u8],
        parsed: Option<&serde_json::Value>,
    ) -> ProviderError {
        let rejection =
            matches!(status, 400 | 413 | 422).then(|| rejection(body, parsed, status == 400));
        let code = match (status, rejection) {
            (400, Some(Rejection::Blocked)) => {
                return ProviderError {
                    blocked: true,
                    delivery: Delivery::Complete,
                    ..ProviderError::of("bad_request", Some(status))
                };
            }
            (_, Some(Rejection::ContextWindow)) => "context_window_exceeded",
            (400 | 422, _) => "bad_request",
            (401 | 403, _) => "authentication",
            (404, _) => "model_not_found",
            (408 | 504, _) => "timeout",
            (429, _) if parsed.is_some_and(quota_exceeded) => "quota_exceeded",
            (429, _) => "rate_limit",
            (500 | 502 | 503 | 529, _) => "provider_unavailable",
            _ => "provider_error",
        };
        Self::with_code(code, Some(status))
    }

    pub(super) fn with_retry_headers(mut self, hint: Option<Duration>, suppressed: bool) -> Self {
        self.retry_hint = hint;
        self.retry_suppressed = suppressed;
        self
    }

    pub(super) fn denied() -> Self {
        Self {
            delivery: Delivery::BudgetDenied,
            ..Self::caused("internal", "failed to admit its retry")
        }
    }

    /// The request did not reach the provider at `place` (`host:port`, or None when unknown),
    /// or its reply did not arrive, for the cause `lost` when one is known (S-E-25).
    #[must_use]
    pub fn connection(place: Option<&str>, lost: Option<Lost>) -> ProviderError {
        let place = place.unwrap_or("its endpoint");
        let cause = match lost {
            Some(lost) => format!(
                "could not connect to {place} ({}); check the endpoint",
                lost.name()
            ),
            None => format!("could not connect to {place}; check the endpoint"),
        };
        ProviderError::caused("connection", cause)
    }

    /// A request its endpoint redirected `hops` times without answering, within the origin
    /// the configuration names: no retry mends it.
    #[must_use]
    pub fn redirected(hops: usize) -> ProviderError {
        ProviderError::caused(
            "provider_error",
            format!("failed: its endpoint redirected the request {hops} times without answering"),
        )
    }

    /// The provider's own timeout.
    #[must_use]
    pub fn timeout() -> ProviderError {
        ProviderError {
            delivery: Delivery::Incomplete,
            ..ProviderError::of("timeout", None)
        }
    }

    /// Credentials the adapter could not obtain or that the provider rejected without a status.
    #[must_use]
    pub fn authentication() -> ProviderError {
        ProviderError::of("authentication", None)
    }

    /// Missing or expired AWS credentials: no request was sent.
    #[must_use]
    pub fn aws_credentials() -> ProviderError {
        ProviderError {
            aws_credentials: true,
            ..ProviderError::of("authentication", None)
        }
    }

    /// A failure of `code` with `status`, for an adapter that reads the code from the
    /// provider's own error type.
    #[must_use]
    pub fn with_code(code: &'static str, status: Option<u16>) -> ProviderError {
        ProviderError {
            delivery: if status.is_some() {
                Delivery::Complete
            } else {
                Delivery::Unsent
            },
            ..ProviderError::of(code, status)
        }
    }

    /// A reply the adapter cannot read: not the provider's format, or none at all.
    #[must_use]
    pub fn malformed(status: Option<u16>) -> ProviderError {
        ProviderError::of("provider_error", status)
    }

    /// A reply with a success status whose body is not JSON (S-E-25).
    #[must_use]
    pub fn not_json(status: u16) -> ProviderError {
        ProviderError {
            status: Some(status),
            ..ProviderError::invalid_output(format!(
                "returned a reply that is not JSON (HTTP {status})"
            ))
        }
    }

    /// `invalid_output` for `cause`.
    #[must_use]
    pub fn invalid_output(cause: impl Into<String>) -> ProviderError {
        ProviderError::caused("invalid_output", cause)
    }

    /// `invalid_input` for `cause`: an input the operation cannot send.
    #[must_use]
    pub fn invalid_input(cause: impl Into<String>) -> ProviderError {
        ProviderError::caused("invalid_input", cause)
    }

    /// `configuration` for `cause`: something the call needs that the process lacks.
    #[must_use]
    pub fn configuration(cause: impl Into<String>) -> ProviderError {
        ProviderError::caused("configuration", cause)
    }

    /// The typed `unsupported` error for `cause`.
    #[must_use]
    pub fn unsupported(cause: impl Into<String>) -> ProviderError {
        ProviderError::caused("unsupported", cause)
    }

    /// Whether Quarry retries this failure (S-E-27).
    #[must_use]
    pub fn retryable(&self) -> bool {
        retryable(self.code) && self.delivery.replay_safe() && !self.retry_suppressed
    }

    /// The message of S-E-25 for alias `alias`.
    #[must_use]
    pub fn message(&self, alias: &str) -> String {
        if let Some(error) = &self.application
            && self.cause.is_none()
        {
            return error.message().to_owned();
        }
        format!("Inference model '{alias}' {}", self.reason())
    }

    /// The rule failure with the original application exception when one was raised.
    #[must_use]
    pub fn fault(&self, alias: &str) -> Fault {
        if let Some(error) = &self.application {
            let mut fault = error.fault();
            fault.failure_type = FailureType::registered(self.code);
            if self.cause.is_some() {
                fault.message = self.message(alias).into();
            }
            fault
        } else {
            Fault::error(FailureType::registered(self.code), self.message(alias))
        }
    }

    /// The message's cause independently of the alias that reads it.
    #[must_use]
    pub fn reason(&self) -> String {
        let s = self
            .status
            .map_or_else(String::new, |status| format!(" (HTTP {status})"));
        match (self.code, &self.cause) {
            (_, Some(cause)) => cause.clone(),
            ("timeout", None) => format!("did not answer in time{s}"),
            ("authentication", None) if self.aws_credentials => {
                "could not be called: the server's AWS credentials are missing or expired"
                    .to_owned()
            }
            ("authentication", None) => format!(
                "was rejected by the provider{s}: the server's credentials are missing, expired, \
                 invalid, or not allowed to use this model"
            ),
            ("context_window_exceeded", None) => format!(
                "rejected the request{s}: the input is longer than the model's context window"
            ),
            ("model_not_found", None) => format!(
                "was not found by the provider{s}: check the configured model name and region"
            ),
            ("bad_request", None) => format!(
                "rejected the request as invalid{s}: the provider does not accept this \
                 conversation or these parameters for this model"
            ),
            ("quota_exceeded", None) => {
                format!("rejected the request because its quota was exhausted{s}")
            }
            ("rate_limit", None) => format!("rejected the request as overloaded{s}"),
            ("provider_unavailable", None) => format!("was unavailable{s}"),
            (_, None) => format!("failed{s}"),
        }
    }
}

// Only exact structured values count. Text and RESOURCE_EXHAUSTED by itself are ambiguous.
fn quota_exceeded(reply: &serde_json::Value) -> bool {
    let error = reply.get("error").unwrap_or(reply);
    let quota_code = |value: &serde_json::Value| {
        matches!(
            value.as_str(),
            Some(
                "insufficient_quota"
                    | "credit_balance_exhausted"
                    | "organization_usage_limit_exceeded"
                    | "enforced_spend_limit_reached"
                    | "quota_exceeded"
            )
        )
    };
    ["code", "type", "status", "reason"]
        .into_iter()
        .any(|key| error.get(key).is_some_and(quota_code))
        || error.pointer("/details/error_code").is_some_and(quota_code)
        || error
            .get("details")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|details| {
                details.iter().any(|detail| {
                    detail.get("reason").and_then(serde_json::Value::as_str)
                        == Some("quota_exceeded")
                })
            })
}

/// What a rejection's body says about its cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rejection {
    /// The provider's guardrail blocked the request; only a 400 is read for it.
    Blocked,
    /// The input is over the model's context window.
    ContextWindow,
    /// Neither.
    Other,
}

/// What a 400, 413 or 422 body says, its structured codes deciding before its prose. A code
/// (`error.code`, `error.innererror.code`) that is a content-policy code is [`Rejection::Blocked`]
/// and `OpenAI`'s `context_length_exceeded` is [`Rejection::ContextWindow`]. A recognized
/// primary code precedes a nested code. Then context-window wording and policy text are tried
/// in that order in the error message or plaintext body. Only a
/// `blockable` status (a 400) reads the policy codes and texts: on a 413 or 422 they decide
/// nothing, so a context-window code or wording beside them still reads as
/// [`Rejection::ContextWindow`].
///
/// The content-policy codes and texts are those `LiteLLM` maps to
/// `ContentPolicyViolationError` (`litellm_core_utils/exception_mapping_utils.py`), which
/// Quarry reads as the refusal `request_blocked`: the codes `OpenAI`'s `cyber_policy`,
/// Azure's `content_policy_violation` or `ResponsibleAIPolicyViolation`, and
/// `content_filter_policy`, and in a message (`error.message`, or a body that is not JSON) the
/// texts `OpenAI`, Azure, Anthropic, Bedrock and Vertex AI send with a blocked request. Only the
/// error's code and message are read for them, so a marker in another field, or a code's name
/// inside a message, is no refusal. `OpenAI`'s usage-policy text counts only with its `Invalid
/// prompt` lead, as `LiteLLM` reads it, so a message that only echoes the policy's words, such
/// as an unknown field's name, is no refusal.
fn rejection(body: &[u8], reply: Option<&serde_json::Value>, blockable: bool) -> Rejection {
    const POLICY_CODES: [&str; 4] = [
        "cyber_policy",
        "content_policy_violation",
        "responsibleaipolicyviolation",
        "content_filter_policy",
    ];
    const POLICY_TEXTS: [&str; 6] = [
        "request was rejected as a result of the safety system",
        "your request was rejected as a result of our safety system",
        "your task failed as a result of our safety system",
        "the response was filtered due to the prompt triggering azure openai's content management",
        "content filtering policy",
        "the response was blocked.",
    ];
    // `OpenAI`'s code, and the wording the OpenAI-compatible servers, Anthropic, Bedrock and
    // Gemini use for an input over the context window.
    const CONTEXT_TEXTS: [&str; 9] = [
        "context_length_exceeded",
        "maximum context length",
        "context length",
        "context window",
        "prompt is too long",
        "input is too long",
        "too many input tokens",
        "input token count",
        "exceeds the maximum number of tokens",
    ];
    let structured = matches!(
        body.iter()
            .copied()
            .find(|byte| !byte.is_ascii_whitespace()),
        Some(b'{' | b'[')
    );
    // A valid JSON error may contain a number outside binary64 in an unrelated field.
    // Keep it structured when the usual provider decoder cannot represent that field.
    let exact = if reply.is_none() && structured {
        std::str::from_utf8(body)
            .ok()
            .and_then(|text| ExactJson::parse(text, false).ok())
    } else {
        None
    };
    let error = reply.map(|reply| reply.get("error").unwrap_or(reply));
    let exact_error = exact
        .as_ref()
        .map(|reply| reply.get("error").unwrap_or(reply));
    let text = |key: &str| {
        error
            .and_then(|error| error.get(key)?.as_str())
            .or_else(|| exact_error.and_then(|error| error.get(key)?.as_str()))
    };
    let inner = error
        .and_then(|error| error.get("innererror").or_else(|| error.get("inner_error")))
        .and_then(|inner| inner.get("code"))
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            let error = exact_error?;
            error
                .get("innererror")
                .or_else(|| error.get("inner_error"))?
                .get("code")?
                .as_str()
        });
    for code in [text("code"), inner].into_iter().flatten() {
        if code.eq_ignore_ascii_case("context_length_exceeded") {
            return Rejection::ContextWindow;
        }
        if blockable
            && POLICY_CODES
                .iter()
                .any(|policy| code.eq_ignore_ascii_case(policy))
        {
            return Rejection::Blocked;
        }
    }
    let raw = (reply.is_none() && exact.is_none()).then(|| String::from_utf8_lossy(body));
    let Some(message) = text("message")
        .or_else(|| error.and_then(serde_json::Value::as_str))
        .or_else(|| exact_error.and_then(ExactJson::as_str))
        .or(raw.as_deref())
        .map(str::to_lowercase)
    else {
        return Rejection::Other;
    };
    if CONTEXT_TEXTS.iter().any(|marker| message.contains(marker)) {
        Rejection::ContextWindow
    } else if blockable
        && (POLICY_TEXTS.iter().any(|marker| message.contains(marker))
            || (message.contains("invalid prompt")
                && message.contains("violating our usage policy")))
    {
        Rejection::Blocked
    } else {
        Rejection::Other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statuses_map_to_the_codes_of_s_e_24() {
        let code = |status, body: &str| ProviderError::from_status(status, body.as_bytes()).code;
        assert_eq!(code(429, ""), "rate_limit");
        assert_eq!(code(500, ""), "provider_unavailable");
        assert_eq!(code(502, ""), "provider_unavailable");
        assert_eq!(code(503, ""), "provider_unavailable");
        assert_eq!(code(504, ""), "timeout");
        assert_eq!(code(401, ""), "authentication");
        assert_eq!(code(403, ""), "authentication");
        assert_eq!(code(404, ""), "model_not_found");
        assert_eq!(code(400, "{}"), "bad_request");
        assert_eq!(
            code(400, r#"{"error":{"debug":"context window"},"n":1e400}"#),
            "bad_request"
        );
        assert_eq!(
            code(400, r#"{"error": {"code": "context_length_exceeded"}}"#),
            "context_window_exceeded"
        );
        assert_eq!(code(529, ""), "provider_unavailable");
    }

    #[test]
    fn messages_follow_s_e_25_and_never_hold_the_body() {
        let error = ProviderError::from_status(400, b"secret body");
        assert_eq!(
            error.message("s"),
            "Inference model 's' rejected the request as invalid (HTTP 400): the provider does \
             not accept this conversation or these parameters for this model"
        );
        assert_eq!(
            ProviderError::aws_credentials().message("b"),
            "Inference model 'b' could not be called: the server's AWS credentials are missing \
             or expired"
        );
        assert_eq!(
            ProviderError::from_status(429, b"").message("s"),
            "Inference model 's' rejected the request as overloaded (HTTP 429)"
        );
        assert!(ProviderError::from_status(503, b"").retryable());
        assert!(ProviderError::from_status(500, b"").retryable());
    }

    #[test]
    fn model_call_codes_are_admitted_by_the_registry() {
        assert_eq!(normalize(Some("bad_request")), "bad_request");
        assert_eq!(normalize(Some("host_partial_read")), "host_partial_read");
        assert_eq!(normalize(Some("unavailable")), "internal");
        assert_eq!(normalize(Some("unsupported")), "provider_error");
        assert_eq!(normalize(Some("model_refused")), "provider_error");
        assert_eq!(normalize(None), "provider_error");
        assert_eq!(normalize(Some("quota_exceeded")), "quota_exceeded");
        assert!(
            retryable("rate_limit") && !retryable("bad_request") && !retryable("quota_exceeded")
        );
    }

    #[test]
    fn a_content_policy_400_is_blocked_and_another_400_is_not() {
        let blocked = |body: &str| ProviderError::from_status(400, body.as_bytes()).blocked;
        assert!(blocked(
            r#"{"error": {"code": "content_policy_violation", "type": "invalid_request_error"}}"#
        ));
        assert!(blocked(r#"{"error": {"code": "cyber_policy"}}"#));
        assert!(blocked(
            r#"{"error": {"code": "invalid_request_error", "inner_error": {"code": "ResponsibleAIPolicyViolation"}}}"#
        ));
        assert!(blocked(
            r#"{"type": "error", "error": {"message": "Output blocked by content filtering policy"}}"#
        ));
        assert!(!blocked(r#"{"error": {"code": "invalid_value"}}"#));
        // A marker outside the error's code and message, or a code named in its message, is
        // no refusal.
        assert!(!blocked(
            r#"{"error": {"code": "invalid_parameter", "message": "unknown field content_policy_violation"}}"#
        ));
        assert!(!blocked(
            r#"{"error": {"code": "invalid_parameter", "param": "violating our usage policy"}}"#
        ));
        // OpenAI's usage-policy text is a refusal with its lead, and no refusal when a message
        // only echoes the policy's words.
        assert!(blocked(
            r#"{"error": {"message": "Invalid prompt: your prompt was flagged as potentially violating our usage policy.", "code": null}}"#
        ));
        assert!(!blocked(
            r#"{"error": {"code": "invalid_parameter", "message": "Unknown field 'violating our usage policy'"}}"#
        ));
        assert_eq!(
            ProviderError::from_status(
                400,
                br#"{"error": {"code": "invalid_parameter", "message": "Unknown field 'violating our usage policy'"}}"#
            )
            .code,
            "bad_request"
        );
        // A policy code decides before context-window wording in the message, and the
        // context-window code before a policy text.
        assert!(blocked(
            r#"{"error": {"code": "content_policy_violation", "message": "the prompt fits the context window but was blocked"}}"#
        ));
        assert_eq!(
            ProviderError::from_status(
                400,
                br#"{"error": {"code": "context_length_exceeded", "message": "Output blocked by content filtering policy"}}"#
            )
            .code,
            "context_window_exceeded"
        );
        assert!(!ProviderError::from_status(422, b"content_policy_violation").blocked);
        // On a 413 or 422 a policy code decides nothing: the context-window code beside it does.
        for status in [413, 422] {
            assert_eq!(
                ProviderError::from_status(
                    status,
                    br#"{"error": {"code": "content_policy_violation", "innererror": {"code": "context_length_exceeded"}}}"#
                )
                .code,
                "context_window_exceeded"
            );
        }
        assert_eq!(
            ProviderError::from_status(400, b"content_policy_violation").code,
            "bad_request"
        );
    }
}
