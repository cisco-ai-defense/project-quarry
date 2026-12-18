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

//! Provider adapters: the one [`Provider`]
//! interface the engine's model operations reach real providers through, its registry and the
//! built-in adapters.
//!
//! An adapter only maps the provider-neutral [`request::Request`] Quarry builds to its wire
//! format and the reply back to a [`Generation`], [`Classification`] or count, with the usage
//! the provider reported, or to a typed [`error::ProviderError`] with its retry class. Quarry
//! owns everything around it: [`transport::Transport`] builds the request from a call, takes
//! a rate-limit ticket ([`limit`], S-E-29), sends one attempt, and reads the reply with the
//! alias's reader ([`read`], S-E-11 to S-E-16); the scan engine retries (S-E-27), caches by
//! content and shares calls in flight (S-H-8, S-H-19).
//!
//! - [`http`] holds the process's one HTTP client (reqwest on rustls with `graviola`, S-H-38);
//! - [`registry`] builds an alias's adapter by its `adapter:` name, each adapter checking its
//!   own configuration section;
//! - [`auth`] holds the token flows implemented over the shared client: Google Application
//!   Default Credentials and Microsoft Entra ID.

pub mod anthropic;
pub mod auth;
pub mod azure;
#[cfg(feature = "aws")]
pub mod bedrock;
pub mod converse;
pub(crate) mod error;
pub mod gemini;
pub mod http;
pub(crate) mod limit;
pub mod openai;
pub(crate) mod read;
pub mod registry;
pub(crate) mod request;
pub(crate) mod transport;
pub mod vertex;
pub(crate) mod vllm;

use std::future::Future;
use std::pin::Pin;
use std::time::Instant;

use crate::services::effect::ReportedUsage;
use error::ProviderError;
use request::Request;

/// The operations an adapter serves and what its replies can carry, declared when the alias
/// loads, so a rule that needs one it lacks fails to load (S-E-1). `registry::capabilities`
/// is their one owner. Tools and media need no flag yet: the engine's calls carry neither to
/// a provider (`transport`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "one flag per declared capability"
)]
pub struct Capabilities {
    /// `complete`.
    pub complete: bool,
    /// `score` read from the written verdict token (S-E-12, S-E-14).
    pub score: bool,
    /// The first generated token's alternatives with their log-probabilities, which the top
    /// logprobs reader needs (S-E-13).
    pub logprobs: bool,
    /// `classify`: class probabilities per chunk (S-E-5).
    pub classify: bool,
    /// `spans` (S-E-9).
    pub spans: bool,
    /// A remote request count (S-E-38).
    pub count: bool,
}

impl Capabilities {
    /// Why an adapter with these capabilities cannot serve `operation` as `reads_logprobs`
    /// asks, or None when it can.
    #[must_use]
    pub fn lacks(&self, operation: &str, reads_logprobs: bool) -> Option<&'static str> {
        match operation {
            "complete" if !self.complete => Some("serves no completions"),
            "score" if !self.score => Some("serves no scores"),
            "score" if reads_logprobs && !self.logprobs => {
                Some("returns no log-probabilities, which score.output.probabilities reads")
            }
            "classify" if !self.classify => Some("serves no classifications"),
            "spans" if !self.spans => Some("serves no spans"),
            _ => None,
        }
    }
}

/// One generated reply of a chat API, as the readers read it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Generation {
    /// The reply's text: its text parts joined, or None when it holds no text.
    pub text: Option<String>,
    /// The provider's refusal field, when the model filled it.
    pub refusal: Option<String>,
    /// The tool calls the reply made, as OpenAI-shaped objects (`id`, `type`, `function`).
    pub tool_calls: Vec<serde_json::Value>,
    /// Why the reply stopped.
    pub stop: Stop,
    /// The first generated token and its alternatives, when the provider returned them.
    pub first_token: Option<FirstToken>,
}

/// Why a reply stopped, in Quarry's terms of the provider's own reason (S-E-21, S-E-63).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Stop {
    /// It ended (`stop`, `end_turn`, `STOP`) or called tools.
    #[default]
    End,
    /// It was cut at its token budget (`length`, `max_tokens`, `MAX_TOKENS`).
    Budget,
    /// The provider's guardrail stopped it (`content_filter`, `guardrail_intervened`,
    /// `SAFETY`).
    Filtered,
    /// The provider blocked the request before the model answered.
    Blocked,
}

/// The first generated token and its top alternatives.
#[derive(Clone, Debug, PartialEq)]
pub struct FirstToken {
    /// The token generated.
    pub token: Option<String>,
    /// The alternatives: each token's text, when it has one, and its log-probability, when
    /// it is a number.
    pub alternatives: Vec<(Option<String>, Option<f64>)>,
}

/// A classification: one or more chunks, each a vector of class probabilities (S-E-5).
pub type Classification = Vec<Vec<f64>>;

/// What one attempt answered, with the usage the provider reported (S-E-26).
#[derive(Clone, Debug, PartialEq)]
pub struct Answered<T> {
    /// The reply.
    pub value: T,
    /// The tokens it used.
    pub usage: ReportedUsage,
}

impl<T> Answered<T> {
    /// A reply without usage.
    pub fn bare(value: T) -> Answered<T> {
        Answered {
            value,
            usage: ReportedUsage::Missing,
        }
    }
}

/// One attempt in progress: dropping it cancels the attempt.
pub type Answer<T> = Pin<Box<dyn Future<Output = Result<Answered<T>, ProviderError>> + Send>>;

/// Opaque state supplied by the scan that issues a provider call. Downcast the
/// shared value to the application's type. It is never part of a shared reply.
pub type ScanContext = std::sync::Arc<dyn std::any::Any + Send + Sync>;

/// How one attempt is sent under the call's absolute deadline (S-E-27).
#[derive(Clone, Debug, Default)]
pub struct Attempt {
    /// The sender's scan state. A waiter or cache hit makes no provider call.
    /// Use this for accounting or recording response headers and raw replies.
    /// It must not affect the answer, since other scans can reuse it.
    /// A shared call can retry with this state after the sender's scan returns.
    /// Keep its resources valid until the call settles, tolerate late writes,
    /// and never recycle the state for another request.
    pub context: Option<ScanContext>,
    /// The attempt's deadline, or None for an unbounded call.
    pub deadline: Option<Instant>,
}

/// A provider adapter: it maps the request Quarry built to
/// the provider's wire format and the reply back, one attempt per call. An operation its
/// [`Capabilities`] (`registry::capabilities`) lack fails with the typed `unsupported` error,
/// which the load check keeps from ever being asked.
pub trait Provider: Send + Sync {
    /// The adapter's name and version, the endpoint and the upstream model: what, beside the
    /// request, determines the reply (S-H-8). A change to how the adapter builds a request or
    /// reads a reply bumps its version.
    fn identity(&self) -> &str;

    /// The adapter and wire settings that determine shared replies.
    fn shared_identity(&self) -> &str {
        self.identity()
    }

    /// A completion of `request`.
    fn complete(&self, request: &Request, attempt: Attempt) -> Answer<Generation> {
        let _ = (request, attempt);
        unsupported("complete")
    }

    /// A generation of `request` for the score reader, using the request's generation settings
    /// or the transport defaults. The request asks for the first token's alternatives when the
    /// reader reads them.
    fn score(&self, request: &Request, attempt: Attempt) -> Answer<Generation> {
        let _ = (request, attempt);
        unsupported("score")
    }

    /// The class probabilities of `request`'s text.
    fn classify(&self, request: &Request, attempt: Attempt) -> Answer<Classification> {
        let _ = (request, attempt);
        unsupported("classify")
    }

    /// The spans of `request`'s text, as the provider reports them.
    fn spans(&self, request: &Request, attempt: Attempt) -> Answer<serde_json::Value> {
        let _ = (request, attempt);
        unsupported("spans")
    }

    /// The tokens `request` holds, counted by the provider (S-E-38).
    fn count(&self, request: &Request, attempt: Attempt) -> Answer<u64> {
        let _ = (request, attempt);
        unsupported("count")
    }
}

fn unsupported<T: Send + 'static>(operation: &str) -> Answer<T> {
    let error = ProviderError::unsupported(format!("serves no {operation}"));
    Box::pin(std::future::ready(Err(error)))
}
