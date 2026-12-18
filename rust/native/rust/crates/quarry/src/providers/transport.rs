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

//! The scan engine's transport over an adapter: one attempt of a call is its request built
//! from the call (`request`), a rate-limit ticket (S-E-29), the adapter's attempt bounded by
//! the time left before the call's deadline (S-E-27), and the alias's reader over the reply
//! (`read`), with the provider's usage (S-E-26). An attempt builds and sends in its scan's
//! turn (S-H-30). The engine retries, caches and shares.

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::sync::Arc;
use std::task::Poll;
use std::time::Instant;

use super::Answered;
use super::Attempt;
use super::Generation;
use super::Provider;
use super::error::{Delivery, ProviderError};
use super::limit;
use super::limit::Admitted;
use super::limit::Limit;
use super::limit::Refused;
use super::read;
use super::read::Read;
use super::request::Prepared;
use super::request::Request;
use super::request::hosted;
use super::request::scores_nothing;
use super::request::sends_no_request;
use crate::config::ModelConfig;
use crate::config::{RateLimit, TransportConfig};
use crate::extension::builders::AliasBuilders;
use crate::foundation::fault::Refusal;
use crate::foundation::numbers::Int;
use crate::foundation::process::PerProcess;
use crate::services::call::COUNT_BUILT_REQUEST;
use crate::services::call::Call;
use crate::services::direct::RetryBudgets;
use crate::services::effect as service;
use crate::services::effect::Answering;
use crate::services::effect::Reply;
use crate::services::effect::ReportedUsage;
use crate::services::effect::Turn;
use crate::services::value::Value;

/// An upstream model's rate-limit settings; its bucket and semaphore are looked up per attempt,
/// so a forked child takes its own generation's (S-H-35, S-E-29).
#[derive(Clone, Debug)]
pub struct Limited {
    /// The upstream model string (`model`, not the alias).
    pub model: String,
    /// Its `llm_rate_limits` settings.
    pub settings: RateLimit,
}

/// An alias's provider transport.
pub struct Transport {
    adapter: Arc<dyn Provider>,
    alias: Arc<ModelConfig>,
    /// The alias's request settings, resolved at load (PM-20).
    prepared: Arc<Prepared>,
    limit: Limited,
    limiter: Arc<limit::Limiter>,
    native_sends: bool,
    capture: Option<Arc<[reqwest::header::HeaderName]>>,
    retry_budgets: Option<Arc<RetryBudgets>>,
    identity: String,
    classify_identity: String,
    shared_identity: String,
    shared_classify_identity: String,
    /// The remote request counter of a `tokens` section that names a tokenize endpoint, and
    /// the limit of `tokens.model` (S-E-29).
    counter: Option<(Arc<dyn Provider>, Limited)>,
    /// Whether a score reply may not stop at its budget: a reasoning budget or
    /// `score.input.request` sets one a verdict must fit in (S-E-21).
    at_budget_refuses: bool,
}

impl Transport {
    /// The transport of `alias` over `adapter`, sending `model`, under `limit`.
    ///
    /// # Errors
    ///
    /// The alias's settings a request cannot be prepared from (`Prepared::of`).
    pub fn new(
        adapter: Arc<dyn Provider>,
        alias: ModelConfig,
        model: &str,
        limit: Limited,
        counter: Option<(Arc<dyn Provider>, Limited)>,
    ) -> Result<Transport, String> {
        let prepared = Prepared::of(&alias, model).map_err(|error| {
            error
                .cause
                .unwrap_or_else(|| "has settings no request can carry".to_owned())
        })?;
        let mut identity = match &counter {
            Some((counter, _)) => format!("|{}|{}", adapter.identity(), counter.identity()),
            None => format!("|{}", adapter.identity()),
        };
        let mut shared_identity = match &counter {
            Some((counter, _)) => format!(
                "|{}|{}",
                adapter.shared_identity(),
                counter.shared_identity()
            ),
            None => format!("|{}", adapter.shared_identity()),
        };
        // A score without an explicit request no longer sends the old generation defaults.
        if alias
            .score
            .as_ref()
            .is_some_and(|score| score.request.is_none())
        {
            identity.push_str("|score-defaults/2");
            shared_identity.push_str("|score-defaults/2");
        }
        // Only a budget the alias's own `score.input.request` set refuses a reply stopped at it
        // (S-E-12); a reasoning budget's reply is read, since its verdict leads it.
        let at_budget_refuses = alias
            .score
            .as_ref()
            .is_some_and(|score| score.request.is_some());
        Ok(Transport {
            classify_identity: adapter.identity().to_owned(),
            shared_classify_identity: adapter.shared_identity().to_owned(),
            shared_identity,
            adapter,
            alias: Arc::new(alias),
            prepared: Arc::new(prepared),
            limit,
            limiter: Arc::new(limit::Limiter::process_wide()),
            native_sends: false,
            capture: None,
            retry_budgets: None,
            identity,
            counter,
            at_budget_refuses,
        })
    }

    /// Enable physical send accounting for an adapter using Quarry's HTTP transports.
    #[doc(hidden)]
    #[must_use]
    pub fn with_native_sends(mut self) -> Self {
        self.native_sends = true;
        self
    }

    pub(super) fn capture_headers(mut self, names: Vec<reqwest::header::HeaderName>) -> Self {
        if !names.is_empty() {
            self.capture = Some(names.into());
        }
        self
    }

    /// Share the backend's upstream retry budgets.
    #[doc(hidden)]
    #[must_use]
    pub fn with_retry_budgets(mut self, budgets: Arc<RetryBudgets>) -> Self {
        self.retry_budgets = Some(budgets);
        self
    }

    /// Uses the inference backend's limiter for matching upstream models and token counts.
    #[must_use]
    pub fn with_limiter(mut self, limiter: Arc<limit::Limiter>) -> Self {
        self.limiter = limiter;
        self
    }

    /// This transport, building its requests with the builders `host` registered for its
    /// alias (S-E-30); the builders join its result identity.
    #[must_use]
    pub fn with_builders(self, host: AliasBuilders) -> Transport {
        let identity = format!("{}{}", self.identity, host.identity());
        let classify_identity = format!("{}{}", self.classify_identity, host.classify_identity());
        let shared_identity = format!("{}{}", self.shared_identity, host.identity());
        let shared_classify_identity = format!(
            "{}{}",
            self.shared_classify_identity,
            host.classify_identity()
        );
        let prepared = Arc::new((*self.prepared).clone().with_builders(host));
        Transport {
            prepared,
            identity,
            classify_identity,
            shared_identity,
            shared_classify_identity,
            ..self
        }
    }

    fn native_attempt(&self, limit: &Arc<Limit>, turn: &Turn) -> Option<NativeAttempt> {
        self.native_sends.then(|| NativeAttempt {
            budgets: self.retry_budgets.clone(),
            budget_policy: turn.retry_policy().budget,
            transport_config: turn.transport_config(),
            rate_limit: Arc::clone(limit),
            ticket: Cell::new(None),
            retry: turn.is_retry(),
            observer: turn.attempts().clone(),
            capture: self.capture.clone(),
            send: RefCell::new(None),
            redirected: Cell::new(false),
            #[cfg(feature = "aws")]
            headers: Cell::new(None),
        })
    }
}

impl service::Provider for Transport {
    fn observes_admission(&self, _call: &Call) -> bool {
        true
    }

    fn trace_provider(&self) -> (&'static str, &'static str) {
        let adapter = super::registry::route(&self.alias).map_or("other", |route| route.adapter);
        match adapter {
            "openai" => ("openai", "chat"),
            "azure_openai" => ("azure.ai.openai", "chat"),
            "bedrock" => ("aws.bedrock", "chat"),
            "openai_compatible" => ("openai_compatible", "chat"),
            "vllm" => ("vllm", "chat"),
            "anthropic" => ("anthropic", "chat"),
            "gemini" => ("gcp.gemini", "generate_content"),
            "vertex" => ("gcp.vertex_ai", "generate_content"),
            _ => ("other", "chat"),
        }
    }

    fn trace_model(&self, operation: &str) -> Option<&str> {
        match (&self.counter, operation) {
            (Some((_, tokenizer)), "input_tokens" | COUNT_BUILT_REQUEST) => Some(&tokenizer.model),
            _ => Some(&self.prepared.model),
        }
    }

    fn shared_completion_schema(&self) -> Option<&crate::services::json::Json> {
        self.prepared.schema.as_ref()
    }

    fn sends_message_parts(&self, operation: &str) -> bool {
        self.prepared.sends_message_parts(operation)
    }

    fn call(&self, call: &Call) -> Answering {
        self.call_until(call, None, Turn::default())
    }

    fn identity(&self) -> &str {
        &self.identity
    }

    fn classify_identity(&self) -> &str {
        &self.classify_identity
    }

    fn shared_identity(&self) -> &str {
        &self.shared_identity
    }

    fn shared_classify_identity(&self) -> &str {
        &self.shared_classify_identity
    }

    fn completion_identity(&self, shared: bool) -> Option<&str> {
        Some(if shared {
            self.adapter.shared_identity()
        } else {
            self.adapter.identity()
        })
    }

    fn flattens_message_lists(&self) -> bool {
        true
    }

    fn uses_message_wire_builder(&self) -> bool {
        true
    }

    /// Whether the score builder receives empty text for null message content.
    fn normalizes_score_null(&self) -> bool {
        !self.prepared.hosts("score")
    }

    fn reads_heads(&self) -> bool {
        true
    }

    fn sends_nothing(&self, call: &Call) -> bool {
        sends_no_request(call, &self.prepared)
    }

    fn call_until(&self, call: &Call, deadline: Option<Instant>, mut turn: Turn) -> Answering {
        let name = Arc::clone(&call.service);
        if expired(deadline) {
            return Box::pin(std::future::ready(deadline_reply(&name)));
        }
        let op = call.op;
        let counts_remotely = self.counter.is_some();
        // A host's builder runs in the attempt, off the thread that starts the call (S-E-30).
        let building = if self.prepared.hosts(call.op) {
            Err(call.clone())
        } else {
            match prebuilt(call, &self.prepared, counts_remotely, deadline) {
                Ok(request) => Ok(request),
                Err(reply) => return Box::pin(std::future::ready(*reply)),
            }
        };
        let (adapter, limited) = match (&self.counter, call.op) {
            (Some((counter, limited)), "input_tokens" | COUNT_BUILT_REQUEST) => {
                (Arc::clone(counter), limited)
            }
            _ => (Arc::clone(&self.adapter), &self.limit),
        };
        let limit = self.limiter.for_model(&limited.model, &limited.settings);
        let alias = Arc::clone(&self.alias);
        let prepared = Arc::clone(&self.prepared);
        let at_budget_refuses = self.at_budget_refuses;
        let deadline_name = Arc::clone(&name);
        let native = self.native_attempt(&limit, &turn);
        let work = async move {
            turn.wait().await;
            if expired(deadline) {
                return deadline_reply(&name);
            }
            let request = match built(building, &prepared, counts_remotely).await {
                Ok(request) => request,
                Err(reply) => return (*reply).unwrap_or_else(|error| failed(&error, op, &name)),
            };
            let admission = match admitted(&limit, deadline, &mut turn).await {
                Ok(admitted) => admitted,
                Err(Refused::PastDeadline) => return deadline_reply(&name),
            };
            let _ = NATIVE_ATTEMPT.try_with(|attempt| attempt.ticket.set(admission.ticket));
            if expired(deadline) {
                return deadline_reply(&name);
            }
            let attempt = Attempt {
                deadline,
                context: turn.attempts().context().cloned(),
            };
            let read = match op {
                "score" => {
                    let result = begun(|| adapter.score(&request, attempt), &mut turn).await;
                    return result
                        .and_then(|answered| score_reply(answered, &alias, at_budget_refuses))
                        .unwrap_or_else(|error| failed(&error, op, &name));
                }
                "complete" => begun(|| adapter.complete(&request, attempt), &mut turn)
                    .await
                    .map(|answered| {
                        let value =
                            match read::completion(&answered.value, prepared.schema.as_ref()) {
                                Read::Value(message) => {
                                    Value::Json(message, crate::services::value::Place::Built)
                                }
                                Read::Refused(check) => Refusal::value(check),
                            };
                        (value, answered.usage)
                    }),
                "classify" => {
                    return begun(|| adapter.classify(&request, attempt), &mut turn)
                        .await
                        .and_then(|a| checked(a.usage).map(|u| Reply::classification(&a.value, u)))
                        .unwrap_or_else(|error| failed(&error, op, &name));
                }
                "input_tokens" | COUNT_BUILT_REQUEST => {
                    begun(|| adapter.count(&request, attempt), &mut turn)
                        .await
                        .and_then(|answered| {
                            let count = i64::try_from(answered.value).map_err(|_| {
                                ProviderError::invalid_output(
                                    "returned a token count past the integer range",
                                )
                            })?;
                            Ok((Value::Int(Int::Small(count)), answered.usage))
                        })
                }
                other => Err(ProviderError::unsupported(format!(
                    "cannot serve {other}() through a provider adapter"
                ))),
            };
            match read.and_then(|(value, usage)| Ok((value, checked(usage)?))) {
                Ok((value, usage)) => Reply::value(value, usage),
                Err(error) => failed(&error, op, &name),
            }
        };
        Box::pin(serve_attempt(deadline, native, deadline_name, work))
    }
}

async fn serve_attempt(
    deadline: Option<Instant>,
    native: Option<NativeAttempt>,
    name: Arc<str>,
    work: impl Future<Output = Reply>,
) -> Reply {
    let work = before_deadline(deadline, work);
    if let Some(native) = native {
        NATIVE_ATTEMPT
            .scope(native, async {
                work.await.unwrap_or_else(|_| deadline_reply(&name))
            })
            .await
    } else {
        work.await
            .unwrap_or_else(|_| Reply::past_deadline(format!("Inference model '{name}' timed out")))
    }
}

fn prebuilt(
    call: &Call,
    prepared: &Prepared,
    counts_remotely: bool,
    deadline: Option<Instant>,
) -> Result<Arc<Request>, Box<Reply>> {
    let request = Request::built(call, prepared);
    if expired(deadline) {
        return Err(Box::new(deadline_reply(&call.service)));
    }
    let failed_call = |error| failed(&error, call.op, &call.service);
    let request = request.map_err(|error| Box::new(failed_call(error)))?;
    if let Some(reply) = unsent(call, &request, prepared, counts_remotely) {
        return Err(Box::new(reply.unwrap_or_else(failed_call)));
    }
    Ok(request)
}

fn score_reply(
    answered: Answered<Generation>,
    alias: &ModelConfig,
    at_budget_refuses: bool,
) -> Result<Reply, ProviderError> {
    let config = alias
        .score
        .as_ref()
        .ok_or_else(|| ProviderError::configuration("has no score configuration"))?;
    let usage = checked(answered.usage)?;
    // The core reader reports malformed verdicts as format refusals, with the reply's
    // validated usage attached (S-E-14).
    let read = read::score(&answered.value, config, at_budget_refuses);
    Ok(match read {
        Read::Value((score, note)) => Reply::value(Value::Float(score), usage).with_note(note),
        Read::Refused(check) => Reply::value(Refusal::value(check), usage),
    })
}

static STANDALONE_RETRY_BUDGETS: PerProcess<quarry_retry::Retrier> = PerProcess::new();

struct NativeAttempt {
    budgets: Option<Arc<RetryBudgets>>,
    budget_policy: quarry_retry::BudgetPolicy,
    transport_config: TransportConfig,
    rate_limit: Arc<Limit>,
    ticket: Cell<Option<Instant>>,
    retry: bool,
    observer: service::AttemptObserver,
    capture: Option<Arc<[reqwest::header::HeaderName]>>,
    send: RefCell<Option<ModelSend>>,
    redirected: Cell<bool>,
    #[cfg(feature = "aws")]
    headers: Cell<Option<super::http::RetryHeaders>>,
}

struct ModelSend {
    guard: service::AttemptGuard,
    first: Option<quarry_retry::Endpoint>,
    unsent: bool,
}

impl Drop for ModelSend {
    fn drop(&mut self) {
        if !self.unsent
            && let Some(endpoint) = &self.first
        {
            endpoint.deposit();
        }
    }
}

tokio::task_local! {
    static NATIVE_ATTEMPT: NativeAttempt;
}

pub(super) fn default_completion_tokens() -> u64 {
    let settings = crate::config::shipped("transport");
    settings
        .get("default_completion_tokens")
        .and_then(crate::config::Node::as_i64)
        .and_then(|tokens| u64::try_from(tokens).ok())
        .filter(|tokens| *tokens > 0)
        .expect("valid shipped provider completion budget")
}

pub(super) fn transport_config() -> TransportConfig {
    NATIVE_ATTEMPT
        .try_with(|attempt| attempt.transport_config)
        .unwrap_or_default()
}

pub(super) fn begin_model_send(url: &reqwest::Url) -> Result<(), ProviderError> {
    NATIVE_ATTEMPT
        .try_with(|attempt| {
            // Only the origin and deployment path identify the upstream.
            let key = Arc::from(format!(
                "{}{}",
                url.origin().ascii_serialization(),
                url.path()
            ));
            let budget = match &attempt.budgets {
                Some(budgets) => budgets.endpoint(key, attempt.budget_policy),
                None => STANDALONE_RETRY_BUDGETS
                    .get(quarry_retry::Retrier::default)
                    .endpoint(key, attempt.budget_policy),
            };
            if attempt.retry && !budget.withdraw() {
                if let Some(ticket) = attempt.ticket.take() {
                    attempt.rate_limit.return_ticket(ticket);
                }
                return Err(ProviderError::denied());
            }
            *attempt.send.borrow_mut() = Some(ModelSend {
                guard: attempt.observer.start_native(),
                first: (!attempt.retry).then_some(budget),
                unsent: false,
            });
            Ok(())
        })
        .unwrap_or(Ok(()))
}

/// Capture only explicitly selected model response fields, even on failed attempts.
pub(super) fn record_headers(headers: &reqwest::header::HeaderMap) {
    let _ = NATIVE_ATTEMPT.try_with(|attempt| {
        let Some(names) = &attempt.capture else {
            return;
        };
        let send = attempt.send.borrow();
        let Some(usage) = send.as_ref().and_then(|send| send.guard.usage()) else {
            return;
        };
        let mut selected = service::ResponseHeaders::new();
        for name in names.iter() {
            for value in headers.get_all(name) {
                if let Ok(text) = value.to_str() {
                    selected
                        .entry(name.to_string())
                        .or_default()
                        .push(text.to_owned());
                }
            }
        }
        if !selected.is_empty() {
            usage.capture(selected);
        }
    });
}

fn did_send() -> bool {
    NATIVE_ATTEMPT
        .try_with(|attempt| {
            attempt
                .send
                .borrow()
                .as_ref()
                .is_some_and(|send| !send.unsent)
        })
        .unwrap_or(false)
}

pub(super) fn note_unsent() {
    let _ = NATIVE_ATTEMPT.try_with(|attempt| {
        if let Some(send) = attempt.send.borrow_mut().as_mut() {
            send.unsent = true;
            send.guard.note_unsent();
        }
    });
}

pub(super) fn note_redirect() {
    let _ = NATIVE_ATTEMPT.try_with(|attempt| {
        if did_send() {
            attempt.redirected.set(true);
        }
    });
}

pub(super) fn was_redirected() -> bool {
    NATIVE_ATTEMPT
        .try_with(|attempt| attempt.redirected.get())
        .unwrap_or(false)
}

#[cfg(feature = "aws")]
pub(super) fn note_retry_headers(headers: super::http::RetryHeaders) {
    let _ = NATIVE_ATTEMPT.try_with(|attempt| attempt.headers.set(Some(headers)));
}

#[cfg(feature = "aws")]
pub(super) fn retry_headers() -> Option<super::http::RetryHeaders> {
    NATIVE_ATTEMPT
        .try_with(|attempt| attempt.headers.get())
        .ok()
        .flatten()
}

tokio::task_local! {
    static ATTEMPT_USAGE: crate::services::effect::AttemptUsage;
}

pub(super) fn records_input() -> bool {
    ATTEMPT_USAGE.try_with(|_| ()).is_ok()
        || NATIVE_ATTEMPT
            .try_with(|attempt| attempt.observer.accounts_usage())
            .unwrap_or(false)
}

/// Records a verified input count even if the attempt later fails to decode or deliver.
pub(super) fn record_input(read: impl FnOnce() -> Option<crate::services::effect::UsageCount>) {
    let mut read = Some(read);
    let mut record = |usage: Option<&service::AttemptUsage>| {
        if let Some(usage) = usage
            && let Some(count) = read.take().and_then(|read| read())
        {
            usage.input(&count);
        }
    };
    let _ = ATTEMPT_USAGE.try_with(|usage| record(Some(usage)));
    let _ = NATIVE_ATTEMPT.try_with(|attempt| {
        record(
            attempt
                .send
                .borrow()
                .as_ref()
                .and_then(|send| send.guard.usage()),
        );
    });
}

fn expired(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|at| tokio::time::Instant::now() >= at.into())
}

pub(super) async fn before_deadline<F: Future>(
    deadline: Option<Instant>,
    work: F,
) -> Result<F::Output, Refused> {
    let Some(deadline) = deadline else {
        return Ok(work.await);
    };
    let mut work = std::pin::pin!(work);
    let checked = std::future::poll_fn(|context| {
        if expired(Some(deadline)) {
            return std::task::Poll::Ready(Err(Refused::PastDeadline));
        }
        let result = work.as_mut().poll(context);
        if expired(Some(deadline)) {
            return std::task::Poll::Ready(Err(Refused::PastDeadline));
        }
        result.map(Ok)
    });
    tokio::time::timeout_at(deadline.into(), checked)
        .await
        .map_err(|_| Refused::PastDeadline)?
}

/// Bounds a native adapter stage with the same clock as the transport. The enclosing
/// transport converts elapsed logical deadlines before the engine sees an adapter error.
pub(super) async fn within_attempt<T>(
    deadline: Option<Instant>,
    work: impl Future<Output = Result<T, ProviderError>>,
) -> Result<T, ProviderError> {
    before_deadline(deadline, work)
        .await
        .map_err(|_| ProviderError::timeout())?
}

fn deadline_reply(alias: &str) -> Reply {
    Reply {
        unsent: NATIVE_ATTEMPT.try_with(|_| !did_send()).unwrap_or(true),
        ..Reply::past_deadline(format!("Inference model '{alias}' timed out"))
    }
}

/// An attempt's rate-limit ticket under `limit` by `deadline` (S-E-29), taken in `turn`: a
/// ticket that must wait passes the turn first, so a rate-limited call never holds back the
/// calls of its scan started after it (S-H-30).
///
/// # Errors
///
/// [`Refused::PastDeadline`] when the ticket frees only after `deadline`.
pub async fn admitted(
    limit: &Limit,
    deadline: Option<Instant>,
    turn: &mut Turn,
) -> Result<Admitted, Refused> {
    let mut admitting = std::pin::pin!(limit.admit(deadline));
    match polled(admitting.as_mut()).await {
        Poll::Ready(admitted) => admitted,
        Poll::Pending => {
            let _waiting = turn.trace_wait(crate::services::telemetry::Wait::RateLimit);
            turn.started();
            admitting.await
        }
    }
}

/// The adapter's `answer`, asked for and polled once in `turn` before the turn passes, so the
/// calls of a scan reach the adapter, and start on the wire, in admission order (S-H-30).
async fn begun<T, F>(
    send: impl FnOnce() -> F,
    turn: &mut Turn,
) -> Result<Answered<T>, ProviderError>
where
    F: Future<Output = Result<Answered<T>, ProviderError>>,
{
    let mut attempt = NATIVE_ATTEMPT
        .try_with(|_| ())
        .is_err()
        .then(|| turn.attempts().start());
    let _model = turn.trace_wait(crate::services::telemetry::Wait::Model);
    let work = async {
        let mut answer = std::pin::pin!(send());
        let now = polled(answer.as_mut()).await;
        turn.started();
        let result = match now {
            Poll::Ready(answered) => answered,
            Poll::Pending => answer.await,
        };
        record_input(|| result.as_ref().ok()?.usage.input());
        result
    };
    let result = match attempt.as_mut().and_then(service::AttemptGuard::take_usage) {
        Some(usage) => ATTEMPT_USAGE.scope(usage, work).await,
        None => work.await,
    };
    if let Some(attempt) = attempt {
        attempt.finish();
    }
    result
}

/// One poll of `future`: its output when ready, else `Pending`, with its waker registered.
async fn polled<F: Future>(mut future: std::pin::Pin<&mut F>) -> Poll<F::Output> {
    std::future::poll_fn(|context| Poll::Ready(future.as_mut().poll(context))).await
}

/// The request an attempt sends: `building`'s, or the one a host's builder builds for its
/// call; else the reply of a call that sends none, or the builder's failure.
///
/// # Errors
///
/// The reply of a call no request is sent for ([`unsent`]), or the builder's failure, boxed:
/// a reply is large beside a request.
pub async fn built(
    building: Result<Arc<Request>, Call>,
    prepared: &Arc<Prepared>,
    counts_remotely: bool,
) -> Result<Arc<Request>, Box<Result<Reply, ProviderError>>> {
    let call = match building {
        Ok(request) => return Ok(request),
        Err(call) => call,
    };
    let request = match call.built.request() {
        Some(request) => request,
        None => hosted(call.clone(), Arc::clone(prepared))
            .await
            .map(Arc::new),
    }
    .map_err(|error| Box::new(Err(error)))?;
    match unsent(&call, &request, prepared, counts_remotely) {
        Some(reply) => Err(Box::new(reply)),
        None => Ok(request),
    }
}

/// The reply of a call no request is sent for, when it is one: a classification whose input
/// builder renders no text, and a score whose builder reads no text of its input
/// ([`scores_nothing`]), have no value and bill nothing ([`Reply::unsent`], S-E-3); a
/// text's count on an alias that counts only remotely fails with `token_count_unavailable`,
/// since a tokenize endpoint counts requests only (S-E-8, S-E-38).
#[must_use]
pub fn unsent(
    call: &Call,
    request: &Request,
    prepared: &Prepared,
    counts_remotely: bool,
) -> Option<Result<Reply, ProviderError>> {
    if request.text.as_deref() == Some("") || scores_nothing(call, prepared) {
        return Some(Ok(Reply::unsent()));
    }
    if call.op == "input_tokens" && counts_remotely && counts_a_text(call) {
        return Some(Err(ProviderError::caused(
            "token_count_unavailable",
            "counts tokens only through a tokenize endpoint, which counts requests, not texts",
        )));
    }
    None
}

/// Whether an `input_tokens` call counts a text (a literal, a `text_ref` variable or a text
/// parameter) rather than messages (S-E-8).
#[must_use]
pub fn counts_a_text(call: &Call) -> bool {
    matches!(call.input, crate::services::call::Payload::Text(_))
}

/// The reply of an `op` call of the alias `name` that failed with `error`. A request the
/// provider's guardrail blocked is a score's or completion's refusal `request_blocked`
/// (S-E-21); on another operation it stays a failure.
fn failed(error: &ProviderError, op: &str, name: &str) -> Reply {
    if error.blocked && matches!(op, "score" | "complete") {
        return Reply::value(Refusal::value("request_blocked"), None);
    }
    failure(error, name)
}

/// The reply of a call of the alias `name` that failed with `error`, carrying the cause
/// Quarry stated, if any, for a retry-exhaustion message to name (S-E-25).
#[must_use]
pub fn failure(error: &ProviderError, name: &str) -> Reply {
    if error.application.is_some() {
        return Reply {
            cause: error.cause.as_deref().map(Arc::from),
            ..Reply::with_fault(error.fault(name), false)
        };
    }
    let reply = Reply {
        unsent: NATIVE_ATTEMPT
            .try_with(|_| !did_send())
            .unwrap_or_else(|_| error.delivery.unsent()),
        ..Reply::model_failure(error.code, name, &error.reason(), error.retryable())
    };
    if error.delivery == Delivery::Unsent {
        reply
    } else {
        reply.with_native_retry(service::NativeRetry {
            replay_safe: error.delivery.replay_safe(),
            suppressed: error.retry_suppressed,
            hint: error.retry_hint,
            budget_denied: error.delivery == Delivery::BudgetDenied,
        })
    }
}

/// The usage a reply reported (S-E-26), or its typed validation failure.
fn checked(usage: ReportedUsage) -> Result<ReportedUsage, ProviderError> {
    usage.checked().map_err(ProviderError::invalid_output)
}
