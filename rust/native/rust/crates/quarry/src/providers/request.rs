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

//! The provider-neutral request: the messages, tools and
//! settings Quarry built from a call with the alias's builder, as Chat Completions messages
//! (`role`, `content` as text or parts, `tool_calls`, `tool_call_id`), which each adapter maps
//! to its own wire format.
//!
//! A score request is rendered by the alias's score builder (S-E-30, S-E-31); a completion
//! request is the messages as `complete` sends them (S-E-7); a classification sends one text an
//! input builder rendered, or the messages; a remote count sends the messages (S-E-38).

use crate::foundation::failure_type::FailureType;
use std::collections::BTreeMap;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::OnceLock;

use minijinja::value::Value as Template;
use minijinja::value::ValueKind;

use super::error::ProviderError;
use crate::config::ModelConfig;
use crate::config::ScoreConfig;
use crate::engine::call::empty_input_item;
use crate::eval::value::TextBytes;
use crate::extension::builders::AliasBuilders;
use crate::extension::builders::ApplicationMessages;
use crate::extension::builders::ScoreMessages;
use crate::foundation::fault::Fault;
use crate::foundation::process::PerProcess;
use crate::services::call::COUNT_BUILT_REQUEST;
use crate::services::call::Call;
use crate::services::call::CallKey;
use crate::services::call::Payload;
use crate::services::call::WireCall;
use crate::services::call::item_text;
use crate::services::call::item_wire_content;
use crate::services::conversation::Input;
use crate::services::conversation::Part as InputPart;
use crate::services::conversation::RawCallId;
use crate::services::conversation::media_part_fault;
use crate::services::json::Json;
use crate::services::json::JsonString;
use crate::services::value::Place;
use crate::services::value::Value;
use crate::services::value::WindowCut;
use crate::services::value::WindowPayload;
use crate::template::builders::Builders;
use crate::template::builders::Rendering;
use crate::template::builders::require_inline;
use crate::template::completion::completion_messages;
use crate::template::completion::wire_sent_as_is;
use crate::template::pyjinja::py_isspace;
use crate::template::pyrandom;

/// Inference operations with configurable scheduling estimates.
pub(crate) const COSTS: &[&str] = &[
    "model.score",
    "model.classify",
    "model.complete",
    "model.spans",
];

/// The alternatives a score request asks for when its reader reads them (S-E-13), as
/// `LiteLLMAdapter.score` asks.
pub const TOP_LOGPROBS: u8 = 20;

/// What one call sends, before an adapter writes it in its wire format.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    /// The upstream model the alias names, as the adapter sends it.
    pub model: String,
    /// The messages, in Chat Completions shape.
    pub messages: Vec<Json>,
    /// The original messages from an application score builder, for its application adapter.
    pub application_messages: Option<ApplicationMessages>,
    /// The tool definitions, in Chat Completions shape (S-E-10).
    pub tools: Vec<Json>,
    /// The one text a classify or span input builder rendered.
    pub text: Option<TextBytes>,
    /// The generation settings.
    pub settings: Settings,
}

/// How a generation is asked for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settings {
    /// The reply's token budget, when the operation sets one.
    pub max_tokens: Option<u64>,
    /// The sampling temperature, when set outside a native request.
    pub temperature: Option<f64>,
    /// How many alternatives of each generated token to return, when the reader reads them.
    pub top_logprobs: Option<u8>,
    /// The JSON schema a completion's content must follow (S-E-16).
    pub response_schema: Option<Json>,
    /// `score.input.request`, merged as written into the adapter's own request body in place
    /// of the budget and temperature (S-E-63).
    pub native: Option<BTreeMap<String, Json>>,
}

/// What an alias's requests take from its configuration, resolved once when the policy loads
/// (PM-20): the upstream model, the completion's response schema, and the score builder's
/// settings, boundary and first answer tokens.
#[derive(Clone, Debug)]
pub struct Prepared {
    /// The upstream model as the adapter sends it.
    pub model: String,
    /// The completion's exact schema, shared by transport and response validation.
    pub schema: Option<Json>,
    score: Option<PreparedScore>,
    classify_builder: Option<String>,
    pub(crate) indexed_messages: bool,
    /// The builders the host registered in place of built-in ones (S-E-30).
    host: AliasBuilders,
}

#[derive(Clone, Debug)]
struct PreparedScore {
    builder: String,
    extension_builder: Option<&'static crate::extension::Builder>,
    boundary: String,
    positive: String,
    negative: String,
    reasoning: bool,
    sample: Option<crate::config::SampleTemplate>,
    settings: Settings,
    counted: bool,
}

impl Prepared {
    pub(crate) fn counts_score_source_text(&self) -> bool {
        self.score
            .as_ref()
            .and_then(|score| score.extension_builder)
            .is_some_and(|builder| builder.count_score_source_text)
    }

    /// The host builder that renders a classify or spans input for a local read.
    #[must_use]
    pub(crate) fn placement_builder(
        &self,
        spans: bool,
    ) -> Option<&Arc<dyn crate::extension::builders::TextBuilder>> {
        if spans {
            self.host.spans.as_ref()
        } else {
            self.host.classify.as_ref()
        }
    }

    /// The settings of alias `alias`, which sends `model`.
    ///
    /// # Errors
    ///
    /// `configuration` for a response schema that is not JSON or a boundary seed that is not
    /// an integer.
    pub fn of(alias: &ModelConfig, model: &str) -> Result<Prepared, ProviderError> {
        let schema = alias
            .complete
            .as_ref()
            .and_then(|c| c.response_schema.as_deref())
            .map(|schema| {
                Json::parse(schema, false)
                    .map(|schema| sorted_fields(&schema))
                    .map_err(|error| {
                        ProviderError::configuration(format!(
                            "has a response_schema that is not JSON: {error}"
                        ))
                    })
            })
            .transpose()?;
        let score = match &alias.score {
            Some(score) => {
                let boundary =
                    pyrandom::boundary_of_decimal(&score.boundary_seed).ok_or_else(|| {
                        ProviderError::configuration(
                            "has a boundary_seed that is not an integer".to_owned(),
                        )
                    })?;
                let first = |tokens: Option<&crate::config::AnswerTokens>| {
                    tokens
                        .and_then(|tokens| tokens.tokens().first().map(|token| (*token).to_owned()))
                        .unwrap_or_default()
                };
                Some(PreparedScore {
                    builder: score.message_builder.clone(),
                    extension_builder: crate::extension::builder(&score.message_builder),
                    boundary,
                    positive: first(score.positive_token.as_ref()),
                    negative: first(score.negative_token.as_ref()),
                    reasoning: score.reasoning_max_tokens.is_some(),
                    sample: score.sample_template.clone(),
                    settings: score_settings(score)?,
                    counted: score.max_input_tokens.is_some(),
                })
            }
            None => None,
        };
        let adapter = crate::extension::adapter(&alias.adapter);
        Ok(Prepared {
            model: model.to_owned(),
            schema,
            score,
            classify_builder: alias
                .classify
                .as_ref()
                .and_then(|c| c.input_builder.clone()),
            indexed_messages: adapter.is_some_and(|adapter| adapter.indexed_messages),
            host: AliasBuilders::default(),
        })
    }

    /// These settings, building with the builders `host` registered for the alias.
    #[must_use]
    pub fn with_builders(self, host: AliasBuilders) -> Prepared {
        Prepared { host, ..self }
    }

    /// Whether the operation's request or registered builder reads message content parts.
    #[must_use]
    pub fn sends_message_parts(&self, operation: &str) -> bool {
        shape(operation, self) != Shape::Text
    }

    /// Whether a score's prompt is two texts, each counted alone toward
    /// `score.input.max_input_tokens` (S-E-24).
    #[must_use]
    pub fn prompt_is_texts(&self) -> bool {
        self.score
            .as_ref()
            .is_some_and(|score| crate::config::text_pair(&score.builder))
    }

    /// Whether a host's builder builds the requests of operation `op` (S-E-30): such a
    /// request is built by [`hosted`] in the attempt's turn (S-H-30), never on the thread that
    /// starts the call.
    #[must_use]
    pub fn hosts(&self, op: &str) -> bool {
        match op {
            "score" => self.host.score.is_some(),
            "classify" => self.host.classify.is_some(),
            _ => false,
        }
    }
}

/// The request `call` sends under `prepared` when a host's builder builds it
/// ([`Prepared::hosts`]): built on the effects runtime's blocking threads, so no engine pool
/// thread and no scan lock waits while the builder runs or waits for its interpreter, and the
/// attempt that awaits it, in its turn, is bounded by the call's deadline (S-E-27, S-E-30,
/// S-H-30).
///
/// # Errors
///
/// As [`Request::of`]; `internal` when the builder's thread panicked.
pub async fn hosted(call: Call, prepared: Arc<Prepared>) -> Result<Request, ProviderError> {
    let built =
        crate::extension::builders::blocking(&tokio::runtime::Handle::current(), move || {
            Request::of(&call, &prepared)
        });
    built.await.unwrap_or_else(|_| {
        Err(ProviderError::caused(
            "internal",
            "failed: the thread that ran its host builder panicked",
        ))
    })
}

/// The position of an operation's `tools=` argument among a call's arguments after its model
/// input (S-E-4, S-E-5, S-E-7, S-E-8): after the constitution of a score, none for spans,
/// whose argument is the threshold its adapter decodes with (S-E-9), first otherwise.
#[must_use]
pub fn tools_position(op: &str) -> Option<usize> {
    match op {
        "spans" => None,
        "score" => Some(1),
        _ => Some(0),
    }
}

/// Whether a call's argument sends nothing: absent, null, or an empty list (a `tools` surface
/// of a conversation without tools).
#[must_use]
pub fn sends_nothing(arg: Option<&Payload>) -> bool {
    match arg {
        None | Some(Payload::Null) => true,
        Some(Payload::List(items)) => items.is_empty(),
        Some(_) => false,
    }
}

/// A score's validated prompt and settings. A registered builder can identify the source
/// parts it forwarded. Other builders are checked against the source messages here.
fn score_request(
    prepared: &Prepared,
    call: &Call,
    tools_at: usize,
    messages: &[Json],
) -> Result<(ScoreMessages, Settings), ProviderError> {
    let score = prepared
        .score
        .as_ref()
        .ok_or_else(|| ProviderError::configuration("has no score configuration".to_owned()))?;
    let Some(Payload::Text(constitution)) = call.args.first() else {
        return Err(ProviderError::invalid_input(
            "was asked for a score without a constitution text",
        ));
    };
    let host = prepared.host.score.as_ref();
    // A score's tools reach the request through its builder, which renders them as data
    // (S-E-31).
    if host.is_none()
        && !sends_nothing(call.args.get(tools_at))
        && crate::config::counts_texts(&score.builder)
    {
        return Err(ProviderError::configuration(format!(
            "has score builder '{}', which reads each message's role and text and no tools: \
             score without tools",
            score.builder
        )));
    }
    let tools = builder_tools(call.args.get(tools_at))?;
    let prompt = match host {
        Some(builder) => {
            let mut prompt = builder.build_from_messages(
                constitution,
                messages,
                &format!("[{}]", tools.join(", ")),
                &score.boundary,
            )?;
            if let Some(fault) = prompt
                .messages
                .iter()
                .find_map(|message| message.fault(127))
            {
                return Err(ProviderError::configuration(format!(
                    "has score builder '{}', which returned messages whose values {}",
                    score.builder,
                    fault.describe(),
                )));
            }
            prompt.messages = prompt.messages.iter().map(sorted_fields).collect();
            prompt
        }
        None => score_messages(score, constitution, messages, &tools)?.into(),
    };
    let source = if host.is_some_and(|builder| builder.checks_source_media()) {
        &[]
    } else {
        messages
    };
    check_score_media(source, &prompt.messages)?;
    Ok((prompt, score.settings.clone()))
}

/// Messages as one JSON array text, each message's keys in the conversation's order.
pub(crate) fn messages_text(messages: &[Json]) -> String {
    let mut text = String::from("[");
    for (index, message) in messages.iter().enumerate() {
        if index > 0 {
            text.push_str(", ");
        }
        write_message(message, &mut text);
    }
    text.push(']');
    text
}

/// The values of a score builder's source messages in their written field order. The
/// ordered objects share their immutable strings with the source messages.
#[must_use]
pub fn ordered_score_source(messages: &[Json]) -> Json {
    fn ordered(value: &Json, order: &[&str]) -> Json {
        match value {
            Json::Object(entries) => Json::object(message_fields(entries, order).into_iter().map(
                |(key, value)| {
                    (
                        key.clone(),
                        ordered(value, message_field_order(&key.text, order)),
                    )
                },
            )),
            Json::Array(items) => {
                Json::Array(items.iter().map(|item| ordered(item, order)).collect())
            }
            value => value.clone(),
        }
    }

    Json::Array(
        messages
            .iter()
            .map(|message| ordered(message, &MESSAGE_FIELDS))
            .collect(),
    )
}

/// Only registered classifier builders can observe conversation positions.
fn classifier_messages_text(
    mut messages: Vec<Json>,
    positions: &[(usize, usize)],
) -> Result<String, ProviderError> {
    for &(at, index) in positions {
        let message = messages.get_mut(at).ok_or_else(|| {
            ProviderError::caused("internal", "could not place a classifier builder's message")
        })?;
        let fields = message.as_object().ok_or_else(|| {
            ProviderError::caused("internal", "could not place a classifier builder's message")
        })?;
        *message = Json::object(fields.iter().cloned().chain([(
            JsonString::from("message_index"),
            Json::Int(crate::foundation::numbers::Int::from_words(
                false,
                &[index as u64],
            )),
        )]));
    }
    Ok(messages_text(&messages))
}

/// A completion's (or a request count's) messages: as written, each object's keys in the
/// conversation's order, so a quoted record keeps them in that order (S-E-7).
fn completion_request(messages: &[Json]) -> Result<Vec<Json>, ProviderError> {
    if wire_sent_as_is(messages) {
        return Ok(messages.to_vec());
    }
    let values = wire_message_templates(messages)?;
    let sent = completion_messages(&values)
        .map_err(|error| ProviderError::invalid_input(error.to_string()))?;
    sent.iter().map(json_of).collect()
}

/// Built-in score and completion builders read the same ordered message values.
fn wire_message_templates(messages: &[Json]) -> Result<Vec<Template>, ProviderError> {
    messages
        .iter()
        .map(|message| message_template(message, &MESSAGE_FIELDS, 1))
        .collect()
}

/// The template's wire view, with the same key order as the written message and with
/// the immutable strings shared instead of being copied through serialized JSON.
fn message_template(value: &Json, order: &[&str], depth: usize) -> Result<Template, ProviderError> {
    let unreadable = |error: &str| {
        ProviderError::invalid_input(format!("holds a value a builder cannot read: {error}"))
    };
    if depth > 1000 {
        return Err(unreadable("too deep"));
    }
    Ok(match value {
        Json::Object(entries) => Template::from_pairs(
            message_fields(entries, order)
                .into_iter()
                .map(|(key, value)| {
                    let next = message_field_order(&key.text, order);
                    Ok((
                        Template::from(key.text.as_arc()),
                        message_template(value, next, depth + 1)?,
                    ))
                })
                .collect::<Result<Vec<_>, ProviderError>>()?,
        ),
        Json::Array(items) => Template::from(
            items
                .iter()
                .map(|value| message_template(value, order, depth + 1))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        value => crate::template::pyjson::json_template(value)
            .map_err(|error| unreadable(&error.message))?,
    })
}

impl Request {
    /// The request `call` sends under `prepared`, its alias's preparation: built by
    /// [`Request::of`] once per call, however many times the engine and the call's attempts
    /// ask for it, so the check before admission ([`sends_no_request`]) and every attempt
    /// share one rendering. A call is built only under its own alias's preparation.
    ///
    /// # Errors
    ///
    /// As [`Request::of`].
    pub fn built(call: &Call, prepared: &Prepared) -> Result<Arc<Request>, ProviderError> {
        let counted_score =
            call.op == "score" && prepared.score.as_ref().is_some_and(|score| score.counted);
        call.built
            .prepare(counted_score, || Request::of(call, prepared).map(Arc::new))
    }

    /// The request `call` sends under the alias's prepared settings `prepared`.
    ///
    /// # Errors
    ///
    /// `invalid_input` for an input the operation cannot send, `configuration` for a builder
    /// that refuses the alias's settings, and the typed `unsupported` error for an operation
    /// no provider request serves or an argument past the tools, which no provider request
    /// carries.
    pub fn of(call: &Call, prepared: &Prepared) -> Result<Request, ProviderError> {
        // A spans call's one argument, its threshold, reaches its adapter's decoder, not the
        // request (S-E-9).
        let (tools_at, skipped) = match tools_position(call.op) {
            Some(at) => (at, at + 1),
            None => (call.args.len(), 1),
        };
        if call
            .args
            .iter()
            .skip(skipped)
            .any(|arg| !sends_nothing(Some(arg)))
        {
            return Err(ProviderError::unsupported(format!(
                "cannot send {}() arguments beyond its model input{} and tools to a provider \
                 adapter",
                call.op,
                if call.op == "score" {
                    ", constitution"
                } else {
                    ""
                }
            )));
        }
        let messages = messages(call, shape(call.op, prepared))?;
        let mut request = Request {
            model: prepared.model.clone(),
            messages: Vec::new(),
            application_messages: None,
            tools: Vec::new(),
            text: None,
            settings: Settings::default(),
        };
        match call.op {
            "score" => {
                let (prompt, settings) = score_request(prepared, call, tools_at, &messages)?;
                request.messages = prompt.messages;
                request.application_messages = prompt.application;
                request.settings = settings;
            }
            COUNT_BUILT_REQUEST => {
                request.messages = messages;
                if let Some(Payload::Written(Json::Array(tools))) = call.args.first() {
                    request.tools = tools.iter().map(ordered_wire).collect::<Result<_, _>>()?;
                }
            }
            "complete" | "input_tokens" => {
                if call.op == "complete" {
                    self_contained(&messages)?;
                }
                request.messages = completion_request(&messages)?;
                request.tools = tools(call.args.get(tools_at))?;
                if call.op == "complete" {
                    request
                        .settings
                        .response_schema
                        .clone_from(&prepared.schema);
                }
            }
            // The engine renders a spans input builder's text and sends its tail as the input
            // (S-E-9); a spans request carries no tools.
            "spans" => request.messages = messages,
            "classify" => {
                let (builder, hosted) = (
                    prepared.classify_builder.as_deref(),
                    prepared.host.classify.as_ref(),
                );
                match (builder, hosted) {
                    // A text input carries no tools (S-E-10).
                    (Some(_), _) if !sends_nothing(call.args.get(tools_at)) => {
                        return Err(ProviderError::invalid_input(
                            "renders a text input, which cannot carry tools",
                        ));
                    }
                    (Some(_), _) if let Payload::Text(window) = &call.input => {
                        request.text = Some(window.clone());
                    }
                    (Some(_), Some(hosted)) => {
                        request.text = Some(
                            hosted
                                .render(&classifier_messages_text(
                                    messages,
                                    call.built.positions(),
                                )?)?
                                .into(),
                        );
                    }
                    (Some(builder), None) => {
                        request.text = Some(rendered_text(builder, &messages)?.into());
                    }
                    (None, _) => {
                        self_contained(&messages)?;
                        request.messages = messages;
                        request.tools = tools(call.args.get(tools_at))?;
                    }
                }
            }
            other => {
                return Err(ProviderError::unsupported(format!(
                    "cannot send {other} to a provider"
                )));
            }
        }
        Ok(request)
    }
}

/// A score that reads only message text has nothing to score in an input without text,
/// just as it has nothing to score in an empty selection (S-E-3).
#[must_use]
pub fn scores_nothing(call: &Call, prepared: &Prepared) -> bool {
    fn has_text(payload: &Payload) -> bool {
        match payload {
            Payload::Message { content, .. } | Payload::Text(content) => !content.is_empty(),
            Payload::Item { contents, .. } => !contents.is_empty(),
            Payload::List(items) => items.iter().any(has_text),
            _ => true,
        }
    }
    call.op == "score"
        && !prepared.hosts(call.op)
        && prepared
            .score
            .as_ref()
            .and_then(|score| score.extension_builder)
            .is_some_and(|builder| builder.text_only_score)
        && !has_text(&call.input)
}

/// Whether `call` sends no request under `prepared`, its alias's preparation, decided before
/// the engine admits it, so that it uses none of `max_model_calls`, bills nothing and names no
/// model (S-E-3, S-B-18, S-G-48), as Quarry reads `model_score_applies` and
/// `model_classify_applies` before its budget: a score whose builder reads no text of its
/// input ([`scores_nothing`]), and a classification whose built-in input builder renders no
/// text, the rendering its attempts then send ([`Request::built`]). A host's builder builds
/// its request only in the attempt (S-E-30), whose reply says that it sent nothing
/// ([`Reply::unsent`](crate::services::effect::Reply::unsent)).
#[must_use]
pub fn sends_no_request(call: &Call, prepared: &Prepared) -> bool {
    if prepared.hosts(call.op) {
        return false;
    }
    scores_nothing(call, prepared)
        || (call.op == "classify"
            && prepared.classify_builder.is_some()
            && Request::built(call, prepared)
                .is_ok_and(|request| request.text.as_deref() == Some("")))
}

/// The request a call sends, once built ([`Request::built`]), and the tokens its input sends
/// as its alias's `<op>.input.max_input_tokens` counts them, once counted ([`Built::counted`]).
#[derive(Clone, Default)]
pub struct Built {
    request: OnceLock<Result<BuiltRequest, ProviderError>>,
    counted: OnceLock<usize>,
    parts: Arc<[(usize, WireContent)]>,
    positions: Option<Arc<Vec<(usize, usize)>>>,
    pub(crate) window_geometry: Option<Arc<WindowCut>>,
    pub(crate) message_head: bool,
    pub(crate) custom_classifier: bool,
    /// The alias's prepared schedule, indexed separately from the request's identity.
    pub(crate) scheduling_alias: Option<std::num::NonZeroUsize>,
}

#[derive(Clone)]
enum BuiltRequest {
    Other(Arc<Request>),
    CountedScore(Arc<CountedScore>),
    TokenWindows(Arc<WindowPayload>),
}

struct CountedScore {
    request: Arc<Request>,
    reply_key: OnceLock<(CallKey, [u8; 32])>,
}

impl Built {
    pub(crate) fn for_windows(windows: Arc<WindowPayload>) -> Self {
        Self {
            request: OnceLock::from(Ok(BuiltRequest::TokenWindows(windows))),
            ..Self::default()
        }
    }

    pub(crate) fn token_windows(&self) -> Option<&WindowPayload> {
        match self.request.get()? {
            Ok(BuiltRequest::TokenWindows(windows)) => Some(windows),
            _ => None,
        }
    }

    pub(crate) fn measured_tokens(&self) -> Option<usize> {
        self.counted.get().copied()
    }

    fn counted_score(&self) -> Option<&CountedScore> {
        match self.request.get()?.as_ref().ok()? {
            BuiltRequest::CountedScore(score) => Some(score),
            _ => None,
        }
    }

    pub(crate) fn score_key(&self) -> Option<(CallKey, [u8; 32])> {
        self.counted_score()?.reply_key.get().copied()
    }

    /// Retain the counted score's reply key and its prompt digest for the shared tier.
    pub(crate) fn keep_score_key(
        &self,
        key: impl FnOnce() -> (CallKey, [u8; 32]),
    ) -> Option<(CallKey, [u8; 32])> {
        Some(*self.counted_score()?.reply_key.get_or_init(key))
    }

    /// The host-built request already measured by the evaluator, if any.
    #[must_use]
    pub fn request(&self) -> Option<Result<Arc<Request>, ProviderError>> {
        self.request.get().and_then(Self::rendered)
    }

    /// Retain the measured request and return the one the attempt will send.
    pub(crate) fn keep_request(
        &self,
        request: Arc<Request>,
        counted_score: bool,
    ) -> Result<Arc<Request>, ProviderError> {
        self.prepare(counted_score, || Ok(request))
    }

    fn rendered(
        request: &Result<BuiltRequest, ProviderError>,
    ) -> Option<Result<Arc<Request>, ProviderError>> {
        match request {
            Ok(BuiltRequest::Other(request)) => Some(Ok(Arc::clone(request))),
            Ok(BuiltRequest::CountedScore(score)) => Some(Ok(Arc::clone(&score.request))),
            Ok(BuiltRequest::TokenWindows(_)) => None,
            Err(error) => Some(Err(error.clone())),
        }
    }

    fn prepare(
        &self,
        counted_score: bool,
        build: impl FnOnce() -> Result<Arc<Request>, ProviderError>,
    ) -> Result<Arc<Request>, ProviderError> {
        Self::rendered(self.request.get_or_init(|| {
            build().map(|request| {
                if counted_score {
                    BuiltRequest::CountedScore(Arc::new(CountedScore {
                        request,
                        reply_key: OnceLock::new(),
                    }))
                } else {
                    BuiltRequest::Other(request)
                }
            })
        }))
        .unwrap_or_else(|| {
            Err(ProviderError::invalid_input(
                "has packed token windows that must be sent directly to the host",
            ))
        })
    }

    pub(crate) fn for_input(value: &Value, input: &Input, indexed: bool) -> Result<Self, Fault> {
        Self::for_indexed_input(value, input, indexed.then_some(message_position))
    }

    fn for_indexed_input(
        value: &Value,
        input: &Input,
        index_of: Option<fn(&Value) -> Option<usize>>,
    ) -> Result<Self, Fault> {
        fn collect(
            value: &Value,
            input: &Input,
            at: &mut usize,
            parts: &mut Vec<(usize, WireContent)>,
            positions: &mut Option<Vec<(usize, usize)>>,
            index_of: Option<fn(&Value) -> Option<usize>>,
        ) -> Result<(), Fault> {
            match value {
                Value::List(items) => {
                    for item in items.iter() {
                        collect(item, input, at, parts, positions, index_of)?;
                    }
                }
                Value::Item(..) if empty_input_item(value, input) => {}
                Value::Message(_) | Value::Built(_) | Value::Item(..) | Value::Text(_) => {
                    if let Some(content) = WireContent::of(value, input)? {
                        parts.push((*at, content));
                    }
                    if let Some(positions) = positions
                        && let Some(index) = index_of.and_then(|index_of| index_of(value))
                    {
                        positions.push((*at, index));
                    }
                    *at += 1;
                }
                Value::Json(json, Place::Built) => {
                    if let Some(messages) = written_messages(json) {
                        *at += messages.len();
                    }
                }
                _ => {}
            }
            Ok(())
        }
        let mut parts = Vec::new();
        let mut positions = index_of.map(|_| Vec::new());
        collect(value, input, &mut 0, &mut parts, &mut positions, index_of)?;
        Ok(Self {
            parts: parts.into(),
            positions: positions.map(Arc::new),
            ..Self::default()
        })
    }

    pub(crate) fn for_indexed_classifier(value: &Value, input: &Input) -> Result<Self, Fault> {
        Self::for_indexed_input(
            value,
            input,
            Some(|value| match value {
                Value::Message(index) => Some(*index),
                Value::Built(message) if !message.constructed => match message.home {
                    Some(Place::Message(index)) => Some(index),
                    _ => None,
                },
                _ => None,
            }),
        )
    }

    pub(crate) fn positions(&self) -> &[(usize, usize)] {
        self.positions.as_deref().map_or(&[], Vec::as_slice)
    }

    pub(crate) fn multipart(&self) -> &[(usize, WireContent)] {
        &self.parts
    }

    /// The tokens the call's input sends: counted by `count` the first time it succeeds, so
    /// every later binding and round of a scan that asks the call reads that count (S-E-24).
    /// Bindings that first ask it at once may each count it. A count that fails, such as one
    /// still waiting for a host's answer, is counted again.
    ///
    /// # Errors
    ///
    /// `count`'s.
    pub fn counted<E>(&self, count: impl FnOnce() -> Result<usize, E>) -> Result<usize, E> {
        self.counted_up_to(usize::MAX, count)
    }

    /// A fit check may know only an overflow lower bound. Retain counts that are exact.
    pub(crate) fn counted_up_to<E>(
        &self,
        cap: usize,
        count: impl FnOnce() -> Result<usize, E>,
    ) -> Result<usize, E> {
        if let Some(counted) = self.counted.get() {
            return Ok(*counted);
        }
        let counted = count()?;
        if counted > cap {
            Ok(counted)
        } else {
            Ok(*self.counted.get_or_init(|| counted))
        }
    }
}

/// Multipart content read when rendering a request. The call payload holds text and links.
#[derive(Clone)]
pub(crate) struct WireContent {
    pub(crate) parts: Arc<[Json]>,
    pub(crate) fault: Option<Arc<str>>,
}

impl WireContent {
    fn of(value: &Value, input: &Input) -> Result<Option<Self>, Fault> {
        let chat = match &input.chat {
            InputPart::Present(chat) => Some(chat),
            _ => None,
        };
        Ok(match value {
            Value::Message(index) => {
                let chat =
                    chat.ok_or_else(|| Fault::invalid_input("the conversation is unreadable"))?;
                let message = &chat.messages[*index];
                message.parts.as_ref().map(|parts| Self {
                    parts: Arc::clone(parts),
                    fault: message.media.clone(),
                })
            }
            Value::Built(built) => built.content(chat)?.parts.as_ref().map(|parts| Self {
                parts: parts
                    .iter()
                    .filter_map(|part| match part {
                        crate::transform::messages::Part::Joiner(_) => None,
                        crate::transform::messages::Part::Other(json) => Some(json.clone()),
                        crate::transform::messages::Part::Text(text) => {
                            Some(Json::Object(Arc::from([
                                (
                                    JsonString::new("type"),
                                    Json::String(JsonString::new("text")),
                                ),
                                (
                                    JsonString::new("text"),
                                    Json::String(JsonString {
                                        text: text.clone(),
                                        lone_surrogate: false,
                                    }),
                                ),
                            ])))
                        }
                    })
                    .collect(),
                fault: built.media.clone(),
            }),
            _ => None,
        })
    }

    fn template(&self) -> Result<Template, Fault> {
        crate::template::pyjson::json_template(&Json::Array(Arc::clone(&self.parts)))
    }

    pub(crate) fn checked_template(&self) -> Result<Template, Fault> {
        if let Some(reason) = &self.fault {
            return Err(Fault::invalid_input(&**reason));
        }
        let written = self.template()?;
        require_inline(&written).map_err(|error| Fault::invalid_input(error.to_string()))?;
        Ok(written)
    }
}

fn message_position(value: &Value) -> Option<usize> {
    match value {
        Value::Message(index) => Some(*index),
        Value::Built(built) => Some(built.ordinal),
        _ => None,
    }
}

/// Add metadata for a registered text builder without changing provider or score inputs.
pub(crate) fn positioned(message: &Template, value: &Value) -> Result<Template, Fault> {
    let Some(index) = message_position(value) else {
        return Ok(message.clone());
    };
    let invalid = |_| {
        Fault::error(
            FailureType::Internal,
            "could not read a text builder's message",
        )
    };
    let mut fields = message
        .try_iter()
        .map_err(invalid)?
        .map(|key| {
            let value = message.get_item(&key).map_err(invalid)?;
            Ok((key, value))
        })
        .collect::<Result<Vec<_>, Fault>>()?;
    fields.push((Template::from("message_index"), Template::from(index)));
    Ok(Template::from_pairs(fields))
}

pub(crate) fn messages_template(
    value: &Value,
    input: &Input,
    links: bool,
    builder: bool,
    out: &mut Vec<Template>,
) -> Result<(), Fault> {
    let payload = crate::engine::call::payload_with_links(value, input, links)?;
    if links {
        let built = Built::for_input(value, input, false)?;
        payload.messages_template_with(true, builder, built.multipart(), out.len(), out)
    } else {
        payload.messages_template(false, out)
    }
}

impl std::fmt::Debug for Built {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(if self.request.get().is_some() {
            "Built"
        } else {
            "Unbuilt"
        })
    }
}

/// How a request reads its messages. Direct classification checks call IDs. Local builders
/// get the parts without the provider's media check. Built-in score builders read null text
/// as empty text.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    Wire,
    Classify,
    IndexedClassifier,
    BuilderInput,
    ClassifyBuilderInput,
    ScoreBuilder,
    Text,
}

fn wire_parts(content: &WireContent, shape: Shape) -> Result<Json, ProviderError> {
    let sends_wire = matches!(shape, Shape::Wire | Shape::Classify);
    if sends_wire && let Some(reason) = &content.fault {
        return Err(ProviderError::invalid_input(format!(
            "failed: the conversation has {reason}"
        )));
    }
    if shape == Shape::IndexedClassifier {
        return Ok(Json::Array(Arc::clone(&content.parts)));
    }
    let parts = content
        .template()
        .map_err(|fault| ProviderError::invalid_input(fault.message.to_string()))?;
    if sends_wire {
        check_inline(&parts)?;
    }
    json_of(&parts)
}

/// An engine-written list of message objects, sent as written (C-464).
fn written_messages(value: &Json) -> Option<&[Json]> {
    match value {
        Json::Array(messages)
            if messages
                .iter()
                .all(|message| matches!(message, Json::Object(_))) =>
        {
            Some(messages)
        }
        _ => None,
    }
}

fn check_inline(value: &Template) -> Result<(), ProviderError> {
    require_inline(value).map_err(|error| {
        let message = error.detail().unwrap_or("invalid media part");
        let cause = message.strip_prefix("invalid_input: ").unwrap_or(message);
        ProviderError::invalid_input(format!("failed: {cause}"))
    })
}

/// Validate the prompt after rendering, including media the builder made or moved.
fn check_score_media(source: &[Json], prompt: &[Json]) -> Result<(), ProviderError> {
    fn check_urls(value: &Json) -> Result<(), ProviderError> {
        match value {
            Json::Array(items) => items.iter().try_for_each(check_urls),
            Json::Object(fields) => {
                if value
                    .get("url")
                    .is_some_and(|url| !url.as_str().is_some_and(|url| url.starts_with("data:")))
                {
                    return Err(ProviderError::invalid_input(
                        "failed: the conversation has a media URL that is not inline",
                    ));
                }
                fields.iter().try_for_each(|(_, item)| check_urls(item))
            }
            _ => Ok(()),
        }
    }
    fn parts(messages: &[Json]) -> impl Iterator<Item = (usize, usize, &str, &Json)> {
        messages.iter().enumerate().flat_map(|(index, message)| {
            let role = message
                .get("role")
                .and_then(Json::as_str)
                .unwrap_or_default();
            message
                .get("content")
                .and_then(Json::as_array)
                .into_iter()
                .flatten()
                .enumerate()
                .filter(|(_, part)| part.as_object().is_some())
                .map(move |(at, part)| (index, at, role, part))
        })
    }
    fn part_fault(tool: bool, part: &Json) -> Option<String> {
        let kind = part.get("type").and_then(Json::as_str).unwrap_or_default();
        let url = part
            .get("image_url")
            .and_then(|image| image.get("url"))
            .and_then(Json::as_str);
        media_part_fault(tool, kind, url)
    }
    fn failed(index: usize, at: usize, role: &str, reason: &str) -> ProviderError {
        ProviderError::invalid_input(format!(
            "failed: the conversation has Message at index {index} (role {role}) content[{at}] {reason}"
        ))
    }

    prompt.iter().try_for_each(check_urls)?;
    let mut faulty = BTreeMap::new();
    for (index, at, role, part) in parts(source) {
        if let Some(reason) = part_fault(role == "tool", part) {
            faulty
                .entry(sorted_fields(part).to_string())
                .or_insert_with(|| (0, failed(index, at, role, &reason)));
        }
    }
    if !faulty.is_empty() {
        for (_, _, role, part) in parts(source) {
            if let Some((readable, _)) = faulty.get_mut(&sorted_fields(part).to_string())
                && part_fault(role == "tool", part).is_none()
            {
                *readable += 1;
            }
        }
    }
    for (index, at, role, part) in parts(prompt) {
        if let Some(reason) = part_fault(role == "tool", part) {
            return Err(failed(index, at, role, &reason));
        }
        if !faulty.is_empty()
            && let Some((readable, error)) = faulty.get_mut(&sorted_fields(part).to_string())
        {
            if *readable == 0 {
                return Err(error.clone());
            }
            *readable -= 1;
        }
    }
    Ok(())
}

struct WireKeys {
    arguments: JsonString,
    content: JsonString,
    function: JsonString,
    id: JsonString,
    kind: JsonString,
    name: JsonString,
    role: JsonString,
    tool_call_id: JsonString,
    tool_calls: JsonString,
}

static WIRE_KEYS: PerProcess<WireKeys> = PerProcess::new();

impl WireKeys {
    fn new() -> Self {
        Self {
            arguments: "arguments".into(),
            content: "content".into(),
            function: "function".into(),
            id: "id".into(),
            kind: "type".into(),
            name: "name".into(),
            role: "role".into(),
            tool_call_id: "tool_call_id".into(),
            tool_calls: "tool_calls".into(),
        }
    }
}

fn wire_string(text: &Arc<str>) -> Json {
    Json::from(TextBytes::from(Arc::clone(text)))
}

/// A tool call as the wire writes it: `id` (absent, null or text), `type`, then `function`
/// with `name` and `arguments`.
fn wire_tool_call(call: &WireCall, keys: &WireKeys) -> Json {
    let id = match &call.id {
        RawCallId::Absent => None,
        RawCallId::Null => Some(Json::Null),
        RawCallId::Text(id) => Some(wire_string(id)),
    };
    let function = Json::object([
        (keys.arguments.clone(), Json::from(call.arguments.clone())),
        (keys.name.clone(), wire_string(&call.name)),
    ]);
    Json::object(
        [(keys.function.clone(), function)]
            .into_iter()
            .chain(id.map(|id| (keys.id.clone(), id)))
            .chain([(keys.kind.clone(), wire_string(&call.kind))]),
    )
}

/// Selected messages in rule order with their original conversation positions.
pub(crate) fn indexed_classifier_messages(call: &Call) -> Result<Json, ProviderError> {
    let mut positions = call.built.positions().iter().copied().peekable();
    let messages = messages(call, Shape::IndexedClassifier)?;
    let mut selected = Vec::with_capacity(messages.len());
    for (at, message) in messages.iter().enumerate() {
        let mut index = Json::Null;
        if let Some((position, source)) = positions.peek().copied()
            && at == position
        {
            index = Json::Int(crate::foundation::numbers::Int::from_words(
                false,
                &[source as u64],
            ));
            positions.next();
        }
        let role = message.get("role").cloned().ok_or_else(|| {
            ProviderError::invalid_input("was given a classifier message without a role")
        })?;
        let content = message.get("content").cloned().unwrap_or(Json::Null);
        selected.push(Json::object([
            ("role", role),
            ("content", content),
            ("conversation_index", index),
        ]));
    }
    Ok(Json::Array(selected.into()))
}

fn append_written_messages(
    value: &Json,
    shape: Shape,
    out: &mut Vec<Json>,
) -> Result<(), ProviderError> {
    let messages = written_messages(value).ok_or_else(|| {
        ProviderError::invalid_input("was given a model input that holds no messages")
    })?;
    if shape == Shape::IndexedClassifier {
        out.extend_from_slice(messages);
        return Ok(());
    }
    for message in messages {
        if let Some(fault) = message.fault(128) {
            return Err(ProviderError::invalid_input(format!(
                "holds a request message whose values {}",
                fault.describe()
            )));
        }
        out.push(sorted_fields(message));
    }
    Ok(())
}

fn messages(call: &Call, shape: Shape) -> Result<Vec<Json>, ProviderError> {
    fn push(
        payload: &Payload,
        shape: Shape,
        parts: &[(usize, WireContent)],
        keys: &WireKeys,
        out: &mut Vec<Json>,
    ) -> Result<(), ProviderError> {
        match payload {
            Payload::Null => {}
            Payload::Message {
                role,
                content,
                links,
            } => {
                let links = links
                    .as_deref()
                    .filter(|_| !matches!(shape, Shape::Text | Shape::IndexedClassifier));
                let null =
                    shape != Shape::ScoreBuilder && links.is_some_and(|links| links.null_content);
                let content = if let Ok(at) = parts.binary_search_by_key(&out.len(), |(at, _)| *at)
                {
                    wire_parts(&parts[at].1, shape)?
                } else if null {
                    Json::Null
                } else {
                    Json::from(content.clone())
                };
                if let Some(links) = links {
                    if let Some(reason) = links.fault(shape == Shape::ClassifyBuilderInput) {
                        return Err(ProviderError::invalid_input(reason.to_string()));
                    }
                    if shape == Shape::Classify
                        && let Some(reason) = &links.missing_call_id
                    {
                        return Err(ProviderError::invalid_input(reason.to_string()));
                    }
                }
                let calls = links.filter(|links| !links.calls.is_empty()).map(|links| {
                    let calls = links.calls.iter().map(|call| wire_tool_call(call, keys));
                    (keys.tool_calls.clone(), Json::Array(calls.collect()))
                });
                let id = links
                    .and_then(|links| links.tool_call_id.as_ref())
                    .map(|id| (keys.tool_call_id.clone(), wire_string(id)));
                out.push(Json::object(
                    [
                        (keys.content.clone(), content),
                        (keys.role.clone(), wire_string(role)),
                    ]
                    .into_iter()
                    .chain(calls)
                    .chain(id),
                ));
            }
            Payload::Tool { .. } => {
                return Err(ProviderError::invalid_input(
                    "was given a tool definition as its model input, which holds no messages",
                ));
            }
            Payload::Text(text) => out.push(Json::object([
                (keys.content.clone(), Json::from(text.clone())),
                (keys.role.clone(), "user".into()),
            ])),
            Payload::Item { role, contents } => {
                let content = if shape == Shape::Text {
                    Json::from(item_text(contents))
                } else {
                    item_wire_content(contents)
                };
                out.push(Json::object([
                    (keys.content.clone(), content),
                    (keys.role.clone(), wire_string(role)),
                ]));
            }
            Payload::List(items) => {
                for item in items {
                    push(item, shape, parts, keys, out)?;
                }
            }
            Payload::Bool(_) | Payload::Int(_) | Payload::Float(_) | Payload::Json(_) => {
                return Err(ProviderError::invalid_input(
                    "was given a model input that holds no messages",
                ));
            }
            Payload::Written(value) => append_written_messages(value, shape, out)?,
        }
        Ok(())
    }
    let mut out = Vec::new();
    let parts = if shape == Shape::Text {
        &[]
    } else {
        call.built.multipart()
    };
    let keys = WIRE_KEYS.get(WireKeys::new);
    push(&call.input, shape, parts, keys, &mut out)?;
    Ok(out)
}

const MESSAGE_FIELDS: [&str; 6] = [
    "role",
    "content",
    "tool_calls",
    "tool_call_id",
    "id",
    "type",
];
const FUNCTION_FIELDS: [&str; 2] = ["name", "arguments"];

fn message_field_order<'a>(key: &str, order: &'a [&str]) -> &'a [&'a str] {
    if key == "function" {
        &FUNCTION_FIELDS
    } else {
        order
    }
}

fn message_fields<'a>(
    entries: &'a [(JsonString, Json)],
    order: &[&str],
) -> Vec<&'a (JsonString, Json)> {
    let mut fields: Vec<_> = entries.iter().collect();
    fields.sort_by_key(|(key, _)| {
        (
            order
                .iter()
                .position(|known| *known == &*key.text)
                .unwrap_or(order.len()),
            &*key.text,
        )
    });
    fields
}

/// A wire message as JSON text in the order the conversation writes a message.
fn write_message(message: &Json, out: &mut String) {
    fn write(value: &Json, order: &[&str], out: &mut String) {
        match value {
            Json::Object(entries) => {
                out.push('{');
                for (index, (key, value)) in message_fields(entries, order).into_iter().enumerate()
                {
                    if index > 0 {
                        out.push(',');
                    }
                    write_text(&key.text, out);
                    out.push(':');
                    write(value, message_field_order(&key.text, order), out);
                }
                out.push('}');
            }
            Json::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write(item, order, out);
                }
                out.push(']');
            }
            Json::String(text) => write_text(&text.text, out),
            scalar => out.push_str(&scalar.to_string()),
        }
    }
    write(message, &MESSAGE_FIELDS, out);
}

/// The tool definitions a call's `tools=` argument sends, in Chat Completions shape (S-E-10):
/// none for an absent or null argument.
fn tools(arg: Option<&Payload>) -> Result<Vec<Json>, ProviderError> {
    let items = match arg {
        None | Some(Payload::Null) => return Ok(Vec::new()),
        Some(Payload::List(items)) => items,
        Some(_) => {
            return Err(ProviderError::invalid_input(
                "was given a tools argument that is not a list of tool definitions",
            ));
        }
    };
    items
        .iter()
        .map(|item| match item {
            Payload::Tool {
                kind,
                name,
                description,
                parameters,
            } => {
                let mut function = vec![("name", Json::from(&**name))];
                if let Some(description) = description {
                    function.push(("description", Json::from(description.clone())));
                }
                if let Some(parameters) = parameters {
                    function.push(("parameters", ordered_wire(parameters)?));
                }
                Ok(Json::object([
                    ("type", Json::from(&**kind)),
                    ("function", Json::object(function)),
                ]))
            }
            _ => Err(ProviderError::invalid_input(
                "was given a tools argument that is not a list of tool definitions",
            )),
        })
        .collect()
}

/// The tool definitions a score builder renders as data (S-E-31), as JSON texts: each as the
/// conversation wrote it, `type` then `function` with its `name`, `description` and
/// `parameters`, every object's keys in written order, as Quarry's builders were handed
/// them.
fn builder_tools(arg: Option<&Payload>) -> Result<Vec<String>, ProviderError> {
    let items = match arg {
        None | Some(Payload::Null) => return Ok(Vec::new()),
        Some(Payload::List(items)) => items,
        Some(_) => {
            return Err(ProviderError::invalid_input(
                "was given a tools argument that is not a list of tool definitions",
            ));
        }
    };
    items
        .iter()
        .map(|item| {
            let Payload::Tool {
                kind,
                name,
                description,
                parameters,
            } = item
            else {
                return Err(ProviderError::invalid_input(
                    "was given a tools argument that is not a list of tool definitions",
                ));
            };
            let mut text = String::from("{\"type\": ");
            write_text(kind, &mut text);
            text.push_str(", \"function\": {\"name\": ");
            write_text(name, &mut text);
            if let Some(description) = description {
                text.push_str(", \"description\": ");
                write_text(description, &mut text);
            }
            if let Some(parameters) = parameters {
                text.push_str(", \"parameters\": ");
                write_ordered(parameters, &mut text)?;
            }
            text.push_str("}}");
            Ok(text)
        })
        .collect()
}

/// `text` as a JSON string.
fn write_text(text: &str, out: &mut String) {
    crate::template::pyjson::write_str(text, false, out);
}

/// `value` as JSON text, every object's keys in written order.
fn write_ordered(value: &Json, out: &mut String) -> Result<(), ProviderError> {
    match value {
        Json::Object(entries) => {
            out.push('{');
            for (index, (key, value)) in entries.iter().enumerate() {
                if key.lone_surrogate {
                    return Err(ProviderError::invalid_input(
                        "holds a tool parameter key with an unpaired surrogate",
                    ));
                }
                if index > 0 {
                    out.push_str(", ");
                }
                write_text(&key.text, out);
                out.push_str(": ");
                write_ordered(value, out)?;
            }
            out.push('}');
        }
        Json::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_ordered(item, out)?;
            }
            out.push(']');
        }
        // An integer is written as its digits, past 64 bits too: the builder's reader keeps it
        // exact, matching Python integers.
        Json::Int(int) => out.push_str(&int.text()),
        scalar => out.push_str(&serde_json::to_string(scalar).map_err(|error| {
            ProviderError::invalid_input(format!(
                "holds a tool parameter that cannot be sent: {error}"
            ))
        })?),
    }
    Ok(())
}

/// A validated wire value whose objects retain conversation order at every depth.
fn ordered_wire(value: &Json) -> Result<Json, ProviderError> {
    if let Some(fault) = value.fault(128) {
        return Err(ProviderError::invalid_input(format!(
            "holds a tool definition whose parameters {}",
            fault.describe()
        )));
    }
    Ok(value.clone())
}

/// A score request's messages: the alias's builder over the constitution, the messages and
/// the tools (S-E-31), with the boundary its seed makes and the first answer token of each
/// side.
fn score_messages(
    score: &PreparedScore,
    constitution: &str,
    messages: &[Json],
    tools: &[String],
) -> Result<Vec<Json>, ProviderError> {
    let written = |text: &str| {
        crate::template::pyjson::loads(text).map_err(|error| {
            ProviderError::invalid_input(format!("holds a value a builder cannot read: {error}"))
        })
    };
    let mut fields = vec![
        (
            "messages",
            Template::from(wire_message_templates(messages)?),
        ),
        ("tools", written(&format!("[{}]", tools.join(", ")))?),
        ("constitution", Template::from(constitution)),
        ("boundary", Template::from(score.boundary.as_str())),
        ("positive", Template::from(score.positive.as_str())),
        ("negative", Template::from(score.negative.as_str())),
        ("reasoning", Template::from(score.reasoning)),
    ];
    if let Some(sample) = &score.sample {
        fields.extend([
            ("prefix", Template::from(sample.prefix.as_str())),
            ("suffix", Template::from(sample.suffix.as_str())),
            ("nonce", Template::from(sample.nonce.as_str())),
        ]);
    }
    let context = Template::from_pairs(fields);
    match Builders::shared().render(&score.builder, context) {
        Ok(Rendering::Messages(sent)) => sent.iter().map(json_of).collect(),
        Ok(Rendering::Text(..)) => Err(ProviderError::configuration(format!(
            "score builder '{}' renders a text, not request messages",
            score.builder
        ))),
        Err(error) => Err(builder_refusal(&error)),
    }
}

/// A request formatter's interpretation of arguments from a Chat Completions message.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ArgumentFormat {
    Anthropic,
    Bedrock,
    Gemini,
}

/// The arguments of a Chat Completions tool call as Anthropic sends them.
///
/// # Errors
///
/// `invalid_input` for a truthy non-string argument or invalid JSON.
pub fn call_arguments(call: &Json) -> Result<Json, ProviderError> {
    call_arguments_as(call, ArgumentFormat::Anthropic)
}

pub(super) fn call_arguments_as(
    call: &Json,
    format: ArgumentFormat,
) -> Result<Json, ProviderError> {
    function_arguments(
        call.get("function"),
        call.get("id").and_then(Json::as_str),
        format,
    )
}

pub(super) fn function_arguments(
    function: Option<&Json>,
    id: Option<&str>,
    format: ArgumentFormat,
) -> Result<Json, ProviderError> {
    let named = || {
        let id = id.map_or_else(
            || "a tool call".to_owned(),
            |id| format!("tool call {}", crate::foundation::quoting::quoted(id)),
        );
        let name = function
            .and_then(|function| function.get("name"))
            .and_then(Json::as_str)
            .map_or_else(String::new, |name| {
                format!(" of function {}", crate::foundation::quoting::quoted(name))
            });
        format!("{id}{name}")
    };
    let fault = |what: String| {
        ProviderError::invalid_input(format!(
            "sent {} whose arguments {what}; the provider takes a call's arguments only as a JSON object",
            named()
        ))
    };
    let empty = || Json::Object(Arc::from([]));
    let argument = function.and_then(|function| function.get("arguments"));
    if format == ArgumentFormat::Gemini {
        if argument.is_none() || argument.and_then(Json::as_str) == Some("") {
            return Ok(Json::object([("type", Json::from("object"))]));
        }
    } else if argument.is_none_or(json_is_falsy) {
        return Ok(empty());
    }
    let value = match argument {
        Some(Json::String(text)) if text.lone_surrogate => {
            return Err(fault("contain an unpaired surrogate".to_owned()));
        }
        Some(Json::String(text))
            if format != ArgumentFormat::Gemini && text.text.chars().all(py_isspace) =>
        {
            return Ok(empty());
        }
        Some(Json::String(text)) => Json::parse(&text.text, false).map_err(|error| {
            let message = serde_json::from_str::<serde_json::Value>(&text.text)
                .err()
                .map_or_else(|| error.to_string(), |error| error.to_string());
            fault(format!("are not JSON: {message}"))
        })?,
        Some(other) => return Err(fault(format!("are {}, not text", kind(other)))),
        None => unreachable!("omitted arguments use the provider's default"),
    };
    if format == ArgumentFormat::Bedrock && value.as_object().is_none() {
        return Ok(empty());
    }
    if let Some(reason) = value.fault(128) {
        if matches!(reason, crate::services::json::Fault::RepeatedKey)
            && let Some(key) = value.repeated_key()
        {
            return Err(ProviderError::invalid_input(format!(
                "sent {} whose arguments repeat the key {}, which names two values",
                named(),
                crate::foundation::quoting::quoted(&key)
            )));
        }
        return Err(fault(reason.describe().to_owned()));
    }
    Ok(sorted_fields(&value))
}

pub(super) fn json_is_falsy(value: &Json) -> bool {
    match value {
        Json::Null | Json::Bool(false) => true,
        Json::String(text) => text.text.is_empty(),
        Json::Array(items) => items.is_empty(),
        Json::Object(fields) => fields.is_empty(),
        Json::Int(_) | Json::Float(_) => value.as_f64() == Some(0.0),
        _ => false,
    }
}

fn sorted_fields(value: &Json) -> Json {
    match value {
        Json::Object(fields) => {
            let mut fields = fields.iter().collect::<Vec<_>>();
            fields.sort_by(|(a, _), (b, _)| a.text.cmp(&b.text));
            Json::object(
                fields
                    .into_iter()
                    .map(|(key, value)| (key.clone(), sorted_fields(value))),
            )
        }
        Json::Array(values) => Json::Array(values.iter().map(sorted_fields).collect()),
        _ => value.clone(),
    }
}

/// A JSON value's kind, as a message names it.
fn kind(value: &Json) -> &'static str {
    match value {
        Json::Null => "null",
        Json::Bool(_) => "a boolean",
        Json::Int(_) | Json::Float(_) | Json::NonFinite(_) => "a number",
        Json::String(_) => "text",
        Json::Array(_) => "a list",
        Json::Object(_) => "an object",
        Json::Unreadable(_) => "an unreadable value",
    }
}

/// A score's settings: `score.input.request` as written, the reasoning budget, one token for
/// first-token probabilities, or the transport's defaults (S-E-63).
///
/// # Errors
///
/// `configuration` for a request no request body carries unchanged, which the load refuses.
fn score_settings(score: &ScoreConfig) -> Result<Settings, ProviderError> {
    let native = score
        .request
        .as_ref()
        .map(|request| {
            crate::config::request_body(request).map_err(|fault| {
                ProviderError::configuration(format!(
                    "has score.input.request{} that {}",
                    fault.key, fault.text
                ))
            })
        })
        .transpose()?;
    let top_logprobs = score.probabilities_field.as_ref().map(|_| TOP_LOGPROBS);
    let max_tokens = if native.is_some() {
        None
    } else if let Some(tokens) = score.reasoning_max_tokens {
        Some(u64::try_from(tokens).map_err(|_| {
            ProviderError::configuration("has a negative score.input.reasoning.max_tokens")
        })?)
    } else {
        top_logprobs.map(|_| 1)
    };
    Ok(Settings {
        max_tokens,
        top_logprobs,
        native,
        ..Settings::default()
    })
}

/// The text a built-in classifier renders over role and text pairs (S-E-33).
fn rendered_text(builder: &str, messages: &[Json]) -> Result<String, ProviderError> {
    let messages: Vec<_> = messages
        .iter()
        .map(crate::template::pyjson::json_template)
        .collect::<Result<_, _>>()
        .map_err(|fault| ProviderError::invalid_input(fault.message.to_string()))?;
    let context = Template::from_pairs([("messages", Template::from(messages))]);
    match Builders::shared().render_without_segment_map(builder, context) {
        Ok(Rendering::Text(text, _)) => Ok(text),
        Ok(Rendering::Messages(_)) => Err(ProviderError::configuration(format!(
            "input builder '{builder}' renders messages, not a text"
        ))),
        Err(error) => Err(builder_refusal(&error)),
    }
}

/// A builder's refusal as the failure its prefix names.
fn builder_refusal(error: &str) -> ProviderError {
    match error.split_once(": ") {
        Some(("configuration", rest)) => ProviderError::configuration(rest.to_owned()),
        Some(("invalid_input", rest)) => ProviderError::invalid_input(rest.to_owned()),
        _ => ProviderError::invalid_input(error.to_owned()),
    }
}

/// A template value as JSON.
pub(crate) fn json_of(value: &Template) -> Result<Json, ProviderError> {
    fn convert(value: &Template, depth: usize) -> Result<Json, ProviderError> {
        let fault = |error: minijinja::Error| {
            ProviderError::invalid_input(format!("rendered a message JSON cannot hold: {error}"))
        };
        match value.kind() {
            ValueKind::String => Ok(Json::from(TextBytes::from(
                value.to_str().expect("a template string owns its text"),
            ))),
            ValueKind::Map | ValueKind::Seq | ValueKind::Iterable if depth >= 128 => {
                Err(ProviderError::invalid_input(
                    "rendered a message that nests deeper than max_nesting_depth",
                ))
            }
            ValueKind::Map => {
                let mut fields = BTreeMap::new();
                for key in value.try_iter().map_err(fault)? {
                    let Some(name) = key.as_str() else {
                        return parse_rendered(value, 128 - depth);
                    };
                    let item = value.get_item(&key).map_err(fault)?;
                    if fields
                        .insert(name.to_owned(), convert(&item, depth + 1)?)
                        .is_some()
                    {
                        return Err(ProviderError::invalid_input(
                            "rendered a message that repeats a key",
                        ));
                    }
                }
                Ok(Json::object(fields))
            }
            ValueKind::Seq | ValueKind::Iterable => Ok(Json::Array(
                value
                    .try_iter()
                    .map_err(fault)?
                    .map(|item| convert(&item, depth + 1))
                    .collect::<Result<_, _>>()?,
            )),
            _ => parse_rendered(value, 128 - depth),
        }
    }
    convert(value, 0)
}

fn parse_rendered(value: &Template, max_depth: usize) -> Result<Json, ProviderError> {
    let text = crate::template::pyjson::Dumps::python(false)
        .dumps(value)
        .map_err(|error| {
            ProviderError::invalid_input(format!("rendered a message JSON cannot hold: {error}"))
        })?;
    let value = Json::parse(&text, false).map_err(|error| {
        ProviderError::invalid_input(format!("rendered a message JSON cannot hold: {error}"))
    })?;
    if let Some(fault) = value.fault(max_depth) {
        return Err(ProviderError::invalid_input(format!(
            "rendered a message that {}",
            fault.describe()
        )));
    }
    Ok(sorted_fields(&value))
}

/// Fails a request that sends `messages` with their tool links (a classification of messages,
/// a completion) when a tool response's call is not among the calls the messages send, as
/// A response fails validation when it has no
/// its call. A split's piece of a message sends none of its calls (KI-301), so a response to
/// one of them fails too.
fn self_contained(messages: &[Json]) -> Result<(), ProviderError> {
    let sent: HashSet<&str> = messages
        .iter()
        .filter_map(|message| message.get("tool_calls")?.as_array())
        .flatten()
        .filter_map(|call| call.get("id")?.as_str())
        .collect();
    let orphan = messages.iter().any(|message| {
        message.get("role").and_then(Json::as_str) == Some("tool")
            && !message
                .get("tool_call_id")
                .and_then(Json::as_str)
                .is_some_and(|id| sent.contains(id))
    });
    if orphan {
        return Err(ProviderError::invalid_input(
            "was given a tool-result message selected without its originating assistant tool \
             call",
        ));
    }
    Ok(())
}

/// The shape the messages of operation `op` take for `prepared`'s request.
fn shape(op: &str, prepared: &Prepared) -> Shape {
    // A text input builder and a tokenized score builder read each message's role and
    // text only, so a message's tool links are neither sent nor checked for them (S-E-10).
    // A host's builder is handed the wire messages, as Quarry handed it
    // `to_openai_messages()`.
    match op {
        "classify" if prepared.classify_builder.is_some() => {
            if prepared.hosts(op) {
                Shape::ClassifyBuilderInput
            } else {
                Shape::Text
            }
        }
        "score"
            if !prepared.hosts(op)
                && prepared
                    .score
                    .as_ref()
                    .is_some_and(|score| crate::config::counts_texts(&score.builder)) =>
        {
            Shape::Text
        }
        "classify" => Shape::Classify,
        "score" if prepared.hosts(op) => Shape::BuilderInput,
        "score" => Shape::ScoreBuilder,
        _ => Shape::Wire,
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::Built;

    #[test]
    fn a_call_is_counted_once_and_a_failed_count_again() {
        // S-E-24: every binding and round of a scan reads the call's one count; a count still
        // waiting, which fails, is counted again on the next round.
        let built = Built::default();
        let counts = Cell::new(0);
        let count = |answer: Result<usize, &'static str>| {
            counts.set(counts.get() + 1);
            answer
        };
        assert_eq!(built.counted(|| count(Err("pending"))), Err("pending"));
        for _ in 0..3 {
            assert_eq!(built.counted(|| count(Ok(7))), Ok(7));
        }
        assert_eq!(counts.get(), 2);
    }
}
