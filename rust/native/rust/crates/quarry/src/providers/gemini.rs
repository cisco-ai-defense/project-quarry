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

//! `gemini`: the Gemini API's `generateContent`, and its wire format, which Vertex AI's Gemini
//! models also speak, with the first token's log-probabilities (`responseLogprobs`).
//!
//! The endpoint defaults to `https://generativelanguage.googleapis.com/v1beta`. Section
//! `gemini:` holds `api_key_env` (default `GEMINI_API_KEY`).

use std::sync::Arc;

use serde_json::{Value as Json, json};

use super::auth::Auth;
use super::error::ProviderError;
use super::http;
use super::openai::{Body, Chat, count, counts_reported, number, total};
use super::registry::{Section, SettingsError};
use super::request::{ArgumentFormat, Request, function_arguments};
use super::{
    Answer, Answered, Attempt, Capabilities, FirstToken, Generation, Provider, Stop, read,
};
use crate::services::effect::ReportedUsage;
use crate::services::json::Json as Exact;

/// The API's base URL.
pub const BASE: &str = "https://generativelanguage.googleapis.com/v1beta";

/// What `generateContent` serves.
pub const CAPABILITIES: Capabilities = Capabilities {
    complete: true,
    score: true,
    logprobs: true,
    classify: false,
    spans: false,
    count: false,
};

/// The `generateContent` body of `request`.
///
/// # Errors
///
/// `invalid_input` for a message the API cannot carry.
pub fn body(request: &Request) -> Result<Body, ProviderError> {
    let (system, contents) = message_contents(&request.messages)?;
    let mut body = Body::default();
    body.exact("contents", Exact::from(contents));
    if !system.is_empty() {
        body.exact(
            "systemInstruction",
            Exact::object([("parts", Exact::from(system))]),
        );
    }
    if !request.tools.is_empty() {
        let declarations = request
            .tools
            .iter()
            .map(|tool| {
                tool.get("function").cloned().ok_or_else(|| {
                    ProviderError::invalid_input("has a tool definition the adapter cannot read")
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        body.tools(vec![Exact::object([(
            "function_declarations",
            Exact::from(declarations),
        )])]);
    }
    let settings = &request.settings;
    let mut generation = settings.native.clone().unwrap_or_default();
    if settings.native.is_none() {
        if let Some(tokens) = settings.max_tokens {
            generation.insert("maxOutputTokens".to_owned(), json!(tokens).into());
        }
        if let Some(temperature) = settings.temperature {
            generation.insert("temperature".to_owned(), number(temperature).into());
        }
    }
    if let Some(top) = settings.top_logprobs {
        generation.insert("responseLogprobs".to_owned(), Exact::Bool(true));
        generation.insert("logprobs".to_owned(), json!(top).into());
    }
    if let Some(schema) = &settings.response_schema {
        generation.insert(
            "responseMimeType".to_owned(),
            Exact::from("application/json"),
        );
        generation.insert("responseJsonSchema".to_owned(), schema.clone());
    }
    if !generation.is_empty() {
        body.exact("generationConfig", Exact::object(generation));
    }
    Ok(body)
}

fn message_contents(messages: &[Exact]) -> Result<(Vec<Exact>, Vec<Exact>), ProviderError> {
    let mut system = Vec::new();
    let mut contents = Vec::new();
    for message in messages {
        let role = message
            .get("role")
            .and_then(Exact::as_str)
            .unwrap_or("user");
        let mut parts = Vec::new();
        match message.get("content") {
            Some(Exact::String(text)) if role != "tool" && !text.text.is_empty() => {
                parts.push(Exact::object([("text", Exact::from(text.text.clone()))]));
            }
            Some(Exact::Array(items)) => {
                for item in items.iter() {
                    match item.get("type").and_then(Exact::as_str) {
                        Some("text") if role != "tool" => {
                            parts.push(Exact::object([(
                                "text",
                                item.get("text").cloned().unwrap_or_default(),
                            )]));
                        }
                        Some("text") => {}
                        _ => {
                            return Err(ProviderError::invalid_input(
                                "sent a media part, which this adapter does not carry",
                            ));
                        }
                    }
                }
            }
            _ => {}
        }
        if let Some(calls) = message.get("tool_calls").and_then(Exact::as_array) {
            for call in calls {
                if let Some(function) = call.get("function") {
                    parts.push(function_part(
                        function,
                        call.get("id").and_then(Exact::as_str),
                    )?);
                }
            }
        } else if role == "assistant"
            && let Some(function) = message.get("function_call").filter(|call| !call.is_null())
        {
            parts.push(function_part(function, None)?);
        }
        match role {
            "system" | "developer" => system.extend(parts),
            "tool" => {
                let content = message.get("content").cloned().unwrap_or_default();
                let name = message
                    .get("name")
                    .cloned()
                    .unwrap_or_else(|| Exact::from("tool"));
                contents.push(Exact::object([
                    (
                        "parts",
                        Exact::from(vec![Exact::object([(
                            "functionResponse",
                            Exact::object([
                                ("name", name),
                                ("response", Exact::object([("content", content)])),
                            ]),
                        )])]),
                    ),
                    ("role", Exact::from("user")),
                ]));
            }
            _ => contents.push(Exact::object([
                ("parts", Exact::from(parts)),
                (
                    "role",
                    Exact::from(if role == "assistant" { "model" } else { "user" }),
                ),
            ])),
        }
    }
    Ok((system, contents))
}

fn function_part(function: &Exact, id: Option<&str>) -> Result<Exact, ProviderError> {
    let name = function
        .get("name")
        .and_then(Exact::as_str)
        .unwrap_or_default();
    Ok(Exact::object([(
        "functionCall",
        Exact::object([
            (
                "args",
                function_arguments(Some(function), id, ArgumentFormat::Gemini)?,
            ),
            ("name", Exact::from(name)),
        ]),
    )]))
}

/// A `generateContent` reply as a generation, with its usage.
///
/// # Errors
///
/// `provider_error` for a reply without candidates or a block reason; `invalid_output` for
/// bad usage counts.
pub fn read(reply: &Json, status: u16) -> Result<Answered<Generation>, ProviderError> {
    let usage = usage_of(reply)?;
    let candidate = reply
        .get("candidates")
        .and_then(Json::as_array)
        .and_then(|candidates| candidates.first());
    let Some(candidate) = candidate else {
        if reply
            .get("promptFeedback")
            .and_then(|feedback| feedback.get("blockReason"))
            .is_some()
        {
            return Ok(Answered {
                value: Generation {
                    stop: Stop::Blocked,
                    ..Generation::default()
                },
                usage,
            });
        }
        return Err(ProviderError::malformed(Some(status)));
    };
    let mut texts = Vec::new();
    let mut tool_calls = Vec::new();
    let parts = candidate
        .get("content")
        .and_then(|content| content.get("parts"))
        .and_then(Json::as_array);
    for (index, part) in parts.into_iter().flatten().enumerate() {
        if part.get("thought").and_then(Json::as_bool) == Some(true) {
            continue;
        }
        if let Some(text) = part.get("text").and_then(Json::as_str) {
            texts.push(text);
        }
        if let Some(call) = part.get("functionCall") {
            tool_calls.push(json!({
                "id": format!("call_{index}"),
                "type": "function",
                "function": {
                    "name": call.get("name"),
                    "arguments": call
                        .get("args")
                        .map_or_else(|| "{}".to_owned(), |args| read::python_dumps(args, false)),
                },
            }));
        }
    }
    let stop = match candidate.get("finishReason").and_then(Json::as_str) {
        Some("MAX_TOKENS") => Stop::Budget,
        Some(
            "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" | "IMAGE_SAFETY",
        ) => Stop::Filtered,
        _ => Stop::End,
    };
    let first_token = candidate.get("logprobsResult").map(first_token_of);
    Ok(Answered {
        value: Generation {
            text: (!texts.is_empty()).then(|| texts.concat()),
            refusal: None,
            tool_calls,
            stop,
            first_token,
        },
        usage,
    })
}

/// The usage counts of a `generateContent` reply, when it has them.
fn usage_of(reply: &Json) -> Result<ReportedUsage, ProviderError> {
    let Some(usage @ Json::Object(_)) = reply.get("usageMetadata") else {
        return Ok(ReportedUsage::Missing);
    };
    let input = usage.get("promptTokenCount");
    let output = usage.get("candidatesTokenCount");
    let thinking = usage.get("thoughtsTokenCount");
    let read = usage.get("cachedContentTokenCount");
    if !counts_reported([input, output, thinking, read]) {
        return Ok(ReportedUsage::Missing);
    }
    let output = total(&[count(output)?, count(thinking)?]);
    let read = count(read)?;
    if !counts_reported([input]) {
        return Ok(ReportedUsage::without_input(output, read.into(), 0.into()));
    }
    ReportedUsage::from_counts([count(input)?.into(), output, read.into(), 0u64.into()])
        .map_err(ProviderError::invalid_output)
}

/// The first generated token of a candidate's `logprobsResult`, with its alternatives.
fn first_token_of(logprobs: &Json) -> FirstToken {
    FirstToken {
        token: logprobs
            .get("chosenCandidates")
            .and_then(Json::as_array)
            .and_then(|chosen| chosen.first())
            .and_then(|chosen| chosen.get("token"))
            .and_then(Json::as_str)
            .map(str::to_owned),
        alternatives: logprobs
            .get("topCandidates")
            .and_then(Json::as_array)
            .and_then(|top| top.first())
            .and_then(|first| first.get("candidates"))
            .and_then(Json::as_array)
            .map_or_else(Vec::new, |candidates| {
                candidates
                    .iter()
                    .map(|c| {
                        (
                            c.get("token").and_then(Json::as_str).map(str::to_owned),
                            c.get("logProbability").and_then(Json::as_f64),
                        )
                    })
                    .collect()
            }),
    }
}

/// A `generateContent` client: the route of one model.
#[derive(Clone)]
pub struct GenerateContent {
    /// The client that posts.
    pub chat: Chat,
}

impl GenerateContent {
    /// One attempt of `request`.
    pub fn generate(&self, request: &Request, attempt: Attempt) -> Answer<Generation> {
        let chat = self.chat.clone();
        let body = body(request);
        Box::pin(async move {
            let body = body?;
            let replied = chat.post_raw(&chat.url, &body, attempt).await?;
            let body = http::model_json(&replied, |reply| {
                Some(
                    reply
                        .pointer("/usageMetadata/promptTokenCount")?
                        .as_u64()?
                        .into(),
                )
            })?;
            read(&body, replied.status)
        })
    }
}

/// The `gemini` adapter.
pub struct Gemini {
    identity: String,
    shared_identity: String,
    route: GenerateContent,
}

impl Gemini {
    /// An adapter of `route` under `identity`.
    #[must_use]
    pub fn of(identity: String, route: GenerateContent) -> Gemini {
        Self::with_shared_identity(identity.clone(), identity, route)
    }

    pub(crate) fn with_shared_identity(
        identity: String,
        shared_identity: String,
        route: GenerateContent,
    ) -> Gemini {
        Gemini {
            identity,
            shared_identity,
            route,
        }
    }
}

/// The `gemini` adapter of `model`.
///
/// # Errors
///
/// A section field it does not know or cannot read.
pub fn build(
    model: &str,
    endpoint: Option<&str>,
    section: &Section<'_>,
) -> Result<Gemini, SettingsError> {
    section.only(&["api_key_env"])?;
    let base = endpoint.unwrap_or(BASE).trim_end_matches('/').to_owned();
    let env = section
        .text("api_key_env")?
        .unwrap_or_else(|| "GEMINI_API_KEY".to_owned());
    let model = model.strip_prefix("models/").unwrap_or(model);
    Ok(Gemini::with_shared_identity(
        format!("gemini/3 {base} {model}"),
        format!("gemini/3 {model}"),
        GenerateContent {
            chat: Chat {
                url: format!("{base}/models/{model}:generateContent"),
                auth: Arc::new(Auth::Header {
                    name: "x-goog-api-key",
                    env,
                }),
                headers: Vec::new(),
                budget_field: "maxOutputTokens",
                sends_model: false,
            },
        },
    ))
}

impl Provider for Gemini {
    fn identity(&self) -> &str {
        &self.identity
    }

    fn shared_identity(&self) -> &str {
        &self.shared_identity
    }

    fn complete(&self, request: &Request, attempt: Attempt) -> Answer<Generation> {
        self.route.generate(request, attempt)
    }

    fn score(&self, request: &Request, attempt: Attempt) -> Answer<Generation> {
        self.route.generate(request, attempt)
    }
}
