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

//! `anthropic`: the Anthropic Messages API, and its wire format, which Vertex AI's Anthropic
//! models also speak. Anthropic returns no log-probabilities, so a score reads the written
//! verdict token.
//!
//! The endpoint defaults to `https://api.anthropic.com`. Section `anthropic:` holds
//! `api_key_env` (default `ANTHROPIC_API_KEY`, with `ANTHROPIC_AUTH_TOKEN` as an alternative),
//! `version` (default `2023-06-01`) and
//! `max_tokens`, the reply budget the API requires when the request sets none (default 4096).

use std::sync::Arc;

use serde_json::{Value as Json, json};

use super::auth::Auth;
use super::error::ProviderError;
use super::http;
use super::openai::{Body, Chat, count, counts_reported, number, total};
use super::registry::{Section, SettingsError};
use super::request::{ArgumentFormat, Request, call_arguments, function_arguments};
use super::{Answer, Answered, Attempt, Capabilities, Generation, Provider, Stop, read};
use crate::services::effect::ReportedUsage;
use crate::services::effect::UsageCount;
use crate::services::json::Json as Exact;

/// The API's base URL.
pub const BASE: &str = "https://api.anthropic.com";
/// The default API key variable.
pub const API_KEY_ENV: &str = "ANTHROPIC_API_KEY";
/// The bearer token alternative to the default API key variable.
pub const AUTH_TOKEN_ENV: &str = "ANTHROPIC_AUTH_TOKEN";
/// The API version header's default.
pub const VERSION: &str = "2023-06-01";
/// The tool a completion under a response schema is forced to call, whose input is the
/// completion's content: `LiteLLM`'s structured-output tool (`RESPONSE_FORMAT_TOOL_NAME`), which
/// Converse requests use too.
pub const SCHEMA_TOOL: &str = "json_tool_call";

/// What the Messages API serves.
pub const CAPABILITIES: Capabilities = Capabilities {
    complete: true,
    score: true,
    logprobs: false,
    classify: false,
    spans: false,
    count: false,
};

/// The Messages body of `request`, with `budget` when the request sets none; `model` is None
/// for a route that names the model in its URL (Vertex AI), which sends `anthropic_version`
/// instead.
///
/// # Errors
///
/// `invalid_input` for a message the API cannot carry.
pub fn body(request: &Request, model: Option<&str>, budget: u64) -> Result<Body, ProviderError> {
    let mut system = Vec::new();
    let mut messages = Vec::new();
    for message in &request.messages {
        let role = message
            .get("role")
            .and_then(Exact::as_str)
            .unwrap_or("user");
        let content = blocks(message, role != "tool")?;
        match role {
            "system" | "developer" => {
                system.extend(content.iter().filter_map(|block| {
                    block.get("text").and_then(Exact::as_str).map(str::to_owned)
                }));
            }
            "tool" => messages.push(Exact::object([
                (
                    "content",
                    Exact::from(vec![Exact::object([
                        ("content", text_of(message)),
                        (
                            "tool_use_id",
                            message.get("tool_call_id").cloned().unwrap_or_default(),
                        ),
                        ("type", Exact::from("tool_result")),
                    ])]),
                ),
                ("role", Exact::from("user")),
            ])),
            _ => messages.push(Exact::object([
                ("content", Exact::from(content)),
                (
                    "role",
                    Exact::from(if role == "assistant" {
                        "assistant"
                    } else {
                        "user"
                    }),
                ),
            ])),
        }
    }
    let mut body = Body::default();
    if let Some(model) = model {
        body.plain("model", json!(model));
    }
    body.exact("messages", Exact::from(messages));
    if !system.is_empty() {
        body.plain("system", json!(system.join("\n\n")));
    }
    let mut tools = request
        .tools
        .iter()
        .map(|tool| {
            let function = tool.get("function").ok_or_else(unreadable_tool)?;
            Ok(Exact::object([
                (
                    "description",
                    function
                        .get("description")
                        .cloned()
                        .unwrap_or_else(|| Exact::from("")),
                ),
                (
                    "input_schema",
                    function
                        .get("parameters")
                        .cloned()
                        .unwrap_or_else(|| Exact::object([("type", Exact::from("object"))])),
                ),
                ("name", function.get("name").cloned().unwrap_or_default()),
                ("type", Exact::from("custom")),
            ]))
        })
        .collect::<Result<Vec<_>, ProviderError>>()?;
    if let Some(schema) = &request.settings.response_schema {
        tools.push(Exact::object([
            ("input_schema", schema.clone()),
            ("name", Exact::from(SCHEMA_TOOL)),
        ]));
        body.plain("tool_choice", json!({"type": "tool", "name": SCHEMA_TOOL}));
    }
    let settings = &request.settings;
    if let Some(native) = &settings.native {
        for (key, value) in native {
            body.exact(key, value.clone());
        }
    } else {
        body.plain("max_tokens", json!(settings.max_tokens.unwrap_or(budget)));
        if let Some(temperature) = settings.temperature {
            body.plain("temperature", number(temperature));
        }
    }
    if model.is_none() {
        body.plain("anthropic_version", json!("vertex-2023-10-16"));
    }
    body.tools(tools);
    Ok(body)
}

fn unreadable_tool() -> ProviderError {
    ProviderError::invalid_input("has a tool definition the adapter cannot read")
}

/// A message's text, its text parts joined.
fn text_of(message: &Exact) -> Exact {
    match message.get("content") {
        Some(value @ Exact::String(_)) => value.clone(),
        Some(Exact::Array(parts)) => Exact::from(
            parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Exact::as_str))
                .collect::<String>(),
        ),
        _ => Exact::from(""),
    }
}

/// A Chat Completions message's content as Messages API blocks, with an assistant's tool calls
/// as `tool_use` blocks.
fn blocks(message: &Exact, include_text: bool) -> Result<Vec<Exact>, ProviderError> {
    let mut out = Vec::new();
    match message.get("content") {
        Some(Exact::String(text)) if include_text && !text.text.is_empty() => {
            out.push(Exact::object([
                ("text", Exact::from(text.text.clone())),
                ("type", Exact::from("text")),
            ]));
        }
        Some(Exact::Array(parts)) => {
            for part in parts.iter() {
                match part.get("type").and_then(Exact::as_str) {
                    Some("text") if include_text => out.push(Exact::object([
                        ("text", part.get("text").cloned().unwrap_or_default()),
                        ("type", "text".into()),
                    ])),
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
    for call in message
        .get("tool_calls")
        .and_then(Exact::as_array)
        .into_iter()
        .flatten()
    {
        let function = call.get("function").cloned().unwrap_or(Exact::Null);
        let input = call_arguments(call)?;
        out.push(Exact::object([
            ("id", call.get("id").cloned().unwrap_or_default()),
            ("input", input),
            ("name", function.get("name").cloned().unwrap_or_default()),
            ("type", Exact::from("tool_use")),
        ]));
    }
    if message.get("role").and_then(Exact::as_str) == Some("assistant")
        && let Some(function) = message.get("function_call").filter(|call| !call.is_null())
    {
        let input = function_arguments(Some(function), None, ArgumentFormat::Anthropic)?;
        let name = function
            .get("name")
            .and_then(Exact::as_str)
            .unwrap_or_default();
        out.push(Exact::object([
            ("id", Exact::from(legacy_tool_id()?)),
            ("input", input),
            ("name", Exact::from(name)),
            ("type", Exact::from("tool_use")),
        ]));
    }
    Ok(out)
}

fn legacy_tool_id() -> Result<String, ProviderError> {
    let mut bytes = [0; 16];
    graviola::random::fill(&mut bytes)
        .map_err(|_| ProviderError::configuration("cannot generate an Anthropic tool use ID"))?;
    bytes[6] = bytes[6] & 0x0f | 0x40;
    bytes[8] = bytes[8] & 0x3f | 0x80;
    let id = u128::from_be_bytes(bytes);
    Ok(format!(
        "{:08x}-{:04x}-{:04x}-{:04x}-{:012x}",
        id >> 96,
        id >> 80 & 0xffff,
        id >> 64 & 0xffff,
        id >> 48 & 0xffff,
        id & 0xffff_ffff_ffff
    ))
}

pub(super) fn billed_input(reply: &Json) -> Option<UsageCount> {
    let usage = reply.get("usage")?;
    Some(total(&[
        usage.get("input_tokens")?.as_u64()?,
        count(usage.get("cache_read_input_tokens")).ok()?,
        count(usage.get("cache_creation_input_tokens")).ok()?,
    ]))
}

/// A Messages reply as a generation, with its usage: input counts the cache reads and writes
/// beside the uncached input, as Anthropic bills them. Under a response schema (`schema`), the
/// forced [`SCHEMA_TOOL`] call's input is the reply's content, as `LiteLLM` reads it.
///
/// # Errors
///
/// `provider_error` for a reply without content; `invalid_output` for bad usage counts.
pub fn read(
    reply: &Json,
    status: u16,
    schema: bool,
) -> Result<Answered<Generation>, ProviderError> {
    let content = reply
        .get("content")
        .and_then(Json::as_array)
        .ok_or(ProviderError::malformed(Some(status)))?;
    let mut texts = Vec::new();
    let mut tool_calls = Vec::new();
    let mut schema_input = None;
    for block in content {
        match block.get("type").and_then(Json::as_str) {
            Some("text") => {
                if let Some(text) = block.get("text").and_then(Json::as_str) {
                    texts.push(text);
                }
            }
            Some("tool_use")
                if schema && block.get("name").and_then(Json::as_str) == Some(SCHEMA_TOOL) =>
            {
                schema_input = Some(arguments(block.get("input")));
            }
            Some("tool_use") => tool_calls.push(json!({
                "id": block.get("id"),
                "type": "function",
                "function": {
                    "name": block.get("name"),
                    "arguments": arguments(block.get("input")),
                },
            })),
            _ => {}
        }
    }
    let stop = match reply.get("stop_reason").and_then(Json::as_str) {
        Some("max_tokens") => Stop::Budget,
        Some("refusal") => Stop::Filtered,
        _ => Stop::End,
    };
    let usage = reply
        .get("usage")
        .map(|usage| -> Result<ReportedUsage, ProviderError> {
            let input = usage.get("input_tokens");
            let output = usage.get("output_tokens");
            let read = usage.get("cache_read_input_tokens");
            let write = usage.get("cache_creation_input_tokens");
            if !counts_reported([input, output, read, write]) {
                return Ok(ReportedUsage::Missing);
            }
            let read = count(read)?;
            let write = count(write)?;
            if !counts_reported([input]) {
                return Ok(ReportedUsage::without_input(
                    count(output)?.into(),
                    read.into(),
                    write.into(),
                ));
            }
            ReportedUsage::from_counts([
                total(&[count(input)?, read, write]),
                count(output)?.into(),
                read.into(),
                write.into(),
            ])
            .map_err(ProviderError::invalid_output)
        })
        .transpose()?
        .unwrap_or_default();
    Ok(Answered {
        value: Generation {
            text: schema_input.or_else(|| (!texts.is_empty()).then(|| texts.concat())),
            refusal: None,
            tool_calls,
            stop,
            first_token: None,
        },
        usage,
    })
}

/// The `anthropic` adapter.
pub struct Anthropic {
    identity: String,
    shared_identity: String,
    chat: Chat,
    budget: u64,
}

impl Anthropic {
    /// The adapter of `model`.
    ///
    /// # Errors
    ///
    /// A section field it does not know or cannot read.
    pub fn build(
        model: &str,
        endpoint: Option<&str>,
        section: &Section<'_>,
    ) -> Result<Anthropic, SettingsError> {
        section.only(&["api_key_env", "version", "max_tokens"])?;
        let base = endpoint.unwrap_or(BASE).trim_end_matches('/').to_owned();
        let version = section
            .text("version")?
            .unwrap_or_else(|| VERSION.to_owned());
        let budget = match section.node("max_tokens") {
            None => super::transport::default_completion_tokens(),
            Some(node) => node
                .as_i64()
                .and_then(|n| u64::try_from(n).ok())
                .filter(|n| *n > 0)
                .ok_or_else(|| section.refuse("max_tokens", "must be a positive integer"))?,
        };
        let auth = credentials(section)?;
        Ok(Anthropic {
            identity: format!("anthropic/3 {base} {version} {budget} {model}"),
            shared_identity: format!("anthropic/3 {version} {budget} {model}"),
            chat: Chat {
                url: format!("{base}/v1/messages"),
                auth: Arc::new(auth),
                headers: vec![("anthropic-version".to_owned(), version)],
                budget_field: "max_tokens",
                sends_model: true,
            },
            budget,
        })
    }

    fn generate(&self, request: &Request, attempt: Attempt) -> Answer<Generation> {
        let chat = self.chat.clone();
        let body = body(request, Some(&request.model), self.budget);
        let schema = request.settings.response_schema.is_some();
        Box::pin(async move {
            let body = body?;
            let replied = chat.post_raw(&chat.url, &body, attempt).await?;
            read(
                &http::model_json(&replied, billed_input)?,
                replied.status,
                schema,
            )
        })
    }
}

pub(super) fn credentials(section: &Section<'_>) -> Result<Auth, SettingsError> {
    let env = section.api_key_env(API_KEY_ENV)?;
    Ok(if env == API_KEY_ENV {
        Auth::HeaderOrBearer {
            name: "x-api-key",
            key_env: API_KEY_ENV,
            token_env: AUTH_TOKEN_ENV,
        }
    } else {
        Auth::Header {
            name: "x-api-key",
            env,
        }
    })
}

impl Provider for Anthropic {
    fn identity(&self) -> &str {
        &self.identity
    }

    fn shared_identity(&self) -> &str {
        &self.shared_identity
    }

    fn complete(&self, request: &Request, attempt: Attempt) -> Answer<Generation> {
        self.generate(request, attempt)
    }

    fn score(&self, request: &Request, attempt: Attempt) -> Answer<Generation> {
        self.generate(request, attempt)
    }
}

/// A `tool_use` block's input as `LiteLLM` writes it (`json.dumps`).
fn arguments(input: Option<&Json>) -> String {
    input.map_or_else(|| "{}".to_owned(), |input| read::python_dumps(input, true))
}
