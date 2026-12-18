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

//! The Chat Completions wire format and the adapters that speak it: `openai` (the `OpenAI` API)
//! and `openai_compatible` (any server of the same API, such as `OpenRouter` or a gateway).
//! `azure_openai` and `vllm` build on [`Chat`].
//!
//! Section `openai:` holds `api_key_env` (default `OPENAI_API_KEY`), `organization` and
//! `project`; section `openai_compatible:` holds `api_key_env` (no key when absent) and
//! `headers`. The endpoint is the API's base URL, ending in `/v1`.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::Serialize;

use serde_json::{Value as Json, json};

use super::auth::Auth;
use super::error::ProviderError;
use super::http::{self, Replied};
use super::registry::{Section, SettingsError};
use super::request::Request;
use super::transport::within_attempt;
use super::{Answer, Answered, Attempt, Capabilities, FirstToken, Generation, Provider, Stop};
use crate::services::effect::ReportedUsage;
use crate::services::effect::Usage;
use crate::services::effect::UsageCount;
use crate::services::json::Json as Exact;

/// The `OpenAI` API's base URL.
pub const OPENAI_BASE: &str = "https://api.openai.com/v1";
pub(super) const API_KEY_ENV: &str = "OPENAI_API_KEY";

/// A Chat Completions client: where it sends, how it authenticates, and which budget field
/// the server reads.
#[derive(Clone)]
pub struct Chat {
    /// The full URL of the chat completions route.
    pub url: String,
    /// The credentials it sends.
    pub auth: Arc<Auth>,
    /// Extra headers it sends on every request.
    pub headers: Vec<(String, String)>,
    /// `max_completion_tokens` (`OpenAI`, Azure `OpenAI`) or `max_tokens` (other servers).
    pub budget_field: &'static str,
    /// Whether the body names the model (Azure routes by deployment and accepts it too).
    pub sends_model: bool,
}

pub(super) struct TokenAuth {
    pub(super) url: String,
    pub(super) auth: Arc<Auth>,
}

impl Chat {
    pub(super) fn token_auth(&self) -> TokenAuth {
        TokenAuth {
            url: self.url.clone(),
            auth: Arc::clone(&self.auth),
        }
    }
}

/// HTTP request fields. Tool fields may contain objects whose order comes from the conversation.
#[derive(Default, Serialize)]
#[serde(transparent)]
pub struct Body(BTreeMap<String, Field>);

#[derive(Serialize)]
#[serde(untagged)]
enum Field {
    Plain(Json),
    Exact(Exact),
}

impl Body {
    pub(super) fn exact(&mut self, name: impl Into<String>, value: Exact) {
        self.0.insert(name.into(), Field::Exact(value));
    }

    pub(super) fn plain(&mut self, name: impl Into<String>, value: Json) {
        self.0.insert(name.into(), Field::Plain(value));
    }

    pub(super) fn tools(&mut self, tools: Vec<Exact>) {
        if !tools.is_empty() {
            self.0
                .entry("tools".to_owned())
                .or_insert_with(|| Field::Exact(Exact::from(tools)));
        }
    }
}

impl Chat {
    /// The body of `request`.
    #[must_use]
    pub fn body(&self, request: &Request) -> Body {
        self.body_with_messages(request, request.messages.clone())
    }

    fn body_with_messages(&self, request: &Request, messages: Vec<Exact>) -> Body {
        let mut body = Body::default();
        if self.sends_model {
            body.plain("model", json!(request.model));
        }
        body.exact("messages", Exact::from(messages));
        let settings = &request.settings;
        if let Some(native) = &settings.native {
            for (key, value) in native {
                body.exact(key, value.clone());
            }
        } else {
            if let Some(tokens) = settings.max_tokens {
                body.plain(self.budget_field, json!(tokens));
            }
            if let Some(temperature) = settings.temperature {
                body.plain("temperature", number(temperature));
            }
        }
        if let Some(top) = settings.top_logprobs {
            body.plain("logprobs", json!(true));
            body.plain("top_logprobs", json!(top));
        }
        if let Some(schema) = &settings.response_schema {
            body.exact(
                "response_format",
                Exact::object([
                    (
                        "json_schema",
                        Exact::object([
                            ("name", Exact::from("response")),
                            ("schema", schema.clone()),
                            ("strict", Exact::Bool(true)),
                        ]),
                    ),
                    ("type", Exact::from("json_schema")),
                ]),
            );
        }
        body.tools(request.tools.clone());
        body
    }

    /// One attempt of `request`: the generation the reply holds.
    pub fn generate(&self, request: &Request, attempt: Attempt) -> Answer<Generation> {
        self.generate_body(self.body(request), attempt)
    }

    fn generate_body(&self, body: Body, attempt: Attempt) -> Answer<Generation> {
        let chat = self.clone();
        Box::pin(async move {
            let replied = chat.post_raw(&chat.url, &body, attempt).await?;
            read_chat(&http::model_json(&replied, prompt_input)?, replied.status)
        })
    }

    /// Posts `body` to `url` with this client's credentials and headers.
    ///
    /// # Errors
    ///
    /// The attempt's typed failure.
    pub async fn post(
        &self,
        url: &str,
        body: &impl Serialize,
        attempt: Attempt,
    ) -> Result<Replied, ProviderError> {
        let replied = self.post_raw(url, body, attempt).await?;
        replied.success()?;
        Ok(replied)
    }

    /// The model reader interprets the status after collecting any reported input.
    pub(super) async fn post_raw(
        &self,
        url: &str,
        body: &impl Serialize,
        attempt: Attempt,
    ) -> Result<Replied, ProviderError> {
        let deadline = attempt.deadline;
        let body = serde_json::to_string(body).map_err(|_| {
            ProviderError::invalid_input("has a request body that cannot be serialized")
        })?;
        let client = http::model_client()?;
        let mut builder = client
            .post(url)
            .header("content-type", "application/json")
            .body(body);
        for (name, value) in &self.headers {
            builder = builder.header(name, value);
        }
        let header = within_attempt(deadline, self.auth.header()).await?;
        if let Some((name, value)) = header {
            builder = builder.header(name, value);
        }
        http::send_raw(builder, attempt).await
    }
}

/// A float as JSON, an integral one written without a fraction, as Python's providers send
/// `temperature: 0`.
pub(super) fn number(value: f64) -> Json {
    if value.fract() == 0.0 && value.abs() < 1e15 {
        #[expect(clippy::cast_possible_truncation, reason = "integral and in range")]
        let integral = value as i64;
        json!(integral)
    } else {
        json!(value)
    }
}

pub(super) fn counts_reported<const N: usize>(counts: [Option<&Json>; N]) -> bool {
    counts.into_iter().flatten().any(|count| !count.is_null())
}

/// The prompt count is an independent fact even when the rest of the reply fails.
pub(super) fn prompt_input(reply: &Json) -> Option<UsageCount> {
    Some(reply.pointer("/usage/prompt_tokens")?.as_u64()?.into())
}

/// A count of a usage field (S-E-26): absent or null is 0; anything but a non-negative
/// integer fails the read.
pub(super) fn count(value: Option<&Json>) -> Result<u64, ProviderError> {
    match value {
        None | Some(Json::Null) => Ok(0),
        Some(value) => value.as_u64().ok_or_else(|| {
            ProviderError::invalid_output(
                "reported a token count that is not a non-negative integer",
            )
        }),
    }
}

/// The exact sum of usage counts a provider reports separately (S-E-26).
pub(super) fn total(counts: &[u64]) -> UsageCount {
    counts
        .iter()
        .copied()
        .fold(UsageCount::default(), |sum, count| {
            sum.plus(&UsageCount::from(count))
        })
}

/// A chat reply (`choices[0]`) as a generation, with its usage.
///
/// # Errors
///
/// `provider_error` for a reply without a choice; `invalid_output` for bad usage counts.
pub fn read_chat(reply: &Json, status: u16) -> Result<Answered<Generation>, ProviderError> {
    let choice = reply
        .get("choices")
        .and_then(Json::as_array)
        .and_then(|choices| choices.first())
        .ok_or(ProviderError::malformed(Some(status)))?;
    let message = choice
        .get("message")
        .ok_or(ProviderError::malformed(Some(status)))?;
    let text = match message.get("content") {
        Some(Json::String(text)) => Some(text.clone()),
        Some(Json::Array(parts)) => {
            let texts: Vec<&str> = parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Json::as_str))
                .collect();
            (!texts.is_empty()).then(|| texts.concat())
        }
        _ => None,
    };
    let stop = match choice.get("finish_reason").and_then(Json::as_str) {
        Some("length") => Stop::Budget,
        Some("content_filter") => Stop::Filtered,
        _ => Stop::End,
    };
    let first_token = choice
        .get("logprobs")
        .and_then(|logprobs| logprobs.get("content"))
        .and_then(Json::as_array)
        .and_then(|tokens| tokens.first())
        .map(|first| FirstToken {
            token: first.get("token").and_then(Json::as_str).map(str::to_owned),
            alternatives: first
                .get("top_logprobs")
                .and_then(Json::as_array)
                .map_or_else(Vec::new, |alternatives| {
                    alternatives
                        .iter()
                        .map(|alternative| {
                            (
                                alternative
                                    .get("token")
                                    .and_then(Json::as_str)
                                    .map(str::to_owned),
                                alternative.get("logprob").and_then(Json::as_f64),
                            )
                        })
                        .collect()
                }),
        });
    let usage = reply
        .get("usage")
        .map(|usage| -> Result<ReportedUsage, ProviderError> {
            let input = usage.get("prompt_tokens");
            let output = usage.get("completion_tokens");
            let read = usage
                .get("prompt_tokens_details")
                .and_then(|details| details.get("cached_tokens"));
            let read_count = count(read)?;
            let output_count = count(output)?;
            if !counts_reported([input]) {
                return Ok(if counts_reported([output, read]) {
                    ReportedUsage::without_input(output_count.into(), read_count.into(), 0.into())
                } else {
                    ReportedUsage::Missing
                });
            }
            Ok(Usage {
                input_tokens: count(input)?,
                output_tokens: output_count,
                provider_cache_read_input_tokens: read_count,
                provider_cache_write_input_tokens: 0,
            }
            .into())
        })
        .transpose()?
        .unwrap_or_default();
    Ok(Answered {
        value: Generation {
            text,
            refusal: message
                .get("refusal")
                .and_then(Json::as_str)
                .map(str::to_owned),
            tool_calls: message
                .get("tool_calls")
                .and_then(Json::as_array)
                .cloned()
                .unwrap_or_default(),
            stop,
            first_token,
        },
        usage,
    })
}

/// A Chat Completions adapter: `openai` or `openai_compatible`.
pub struct ChatAdapter {
    identity: String,
    shared_identity: String,
    chat: Chat,
    azure_functions: bool,
}

/// The capabilities of a Chat Completions server.
pub const CHAT: Capabilities = Capabilities {
    complete: true,
    score: true,
    logprobs: true,
    classify: false,
    spans: false,
    count: false,
};

impl ChatAdapter {
    /// The `openai` adapter of `endpoint` (the `OpenAI` API when None).
    ///
    /// # Errors
    ///
    /// A section field it does not know or cannot read.
    pub fn openai(
        model: &str,
        endpoint: Option<&str>,
        section: &Section<'_>,
    ) -> Result<ChatAdapter, SettingsError> {
        section.only(&["api_key_env", "organization", "project"])?;
        let base = endpoint
            .unwrap_or(OPENAI_BASE)
            .trim_end_matches('/')
            .to_owned();
        let mut headers = Vec::new();
        if let Some(organization) = section.text("organization")? {
            headers.push(("openai-organization".to_owned(), organization));
        }
        if let Some(project) = section.text("project")? {
            headers.push(("openai-project".to_owned(), project));
        }
        let env = section.api_key_env(API_KEY_ENV)?;
        Ok(ChatAdapter {
            identity: format!("openai/1 {base} {model}"),
            shared_identity: format!("openai/1 {model}"),
            azure_functions: false,
            chat: Chat {
                url: format!("{base}/chat/completions"),
                auth: Arc::new(Auth::Bearer { env }),
                headers,
                budget_field: "max_completion_tokens",
                sends_model: true,
            },
        })
    }

    /// The `openai_compatible` adapter of `endpoint`.
    ///
    /// # Errors
    ///
    /// No endpoint, or a section field it does not know or cannot read.
    pub fn compatible(
        model: &str,
        endpoint: Option<&str>,
        section: &Section<'_>,
    ) -> Result<ChatAdapter, SettingsError> {
        Self::compatible_with_default_key(model, endpoint, None, section)
    }

    pub(crate) fn compatible_with_default_key(
        model: &str,
        endpoint: Option<&str>,
        default_api_key_env: Option<&str>,
        section: &Section<'_>,
    ) -> Result<ChatAdapter, SettingsError> {
        section.only(&["api_key_env", "headers"])?;
        let base = endpoint
            .ok_or_else(|| format!("{} needs endpoint: the server's base URL", section.owner()))?
            .trim_end_matches('/')
            .to_owned();
        let auth = match section.text("api_key_env")? {
            Some(env) => Auth::Bearer { env },
            None => match default_api_key_env {
                Some(env) => Auth::Bearer {
                    env: env.to_owned(),
                },
                None => Auth::None,
            },
        };
        Ok(ChatAdapter {
            identity: format!("openai_compatible/1 {base} {model}"),
            shared_identity: format!("openai_compatible/1 {model}"),
            azure_functions: false,
            chat: Chat {
                url: format!("{base}/chat/completions"),
                auth: Arc::new(auth),
                headers: section.texts("headers")?,
                budget_field: "max_tokens",
                sends_model: true,
            },
        })
    }

    /// An adapter of `chat` under `identity`.
    #[must_use]
    pub fn of(identity: String, chat: Chat) -> ChatAdapter {
        Self::with_shared_identity(identity.clone(), identity, chat)
    }

    pub(crate) fn with_shared_identity(
        identity: String,
        shared_identity: String,
        chat: Chat,
    ) -> ChatAdapter {
        ChatAdapter {
            identity,
            shared_identity,
            chat,
            azure_functions: false,
        }
    }

    pub(super) fn with_azure_functions(mut self) -> Self {
        self.azure_functions = true;
        self
    }

    pub(super) fn token_auth(&self) -> TokenAuth {
        self.chat.token_auth()
    }

    fn generate(&self, request: &Request, attempt: Attempt) -> Answer<Generation> {
        if !self.azure_functions {
            return self.chat.generate(request, attempt);
        }
        let messages = request
            .messages
            .iter()
            .map(super::azure::legacy_arguments)
            .collect::<Vec<_>>();
        self.chat
            .generate_body(self.chat.body_with_messages(request, messages), attempt)
    }
}

impl Provider for ChatAdapter {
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
