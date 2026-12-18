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

//! `vllm`: a vLLM server's OpenAI-compatible chat completions (with the first token's
//! logprobs), its `/classify` route, and its `/tokenize` route for remote request counts
//! (S-E-38), which [`Tokenize`] also serves for any alias whose `tokens` section names a vLLM
//! endpoint.
//!
//! The endpoint is the server's `OpenAI` base URL (`http://host:8000/v1`). Section `vllm:`
//! holds `api_key_env` (no key when absent) and `classify_endpoint` (default `/classify`,
//! joined onto the endpoint as `tokens.endpoint` is).

use std::sync::Arc;

use serde_json::{Value as Json, json};

use super::auth::Auth;
use super::error::ProviderError;
use super::http;
use super::openai::{Body, Chat, count, counts_reported};
use super::registry::{Section, SettingsError};
use super::request::Request;
use super::{Answer, Answered, Attempt, Capabilities, Classification, Generation, Provider};
use crate::config::ModelConfig;
use crate::services::effect::ReportedUsage;
use crate::services::effect::Usage;
use crate::services::json::Json as Exact;
use crate::tokens::remote::tokenize_endpoint;

/// What a vLLM server serves.
#[must_use]
pub const fn capabilities() -> Capabilities {
    Capabilities {
        complete: true,
        score: true,
        logprobs: true,
        classify: true,
        spans: false,
        count: true,
    }
}

/// The `vllm` adapter.
pub struct Vllm {
    identity: String,
    shared_identity: String,
    chat: Chat,
    classify_url: String,
}

impl Vllm {
    /// The adapter of `model` on the alias's endpoint.
    ///
    /// # Errors
    ///
    /// No endpoint, or a section field it does not know.
    pub fn build(
        alias: &str,
        model: &str,
        config: &ModelConfig,
        section: &Section<'_>,
    ) -> Result<Vllm, SettingsError> {
        section.only(&["api_key_env", "classify_endpoint"])?;
        let base = config
            .endpoint
            .as_deref()
            .ok_or_else(|| {
                format!(
                    "Inference model '{alias}' adapter 'vllm' needs endpoint: the server's /v1 URL"
                )
            })?
            .trim_end_matches('/')
            .to_owned();
        let classify = section.text("classify_endpoint")?;
        let classify_url = tokenize_endpoint(
            Some(classify.as_deref().unwrap_or("/classify")),
            Some(&base),
        )
        .map_err(|error| format!("Inference model '{alias}' {}", error.message))?;
        let auth = match section.text("api_key_env")? {
            Some(env) => Auth::Bearer { env },
            None => Auth::None,
        };
        Ok(Vllm {
            identity: format!("vllm/1 {base} {model}"),
            shared_identity: format!("vllm/1 {model}"),
            chat: Chat {
                url: format!("{base}/chat/completions"),
                auth: Arc::new(auth),
                headers: Vec::new(),
                budget_field: "max_tokens",
                sends_model: true,
            },
            classify_url,
        })
    }

    pub(super) fn token_auth(&self) -> super::openai::TokenAuth {
        self.chat.token_auth()
    }
}

impl Provider for Vllm {
    fn identity(&self) -> &str {
        &self.identity
    }

    fn shared_identity(&self) -> &str {
        &self.shared_identity
    }

    fn complete(&self, request: &Request, attempt: Attempt) -> Answer<Generation> {
        self.chat.generate(request, attempt)
    }

    fn score(&self, request: &Request, attempt: Attempt) -> Answer<Generation> {
        self.chat.generate(request, attempt)
    }

    fn classify(&self, request: &Request, attempt: Attempt) -> Answer<Classification> {
        if !request.tools.is_empty() {
            // `/classify` reads only its input; tools would be dropped unsent (S-E-10).
            return Box::pin(std::future::ready(Err(ProviderError::invalid_input(
                "classifies through a vLLM /classify endpoint, which cannot carry tools",
            ))));
        }
        let chat = self.chat.clone();
        let url = self.classify_url.clone();
        let body = classify_body(request);
        Box::pin(async move {
            let replied = chat.post_raw(&url, &body, attempt).await?;
            read_classify(
                &http::model_json(&replied, super::openai::prompt_input)?,
                replied.status,
            )
        })
    }
}

/// A `/classify` body: the input builder's text, or the messages' contents.
#[must_use]
pub fn classify_body(request: &Request) -> Exact {
    let input = match &request.text {
        Some(text) => Exact::from(text.clone()),
        None => Exact::Array(
            request
                .messages
                .iter()
                .map(|message| match message.get("content") {
                    Some(Exact::Null) | None => Exact::from(""),
                    Some(content) => content.clone(),
                })
                .collect(),
        ),
    };
    Exact::object([("input", input), ("model", request.model.as_str().into())])
}

/// A `/classify` reply: each `data` entry's `probs` is one chunk.
///
/// # Errors
///
/// `provider_error` for a reply without data; `invalid_output` for probabilities that are not
/// numbers or bad usage counts.
pub fn read_classify(reply: &Json, status: u16) -> Result<Answered<Classification>, ProviderError> {
    let data = reply
        .get("data")
        .and_then(Json::as_array)
        .ok_or(ProviderError::malformed(Some(status)))?;
    let chunks = data
        .iter()
        .map(|entry| {
            entry
                .get("probs")
                .and_then(Json::as_array)
                .ok_or_else(|| {
                    ProviderError::invalid_output("returned a classification without probs")
                })?
                .iter()
                .map(|p| {
                    p.as_f64().ok_or_else(|| {
                        ProviderError::invalid_output(
                            "returned a classification that is not lists of numbers",
                        )
                    })
                })
                .collect::<Result<Vec<f64>, _>>()
        })
        .collect::<Result<Classification, _>>()?;
    let usage = reply
        .get("usage")
        .map(|usage| -> Result<ReportedUsage, ProviderError> {
            let input = usage.get("prompt_tokens");
            let output = usage.get("completion_tokens");
            if !counts_reported([input]) {
                return Ok(if counts_reported([output]) {
                    ReportedUsage::OutputOnly(count(output)?.into())
                } else {
                    ReportedUsage::Missing
                });
            }
            Ok(Usage {
                input_tokens: count(input)?,
                output_tokens: count(output)?,
                ..Usage::default()
            }
            .into())
        })
        .transpose()?
        .unwrap_or_default();
    Ok(Answered {
        value: chunks,
        usage,
    })
}

/// A remote request counter: a vLLM `/tokenize` endpoint (S-E-38 point 4).
pub struct Tokenize {
    identity: String,
    shared_identity: String,
    url: String,
    model: String,
    count_field: String,
    auth: Arc<Auth>,
}

impl Tokenize {
    /// The counter of `endpoint`, naming `model`, reading `count_field`.
    #[must_use]
    pub fn new(endpoint: String, model: String, count_field: Option<String>) -> Tokenize {
        let count_field = count_field.unwrap_or_else(|| "count".to_owned());
        Tokenize {
            identity: format!("vllm-tokenize/1 {endpoint} {model} {count_field}"),
            shared_identity: format!("vllm-tokenize/1 {model} {count_field}"),
            url: endpoint,
            model,
            count_field,
            auth: Arc::new(Auth::None),
        }
    }

    /// The credentials this counter sends on each `/tokenize` request.
    #[must_use]
    pub fn with_auth(mut self, auth: Arc<Auth>) -> Tokenize {
        self.auth = auth;
        self
    }

    /// The body of a count of `request` (`VLLMTokenAdapter.tokenize`'s).
    #[must_use]
    pub fn body(&self, request: &Request) -> Body {
        let mut body = Body::default();
        body.plain("model", json!(self.model));
        body.exact("messages", Exact::from(request.messages.clone()));
        body.plain("add_generation_prompt", json!(true));
        body.plain("return_token_strs", json!(false));
        body.tools(request.tools.clone());
        body
    }
}

impl Provider for Tokenize {
    fn identity(&self) -> &str {
        &self.identity
    }

    fn shared_identity(&self) -> &str {
        &self.shared_identity
    }

    fn count(&self, request: &Request, attempt: Attempt) -> Answer<u64> {
        let chat = Chat {
            url: self.url.clone(),
            auth: Arc::clone(&self.auth),
            headers: Vec::new(),
            budget_field: "max_tokens",
            sends_model: true,
        };
        let body = self.body(request);
        let field = self.count_field.clone();
        Box::pin(async move {
            let replied = chat.post(&chat.url, &body, attempt).await?;
            let reply = http::json(&replied)?;
            let value = reply.get(&field).and_then(Json::as_u64).ok_or_else(|| {
                ProviderError::invalid_output(format!(
                    "returned a token count reply without a non-negative integer {field}"
                ))
            })?;
            Ok(Answered::bare(value))
        })
    }
}
