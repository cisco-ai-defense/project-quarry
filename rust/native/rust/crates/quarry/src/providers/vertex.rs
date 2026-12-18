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

//! `vertex`: Vertex AI with Application Default Credentials. Google's models are called with
//! `generateContent` (the Gemini wire format); Anthropic's (`claude-*`) with `rawPredict` (the
//! Messages wire format with `anthropic_version: vertex-2023-10-16`).
//!
//! Section `vertex:` holds `project` (default: the credentials' project, then
//! `GOOGLE_CLOUD_PROJECT`), the alias's `region` (default: `us-central1`),
//! `publisher` (`google` or `anthropic`, default by the model's name) and `max_tokens` (the
//! default reply budget of an Anthropic model, 4096) and `credentials_file` (a credentials
//! file read in place of Application Default Credentials). The endpoint, when set, replaces
//! `https://<location>-aiplatform.googleapis.com`.

use std::sync::Arc;

use super::anthropic;
use super::auth::Auth;
use super::auth::google::Adc;
use super::gemini::{self, Gemini, GenerateContent};
use super::openai::Chat;
use super::registry::{Section, SettingsError};
use super::request::Request;
use super::{Answer, Attempt, Capabilities, Generation, Provider, http};
use crate::config::ModelConfig;

/// What a Vertex model serves, by the publisher its route reaches: Anthropic's models return
/// no log-probabilities.
#[must_use]
pub fn capabilities(model: &str, section: &Section<'_>) -> Capabilities {
    match publisher(model, section).as_deref() {
        Ok("anthropic") => anthropic::CAPABILITIES,
        Ok("google") => gemini::CAPABILITIES,
        _ => Capabilities::default(),
    }
}

/// The publisher a model's route names: the section's `publisher`, else `anthropic` for a
/// `claude` model and `google` otherwise.
fn publisher(model: &str, section: &Section<'_>) -> Result<String, SettingsError> {
    Ok(section.text("publisher")?.unwrap_or_else(|| {
        if model.starts_with("claude") {
            "anthropic"
        } else {
            "google"
        }
        .to_owned()
    }))
}

/// Whether this route sends a Messages body with a top-level stream field.
pub(crate) fn uses_messages(model: &str, config: &ModelConfig) -> bool {
    Section::new("", "vertex", config.provider.as_ref())
        .and_then(|section| publisher(model, &section))
        .is_ok_and(|name| name == "anthropic")
}

/// An Anthropic model on Vertex AI.
pub struct VertexAnthropic {
    identity: String,
    shared_identity: String,
    chat: Chat,
    budget: u64,
}

impl Provider for VertexAnthropic {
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

impl VertexAnthropic {
    fn generate(&self, request: &Request, attempt: Attempt) -> Answer<Generation> {
        let chat = self.chat.clone();
        let body = anthropic::body(request, None, self.budget);
        let schema = request.settings.response_schema.is_some();
        Box::pin(async move {
            let body = body?;
            let replied = chat.post_raw(&chat.url, &body, attempt).await?;
            anthropic::read(
                &http::model_json(&replied, anthropic::billed_input)?,
                replied.status,
                schema,
            )
        })
    }
}

/// The `vertex` adapter of `model`.
///
/// # Errors
///
/// Credentials that cannot be read, no project, or a section field it does not know.
pub fn build(
    model: &str,
    config: &ModelConfig,
    section: &Section<'_>,
) -> Result<Arc<dyn Provider>, SettingsError> {
    section.only(&["project", "publisher", "max_tokens", "credentials_file"])?;
    let adc = match section.text("credentials_file")? {
        Some(path) => std::fs::read(&path)
            .map_err(|error| format!("cannot read Google credentials {path}: {error}"))
            .and_then(|bytes| Adc::of_file(&bytes)),
        None => Adc::find(),
    }
    .map_err(|cause| format!("{} {cause}", section.owner()))?;
    let project = match section.text("project")? {
        Some(project) => project,
        None => adc
            .project
            .clone()
            .or_else(|| std::env::var("GOOGLE_CLOUD_PROJECT").ok())
            .ok_or_else(|| {
                format!(
                    "{} need project: the credentials name none and GOOGLE_CLOUD_PROJECT is unset",
                    section.owner()
                )
            })?,
    };
    let location = config
        .region
        .clone()
        .unwrap_or_else(|| "us-central1".to_owned());
    let publisher = publisher(model, section)?;
    let host = match config.endpoint.as_deref() {
        Some(endpoint) => endpoint.trim_end_matches('/').to_owned(),
        None if location == "global" => "https://aiplatform.googleapis.com".to_owned(),
        None => format!("https://{location}-aiplatform.googleapis.com"),
    };
    let route = format!(
        "{host}/v1/projects/{project}/locations/{location}/publishers/{publisher}/models/{model}"
    );
    let version = if publisher == "google" { 4 } else { 3 };
    let identity = format!("vertex/{version} {route}");
    let shared_identity = format!("vertex/{version} {publisher} {model}");
    let auth = Arc::new(Auth::Token(adc.cached()));
    match publisher.as_str() {
        "google" => Ok(Arc::new(Gemini::with_shared_identity(
            identity,
            shared_identity,
            GenerateContent {
                chat: Chat {
                    url: format!("{route}:generateContent"),
                    auth,
                    headers: Vec::new(),
                    budget_field: "maxOutputTokens",
                    sends_model: false,
                },
            },
        ))),
        "anthropic" => {
            let budget = match section.node("max_tokens") {
                None => super::transport::default_completion_tokens(),
                Some(node) => node
                    .as_i64()
                    .and_then(|n| u64::try_from(n).ok())
                    .filter(|n| *n > 0)
                    .ok_or_else(|| section.refuse("max_tokens", "must be a positive integer"))?,
            };
            Ok(Arc::new(VertexAnthropic {
                identity: format!("{identity} {budget}"),
                shared_identity: format!("{shared_identity} {budget}"),
                chat: Chat {
                    url: format!("{route}:rawPredict"),
                    auth,
                    headers: Vec::new(),
                    budget_field: "max_tokens",
                    sends_model: false,
                },
                budget,
            }))
        }
        other => Err(section.refuse(
            "publisher",
            &format!("{other} is not supported; the publishers are google and anthropic"),
        )),
    }
}
