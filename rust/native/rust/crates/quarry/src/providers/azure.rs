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

//! `azure_openai`: Chat Completions on an Azure `OpenAI` resource, routed by deployment, with an
//! API key or a Microsoft Entra ID bearer token.
//!
//! The endpoint is the resource URL (`https://<resource>.openai.azure.com`). Section
//! `azure_openai:` holds `deployment` (default: the model), `api_version` (default
//! `2024-10-21`) and `auth`, one of:
//!
//! - `{type: api_key, api_key_env}` (the default, `AZURE_OPENAI_API_KEY`), sent as `api-key`;
//! - `{type: client_secret, tenant_id, client_id, client_secret_env, authority?}`;
//! - `{type: federated, tenant_id, client_id, token_file, authority?}` (workload identity;
//!   `token_file` defaults to `AZURE_FEDERATED_TOKEN_FILE`);
//! - `{type: command, command: [argv...]}`, such as `az account get-access-token`;
//! - `{type: file, path}`, a file that holds the token.

use std::path::PathBuf;
use std::sync::Arc;

use super::auth::Auth;
use super::auth::entra::Flow;
use super::openai::{Chat, ChatAdapter};
use super::registry::{Section, SettingsError};
use crate::services::json::Json;

/// The API version sent when the section names none.
pub const API_VERSION: &str = "2024-10-21";

const AUTHORITY: &str = "https://login.microsoftonline.com";

/// The adapter of `model` on resource `endpoint`.
///
/// # Errors
///
/// No endpoint, or a section that does not say how to authenticate.
pub fn build(
    model: &str,
    endpoint: Option<&str>,
    section: &Section<'_>,
) -> Result<ChatAdapter, SettingsError> {
    section.only(&["deployment", "api_version", "auth"])?;
    let resource = endpoint
        .ok_or_else(|| format!("{} need endpoint: the resource URL", section.owner()))?
        .trim_end_matches('/');
    let deployment = section
        .text("deployment")?
        .unwrap_or_else(|| model.to_owned());
    let version = section
        .text("api_version")?
        .unwrap_or_else(|| API_VERSION.to_owned());
    let auth = auth(&section.section("auth")?)?;
    let url = format!(
        "{resource}/openai/deployments/{}/chat/completions?api-version={}",
        super::auth::encode(&deployment),
        super::auth::encode(&version)
    );
    Ok(ChatAdapter::with_shared_identity(
        format!("azure_openai/2 {resource} {deployment} {version} {model}"),
        format!("azure_openai/2 {deployment} {version} {model}"),
        Chat {
            url,
            auth: Arc::new(auth),
            headers: Vec::new(),
            budget_field: "max_completion_tokens",
            sends_model: true,
        },
    )
    .with_azure_functions())
}

/// Azure requires an argument string on the legacy assistant function call.
pub(super) fn legacy_arguments(message: &Json) -> Json {
    let Some(function) = message.get("function_call") else {
        return message.clone();
    };
    let Some(fields) = function.as_object() else {
        return message.clone();
    };
    if message.get("role").and_then(Json::as_str) != Some("assistant")
        || function
            .get("arguments")
            .is_some_and(|args| !args.is_null())
    {
        return message.clone();
    }
    let mut fields = fields.to_vec();
    if let Some((_, value)) = fields.iter_mut().find(|(key, _)| &*key.text == "arguments") {
        *value = Json::from("");
    } else {
        fields.push(("arguments".into(), Json::from("")));
    }
    let function = Json::object(fields);
    Json::object(
        message
            .as_object()
            .expect("a message holds a function_call")
            .iter()
            .map(|(key, value)| {
                (
                    key.clone(),
                    if &*key.text == "function_call" {
                        function.clone()
                    } else {
                        value.clone()
                    },
                )
            }),
    )
}

fn auth(section: &Section<'_>) -> Result<Auth, SettingsError> {
    let kind = section
        .text("type")?
        .unwrap_or_else(|| "api_key".to_owned());
    let required = |field: &str| {
        section
            .text(field)?
            .ok_or_else(|| format!("{} type {kind} needs {field}", section.owner()))
    };
    let authority = || -> Result<String, SettingsError> {
        Ok(section
            .text("authority")?
            .unwrap_or_else(|| AUTHORITY.to_owned())
            .trim_end_matches('/')
            .to_owned())
    };
    Ok(match kind.as_str() {
        "api_key" => {
            section.only(&["type", "api_key_env"])?;
            Auth::Header {
                name: "api-key",
                env: section
                    .text("api_key_env")?
                    .unwrap_or_else(|| "AZURE_OPENAI_API_KEY".to_owned()),
            }
        }
        "client_secret" => {
            section.only(&[
                "type",
                "tenant_id",
                "client_id",
                "client_secret_env",
                "authority",
            ])?;
            Auth::Token(
                Flow::Secret {
                    authority: authority()?,
                    tenant: required("tenant_id")?,
                    client: required("client_id")?,
                    secret_env: section
                        .text("client_secret_env")?
                        .unwrap_or_else(|| "AZURE_CLIENT_SECRET".to_owned()),
                }
                .cached(),
            )
        }
        "federated" => {
            section.only(&["type", "tenant_id", "client_id", "token_file", "authority"])?;
            let file = match section.text("token_file")? {
                Some(file) => file,
                None => std::env::var("AZURE_FEDERATED_TOKEN_FILE").map_err(|_| {
                    format!(
                        "{} type federated needs token_file or AZURE_FEDERATED_TOKEN_FILE",
                        section.owner()
                    )
                })?,
            };
            Auth::Token(
                Flow::Federated {
                    authority: authority()?,
                    tenant: required("tenant_id")?,
                    client: required("client_id")?,
                    file: PathBuf::from(file),
                }
                .cached(),
            )
        }
        "command" => {
            section.only(&["type", "command"])?;
            let command = section
                .list("command")?
                .filter(|argv| !argv.is_empty())
                .ok_or_else(|| {
                    format!("{} type command needs command: [argv...]", section.owner())
                })?;
            Auth::Token(Flow::Command(command).cached())
        }
        "file" => {
            section.only(&["type", "path"])?;
            Auth::Token(Flow::File(PathBuf::from(required("path")?)).cached())
        }
        other => {
            return Err(format!(
                "{} type {other} is unknown; the types are api_key, client_secret, federated, \
                 command and file",
                section.owner()
            )
            .into());
        }
    })
}
