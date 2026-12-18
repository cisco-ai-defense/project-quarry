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

//! The adapter registry: an alias's adapter by its `adapter:` name, built when the policy
//! loads, each adapter checking its own section (the alias's key named after it). The default
//! adapter `litellm` maps to these adapters by the model's provider prefix, as `LiteLLM` routes
//! it (`openai/`, `azure/`, `anthropic/`, `gemini/`, `vertex_ai/`, `bedrock/`,
//! `hosted_vllm/`, `openrouter/`, and bare `OpenAI` and Anthropic model names).

use std::sync::Arc;

use indexmap::IndexMap;

use super::openai::{ChatAdapter, TokenAuth};
use super::transport::{Limited, Transport};
use super::{Capabilities, Provider, anthropic, azure, gemini, limit, vertex, vllm};
use crate::config::{ModelConfig, Node, RateLimit};

/// A refusal of an alias's adapter settings: its text, and the settings key at fault when one
/// key is, written from the alias (`openai.organization`, `azure_openai.auth.type`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingsError {
    /// The refusal's text.
    pub message: String,
    /// The dotted key at fault under `models.<alias>`, or None for the alias as a whole.
    pub key: Option<String>,
}

impl From<String> for SettingsError {
    fn from(message: String) -> Self {
        SettingsError { message, key: None }
    }
}

impl From<SettingsError> for String {
    fn from(error: SettingsError) -> Self {
        error.message
    }
}

impl std::fmt::Display for SettingsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for SettingsError {}

/// An alias's section of adapter settings.
pub struct Section<'a> {
    owner: String,
    path: String,
    entries: &'a [(String, Node)],
    capture: Vec<reqwest::header::HeaderName>,
}

impl<'a> Section<'a> {
    /// The section `node` of alias `alias` for adapter `adapter`.
    ///
    /// # Errors
    ///
    /// A section that is not a mapping.
    pub fn new(
        alias: &str,
        adapter: &str,
        node: Option<&'a Node>,
    ) -> Result<Section<'a>, SettingsError> {
        let owner = format!("Inference model '{alias}'");
        let entries = match node {
            None => &[][..],
            Some(node) if node.is_null() => &[][..],
            Some(node) => node.as_map().ok_or_else(|| SettingsError {
                message: format!("{owner} {adapter} settings must be a mapping"),
                key: Some(adapter.to_owned()),
            })?,
        };
        let mut section = Section {
            owner: format!("{owner} {adapter} settings"),
            path: adapter.to_owned(),
            entries,
            capture: Vec::new(),
        };
        if crate::config::PROVIDER_ADAPTERS.contains(&adapter)
            && let Some(names) = section.list("capture_response_headers")?
        {
            for name in names {
                let name =
                    reqwest::header::HeaderName::from_bytes(name.as_bytes()).map_err(|_| {
                        section.refuse(
                            "capture_response_headers",
                            "contains an invalid HTTP header name",
                        )
                    })?;
                if !section.capture.contains(&name) {
                    section.capture.push(name);
                }
            }
        }
        Ok(section)
    }

    /// `Inference model '<alias>' <adapter> settings`.
    #[must_use]
    pub fn owner(&self) -> &str {
        &self.owner
    }

    /// The refusal `{owner} field {field} {fault}`, at the key of `field`.
    #[must_use]
    pub fn refuse(&self, field: &str, fault: &str) -> SettingsError {
        SettingsError {
            message: format!("{} field {field} {fault}", self.owner),
            key: Some(format!("{}.{field}", self.path)),
        }
    }

    /// Fails on a field outside `fields`.
    ///
    /// # Errors
    ///
    /// The first unknown field, at its key.
    pub fn only(&self, fields: &[&str]) -> Result<(), SettingsError> {
        match self.entries.iter().find(|(key, _)| {
            !(fields.contains(&key.as_str())
                || key == "capture_response_headers"
                    && crate::config::PROVIDER_ADAPTERS.contains(&self.path.as_str()))
        }) {
            Some((key, _)) => Err(SettingsError {
                message: format!(
                    "{} have no field {key}; the fields are {}",
                    self.owner,
                    fields.join(", ")
                ),
                key: Some(format!("{}.{key}", self.path)),
            }),
            None => Ok(()),
        }
    }

    /// The node of `field`.
    #[must_use]
    pub fn node(&self, field: &str) -> Option<&'a Node> {
        self.entries
            .iter()
            .find(|(key, _)| key == field)
            .map(|(_, node)| node)
            .filter(|node| !node.is_null())
    }

    /// The text of `field`.
    ///
    /// # Errors
    ///
    /// A value that is not a non-empty string.
    pub fn text(&self, field: &str) -> Result<Option<String>, SettingsError> {
        match self.node(field) {
            None => Ok(None),
            Some(node) => node
                .as_str()
                .filter(|text| !text.is_empty())
                .map(|text| Some(text.to_owned()))
                .ok_or_else(|| self.refuse(field, "must be a non-empty string")),
        }
    }

    /// The API key variable used by the `OpenAI` and Anthropic transports.
    pub(super) fn api_key_env(&self, default: &str) -> Result<String, SettingsError> {
        Ok(self
            .text("api_key_env")?
            .unwrap_or_else(|| default.to_owned()))
    }

    /// The strings of mapping `field`, in written order.
    ///
    /// # Errors
    ///
    /// A value that is not a mapping of strings.
    pub fn texts(&self, field: &str) -> Result<Vec<(String, String)>, SettingsError> {
        let Some(node) = self.node(field) else {
            return Ok(Vec::new());
        };
        let invalid = || self.refuse(field, "must map names to strings");
        node.as_map()
            .ok_or_else(invalid)?
            .iter()
            .map(|(key, value)| Ok((key.clone(), value.as_str().ok_or_else(invalid)?.to_owned())))
            .collect()
    }

    /// The section of mapping `field`.
    ///
    /// # Errors
    ///
    /// A value that is not a mapping.
    pub fn section(&self, field: &str) -> Result<Section<'a>, SettingsError> {
        let entries = match self.node(field) {
            None => &[][..],
            Some(node) => node
                .as_map()
                .ok_or_else(|| self.refuse(field, "must be a mapping"))?,
        };
        Ok(Section {
            owner: format!("{} field {field}", self.owner),
            path: format!("{}.{field}", self.path),
            entries,
            capture: Vec::new(),
        })
    }

    /// The strings of sequence `field`.
    ///
    /// # Errors
    ///
    /// A value that is not a sequence of strings.
    pub fn list(&self, field: &str) -> Result<Option<Vec<String>>, SettingsError> {
        let Some(node) = self.node(field) else {
            return Ok(None);
        };
        let invalid = || self.refuse(field, "must be a list of strings");
        let crate::config::Value::Seq(items) = &node.value else {
            return Err(invalid());
        };
        items
            .iter()
            .map(|item| item.as_str().map(str::to_owned).ok_or_else(invalid))
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }
}

/// The adapter that serves an alias and the upstream model it sends.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Route {
    /// The adapter's name.
    pub adapter: &'static str,
    /// The model as the adapter sends it.
    pub model: String,
    /// The endpoint, when the route sets one.
    pub endpoint: Option<String>,
    /// The API key variable, when the route sets one.
    pub api_key_env: Option<&'static str>,
}

/// The route of alias config `config`, or None for an adapter that is not a provider adapter
/// (a host adapter, an application adapter) or a `litellm` model of no provider prefix this
/// engine calls.
#[must_use]
pub fn route(config: &ModelConfig) -> Option<Route> {
    let model = config.model.as_str();
    let named = |adapter: &'static str, model: &str| Route {
        adapter,
        model: model.to_owned(),
        endpoint: None,
        api_key_env: None,
    };
    if let Some(adapter) = crate::config::PROVIDER_ADAPTERS
        .iter()
        .find(|adapter| **adapter == config.adapter)
    {
        return Some(named(adapter, model));
    }
    if config.adapter != crate::config::DEFAULT_ADAPTER {
        return None;
    }
    let (prefix, rest) = model.split_once('/').unwrap_or(("", model));
    Some(match prefix {
        "openai" => named("openai", rest),
        "azure" => named("azure_openai", rest),
        "anthropic" => named("anthropic", rest),
        "gemini" => named("gemini", rest),
        "vertex_ai" => named("vertex", rest),
        "bedrock" => named("bedrock", rest.strip_prefix("converse/").unwrap_or(rest)),
        "hosted_vllm" => named("vllm", rest),
        "openrouter" => Route {
            endpoint: Some("https://openrouter.ai/api/v1".to_owned()),
            api_key_env: Some("OPENROUTER_API_KEY"),
            ..named("openai_compatible", rest)
        },
        "" if ["gpt-", "o1", "o3", "o4", "chatgpt-"]
            .iter()
            .any(|p| model.starts_with(p)) =>
        {
            named("openai", model)
        }
        "" if model.starts_with("claude-") => named("anthropic", model),
        _ => return None,
    })
}

/// Validate the selected provider's section before any rule builds a transport.
pub(crate) fn validate_section(alias: &str, config: &ModelConfig) -> Result<(), SettingsError> {
    if let Some(route) = route(config) {
        provider_section(alias, route.adapter, config.provider.as_ref())?;
    }
    Ok(())
}

fn provider_section<'a>(
    alias: &str,
    provider: &str,
    settings: Option<&'a Node>,
) -> Result<Section<'a>, SettingsError> {
    let section = Section::new(alias, provider, settings)?;
    let allowed: &[&str] = match provider {
        "openai" => &["api_key_env", "organization", "project"],
        "openai_compatible" => &["api_key_env", "headers"],
        "azure_openai" => &["deployment", "api_version", "auth"],
        "vllm" => &["api_key_env", "classify_endpoint"],
        "anthropic" => &["api_key_env", "version", "max_tokens"],
        "gemini" => &["api_key_env"],
        "vertex" => &["project", "publisher", "max_tokens", "credentials_file"],
        "bedrock" => &["max_tokens"],
        _ => &[],
    };
    section.only(allowed)?;
    Ok(section)
}

/// What the adapter of `route` serves for `config` (its declared capabilities, S-E-1): the one
/// owner of every adapter's capabilities, read by the load check.
#[must_use]
pub fn capabilities(route: &Route, config: &ModelConfig) -> Capabilities {
    match route.adapter {
        "openai" | "azure_openai" | "openai_compatible" => super::openai::CHAT,
        "vllm" => vllm::capabilities(),
        "anthropic" => anthropic::CAPABILITIES,
        "gemini" => gemini::CAPABILITIES,
        "vertex" => match Section::new("", "vertex", config.provider.as_ref()) {
            Ok(section) => vertex::capabilities(&route.model, &section),
            Err(_) => Capabilities::default(),
        },
        #[cfg(feature = "aws")]
        "bedrock" => super::bedrock::CAPABILITIES,
        _ => Capabilities::default(),
    }
}

/// Why alias config `config` cannot serve `operation`, when its adapter's capabilities lack
/// what it needs (S-E-1): the adapter's name and the reason.
#[must_use]
pub fn lacks(config: &ModelConfig, operation: &str) -> Option<String> {
    if operation == "score"
        && config.score_reads_written_token()
        && config
            .score
            .as_ref()
            .is_some_and(|score| score.negative_token.is_none() || score.positive_token.is_none())
    {
        return Some(format!(
            "its {} adapter requires score.output.answer_tokens to read the written token",
            config.adapter
        ));
    }
    let route = route(config)?;
    let reads_logprobs = config
        .score
        .as_ref()
        .is_some_and(|score| score.probabilities_field.is_some());
    let capabilities = capabilities(&route, config);
    let reason = if operation == "input_tokens"
        && config
            .tokens
            .as_ref()
            .is_some_and(|t| t.adapter == route.adapter)
        && !capabilities.count
    {
        Some("counts no tokens remotely")
    } else {
        capabilities.lacks(operation, reads_logprobs)
    }?;
    Some(format!("its {} adapter {reason}", route.adapter))
}

/// The missing environment credentials for a native Anthropic route.
///
/// # Errors
///
/// The alias's provider section does not specify a valid API key environment variable.
pub fn missing_anthropic_credentials(
    alias: &str,
    config: &ModelConfig,
) -> Result<Option<Vec<String>>, SettingsError> {
    let section = Section::new(alias, "anthropic", config.provider.as_ref())?;
    Ok(anthropic::credentials(&section)?.missing_environment())
}

/// Refuses a provider alias when the local configuration proves every call would fail.
pub(crate) fn require_credentials(alias: &str, config: &ModelConfig) -> Result<(), SettingsError> {
    if route(config).is_some_and(|route| route.adapter == "anthropic") {
        if let Some(names) = missing_anthropic_credentials(alias, config)? {
            return Err(format!(
                "Inference model '{alias}' needs {} in the environment",
                names.join(" or ")
            )
            .into());
        }
        return Ok(());
    }
    if config.adapter != crate::config::DEFAULT_ADAPTER {
        return Ok(());
    }
    let Some((provider, _)) = config.model.split_once('/') else {
        return Ok(());
    };
    match provider {
        "openai" => {
            let section = Section::new(alias, provider, config.provider.as_ref())?;
            let variable = section.api_key_env(super::openai::API_KEY_ENV)?;
            if super::auth::key(&variable).is_err() {
                return Err(format!(
                    "Inference model '{alias}' needs {variable} in the environment"
                )
                .into());
            }
        }
        #[cfg(feature = "aws")]
        "bedrock" => {
            if let Some(profile) = &config.aws_profile {
                super::bedrock::require_profile(alias, profile, config.region.as_deref())?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Why alias `alias` of config `config` has no route though its adapter is `litellm`, the
/// one adapter whose route its model's provider prefix chooses; None for any other alias.
#[must_use]
pub fn unrouted(alias: &str, config: &ModelConfig) -> Option<String> {
    if config.adapter != crate::config::DEFAULT_ADAPTER || route(config).is_some() {
        return None;
    }
    let model = &config.model;
    let named = match model.split_once('/') {
        Some((prefix, _)) => format!("names LiteLLM provider '{prefix}/'"),
        None => "names no LiteLLM provider".to_owned(),
    };
    Some(format!(
        "Inference model '{alias}' model '{model}' {named}, and this version of Quarry calls \
         only openai/, azure/, anthropic/, gemini/, vertex_ai/, bedrock/, hosted_vllm/ and \
         openrouter/ models and bare OpenAI and Anthropic model names; write the model with one \
         of these prefixes, or set adapter: openai_compatible with the provider's endpoint"
    ))
}

/// The provider of alias `alias` that this engine serves itself: a `pii_finders` alias's
/// finder when its `model` names one (`crate::pii::is_finder`), or a built-in provider
/// adapter's transport, which `finish` completes (host builders, shared heads; a finder reads
/// neither, since it serves only `spans`); None for an alias that neither serves (a host or
/// application adapter's, or an unrouted one, [`unrouted`]).
///
/// # Errors
///
/// The finder's or the adapter's refusal of the alias's settings.
pub fn provider(
    alias: &str,
    config: &ModelConfig,
    limits: &IndexMap<String, RateLimit>,
    finish: impl FnOnce(Transport) -> Transport,
) -> Result<Option<Arc<dyn crate::services::effect::Provider>>, SettingsError> {
    if config.adapter == crate::pii::ADAPTER && crate::pii::is_finder(config) {
        return Ok(Some(Arc::new(crate::pii::build(alias, config)?)));
    }
    Ok(build(alias, config, limits)?
        .map(|transport| Arc::new(finish(transport)) as Arc<dyn crate::services::effect::Provider>))
}

/// The transport of alias `alias`, or None for an alias that is no provider adapter's.
///
/// # Errors
///
/// The adapter's refusal of its section or of the alias's settings.
fn build(
    alias: &str,
    config: &ModelConfig,
    limits: &IndexMap<String, RateLimit>,
) -> Result<Option<Transport>, SettingsError> {
    let Some(route) = route(config) else {
        return Ok(None);
    };
    let section = provider_section(alias, route.adapter, config.provider.as_ref())?;
    let endpoint = config.endpoint.as_deref().or(route.endpoint.as_deref());
    let model = route.model.as_str();
    let (adapter, token_auth): (Arc<dyn Provider>, Option<TokenAuth>) = match route.adapter {
        "openai" => (
            Arc::new(ChatAdapter::openai(model, endpoint, &section)?),
            None,
        ),
        "openai_compatible" => {
            let chat = match route.api_key_env {
                Some(env) => {
                    ChatAdapter::compatible_with_default_key(model, endpoint, Some(env), &section)?
                }
                None => ChatAdapter::compatible(model, endpoint, &section)?,
            };
            let auth = chat.token_auth();
            (Arc::new(chat), Some(auth))
        }
        "azure_openai" => (Arc::new(azure::build(model, endpoint, &section)?), None),
        "vllm" => {
            let server = vllm::Vllm::build(alias, model, config, &section)?;
            let auth = server.token_auth();
            (Arc::new(server), Some(auth))
        }
        "anthropic" => (
            Arc::new(anthropic::Anthropic::build(model, endpoint, &section)?),
            None,
        ),
        "gemini" => (Arc::new(gemini::build(model, endpoint, &section)?), None),
        "vertex" => (vertex::build(model, config, &section)?, None),
        #[cfg(feature = "aws")]
        "bedrock" => (
            Arc::new(super::bedrock::Bedrock::build(model, config, &section)?),
            None,
        ),
        // The one routed adapter a build can leave out: `bedrock` without the `aws` feature.
        other => {
            return Err(format!(
                "Inference model '{alias}' adapter '{other}' is not built into this build of \
                 Quarry; build Quarry with its default `aws` feature"
            )
            .into());
        }
    };
    let limited = |model: &str| Limited {
        model: model.to_owned(),
        settings: limit::settings_of(limits, model),
    };
    let limit = limited(&config.model);
    let counter = match crate::tokens::remote::CountSource::of(config) {
        Ok(Some(crate::tokens::remote::CountSource::Remote {
            endpoint,
            model,
            count_field,
        })) => {
            let tokenizer_model = config
                .tokens
                .as_ref()
                .and_then(|tokens| tokens.model.clone())
                .unwrap_or_else(|| config.model.clone());
            let mut tokenize = vllm::Tokenize::new(endpoint.clone(), model, count_field);
            if let Some(auth) = token_auth
                && same_origin(&endpoint, &auth.url)
            {
                tokenize = tokenize.with_auth(auth.auth);
            }
            let counter: Arc<dyn Provider> = Arc::new(tokenize);
            Some((counter, limited(&tokenizer_model)))
        }
        Ok(_) => None,
        Err(error) => return Err(format!("Inference model '{alias}' {}", error.message).into()),
    };
    Transport::new(adapter, config.clone(), &route.model, limit, counter)
        .map(|transport| {
            Some(
                transport
                    .with_native_sends()
                    .capture_headers(section.capture),
            )
        })
        .map_err(|cause| format!("Inference model '{alias}' {cause}").into())
}

fn same_origin(left: &str, right: &str) -> bool {
    reqwest::Url::parse(left)
        .ok()
        .zip(reqwest::Url::parse(right).ok())
        .is_some_and(|(left, right)| left.origin() == right.origin())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(adapter: &str, model: &str) -> ModelConfig {
        let text = if adapter.is_empty() {
            format!("models: {{a: {{model: {model}}}}}\n")
        } else {
            format!("models: {{a: {{adapter: {adapter}, model: {model}}}}}\n")
        };
        let document = crate::config::yaml::read(&text)
            .expect("YAML")
            .expect("a document");
        let configuration =
            crate::config::Configuration::from_mapping(&document, std::path::Path::new("."), false)
                .expect("loads");
        configuration.models["a"].clone()
    }

    #[test]
    fn models_route_by_their_provider_prefix_without_an_adapter() {
        let route_of = |model: &str| route(&config("", model)).map(|r| (r.adapter, r.model));
        assert_eq!(
            route_of("openai/gpt-4o"),
            Some(("openai", "gpt-4o".to_owned()))
        );
        assert_eq!(
            route_of("bedrock/converse/us.anthropic.claude-haiku-4-5-20251001-v1:0"),
            Some((
                "bedrock",
                "us.anthropic.claude-haiku-4-5-20251001-v1:0".to_owned()
            ))
        );
        assert_eq!(
            route_of("gpt-4o-mini"),
            Some(("openai", "gpt-4o-mini".to_owned()))
        );
        assert_eq!(route_of("cohere/command"), None);
        assert_eq!(
            route(&config("openai_compatible", "m")).map(|r| r.adapter),
            Some("openai_compatible")
        );
        assert_eq!(route(&config("host_request", "m")), None);
    }
}
