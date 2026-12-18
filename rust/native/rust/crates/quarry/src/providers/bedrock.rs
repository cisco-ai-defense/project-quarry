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

//! `bedrock`: Amazon Bedrock's Converse API through the AWS SDK, on Quarry's own HTTP client
//! (S-H-38) with the SDK's retries off, so each call is one attempt (S-E-27). Credentials and
//! region come from the alias's `aws_profile` and `region`, else the SDK's default chain.
//! Converse returns no log-probabilities, so a score reads the written verdict token.
//!
//! Section `bedrock:` holds `max_tokens`, the reply budget sent when the request sets
//! none (default 4096).

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Duration;

use aws_config::environment::credentials::EnvironmentVariableCredentialsProvider;
use aws_config::environment::region::EnvironmentVariableRegionProvider;
use aws_config::meta::region::ProvideRegion;
use aws_credential_types::provider::ProvideCredentials;
use aws_credential_types::provider::error::{CredentialsError, TokenError};
use aws_runtime::env_config::file::EnvConfigFiles;
use aws_sdk_bedrockruntime::error::SdkError;
use aws_sdk_bedrockruntime::types::{
    ContentBlock, ConversationRole, ConverseOutput, InferenceConfiguration, Message,
    SpecificToolChoice, StopReason, SystemContentBlock, Tool, ToolChoice, ToolConfiguration,
    ToolInputSchema, ToolResultBlock, ToolResultContentBlock, ToolSpecification, ToolUseBlock,
};
use aws_smithy_runtime_api::client::http::{
    HttpClient, HttpConnector, HttpConnectorFuture, HttpConnectorSettings, SharedHttpConnector,
};
use aws_smithy_runtime_api::client::orchestrator::{HttpRequest, HttpResponse};
use aws_smithy_runtime_api::client::result::ConnectorError;
use aws_smithy_runtime_api::client::runtime_components::RuntimeComponents;
use aws_smithy_types::body::SdkBody;
use aws_smithy_types::{Document, Number};
use aws_types::os_shim_internal::{Env, Fs};
use serde_json::value::{RawValue, to_raw_value};
use serde_json::{Value as Json, json};

use super::anthropic::SCHEMA_TOOL;
use super::converse;
use super::error::ProviderError;
use super::registry::{Section, SettingsError};
use super::request::{ArgumentFormat, Request, Settings, call_arguments_as, json_is_falsy};
use super::transport::within_attempt;
use super::{Answer, Answered, Attempt, Capabilities, Generation, Provider, Stop, http, read};
use crate::config::ModelConfig;
use crate::foundation::numbers::Int;
use crate::foundation::process::PerProcess;
use crate::services::effect::Usage;
use crate::services::json::Json as Exact;
use crate::template::pyjinja::{py_isspace, py_str};

/// Checks the local sources the SDK can use with an explicitly named profile.
pub(super) fn require_profile(
    alias: &str,
    profile: &str,
    region: Option<&str>,
) -> Result<(), SettingsError> {
    let read = || {
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        Ok::<_, std::io::Error>(runtime.block_on(async {
            // The SDK checks environment credentials before the named profile.
            if (region.is_some()
                || EnvironmentVariableRegionProvider::new()
                    .region()
                    .await
                    .is_some())
                && EnvironmentVariableCredentialsProvider::new()
                    .provide_credentials()
                    .await
                    .is_ok()
            {
                return Ok(true);
            }
            aws_config::profile::load(
                &Fs::default(),
                &Env::default(),
                &EnvConfigFiles::default(),
                None,
            )
            .await
            .map(|profiles| profiles.get_profile(profile).is_some())
        }))
    };
    // This loader is synchronous and may be called from a host's Tokio runtime.
    let configured = if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .spawn_scoped(scope, read)?
                .join()
                .map_err(|_| std::io::Error::other("profile reader panicked"))?
        })
    } else {
        read()
    }
    .map_err(|error| format!("Inference model '{alias}' could not check AWS profiles: {error}"))?
    .map_err(|_| format!("Inference model '{alias}' could not read the AWS profile files"))?;
    if !configured {
        return Err(format!(
            "Inference model '{alias}' uses AWS profile '{profile}', which is not configured"
        )
        .into());
    }
    Ok(())
}

/// What Converse serves.
pub const CAPABILITIES: Capabilities = Capabilities {
    complete: true,
    score: true,
    logprobs: false,
    classify: false,
    spans: false,
    count: false,
};

/// The AWS SDK's HTTP client: Quarry's shared `reqwest` client.
#[derive(Clone, Debug)]
pub struct QuarryHttp;

/// The same AWS transport using the shared tier's own connect and operation budgets.
#[derive(Clone, Debug)]
pub(crate) struct DynamoHttp(pub(crate) Duration);

#[derive(Clone, Debug)]
struct QuarryConnector {
    connect_timeout: Option<Duration>,
    read_timeout: Option<Duration>,
    bedrock: bool,
}

impl HttpClient for QuarryHttp {
    fn http_connector(
        &self,
        settings: &HttpConnectorSettings,
        _components: &RuntimeComponents,
    ) -> SharedHttpConnector {
        SharedHttpConnector::new(QuarryConnector {
            connect_timeout: settings.connect_timeout(),
            read_timeout: settings.read_timeout(),
            bedrock: true,
        })
    }
}

impl HttpClient for DynamoHttp {
    fn http_connector(
        &self,
        settings: &HttpConnectorSettings,
        _components: &RuntimeComponents,
    ) -> SharedHttpConnector {
        SharedHttpConnector::new(QuarryConnector {
            connect_timeout: Some(self.0),
            read_timeout: settings.read_timeout(),
            bedrock: false,
        })
    }
}

/// A failure of Quarry's HTTP client that the AWS SDK carries to [`sdk_error`] unchanged, so
/// a Bedrock attempt fails as every other provider's does (S-E-24, S-E-25).
#[derive(Debug)]
struct Sent(ProviderError);

impl std::fmt::Display for Sent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0.message("bedrock"))
    }
}

impl std::error::Error for Sent {}

impl HttpConnector for QuarryConnector {
    fn call(&self, request: HttpRequest) -> HttpConnectorFuture {
        let read_timeout = self.read_timeout;
        let connect_timeout = self.connect_timeout;
        let bedrock = self.bedrock;
        HttpConnectorFuture::new(async move {
            let failed = |error: ProviderError| {
                if error.code == "timeout" {
                    ConnectorError::timeout(Box::new(Sent(error)))
                } else {
                    ConnectorError::io(Box::new(Sent(error)))
                }
            };
            let stream = request.uri().ends_with("/converse-stream");
            let model = bedrock && (stream || request.uri().ends_with("/converse"));
            let settings = if model {
                super::transport::transport_config()
            } else {
                crate::config::TransportConfig::default()
            };
            // Model calls have one deadline through headers. Smithy and DynamoDB
            // still supply independent budgets for their non-model operations.
            let client = if model {
                http::model_client()
            } else {
                http::pooled_client(connect_timeout, settings.http_pool_idle)
            }
            .map_err(failed)?;
            let read_timeout = if model { None } else { read_timeout };
            // A client-wide read timeout would start during the handshake.
            let body_idle = bedrock.then_some(settings.bedrock_stream_idle);
            let method = reqwest::Method::from_bytes(request.method().as_bytes())
                .map_err(|error| ConnectorError::other(Box::new(error), None))?;
            let mut builder = client.request(method, request.uri());
            for (name, value) in request.headers() {
                builder = builder.header(name, value);
            }
            let body = request.body().bytes().unwrap_or_default().to_vec();
            let headers = async move {
                let request = builder
                    .body(body)
                    .build()
                    .map_err(|error| failed(http::transport(&error)))?;
                if read_timeout.is_some_and(|limit| limit.is_zero()) {
                    return Err(failed(ProviderError::timeout()));
                }
                if model {
                    super::transport::begin_model_send(request.url()).map_err(failed)?;
                }
                let send = client.execute(request);
                let transport = |error: reqwest::Error| {
                    let error = http::transport(&error);
                    if model && error.delivery.unsent() {
                        super::transport::note_unsent();
                    }
                    failed(error)
                };
                match read_timeout {
                    Some(limit) => tokio::time::timeout(limit, send)
                        .await
                        .map_err(|_| failed(ProviderError::timeout()))?
                        .map_err(transport),
                    None => send.await.map_err(transport),
                }
            };
            let response = headers.await?;
            if model {
                super::transport::record_headers(response.headers());
            }
            async move {
                let status = response.status().as_u16();
                if stream && status == 200 {
                    return Err(failed(stream_reply()));
                }
                let headers: Vec<(String, String)> = response
                    .headers()
                    .iter()
                    .filter_map(|(name, value)| {
                        Some((name.to_string(), value.to_str().ok()?.to_owned()))
                    })
                    .collect();
                let retry = http::RetryHeaders::read(response.headers());
                if model {
                    super::transport::note_retry_headers(retry);
                }
                let mut response = response;
                let bytes = http::capped_body_with_idle(&mut response, body_idle)
                    .await
                    .map_err(|cut| failed(retry.apply(cut.error(status))))?;
                let status = aws_smithy_runtime_api::http::StatusCode::try_from(status)
                    .map_err(|error| ConnectorError::other(Box::new(error), None))?;
                let mut reply = HttpResponse::new(status, SdkBody::from(bytes));
                for (name, value) in headers {
                    reply.headers_mut().append(name, value);
                }
                Ok(reply)
            }
            .await
        })
    }
}

async fn region_of(
    explicit: Option<String>,
    profile: Option<&str>,
    model: &str,
) -> aws_config::Region {
    let arn_region = || {
        let start = model.find("arn:")?;
        let mut fields = model[start..].split(':');
        if fields.nth(2)? != "bedrock" {
            return None;
        }
        let region = fields.next()?;
        (!region.is_empty()).then(|| region.to_owned())
    };
    if let Some(region) = explicit
        .or_else(arn_region)
        .or_else(|| std::env::var("AWS_REGION_NAME").ok())
    {
        return aws_config::Region::new(region);
    }
    if let Some(region) = EnvironmentVariableRegionProvider::new().region().await {
        return region;
    }
    let profile_region = match profile {
        Some(name) => aws_config::profile::region::ProfileFileRegionProvider::builder()
            .profile_name(name)
            .build(),
        None => aws_config::profile::region::ProfileFileRegionProvider::new(),
    };
    profile_region
        .region()
        .await
        .unwrap_or_else(|| aws_config::Region::new("us-west-2"))
}

fn stream_reply() -> ProviderError {
    ProviderError::invalid_output("failed: LiteLLM response has no choices")
}

/// The `bedrock` adapter.
pub struct Bedrock {
    identity: String,
    shared_identity: String,
    profile: Option<String>,
    region: Option<String>,
    endpoint: Option<String>,
    budget: u64,
    /// The SDK client, built on first use in each process generation (S-H-35).
    client: Arc<PerProcess<tokio::sync::OnceCell<aws_sdk_bedrockruntime::Client>>>,
}

impl Bedrock {
    /// The adapter of `model`.
    ///
    /// # Errors
    ///
    /// A section field it does not know or cannot read.
    pub fn build(
        model: &str,
        config: &ModelConfig,
        section: &Section<'_>,
    ) -> Result<Bedrock, SettingsError> {
        section.only(&["max_tokens"])?;
        let budget = match section.node("max_tokens") {
            None => super::transport::default_completion_tokens(),
            Some(node) => node
                .as_i64()
                .and_then(|n| u64::try_from(n).ok())
                .filter(|n| (1..=u64::from(i32::MAX.unsigned_abs())).contains(n))
                .ok_or_else(|| {
                    section.refuse(
                        "max_tokens",
                        &format!(
                            "must be a positive integer of at most {}, which Converse carries",
                            i32::MAX
                        ),
                    )
                })?,
        };
        Ok(Bedrock {
            identity: format!(
                "bedrock-converse/3 {} {} {budget} {model}",
                config.region.as_deref().unwrap_or("(default region)"),
                config.endpoint.as_deref().unwrap_or("(default endpoint)")
            ),
            shared_identity: format!("bedrock-converse/3 {budget} {model}"),
            profile: config.aws_profile.clone(),
            region: config.region.clone(),
            endpoint: config.endpoint.clone(),
            budget,
            client: Arc::new(PerProcess::new()),
        })
    }

    fn generate(&self, request: &Request, attempt: &Attempt) -> Answer<Generation> {
        let deadline = attempt.deadline;
        let profile = self.profile.clone();
        let region = self.region.clone();
        let endpoint = self.endpoint.clone();
        let clients = Arc::clone(&self.client);
        let built = converse_input(request, self.budget);
        let model = request.model.clone();
        let enabled = |name| {
            request
                .settings
                .native
                .as_ref()
                .and_then(|native| native.get(name))
                == Some(&Exact::Bool(true))
        };
        let streaming = enabled("stream");
        let real_stream = streaming && !model.contains("ai21") && !enabled("fake_stream");
        let schema = request.settings.response_schema.is_some();
        Box::pin(async move {
            let (messages, system, inference, tools, additional, documents) = built?;
            let initializing = clients
                .get(tokio::sync::OnceCell::new)
                .get_or_init(|| async {
                    let region = region_of(region, profile.as_deref(), &model).await;
                    let mut loader = aws_config::defaults(aws_config::BehaviorVersion::latest())
                        .http_client(QuarryHttp)
                        .region(region)
                        .identity_cache(aws_config::identity::IdentityCache::no_cache())
                        .retry_config(aws_config::retry::RetryConfig::disabled());
                    if let Some(profile) = &profile {
                        loader = loader.profile_name(profile);
                    }
                    if let Some(endpoint) = &endpoint {
                        loader = loader.endpoint_url(endpoint);
                    }
                    aws_sdk_bedrockruntime::Client::new(&loader.load().await)
                });
            let client =
                within_attempt(deadline, Box::pin(async { Ok(initializing.await) })).await?;
            let mut call = client
                .converse()
                .model_id(model)
                .set_messages(Some(messages))
                .inference_config(inference);
            if !system.is_empty() {
                call = call.set_system(Some(system));
            }
            if let Some(additional) = additional {
                call = call.additional_model_request_fields(additional);
            }
            if let Some(tools) = tools {
                call = call.tool_config(tools);
            }
            let sent = async move {
                if documents.is_empty() && !real_stream {
                    call.send().await
                } else {
                    call.customize()
                        .map_request(move |mut request| {
                            if real_stream {
                                let base =
                                    request.uri().strip_suffix("/converse").ok_or_else(shape)?;
                                *request.uri_mut() = format!("{base}/converse-stream")
                                    .try_into()
                                    .map_err(|_| shape())?;
                            }
                            if documents.is_empty() {
                                Ok(request)
                            } else {
                                restore_documents(request, &documents)
                            }
                        })
                        .send()
                        .await
                }
            };
            let sent = Box::pin(sent);
            let output = within_attempt(deadline, async {
                sent.await.map_err(|error| sdk_error(&error))
            })
            .await?;
            let reply = read(&output, schema)?;
            if streaming {
                Err(stream_reply())
            } else {
                Ok(reply)
            }
        })
    }
}

impl Provider for Bedrock {
    fn identity(&self) -> &str {
        &self.identity
    }

    fn shared_identity(&self) -> &str {
        &self.shared_identity
    }

    fn complete(&self, request: &Request, attempt: Attempt) -> Answer<Generation> {
        self.generate(request, &attempt)
    }

    fn score(&self, request: &Request, attempt: Attempt) -> Answer<Generation> {
        self.generate(request, &attempt)
    }
}

/// An SDK failure as its code (S-E-24), read from the SDK's error variants: a service error
/// by its HTTP status (its body read only to tell a context-window rejection or a blocked
/// request); the SDK's timeout; Quarry's HTTP client's own failure ([`Sent`]), carried
/// unchanged; missing or expired credentials, which the SDK reports as a dispatch failure
/// holding the credential provider's error; a reply the SDK cannot read, `invalid_output`
/// when its body is not JSON; and any other
/// failure before the request was sent, which no retry mends.
fn sdk_error<E: std::error::Error + 'static>(error: &SdkError<E, HttpResponse>) -> ProviderError {
    super::transport::record_input(|| {
        let raw = error.raw_response()?.body().bytes()?;
        let reply: Json = serde_json::from_slice(raw).ok()?;
        let usage = reply.get("usage")?;
        Some(super::openai::total(&[
            usage.get("inputTokens")?.as_u64()?,
            super::openai::count(usage.get("cacheReadInputTokens")).ok()?,
            super::openai::count(usage.get("cacheWriteInputTokens")).ok()?,
        ]))
    });
    match error {
        SdkError::ServiceError(service) => {
            let raw = service.raw();
            bedrock_status(raw)
        }
        SdkError::TimeoutError(_) => bedrock_timeout(),
        // A reply the SDK cannot read. A failure status is typed by its status, as a service
        // error's is, so a 429 or 503 the SDK cannot parse is still retried; a success whose
        // body is not JSON is `invalid_output`, as every provider's is (S-E-25), and JSON of
        // another shape is malformed.
        SdkError::ResponseError(response) => {
            let raw = response.raw();
            let status = raw.status().as_u16();
            let body = raw.body().bytes();
            if !raw.status().is_success() {
                return bedrock_status(raw);
            }
            let not_json = body
                .is_some_and(|body| serde_json::from_slice::<serde::de::IgnoredAny>(body).is_err());
            if not_json {
                ProviderError::not_json(status)
            } else {
                ProviderError::malformed(Some(status))
            }
        }
        SdkError::DispatchFailure(failure) => {
            let connector = failure.as_connector_error();
            let holds = |found: fn(&(dyn std::error::Error + 'static)) -> bool| {
                connector.is_some_and(|connector| found(connector))
            };
            if let Some(Sent(sent)) = connector.and_then(|connector| within::<Sent>(connector)) {
                sent.clone()
            } else if holds(|error| within::<CredentialsError>(error).is_some())
                || holds(|error| within::<TokenError>(error).is_some())
            {
                ProviderError::aws_credentials()
            } else if failure.is_timeout() {
                bedrock_timeout()
            } else {
                unprepared()
            }
        }
        // `ConstructionFailure`, and any variant a later SDK adds.
        _ if within::<CredentialsError>(error).is_some()
            || within::<TokenError>(error).is_some() =>
        {
            ProviderError::aws_credentials()
        }
        _ => unprepared(),
    }
}

fn bedrock_status(raw: &HttpResponse) -> ProviderError {
    super::transport::retry_headers()
        .unwrap_or_default()
        .apply(ProviderError::from_status(
            raw.status().as_u16(),
            raw.body().bytes().unwrap_or_default(),
        ))
}

fn bedrock_timeout() -> ProviderError {
    ProviderError::timeout()
}

/// A Converse request the AWS SDK could not prepare or send (an endpoint or region it cannot
/// resolve, or no way to sign it), so no request reached Bedrock.
fn unprepared() -> ProviderError {
    ProviderError::caused(
        "provider_error",
        "failed before sending its request: the AWS SDK could not prepare it (check the \
         alias's region, endpoint and aws_profile)",
    )
}

/// The first error of type `T` in `error`'s source chain.
fn within<'a, T: std::error::Error + 'static>(
    error: &'a (dyn std::error::Error + 'static),
) -> Option<&'a T> {
    let mut link = Some(error);
    while let Some(current) = link {
        if let Some(found) = current.downcast_ref::<T>() {
            return Some(found);
        }
        link = current.source();
    }
    None
}

type ConverseInput = (
    Vec<Message>,
    Vec<SystemContentBlock>,
    InferenceConfiguration,
    Option<ToolConfiguration>,
    Option<Document>,
    Documents,
);

fn built<T>(
    value: Result<T, aws_smithy_types::error::operation::BuildError>,
) -> Result<T, ProviderError> {
    value.map_err(|error| {
        ProviderError::invalid_input(format!("sent a message Converse cannot carry: {error}"))
    })
}

/// The Converse inference settings of `settings`, and the rest of a `score.input.request`
/// as additional model request fields (S-E-63).
///
/// # Errors
///
/// `configuration` for a request setting Converse cannot carry as written, which the load
/// refuses, as it refuses a reply budget past `i32::MAX`.
fn inference_of(
    settings: &Settings,
    budget: u64,
) -> Result<(InferenceConfiguration, BTreeMap<String, Exact>), ProviderError> {
    if let Some(native) = &settings.native {
        let inference = converse::inference(native).map_err(|fault| {
            ProviderError::configuration(format!(
                "has score.input.request{} that {}",
                fault.key, fault.text
            ))
        })?;
        let config = InferenceConfiguration::builder()
            .set_max_tokens(inference.max_tokens)
            .set_temperature(inference.temperature)
            .set_top_p(inference.top_p)
            .set_stop_sequences(inference.stop_sequences)
            .build();
        let mut extra = inference.extra;
        extra.remove("stream");
        extra.remove("fake_stream");
        return Ok((config, extra));
    }
    let tokens = settings.max_tokens.unwrap_or(budget);
    // The load bounds a loaded alias's reply budgets by what Converse carries; a provider
    // called directly can ask for more.
    let max_tokens = i32::try_from(tokens).map_err(|_| {
        ProviderError::configuration(format!(
            "has a reply budget of {tokens} tokens, past the {} that Converse carries",
            i32::MAX
        ))
    })?;
    let mut inference = InferenceConfiguration::builder().max_tokens(max_tokens);
    if let Some(temperature) = settings.temperature {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Converse represents temperatures as f32"
        )]
        let temperature = temperature as f32;
        inference = inference.temperature(temperature);
    }
    Ok((inference.build(), BTreeMap::new()))
}

/// The Converse tool configuration of `request`: its tools, and its response schema as a
/// forced tool call.
fn tool_config_of(
    request: &Request,
    documents: &mut Documents,
) -> Result<Option<ToolConfiguration>, ProviderError> {
    let schema = request.settings.response_schema.as_ref();
    if request.tools.is_empty() && schema.is_none() {
        return Ok(None);
    }
    let mut config = ToolConfiguration::builder();
    for tool in &request.tools {
        let function = tool.get("function").ok_or_else(|| {
            ProviderError::invalid_input("has a tool definition without a function")
        })?;
        let parameters = function
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| Exact::object([("type", Exact::from("object"))]));
        documents.schemas.push(raw_document(&parameters)?);
        let spec = built(
            ToolSpecification::builder()
                .name(
                    function
                        .get("name")
                        .and_then(Exact::as_str)
                        .unwrap_or_default(),
                )
                .set_description(
                    function
                        .get("description")
                        .and_then(Exact::as_str)
                        .map(str::to_owned),
                )
                .input_schema(ToolInputSchema::Json(document_slot()))
                .build(),
        )?;
        config = config.tools(Tool::ToolSpec(spec));
    }
    if let Some(schema) = schema {
        // The response schema as a forced tool call (S-E-16), as LiteLLM sends
        // `response_format` to Converse models without native structured output.
        documents.schemas.push(raw_document(schema)?);
        let spec = built(
            ToolSpecification::builder()
                .name(SCHEMA_TOOL)
                .input_schema(ToolInputSchema::Json(document_slot()))
                .build(),
        )?;
        config = config
            .tools(Tool::ToolSpec(spec))
            .tool_choice(ToolChoice::Tool(built(
                SpecificToolChoice::builder().name(SCHEMA_TOOL).build(),
            )?));
    }
    Ok(Some(built(config.build())?))
}

/// The Converse input of `request`: its messages (consecutive turns of one role merged, as
/// Converse requires alternating roles), system blocks, inference settings, the rest of a
/// `score.input.request` as additional model request fields, and tools.
fn converse_input(request: &Request, budget: u64) -> Result<ConverseInput, ProviderError> {
    let mut system = Vec::new();
    let mut documents = Documents::default();
    let mut turns: Vec<(ConversationRole, Vec<ContentBlock>)> = Vec::new();
    let structured = !request.tools.is_empty() || request.settings.response_schema.is_some();
    for message in &request.messages {
        let role = message
            .get("role")
            .and_then(Exact::as_str)
            .unwrap_or("user");
        let mut blocks = Vec::new();
        let calls = message
            .get("tool_calls")
            .and_then(Exact::as_array)
            .unwrap_or_default();
        let text = history_text(message, role, calls, structured)?;
        if matches!(role, "system" | "developer") {
            if !text.is_empty() {
                system.push(SystemContentBlock::Text(text));
            }
            continue;
        }
        if role == "tool" && structured {
            blocks.push(ContentBlock::ToolResult(built(
                ToolResultBlock::builder()
                    .tool_use_id(
                        message
                            .get("tool_call_id")
                            .and_then(Exact::as_str)
                            .unwrap_or_default(),
                    )
                    .content(ToolResultContentBlock::Text(text))
                    .build(),
            )?));
        } else if !text.is_empty() {
            blocks.push(ContentBlock::Text(text));
        }
        let role = if role == "assistant" {
            ConversationRole::Assistant
        } else {
            ConversationRole::User
        };
        let (turn, offset) = match turns.last() {
            Some((last, blocks)) if *last == role => (turns.len() - 1, blocks.len()),
            _ => (turns.len(), 0),
        };
        for call in calls.iter().filter(|_| structured) {
            let function = call.get("function").cloned().unwrap_or(Exact::Null);
            let arguments = call_arguments_as(call, ArgumentFormat::Bedrock)?;
            let input = if let Some(input) = sdk_document(&arguments) {
                input
            } else {
                documents
                    .arguments
                    .push((turn, offset + blocks.len(), raw_document(&arguments)?));
                document_slot()
            };
            blocks.push(ContentBlock::ToolUse(built(
                ToolUseBlock::builder()
                    .tool_use_id(call.get("id").and_then(Exact::as_str).unwrap_or_default())
                    .name(
                        function
                            .get("name")
                            .and_then(Exact::as_str)
                            .unwrap_or_default(),
                    )
                    .input(input)
                    .build(),
            )?));
        }
        match turns.last_mut() {
            Some((last, content)) if *last == role => content.extend(blocks),
            _ => turns.push((role, blocks)),
        }
    }
    let messages = turns
        .into_iter()
        .map(|(role, content)| {
            built(
                Message::builder()
                    .role(role)
                    .set_content(Some(content))
                    .build(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (inference, extra) = inference_of(&request.settings, budget)?;
    let tools = tool_config_of(request, &mut documents)?;
    let additional = if extra.is_empty() {
        None
    } else {
        let extra = Exact::object(extra);
        Some(if let Some(document) = sdk_document(&extra) {
            document
        } else {
            documents.additional = Some(raw_document(&extra)?);
            document_slot()
        })
    };
    Ok((messages, system, inference, tools, additional, documents))
}

fn history_text(
    message: &Exact,
    role: &str,
    calls: &[Exact],
    structured: bool,
) -> Result<String, ProviderError> {
    let text_result = !structured && matches!(role, "tool" | "function");
    let text_calls = !structured && role == "assistant" && !calls.is_empty();
    let mut text = message_text(message.get("content"), text_result || text_calls)?;
    if text_result {
        let label = ["tool_call_id", "name"]
            .iter()
            .find_map(|key| {
                message
                    .get(key)
                    .and_then(Exact::as_str)
                    .filter(|label| !label.is_empty())
            })
            .unwrap_or("unknown");
        let result = text.trim_matches(py_isspace);
        let result = if result.is_empty() {
            "<non-text tool result omitted>"
        } else {
            result
        };
        text = format!("[tool result for {label}: {result}]");
    } else if text_calls {
        for call in calls {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&tool_call_text(call)?);
        }
    }
    Ok(text)
}

fn tool_call_text(call: &Exact) -> Result<String, ProviderError> {
    let function = call.get("function");
    let name = function
        .and_then(|f| f.get("name"))
        .and_then(Exact::as_str)
        .filter(|name| !name.is_empty())
        .unwrap_or("unknown_tool");
    let label = call
        .get("id")
        .and_then(Exact::as_str)
        .filter(|id| !id.is_empty())
        .map_or_else(|| "tool call".to_owned(), |id| format!("tool call {id}"));
    let argument = match function
        .and_then(|f| f.get("arguments"))
        .filter(|value| !json_is_falsy(value))
    {
        None => String::new(),
        Some(Exact::String(text)) => text.text.to_string(),
        Some(value) => {
            let value = crate::template::pyjson::loads(&value.to_string()).map_err(|error| {
                ProviderError::invalid_input(format!("cannot render tool call arguments: {error}"))
            })?;
            py_str(&value)
        }
    };
    Ok(format!("[{label}: {name}({argument})]"))
}

fn message_text(content: Option<&Exact>, omit_media: bool) -> Result<String, ProviderError> {
    Ok(match content {
        Some(Exact::String(text)) => text.text.to_string(),
        Some(Exact::Array(parts)) => {
            let mut joined = String::new();
            for part in parts.iter() {
                match part.get("type").and_then(Exact::as_str) {
                    Some("text") => joined
                        .push_str(part.get("text").and_then(Exact::as_str).unwrap_or_default()),
                    _ if omit_media => {}
                    _ => {
                        return Err(ProviderError::invalid_input(
                            "sent a media part, which this adapter does not carry",
                        ));
                    }
                }
            }
            joined
        }
        _ => String::new(),
    })
}

/// Exact fields whose SDK document slots are replaced before signing. The SDK only carries
/// 64-bit integers and its document maps lose the order of tool schema properties.
#[derive(Default)]
struct Documents {
    schemas: Vec<Box<RawValue>>,
    arguments: Vec<(usize, usize, Box<RawValue>)>,
    additional: Option<Box<RawValue>>,
}

impl Documents {
    fn is_empty(&self) -> bool {
        self.schemas.is_empty() && self.arguments.is_empty() && self.additional.is_none()
    }
}

fn document_slot() -> Document {
    Document::Object(HashMap::new())
}

/// SDK documents accept i64, u64 and finite f64. Use the pre-signing mapper for larger integers.
fn sdk_document(value: &Exact) -> Option<Document> {
    Some(match value {
        Exact::Null => Document::Null,
        Exact::Bool(flag) => Document::Bool(*flag),
        Exact::Int(Int::Small(n)) => {
            Document::Number(u64::try_from(*n).map_or(Number::NegInt(*n), Number::PosInt))
        }
        Exact::Int(n) => Document::Number(Number::PosInt(n.text().parse().ok()?)),
        Exact::Float(n) if n.is_finite() => Document::Number(Number::Float(*n)),
        Exact::String(_) => Document::String(value.as_str()?.to_owned()),
        Exact::Array(items) => {
            Document::Array(items.iter().map(sdk_document).collect::<Option<_>>()?)
        }
        Exact::Object(fields) => Document::Object(
            fields
                .iter()
                .map(|(key, value)| Some((key.text.to_string(), sdk_document(value)?)))
                .collect::<Option<_>>()?,
        ),
        Exact::Float(_) | Exact::NonFinite(_) | Exact::Unreadable(_) => return None,
    })
}

fn raw_document(value: &Exact) -> Result<Box<RawValue>, ProviderError> {
    to_raw_value(value).map_err(|_| {
        ProviderError::invalid_input("has a Converse document that cannot be serialized")
    })
}

type RawFields = BTreeMap<String, Box<RawValue>>;

fn shape() -> Sent {
    Sent(ProviderError::caused(
        "internal",
        "has an unexpected serialized Converse request",
    ))
}

fn decode<T: serde::de::DeserializeOwned>(value: &RawValue) -> Result<T, Sent> {
    serde_json::from_str(value.get()).map_err(|_| shape())
}

fn encode(value: &impl serde::Serialize) -> Result<Box<RawValue>, Sent> {
    to_raw_value(value).map_err(|_| shape())
}

fn replace(fields: &mut RawFields, key: &str, value: Box<RawValue>) -> Result<(), Sent> {
    *fields.get_mut(key).ok_or_else(shape)? = value;
    Ok(())
}

/// Replace the SDK's document slots before `SigV4`. A missing slot fails the request.
fn restore_documents(mut request: HttpRequest, documents: &Documents) -> Result<HttpRequest, Sent> {
    let mut body: RawFields =
        serde_json::from_slice(request.body().bytes().ok_or_else(shape)?).map_err(|_| shape())?;
    if !documents.schemas.is_empty() {
        let mut config: RawFields = decode(body.get("toolConfig").ok_or_else(shape)?)?;
        let mut tools: Vec<Box<RawValue>> = decode(config.get("tools").ok_or_else(shape)?)?;
        if tools.len() != documents.schemas.len() {
            return Err(shape());
        }
        for (tool, schema) in tools.iter_mut().zip(&documents.schemas) {
            let mut entry: RawFields = decode(tool)?;
            let mut spec: RawFields = decode(entry.get("toolSpec").ok_or_else(shape)?)?;
            let mut input: RawFields = decode(spec.get("inputSchema").ok_or_else(shape)?)?;
            replace(&mut input, "json", schema.clone())?;
            replace(&mut spec, "inputSchema", encode(&input)?)?;
            replace(&mut entry, "toolSpec", encode(&spec)?)?;
            *tool = encode(&entry)?;
        }
        replace(&mut config, "tools", encode(&tools)?)?;
        replace(&mut body, "toolConfig", encode(&config)?)?;
    }
    if !documents.arguments.is_empty() {
        let mut messages: Vec<RawFields> = decode(body.get("messages").ok_or_else(shape)?)?;
        let mut arguments = documents.arguments.iter().peekable();
        while let Some((turn, _, _)) = arguments.peek() {
            let turn = *turn;
            let message = messages.get_mut(turn).ok_or_else(shape)?;
            let mut content: Vec<RawFields> = decode(message.get("content").ok_or_else(shape)?)?;
            while let Some((_, at, input)) = arguments.next_if(|(index, _, _)| *index == turn) {
                let block = content.get_mut(*at).ok_or_else(shape)?;
                let mut call: RawFields = decode(block.get("toolUse").ok_or_else(shape)?)?;
                replace(&mut call, "input", input.clone())?;
                replace(block, "toolUse", encode(&call)?)?;
            }
            replace(message, "content", encode(&content)?)?;
        }
        replace(&mut body, "messages", encode(&messages)?)?;
    }
    if let Some(additional) = &documents.additional {
        replace(
            &mut body,
            "additionalModelRequestFields",
            additional.clone(),
        )?;
    }
    *request.body_mut() = SdkBody::from(encode(&body)?.get().to_owned());
    request.headers_mut().remove("content-length");
    Ok(request)
}

/// An SDK document as JSON.
fn json_of(value: &Document) -> Json {
    match value {
        Document::Null => Json::Null,
        Document::Bool(flag) => json!(flag),
        Document::Number(number) => match *number {
            aws_smithy_types::Number::PosInt(n) => json!(n),
            aws_smithy_types::Number::NegInt(n) => json!(n),
            aws_smithy_types::Number::Float(f) => json!(f),
        },
        Document::String(text) => json!(text),
        Document::Array(items) => Json::Array(items.iter().map(json_of).collect()),
        Document::Object(entries) => Json::Object(
            entries
                .iter()
                .map(|(k, v)| (k.clone(), json_of(v)))
                .collect(),
        ),
    }
}

/// A Converse reply as a generation, with its usage: input counts cache reads and writes
/// beside the uncached input. Under a response schema (`schema`), the forced [`SCHEMA_TOOL`]
/// call's input is the reply's content, as `LiteLLM` reads it.
fn read(
    output: &aws_sdk_bedrockruntime::operation::converse::ConverseOutput,
    schema: bool,
) -> Result<Answered<Generation>, ProviderError> {
    super::transport::record_input(|| {
        let usage = output.usage()?;
        Some(super::openai::total(&[
            u64::try_from(usage.input_tokens()).ok()?,
            u64::try_from(usage.cache_read_input_tokens().unwrap_or(0)).ok()?,
            u64::try_from(usage.cache_write_input_tokens().unwrap_or(0)).ok()?,
        ]))
    });
    let Some(ConverseOutput::Message(message)) = output.output() else {
        return Err(ProviderError::malformed(None));
    };
    let mut texts = Vec::new();
    let mut tool_calls = Vec::new();
    let mut schema_input = None;
    for block in message.content() {
        match block {
            ContentBlock::Text(text) => texts.push(text.as_str()),
            ContentBlock::ToolUse(call) if schema && call.name() == SCHEMA_TOOL => {
                schema_input = Some(read::python_dumps(&json_of(call.input()), true));
            }
            ContentBlock::ToolUse(call) => tool_calls.push(json!({
                "id": call.tool_use_id(),
                "type": "function",
                "function": {
                    "name": call.name(),
                    "arguments": read::python_dumps(&json_of(call.input()), true),
                },
            })),
            _ => {}
        }
    }
    let stop = match output.stop_reason() {
        StopReason::MaxTokens => Stop::Budget,
        StopReason::GuardrailIntervened | StopReason::ContentFiltered => Stop::Filtered,
        _ => Stop::End,
    };
    let usage = output
        .usage()
        .map(|usage| -> Result<Usage, ProviderError> {
            let n = |value: i32| {
                u64::try_from(value).map_err(|_| {
                    ProviderError::invalid_output(
                        "reported a token count that is not a non-negative integer",
                    )
                })
            };
            let read = n(usage.cache_read_input_tokens().unwrap_or(0))?;
            let write = n(usage.cache_write_input_tokens().unwrap_or(0))?;
            Ok(Usage {
                input_tokens: n(usage.input_tokens())? + read + write,
                output_tokens: n(usage.output_tokens())?,
                provider_cache_read_input_tokens: read,
                provider_cache_write_input_tokens: write,
            })
        })
        .transpose()?;
    Ok(Answered {
        value: Generation {
            text: schema_input.or_else(|| (!texts.is_empty()).then(|| texts.concat())),
            refusal: None,
            tool_calls,
            stop,
            first_token: None,
        },
        usage: usage.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reply_budget_past_what_converse_carries_is_a_configuration_error() {
        let error = inference_of(&Settings::default(), u64::from(u32::MAX))
            .expect_err("Converse carries no budget past i32::MAX");
        assert_eq!(error.code, "configuration");
        assert_eq!(
            error.message("b"),
            "Inference model 'b' has a reply budget of 4294967295 tokens, past the 2147483647 \
             that Converse carries"
        );
    }
}
