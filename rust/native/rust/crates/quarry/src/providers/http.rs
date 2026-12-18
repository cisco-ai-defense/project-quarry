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

//! The process's one HTTP client (S-H-38): `reqwest` on `rustls` with the `graviola` crypto
//! provider, verifying certificates with `rustls-platform-verifier`, built once per process
//! generation after `graviola::util::is_cpu_supported()` said the CPU can run it.
//!
//! Every adapter sends through [`send`]: one attempt, bounded by the attempt's timeout, its
//! reply read up to [`MAX_REPLY_BYTES`], a status other than 2xx mapped to its code (S-E-24).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use super::Attempt;
use super::error::{Delivery, Lost, ProviderError};
use crate::foundation::process::PerProcess;

/// The largest reply body an adapter reads; a longer one fails the attempt.
pub const MAX_REPLY_BYTES: usize = 32 << 20;

/// The message of a CPU `graviola` cannot run on (S-H-38).
#[cfg(target_arch = "x86_64")]
const UNSUPPORTED_CPU: &str = "Quarry's TLS provider graviola needs a CPU with aes, pclmulqdq, \
     bmi1, adx, avx and avx2 (x86-64); this CPU lacks at least one";
#[cfg(target_arch = "aarch64")]
const UNSUPPORTED_CPU: &str = "Quarry's TLS provider graviola needs a CPU with neon, aes, pmull \
     and sha2 (aarch64); this CPU lacks at least one";
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
const UNSUPPORTED_CPU: &str =
    "Quarry's TLS provider graviola runs only on x86-64 and aarch64; this CPU is neither";

/// The CPU check of S-H-38. `graviola` reads the CPU's features through std's feature
/// detection, which caches them in atomics, so later checks and a forked child reuse them.
///
/// # Errors
///
/// The message naming the features the architecture requires, when the CPU lacks one.
pub fn cpu_check() -> Result<(), &'static str> {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let supported = graviola::util::is_cpu_supported();
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let supported = false;
    if supported {
        Ok(())
    } else {
        Err(UNSUPPORTED_CPU)
    }
}

/// The TLS configuration every connection of Quarry's uses (S-H-38), after the CPU check.
///
/// # Errors
///
/// The CPU check's message, or the platform verifier's refusal to start.
pub fn tls_config() -> Result<rustls::ClientConfig, String> {
    use rustls_platform_verifier::BuilderVerifierExt as _;
    cpu_check().map_err(str::to_owned)?;
    let mut config =
        rustls::ClientConfig::builder_with_provider(Arc::new(rustls_graviola::default_provider()))
            .with_safe_default_protocol_versions()
            .map_err(|error| format!("Quarry's TLS configuration failed: {error}"))?
            .with_platform_verifier()
            .map_err(|error| format!("Quarry's TLS certificate verifier failed: {error}"))?
            .with_no_client_auth();
    config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(config)
}

/// The most redirects one attempt follows, reqwest's default: the next one fails it.
const MAX_REDIRECTS: usize = 10;

/// Follows redirects to the same origin (scheme, host and port).
/// A redirect to another origin ends the attempt with a `provider_error` from its 3xx
/// reply, so a credential header (`api-key`,
/// `x-api-key`, `x-goog-api-key`), which reqwest keeps across hosts, never reaches a host the
/// configuration did not name (C-270).
fn same_origin_redirects() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        let same_origin = attempt
            .previous()
            .first()
            .is_some_and(|sent| sent.origin() == attempt.url().origin());
        if !same_origin {
            attempt.stop()
        } else if attempt.previous().len() > MAX_REDIRECTS {
            let sent = attempt.previous().len();
            attempt.error(Redirected(sent))
        } else {
            super::transport::note_redirect();
            attempt.follow()
        }
    })
}

/// The error a redirect policy stops an attempt with after `.0` requests that were each
/// redirected within the origin: no retry mends the endpoint's loop.
#[derive(Debug)]
struct Redirected(usize);

impl std::fmt::Display for Redirected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "redirected {} times", self.0)
    }
}

impl std::error::Error for Redirected {}

/// A host name the system resolver could not resolve, so a failed connection can name its
/// cause (`dns`, S-E-25) by type.
#[derive(Debug)]
struct Unresolved(std::io::Error);

impl std::fmt::Display for Unresolved {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the host name did not resolve: {}", self.0)
    }
}

impl std::error::Error for Unresolved {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.0)
    }
}

/// The system resolver (`getaddrinfo` on the blocking pool, as reqwest's own resolver uses),
/// whose failures are [`Unresolved`].
struct Resolver;

impl reqwest::dns::Resolve for Resolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let host = name.as_str().to_owned();
        Box::pin(async move {
            match tokio::net::lookup_host((host.as_str(), 0)).await {
                Ok(found) => {
                    let found: Vec<std::net::SocketAddr> = found.collect();
                    Ok(Box::new(found.into_iter()) as reqwest::dns::Addrs)
                }
                Err(error) => Err(Box::new(Unresolved(error)) as _),
            }
        })
    }
}

static CLIENT: PerProcess<Result<reqwest::Client, String>> = PerProcess::new();

type ClientTimeouts = (Option<Duration>, Duration);
type ClientResult = Result<reqwest::Client, String>;
type ClientSettingsPool = VecDeque<(ClientTimeouts, ClientResult)>;

static MODEL_CLIENTS: PerProcess<Mutex<ClientSettingsPool>> = PerProcess::new();
// Bound resident socket pools when a process loads many deployment configurations.
const MAX_CLIENT_SETTINGS: usize = 16;

fn client_builder(pool_idle: Duration) -> Result<reqwest::ClientBuilder, String> {
    Ok(reqwest::Client::builder()
        .tls_backend_preconfigured(tls_config()?)
        .redirect(same_origin_redirects())
        .dns_resolver(Arc::new(Resolver))
        .pool_idle_timeout(pool_idle))
}

pub(super) fn pooled_client(
    connect: Option<Duration>,
    pool_idle: Duration,
) -> Result<reqwest::Client, ProviderError> {
    let key = (connect, pool_idle);
    let mut clients = MODEL_CLIENTS
        .get(Mutex::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let found = clients.iter().position(|(settings, _)| *settings == key);
    let result = if let Some(entry) = found.and_then(|index| clients.remove(index)) {
        entry.1
    } else {
        let result = build_pooled_client(key);
        if clients.len() == MAX_CLIENT_SETTINGS {
            clients.pop_front();
        }
        result
    };
    clients.push_back((key, result.clone()));
    result.map_err(client_error)
}

fn build_pooled_client((connect, pool_idle): ClientTimeouts) -> ClientResult {
    let builder = client_builder(pool_idle)?;
    let builder = match connect {
        Some(limit) => builder.connect_timeout(limit),
        None => builder,
    };
    builder
        .build()
        .map_err(|error| format!("Quarry's HTTP client did not start: {error}"))
}

fn client_error(cause: impl std::fmt::Display) -> ProviderError {
    ProviderError::configuration(format!("could not be called: {cause}"))
}

/// This process generation's client.
///
/// # Errors
///
/// `configuration` when the CPU check fails or TLS does not start.
pub fn client() -> Result<&'static reqwest::Client, ProviderError> {
    // The call deadline covers the handshake. A shorter timer can mask an OS refusal.
    let built = CLIENT.get(|| {
        build_pooled_client((
            None,
            crate::config::TransportConfig::default().http_pool_idle,
        ))
    });
    built.as_ref().map_err(client_error)
}

pub(super) fn model_client() -> Result<reqwest::Client, ProviderError> {
    let settings = super::transport::transport_config();
    let defaults = crate::config::TransportConfig::default();
    if settings.http_pool_idle == defaults.http_pool_idle {
        client().cloned()
    } else {
        pooled_client(None, settings.http_pool_idle)
    }
}

/// What one attempt returned: its status, headers and body.
#[derive(Debug)]
pub struct Replied {
    /// The HTTP status.
    pub status: u16,
    /// The response headers, for a provider that reads what the server reports (a route, a
    /// request id).
    pub headers: reqwest::header::HeaderMap,
    /// The body.
    pub body: bytes::Bytes,
    retry: RetryHeaders,
}

impl Replied {
    fn successful(&self) -> bool {
        (200..300).contains(&self.status)
    }

    pub(super) fn success(&self) -> Result<(), ProviderError> {
        if self.successful() {
            Ok(())
        } else {
            Err(self
                .retry
                .apply(ProviderError::from_status(self.status, &self.body)))
        }
    }
}

/// Sends `request` as one attempt bounded by `attempt`: a 2xx reply's body, or the failure its
/// status, the transport or the size cap gives.
///
/// # Errors
///
/// The typed failure (S-E-24).
pub async fn send(
    request: reqwest::RequestBuilder,
    attempt: Attempt,
) -> Result<Replied, ProviderError> {
    let replied =
        super::transport::within_attempt(attempt.deadline, send_inner(request, false)).await?;
    replied.success()?;
    Ok(replied)
}

pub(super) async fn send_raw(
    request: reqwest::RequestBuilder,
    attempt: Attempt,
) -> Result<Replied, ProviderError> {
    super::transport::within_attempt(attempt.deadline, send_inner(request, true)).await
}

async fn send_inner(
    request: reqwest::RequestBuilder,
    model: bool,
) -> Result<Replied, ProviderError> {
    let (client, request) = request.build_split();
    let request = request.map_err(|error| transport(&error))?;
    if model {
        super::transport::begin_model_send(request.url())?;
    }
    let mut response = client.execute(request).await.map_err(|error| {
        let error = transport(&error);
        if model && error.delivery.unsent() {
            super::transport::note_unsent();
        }
        error
    })?;
    let status = response.status().as_u16();
    if model {
        super::transport::record_headers(response.headers());
    }
    let retry = RetryHeaders::read(response.headers());
    let body = capped_body(&mut response)
        .await
        .map_err(|cut| retry.apply(cut.error(status)))?;
    let headers = std::mem::take(response.headers_mut());
    Ok(Replied {
        status,
        headers,
        body,
        retry,
    })
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RetryHeaders {
    hint: Option<Duration>,
    suppressed: bool,
}

impl RetryHeaders {
    pub(super) fn read(headers: &reqwest::header::HeaderMap) -> Self {
        Self {
            hint: quarry_retry::parse_hint(headers, std::time::SystemTime::now()),
            suppressed: headers
                .get("x-should-retry")
                .is_some_and(|value| value == "false"),
        }
    }

    pub(super) fn apply(self, error: ProviderError) -> ProviderError {
        error.with_retry_headers(self.hint, self.suppressed)
    }
}

/// Why a reply's body was not read whole.
#[derive(Debug)]
pub enum Cut {
    /// It is longer than [`MAX_REPLY_BYTES`].
    Oversize,
    /// The transport failed while it was read.
    Transport(reqwest::Error),
    /// No response bytes arrived within the body idle allowance.
    Idle,
}

impl Cut {
    /// The failure of a reply of `status` cut this way (S-E-24).
    #[must_use]
    pub fn error(&self, status: u16) -> ProviderError {
        match self {
            Cut::Oversize => ProviderError {
                status: Some(status),
                delivery: Delivery::Incomplete,
                ..ProviderError::invalid_output(format!(
                    "returned a reply longer than {MAX_REPLY_BYTES} bytes (HTTP {status})"
                ))
            },
            Cut::Idle => ProviderError {
                delivery: Delivery::Incomplete,
                status: Some(status),
                ..ProviderError::timeout()
            },
            Cut::Transport(error) => ProviderError {
                delivery: Delivery::Incomplete,
                status: Some(status),
                ..transport(error)
            },
        }
    }
}

/// `response`'s body, read chunk by chunk and stopped at [`MAX_REPLY_BYTES`], so an oversize
/// reply is never buffered whole.
///
/// # Errors
///
/// [`Cut`]: a body over the cap, or the transport's failure.
pub async fn capped_body(response: &mut reqwest::Response) -> Result<bytes::Bytes, Cut> {
    capped_body_with_idle(response, None).await
}

pub(super) async fn capped_body_with_idle(
    response: &mut reqwest::Response,
    idle: Option<Duration>,
) -> Result<bytes::Bytes, Cut> {
    if response
        .content_length()
        .is_some_and(|length| length > MAX_REPLY_BYTES as u64)
    {
        return Err(Cut::Oversize);
    }
    let mut body = bytes::BytesMut::new();
    loop {
        let next = response.chunk();
        let chunk = match idle {
            Some(limit) => tokio::time::timeout(limit, next)
                .await
                .map_err(|_| Cut::Idle)?,
            None => next.await,
        };
        let Some(chunk) = chunk.map_err(Cut::Transport)? else {
            break;
        };
        if body.len() + chunk.len() > MAX_REPLY_BYTES {
            return Err(Cut::Oversize);
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body.freeze())
}

/// A transport failure (S-E-24, S-E-25): the attempt's own timeout; a request that could not
/// be built (an invalid URL or header value, which no retry mends); a redirect loop within the
/// configured origin; or a connection that failed, with its place and, when its type tells,
/// its cause.
#[must_use]
pub fn transport(error: &reqwest::Error) -> ProviderError {
    let pre_write = error.is_connect() && !super::transport::was_redirected();
    if error.is_timeout() {
        ProviderError {
            delivery: if pre_write {
                Delivery::BeforeWrite
            } else {
                Delivery::Incomplete
            },
            ..ProviderError::timeout()
        }
    } else if error.is_builder() {
        ProviderError::configuration(
            "could not be called: its request cannot be built (check the endpoint and the \
             credential values in the environment)",
        )
    } else if let Some(Redirected(hops)) = find::<Redirected>(error) {
        ProviderError {
            delivery: Delivery::Incomplete,
            ..ProviderError::redirected(*hops)
        }
    } else {
        let place = error.url().and_then(|url| {
            let host = url.host_str()?;
            Some(match url.port_or_known_default() {
                Some(port) => format!("{host}:{port}"),
                None => host.to_owned(),
            })
        });
        ProviderError {
            delivery: if pre_write {
                Delivery::BeforeWrite
            } else {
                Delivery::Incomplete
            },
            ..ProviderError::connection(place.as_deref(), lost(error))
        }
    }
}

/// How a connection failed, read from the error's type: a name [`Resolver`] could not
/// resolve, a refused connection, a TLS failure, or a connection lost once made (a failure
/// after connecting, or a reset socket); None when nothing in the chain says.
fn lost(error: &reqwest::Error) -> Option<Lost> {
    if !error.is_connect() {
        // The connection was made: the request or its reply was cut off.
        return Some(Lost::Reset);
    }
    let mut link: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = link {
        if current.is::<Unresolved>() {
            return Some(Lost::Dns);
        }
        if current.is::<rustls::Error>() {
            return Some(Lost::Tls);
        }
        if let Some(io) = current.downcast_ref::<std::io::Error>() {
            match io.kind() {
                std::io::ErrorKind::ConnectionRefused => return Some(Lost::Refused),
                std::io::ErrorKind::ConnectionReset
                | std::io::ErrorKind::ConnectionAborted
                | std::io::ErrorKind::BrokenPipe
                | std::io::ErrorKind::UnexpectedEof => return Some(Lost::Reset),
                _ => {}
            }
            // An I/O error's `source` skips the error it wraps (a TLS layer's `rustls::Error`,
            // or another I/O error around one), so the walk goes through it.
            link = io
                .get_ref()
                .map(|inner| inner as &(dyn std::error::Error + 'static));
            continue;
        }
        link = current.source();
    }
    None
}

/// The first error of type `E` in `error`'s source chain.
fn find<E: std::error::Error + 'static>(error: &reqwest::Error) -> Option<&E> {
    let mut link: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = link {
        if let Some(found) = current.downcast_ref::<E>() {
            return Some(found);
        }
        link = current.source();
    }
    None
}

/// `body` as JSON, or the failure of a reply that is not.
///
/// # Errors
///
/// `invalid_output` for a body that is not JSON (S-E-25).
pub fn json(replied: &Replied) -> Result<serde_json::Value, ProviderError> {
    serde_json::from_slice(&replied.body).map_err(|_| ProviderError::not_json(replied.status))
}

/// Reads an HTTP model response, including any input count on a failed response. HTTP
/// failures retain their original type even when their body is missing or unreadable.
pub(super) fn model_json(
    replied: &Replied,
    input: fn(&serde_json::Value) -> Option<crate::services::effect::UsageCount>,
) -> Result<serde_json::Value, ProviderError> {
    if !super::transport::records_input() {
        replied.success()?;
        return json(replied);
    }
    let body = json(replied);
    super::transport::record_input(|| input(body.as_ref().ok()?));
    if !replied.successful() {
        return Err(replied.retry.apply(ProviderError::from_parsed_status(
            replied.status,
            &replied.body,
            body.as_ref().ok(),
        )));
    }
    body
}
