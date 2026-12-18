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

//! The credentials an adapter sends: an API key read from the environment at each call, or
//! a bearer token from a token flow, cached until shortly before it expires. The flows are
//! implemented over Quarry's own HTTP client (S-H-38), so no second TLS stack or crypto
//! provider is linked: Google Application Default Credentials ([`google`]) and Microsoft
//! Entra ID ([`entra`]).

pub mod entra;
pub mod google;

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::{FutureExt as _, WeakShared};

use super::error::ProviderError;
use crate::foundation::process::PerProcess;

/// How long before its expiry a cached token is renewed.
const RENEW_BEFORE: Duration = Duration::from_secs(120);

/// Fallback lifetime when an upstream token's `expires_in` overflows [`Instant`].
const MAX_LIFETIME: Duration = Duration::from_hours(24);

/// A token flow's answer: the token and how long it lives.
pub type Fetched = Pin<Box<dyn Future<Output = Result<(String, Duration), ProviderError>> + Send>>;

/// A token flow.
pub trait TokenSource: Send + Sync {
    /// A fresh token.
    fn fetch(&self) -> Fetched;
}

/// The credentials an adapter sends.
pub enum Auth {
    /// None (a server on a private network).
    None,
    /// `Authorization: Bearer <key>`, the key read from environment variable `env`.
    Bearer {
        /// The variable.
        env: String,
    },
    /// The key from environment variable `env` in header `name`.
    Header {
        /// The header.
        name: &'static str,
        /// The variable.
        env: String,
    },
    /// An API key header, or a bearer token from a second environment variable.
    HeaderOrBearer {
        /// The API key header.
        name: &'static str,
        /// The API key variable, preferred when both credentials are set.
        key_env: &'static str,
        /// The bearer token variable.
        token_env: &'static str,
    },
    /// `Authorization: Bearer <token>` from a token flow.
    Token(Cached),
}

impl Auth {
    /// The header to send.
    ///
    /// # Errors
    ///
    /// `authentication` when the key is not set or the flow fails.
    pub async fn header(&self) -> Result<Option<(String, String)>, ProviderError> {
        if let Auth::Token(cached) = self {
            return Ok(Some((
                "authorization".to_owned(),
                format!("Bearer {}", cached.token().await?),
            )));
        }
        self.environment_header()
    }

    fn environment_header(&self) -> Result<Option<(String, String)>, ProviderError> {
        match self {
            Auth::None | Auth::Token(_) => Ok(None),
            Auth::Bearer { env } => Ok(Some((
                "authorization".to_owned(),
                format!("Bearer {}", key(env)?),
            ))),
            Auth::Header { name, env } => Ok(Some(((*name).to_owned(), key(env)?))),
            Auth::HeaderOrBearer {
                name,
                key_env,
                token_env,
            } => {
                if let Some(value) = env_credential(key_env) {
                    return Ok(Some(((*name).to_owned(), value)));
                }
                let token = env_credential(token_env)
                    .ok_or_else(|| missing(&format!("set {key_env} or {token_env}")))?;
                Ok(Some((
                    "authorization".to_owned(),
                    format!("Bearer {token}"),
                )))
            }
        }
    }

    /// The names to report when none of the configured environment credentials can be read.
    pub(super) fn missing_environment(&self) -> Option<Vec<String>> {
        self.environment_header().err()?;
        match self {
            Auth::Bearer { env } | Auth::Header { env, .. } => Some(vec![env.clone()]),
            Auth::HeaderOrBearer {
                key_env, token_env, ..
            } => Some(vec![(*key_env).to_owned(), (*token_env).to_owned()]),
            Auth::None | Auth::Token(_) => None,
        }
    }
}

/// The API key environment variable `env` holds.
///
/// # Errors
///
/// `authentication` naming the variable when it is unset or empty.
pub fn key(env: &str) -> Result<String, ProviderError> {
    env_credential(env).ok_or_else(|| missing(&format!("set {env}")))
}

fn env_credential(env: &str) -> Option<String> {
    match std::env::var(env) {
        Ok(value) if !value.trim().is_empty() => Some(value.trim().to_owned()),
        _ => None,
    }
}

/// `authentication` for credentials the process lacks; `fix` says what to set.
#[must_use]
pub fn missing(fix: &str) -> ProviderError {
    ProviderError {
        code: "authentication",
        ..ProviderError::configuration(format!(
            "could not be called: the server's credentials are missing ({fix})"
        ))
    }
}

/// A token flow's token, renewed shortly before it expires; one renewal runs at a time. The
/// cache is per process generation, so a forked child never waits on a lock its parent held
/// at the fork (S-H-35, S-H-36).
pub struct Cached {
    source: Arc<dyn TokenSource>,
    state: PerProcess<Arc<Mutex<TokenState>>>,
}

type Refresh = Pin<Box<dyn Future<Output = Result<String, ProviderError>> + Send>>;

#[derive(Default)]
struct TokenState {
    token: Option<(String, Instant)>,
    // Every strong reference belongs to a waiter. Dropping the last one cancels the fetch.
    refresh: Option<WeakShared<Refresh>>,
}

impl Cached {
    /// The tokens of `source`.
    #[must_use]
    pub fn new(source: Box<dyn TokenSource>) -> Cached {
        Cached {
            source: source.into(),
            state: PerProcess::new(),
        }
    }

    /// A token that is valid for at least [`RENEW_BEFORE`].
    ///
    /// # Errors
    ///
    /// The flow's failure.
    pub async fn token(&self) -> Result<String, ProviderError> {
        let state = self.state.get(Arc::default);
        let refresh = {
            let mut cached = state.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some((value, expires)) = cached.token.as_ref()
                && expires.saturating_duration_since(Instant::now()) > RENEW_BEFORE
            {
                return Ok(value.clone());
            }
            cached
                .refresh
                .as_ref()
                .and_then(WeakShared::upgrade)
                .unwrap_or_else(|| {
                    let source = Arc::clone(&self.source);
                    let state = Arc::clone(state);
                    let fetch: Refresh = Box::pin(async move {
                        let result = source.fetch().await;
                        let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
                        state.refresh = None;
                        let (value, lives) = result?;
                        let now = Instant::now();
                        state.token = if lives > RENEW_BEFORE {
                            now.checked_add(lives)
                                .or_else(|| now.checked_add(MAX_LIFETIME))
                                .map(|expires| (value.clone(), expires))
                        } else {
                            None
                        };
                        Ok(value)
                    });
                    let refresh = fetch.shared();
                    cached.refresh = refresh.downgrade();
                    refresh
                })
        };
        refresh.await
    }
}

/// `pairs` as an `application/x-www-form-urlencoded` body.
#[must_use]
pub fn form(pairs: &[(&str, &str)]) -> String {
    pairs
        .iter()
        .map(|(key, value)| format!("{}={}", encode(key), encode(value)))
        .collect::<Vec<_>>()
        .join("&")
}

/// `text` percent-encoded for a form or a URL component.
#[must_use]
pub fn encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(byte));
        } else {
            use std::fmt::Write as _;
            write!(out, "%{byte:02X}").expect("a String takes writes");
        }
    }
    out
}

/// A token endpoint's reply: `access_token` and `expires_in` (seconds, a number or a
/// numeric string).
///
/// # Errors
///
/// `authentication` for a reply without a token.
pub fn token_reply(body: &[u8]) -> Result<(String, Duration), ProviderError> {
    let reply: serde_json::Value =
        serde_json::from_slice(body).map_err(|_| ProviderError::authentication())?;
    let token = reply
        .get("access_token")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .ok_or_else(ProviderError::authentication)?
        .to_owned();
    let seconds = match reply.get("expires_in") {
        Some(serde_json::Value::Number(n)) => n.as_u64(),
        Some(serde_json::Value::String(s)) => s.parse().ok(),
        _ => None,
    }
    .unwrap_or(300);
    Ok((token, Duration::from_secs(seconds)))
}

/// Posts a form to a token endpoint over the shared client.
///
/// # Errors
///
/// `authentication` for a rejection; the transport's failure otherwise.
pub async fn post_form(
    url: &str,
    pairs: &[(&str, &str)],
    headers: &[(&str, &str)],
) -> Result<(String, Duration), ProviderError> {
    let client = super::http::client()?;
    let mut builder = client
        .post(url)
        .header("content-type", "application/x-www-form-urlencoded")
        .body(form(pairs));
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let replied = super::http::send(
        builder,
        super::Attempt {
            context: None,
            deadline: Some(
                (tokio::time::Instant::now()
                    + crate::providers::transport::transport_config().auth_token)
                    .into_std(),
            ),
        },
    )
    .await
    .map_err(rejected)?;
    token_reply(&replied.body)
}

/// A token endpoint's rejection as `authentication`; transport failures stay what they are.
pub(super) fn rejected(error: ProviderError) -> ProviderError {
    match error.status {
        Some(status) if (400..500).contains(&status) && status != 429 => ProviderError {
            status: Some(status),
            ..ProviderError::authentication()
        },
        _ => error,
    }
}

#[cfg(test)]
mod tests {
    use std::future::pending;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Waker};

    use super::{Arc, Cached, Fetched, Future, TokenSource};

    struct PendingFlow {
        started: Arc<AtomicUsize>,
        dropped: Arc<AtomicUsize>,
    }

    struct Fetch(Arc<AtomicUsize>);

    impl Drop for Fetch {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl TokenSource for PendingFlow {
        fn fetch(&self) -> Fetched {
            self.started.fetch_add(1, Ordering::SeqCst);
            let fetch = Fetch(Arc::clone(&self.dropped));
            Box::pin(async move {
                let _fetch = fetch;
                pending().await
            })
        }
    }

    #[test]
    fn oauth_refresh_is_cancelled_when_the_last_waiter_leaves() {
        let started = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        let cached = Cached::new(Box::new(PendingFlow {
            started: Arc::clone(&started),
            dropped: Arc::clone(&dropped),
        }));
        let mut cx = Context::from_waker(Waker::noop());
        let mut first = Box::pin(cached.token());
        let mut second = Box::pin(cached.token());
        assert!(first.as_mut().poll(&mut cx).is_pending());
        assert!(second.as_mut().poll(&mut cx).is_pending());
        assert_eq!(started.load(Ordering::SeqCst), 1);
        drop(first);
        assert_eq!(dropped.load(Ordering::SeqCst), 0);
        drop(second);
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
        let mut next = Box::pin(cached.token());
        assert!(next.as_mut().poll(&mut cx).is_pending());
        assert_eq!(started.load(Ordering::SeqCst), 2);
    }
}
