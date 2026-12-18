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

//! Microsoft Entra ID bearer tokens for Azure `OpenAI`: the client-credentials flow (a client
//! secret, or a federated assertion from a token file as workload identity writes it), a
//! token command whose output is the token (`az account get-access-token` JSON or the bare
//! token), or a file that holds the token.

use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use serde_json::Value as Json;

use super::{Cached, Fetched, TokenSource, key, missing, post_form};
use crate::providers::error::ProviderError;

/// The scope Azure `OpenAI` needs.
pub const COGNITIVE_SERVICES: &str = "https://cognitiveservices.azure.com/.default";

/// How long a token from a command or file is trusted when it does not say.
const UNSTATED: Duration = Duration::from_secs(300);

/// An Entra token flow.
#[derive(Clone, Debug)]
pub enum Flow {
    /// Client credentials with a secret from environment variable `secret_env`.
    Secret {
        /// The authority host, `https://login.microsoftonline.com` by default.
        authority: String,
        /// The tenant.
        tenant: String,
        /// The client (application) ID.
        client: String,
        /// The variable holding the secret.
        secret_env: String,
    },
    /// Client credentials with a federated assertion read from `file` at each renewal.
    Federated {
        /// The authority host.
        authority: String,
        /// The tenant.
        tenant: String,
        /// The client ID.
        client: String,
        /// The assertion file.
        file: PathBuf,
    },
    /// A command whose standard output is the token.
    Command(Vec<String>),
    /// A file that holds the token.
    File(PathBuf),
}

impl Flow {
    /// The flow, cached.
    #[must_use]
    pub fn cached(self) -> Cached {
        Cached::new(Box::new(self))
    }
}

impl TokenSource for Flow {
    fn fetch(&self) -> Fetched {
        let flow = self.clone();
        Box::pin(async move { fetch(&flow).await })
    }
}

async fn fetch(flow: &Flow) -> Result<(String, Duration), ProviderError> {
    match flow {
        Flow::Secret {
            authority,
            tenant,
            client,
            secret_env,
        } => {
            let secret = key(secret_env)?;
            post_form(
                &format!("{authority}/{}/oauth2/v2.0/token", super::encode(tenant)),
                &[
                    ("grant_type", "client_credentials"),
                    ("client_id", client),
                    ("client_secret", &secret),
                    ("scope", COGNITIVE_SERVICES),
                ],
                &[],
            )
            .await
        }
        Flow::Federated {
            authority,
            tenant,
            client,
            file,
        } => {
            let assertion = std::fs::read_to_string(file).map_err(|_| {
                missing(&format!(
                    "cannot read the federated token file {}",
                    file.display()
                ))
            })?;
            post_form(
                &format!("{authority}/{}/oauth2/v2.0/token", super::encode(tenant)),
                &[
                    ("grant_type", "client_credentials"),
                    ("client_id", client),
                    (
                        "client_assertion_type",
                        "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
                    ),
                    ("client_assertion", assertion.trim()),
                    ("scope", COGNITIVE_SERVICES),
                ],
                &[],
            )
            .await
        }
        Flow::Command(argv) => {
            let Some((command, arguments)) = argv.split_first() else {
                return Err(missing("the token command is empty"));
            };
            // Only the shared refresh owns the child. Dropping its last waiter kills it,
            // and the Tokio process driver reaps it.
            let output = tokio::process::Command::new(command)
                .args(arguments)
                .stdin(Stdio::null())
                .kill_on_drop(true)
                .output()
                .await
                .map_err(|error| {
                    missing(&format!("the token command could not be run: {error}"))
                })?;
            // The status only: the command's output may hold a credential.
            if !output.status.success() {
                return Err(missing(&match output.status.code() {
                    Some(code) => format!("the token command exited with status {code}"),
                    None => "the token command was stopped by a signal".to_owned(),
                }));
            }
            stated(&String::from_utf8_lossy(&output.stdout))
        }
        Flow::File(path) => std::fs::read_to_string(path)
            .map_err(|_| missing(&format!("cannot read the token file {}", path.display())))
            .and_then(|text| stated(&text)),
    }
}

/// A token as a command or file states it: `az account get-access-token` JSON
/// (`accessToken`, `expires_on` in epoch seconds) or the bare token.
fn stated(text: &str) -> Result<(String, Duration), ProviderError> {
    let text = text.trim();
    if let Ok(Json::Object(reply)) = serde_json::from_str::<Json>(text)
        && let Some(token) = reply.get("accessToken").and_then(Json::as_str)
    {
        let token = token.trim();
        if token.is_empty() {
            return Err(ProviderError::authentication());
        }
        let lives = reply
            .get("expires_on")
            .and_then(|at| at.as_u64().or_else(|| at.as_str()?.parse().ok()))
            .and_then(|at| {
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .ok()?
                    .as_secs();
                Some(Duration::from_secs(at.saturating_sub(now)))
            })
            .unwrap_or(UNSTATED);
        return Ok((token.to_owned(), lives));
    }
    if text.is_empty() {
        return Err(ProviderError::authentication());
    }
    Ok((text.to_owned(), UNSTATED))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stated_token_is_json_or_bare() {
        assert_eq!(stated(" abc \n").unwrap(), ("abc".to_owned(), UNSTATED));
        assert_eq!(
            stated(r#"{"accessToken": "t", "expires_on": 1}"#).unwrap(),
            ("t".to_owned(), Duration::ZERO)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cancelling_the_last_command_waiter_kills_and_reaps_its_child() {
        use std::future::{Future as _, poll_fn};

        use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader};
        use tokio::net::TcpListener;

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            tokio::time::timeout(Duration::from_secs(10), async {
                let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let cached = Flow::Command(vec![
                    "/bin/bash".to_owned(),
                    "-pc".to_owned(),
                    r#"exec 3<>"/dev/tcp/127.0.0.1/$1"
                       printf '%s\n' "$$" >&3
                       IFS= read -r reply <&3 && printf '%s\n' "$reply""#
                        .to_owned(),
                    "test-token-command".to_owned(),
                    listener.local_addr().unwrap().port().to_string(),
                ])
                .cached();

                let mut waiter = Box::pin(cached.token());
                let mut connected = std::pin::pin!(listener.accept());
                let (socket, _) = poll_fn(|cx| {
                    assert!(waiter.as_mut().poll(cx).is_pending());
                    connected.as_mut().poll(cx)
                })
                .await
                .unwrap();
                let mut socket = BufReader::new(socket);
                let mut pid = String::new();
                socket.read_line(&mut pid).await.unwrap();
                let pid: u32 = pid.trim_end().parse().unwrap();
                let child = PathBuf::from(format!("/proc/{pid}"));
                assert!(child.try_exists().unwrap());

                drop(waiter);
                assert_eq!(socket.read(&mut [0]).await.unwrap(), 0);
                while child.try_exists().unwrap() {
                    tokio::task::yield_now().await;
                }

                let (token, ()) = futures_util::future::join(cached.token(), async {
                    let (socket, _) = listener.accept().await.unwrap();
                    let mut socket = BufReader::new(socket);
                    let mut pid = String::new();
                    assert_ne!(socket.read_line(&mut pid).await.unwrap(), 0);
                    socket.get_mut().write_all(b"test-token\n").await.unwrap();
                    assert_eq!(socket.read(&mut [0]).await.unwrap(), 0);
                })
                .await;
                assert_eq!(token.unwrap(), "test-token");
                assert_eq!(cached.token().await.unwrap(), "test-token");
            })
            .await
            .expect("observe cancellation, reap the child, and fetch a fresh token");
        });
    }
}
