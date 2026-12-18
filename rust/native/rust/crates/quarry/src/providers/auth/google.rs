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

//! Google Application Default Credentials, as Google's client libraries find them: the file
//! `GOOGLE_APPLICATION_CREDENTIALS` names, else gcloud's well-known file, else the metadata
//! server. A file holds a service-account key (an RS256-signed JWT exchanged for a token,
//! signed with `graviola`), a user's refresh token, or an external account (workload identity
//! federation: a subject token from a file or URL exchanged at the security token service,
//! then impersonating a service account when the file names one).

use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use serde_json::{Value as Json, json};

use super::{Cached, Fetched, TokenSource, missing, post_form, rejected, token_reply};
use crate::providers::error::ProviderError;
use crate::providers::{Attempt, http};

/// The scope Vertex AI needs.
pub const CLOUD_PLATFORM: &str = "https://www.googleapis.com/auth/cloud-platform";

const METADATA: &str =
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token";
const TOKEN_URI: &str = "https://oauth2.googleapis.com/token";

/// Where the credentials come from.
#[derive(Clone, Debug)]
enum Source {
    ServiceAccount {
        email: String,
        key_der: Vec<u8>,
        token_uri: String,
    },
    User {
        client_id: String,
        client_secret: String,
        refresh_token: String,
        token_uri: String,
    },
    External {
        audience: String,
        subject_token_type: String,
        token_url: String,
        subject: Subject,
        impersonation: Option<String>,
    },
    Metadata {
        url: String,
    },
}

#[derive(Clone, Debug)]
enum Subject {
    File(PathBuf),
    Url(String, Vec<(String, String)>),
}

/// Application Default Credentials and the project they name, when they name one.
pub struct Adc {
    source: Source,
    /// The project of a service-account key or external account (`quota_project_id` or
    /// `project_id`), when the file names one.
    pub project: Option<String>,
}

impl Adc {
    /// The credentials the environment points to.
    ///
    /// # Errors
    ///
    /// A credentials file that cannot be read or is of no known type.
    pub fn find() -> Result<Adc, String> {
        let path = std::env::var_os("GOOGLE_APPLICATION_CREDENTIALS")
            .map(PathBuf::from)
            .or_else(|| {
                let well_known = std::env::var_os("CLOUDSDK_CONFIG")
                    .map(PathBuf::from)
                    .or_else(|| {
                        std::env::var_os("HOME")
                            .map(|home| PathBuf::from(home).join(".config").join("gcloud"))
                    })?
                    .join("application_default_credentials.json");
                well_known.is_file().then_some(well_known)
            });
        match path {
            Some(path) => {
                let text = std::fs::read(&path).map_err(|error| {
                    format!("cannot read Google credentials {}: {error}", path.display())
                })?;
                Adc::of_file(&text)
            }
            None => Ok(Adc {
                source: Source::Metadata {
                    url: std::env::var("GCE_METADATA_HOST").map_or_else(
                        |_| METADATA.to_owned(),
                        |host| {
                            format!(
                                "http://{host}/computeMetadata/v1/instance/service-accounts/default/token"
                            )
                        },
                    ),
                },
                project: None,
            }),
        }
    }

    /// The credentials a credentials file holds.
    ///
    /// # Errors
    ///
    /// A file of no known type or missing a field its type needs.
    pub fn of_file(bytes: &[u8]) -> Result<Adc, String> {
        let file: Json = serde_json::from_slice(bytes)
            .map_err(|_| "Google credentials file is not JSON".to_owned())?;
        let field = |name: &str| {
            file.get(name)
                .and_then(Json::as_str)
                .map(str::to_owned)
                .ok_or_else(|| format!("Google credentials file has no {name}"))
        };
        let project = file
            .get("quota_project_id")
            .or_else(|| file.get("project_id"))
            .and_then(Json::as_str)
            .map(str::to_owned);
        let token_uri = field("token_uri").unwrap_or_else(|_| TOKEN_URI.to_owned());
        let source = match file.get("type").and_then(Json::as_str) {
            Some("service_account") => Source::ServiceAccount {
                email: field("client_email")?,
                key_der: pem_der(&field("private_key")?)?,
                token_uri,
            },
            Some("authorized_user") => Source::User {
                client_id: field("client_id")?,
                client_secret: field("client_secret")?,
                refresh_token: field("refresh_token")?,
                token_uri,
            },
            Some("external_account") => {
                let credential = file
                    .get("credential_source")
                    .ok_or("Google credentials file has no credential_source")?;
                let subject = if let Some(path) = credential.get("file").and_then(Json::as_str) {
                    Subject::File(PathBuf::from(path))
                } else if let Some(url) = credential.get("url").and_then(Json::as_str) {
                    let headers = credential
                        .get("headers")
                        .and_then(Json::as_object)
                        .map_or_else(Vec::new, |headers| {
                            headers
                                .iter()
                                .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned())))
                                .collect()
                        });
                    Subject::Url(url.to_owned(), headers)
                } else {
                    return Err(
                        "Google external account credentials need a file or url credential_source"
                            .to_owned(),
                    );
                };
                if credential
                    .get("format")
                    .and_then(|f| f.get("type"))
                    .and_then(Json::as_str)
                    == Some("json")
                {
                    return Err(
                        "Google external account credentials with a JSON subject token format are not supported"
                            .to_owned(),
                    );
                }
                Source::External {
                    audience: field("audience")?,
                    subject_token_type: field("subject_token_type")?,
                    token_url: field("token_url")?,
                    subject,
                    impersonation: field("service_account_impersonation_url").ok(),
                }
            }
            other => {
                return Err(format!(
                    "Google credentials of type {} are not supported",
                    other.unwrap_or("(none)")
                ));
            }
        };
        Ok(Adc { source, project })
    }

    /// The token flow of these credentials, cached.
    #[must_use]
    pub fn cached(self) -> Cached {
        Cached::new(Box::new(Flow {
            source: self.source,
        }))
    }
}

/// The DER bytes of a PEM `PRIVATE KEY` block.
fn pem_der(pem: &str) -> Result<Vec<u8>, String> {
    let body: String = pem
        .lines()
        .filter(|line| !line.starts_with("-----"))
        .map(str::trim)
        .collect();
    STANDARD
        .decode(body)
        .map_err(|_| "Google service-account private_key is not PEM".to_owned())
}

struct Flow {
    source: Source,
}

impl TokenSource for Flow {
    fn fetch(&self) -> Fetched {
        let source = self.source.clone();
        Box::pin(async move { fetch(&source).await })
    }
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

/// The RS256 JWT a service account exchanges for a token.
///
/// # Errors
///
/// `authentication` for a key `graviola` cannot read or sign with.
pub fn assertion(
    email: &str,
    key_der: &[u8],
    audience: &str,
    at: u64,
) -> Result<String, ProviderError> {
    let header = URL_SAFE_NO_PAD.encode(br#"{"alg":"RS256","typ":"JWT"}"#);
    let claims = json!({
        "iss": email,
        "scope": CLOUD_PLATFORM,
        "aud": audience,
        "iat": at,
        "exp": at + 3600,
    });
    let claims = URL_SAFE_NO_PAD.encode(claims.to_string());
    let message = format!("{header}.{claims}");
    let key = graviola::signing::rsa::SigningKey::from_pkcs8_der(key_der)
        .map_err(|_| missing("the service-account private_key is not an RSA PKCS#8 key"))?;
    let mut signature = vec![0u8; key.modulus_len_bytes()];
    let signed = key
        .sign_pkcs1_sha256(&mut signature, message.as_bytes())
        .map_err(|_| missing("the service-account private_key cannot sign"))?;
    Ok(format!("{message}.{}", URL_SAFE_NO_PAD.encode(signed)))
}

async fn fetch(source: &Source) -> Result<(String, Duration), ProviderError> {
    match source {
        Source::ServiceAccount {
            email,
            key_der,
            token_uri,
        } => {
            let jwt = assertion(email, key_der, token_uri, now())?;
            post_form(
                token_uri,
                &[
                    ("grant_type", "urn:ietf:params:oauth:grant-type:jwt-bearer"),
                    ("assertion", &jwt),
                ],
                &[],
            )
            .await
        }
        Source::User {
            client_id,
            client_secret,
            refresh_token,
            token_uri,
        } => {
            post_form(
                token_uri,
                &[
                    ("grant_type", "refresh_token"),
                    ("client_id", client_id),
                    ("client_secret", client_secret),
                    ("refresh_token", refresh_token),
                ],
                &[],
            )
            .await
        }
        Source::External {
            audience,
            subject_token_type,
            token_url,
            subject,
            impersonation,
        } => {
            let subject_token = subject_token(subject).await?;
            let (federated, lives) = post_form(
                token_url,
                &[
                    (
                        "grant_type",
                        "urn:ietf:params:oauth:grant-type:token-exchange",
                    ),
                    ("audience", audience),
                    ("scope", CLOUD_PLATFORM),
                    (
                        "requested_token_type",
                        "urn:ietf:params:oauth:token-type:access_token",
                    ),
                    ("subject_token_type", subject_token_type),
                    ("subject_token", &subject_token),
                ],
                &[],
            )
            .await?;
            match impersonation {
                None => Ok((federated, lives)),
                Some(url) => impersonate(url, &federated).await,
            }
        }
        Source::Metadata { url } => {
            let client = http::client()?;
            let builder = client.get(url).header("metadata-flavor", "Google");
            let replied = http::send(
                builder,
                Attempt {
                    context: None,
                    deadline: Some(
                        (tokio::time::Instant::now()
                            + crate::providers::transport::transport_config().auth_metadata)
                            .into_std(),
                    ),
                },
            )
            .await
            .map_err(|error| match error.code {
                "connection" | "timeout" => missing(
                    "no GOOGLE_APPLICATION_CREDENTIALS, no gcloud application default \
                         credentials, and no metadata server",
                ),
                _ => rejected(error),
            })?;
            token_reply(&replied.body)
        }
    }
}

async fn subject_token(subject: &Subject) -> Result<String, ProviderError> {
    match subject {
        Subject::File(path) => std::fs::read_to_string(path)
            .map(|text| text.trim().to_owned())
            .map_err(|_| {
                missing(&format!(
                    "cannot read the subject token file {}",
                    path.display()
                ))
            }),
        Subject::Url(url, headers) => {
            let client = http::client()?;
            let mut builder = client.get(url);
            for (name, value) in headers {
                builder = builder.header(name, value);
            }
            let replied = http::send(
                builder,
                Attempt {
                    context: None,
                    deadline: Some(
                        (tokio::time::Instant::now()
                            + crate::providers::transport::transport_config().auth_metadata)
                            .into_std(),
                    ),
                },
            )
            .await
            .map_err(rejected)?;
            Ok(String::from_utf8_lossy(&replied.body).trim().to_owned())
        }
    }
}

async fn impersonate(url: &str, federated: &str) -> Result<(String, Duration), ProviderError> {
    let client = http::client()?;
    let builder = client
        .post(url)
        .header("authorization", format!("Bearer {federated}"))
        .header("content-type", "application/json")
        .body(json!({"scope": [CLOUD_PLATFORM], "lifetime": "3600s"}).to_string());
    let replied = http::send(
        builder,
        Attempt {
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
    let reply: Json =
        serde_json::from_slice(&replied.body).map_err(|_| ProviderError::authentication())?;
    let token = reply
        .get("accessToken")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(ProviderError::authentication)?;
    Ok((token.to_owned(), Duration::from_secs(3600)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_service_account_assertion_verifies_with_its_public_key() {
        let key =
            graviola::signing::rsa::SigningKey::generate(graviola::signing::rsa::KeySize::Rsa2048)
                .expect("a key");
        let mut der = vec![0u8; 4096];
        let der = key.to_pkcs8_der(&mut der).expect("PKCS#8").to_vec();
        let jwt = assertion(
            "sa@p.iam.gserviceaccount.com",
            &der,
            TOKEN_URI,
            1_700_000_000,
        )
        .unwrap();
        let parts: Vec<&str> = jwt.split('.').collect();
        assert_eq!(parts.len(), 3);
        let claims: Json =
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(parts[1]).unwrap()).unwrap();
        assert_eq!(claims["aud"], TOKEN_URI);
        assert_eq!(claims["exp"], 1_700_003_600);
        let signature = URL_SAFE_NO_PAD.decode(parts[2]).unwrap();
        key.public_key()
            .verify_pkcs1_sha256(&signature, format!("{}.{}", parts[0], parts[1]).as_bytes())
            .expect("the signature verifies");
    }

    #[test]
    fn credential_files_name_their_flow() {
        let user = br#"{"type": "authorized_user", "client_id": "c", "client_secret": "s",
                        "refresh_token": "r", "quota_project_id": "p"}"#;
        let adc = Adc::of_file(user).unwrap();
        assert_eq!(adc.project.as_deref(), Some("p"));
        assert!(matches!(adc.source, Source::User { .. }));
        let external = br#"{"type": "external_account", "audience": "a",
            "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
            "token_url": "https://sts.googleapis.com/v1/token",
            "credential_source": {"file": "/var/run/token"}}"#;
        assert!(matches!(
            Adc::of_file(external).unwrap().source,
            Source::External { .. }
        ));
        assert!(Adc::of_file(br#"{"type": "impersonated_service_account"}"#).is_err());
    }
}
