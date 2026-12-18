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

//! Where an alias's tokens are counted (S-E-38), decided by its `tokens` section when the
//! configuration loads and never by reachability, and the remote count interface: the request
//! a tokenize endpoint is sent. The HTTP call itself belongs to the provider clients; a remote
//! count is a call of its alias, through the result cache and toward `max_model_calls`.

use std::sync::Arc;

use minijinja::value::Value;

use super::TokenError;
use crate::config::ModelConfig;

/// Who makes an alias's counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CountSource {
    /// A declared local tokenizer with the normal chat request form.
    Local {
        /// `tokens.model`: a Hub repository or a local path.
        model: String,
        /// `tokens.revision`.
        revision: Option<String>,
    },
    /// A tokenize endpoint (`adapter: vllm` with `endpoint`): request counts only.
    Remote {
        /// `tokens.endpoint`.
        endpoint: String,
        /// The model the request names: `tokens.model`, else the alias's `model`.
        model: String,
        /// `tokens.output.count`, the reply field holding the count.
        count_field: Option<String>,
    },
    /// The summed-text request form. Unpinned tokenizers use the host callbacks and pinned
    /// tokenizer files count the same texts in Rust.
    Host,
    /// Another adapter the build adds: each count and encoding is a call of the alias, which
    /// the adapter's transport answers.
    Adapter(String),
}

impl CountSource {
    /// The source of `alias`'s counts, or None when it declares no `tokens` section: a local
    /// tokenizer reads its declared `tokens.model`; a remote count's endpoint is
    /// `tokens.endpoint`, joined onto the alias's endpoint
    /// when it is relative, as `VLLMTokenAdapter.tokenize` joins it.
    ///
    /// # Errors
    ///
    /// `configuration` for a local tokenizer without a model, or a `vllm` section without
    /// a usable endpoint.
    pub fn of(alias: &ModelConfig) -> Result<Option<CountSource>, TokenError> {
        let Some(tokens) = alias.tokens.as_ref() else {
            return Ok(None);
        };
        Ok(Some(match tokens.adapter.as_str() {
            "hf_tokenizer" if tokens.tokenizer_file.is_some() => {
                if tokens.pinned_tokenizer.is_none() {
                    return Err(TokenError::configuration(
                        "tokens adapter hf_tokenizer needs a verified tokenizer_file",
                    ));
                }
                CountSource::Host
            }
            "hf_tokenizer" => CountSource::Local {
                model: tokens.model.clone().ok_or_else(|| {
                    TokenError::configuration("tokens adapter hf_tokenizer needs model")
                })?,
                revision: tokens.revision.clone(),
            },
            "vllm" => CountSource::Remote {
                endpoint: tokenize_endpoint(tokens.endpoint.as_deref(), alias.endpoint.as_deref())?,
                model: tokens.model.clone().unwrap_or_else(|| alias.model.clone()),
                count_field: tokens.count_field.clone(),
            },
            other => CountSource::Adapter(other.to_owned()),
        }))
    }

    /// Whether this source encodes, which text counts, token windows and cuts by token
    /// offset need (S-E-38 point 3): a tokenize endpoint returns no positions.
    #[must_use]
    pub fn encodes(&self) -> bool {
        !matches!(self, CountSource::Remote { .. })
    }
}

/// The URL a `vllm` count is sent to: `tokens.endpoint` when it is absolute, else joined onto
/// the alias's endpoint as `urljoin(endpoint.rstrip("/") + "/", tokens.endpoint)` joins it.
///
/// # Errors
///
/// `configuration` with `VLLMTokenAdapter`'s messages when either is missing.
pub fn tokenize_endpoint(
    tokens_endpoint: Option<&str>,
    alias_endpoint: Option<&str>,
) -> Result<String, TokenError> {
    let Some(endpoint) = tokens_endpoint else {
        return Err(TokenError::configuration(
            "vLLM token counting requires tokens.endpoint",
        ));
    };
    if endpoint.starts_with("http://") || endpoint.starts_with("https://") {
        return Ok(endpoint.to_owned());
    }
    let Some(base) = alias_endpoint else {
        return Err(TokenError::configuration(
            "A relative tokens.endpoint requires the model endpoint",
        ));
    };
    Ok(url_join(
        &format!("{}/", base.trim_end_matches('/')),
        endpoint,
    ))
}

/// RFC 3986 reference resolution as Python's `urllib.parse.urljoin` makes it for a base URL
/// with an authority: case-insensitive scheme handling, dot segments removed.
fn url_join(base: &str, reference: &str) -> String {
    let (scheme, rest) = base.split_once("://").unwrap_or(("", base));
    let scheme = scheme.to_ascii_lowercase();
    let mut reference = reference;
    if let Some((ref_scheme, ref_rest)) = scheme_prefix(reference) {
        if !ref_scheme.eq_ignore_ascii_case(&scheme) {
            return reference.to_owned();
        }
        if ref_rest.starts_with("//") {
            return format!("{scheme}:{ref_rest}");
        }
        reference = ref_rest;
    }
    let (authority, path_and_query) = rest.find('/').map_or((rest, ""), |at| rest.split_at(at));
    if let Some(network) = reference.strip_prefix("//") {
        return format!("{scheme}://{network}");
    }
    let base_path = path_and_query.split(['?', '#']).next().unwrap_or_default();
    if reference.starts_with('?') || reference.starts_with('#') {
        return format!("{scheme}://{authority}{base_path}{reference}");
    }
    let (reference_path, tail) = reference
        .find(['?', '#'])
        .map_or((reference, ""), |at| reference.split_at(at));
    let merged = if reference_path.starts_with('/') {
        reference_path.to_owned()
    } else {
        let directory = base_path.rfind('/').map_or("/", |at| &base_path[..=at]);
        format!("{directory}{reference_path}")
    };
    format!(
        "{scheme}://{authority}{}{tail}",
        remove_dot_segments(&merged)
    )
}

/// An RFC 3986 scheme prefix (`ALPHA *( ALPHA / DIGIT / "+" / "-" / "." ) ":"`) at the start
/// of `reference`, returning `(scheme, rest)`.
fn scheme_prefix(reference: &str) -> Option<(&str, &str)> {
    let (scheme, rest) = reference.split_once(':')?;
    let mut bytes = scheme.bytes();
    if !bytes.next()?.is_ascii_alphabetic() {
        return None;
    }
    bytes
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
        .then_some((scheme, rest))
}

/// RFC 3986 section 5.2.4, over a path that starts with `/`.
fn remove_dot_segments(path: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    let segments: Vec<&str> = path.split('/').skip(1).collect();
    for (index, segment) in segments.iter().enumerate() {
        let last = index + 1 == segments.len();
        match *segment {
            "." => {
                if last {
                    out.push("");
                }
            }
            ".." => {
                out.pop();
                if last {
                    out.push("");
                }
            }
            other => out.push(other),
        }
    }
    format!("/{}", out.join("/"))
}

/// A request count made by a call of the alias (S-E-38 point 4, S-E-50): the request's
/// messages and tools with a generation prompt, naming the tokenizer's model, as
/// `VLLMTokenAdapter` sends them to a tokenize endpoint; the count is the number the call
/// returns, with no margins (S-E-39). A count by the host or an application adapter names no
/// endpoint: the alias's call carries what its host needs.
#[derive(Clone, Debug)]
pub struct RemoteCountRequest {
    /// The tokenize endpoint, for a remote count.
    pub endpoint: Option<String>,
    /// The model the request names, for a remote count.
    pub model: Option<String>,
    /// The request's messages, as sent.
    pub messages: Vec<Value>,
    /// The request's tools.
    pub tools: Vec<Value>,
    /// Always true: a count is of the request as the model reads it.
    pub add_generation_prompt: bool,
    /// The reply field holding the count.
    pub count_field: String,
    /// The pieces of the split's input the request's messages are, each its message and its
    /// code points, where the request sends them as written or as a completion quotes them:
    /// a call then sends those messages, with their content parts and tool links, as the
    /// operation's request sends them (S-E-38 point 4). Empty for a request of other messages,
    /// such as `constitution`'s evidence.
    pub pieces: Vec<super::split::Piece>,
}

/// What answers remote counts: the provider client, or a fake in tests. A failed count is a
/// typed error of S-E-24 and never becomes a local count.
pub trait RemoteCounter {
    /// Stable tokenizer identity for cuts accepted by this counter.
    fn shared_split_identity(&self) -> Option<&[u8; 32]> {
        None
    }

    /// Whether read-ahead already considered this block in the current scan.
    fn considered_wire_block(&self, _key: crate::services::call::CallKey) -> bool {
        false
    }

    /// Reads possible older blocks before the split starts fitting them.
    ///
    /// # Errors
    ///
    /// A host-tier failure, when the tier returns one.
    fn prefetch_wire_blocks(
        &self,
        _keys: Vec<crate::services::call::CallKey>,
        _plan: Option<crate::services::call::CallKey>,
    ) -> Result<Option<Arc<crate::services::shared::Frame>>, TokenError> {
        Ok(None)
    }

    /// Takes a frame fetched by a batch for a related cut plan.
    fn take_wire_frame(
        &self,
        _key: crate::services::call::CallKey,
    ) -> Option<Arc<crate::services::shared::Frame>> {
        None
    }

    /// Reads a stable block's counts into the current split, or records a needed call.
    ///
    /// # Errors
    ///
    /// A pending effect or a typed failure from the tokenizer or store.
    fn wire_block(
        &self,
        _key: crate::services::call::CallKey,
        _messages: &[Value],
        _cap: usize,
    ) -> Result<(), TokenError> {
        Ok(())
    }

    /// The count the endpoint returns for `request`.
    ///
    /// # Errors
    ///
    /// The call's typed failure.
    fn count(&self, request: &RemoteCountRequest) -> Result<usize, TokenError>;

    /// The request's count, exact through `cap` and a lower bound above it.
    ///
    /// # Errors
    ///
    /// The call's typed failure.
    fn count_up_to(&self, request: &RemoteCountRequest, _cap: usize) -> Result<usize, TokenError> {
        self.count(request)
    }

    /// Whether a shared host tokenizer width proves this fixed wire metadata exceeds a cap.
    fn metadata_width_proves_overflow(&self, _metadata: &Value, _cap: usize) -> bool {
        false
    }

    /// Checks one selected host-wire chunk at the split's limit.
    ///
    /// # Errors
    ///
    /// The call's typed failure.
    fn selected_fit(&self, messages: &[Value], cap: usize) -> Result<usize, TokenError> {
        self.count_up_to(
            &RemoteCountRequest {
                endpoint: None,
                model: None,
                messages: messages.to_vec(),
                tools: Vec::new(),
                add_generation_prompt: true,
                count_field: "count".to_owned(),
                pieces: Vec::new(),
            },
            cap,
        )
    }

    /// Returns a previously answered count for `(form, pieces)` in the active split scope
    /// without rebuilding the request's messages.
    #[doc(hidden)]
    fn known_pieces(
        &self,
        _form: &super::split::RequestForm,
        _pieces: &[super::split::Piece],
    ) -> Option<usize> {
        None
    }

    /// Counts a request inside an active split scope, optionally associating its answer with
    /// `(form, pieces)` without changing [`RemoteCountRequest`].
    #[doc(hidden)]
    fn count_up_to_scoped(
        &self,
        request: &RemoteCountRequest,
        _scope: Option<(&super::split::RequestForm, &[super::split::Piece])>,
        cap: usize,
    ) -> Result<usize, TokenError> {
        self.count_up_to(request, cap)
    }

    /// Whether a request's count is the sum of its texts' counts, each message's texts the
    /// same in every request that holds it (the host's, S-E-38).
    fn counts_texts(&self) -> bool {
        false
    }
}

/// The request count of `messages` and `tools` for an alias whose request counts are calls:
/// a tokenize endpoint's, the host's or an application adapter's (S-E-38, S-E-50).
///
/// # Errors
///
/// `configuration` when the alias counts with a local tokenizer; the counter's failure
/// otherwise.
pub fn remote_request_count(
    source: &CountSource,
    counter: &dyn RemoteCounter,
    messages: &[Value],
    tools: &[Value],
    pieces: &[super::split::Piece],
) -> Result<usize, TokenError> {
    remote_request_count_up_to(source, counter, messages, tools, pieces, usize::MAX)
}

/// As [`remote_request_count`], allowing a lower bound above `cap`.
///
/// # Errors
///
/// As [`remote_request_count`].
pub fn remote_request_count_up_to(
    source: &CountSource,
    counter: &dyn RemoteCounter,
    messages: &[Value],
    tools: &[Value],
    pieces: &[super::split::Piece],
    cap: usize,
) -> Result<usize, TokenError> {
    remote_request_count_up_to_scoped(source, counter, messages, tools, pieces, None, cap)
}

pub(crate) fn remote_request_count_up_to_scoped(
    source: &CountSource,
    counter: &dyn RemoteCounter,
    messages: &[Value],
    tools: &[Value],
    pieces: &[super::split::Piece],
    scope: Option<(&super::split::RequestForm, &[super::split::Piece])>,
    cap: usize,
) -> Result<usize, TokenError> {
    let (endpoint, model, count_field) = match source {
        CountSource::Remote {
            endpoint,
            model,
            count_field,
        } => (
            Some(endpoint.clone()),
            Some(model.clone()),
            count_field.clone(),
        ),
        CountSource::Host | CountSource::Adapter(_) => (None, None, None),
        CountSource::Local { .. } => {
            return Err(TokenError::configuration(
                "the alias counts its requests with a local tokenizer",
            ));
        }
    };
    counter.count_up_to_scoped(
        &RemoteCountRequest {
            endpoint,
            model,
            messages: messages.to_vec(),
            tools: tools.to_vec(),
            add_generation_prompt: true,
            count_field: count_field.unwrap_or_else(|| "count".to_owned()),
            pieces: pieces.to_vec(),
        },
        scope,
        cap,
    )
}
