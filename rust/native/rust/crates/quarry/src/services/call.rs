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

//! One effect shape: `Call{service, op, input, args} ->
//! Outcome`, and the content key of a call (S-H-9).
//!
//! A call is rendered from an effect request over the input view: each message becomes its
//! role and content text, so the call holds no reference into the view and two scans that
//! send the same request give equal calls. The provider-native request a transport builds
//! from the call includes the rendered template input.

use std::collections::HashSet;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;

use minijinja::value::Value as Template;

use super::effect::Alias;
use super::effect::Transport;
use crate::eval::value::TextBytes;
use crate::foundation::fault::Fault;
use crate::foundation::key_hash::KeyHasher;
use crate::foundation::numbers::Int;
use crate::providers::request::Built;
use crate::providers::request::WireContent;
use crate::providers::request::{sends_nothing, tools_position};
use crate::services::conversation::RawCallId;
use crate::services::json::Json;
use crate::services::value::WindowCut;
use crate::tokens::windows::CutResult;

/// The key prefix: the encoding's version (S-H-9).
pub const KEY_PREFIX: &[u8; 5] = b"qrs4/";

/// The arguments of a classify call that writes no tools.
const NO_TOOLS: &[Payload] = &[Payload::Null];

/// A call's content key: the version prefix and SHA-256 of the canonical encoding (S-H-9).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CallKey(pub [u8; 37]);

/// A decoder's private input, keyed only within the scan. A native cut already owns its
/// immutable geometry. Compare that geometry only when the call and rendering agree.
#[derive(Clone)]
pub(crate) enum WindowDecoderKey {
    Native(Arc<WindowCut>),
    Written([u8; 32]),
}

impl PartialEq for WindowDecoderKey {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Native(left), Self::Native(right)) => {
                Arc::ptr_eq(left, right)
                    || (left.rendering_digest() == right.rendering_digest()
                        && left.rendering == right.rendering
                        && left.window_lengths().len() == right.window_lengths().len()
                        && left
                            .window_offsets()
                            .zip(right.window_offsets())
                            .all(|(left, right)| left.eq(right)))
            }
            (Self::Written(left), Self::Written(right)) => left == right,
            _ => false,
        }
    }
}

impl Eq for WindowDecoderKey {}

impl Hash for WindowDecoderKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Native(cut) => cut.rendering_digest().hash(state),
            Self::Written(digest) => digest.hash(state),
        }
    }
}

/// An internal count of a rendered provider prompt, with its messages and tools as written.
pub const COUNT_BUILT_REQUEST: &str = "count_built_request";

/// The Python oracle's cap for `input_tokens(text)`. Its reply is the full integer count.
pub const HOST_TEXT_COUNT_CAP: i64 = isize::MAX as i64;

/// A capped host text count whose result is used only to verify the UTF-8 byte bound.
pub(crate) const BYTE_BOUND_PROBE: &str = "byte_bound_probe";

impl CallKey {
    pub(crate) fn with_execution_policy(self, alias: &Alias, operation: &str) -> Self {
        let retry = alias.retry;
        let transport = alias.transport_config;
        let custom_retry = retry != crate::config::default_retry_policy();
        let custom_transport = transport != crate::config::TransportConfig::default()
            && matches!(alias.transport_for(operation), Transport::Provider(_));
        if !custom_retry && !custom_transport {
            return self;
        }
        let mut hasher = KeyHasher::new();
        hasher.update(b"execution-policy/1");
        hasher.update(self.0);
        hasher.update([u8::from(custom_retry), u8::from(custom_transport)]);
        if custom_retry {
            hasher.update(retry.identity());
        }
        if custom_transport {
            for duration in [
                transport.http_pool_idle,
                transport.bedrock_stream_idle,
                transport.auth_metadata,
                transport.auth_token,
            ] {
                hasher.update(duration.as_nanos().to_le_bytes());
            }
        }
        let mut key = self.0;
        key[5..].copy_from_slice(&hasher.finish());
        Self(key)
    }

    pub(crate) fn host_byte_bound(model: &str, revision: Option<&str>) -> Self {
        let mut hasher = KeyHasher::new();
        hasher.update(b"host-text-byte-bound/1");
        let mut encoder = Encoder::<false>(&mut hasher);
        encoder.text(model);
        encoder.optional(revision);
        let mut key = [0; 37];
        key[..5].copy_from_slice(KEY_PREFIX);
        key[5..].copy_from_slice(&hasher.finish());
        Self(key)
    }

    /// The key as the version prefix and 64 lowercase hexadecimal digits (`key_type: S`).
    #[must_use]
    pub fn text(&self) -> String {
        use std::fmt::Write as _;
        let (prefix, digest) = self.0.split_at(KEY_PREFIX.len());
        let mut out = String::with_capacity(prefix.len() + 2 * digest.len());
        out.push_str(&String::from_utf8_lossy(prefix));
        for byte in digest {
            write!(out, "{byte:02x}").expect("a String takes writes");
        }
        out
    }
}

impl std::fmt::Debug for CallKey {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.text())
    }
}

/// A value a call sends.
#[derive(Clone, Debug)]
pub enum Payload {
    /// Missing or null.
    Null,
    /// A bool.
    Bool(bool),
    /// An integer, in canonical decimal.
    Int(Arc<str>),
    /// A finite float.
    Float(f64),
    /// A text.
    Text(TextBytes),
    /// A message: its role, content text, and the tool calls it makes or the call it answers.
    Message {
        /// `role`.
        role: Arc<str>,
        /// The content text.
        content: TextBytes,
        /// Its `tool_calls` and `tool_call_id` as the conversation sent them; none for a
        /// message with neither, and for a derived `message(...)` value.
        links: Option<Arc<ToolLinks>>,
    },
    /// A tool definition the conversation offers, sent as the request's `tools` (S-E-10).
    Tool {
        /// `type`.
        kind: Arc<str>,
        /// The function's name.
        name: Arc<str>,
        /// The function's `description`, when it has one.
        description: Option<TextBytes>,
        /// The function's `parameters`, when it has them.
        parameters: Option<Json>,
    },
    /// A multipart input item as a message of its section's role (S-E-55).
    Item {
        /// The declared role.
        role: Arc<str>,
        /// The nonempty content fields in declared order.
        contents: Vec<TextBytes>,
    },
    /// A list.
    List(Vec<Payload>),
    /// A JSON value of the input.
    Json(Json),
    /// A JSON value the engine or a model wrote (`Place::Built`), such as a measure's request
    /// messages or a cut's windows: a list of message objects is sent as written (C-464).
    Written(Json),
}

/// What a request sends of a message beside its role and content text, as the conversation
/// sent it: its tool calls, the call a tool response answers, and whether its content is null.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolLinks {
    /// Its `tool_calls`, in order.
    pub calls: Vec<WireCall>,
    /// The `tool_call_id` of a tool response.
    pub tool_call_id: Option<Arc<str>>,
    /// Whether `content` is null or absent (S-E-7: a quoted record leaves it out).
    pub null_content: bool,
    /// Why a call or the `tool_call_id` cannot be read, when one cannot: a request that sends
    /// the links fails with it (`invalid_input`), and one that renders only the messages' texts
    /// reads the message as it reads any other.
    pub unreadable: Option<Arc<str>>,
    /// A link fault that also prevents presenting the input to a registered builder.
    pub builder_unreadable: Option<Arc<str>>,
    /// The first missing call id, for classification that sends calls as-is.
    pub missing_call_id: Option<Arc<str>>,
}

impl ToolLinks {
    pub(crate) fn fault(&self, builder: bool) -> Option<&Arc<str>> {
        if builder {
            self.builder_unreadable.as_ref()
        } else {
            self.unreadable.as_ref()
        }
    }
}

/// One tool call as sent: `id`, `type`, and its function's `name` and `arguments` text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireCall {
    /// `id`.
    pub id: RawCallId,
    /// `type`.
    pub kind: Arc<str>,
    /// `function.name`.
    pub name: Arc<str>,
    /// `function.arguments`, as sent.
    pub arguments: TextBytes,
}

impl Payload {
    /// A spans read may share a message classification whose wire checks are the same.
    /// Classify alone checks for originating tool calls and missing assistant call IDs.
    fn shares_message_classification(&self) -> bool {
        fn collect<'a>(
            input: &'a Payload,
            calls: &mut HashSet<&'a str>,
            results: &mut Vec<&'a str>,
        ) -> bool {
            match input {
                Payload::Message { role, links, .. } => {
                    if &**role == "tool" {
                        let Some(id) = links
                            .as_ref()
                            .and_then(|links| links.tool_call_id.as_deref())
                        else {
                            return false;
                        };
                        results.push(id);
                    }
                    if let Some(links) = links {
                        if links.missing_call_id.is_some() {
                            return false;
                        }
                        calls.extend(links.calls.iter().filter_map(|call| match &call.id {
                            RawCallId::Text(id) => Some(id.as_ref()),
                            _ => None,
                        }));
                    }
                    true
                }
                Payload::List(items) => items.iter().all(|item| collect(item, calls, results)),
                Payload::Written(_) => false,
                _ => true,
            }
        }
        let mut calls = HashSet::new();
        let mut results = Vec::new();
        collect(self, &mut calls, &mut results) && results.iter().all(|id| calls.contains(id))
    }

    /// The messages this model input holds as the template values a builder reads, each a
    /// mapping of `role` and `content` in that order, with its `tool_calls` and
    /// `tool_call_id` when `links` is set and it has them, as a request sends them (S-E-10);
    /// a text is one user message and an item supplies its section's role and content fields.
    ///
    /// # Errors
    ///
    /// `invalid_input` for a tool definition or a scalar, which hold no messages, and for
    /// links that cannot be read when they are sent.
    pub fn messages_template(&self, links: bool, out: &mut Vec<Template>) -> Result<(), Fault> {
        self.messages_template_with(links, false, &[], 0, out)
    }

    pub(crate) fn messages_template_with(
        &self,
        links: bool,
        builder: bool,
        parts: &[(usize, WireContent)],
        start: usize,
        out: &mut Vec<Template>,
    ) -> Result<(), Fault> {
        let text = |text: &str| Template::from(text);
        match self {
            Payload::Null => {}
            Payload::Message {
                role,
                content,
                links: found,
            } => {
                let content = match parts.binary_search_by_key(&(out.len() - start), |(at, _)| *at)
                {
                    Ok(index) => parts[index].1.checked_template()?,
                    Err(_) => Template::from(content.as_arc()),
                };
                if let Some(found) = found.as_deref().filter(|_| links) {
                    let mut fields = vec![("role", text(role)), ("content", content)];
                    if let Some(reason) = found.fault(builder) {
                        return Err(Fault::invalid_input(&**reason));
                    }
                    if found.null_content {
                        fields[1].1 = Template::from(());
                    }
                    if !found.calls.is_empty() {
                        let calls: Vec<Template> = found
                            .calls
                            .iter()
                            .map(|call| {
                                let mut fields = Vec::with_capacity(3);
                                match &call.id {
                                    RawCallId::Absent => {}
                                    RawCallId::Null => fields.push(("id", Template::from(()))),
                                    RawCallId::Text(id) => fields.push(("id", text(id))),
                                }
                                fields.extend([
                                    ("type", text(&call.kind)),
                                    (
                                        "function",
                                        Template::from_pairs([
                                            ("name", text(&call.name)),
                                            ("arguments", text(&call.arguments)),
                                        ]),
                                    ),
                                ]);
                                Template::from_pairs(fields)
                            })
                            .collect();
                        fields.push(("tool_calls", Template::from(calls)));
                    }
                    if let Some(id) = &found.tool_call_id {
                        fields.push(("tool_call_id", text(id)));
                    }
                    out.push(Template::from_pairs(fields));
                } else {
                    out.push(Template::from_pairs([
                        ("role", text(role)),
                        ("content", content),
                    ]));
                }
            }
            Payload::Text(content) => out.push(Template::from_pairs([
                ("role", text("user")),
                ("content", Template::from(content.as_arc())),
            ])),
            Payload::Item { role, contents } => {
                let content = if links {
                    crate::template::pyjson::json_template(&item_wire_content(contents))?
                } else {
                    Template::from(item_text(contents).as_arc())
                };
                out.push(Template::from_pairs([
                    ("role", text(role)),
                    ("content", content),
                ]));
            }
            Payload::List(items) => {
                for item in items {
                    item.messages_template_with(links, builder, parts, start, out)?;
                }
            }
            Payload::Tool { .. }
            | Payload::Bool(_)
            | Payload::Int(_)
            | Payload::Float(_)
            | Payload::Json(_)
            | Payload::Written(_) => {
                return Err(Fault::invalid_input("a model input that holds no messages"));
            }
        }
        Ok(())
    }

    /// The message contents the payload sends, in order.
    #[must_use]
    pub fn contents(&self) -> Vec<Arc<str>> {
        match self {
            Payload::Message { content, .. } => vec![Arc::clone(content.as_arc())],
            Payload::Item { contents, .. } => vec![Arc::clone(item_text(contents).as_arc())],
            Payload::List(items) => items.iter().flat_map(Payload::contents).collect(),
            Payload::Text(text) => vec![Arc::clone(text.as_arc())],
            _ => Vec::new(),
        }
    }
}

/// One call: the alias that serves it, the operation, the model input and the other arguments.
#[derive(Clone, Debug)]
pub struct Call {
    /// The model alias.
    pub service: Arc<str>,
    /// The operation's short name: `classify`, `score`, `spans`, `complete`, ...
    pub op: &'static str,
    /// The model input.
    pub input: Payload,
    /// The other arguments, in parameter order.
    pub args: Vec<Payload>,
    /// The request its provider transport builds for it, once
    /// ([`Request::built`](crate::providers::request::Request::built)). A counted score's
    /// rendered prompt supplies its reply key after preparation.
    pub built: Built,
}

impl Call {
    /// Whether this classifier input contains no text (S-E-3).
    pub(crate) fn empty_classification(&self) -> bool {
        self.op == "classify"
            && matches!(self.classification_input(), Payload::Text(text) | Payload::Message { content: text, .. } if text.is_empty())
            && self.args.iter().all(|arg| matches!(arg, Payload::Null))
    }

    /// One user message is sent as its text whether it was selected alone or as a list.
    pub(crate) fn classification_input(&self) -> &Payload {
        if let Payload::List(items) = &self.input
            && let [message @ Payload::Message { role, .. }] = items.as_slice()
            && &**role == "user"
        {
            return message;
        }
        &self.input
    }

    /// The content key of this call as `alias` serves it: the transport, endpoint, model,
    /// revision, operation, reader version and settings, and the request (S-H-8, S-H-9). No
    /// alias name, tenant, scan or host request is part of it.
    #[must_use]
    pub fn key(&self, alias: &Alias) -> CallKey {
        self.key_encoded::<false, false>(alias, None)
    }

    /// The process can name a window request from its packed rows. The shared tier and
    /// the public request key retain the canonical written-row encoding.
    pub(crate) fn flight_key(&self, alias: &Alias) -> CallKey {
        if matches!(self.op, "classify_windows" | "window_spans")
            && let Some(digest) = self.window_ids_digest()
        {
            self.key_encoded_with_windows::<false, false>(alias, None, Some(digest))
        } else {
            self.key(alias)
        }
    }

    fn window_ids_digest(&self) -> Option<[u8; 32]> {
        if let Some(payload) = self.built.token_windows() {
            let cut = &payload.cut;
            return Some(cut.sent_ids_digest(|| {
                let mut digest = WindowIdsDigest::new(cut.ranges().len());
                for index in 0..cut.ranges().len() {
                    digest
                        .row(cut.window_len(index), cut.ids_at(index).map(Some))
                        .expect("packed window IDs are validated");
                }
                digest.finish()
            }));
        }
        let Payload::Written(Json::Array(rows)) = &self.input else {
            return None;
        };
        let mut digest = WindowIdsDigest::new(rows.len());
        for row in rows.iter() {
            let Json::Array(ids) = row else {
                return None;
            };
            digest.row(
                ids.len(),
                ids.iter().map(|id| match id {
                    Json::Int(Int::Small(id)) => u32::try_from(*id).ok(),
                    _ => None,
                }),
            )?;
        }
        Some(digest.finish())
    }

    pub(crate) fn shared_key(&self, alias: &Alias) -> CallKey {
        self.key_encoded::<false, true>(alias, self.built.score_key().map(|(_, digest)| digest))
    }

    /// The key of a score whose input limit counts its rendered prompt. The original
    /// request key still identifies preparation of that prompt.
    pub(crate) fn rendered_score_key(&self, alias: &Alias, prompt: &[Json]) -> Option<CallKey> {
        self.built
            .keep_score_key(|| {
                let mut hasher = KeyHasher::new();
                let mut encoder = Encoder::<false>(&mut hasher);
                encoder.count(prompt.len());
                for message in prompt {
                    encoder.json(message);
                }
                let digest = hasher.finish();
                (
                    self.key_encoded::<false, false>(alias, Some(digest)),
                    digest,
                )
            })
            .map(|(key, _)| key)
    }

    fn key_encoded<const OLD: bool, const SHARED: bool>(
        &self,
        alias: &Alias,
        score_prompt: Option<[u8; 32]>,
    ) -> CallKey {
        self.key_encoded_with_windows::<OLD, SHARED>(alias, score_prompt, None)
    }

    fn key_encoded_with_windows<const OLD: bool, const SHARED: bool>(
        &self,
        alias: &Alias,
        score_prompt: Option<[u8; 32]>,
        window_ids: Option<[u8; 32]>,
    ) -> CallKey {
        let mut hasher = KeyHasher::new();
        let mut encoder = Encoder::<OLD>(&mut hasher);
        if SHARED {
            encoder.tag(b'R');
            encoder.tag(super::shared::REPLY_VERSION);
        }
        encoder.tag(b'C');
        let transport = alias.transport_for(self.op);
        encoder.tag(b'p');
        encoder.optional(alias.endpoint.as_deref().filter(|_| !SHARED));
        encoder.text(&alias.model);
        encoder.optional(alias.revision.as_deref());
        // A spans read's threshold is a reading setting, applied after the cache (S-E-62), and
        // where its alias's transport decodes spans from a classification, the read sends what
        // a classify of its input with no tools written sends: the two share one call (S-E-2,
        // S-E-9).
        let (op, args) = match self.op {
            "spans"
                if self.keeps_message_head()
                    || (alias.spans_classify && self.input.shares_message_classification()) =>
            {
                ("classify", NO_TOOLS)
            }
            // Native finders also read the rendered message boundaries. Ordinary spans
            // have only the threshold, so their keys still depend on the sent input alone.
            "spans" => ("spans", self.args.get(1..).unwrap_or_default()),
            "window_spans" => ("classify_windows", self.args.get(..2).unwrap_or(&self.args)),
            op => (op, self.args.as_slice()),
        };
        encoder.text(op);
        // The reader version: the fake and built-in readers of this engine.
        encoder.text(match op {
            "score" => "reader-3",
            "complete" => "reader-2",
            // Earlier shared entries hashed the unrendered messages, even if a
            // built-in classifier prepended roles or otherwise changed the text.
            "classify" if !OLD && SHARED => "reader-2",
            _ => "reader-1",
        });
        // A window classification and an encoding read no head: every head of the model
        // shares them (S-E-56).
        encoder.text(Self::result_reader::<SHARED>(alias, op, transport));
        if transport.native_token_heads() && (self.keeps_message_head() || self.keeps_window_head())
            || (self.op == "spans"
                && matches!(transport, Transport::Provider(provider) if provider.requests_token_head(self.op)))
        {
            encoder.tag(b'T');
        }
        if let Some(digest) = score_prompt {
            encoder.tag(b'R');
            encoder.0.update(digest);
        } else {
            self.encode_request(&mut encoder, op, transport, args, window_ids);
        }
        let digest = hasher.finish();
        let mut key = [0u8; 37];
        let version = if window_ids.is_some() {
            b"qwi1/"
        } else if OLD {
            b"qrs2/"
        } else {
            KEY_PREFIX
        };
        key[..5].copy_from_slice(version);
        key[5..].copy_from_slice(&digest);
        CallKey(key)
    }

    fn encode_request<const OLD: bool>(
        &self,
        encoder: &mut Encoder<OLD>,
        op: &str,
        transport: &Transport,
        args: &[Payload],
        window_ids: Option<[u8; 32]>,
    ) {
        let wire_builder = !OLD
            && matches!(transport, Transport::Provider(provider) if provider.uses_message_wire_builder());
        let args = self.encode_input(encoder, op, transport, args, window_ids);
        // Request::of ignores empty trailing slots. Keep unsupported arguments
        // distinct so a warm hit cannot hide a request error.
        let args = if wire_builder
            && matches!(
                op,
                "classify" | "complete" | "score" | "input_tokens" | "spans"
            ) {
            let sent = tools_position(op).map_or(0, |at| at + 1);
            if args.len() > sent && args[sent..].iter().all(|arg| sends_nothing(Some(arg))) {
                &args[..sent]
            } else {
                args
            }
        } else {
            args
        };
        // Internal remote counts already use the zero-argument form.
        let args = if wire_builder
            && op == "input_tokens"
            && args.len() == 1
            && sends_nothing(args.first())
        {
            &[][..]
        } else {
            args
        };
        // The ordinary wire builder gives omitted and empty tools the same meaning.
        // Keep the existing null spelling in the key, including when the slot is absent.
        let empty_tools = if wire_builder && matches!(op, "classify" | "complete" | "score") {
            tools_position(op).filter(|&at| at <= args.len() && sends_nothing(args.get(at)))
        } else {
            None
        };
        let append_null = empty_tools == Some(args.len());
        encoder.count(args.len() + usize::from(append_null));
        for (index, arg) in args.iter().enumerate() {
            encoder.payload(if empty_tools == Some(index) {
                &Payload::Null
            } else {
                arg
            });
        }
        if append_null {
            encoder.payload(&Payload::Null);
        }
        if !self.built.multipart().is_empty() {
            encoder.tag(b'P');
            encoder.count(self.built.multipart().len());
            for (at, content) in self.built.multipart() {
                encoder.count(*at);
                encoder.json(&Json::Array(Arc::clone(&content.parts)));
                encoder.optional(content.fault.as_deref());
            }
        }
        if !matches!(op, "score" | "spans") && !sends_nothing(args.first()) {
            // Tool order already participates in the key. Version the wire that uses it.
            encoder.tag(b'W');
        }
        if !self.built.positions().is_empty() {
            encoder.tag(b'I');
            encoder.count(self.built.positions().len());
            for &(at, position) in self.built.positions() {
                encoder.count(at);
                encoder.count(position);
            }
        }
    }

    fn result_reader<'a, const SHARED: bool>(
        alias: &'a Alias,
        op: &str,
        transport: &'a Transport,
    ) -> &'a str {
        let readers = if SHARED {
            alias.shared_readers.as_deref()
        } else {
            None
        };
        let reader = readers.map_or(alias.reader.as_str(), |settings| settings.reader.as_str());
        let classify = readers.map_or(alias.classify_reader.as_deref(), |settings| {
            settings.classify.as_deref()
        });
        let windows = readers.map_or(alias.windowing.as_deref(), |settings| {
            settings.windows.as_deref()
        });
        let classify_reader = || {
            classify.unwrap_or_else(|| match transport {
                Transport::Provider(provider) if provider.reads_heads() => {
                    if SHARED {
                        provider.shared_classify_identity()
                    } else {
                        provider.classify_identity()
                    }
                }
                Transport::Provider(_) => reader,
            })
        };
        match (op, windows) {
            ("complete", _) => readers
                .map_or(alias.completion_reader.as_deref(), |settings| {
                    settings.completion.as_deref()
                })
                .unwrap_or(reader),
            // Cut settings govern which windows an alias can read. The returned rows
            // depend on the transmitted windows and routing counts, not on how they were cut.
            ("classify_windows" | "encode" | "encode_ids", Some(windowing)) => windowing,
            ("classify", _) | ("classify_windows", None) => classify_reader(),
            ("spans", _) if matches!(transport, Transport::Provider(p) if p.reads_heads()) => {
                classify_reader()
            }
            _ => reader,
        }
    }

    fn encode_input<'a, const OLD: bool>(
        &self,
        encoder: &mut Encoder<OLD>,
        operation: &str,
        transport: &Transport,
        args: &'a [Payload],
        window_ids: Option<[u8; 32]>,
    ) -> &'a [Payload] {
        if operation == "classify_windows" {
            if let Some(digest) = window_ids {
                encoder.tag(b'W');
                encoder.0.update(digest);
            } else if let Some(window) = self.built.token_windows() {
                encoder.native_window_input(&window.cut);
            } else {
                encoder.window_input(&self.input);
            }
            if transport.native_token_heads() {
                &args[..args.len().min(2)]
            } else {
                args
            }
        } else {
            let input = if (operation == "classify"
                || !OLD && matches!(operation, "complete" | "score" | "spans" | "input_tokens"))
                && let Payload::List(items) = &self.input
                && let [message @ (Payload::Message { .. } | Payload::Item { .. })] =
                    items.as_slice()
                && let Transport::Provider(provider) = transport
                && provider.flattens_message_lists()
            {
                message
            } else {
                &self.input
            };
            let joins_item_fields = matches!(transport, Transport::Provider(provider)
                if !provider.sends_message_parts(operation));
            if operation == "classify"
                && let Payload::Text(text) = input
                && matches!(transport, Transport::Provider(provider) if provider.uses_message_wire_builder())
                && !self.built.custom_classifier
            {
                encoder.message("user", text, None, false);
            } else {
                encoder.payload_with_input_shape(
                    input,
                    joins_item_fields,
                    !OLD && operation == "score"
                        && matches!(transport, Transport::Provider(provider) if provider.normalizes_score_null()),
                );
            }
            args
        }
    }

    /// The packed window input, when this host accepts token ranges directly.
    #[must_use]
    pub fn token_windows(&self) -> Option<&crate::tokens::windows::TokenCut> {
        match &self.built.token_windows()?.cut {
            CutResult::Placed { cut, .. } => Some(cut),
            CutResult::Deferred(_) => None,
        }
    }

    /// Each packed row's length, including special IDs.
    pub fn packed_window_lengths(&self) -> Option<impl ExactSizeIterator<Item = usize> + '_> {
        let cut = &self.built.token_windows()?.cut;
        Some((0..cut.ranges().len()).map(|index| cut.window_len(index)))
    }

    /// The packed ID rows of a placed or a deferred cut.
    ///
    /// # Panics
    /// Iteration panics if Quarry constructs a row shorter than its recorded length.
    pub fn packed_window_rows(
        &self,
    ) -> Option<impl ExactSizeIterator<Item = impl ExactSizeIterator<Item = u32> + '_> + '_> {
        let cut = &self.built.token_windows()?.cut;
        Some((0..cut.ranges().len()).map(|index| {
            let mut ids = cut.ids_at(index);
            (0..cut.window_len(index))
                .map(move |_| ids.next().expect("the cut holds the row's IDs"))
        }))
    }

    pub(crate) fn window_count(&self) -> Option<usize> {
        if let Some(cut) = self.built.token_windows() {
            return Some(cut.cut.ranges().len());
        }
        match &self.input {
            Payload::Written(Json::Array(windows)) => Some(windows.len()),
            _ => None,
        }
    }

    /// Requests an immutable token head alongside the scalar window probabilities.
    pub(crate) fn keep_window_head(&mut self) {
        self.args.push(Payload::Bool(true));
    }

    /// Whether the host should snapshot the returned token head for a spans reader.
    #[must_use]
    pub fn keeps_window_head(&self) -> bool {
        let index = match self.op {
            "classify_windows" => 2,
            "window_spans" => 5,
            _ => return false,
        };
        matches!(self.args.get(index), Some(Payload::Bool(true)))
    }

    /// Requests the token probabilities and offsets of ordinary classifier chunks.
    pub(crate) fn keep_message_head(&mut self) {
        self.built.message_head = true;
    }

    /// Whether this ordinary classification also supplies token spans.
    #[must_use]
    pub fn keeps_message_head(&self) -> bool {
        self.built.message_head
    }

    /// The token cut and rendering available to a native window spans decoder.
    #[must_use]
    pub fn window_geometry(&self) -> Option<&crate::services::value::WindowCut> {
        self.built.window_geometry.as_deref()
    }

    /// Decoder-only offsets and text are outside the shared classification request.
    pub(crate) fn window_decoder_key(&self) -> Option<WindowDecoderKey> {
        if let Some(cut) = &self.built.window_geometry {
            return Some(WindowDecoderKey::Native(Arc::clone(cut)));
        }
        let context = (self.op == "window_spans")
            .then(|| self.args.get(3..5))
            .flatten()?;
        let mut hasher = KeyHasher::new();
        let mut encoder = Encoder::<false>(&mut hasher);
        for argument in context {
            encoder.payload(argument);
        }
        Some(WindowDecoderKey::Written(hasher.finish()))
    }

    /// Sends the classification behind a window spans read without its decoder arguments.
    pub(crate) fn into_transport_call(
        mut self: Arc<Self>,
        accepts_packed_windows: bool,
    ) -> Arc<Self> {
        if self.op == "window_spans" {
            let classification = Arc::make_mut(&mut self);
            let token_head = classification.keeps_window_head();
            classification.op = "classify_windows";
            classification.args.truncate(2);
            classification.built.window_geometry = None;
            if !accepts_packed_windows && let Some(windows) = classification.built.token_windows() {
                classification.input = Payload::Written(windows.written_ids().clone());
                classification.built = Built::default();
            }
            if token_head {
                classification.keep_window_head();
            }
        }
        self
    }

    /// A binding accounts for each alias separately even when their replies are shared.
    pub(crate) fn logical_key(&self, mut key: CallKey) -> CallKey {
        let mut hasher = KeyHasher::new();
        hasher.update(match self.op {
            BYTE_BOUND_PROBE => b"byte-bound-probe-alias".as_slice(),
            _ => b"binding-alias".as_slice(),
        });
        hasher.update(key.0);
        Encoder::<false>(&mut hasher).text(&self.service);
        key.0[5..].copy_from_slice(&hasher.finish());
        key
    }
}

/// What a request sends of a message beside its role and content text: none for a message
/// with text content and no calls (its key is that of a message without links).
/// The text read from an input item's content fields.
#[must_use]
pub fn item_text(contents: &[TextBytes]) -> TextBytes {
    if let [text] = contents {
        text.clone()
    } else {
        contents
            .iter()
            .map(|text| &**text)
            .collect::<String>()
            .into()
    }
}

/// The structured content of an input item, with a text part for each of several fields.
pub(crate) fn item_wire_content(contents: &[TextBytes]) -> Json {
    if let [text] = contents {
        Json::from(text.clone())
    } else {
        Json::Array(
            contents
                .iter()
                .map(|text| Json::object([("type", "text".into()), ("text", text.clone().into())]))
                .collect(),
        )
    }
}

/// The typed, canonical binary encoding a key hashes: a tag byte per value, lengths as
/// 8-byte big-endian counts, floats by their IEEE bits.
struct Encoder<'h, const OLD: bool>(&'h mut KeyHasher);

impl<const OLD: bool> Encoder<'_, OLD> {
    fn tag(&mut self, tag: u8) {
        self.0.update([tag]);
    }

    fn count(&mut self, count: usize) {
        self.0.update((count as u64).to_be_bytes());
    }

    fn text(&mut self, text: &str) {
        self.count(text.len());
        self.0.update(text.as_bytes());
    }

    fn owned_text(&mut self, text: &TextBytes) {
        self.count(text.len());
        if OLD {
            self.0.update(text.as_bytes());
        } else {
            self.0.update(text.digest());
        }
    }

    fn optional(&mut self, text: Option<&str>) {
        match text {
            Some(text) => {
                self.tag(b'S');
                self.text(text);
            }
            None => self.tag(b'-'),
        }
    }

    fn payload(&mut self, payload: &Payload) {
        self.payload_with_input_shape(payload, false, false);
    }

    fn payload_with_input_shape(
        &mut self,
        payload: &Payload,
        joins_item_fields: bool,
        score_builder: bool,
    ) {
        match payload {
            Payload::Null => self.tag(b'n'),
            Payload::Bool(value) => self.tag(if *value { b't' } else { b'f' }),
            Payload::Int(text) => {
                self.tag(b'i');
                self.text(text);
            }
            Payload::Float(value) => {
                self.tag(b'd');
                self.0.update(value.to_bits().to_be_bytes());
            }
            Payload::Text(text) => {
                self.tag(b's');
                self.owned_text(text);
            }
            Payload::Message {
                role,
                content,
                links,
            } => self.message(role, content, links.as_deref(), score_builder),
            Payload::Tool {
                kind,
                name,
                description,
                parameters,
            } => {
                self.tag(b'T');
                self.text(kind);
                self.text(name);
                if let Some(description) = description {
                    self.tag(b'S');
                    self.owned_text(description);
                } else {
                    self.tag(b'-');
                }
                match parameters {
                    Some(parameters) => {
                        self.tag(b'p');
                        self.json(parameters);
                    }
                    None => self.tag(b'-'),
                }
            }
            Payload::Item { role, contents } if joins_item_fields => {
                self.tag(b'm');
                self.text(role);
                self.owned_text(&item_text(contents));
            }
            Payload::Item { role, contents } => {
                self.tag(b'e');
                self.text(role);
                self.count(contents.len());
                for text in contents {
                    self.owned_text(text);
                }
            }
            Payload::List(items) => {
                self.tag(b'l');
                self.count(items.len());
                for item in items {
                    self.payload_with_input_shape(item, joins_item_fields, score_builder);
                }
            }
            Payload::Json(json) => {
                self.tag(b'J');
                self.json(json);
            }
            Payload::Written(json) => {
                self.tag(b'W');
                self.json(json);
            }
        }
    }

    fn message(
        &mut self,
        role: &str,
        content: &TextBytes,
        links: Option<&ToolLinks>,
        score_builder: bool,
    ) {
        // Built-in score builders see null message content as empty text. A marker that
        // records only null content must therefore send the same key as no link.
        let links = links.filter(|links| {
            !score_builder
                || links.tool_call_id.is_some()
                || !links.calls.is_empty()
                || links.unreadable.is_some()
                || links.builder_unreadable.is_some()
        });
        self.tag(if links.is_some() { b'M' } else { b'm' });
        self.text(role);
        self.owned_text(content);
        if let Some(links) = links {
            self.optional(links.tool_call_id.as_deref());
            self.count(links.calls.len());
            for call in &links.calls {
                // These lengths cannot prefix a string. Existing text IDs keep their keys.
                match &call.id {
                    RawCallId::Absent => self.0.update(u64::MAX.to_be_bytes()),
                    RawCallId::Null => self.0.update((u64::MAX - 1).to_be_bytes()),
                    RawCallId::Text(id) => self.text(id),
                }
                self.text(&call.kind);
                self.text(&call.name);
                self.owned_text(&call.arguments);
            }
            self.tag(if links.null_content && !score_builder {
                b'0'
            } else {
                b'-'
            });
            self.optional(links.unreadable.as_deref());
            if links.unreadable != links.builder_unreadable {
                self.tag(b'!');
                self.optional(links.builder_unreadable.as_deref());
            }
        }
    }

    fn json(&mut self, root: &Json) {
        enum Frame<'a> {
            Array(std::slice::Iter<'a, Json>),
            Object(std::slice::Iter<'a, (crate::services::json::JsonString, Json)>),
        }
        let mut stack: Vec<Frame<'_>> = Vec::new();
        let mut next = Some(root);
        loop {
            let Some(json) = next else {
                let Some(frame) = stack.last_mut() else {
                    return;
                };
                match frame {
                    Frame::Array(items) => {
                        if let Some(item) = items.next() {
                            next = Some(item);
                        } else {
                            stack.pop();
                        }
                    }
                    Frame::Object(entries) => {
                        if let Some((name, value)) = entries.next() {
                            // An invalid key must not alias a literal replacement character.
                            if !OLD && name.lone_surrogate {
                                self.0.update(u64::MAX.to_be_bytes());
                            }
                            self.text(&name.text);
                            next = Some(value);
                        } else {
                            stack.pop();
                        }
                    }
                }
                continue;
            };
            next = None;
            match json {
                Json::Null => self.tag(b'n'),
                Json::Bool(value) => self.tag(if *value { b't' } else { b'f' }),
                Json::Int(Int::Small(value)) => {
                    let mut encoded = [0; INTEGER_BYTES];
                    self.0.update(encode_integer(*value, &mut encoded));
                }
                Json::Int(value) => {
                    self.tag(b'i');
                    self.text(&value.text());
                }
                Json::Float(value) => {
                    self.tag(b'd');
                    self.0.update(value.to_bits().to_be_bytes());
                }
                Json::NonFinite(value) => {
                    self.tag(b'x');
                    self.text(&format!("{value:?}"));
                }
                Json::Unreadable(fault) => {
                    self.tag(b'U');
                    self.text(&fault.kind);
                    self.text(&format!("{:?}", fault.reason));
                }
                Json::String(text) => {
                    self.tag(if !OLD && text.lone_surrogate {
                        b'j'
                    } else {
                        b's'
                    });
                    self.owned_text(&text.text);
                }
                Json::Array(items) => {
                    self.tag(b'a');
                    self.count(items.len());
                    if !items.is_empty() {
                        stack.push(Frame::Array(items.iter()));
                    }
                }
                Json::Object(entries) => {
                    self.tag(b'o');
                    self.count(entries.len());
                    if !entries.is_empty() {
                        stack.push(Frame::Object(entries.iter()));
                    }
                }
            }
        }
    }

    /// Windows hold dense rows of IDs. Hash the same written bytes in blocks so a
    /// long cut does not call the hasher separately for each integer.
    fn window_input(&mut self, payload: &Payload) {
        let Payload::Written(Json::Array(rows)) = payload else {
            self.payload(payload);
            return;
        };
        self.tag(b'W');
        self.tag(b'a');
        self.count(rows.len());
        let mut block = Vec::with_capacity(8192);
        let mut encoded = [0; INTEGER_BYTES];
        for row in rows.iter() {
            let Json::Array(ids) = row else {
                self.json(row);
                continue;
            };
            self.tag(b'a');
            self.count(ids.len());
            for id in ids.iter() {
                if let Json::Int(Int::Small(id)) = id {
                    if block.len() + INTEGER_BYTES > block.capacity() {
                        self.0.update(&block);
                        block.clear();
                    }
                    block.extend_from_slice(encode_integer(*id, &mut encoded));
                } else {
                    self.0.update(&block);
                    block.clear();
                    self.json(id);
                }
            }
            self.0.update(&block);
            block.clear();
        }
    }

    fn native_window_input(&mut self, cut: &CutResult) {
        let CutResult::Placed { memos, .. } = cut else {
            self.native_window_rows(cut);
            return;
        };
        // Match all the bytes before the token rows, then reuse the state after those rows.
        // The routing arguments that follow still belong to this call.
        let prefix = self.0.clone().finish();
        let (kept_prefix, kept_state) = memos.classifier_rows.get_or_init(|| {
            self.native_window_rows(cut);
            (prefix, self.0.clone())
        });
        if *kept_prefix == prefix {
            *self.0 = kept_state.clone();
        } else {
            self.native_window_rows(cut);
        }
    }

    fn native_window_rows(&mut self, cut: &CutResult) {
        self.tag(b'W');
        self.tag(b'a');
        self.count(cut.ranges().len());
        let mut block = Vec::with_capacity(8192);
        let mut encoded = [0; INTEGER_BYTES];
        for index in 0..cut.ranges().len() {
            self.tag(b'a');
            self.count(cut.window_len(index));
            for id in cut.ids_at(index) {
                if block.len() + INTEGER_BYTES > block.capacity() {
                    self.0.update(&block);
                    block.clear();
                }
                block.extend_from_slice(encode_integer(i64::from(id), &mut encoded));
            }
            self.0.update(&block);
            block.clear();
        }
    }
}

/// The compact input names only what the classifier reads. Row lengths preserve order and
/// boundaries even when two cuts produce the same IDs from different source ranges.
struct WindowIdsDigest(KeyHasher);

impl WindowIdsDigest {
    fn new(rows: usize) -> Self {
        let mut hash = KeyHasher::new();
        hash.update((rows as u64).to_be_bytes());
        Self(hash)
    }

    fn row(&mut self, length: usize, ids: impl Iterator<Item = Option<u32>>) -> Option<()> {
        self.0.update((length as u64).to_be_bytes());
        self.0.update_token_ids(ids)
    }

    fn finish(self) -> [u8; 32] {
        self.0.finish()
    }
}

/// The canonical signed integer, with its tag and digit count.
const INTEGER_BYTES: usize = 1 + 8 + 20;

fn encode_integer(value: i64, encoded: &mut [u8; INTEGER_BYTES]) -> &[u8] {
    const HEADER: usize = 9;
    let mut decimal = itoa::Buffer::new();
    let digits = decimal.format(value).as_bytes();
    encoded[0] = b'i';
    encoded[1..HEADER].copy_from_slice(&(digits.len() as u64).to_be_bytes());
    let end = HEADER + digits.len();
    encoded[HEADER..end].copy_from_slice(digits);
    &encoded[..end]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::call::payload;
    use crate::engine::call::sent_values;
    use crate::eval::effects::Effect;
    use crate::eval::effects::Request;
    use crate::services::conversation::Part;
    use crate::services::value::Value;

    fn call(content: &str) -> Call {
        Call {
            service: Arc::from("pi"),
            op: "classify",
            input: Payload::Message {
                role: Arc::from("user"),
                content: content.into(),
                links: None,
            },
            args: Vec::new(),
            built: Built::default(),
        }
    }

    #[test]
    fn a_key_is_the_prefix_and_a_sha256_of_what_is_sent_and_how_it_is_read() {
        let provider = Alias::new(
            "pi",
            Transport::Provider(Arc::new(crate::engine::fake::FakeProvider::new(
                crate::engine::fake::FakeModels::default(),
            ))),
        );
        let key = call("hello").key(&provider);
        assert_eq!(&key.0[..5], b"qrs4/");
        assert_eq!(key.text().len(), 5 + 64);
        assert!(key.text().starts_with("qrs4/"));
        assert_eq!(key, call("hello").key(&provider));
        assert_ne!(key, call("hello!").key(&provider));
        let mut singleton = call("hello");
        singleton.input = Payload::List(vec![singleton.input]);
        assert_ne!(key, singleton.key(&provider));
        let revised = Alias {
            revision: Some("r1".to_owned()),
            ..provider.clone()
        };
        assert_ne!(key, call("hello").key(&revised));
        // The provider key omits the alias but includes its reader settings.
        let mut renamed = call("hello");
        renamed.service = Arc::from("pi_copy");
        assert_eq!(key, renamed.key(&provider));
        let other_head = Alias {
            reader: "classify.output.class_index=0".to_owned(),
            ..provider.clone()
        };
        assert_ne!(key, call("hello").key(&other_head));
        let elsewhere = Alias {
            endpoint: Some("http://127.0.0.1:1/v1".to_owned()),
            ..provider
        };
        assert_ne!(key, call("hello").key(&elsewhere));
    }

    #[test]
    fn packed_and_expanded_window_ids_share_provider_keys() {
        use crate::extension::Cutter;
        use crate::services::value::WindowPayload;
        use crate::tokens::Encoding;
        use crate::tokens::LocalTokenizer;
        use crate::tokens::answered::Answers;
        use crate::tokens::windows::Coverage;
        use crate::tokens::windows::TokenWindowing;
        use crate::tokens::windows::token_windows;

        let text = "éabc";
        let answers = Arc::new(Answers::default());
        answers.answer_encoding(
            Arc::from(text),
            Encoding {
                ids: vec![0, 7, 256, u32::MAX],
                offsets: (0..4).map(|point| (point, point + 1)).collect(),
            },
        );
        let tokenizer = Arc::new(LocalTokenizer::by_calls("pi", answers));
        let cut = token_windows(
            &tokenizer,
            text,
            Coverage::All,
            TokenWindowing {
                cutter: Cutter::Plain,
                size: 3,
                overlap: 1,
                keep_last: None,
                most: None,
            },
        )
        .unwrap();
        let ids =
            |row: &[i64]| Json::Array(row.iter().map(|&id| Json::Int(Int::Small(id))).collect());
        let mut legacy = call("");
        legacy.op = "classify_windows";
        legacy.input = Payload::Written(Json::Array(Arc::from([
            ids(&[0, 7, 256]),
            ids(&[256, i64::from(u32::MAX)]),
        ])));
        legacy.args = vec![
            Payload::Int(Arc::from("4")),
            Payload::Int(Arc::from("4")),
            Payload::Bool(true),
        ];
        let mut packed = legacy.clone();
        packed.input = Payload::Null;
        packed.built = Built::for_windows(Arc::new(WindowPayload::from_token_cut(cut)));

        let provider = Alias::new(
            "pi",
            Transport::Provider(Arc::new(crate::engine::fake::FakeProvider::new(
                crate::engine::fake::FakeModels::default(),
            ))),
        );
        assert_cache_key_baseline(&packed, &provider);
        assert_eq!(packed.key(&provider), legacy.key(&provider));
        assert_eq!(packed.shared_key(&provider), legacy.shared_key(&provider));
        assert_eq!(packed.flight_key(&provider), legacy.flight_key(&provider));

        for call in [&mut legacy, &mut packed] {
            call.op = "window_spans";
            call.args.truncate(2);
            call.args.extend([
                Payload::Float(0.5),
                Payload::Written(Json::Array(Arc::from([
                    ids(&[0, 1, 1, 2, 2, 3]),
                    ids(&[2, 3, 3, 4]),
                ]))),
                Payload::Text(text.into()),
                Payload::Bool(true),
            ]);
        }
        assert_eq!(packed.key(&provider), legacy.key(&provider));
        let packed_geometry = packed
            .window_decoder_key()
            .expect("written decoder geometry");
        assert!(
            legacy
                .window_decoder_key()
                .is_some_and(|geometry| geometry == packed_geometry)
        );
        assert_eq!(packed.flight_key(&provider), legacy.flight_key(&provider));
        assert_eq!(
            Arc::new(packed).into_transport_call(true).key(&provider),
            Arc::new(legacy).into_transport_call(true).key(&provider),
        );
    }

    fn assert_cache_key_baseline(packed: &Call, provider: &Alias) {
        use crate::providers::request::Request;
        use crate::providers::request::Settings;

        let mut score = call("original");
        score.op = "score";
        let request = score
            .built
            .keep_request(
                Arc::new(Request {
                    model: "pi".to_owned(),
                    messages: vec![
                        Json::parse(r#"{"role":"user","content":"rendered prompt"}"#, false)
                            .unwrap(),
                    ],
                    application_messages: None,
                    tools: Vec::new(),
                    text: None,
                    settings: Settings::default(),
                }),
                true,
            )
            .expect("the counted score has a rendered request");
        let rendered = score
            .rendered_score_key(provider, &request.messages)
            .expect("a counted score has a rendered key");
        let keys = [
            packed.key(provider),
            packed.flight_key(provider),
            packed.shared_key(provider),
            rendered,
            score.logical_key(rendered),
        ];
        let bytes: Vec<u8> = keys.iter().flat_map(|key| key.0).collect();
        let baseline = include_bytes!("../engine/fixtures/component/cache-keys.bin");
        assert_eq!(bytes.as_slice(), baseline.as_slice());
    }

    #[test]
    fn digested_payloads_keep_the_old_key_equality_classes() {
        use crate::engine::fake::FakeModels;
        use crate::engine::fake::FakeProvider;

        let provider = Alias::new(
            "pi",
            Transport::Provider(Arc::new(FakeProvider::new(FakeModels::default()))),
        );
        let mut cases = Vec::new();
        for first in ["", "é", "🙂", "ab"] {
            for second in ["", "c", "é", "🙂"] {
                let whole = [first, second].concat();
                let plain = call(&whole);
                let mut parts = plain.clone();
                let Payload::Message { content, .. } = &mut parts.input else {
                    unreachable!()
                };
                *content = TextBytes::joined(whole.clone(), vec![first.len(), whole.len()]);
                assert_eq!(
                    content.digest(),
                    crate::foundation::key_hash::text_digest(&whole)
                );
                let mut linked = parts.clone();
                let Payload::Message { links, .. } = &mut linked.input else {
                    unreachable!()
                };
                *links = Some(Arc::new(ToolLinks {
                    calls: vec![WireCall {
                        id: RawCallId::Text(Arc::from("tool-1")),
                        kind: Arc::from("function"),
                        name: Arc::from("find"),
                        arguments: whole.as_str().into(),
                    }],
                    tool_call_id: None,
                    null_content: false,
                    unreadable: None,
                    builder_unreadable: None,
                    missing_call_id: None,
                }));
                let mut list = parts.clone();
                list.input = Payload::List(vec![list.input]);
                let mut text = plain.clone();
                text.input = Payload::Text(whole.as_str().into());
                let mut written = plain.clone();
                written.input =
                    Payload::Written(Json::String(crate::services::json::JsonString::new(&whole)));
                cases.extend([plain, parts, linked, list, written, text]);
            }
        }
        let keys: Vec<_> = cases
            .iter()
            .map(|call| {
                (
                    call.key_encoded::<true, false>(&provider, None),
                    call.key(&provider),
                )
            })
            .collect();
        for (old, new) in &keys {
            for (other_old, other_new) in &keys {
                assert_eq!(old == other_old, new == other_new);
            }
        }
    }

    #[test]
    fn growing_scan_keys_hash_shared_message_bytes_once() {
        use std::collections::BTreeMap;

        use crate::eval::input::Admission;
        use crate::eval::input::admit;
        use crate::extension::input::Adapted;
        use crate::foundation::key_hash::take_bytes;
        use crate::services::conversation::Limits;
        use crate::services::conversation::Reads;
        use crate::services::json::JsonString;

        let alias = Alias::new(
            "pi",
            Transport::Provider(Arc::new(crate::engine::fake::FakeProvider::new(
                crate::engine::fake::FakeModels::default(),
            ))),
        );
        let reads = Reads {
            chat: true,
            ..Reads::default()
        };
        for count in [43, 85, 127, 169, 211, 253, 283] {
            let messages = (0..count)
                .map(|message| {
                    let content = (0..450).fold(String::new(), |mut content, field| {
                        use std::fmt::Write as _;
                        let _ = write!(content, "event{message:03}:value{field:03}; ");
                        content
                    });
                    Json::Object(Arc::from([
                        (
                            JsonString::new("role"),
                            Json::String(JsonString::new("user")),
                        ),
                        (
                            JsonString::new("content"),
                            Json::String(JsonString {
                                text: content.into(),
                                lone_surrogate: false,
                            }),
                        ),
                    ]))
                })
                .collect();
            let conversation = Json::Object(Arc::from([(
                JsonString::new("messages"),
                Json::Array(messages),
            )]));
            let Admission::Admitted(input) = admit(
                &conversation,
                &reads,
                &BTreeMap::new(),
                &Limits::default(),
                &[],
                &Adapted::default(),
            ) else {
                panic!("the snapshot is admitted");
            };
            let messages = Value::List((0..count).map(Value::Message).collect());
            let requests: Vec<_> = (0..12)
                .map(|alias| {
                    Call::of(
                        &Request {
                            effect: Effect::Model {
                                alias: format!("pi_{alias}"),
                                operation: "compiler_form:model.classify",
                            },
                            arguments: vec![messages.clone()],
                        },
                        &input,
                    )
                    .expect("the messages are sent")
                })
                .collect();

            take_bytes();
            for call in &requests {
                std::hint::black_box(call.key_encoded::<true, false>(&alias, None));
            }
            let before = take_bytes();
            for call in &requests {
                std::hint::black_box(call.key(&alias));
            }
            let after = take_bytes();
            eprintln!("messages={count} old_sha_bytes={before} new_sha_bytes={after}");
            let Part::Present(chat) = &input.chat else {
                panic!("the snapshot has messages");
            };
            let body_bytes: usize = chat
                .messages
                .iter()
                .map(|message| message.content.as_ref().expect("text").text.len())
                .sum();
            assert_eq!(
                after,
                before - (requests.len() - 1) * body_bytes + requests.len() * count * 32,
                "each text is read once and each key receives its 32-byte digest"
            );
        }
    }

    #[test]
    fn the_values_a_model_input_sends_are_its_requests_messages_in_order() {
        // A span's message index names the n-th message its request sent (S-E-9): the n-th of
        // `sent_values`, whatever nulls and nested lists the input holds.
        use std::collections::BTreeMap;
        use std::path::Path;

        use crate::config::Configuration;
        use crate::config::yaml::read_bytes;
        use crate::eval::input::Admission;
        use crate::eval::input::admit;
        use crate::extension::input::Adapted;
        use crate::providers::request::Prepared;
        use crate::providers::request::Request;
        use crate::services::conversation::Limits;
        use crate::services::conversation::Reads;
        use crate::services::value::Text;

        let conversation = Json::parse(
            r#"{"messages": [{"role": "user", "content": "first"}, {"role": "assistant", "content": "second"}]}"#,
            false,
        )
        .expect("JSON");
        let reads = Reads {
            chat: true,
            ..Reads::default()
        };
        let Admission::Admitted(input) = admit(
            &conversation,
            &reads,
            &BTreeMap::new(),
            &Limits::default(),
            &[],
            &Adapted::default(),
        ) else {
            panic!("the conversation is admitted")
        };
        let value = Value::List(Arc::from([
            Value::Message(1),
            Value::Null,
            Value::List(Arc::from([
                Value::Text(Text::built("third")),
                Value::Missing,
                Value::Message(0),
            ])),
        ]));
        let mut sent = Vec::new();
        sent_values(&value, &input, &mut sent).expect("messages");
        let texts: Vec<String> = sent
            .iter()
            .map(|value| match value {
                Value::Message(index) => match &input.chat {
                    Part::Present(chat) => chat.messages[*index]
                        .content
                        .as_ref()
                        .expect("a content")
                        .text
                        .to_string(),
                    _ => panic!("a conversation"),
                },
                Value::Text(text) => text.text.to_string(),
                other => panic!("a message or a text, not {other:?}"),
            })
            .collect();

        let document = read_bytes(b"config_version: 3\nmodels:\n  p: {adapter: fake, model: m}\n")
            .expect("YAML")
            .expect("a document");
        let config =
            Configuration::from_mapping(&document, Path::new("."), false).expect("it loads");
        let model = &config.models["p"];
        let prepared = Prepared::of(model, &model.model).expect("a request");
        for op in ["classify", "spans"] {
            let call = Call {
                service: Arc::from("p"),
                op,
                input: payload(&value, &input).expect("a payload"),
                args: Vec::new(),
                built: Built::default(),
            };
            let request = Request::of(&call, &prepared).expect("a request");
            let contents: Vec<&str> = request
                .messages
                .iter()
                .map(|message| {
                    message
                        .get("content")
                        .and_then(crate::services::json::Json::as_str)
                        .expect("a text")
                })
                .collect();
            assert_eq!(contents, texts, "{op}");
        }
        assert_eq!(texts, ["second", "third", "first"]);
    }
}
