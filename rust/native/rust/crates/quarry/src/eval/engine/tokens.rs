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

//! The model operations the engine computes itself (S-E-38 to S-E-60): `token_windows`,
//! `char_windows` and `split` cut the conversation the engine renders with the alias's own
//! builder, tokenizer and windowing, and `input_tokens` counts locally where the alias's
//! tokenizer is local. Where the alias's counts and encodings are calls (the host's or an
//! application adapter's, or a tokenize endpoint's request counts), the cut runs over what
//! the calls answered so far, asks for the ones it still needs, and runs again once they are
//! answered, so no host does the cutting.

use crate::foundation::failure_type::FailureType;
use std::borrow::Cow;
use std::cell::OnceCell;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::PoisonError;
use std::time::Duration;
use std::time::Instant;

use minijinja::value::Value as Template;
use smallvec::SmallVec;

use super::Run;
use super::chat_of;
use crate::engine::call::payload;
use crate::engine::call::payload_with_links;
use crate::engine::call::sent_values;
use crate::eval::effects::Effect;
use crate::eval::effects::Effects;
use crate::eval::effects::Request;
use crate::eval::effects::ScheduledRead;
use crate::eval::effects::ScopeCursor;
use crate::eval::value::CharWindowSource;
use crate::eval::value::TextBytes;
use crate::extension::Cutter;
use crate::extension::builders::CopiedRun;
use crate::extension::builders::PlacedText;
use crate::extension::builders::TextBuilder;
use crate::foundation::fault::Fault;
use crate::foundation::ir::Cost;
use crate::foundation::ir::INPUT_TOKENS;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::SPLIT;
use crate::foundation::ir::TOKEN_WINDOWS;
use crate::foundation::ir::TRIM;
use crate::foundation::key_hash::KeyHasher;
use crate::foundation::numbers::Int;
use crate::foundation::once::OnceMap;
use crate::foundation::once::Unfilled;
use crate::foundation::process::PerProcess;
use crate::foundation::scheduling::{Level, Wait};
use crate::providers::request::json_of;
use crate::services::call::BYTE_BOUND_PROBE;
use crate::services::call::COUNT_BUILT_REQUEST;
use crate::services::call::Call;
use crate::services::call::CallKey;
use crate::services::call::HOST_TEXT_COUNT_CAP;
use crate::services::call::Payload;
use crate::services::call::item_text;
use crate::services::conversation::Chat;
use crate::services::conversation::Input;
use crate::services::conversation::Part;
use crate::services::json::Json;
use crate::services::stop::StopView;
use crate::services::value::Key;
use crate::services::value::Place;
use crate::services::value::Text;
use crate::services::value::Value;
use crate::services::value::Window;
use crate::services::value::WindowCut;
use crate::services::value::WindowPayload;
use crate::services::value::WindowReadSource;
use crate::template::builders::Builders;
use crate::template::builders::Rendering;
use crate::template::builders::joined_content;
use crate::template::builders::reads_role;
use crate::template::pyjson::json_template;
use crate::template::segments::SegmentKind;
use crate::template::segments::SegmentMap;
use crate::tokens::Encoding;
use crate::tokens::LocalTokenizer;
use crate::tokens::TokenError;
use crate::tokens::alias::AliasTokens;
use crate::tokens::alias::Counter;
use crate::tokens::alias::Sent;
use crate::tokens::answered::Answers;
use crate::tokens::answered::EncodeInput;
use crate::tokens::answered::Needs;
use crate::tokens::answered::PENDING;
use crate::tokens::answered::request_texts;
use crate::tokens::remote::CountSource;
use crate::tokens::split;
use crate::tokens::split::Anchor;
use crate::tokens::split::BorrowedCut;
use crate::tokens::split::CallPieces;
use crate::tokens::split::CutCall;
use crate::tokens::split::CutKeep;
use crate::tokens::split::CutText;
use crate::tokens::split::Measure;
use crate::tokens::split::Projection;
use crate::tokens::split::Read;
use crate::tokens::split::RequestForm;
use crate::tokens::split::SplitMessage;
use crate::tokens::split::SplitMessages;
use crate::tokens::split::SplitSettings;
use crate::tokens::windows;
use crate::tokens::windows::Context;
use crate::tokens::windows::Coverage;
use crate::tokens::windows::TokenWindowing;
use crate::tokens::windows::WindowPayloadKey;
use crate::transform::messages::check_message_count;
use crate::transform::messages::context_key;
use crate::transform::messages::items_of;
use crate::transform::messages::origin_of;
use crate::transform::messages::piece;
use crate::transform::origin::Derived;
use crate::transform::origin::Kind;
use crate::transform::origin::Run as OriginRun;

/// The catalog id for code-point window cuts.
const CHAR_WINDOWS: &str = "compiler_form:model.char_windows";

/// Sentinel [`TokenError::code`] used to carry a [`Fault`] from lazy split message preparation
/// back out of [`split::split_with`] without losing its code or `stop` flag.
const SPLIT_INPUT_FAULT: &str = "split_input_fault";
const BUILD_PENDING: &str = "build_pending";

/// A tokenizer read and the scheduler status of the reply it needs.
enum TokenRead<T> {
    Ready(T),
    Waiting(Wait),
}

impl<T> TokenRead<T> {
    fn try_map<U>(self, read: impl FnOnce(T) -> Result<U, Fault>) -> Result<TokenRead<U>, Fault> {
        match self {
            Self::Ready(value) => read(value).map(TokenRead::Ready),
            Self::Waiting(wait) => Ok(TokenRead::Waiting(wait)),
        }
    }

    /// Record the first blocking read while visiting every independent call in the round.
    fn receive(self, pending: &mut Option<Wait>) -> Option<T> {
        match self {
            Self::Ready(value) => Some(value),
            Self::Waiting(wait) => {
                pending.get_or_insert(wait);
                None
            }
        }
    }
}

/// A tokenizer of one binding: the alias's local one, or one reading the calls it answered.
pub(super) struct BindingTokenizer {
    tokenizer: Arc<LocalTokenizer>,
    answers: Option<Arc<Answers>>,
}

type RenderingKey = (String, RenderInput, Key);
type SpanTailKey = (String, usize, Key);
type SpanTails = OnceMap<SpanTailKey, Option<Arc<super::spans::SpanRendering>>>;
type WindowPlacements = HashMap<(usize, usize), PlacementAttempt>;

/// The renderings a scan's cuts and spans read, by the builder, reader and input.
#[derive(Default)]
pub(in crate::eval) struct Renderings {
    inputs: OnceMap<RenderingKey, Option<Arc<Rendered>>>,
    span_tails: OnceLock<SpanTails>,
    /// The same renderings by the identity of the text each token cut holds.
    by_text: Mutex<HashMap<usize, Arc<Rendered>>>,
    // The payload holds the encoding Arc, so the key's encoding address stays live.
    window_payloads: OnceMap<WindowPayloadKey, Arc<WindowPayload>>,
    window_placements: OnceLock<Mutex<WindowPlacements>>,
}

#[derive(Clone, Copy)]
enum PlacementAttempt {
    Pending,
    Failed(&'static str),
}

impl Renderings {
    fn window_payload(&self, cut: &windows::CutResult) -> Arc<WindowPayload> {
        self.window_payloads
            .get_or_init(&cut.payload_key(), None, || {
                Arc::new(WindowPayload::new(cut.clone()))
            })
            .expect("a window payload initializes without a deadline")
    }

    pub(super) fn release(&self) {
        self.inputs.clear();
        if let Some(tails) = self.span_tails.get() {
            tails.clear();
        }
        self.by_text
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        self.window_payloads.clear();
    }

    pub(super) fn placement_failures(&self) -> BTreeMap<&'static str, usize> {
        let mut counts = BTreeMap::new();
        let Some(attempts) = self.window_placements.get() else {
            return counts;
        };
        for attempt in attempts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
        {
            let reason = match attempt {
                // A completed scan leaves placement pending only when its evidence pass stops.
                PlacementAttempt::Pending => "timeout",
                PlacementAttempt::Failed(reason) => reason,
            };
            *counts.entry(reason).or_insert(0) += 1;
        }
        counts
    }
}

/// The chunks a scan's splits cut and the parts its trims fitted to their call's room, by the
/// address of their messages, which each entry holds so the address is not reused: what is
/// known of their size as their alias sends them (S-E-24).
pub(in crate::eval) type Fitted = HashMap<usize, (Arc<[Value]>, Fit)>;

pub(super) type PendingTrims = HashMap<(Key, Key), HashMap<Vec<split::Piece>, Value>>;

/// What a chunk or part is known to fit.
#[derive(Clone)]
pub(in crate::eval) enum Fit {
    /// A split's chunk: the alias that measured it, the form it measured it in, and the size
    /// it fitted it to (S-E-44).
    Measured(Arc<str>, Sent, usize),
    /// The part and evidence of a trim. With `counted`, the complete call was measured.
    Trimmed(Arc<str>, &'static str, bool, Option<TrimMeasure>),
}

/// The measurements of a trim that can be reported without reading discarded messages.
#[derive(Clone, Copy)]
pub(in crate::eval) struct TrimMeasure {
    pub limit: usize,
    pub messages_dropped: usize,
    pub chars_dropped: usize,
}

/// The key of `messages` in [`Fitted`].
fn fitted_key(messages: &Arc<[Value]>) -> usize {
    Arc::as_ptr(messages).cast::<()>() as usize
}

/// A cut's rendering and where its coverage starts (S-E-55, S-E-57), and what places its
/// text in the conversation: the messages rendered, each read from its owner, and the map of
/// the rendering, read into an origin only when a window's place is read (S-G-37).
pub(in crate::eval) struct Rendered {
    pub(super) text: TextBytes,
    cut_chars: Option<usize>,
    read_source: OnceLock<Arc<WindowReadSource>>,
    covers: Covers,
    owners: Vec<Value>,
    placement: Placement,
    origin: std::sync::OnceLock<Arc<Derived>>,
    spans: Mutex<HashMap<Option<usize>, Arc<super::spans::SpanRendering>>>,
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum RenderInput {
    Cut(Cutter),
    /// A built-in span builder reads plain roles and texts, including texts and items
    /// supplied directly by the rule.
    Spans,
}

enum Placement {
    Template(SegmentMap),
    Host(Vec<CopiedRun>),
}

impl Rendered {
    /// Where the cut's coverage starts.
    fn coverage(&self) -> Coverage<'_> {
        match &self.covers {
            Covers::All => Coverage::All,
            Covers::Prefix(end) => Coverage::LastMessage(Context::Prefix(*end)),
            Covers::Context(context) => Coverage::LastMessage(Context::Text(context)),
            Covers::Turn(start) => Coverage::LastTurn(*start),
        }
    }

    fn role_prefix_input<'a>(
        &'a self,
        tokens: &'a AliasTokens,
    ) -> Result<windows::RolePrefixInput<'a>, Fault> {
        let Placement::Template(map) = &self.placement else {
            return Err(Fault::error(
                FailureType::Configuration,
                "windows role_prefix needs message starts",
            ));
        };
        Ok(windows::RolePrefixInput {
            map,
            header_identity: tokens.window_tokenizer_identity(false),
            header_scope: tokens.windowing.as_ref().filter(|_| {
                tokens.counts_by_call() && matches!(tokens.source, Some(CountSource::Host))
            }),
        })
    }
}

fn constructed_owner(owner: &Value) -> bool {
    match owner {
        Value::Built(built) => built.constructed,
        Value::Text(text) => matches!(text.place, Place::Built | Place::Slice(_)),
        _ => false,
    }
}

/// Where the windows of a cut sit (S-G-37): the origin in the conversation of the rendering
/// they were cut from, each window's code points of it and, for a cut that encoded the whole
/// rendering, its token range, and the tokens the keep-last bound dropped.
pub(in crate::eval) struct CutPlaces {
    /// Where the rendering's text came from.
    pub origin: Option<Arc<Derived>>,
    /// Whether the rendering includes input the rule built outside the transcript.
    pub constructed: bool,
    /// Each window's code points of the rendering.
    pub chars: Vec<(usize, usize)>,
    /// Index of the first window with positions.
    pub first: usize,
    /// Each window's token range, when the cut encoded the whole rendering.
    pub tokens: Option<Vec<(usize, usize)>>,
    /// The leading tokens no window covers (S-E-60), when the whole rendering was encoded.
    pub dropped: Option<usize>,
}

/// Where a cut's coverage starts, as [`Coverage`] reads it.
enum Covers {
    All,
    /// The context is the rendering's first bytes, this many.
    Prefix(usize),
    /// The context rendered on its own.
    Context(String),
    /// The byte the last turn starts at.
    Turn(usize),
}

/// A split's input as its chunks are made of it: each message is validated, decoded (when
/// derived), and rendered to its wire form lazily the first time the cutter reaches it
/// (S-E-51). Each output piece is either the whole message or the code points of its text a
/// cut keeps (S-E-45).
struct Sources<'s> {
    alias: &'s str,
    input: &'s Input,
    chat: Option<&'s Chat>,
    watch: StopView,
    builder_interrupt: Option<&'s (dyn Fn() -> bool + Sync)>,
    items: &'s [Value],
    read: Vec<OnceCell<Read1>>,
    wire: Wire<'s>,
    cuts_calls: bool,
    cut_text_parts: bool,
    fault: RefCell<Option<Fault>>,
    rendered_scope: Option<crate::tokens::answered::RenderedScope>,
}

enum Wire<'s> {
    None,
    Text(&'s str),
    Message { positions: bool },
    Hosted { score: bool },
}

impl<'s> Sources<'s> {
    fn new(
        alias: &'s str,
        input: &'s Input,
        watch: StopView,
        items: &'s [Value],
        wire: Wire<'s>,
        cuts_calls: bool,
        cut_text_parts: bool,
    ) -> Self {
        Self {
            alias,
            input,
            chat: chat_of(input).ok(),
            watch,
            builder_interrupt: None,
            items,
            read: (0..items.len()).map(|_| OnceCell::new()).collect(),
            wire,
            cuts_calls,
            cut_text_parts,
            fault: RefCell::new(None),
            rendered_scope: None,
        }
    }

    fn clear_fault(&self) {
        *self.fault.borrow_mut() = None;
    }

    fn take_fault(&self) -> Option<Fault> {
        self.fault.borrow_mut().take()
    }

    fn token_fault(&self, fault: Fault) -> TokenError {
        *self.fault.borrow_mut() = Some(fault);
        TokenError::new(SPLIT_INPUT_FAULT, "")
    }

    /// Reads and caches message `index` on demand: validates sendability, materializes a
    /// derived message's content only when reached, and builds its wire template only when the
    /// measure reads wire values.
    fn read(&self, index: usize) -> Result<&Read1, Fault> {
        if let Some(found) = self.read[index].get() {
            return Ok(found);
        }
        let item = &self.items[index];
        if let Some(role) = self.omitted_role(item) {
            let text = TextBytes::from("");
            let wire = self.message_wire(item, role, &text)?;
            return Ok(self.read[index].get_or_init(|| Read1 {
                role: Arc::clone(role),
                text,
                cuttable: false,
                wire,
                cut: OnceCell::new(),
                borrowed: OnceCell::new(),
                omitted: true,
            }));
        }
        let built_parts_fit = |parts: Option<&[crate::transform::messages::Part]>| {
            parts.is_none_or(|parts| {
                matches!(self.wire, Wire::None)
                    || self.cut_text_parts && parts.iter().all(|part| part.text().is_some())
            })
        };
        let check_media = !matches!(self.wire, Wire::Hosted { score: true });
        let (role, text, parts_fit) = match item {
            Value::Message(msg_index) => {
                let chat = self
                    .chat
                    .ok_or_else(|| Fault::invalid_input("the conversation is unreadable"))?;
                let message = &chat.messages[*msg_index];
                if let Some(reason) = &message.unreadable {
                    return Err(Fault::invalid_input(&**reason));
                }
                let content = message
                    .content
                    .as_ref()
                    .map_err(|reason| Fault::invalid_input(&**reason))?;
                if let Some(reason) = message.media.as_ref().filter(|_| check_media) {
                    return Err(Fault::invalid_input(&**reason));
                }
                let role = message
                    .role
                    .as_ref()
                    .map_err(|reason| Fault::invalid_input(&**reason))?;
                (
                    Arc::clone(role),
                    content.text.clone(),
                    message.parts.as_deref().is_none_or(|parts| {
                        matches!(self.wire, Wire::None)
                            || self.cut_text_parts && parts.iter().all(|part| {
                                matches!(part.get("type"), Some(Json::String(kind)) if &*kind.text == "text")
                            })
                    }),
                )
            }
            Value::Built(built) => {
                let media = built.media.as_ref().filter(|_| check_media);
                if let Some(reason) = built.unreadable.as_ref().or(media) {
                    return Err(Fault::invalid_input(&**reason));
                }
                if !built.is_made()
                    && let Some(stop) = self.watch.stopped()
                {
                    return Err(stop);
                }
                let written = built.content(self.chat)?;
                let role = built
                    .role
                    .as_ref()
                    .map_err(|reason| Fault::invalid_input(&**reason))?;
                (
                    Arc::clone(role),
                    written.text.text.clone(),
                    built_parts_fit(written.parts.as_deref()),
                )
            }
            other => {
                let written = crate::transform::messages::content_of(self.chat, other)?;
                (
                    Arc::from(""),
                    written.text.text.clone(),
                    built_parts_fit(written.parts.as_deref()),
                )
            }
        };
        let wire = self.message_wire(item, &role, &text)?;
        Ok(self.read[index].get_or_init(|| Read1 {
            role,
            cuttable: parts_fit && (!text.is_empty() || self.cuts_calls),
            text,
            wire,
            cut: OnceCell::new(),
            borrowed: OnceCell::new(),
            omitted: false,
        }))
    }

    fn omitted_role<'a>(&'a self, item: &'a Value) -> Option<&'a Arc<str>> {
        let Wire::Text(builder) = self.wire else {
            return None;
        };
        omitted_builder_role(item, self.input, self.chat, builder)
    }

    fn message_wire(
        &self,
        item: &Value,
        role: &Arc<str>,
        text: &TextBytes,
    ) -> Result<Template, Fault> {
        Ok(match self.wire {
            Wire::Message { positions } => {
                let mut sent = Vec::with_capacity(1);
                crate::providers::request::messages_template(
                    item, self.input, true, false, &mut sent,
                )?;
                let Ok([wire]) = <[Template; 1]>::try_from(sent) else {
                    return Err(Fault::invalid_input("a split's message is not one message"));
                };
                if positions {
                    crate::providers::request::positioned(&wire, item)?
                } else {
                    wire
                }
            }
            Wire::Text(_) => Template::from_pairs([
                ("role", Template::from(role)),
                // The same message can be reached in several suspended fit rounds.
                ("content", Template::from(text.as_arc())),
            ]),
            Wire::None | Wire::Hosted { .. } => Template::UNDEFINED,
        })
    }

    /// The messages of `pieces`, each `(message, start, end)` of the code points the split
    /// cut it by: the message for a piece that holds them all, else the piece of its text the
    /// range reaches, including any call ranges the measure sent as text.
    fn values(&self, pieces: &[split::Piece], max_messages: Option<u64>) -> Result<Value, Fault> {
        let may_omit = matches!(self.wire, Wire::Text(_));
        if !may_omit {
            check_message_count(max_messages, pieces.len())?;
        }
        let capacity = max_messages
            .and_then(|limit| usize::try_from(limit).ok())
            .map_or(pieces.len(), |limit| pieces.len().min(limit));
        let mut values = Vec::with_capacity(capacity);
        for &split::Piece {
            message,
            start,
            end,
            projected,
        } in pieces
        {
            let item = &self.items[message];
            if may_omit {
                if self.read(message)?.omitted {
                    continue;
                }
                check_message_count(max_messages, values.len().saturating_add(1))?;
            }
            if !projected {
                values.push(item.clone());
                continue;
            }
            let read = self.read(message)?;
            let selection = self.selection(message, read, start..end);
            let (range, selected) = selection.content(&read.text);
            let tail = end == selection.len();
            let calls = self.cuts_calls.then(|| self.cut_calls(message, selection));
            let built = piece(self.chat, item, range, Arc::from(selected), tail, calls)?;
            values.push(Value::Built(Arc::new(built)));
        }
        Ok(Value::List(values.into()))
    }

    /// Count the pieces that will become messages, excluding roles the renderer omits.
    fn message_count(
        &self,
        mut indexes: impl ExactSizeIterator<Item = usize>,
    ) -> Result<usize, Fault> {
        if !matches!(self.wire, Wire::Text(_)) {
            return Ok(indexes.len());
        }
        indexes.try_fold(0, |count, index| {
            Ok(count + usize::from(!self.read(index)?.omitted))
        })
    }

    fn check_chunks(
        &self,
        context: &[usize],
        chunks: &[Vec<split::Piece>],
        limit: u64,
    ) -> Result<(), Fault> {
        if chunks.is_empty() {
            return Ok(());
        }
        let context_count = self.message_count(context.iter().copied())?;
        for chunk in chunks {
            let count = self.message_count(chunk.iter().map(|piece| piece.message))?;
            check_message_count(Some(limit), context_count.saturating_add(count))?;
        }
        Ok(())
    }

    fn selection<'r>(
        &'r self,
        message: usize,
        read: &'r Read1,
        range: std::ops::Range<usize>,
    ) -> CallPieces<'r> {
        let projection = if let Some(cut) = read.cut.get() {
            let (text, points) = cut.indexed(&read.text);
            Projection::Indexed(text, points)
        } else {
            Projection::Borrowed(read.borrowed.get_or_init(|| {
                Box::new(BorrowedCut::new(
                    &read.text,
                    self.cuts_calls
                        .then(|| self.arguments(message))
                        .into_iter()
                        .flatten()
                        .map(|(_, _, raw, _)| raw.as_ref()),
                ))
            }))
        };
        CallPieces::new(&read.text, range, projection)
    }

    fn arguments(
        &self,
        message: usize,
    ) -> impl Iterator<Item = (usize, usize, &TextBytes, Option<&Arc<CutCall>>)> {
        let item = &self.items[message];
        let (calls, cut) = match (item, self.chat) {
            (Value::Message(index), Some(chat)) => (chat.messages[*index].calls.clone(), None),
            (Value::Built(built), _) if built.cut_calls.is_some() => {
                (0..0, built.cut_calls.as_deref())
            }
            (Value::Built(built), _) => (built.calls.clone(), None),
            _ => (0..0, None),
        };
        let raw = cut
            .into_iter()
            .flatten()
            .map(|call| (call.call, call.start, &call.raw, Some(call)));
        raw.chain(calls.filter_map(move |index| {
            let call = &self.chat?.calls[index];
            Some((index, 0, &call.raw_arguments.as_ref().ok()?.text, None))
        }))
    }

    fn cut_calls(&self, message: usize, mut selection: CallPieces<'_>) -> Arc<[Arc<CutCall>]> {
        self.arguments(message)
            .filter_map(|(call, source, raw, existing)| {
                let part = selection.take(raw)?;
                if part.whole
                    && let Some(existing) = existing
                {
                    return Some(Arc::clone(existing));
                }
                Some(Arc::new(CutCall {
                    call,
                    start: source + part.range.start,
                    end: source + part.range.end,
                    raw: if part.whole {
                        raw.clone()
                    } else {
                        part.raw.into()
                    },
                    locations: std::sync::OnceLock::new(),
                }))
            })
            .collect()
    }

    fn trimmed(&self, part: &[split::Piece], limit: usize) -> Result<TrimMeasure, Fault> {
        let mut chars_dropped = 0;
        for piece in part {
            if piece.projected {
                let read = self.read(piece.message)?;
                let length = self
                    .selection(piece.message, read, piece.start..piece.end)
                    .len();
                let dropped_calls = if !self.cuts_calls
                    && matches!(self.wire, Wire::Message { .. } | Wire::Hosted { .. })
                    && piece.end < length
                {
                    self.arguments(piece.message)
                        .map(|(_, _, raw, _)| raw.chars().count())
                        .sum()
                } else {
                    0
                };
                chars_dropped += (length + dropped_calls).saturating_sub(piece.end - piece.start);
            }
        }
        Ok(TrimMeasure {
            limit,
            messages_dropped: self.items.len().saturating_sub(part.len()),
            chars_dropped,
        })
    }
}

fn omitted_builder_role<'a>(
    item: &'a Value,
    input: &'a Input,
    chat: Option<&'a Chat>,
    builder: &str,
) -> Option<&'a Arc<str>> {
    let role = match item {
        Value::Message(index) => chat?.messages[*index].role.as_ref().ok()?,
        Value::Built(built) => built.role.as_ref().ok()?,
        Value::Item(section, _) => match input.sections.get(&**section)? {
            Part::Present(data) => &data.role,
            _ => return None,
        },
        _ => return None,
    };
    (!crate::template::builders::reads_role(builder, role)).then_some(role)
}

impl SplitMessages for Sources<'_> {
    fn text_owner(&self, index: usize) -> Option<&TextBytes> {
        self.read[index].get().map(|read| &read.text)
    }

    fn len(&self) -> usize {
        self.items.len()
    }

    fn message(&self, index: usize) -> Result<SplitMessage<'_>, TokenError> {
        match self.read(index) {
            Ok(read) => Ok(SplitMessage {
                role: &read.role,
                text: &read.text,
                cuttable: read.cuttable,
                wire: read.wire.clone(),
            }),
            Err(fault) => Err(self.token_fault(fault)),
        }
    }

    fn cut_text(&self, index: usize, cuts_calls: bool) -> Option<&OnceCell<CutText>> {
        self.read[index]
            .get()
            .filter(|_| cuts_calls == self.cuts_calls)
            .map(|read| &read.cut)
    }

    fn render_registered(
        &self,
        builder: &Arc<dyn TextBuilder>,
        messages: &[Template],
        spans: bool,
    ) -> Result<String, TokenError> {
        let rendering = if spans {
            host_placement(
                self.alias,
                &self.watch,
                self.builder_interrupt,
                builder,
                messages,
            )
            .map(|rendered| rendered.text)
        } else {
            host_render(
                self.alias,
                &self.watch,
                self.builder_interrupt,
                builder,
                messages,
                |builder, wire| builder.render(wire),
            )
        };
        rendering.map_err(|fault| self.token_fault(fault))
    }
}

/// One message of a split's input as the engine reads it.
struct Read1 {
    role: Arc<str>,
    text: TextBytes,
    cuttable: bool,
    wire: Template,
    cut: OnceCell<CutText>,
    borrowed: OnceCell<Box<BorrowedCut>>,
    omitted: bool,
}

fn fault(alias: &str, error: &TokenError) -> Fault {
    if let Some(fault) = &error.tier_fault {
        return (**fault).clone();
    }
    if error.code == BUILD_PENDING {
        return Fault::error(
            FailureType::registered(BUILD_PENDING),
            "waiting for the request builder",
        );
    }
    if error.whole {
        return Fault::error(FailureType::registered(error.code), error.message.clone());
    }
    Fault::error(
        FailureType::registered(error.code),
        format!("Inference model '{alias}' {}", error.message),
    )
}

/// A builder's refusal as the failure its prefix names (S-E-30).
fn refusal(alias: &str, error: &str) -> Fault {
    let (code, rest) = match error.split_once(": ") {
        Some(("configuration", rest)) => ("configuration", rest),
        Some(("invalid_input", rest)) => ("invalid_input", rest),
        _ => ("invalid_input", error),
    };
    Fault::error(
        FailureType::registered(code),
        format!("Inference model '{alias}' {rest}"),
    )
}

/// The text builder `builder` renders over `messages` for `alias`, with its segment map.
pub(super) fn render(
    alias: &str,
    builder: &str,
    messages: &[Template],
) -> Result<(String, SegmentMap), Fault> {
    let context = Template::from_pairs([("messages", Template::from(messages.to_vec()))]);
    match Builders::shared().render(builder, context) {
        Ok(Rendering::Text(text, map)) => Ok((text, map)),
        Ok(Rendering::Messages(_)) => Err(Fault::error(
            FailureType::Configuration,
            format!(
                "Inference model '{alias}' input builder '{builder}' renders messages, not a text"
            ),
        )),
        Err(error) => Err(refusal(alias, &error)),
    }
}

/// Runs a registered builder with the wire input its ordinary classification sees.
fn host_render<T: Send + 'static>(
    alias: &str,
    watch: &StopView,
    check_interrupt: Option<&(dyn Fn() -> bool + Sync)>,
    builder: &Arc<dyn TextBuilder>,
    messages: &[Template],
    render: impl FnOnce(&dyn TextBuilder, &str) -> Result<T, crate::providers::error::ProviderError>
    + Send
    + 'static,
) -> Result<T, Fault> {
    if let Some(stop) = watch.stopped() {
        return Err(stop);
    }
    let fault = |error: crate::providers::error::ProviderError| {
        Fault::error(FailureType::registered(error.code), error.message(alias))
    };
    let wire: Vec<_> = messages
        .iter()
        .map(json_of)
        .collect::<Result<_, _>>()
        .map_err(fault)?;
    let builder = Arc::clone(builder);
    let wire = crate::services::json::Json::from(wire);
    let alias = alias.to_owned();
    crate::engine::binding_builder(watch, check_interrupt, move || {
        render(builder.as_ref(), &wire.to_string()).map_err(|error| {
            Fault::error(FailureType::registered(error.code), error.message(&alias))
        })
    })
}

fn host_placement(
    alias: &str,
    watch: &StopView,
    check_interrupt: Option<&(dyn Fn() -> bool + Sync)>,
    builder: &Arc<dyn TextBuilder>,
    messages: &[Template],
) -> Result<PlacedText, Fault> {
    let rendered = host_render(
        alias,
        watch,
        check_interrupt,
        builder,
        messages,
        |builder, wire| builder.placed(wire),
    )?;
    let mut previous = 0;
    let length = if rendered.runs.is_empty() {
        0
    } else {
        rendered.text.chars().count()
    };
    if rendered.last.is_some_and(|last| last >= messages.len())
        || rendered.runs.iter().any(|run| {
            let valid = previous <= run.start
                && run.start < run.end
                && run.end <= length
                && run.message < messages.len();
            previous = run.end;
            !valid
        })
    {
        return Err(invalid_rendering(alias));
    }
    Ok(rendered)
}

pub(super) fn invalid_rendering(alias: &str) -> Fault {
    Fault::error(
        FailureType::Configuration,
        format!(
            "Inference model '{alias}' has a classify input builder that returned invalid rendering ranges"
        ),
    )
}

/// The form `alias`'s `operation` sends its messages in, as a split measures them (S-E-44): a
/// score as the alias's score builder sends them, a completion's request, or the messages as
/// a request; `None` for a classification or spans read whose input builder renders them.
fn sent_form(tokens: &AliasTokens, operation: &str) -> Option<Sent> {
    match operation {
        "score" => Some(tokens.sent.clone()),
        "complete" => Some(Sent::Request(RequestForm::Completion)),
        "classify" if tokens.classify_builder.is_some() => None,
        "spans" if tokens.spans_builder.is_some() => None,
        _ => Some(Sent::Request(RequestForm::Wire)),
    }
}

/// An operation's short name: `score` for `compiler_form:model.score`.
fn short_operation(operation: &str) -> &'static str {
    match operation
        .strip_prefix("compiler_form:model.")
        .unwrap_or(operation)
    {
        "score" => "score",
        "classify" => "classify",
        "spans" => "spans",
        "complete" => "complete",
        _ => "",
    }
}

/// A fault of the engine's own as the token error a cut's count fails with.
fn token_error(fault: &Fault) -> TokenError {
    let code = match fault.failure_type.as_str() {
        "invalid_input" => "invalid_input",
        "unsupported" => "unsupported",
        "configuration" => "configuration",
        "rule_timeout" => "rule_timeout",
        "cancelled" => "cancelled",
        "token_count_unavailable" => "token_count_unavailable",
        _ => "internal",
    };
    TokenError {
        tier_fault: Some(Box::new(fault.clone())),
        ..TokenError::whole(code, fault.message.to_string())
    }
}

/// Who counts what a call sends: the alias's local tokenizer, with its request margins; the
/// host's, each count a call (S-E-38); or a tokenize endpoint, request counts only.
enum Counting {
    Local(Arc<LocalTokenizer>, crate::tokens::Margins),
    Calls(Arc<LocalTokenizer>, CountSource, Arc<Answers>),
    Remote(CountSource, Arc<Answers>),
}

/// What counts a call's input as `<op>.input.max_input_tokens` counts it (S-E-24, Quarry's
/// `_input_tokens`): a score's prompt as its builder builds it beside the call's policy and
/// tools, each of a two-text prompt's texts counted alone; the text an input builder renders,
/// any other input as a
/// request of its messages and tools.
struct Sending<'s> {
    effects: &'s dyn Effects,
    scopes: SmallVec<[ScopeCursor; 4]>,
    alias: Arc<str>,
    operation: &'static str,
    request: Arc<crate::providers::request::Prepared>,
    /// A spans call's input builder.
    spans: Option<String>,
    counting: Counting,
    admit: bool,
    /// The call's arguments after its input, as it sends them.
    rest: Vec<crate::services::call::Payload>,
}

impl Sending<'_> {
    /// Measures a registered builder's candidate through the same scan request as dispatch.
    fn hosted_candidate(
        &self,
        value: Value,
        rest: &[Value],
        input: &Input,
        cap: usize,
    ) -> Result<usize, TokenError> {
        let request = Request {
            effect: Effect::Model {
                alias: self.alias.to_string(),
                operation: if self.operation == "score" {
                    "compiler_form:model.score"
                } else {
                    "compiler_form:model.classify"
                },
            },
            arguments: std::iter::once(value).chain(rest.iter().cloned()).collect(),
        };
        let (key, call) = self
            .effects
            .call(&request, input, self.admit, &self.scopes)
            .ok_or_else(|| TokenError::new("internal", "no host builder executor"))?
            .map_err(|fault| token_error(&fault))?;
        self.count(&call, Some(key), cap)
    }

    fn count(&self, call: &Call, key: Option<CallKey>, limit: usize) -> Result<usize, TokenError> {
        let cap = if self.request.hosts(self.operation)
            && matches!(self.counting, Counting::Calls(_, CountSource::Host, _))
        {
            limit
        } else {
            usize::MAX
        };
        call.built.counted_up_to(cap, || self.call(call, key, cap))
    }

    fn fits(&self, call: &Call, key: Option<CallKey>, limit: usize) -> Result<bool, TokenError> {
        Ok(self.fits_bytes(call, key, limit)? || self.count(call, key, limit)? <= limit)
    }

    /// A host score measured as separate texts fits when the tokenizer's byte bound
    /// covers the full rendered prompt. The bound is never recorded as an exact count.
    fn fits_bytes(
        &self,
        call: &Call,
        key: Option<CallKey>,
        limit: usize,
    ) -> Result<bool, TokenError> {
        let Counting::Calls(_, CountSource::Host, answers) = &self.counting else {
            return Ok(false);
        };
        if self.operation != "score"
            || !answers.byte_bound_enabled()
            || !self.request.prompt_is_texts()
        {
            return Ok(false);
        }
        let request = self.built_request(call, key)?;
        let remaining = request
            .messages
            .iter()
            .try_fold(limit, |remaining, message| {
                remaining.checked_sub(message.get("content")?.as_str()?.len())
            });
        if remaining.is_some() {
            return answers.byte_bound();
        }
        Ok(false)
    }

    /// The count of a trim candidate as sent, or the empty-message probe for its framing.
    fn trim_candidate(
        &self,
        sources: &Sources<'_>,
        part: Option<&[split::Piece]>,
    ) -> Result<usize, TokenError> {
        let value = match part {
            Some(part) => sources
                .values(part, None)
                .map_err(|fault| token_error(&fault))?,
            None => Value::List(Arc::from([Value::Built(Arc::new(
                crate::transform::messages::message("user", Text::built("")),
            ))])),
        };
        self.messages(&value, sources.input)
    }

    /// The tokens the call sends for the messages of `value`, of the scan's `input`.
    fn messages(
        &self,
        value: &Value,
        input: &crate::services::conversation::Input,
    ) -> Result<usize, TokenError> {
        let call = crate::services::call::Call {
            service: Arc::clone(&self.alias),
            op: self.operation,
            input: payload(value, input).map_err(|f| token_error(&f))?,
            args: self.rest.clone(),
            built: if self.request.sends_message_parts(self.operation) {
                crate::providers::request::Built::for_input(
                    value,
                    input,
                    self.operation == "classify" && self.request.hosts(self.operation),
                )
                .map_err(|f| token_error(&f))?
            } else {
                crate::providers::request::Built::default()
            },
        };
        self.call(&call, None, usize::MAX)
    }

    /// The tokens `call` sends: a spans call's rendered text, or the request it sends, built
    /// once for the call and every attempt of it ([`Request::built`](
    /// crate::providers::request::Request::built)).
    fn call(&self, call: &Call, key: Option<CallKey>, cap: usize) -> Result<usize, TokenError> {
        if let (Some(_), crate::services::call::Payload::Text(text)) = (&self.spans, &call.input) {
            return self.text(text);
        }
        if let Some(builder) = &self.spans {
            let mut messages = Vec::new();
            call.input
                .messages_template(false, &mut messages)
                .map_err(|f| token_error(&f))?;
            let (text, _) = render(&self.alias, builder, &messages).map_err(|f| token_error(&f))?;
            return self.text(&text);
        }
        let request = self.built_request(call, key)?;
        if let Some(text) = &request.text {
            return self.text(text);
        }
        if self.operation == "score" && self.request.prompt_is_texts() {
            let texts: Option<Vec<&str>> = request
                .messages
                .iter()
                .map(|message| {
                    message
                        .get("content")
                        .and_then(crate::services::json::Json::as_str)
                })
                .collect();
            if let Some(texts) = texts {
                return texts.into_iter().try_fold(0usize, |sum, text| {
                    sum.checked_add(self.text(text)?)
                        .ok_or_else(|| TokenError::invalid_input("a count past usize"))
                });
            }
        }
        let templates = |values: &[crate::services::json::Json]| {
            values
                .iter()
                .map(json_template)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|fault| token_error(&fault))
        };
        let messages = templates(&request.messages)?;
        let tools = templates(&request.tools)?;
        match &self.counting {
            Counting::Local(tokenizer, margins) => {
                tokenizer.request_count(&messages, &tools, *margins)
            }
            Counting::Remote(CountSource::Remote { .. }, answers)
                if self.request.hosts(self.operation) =>
            {
                answers.count_built_messages(&messages, &tools)
            }
            Counting::Calls(_, source, answers) | Counting::Remote(source, answers) => {
                crate::tokens::remote::remote_request_count_up_to(
                    source,
                    answers.as_ref(),
                    &messages,
                    &tools,
                    &[],
                    cap,
                )
            }
        }
    }

    fn built_request(
        &self,
        call: &Call,
        key: Option<CallKey>,
    ) -> Result<Arc<crate::providers::request::Request>, TokenError> {
        if let Some(ready) = call.built.request() {
            ready
        } else if self.request.hosts(self.operation) {
            let request = self
                .effects
                .build(call, key, &self.request, self.admit, &self.scopes)
                .map_err(|fault| token_error(&fault))?
                .ok_or_else(|| TokenError::new(BUILD_PENDING, "waiting for the request builder"))?;
            call.built.keep_request(request, self.operation == "score")
        } else {
            crate::providers::request::Request::built(call, &self.request)
        }
        .map_err(|error| {
            TokenError::new(
                error.code,
                error.cause.unwrap_or_else(|| error.code.to_owned()),
            )
        })
    }

    /// The tokens of one text the call sends; an empty text sends nothing.
    fn text(&self, text: &str) -> Result<usize, TokenError> {
        if text.is_empty() {
            return Ok(0);
        }
        match &self.counting {
            Counting::Local(tokenizer, _) => tokenizer.rendering_count(text),
            Counting::Calls(tokenizer, ..) => tokenizer.text_count(text),
            Counting::Remote(..) => Err(TokenError::new(
                "token_count_unavailable",
                "counts tokens only through a tokenize endpoint, which counts requests, not \
                 the texts its input limit counts",
            )),
        }
    }
}

fn as_i64(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// An integer within `i64`'s range.
fn small(n: &Int) -> Option<i64> {
    match n {
        Int::Small(n) => Some(*n),
        Int::Big(_) => None,
    }
}

/// The token IDs and code-point offsets of an encoding reply of a text of `points` code
/// points: `{"ids": [...], "offsets": [[start, end], ...]}`, one offset per ID, each range
/// within the text, as Quarry's `checked_encoding` requires.
fn encoding_of(reply: &Value, points: usize) -> Option<Encoding> {
    let Value::Json(Json::Object(fields), _) = reply else {
        return None;
    };
    let field = |name: &str| {
        fields
            .iter()
            .find(|(key, _)| &*key.text == name)
            .map(|(_, value)| value)
    };
    let number = |value: &Json| match value {
        Json::Int(n) => u64::try_from(small(n)?).ok(),
        _ => None,
    };
    let Some(Json::Array(ids)) = field("ids") else {
        return None;
    };
    let Some(Json::Array(offsets)) = field("offsets") else {
        return None;
    };
    if ids.len() != offsets.len() {
        return None;
    }
    let ids = ids
        .iter()
        .map(|id| u32::try_from(number(id)?).ok())
        .collect::<Option<Vec<u32>>>()?;
    let offsets = offsets
        .iter()
        .map(|pair| match pair {
            Json::Array(pair) if pair.len() == 2 => {
                let start = usize::try_from(number(&pair[0])?).ok()?;
                let end = usize::try_from(number(&pair[1])?).ok()?;
                (start <= end && end <= points).then_some((start, end))
            }
            _ => None,
        })
        .collect::<Option<Vec<(usize, usize)>>>()?;
    Some(Encoding { ids, offsets })
}

/// The counts of a batch count reply of `texts` texts, in order.
fn counts_of(reply: &Value, texts: usize, capped: bool) -> Option<Vec<usize>> {
    let Value::Json(Json::Array(counts), _) = reply else {
        return None;
    };
    if counts.len() != texts {
        return None;
    }
    counts
        .iter()
        .map(|count| match count {
            Json::Int(Int::Small(n)) => usize::try_from(*n).ok(),
            // A capped provider can return any integer above the cap. Preserve its
            // overflow magnitude through the fit search up to the platform range.
            Json::Int(n) if capped && !n.is_negative() => {
                Some(n.text().parse().unwrap_or(usize::MAX))
            }
            _ => None,
        })
        .collect()
}

fn count_of(reply: &Value) -> Option<usize> {
    reply
        .as_int()
        .and_then(small)
        .and_then(|n| usize::try_from(n).ok())
}

/// The failure of a split or trim of an alias that declares no tokenizer.
fn no_tokens_section(alias: &str) -> Fault {
    Fault::error(
        FailureType::Configuration,
        format!("Inference model '{alias}' has no tokens section to split by"),
    )
}

/// The text argument at `at`, when one is written.
fn text_at(arguments: &[Value], at: usize) -> Option<Arc<str>> {
    match arguments.get(at) {
        Some(Value::Text(text)) => Some(Arc::clone(text.text.as_arc())),
        _ => None,
    }
}

/// The `cut_keep` argument at `at` (S-E-49).
fn cut_keep_at(arguments: &[Value], at: usize) -> CutKeep {
    match text_at(arguments, at).as_deref() {
        Some("start") => CutKeep::Start,
        Some("none") => CutKeep::None,
        _ => CutKeep::Default,
    }
}

/// A split's or trim's `max_input_tokens`: an integer of at least 1 (S-E-50).
fn split_limit(alias: &str, limit: Option<&Value>) -> Result<usize, Fault> {
    match limit.and_then(Value::as_int) {
        Some(Int::Small(n)) if *n > 0 => Ok(usize::try_from(*n).unwrap_or(usize::MAX)),
        Some(n @ Int::Big(_)) if !n.is_negative() => Ok(usize::MAX),
        Some(n) => Err(Fault::invalid_input(format!(
            "Inference model '{alias}' cannot split the input: max_input_tokens is {}, less than 1",
            n.text()
        ))),
        _ => Err(Fault::invalid_input(format!(
            "Inference model '{alias}' cannot split the input: max_input_tokens is not an integer"
        ))),
    }
}

impl<'s> Run<'s> {
    /// Whether the engine computes `operation` of `alias` itself rather than asking for a
    /// call: windows and splits always, an `input_tokens` count when the alias's tokenizer is
    /// local.
    pub(super) fn computes(&self, alias: &str, operation: &str) -> bool {
        match operation {
            TOKEN_WINDOWS | CHAR_WINDOWS | SPLIT | TRIM => true,
            INPUT_TOKENS => self.policy.tokens().get(alias).is_some_and(|tokens| {
                matches!(tokens.counter, Some(Counter::Local(_)))
                    || matches!(tokens.source, Some(CountSource::Host))
            }),
            _ => false,
        }
    }

    pub(super) fn alias_tokens(&self, alias: &str) -> Result<Arc<AliasTokens>, Fault> {
        self.policy.tokens().get(alias).cloned().ok_or_else(|| {
            Fault::error(
                FailureType::Configuration,
                format!("Inference model '{alias}' has no tokens configuration the engine read"),
            )
        })
    }

    /// The binding's tokenizer of `alias`: its local one, or one reading the alias's answered
    /// calls; `None` for an alias that counts only remotely or not at all.
    fn tokenizer(&mut self, alias: &str, tokens: &AliasTokens) -> Option<Arc<LocalTokenizer>> {
        match tokens.counter.as_ref()? {
            Counter::Local(tokenizer) => Some(Arc::clone(tokenizer)),
            Counter::Remote => None,
            Counter::Calls => Some(Arc::clone(&self.calls_tokenizer(alias).tokenizer)),
        }
    }

    fn calls_tokenizer(&mut self, alias: &str) -> &BindingTokenizer {
        let by_texts = matches!(
            self.policy
                .tokens()
                .get(alias)
                .and_then(|t| t.source.as_ref()),
            Some(CountSource::Host)
        );
        let tokens = self.policy.tokens().get(alias);
        let width = tokens.and_then(|tokens| tokens.host_width);
        let pinned = tokens.and_then(|tokens| tokens.pinned_tokenizer.clone());
        let byte_bound = tokens.is_some_and(|tokens| tokens.host_byte_bound());
        let shared_width = tokens
            .and_then(|tokens| tokens.host_tokenizer.as_ref())
            .and_then(|tokenizer| self.scan.host_count_widths.get(tokenizer))
            .copied();
        let shared_split_identity = if self.scan.token_pins().has_shared() && by_texts {
            tokens.and_then(|tokens| {
                if let Some(pinned) = tokens.pinned_tokenizer.as_deref() {
                    return Some(pinned.identity());
                }
                let model = tokens.host_tokenizer.as_deref()?;
                let revision = tokens.host_tokenizer_revision.as_deref()?;
                let key = crate::services::shared::key(
                    b"host-tokenizer/1",
                    &[model.as_bytes(), revision.as_bytes()],
                );
                key.0[5..].try_into().ok()
            })
        } else {
            None
        };
        let host_tokenizer_cache_identity = tokens.and_then(|tokens| {
            let model = tokens.host_tokenizer.as_deref()?;
            let revision = tokens.host_tokenizer_revision.as_deref().unwrap_or("");
            let pinned = tokens
                .pinned_tokenizer
                .as_ref()
                .map_or([0; 32], |t| t.identity());
            Some(crate::tokens::cache::key(
                "host-tokenizer-cache-v1",
                pinned,
                &[alias.as_bytes(), model.as_bytes(), revision.as_bytes()],
            ))
        });
        self.tokenizers.entry(alias.to_owned()).or_insert_with(|| {
            // The host counts a request as the sum of its texts' counts (S-E-38).
            let answers = Arc::new(if by_texts {
                Answers::by_texts_with_width(width)
                    .with_byte_bound(pinned.is_none() && byte_bound)
                    .with_pinned(pinned)
                    .sharing_host_width(shared_width)
                    .with_shared_split(shared_split_identity)
                    .with_host_tokenizer_cache_identity(host_tokenizer_cache_identity)
            } else {
                Answers::default()
            });
            BindingTokenizer {
                tokenizer: Arc::new(LocalTokenizer::by_calls(alias, Arc::clone(&answers))),
                answers: Some(answers),
            }
        })
    }

    /// The answers of `alias`'s calls this binding made, when its counts are calls.
    fn answers(&mut self, alias: &str) -> Arc<Answers> {
        Arc::clone(
            self.calls_tokenizer(alias)
                .answers
                .as_ref()
                .expect("a calls tokenizer holds its answers"),
        )
    }

    fn enter_piece_scope(
        &self,
        alias: &str,
        sources: &Sources<'_>,
    ) -> Option<crate::tokens::answered::PieceScope> {
        self.tokenizers
            .get(alias)?
            .answers
            .as_ref()
            .map(|answers| answers.enter_piece_scope(sources.rendered_scope.as_ref()))
    }

    /// A builder can be queued, already running, or blocked by this occurrence's
    /// window. None of those waits has a send to project into another scope.
    fn pending_preparation(&mut self, class: Cost, level: Level) -> Fault {
        self.note_admission_hold();
        self.suspend(
            self.held(self.scheduled_level(class, level))
                .with_kind(class),
        )
    }

    /// Runs `work` until it needs no call it has not been answered: each run that fails with
    /// [`PENDING`] asks for the calls it needs, and runs again in the same round once they are
    /// all answered; otherwise the leaf is pending until they are.
    fn with_calls<T>(
        &mut self,
        alias: &str,
        sent: Option<&Sources<'_>>,
        mut work: impl FnMut(&mut Self) -> Result<T, Fault>,
    ) -> Result<T, Fault> {
        let pins = Arc::clone(self.scan.token_pins());
        let mut piece_scope = sent.and_then(|sources| self.enter_piece_scope(alias, sources));
        loop {
            match crate::tokens::cache::with_scan_pins(&pins, || work(self)) {
                Err(error) if error.failure_type.as_str() == PENDING && !error.is_stop() => {
                    let answers = self.answers(alias);
                    if let Some(sources) = sent {
                        piece_scope.get_or_insert_with(|| {
                            answers.enter_piece_scope(sources.rendered_scope.as_ref())
                        });
                    }
                    let mut needs = answers.take_reads();
                    let mut pending = None;
                    if needs.byte_bound
                        && let Some(bounded) = self.ask_byte_bound(alias)?.receive(&mut pending)
                    {
                        answers.answer_byte_bound(bounded);
                    }
                    self.ask_encodings(alias, &answers, &mut needs, &mut pending)?;
                    if self.counts_in_batches(alias) {
                        self.ask_text_batches(
                            alias,
                            &answers,
                            std::mem::take(&mut needs.counts),
                            needs.capped,
                            &mut pending,
                        )?;
                    }
                    for fit in needs.fits {
                        if let Some(counts) = self
                            .ask_text_batch(alias, fit.texts.iter().cloned(), Some(fit.cap()))?
                            .receive(&mut pending)
                        {
                            answers.answer_fit(fit, counts);
                        }
                    }
                    for text in needs.counts {
                        let argument = Value::Text(Text::built(Arc::clone(&text)));
                        if let Some(reply) = self
                            .ask_token_call(alias, "input_tokens", argument)?
                            .receive(&mut pending)
                        {
                            let count = count_of(&reply).ok_or_else(|| invalid_count(alias))?;
                            answers.answer_count(text, count);
                        }
                    }
                    for need in needs.requests {
                        // A request of the split's own messages sends them as the operation's
                        // request does, content parts and tool links included; another, such
                        // as constitution's evidence, its messages' roles and texts.
                        let argument = match sent {
                            Some(sources) if !need.pieces.is_empty() => {
                                sources.values(&need.pieces, None)?
                            }
                            _ => Self::request_messages(alias, &need.messages)?,
                        };
                        let reply = match need.built_tools {
                            Some(tools) => self.ask_built_count(alias, argument, tools)?,
                            None => self.ask_token_call(alias, "input_tokens", argument)?,
                        };
                        if let Some(reply) = reply.receive(&mut pending) {
                            let count = count_of(&reply).ok_or_else(|| invalid_count(alias))?;
                            answers.answer_request_scoped(need.key, need.cache_pieces, count);
                        }
                    }
                    if let Some(wait) = pending {
                        self.unsettle(wait);
                        return Err(Fault::suspended(wait));
                    }
                }
                Err(error) if error.failure_type.as_str() == BUILD_PENDING => {
                    // The token request cannot start before its input builder finishes.
                    return Err(self
                        .pending_preparation(Cost::Paid, self.plan.schedule.remote_tokens.level));
                }
                other => {
                    if let Some(binding) = self.tokenizers.get(alias)
                        && let Some(answers) = &binding.answers
                    {
                        let _ = answers.take_reads();
                    }
                    return other;
                }
            }
        }
    }

    fn ask_encodings(
        &mut self,
        alias: &str,
        answers: &Answers,
        needs: &mut Needs,
        pending: &mut Option<Wait>,
    ) -> Result<(), Fault> {
        for (at, need) in std::mem::take(&mut needs.encoding_inputs)
            .into_iter()
            .enumerate()
        {
            match need {
                EncodeInput::Offsets(text) => {
                    if let Some(encoding) = self.ask_encoding(alias, &text)?.receive(pending) {
                        answers.share_encoding(text, encoding);
                    }
                }
                EncodeInput::Ids(text) if needs.ids_count_only.contains(&at) => {
                    if let Some(count) = self.ask_token_id_count(alias, &text)?.receive(pending) {
                        answers.share_id_count(text, count);
                    }
                }
                EncodeInput::Ids(text) => {
                    if let Some(ids) = self.ask_token_ids(alias, &text)?.receive(pending) {
                        answers.share_token_ids(text, ids);
                    }
                }
            }
        }
        Ok(())
    }

    /// Exact and capped batches use the same host call. Separate fits can settle independently.
    fn ask_text_batches(
        &mut self,
        alias: &str,
        answers: &Answers,
        exact: Vec<Arc<str>>,
        capped: Vec<(usize, Vec<Arc<str>>)>,
        pending: &mut Option<Wait>,
    ) -> Result<(), Fault> {
        let batches = (!exact.is_empty())
            .then_some((None, exact))
            .into_iter()
            .chain(capped.into_iter().map(|(cap, texts)| (Some(cap), texts)));
        for (cap, texts) in batches {
            let Some(counts) = self
                .ask_text_batch(alias, texts.iter().cloned().map(TextBytes::from), cap)?
                .receive(pending)
            else {
                continue;
            };
            for (text, count) in texts.into_iter().zip(counts) {
                if let Some(cap) = cap {
                    answers.answer_capped(text, count, cap);
                } else {
                    answers.answer_count(text, count);
                }
            }
        }
        Ok(())
    }

    fn ask_text_batch(
        &mut self,
        alias: &str,
        texts: impl ExactSizeIterator<Item = TextBytes>,
        cap: Option<usize>,
    ) -> Result<TokenRead<Vec<usize>>, Fault> {
        let count = texts.len();
        let argument = Value::List(texts.map(|text| Value::Text(Text::built(text))).collect());
        let mut arguments = vec![argument];
        if let Some(cap) = cap {
            arguments.push(Value::Int(Int::Small(as_i64(cap))));
        }
        self.ask_token_call_with(alias, "input_tokens", arguments)?
            .try_map(|reply| {
                counts_of(&reply, count, cap.is_some()).ok_or_else(|| invalid_count(alias))
            })
    }

    fn ask_byte_bound(&mut self, alias: &str) -> Result<TokenRead<bool>, Fault> {
        // Quarry probes each non-NUL ASCII character and two characters that expand
        // under compatibility normalization. Its cap exceeds every probe's byte length.
        static PROBES: PerProcess<Value> = PerProcess::new();
        let probes = PROBES.get(|| {
            Value::List(
                (1..=127u8)
                    .map(|byte| char::from(byte).to_string())
                    .chain(["ﷺ", "㌀"].map(str::to_owned))
                    .map(|text| Value::Text(Text::built(text)))
                    .collect(),
            )
        });
        let arguments = vec![probes.clone(), Value::Int(Int::Small(8))];
        match self.ask_token_call_with(alias, BYTE_BOUND_PROBE, arguments) {
            Ok(TokenRead::Ready(Value::Bool(bounded))) => {
                if !bounded {
                    self.scan.reject_byte_bound(alias);
                }
                Ok(TokenRead::Ready(bounded))
            }
            Ok(TokenRead::Waiting(wait)) => Ok(TokenRead::Waiting(wait)),
            Ok(TokenRead::Ready(_)) => Err(invalid_count(alias)),
            Err(error) if !error.is_stop() && !error.is_pending() => Ok(TokenRead::Ready(false)),
            Err(error) => Err(error),
        }
    }

    fn ask_built_count(
        &mut self,
        alias: &str,
        messages: Value,
        tools: Vec<Template>,
    ) -> Result<TokenRead<Value>, Fault> {
        let mut arguments = vec![messages];
        if !tools.is_empty() {
            let text = crate::template::pyjson::Dumps::python(false)
                .dumps(&Template::from(tools))
                .map_err(|error| Fault::invalid_input(error.to_string()))?;
            let json = Json::parse(&text, false)
                .map_err(|error| Fault::invalid_input(error.to_string()))?;
            arguments.push(Value::Json(json, Place::Built));
        }
        self.ask_token_call_with(alias, COUNT_BUILT_REQUEST, arguments)
    }

    /// The messages a request count by a call sends for messages a measure made, such as
    /// constitution's evidence: each as the measure wrote it, content parts included (C-464).
    fn request_messages(alias: &str, messages: &[Template]) -> Result<Value, Fault> {
        let written = |message: &Template| {
            let fault = |cause: String| {
                Fault::error(
                    FailureType::InvalidInput,
                    format!("Inference model '{alias}' cannot count a request message {cause}"),
                )
            };
            if !message
                .get_attr("role")
                .is_ok_and(|role| role.as_str().is_some())
            {
                return Err(fault("without a role".to_owned()));
            }
            let text = crate::template::pyjson::Dumps::python(false)
                .dumps(message)
                .map_err(|error| fault(format!("JSON cannot hold: {error}")))?;
            Json::parse(&text, false).map_err(|error| fault(format!("JSON cannot hold: {error}")))
        };
        let items: Vec<Json> = messages.iter().map(written).collect::<Result<_, _>>()?;
        Ok(Value::Json(
            Json::Array(items.into()),
            crate::services::value::Place::Built,
        ))
    }

    /// Whether `alias`'s text counts are asked for in batches: the host's (S-E-38).
    fn counts_in_batches(&self, alias: &str) -> bool {
        matches!(
            self.policy
                .tokens()
                .get(alias)
                .and_then(|t| t.source.as_ref()),
            Some(CountSource::Host)
        )
    }

    /// Asks for one call a cut needs: its value when answered or its wait.
    fn ask_token_call(
        &mut self,
        alias: &str,
        operation: &'static str,
        argument: Value,
    ) -> Result<TokenRead<Value>, Fault> {
        self.ask_token_call_with(alias, operation, vec![argument])
    }

    fn ask_token_ids(
        &mut self,
        alias: &str,
        text: &TextBytes,
    ) -> Result<TokenRead<crate::tokens::answered::TokenIds>, Fault> {
        use crate::tokens::answered::TokenIds;
        let request = Request {
            effect: Effect::Model {
                alias: alias.to_owned(),
                operation: "encode_ids",
            },
            arguments: vec![Value::Text(Text::built(text.clone()))],
        };
        self.ask_token_request(&request)?.try_map(|_| {
            self.effects.host_token_ids(&request)
            .map(TokenIds::Ids)
            .or_else(|| self.effects.host_encoding(&request).map(TokenIds::Full))
            .ok_or_else(|| {
                Fault::error(
                    FailureType::InvalidOutput,
                    format!(
                        "Inference model '{alias}' has a tokenizer that returned invalid token IDs"
                    ),
                )
            })
        })
    }

    fn ask_encoding(
        &mut self,
        alias: &str,
        text: &TextBytes,
    ) -> Result<TokenRead<Arc<Encoding>>, Fault> {
        let request = Request {
            effect: Effect::Model {
                alias: alias.to_owned(),
                operation: "encode",
            },
            arguments: vec![Value::Text(Text::built(text.clone()))],
        };
        self.ask_token_request(&request)?.try_map(|value| {
            let encoding = match &value {
                Value::Null => self.effects.host_encoding(&request),
                Value::Json(Json::Object(_), _) => encoding_of(
                    &value,
                    text.input_points().unwrap_or_else(|| text.chars().count()),
                )
                .map(Arc::new),
                _ => None,
            };
            encoding.ok_or_else(|| {
            Fault::error(
                FailureType::InvalidOutput,
                format!(
                    "Inference model '{alias}' has a tokenizer that returned an invalid encoding"
                ),
            )
        })
        })
    }

    fn ask_token_id_count(
        &mut self,
        alias: &str,
        text: &TextBytes,
    ) -> Result<TokenRead<usize>, Fault> {
        let request = Request {
            effect: Effect::Model {
                alias: alias.to_owned(),
                operation: "encode",
            },
            arguments: vec![Value::Text(Text::built(text.clone())), Value::Bool(true)],
        };
        self.ask_token_request(&request)?.try_map(|value| {
            count_of(&value)
                .or_else(|| self.effects.host_token_ids(&request).map(|ids| ids.len()))
                .or_else(|| {
                    self.effects
                        .host_encoding(&request)
                        .map(|encoding| encoding.ids.len())
                })
                .or_else(|| {
                    encoding_of(
                        &value,
                        text.input_points().unwrap_or_else(|| text.chars().count()),
                    )
                    .map(|encoding| encoding.ids.len())
                })
                .ok_or_else(|| invalid_count(alias))
        })
    }

    fn ask_token_call_with(
        &mut self,
        alias: &str,
        operation: &'static str,
        arguments: Vec<Value>,
    ) -> Result<TokenRead<Value>, Fault> {
        let request = Request {
            effect: Effect::Model {
                alias: alias.to_owned(),
                operation,
            },
            arguments,
        };
        self.ask_token_request(&request)
    }

    fn with_token_site<T>(&mut self, id: NodeId, read: impl FnOnce(&mut Self) -> T) -> T {
        let previous = self.token_site.replace(id);
        let result = read(self);
        self.token_site = previous;
        result
    }

    fn ask_token_request(&mut self, request: &Request) -> Result<TokenRead<Value>, Fault> {
        let original = self.plan.schedule.remote_tokens.level;
        let level = self.scheduled_level(Cost::Paid, original);
        if self.no_effects {
            return Ok(TokenRead::Waiting(self.held(level).with_kind(Cost::Paid)));
        }
        self.require_level(Cost::Paid, original)?;
        if self.answers_only() {
            let reply = self.settled_reply(Cost::Paid, level, request, self.token_site)?;
            self.note_ask();
            return reply.map(TokenRead::Ready);
        }
        self.note_ask();
        let offered = if self.unsettled {
            self.scheduled_effect_read(request, self.token_site, true, None, None)
        } else {
            return match self.effect_read(request, self.token_site, true) {
                ScheduledRead::Ready(reply) => reply.map(TokenRead::Ready),
                ScheduledRead::InFlight => Ok(TokenRead::Waiting(
                    Wait::in_flight(level).with_kind(Cost::Paid),
                )),
                ScheduledRead::Held => {
                    Ok(TokenRead::Waiting(self.held(level).with_kind(Cost::Paid)))
                }
            };
        };
        let wait = if matches!(offered, ScheduledRead::InFlight) {
            Wait::in_flight(level)
        } else {
            self.held(level)
        };
        Ok(TokenRead::Waiting(wait.with_kind(Cost::Paid)))
    }

    /// A cut or count computed here, with `read` selecting the part of a split needed.
    pub(super) fn token_operation(
        &mut self,
        id: NodeId,
        read: Read,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        if self.settled_only {
            return Err(Self::unsettled());
        }
        let node = self.policy.ir().node(id);
        let Op::Model { operation, .. } = &node.op else {
            unreachable!("a token operation is a model node");
        };
        let class = self.policy.ir().own_cost(id);
        let children = &node.children;
        // A split can count and cut known inputs in the window. A paid read that supplies
        // those inputs waits for earlier paid leaves to settle first.
        let waits_for_paid_inputs =
            *operation == SPLIT && self.unsettled && self.unsettled_wait.kind() == Some(Cost::Paid);
        let arguments = match self.strict(children.len(), |run, at| {
            let argument = children[at];
            if waits_for_paid_inputs {
                let saved = run.kind_limit.replace(Cost::Paid);
                let value = run.value(argument, env);
                run.kind_limit = saved;
                value
            } else {
                run.value(argument, env)
            }
        }) {
            Err(fault) if fault.is_pending() => {
                return Err(self.pending_argument(id, class, fault, false));
            }
            other => other?,
        };
        self.token_operation_with_arguments(id, read, &arguments)
    }

    pub(super) fn token_operation_with_arguments(
        &mut self,
        id: NodeId,
        read: Read,
        arguments: &[Value],
    ) -> Result<Value, Fault> {
        let node = self.policy.ir().node(id);
        let Op::Model { alias, operation } = &node.op else {
            unreachable!("a token operation is a model node");
        };
        self.require_site(id, self.policy.ir().own_cost(id))?;
        let tokens = self.alias_tokens(alias)?;
        self.with_token_site(id, |run| match *operation {
            TOKEN_WINDOWS => {
                let keep_last = keep_last(alias, arguments.get(1))?;
                run.windows(alias, &tokens, (node.children[0], &arguments[0]), keep_last)
            }
            CHAR_WINDOWS => run.windows(alias, &tokens, (node.children[0], &arguments[0]), None),
            SPLIT => {
                let measure = run.measure(
                    alias,
                    &tokens,
                    tokens.split_measure.as_ref().unwrap_or(&tokens.sent),
                )?;
                run.split(alias, arguments, read, &measure)
            }
            TRIM => run.trim(alias, &tokens, arguments),
            _ => run.input_tokens(alias, &tokens, arguments),
        })
    }

    /// The messages a model input holds, as the alias's requests write them (S-E-10), each
    /// with the value it came from.
    pub(super) fn wire(
        &self,
        value: &Value,
        links: bool,
        host_builder: bool,
        text_builder: Option<&str>,
    ) -> Result<(Vec<Value>, Vec<Template>), Fault> {
        let roles = text_builder.filter(|name| {
            crate::extension::builder(name).is_some_and(|builder| !builder.input_roles.is_empty())
        });
        if roles.is_none() {
            self.sendable(value)?;
        }
        let mut items = Vec::new();
        sent_values(value, self.input, &mut items)?;
        let mut messages = Vec::with_capacity(items.len());
        let mut owners = Vec::with_capacity(items.len());
        for item in &items {
            if let Some(builder) = roles {
                if omitted_builder_role(item, self.input, self.chat().ok(), builder).is_some() {
                    continue;
                }
                self.sendable(item)?;
            }
            let before = messages.len();
            crate::providers::request::messages_template(
                item,
                self.input,
                links,
                host_builder,
                &mut messages,
            )?;
            owners.extend(std::iter::repeat_n(item.clone(), messages.len() - before));
        }
        Ok((owners, messages))
    }

    /// The rendering a cut of `alias` reads of `input` and where its coverage starts, made
    /// once per scan and shared by every binding that cuts the same input with the same
    /// builder and cutter; `None` for an input of no message.
    fn rendered(
        &self,
        alias: &str,
        builder: &str,
        host: Option<&Arc<dyn TextBuilder>>,
        reader: RenderInput,
        input: &Value,
    ) -> Result<Option<Arc<Rendered>>, Fault> {
        let key = (builder.to_owned(), reader, Key(input.clone()));
        let renderings = self.scan.renderings();
        loop {
            let until = Instant::now() + Duration::from_millis(10);
            match renderings.inputs.get_or_try_init(&key, Some(until), || {
                let rendered = match (reader, host) {
                    (RenderInput::Cut(cutter), None)
                        if let Some(spec) = crate::extension::builder(builder)
                            && (spec.bounded_classifier_trim
                                || spec.span_text_separator.is_some()) =>
                    {
                        self.joined_rendering(builder, input, cutter, spec.span_text_separator)
                    }
                    _ => self.build_rendering(alias, builder, host, reader, input),
                }?;
                if let (RenderInput::Cut(_), Some(rendered)) = (reader, &rendered) {
                    renderings
                        .by_text
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .insert(rendered.text.as_ptr() as usize, Arc::clone(rendered));
                }
                Ok(rendered)
            }) {
                Ok(rendered) => return Ok(rendered),
                Err(Unfilled::Failed(fault)) => return Err(fault),
                Err(Unfilled::TimedOut) => self.check_stop()?,
            }
        }
    }

    fn span_messages(&self, input: &Value) -> Result<(Vec<Value>, Vec<Template>), Fault> {
        let mut owners = Vec::new();
        sent_values(input, self.input, &mut owners)?;
        self.sendable(input)?;
        let mut messages = Vec::with_capacity(owners.len());
        for owner in &owners {
            payload_with_links(owner, self.input, false)?
                .messages_template(false, &mut messages)?;
        }
        Ok((owners, messages))
    }

    fn build_rendering(
        &self,
        alias: &str,
        builder: &str,
        host: Option<&Arc<dyn TextBuilder>>,
        reader: RenderInput,
        input: &Value,
    ) -> Result<Option<Arc<Rendered>>, Fault> {
        // A text builder reads each message's role and text; the JSON rendering the request.
        let links = builder == "json_render" || host.is_some();
        let (owners, mut messages) = match reader {
            RenderInput::Spans => self.span_messages(input)?,
            RenderInput::Cut(_) => self.wire(
                input,
                links,
                host.is_some(),
                host.is_none().then_some(builder),
            )?,
        };
        if messages.is_empty() {
            return Ok(None);
        }
        let (text, placement, last) = if let Some(host) = host {
            for (message, owner) in messages.iter_mut().zip(&owners) {
                *message = crate::providers::request::positioned(message, owner)?;
            }
            let rendered =
                host_placement(alias, &self.watch, self.builder_interrupt, host, &messages)?;
            (rendered.text, Placement::Host(rendered.runs), rendered.last)
        } else {
            let (text, map) = render(alias, builder, &messages)?;
            (text, Placement::Template(map), None)
        };
        self.check_stop()?;
        if text.is_empty() {
            return Ok(None);
        }
        let render_text = |messages: &[Template]| match host {
            Some(host) => {
                host_placement(alias, &self.watch, self.builder_interrupt, host, messages)
                    .map(|rendered| rendered.text)
            }
            None => render(alias, builder, messages).map(|(text, _)| text),
        };
        let map = match &placement {
            Placement::Template(map) => map,
            Placement::Host(_) => &SegmentMap::default(),
        };
        let covers = match reader {
            RenderInput::Spans | RenderInput::Cut(Cutter::Plain) => Covers::All,
            RenderInput::Cut(Cutter::Prefix(_)) => match map.context_end() {
                Some(end) => Covers::Prefix(end),
                None if host.is_some() && last.is_none() => Covers::All,
                None => Covers::Context(render_text(
                    &messages[..last.unwrap_or(messages.len() - 1)],
                )?),
            },
            RenderInput::Cut(Cutter::Framed(_)) => {
                let roles: Vec<String> = messages
                    .iter()
                    .map(|m| {
                        m.get_attr("role")
                            .ok()
                            .and_then(|r| r.as_str().map(str::to_owned))
                            .unwrap_or_default()
                    })
                    .collect();
                let roles: Vec<&str> = roles.iter().map(String::as_str).collect();
                let turn = windows::last_turn(&roles);
                let mut callback_fault = None;
                let start = windows::last_turn_start(&text, map, turn, || {
                    render_text(&messages[turn..]).map_err(|fault| {
                        callback_fault = Some(fault);
                        TokenError::new("invalid_input", "could not render the last turn")
                    })
                })
                .map_err(|error| callback_fault.unwrap_or_else(|| fault(alias, &error)))?;
                Covers::Turn(start)
            }
        };
        let cut_chars = matches!(reader, RenderInput::Cut(_)).then(|| match &placement {
            Placement::Template(map) => map.text_chars(&text),
            Placement::Host(_) => text.chars().count(),
        });
        let text = if reader == RenderInput::Spans {
            TextBytes::from_owner(text.into_boxed_str())
        } else {
            text.into()
        };
        Ok(Some(Arc::new(Rendered {
            text,
            cut_chars,
            read_source: OnceLock::new(),
            covers,
            owners,
            placement,
            origin: std::sync::OnceLock::new(),
            spans: Mutex::default(),
        })))
    }

    fn joined_rendering(
        &self,
        builder: &str,
        input: &Value,
        cutter: Cutter,
        separator: Option<&str>,
    ) -> Result<Option<Arc<Rendered>>, Fault> {
        use crate::services::call::Payload;
        use crate::services::call::item_text;

        let filters_roles =
            crate::extension::builder(builder).is_some_and(|spec| !spec.input_roles.is_empty());
        if !filters_roles {
            self.sendable(input)?;
        }
        let mut items = Vec::new();
        sent_values(input, self.input, &mut items)?;
        let mut owners = Vec::with_capacity(items.len());
        let mut messages = Vec::with_capacity(items.len());
        for item in items {
            if omitted_builder_role(&item, self.input, self.chat().ok(), builder).is_some() {
                continue;
            }
            if filters_roles {
                self.sendable(&item)?;
            }
            let (role, content) = match payload_with_links(&item, self.input, false)? {
                Payload::Message { role, content, .. } => (role, content),
                Payload::Text(text) => (Arc::from("user"), text),
                Payload::Item { role, contents } => (role, item_text(&contents)),
                _ => unreachable!("sent_values returns one message per value"),
            };
            if reads_role(builder, &role) {
                owners.push(item);
                messages.push((role, content));
            }
        }
        if messages.is_empty() {
            return Ok(None);
        }
        let (text, map) = joined_content(&messages, separator);
        self.check_stop()?;
        if text.is_empty() {
            return Ok(None);
        }
        let covers = match cutter {
            Cutter::Plain => Covers::All,
            Cutter::Prefix(_) => Covers::Prefix(map.context_end().expect("a joined message")),
            Cutter::Framed(_) => {
                // The map holds every selected message and its exact start.
                let roles: Vec<_> = messages.iter().map(|(role, _)| &**role).collect();
                Covers::Turn(
                    map.rendered_from(windows::last_turn(&roles), text.len())
                        .expect("a joined message"),
                )
            }
        };
        Ok(Some(Arc::new(Rendered {
            cut_chars: Some(map.text_chars(&text)),
            read_source: OnceLock::new(),
            text: text.into(),
            covers,
            owners,
            placement: Placement::Template(map),
            origin: std::sync::OnceLock::new(),
            spans: Mutex::default(),
        })))
    }

    fn window_rendering(
        &self,
        alias: &str,
        tokens: &AliasTokens,
        cutter: Cutter,
        input: &Value,
    ) -> Result<Option<Arc<Rendered>>, Fault> {
        self.rendered(
            alias,
            &tokens.window_builder,
            tokens
                .request
                .placement_builder(tokens.classify_builder.is_none()),
            RenderInput::Cut(cutter),
            input,
        )
    }

    /// A span reader's validation and placement use the same rendering and suffix in every
    /// dispatch round. Aliases sharing the builder, input and suffix share that work.
    pub(super) fn span_rendering(
        &self,
        alias: &str,
        builder: &str,
        tokens: &AliasTokens,
        input: &Value,
        keep: Option<usize>,
    ) -> Result<Option<Arc<super::spans::SpanRendering>>, Fault> {
        let host = tokens.request.placement_builder(true);
        if host.is_none()
            && !self.policy.finders().contains_key(alias)
            && let Some(keep) = keep
            && let Some(separator) =
                crate::extension::builder(builder).and_then(|spec| spec.span_text_separator)
        {
            return self.span_tail(builder, input, keep, separator);
        }
        let reader = if host.is_some() {
            RenderInput::Cut(Cutter::Plain)
        } else {
            RenderInput::Spans
        };
        let Some(rendered) = self.rendered(alias, builder, host, reader, input)? else {
            return Ok(None);
        };
        let mut spans = rendered
            .spans
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(span) = spans.get(&keep) {
            return Ok(Some(Arc::clone(span)));
        }
        let derived = self.rendered_source(alias, &rendered)?;
        let span = Arc::new(super::spans::SpanRendering::new(derived, keep));
        spans.insert(keep, Arc::clone(&span));
        Ok(Some(span))
    }

    fn span_tail(
        &self,
        builder: &str,
        input: &Value,
        keep: usize,
        separator: &'static str,
    ) -> Result<Option<Arc<super::spans::SpanRendering>>, Fault> {
        let key = (builder.to_owned(), keep, Key(input.clone()));
        loop {
            let until = Instant::now() + Duration::from_millis(10);
            match self
                .scan
                .renderings()
                .span_tails
                .get_or_init(OnceMap::default)
                .get_or_try_init(&key, Some(until), || self.build_span_tail(&key, separator))
            {
                Ok(span) => return Ok(span),
                Err(Unfilled::Failed(fault)) => return Err(fault),
                Err(Unfilled::TimedOut) => self.check_stop()?,
            }
        }
    }

    fn build_span_tail(
        &self,
        (_, keep, input): &SpanTailKey,
        separator: &'static str,
    ) -> Result<Option<Arc<super::spans::SpanRendering>>, Fault> {
        let mut owners = Vec::new();
        sent_values(&input.0, self.input, &mut owners)?;
        // Preserve the validation order and the exact dropped length even for part edits
        // that change the size of a discarded message.
        self.sendable(&input.0)?;
        let mut texts = Vec::with_capacity(owners.len());
        let separator_chars = separator.chars().count();
        let mut total = separator_chars * owners.len().saturating_sub(1);
        for owner in &owners {
            self.check_stop()?;
            let text = match payload_with_links(owner, self.input, false)? {
                Payload::Message { content, .. } | Payload::Text(content) => content,
                Payload::Item { contents, .. } => item_text(&contents),
                _ => unreachable!("sent_values supplies one message or text"),
            };
            let len = text.char_count();
            total += len;
            texts.push((text, len));
        }
        self.check_stop()?;
        if total == 0 {
            return Ok(None);
        }
        let sent = total.min(*keep);
        let mut left = sent;
        let mut pieces = Vec::new();
        let mut runs = Vec::new();
        let mut sources = Vec::new();
        for (owner, (text, len)) in owners.iter().zip(&texts).rev() {
            if !pieces.is_empty() {
                pieces.push(crate::tokens::tail(separator, left));
                left = left.saturating_sub(separator_chars);
            }
            if left == 0 {
                break;
            }
            let width = (*len).min(left);
            if width > 0 {
                runs.push(OriginRun {
                    out_start: left - width,
                    out_end: left,
                    source: sources.len(),
                    source_start: len - width,
                    source_end: *len,
                    kind: Kind::Linear,
                });
                sources.push(origin_of(&self.sent_text(owner)?));
            }
            pieces.push(if width == *len {
                &**text
            } else {
                crate::tokens::tail(text, width)
            });
            left -= width;
            if left == 0 {
                break;
            }
        }
        // The run coordinates are already relative to the suffix's first code point.
        sources.reverse();
        runs.reverse();
        for (source, run) in runs.iter_mut().enumerate() {
            run.source = source;
        }
        let suffix: String = pieces.into_iter().rev().collect();
        self.check_stop()?;
        let derived = Derived::with_text(suffix.into(), sources, runs);
        Ok(Some(Arc::new(super::spans::SpanRendering::bounded(
            derived,
            sent,
            total - sent,
            input.clone(),
            separator,
        ))))
    }

    /// Hash the full plain join for span comparison without rendering it a second time.
    pub(super) fn span_join_identity(
        &self,
        input: &Value,
        separator: &str,
    ) -> Result<[u8; 32], Fault> {
        let mut owners = Vec::new();
        sent_values(input, self.input, &mut owners)?;
        let mut hash = KeyHasher::new();
        let mut runs = Vec::new();
        let mut sources = Vec::new();
        let separator_chars = separator.chars().count();
        let mut at = 0;
        for (index, owner) in owners.iter().enumerate() {
            self.check_stop()?;
            if index != 0 {
                hash.update(separator.as_bytes());
                at += separator_chars;
            }
            let text = self.sent_text(owner)?;
            for bytes in text.text.as_bytes().chunks(1 << 16) {
                self.check_stop()?;
                hash.update(bytes);
            }
            let width = text.text.char_count();
            if width > 0 {
                runs.push(OriginRun {
                    out_start: at,
                    out_end: at + width,
                    source: sources.len(),
                    source_start: 0,
                    source_end: width,
                    kind: Kind::Linear,
                });
                sources.push(origin_of(&text));
                at += width;
            }
        }
        let digest = Derived::identity_of(&hash.finish(), &runs, &sources);
        self.check_stop()?;
        Ok(digest)
    }

    /// The windows of `input` as `alias` cuts them; a token cut keeps the last `keep_last`
    /// tokens when the rule passes `keep_last=` (S-E-60).
    fn windows(
        &mut self,
        alias: &str,
        tokens: &AliasTokens,
        (source, input): (NodeId, &Value),
        keep_last: Option<usize>,
    ) -> Result<Value, Fault> {
        let windowing = tokens.windows.ok_or_else(|| {
            Fault::error(
                FailureType::Configuration,
                format!("Inference model '{alias}' declares no windows"),
            )
        })?;
        let Some(rendered) = self.window_rendering(alias, tokens, windowing.cutter, input)? else {
            return Ok(Value::List(Arc::from([])));
        };
        let text = &rendered.text;
        let coverage = rendered.coverage();
        let most = self.limits.max_comprehension_size;
        if !windowing.tokens {
            return self.char_windows(alias, &rendered, windowing, || CharWindowSource {
                node: source,
                input: Key(input.clone()),
                builder: tokens.window_builder.clone(),
            });
        }
        let settings = TokenWindowing {
            cutter: windowing.cutter,
            size: windowing.size,
            overlap: windowing.overlap,
            keep_last,
            most,
        };
        let Some(tokenizer) = self.tokenizer(alias, tokens) else {
            return Err(Fault::error(
                FailureType::TokenCountUnavailable,
                format!(
                    "Inference model '{alias}' counts tokens only through a tokenize endpoint, \
                     which returns no positions to cut windows at"
                ),
            ));
        };
        let checks_ids = settings.cutter.prefix();
        let host_ids = checks_ids
            && matches!(tokens.source, Some(CountSource::Host))
            && (tokens.pinned_tokenizer.is_some() || self.effects.host_encodes_ids(alias)?);
        let defer_positions = host_ids && self.scan.defers_windowing(tokens.windowing.as_deref());
        let host_identity = if checks_ids && settings.keep_last.is_some() {
            tokens.window_tokenizer_identity(host_ids)
        } else {
            None
        };
        let role_prefix = tokens
            .role_prefix
            .then(|| rendered.role_prefix_input(tokens))
            .transpose()?;
        let cut = self.with_calls(alias, None, |_| {
            windows::token_windows_with_digest(
                &tokenizer,
                (text, rendered.cut_chars, role_prefix),
                coverage,
                settings,
                (host_identity, host_ids, defer_positions),
                Some(text),
                || text.digest(),
            )
            .map_err(|e| fault(alias, &e))
        })?;
        self.check_stop()?;
        if cut.ranges().is_empty() {
            return Ok(Value::List(Arc::from([])));
        }
        let payload = self.scan.renderings().window_payload(&cut);
        let mut window =
            WindowCut::with_payload(Arc::from(alias), Arc::clone(text.as_arc()), &cut, payload);
        window.windowing.clone_from(&tokens.windowing);
        window.input = Some(source);
        window.rendering_bytes = Some(text.clone());
        window.read_source = Some(Arc::clone(rendered.read_source.get_or_init(|| {
            Arc::new(WindowReadSource {
                value: input.clone(),
                chars: OnceLock::new(),
            })
        })));
        let window = Arc::new(window);
        Ok(Value::List(
            (0..window.window_lengths().len())
                .map(|index| {
                    Value::Window(Arc::new(Window {
                        cut: Arc::clone(&window),
                        index,
                    }))
                })
                .collect(),
        ))
    }

    fn char_windows(
        &self,
        alias: &str,
        rendered: &Rendered,
        windowing: crate::tokens::alias::Windows,
        source: impl Fn() -> CharWindowSource,
    ) -> Result<Value, Fault> {
        let text = &rendered.text;
        let chars: Vec<char> = text.chars().collect();
        let ranges = char_window_ranges(
            text,
            chars.len(),
            rendered.coverage(),
            windowing,
            self.limits.max_comprehension_size,
        )
        .map_err(|e| fault(alias, &e))?;
        self.check_stop()?;
        Ok(Value::List(
            ranges
                .iter()
                .map(|&(start, end)| {
                    let chars = if start == 0 && end == chars.len() {
                        text.whole_char_window(source())
                    } else {
                        chars[start..end].iter().collect::<String>().into()
                    };
                    Value::Text(Text::built(chars))
                })
                .collect(),
        ))
    }

    pub(super) fn place_window_cut(
        &mut self,
        window: &WindowCut,
        first: usize,
    ) -> Result<(), Fault> {
        let Some(deferred) = window.pending_placement(first) else {
            return Ok(());
        };
        let key = (
            Arc::as_ptr(&window.payload) as usize,
            window.rendering.as_ptr() as usize,
        );
        let placements = self
            .scan
            .renderings()
            .window_placements
            .get_or_init(Mutex::default);
        {
            let mut attempts = placements.lock().unwrap_or_else(PoisonError::into_inner);
            if matches!(
                attempts.entry(key).or_insert(PlacementAttempt::Pending),
                PlacementAttempt::Failed(_)
            ) {
                return Ok(());
            }
        }
        let alias = &window.alias;
        let answers = self.answers(alias);
        let text = window
            .rendering_bytes
            .clone()
            .unwrap_or_else(|| TextBytes::from(Arc::clone(&window.rendering)));
        self.effects.placing_windows(true);
        let ranges = self.with_calls(alias, None, |_| {
            deferred
                .place(&answers, &text, first)
                .map_err(|error| fault(alias, &error))
        });
        self.effects.placing_windows(false);
        let mut attempts = placements.lock().unwrap_or_else(PoisonError::into_inner);
        match ranges {
            Ok(ranges) => {
                window.place(first, ranges);
                attempts.remove(&key);
            }
            Err(fault) if fault.is_pending() => return Err(fault),
            Err(fault) => {
                let reason = match fault.failure_type.as_str() {
                    "timeout" | "rule_timeout" | "budget_exhausted" => "timeout",
                    _ => "error",
                };
                attempts.insert(key, PlacementAttempt::Failed(reason));
            }
        }
        Ok(())
    }

    /// Where the windows `cut` made of `input` sit, `cut` being a cut of `alias`'s windows
    /// (`token_windows` or `char_windows`, S-E-55), read from the scan's rendering of the input
    /// and the cut itself: `None` for no messages or an empty token cut.
    pub(super) fn cut_places(
        &self,
        alias: &str,
        input: &Value,
        cut: &[Value],
    ) -> Result<Option<CutPlaces>, Fault> {
        let tokens = self.alias_tokens(alias)?;
        let windowing = tokens.windows.ok_or_else(|| {
            Fault::error(
                FailureType::Configuration,
                format!("Inference model '{alias}' declares no windows"),
            )
        })?;
        if cut.is_empty() && windowing.tokens {
            return Ok(None);
        }
        let Some(rendered) = self.window_rendering(alias, &tokens, windowing.cutter, input)? else {
            return Ok(None);
        };
        let placed = cut.first().and_then(|value| match value {
            Value::Window(window) => Some((window, window.cut.placed_ranges())),
            _ => None,
        });
        let unplaced = placed
            .as_ref()
            .is_some_and(|(_, (_, ranges))| ranges.is_empty());
        let origin = (!unplaced)
            .then(|| self.rendered_source(alias, &rendered))
            .transpose()?;
        let (first, chars, tokens, dropped) = if let Some((window, (first, ranges))) = placed {
            (
                first,
                ranges.iter().map(|range| range.chars).collect(),
                window.cut.tokens.clone(),
                window.cut.dropped,
            )
        } else {
            let length = rendered.text.chars().count();
            let ranges = char_window_ranges(
                &rendered.text,
                length,
                rendered.coverage(),
                windowing,
                self.limits.max_comprehension_size,
            )
            .map_err(|e| fault(alias, &e))?;
            (0, ranges, None, None)
        };
        Ok(Some(CutPlaces {
            origin,
            constructed: rendered.owners.iter().any(constructed_owner),
            chars,
            first,
            tokens,
            dropped,
        }))
    }

    /// The rendering's origin and whether this window covers rule-built input.
    pub(super) fn window_origin(&self, window: &Window) -> Result<(Arc<Derived>, bool), Fault> {
        let rendered = self
            .scan
            .renderings()
            .by_text
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&(window.cut.rendering.as_ptr() as usize))
            .cloned()
            .ok_or_else(|| {
                Fault::error(
                    FailureType::Internal,
                    "A token window has no recorded rendering",
                )
            })?;
        let range = window
            .cut
            .placed_range(window.index)
            .ok_or_else(|| Fault::error(FailureType::Internal, "A rule read an unplaced window"))?;
        let (start, end) = range.bytes;
        let constructed = match &rendered.placement {
            Placement::Template(map) => {
                let segments = &map.segments;
                let first = segments.partition_point(|segment| segment.end <= start);
                segments[first..]
                    .iter()
                    .take_while(|segment| segment.start < end)
                    .any(|segment| {
                        let message = match &segment.kind {
                            SegmentKind::Copied(source) | SegmentKind::Escaped(source) => {
                                source.message
                            }
                            SegmentKind::Media { message, .. } => *message,
                            SegmentKind::Synthetic(_) => return false,
                        };
                        constructed_owner(&rendered.owners[message])
                    })
            }
            Placement::Host(runs) => {
                let (start, end) = range.chars;
                runs.iter()
                    .skip(runs.partition_point(|run| run.end <= start))
                    .take_while(|run| run.start < end)
                    .any(|run| constructed_owner(&rendered.owners[run.message]))
            }
        };
        Ok((
            self.rendered_source(&window.cut.alias, &rendered)?,
            constructed,
        ))
    }

    /// The rendering's origin, shared by all its windows and both evidence projections.
    pub(super) fn rendered_source(
        &self,
        alias: &str,
        rendered: &Rendered,
    ) -> Result<Arc<Derived>, Fault> {
        if let Some(origin) = rendered.origin.get() {
            return Ok(Arc::clone(origin));
        }
        let origin = Arc::new(match &rendered.placement {
            Placement::Template(map) => {
                let texts = rendered
                    .owners
                    .iter()
                    .map(|owner| self.sent_text(owner))
                    .collect::<Result<Vec<_>, _>>()?;
                super::spans::rendered_origin(&rendered.text, map, &texts)
            }
            Placement::Host(runs) => {
                self.host_origin(alias, &rendered.text, runs, &rendered.owners)?
            }
        });
        Ok(Arc::clone(rendered.origin.get_or_init(|| origin)))
    }

    /// The measure a split of `alias` reads chunks by (S-E-44), over the binding's tokenizer.
    fn measure(
        &mut self,
        alias: &str,
        tokens: &AliasTokens,
        sent: &Sent,
    ) -> Result<Measure, Fault> {
        let Some(counter) = tokens.counter.clone() else {
            return Err(no_tokens_section(alias));
        };
        Ok(match (sent, counter) {
            (Sent::Texts(form), Counter::Local(tokenizer)) => {
                Measure::Texts(tokenizer, form.clone())
            }
            (Sent::Request(form), Counter::Local(tokenizer)) => {
                Measure::Request(tokenizer, tokens.margins, form.clone())
            }
            (Sent::Texts(form), Counter::Calls) => Measure::Texts(
                Arc::clone(&self.calls_tokenizer(alias).tokenizer),
                form.clone(),
            ),
            (Sent::Request(form), counter @ (Counter::Calls | Counter::Remote)) => {
                // The alias's encodings are calls, which cut inside a message; a tokenize
                // endpoint makes none.
                let encoder = matches!(counter, Counter::Calls)
                    .then(|| Arc::clone(&self.calls_tokenizer(alias).tokenizer));
                Measure::Remote(
                    tokens
                        .source
                        .clone()
                        .expect("an alias that counts declares where"),
                    self.answers(alias),
                    form.clone(),
                    encoder,
                )
            }
            (Sent::Texts(_), Counter::Remote) => {
                return Err(Fault::error(
                    FailureType::TokenCountUnavailable,
                    format!(
                        "Inference model '{alias}' counts tokens only through a tokenize \
                         endpoint, which counts requests, not the texts its score builder sends"
                    ),
                ));
            }
        })
    }

    /// The messages of a split's input and context, the context's first (S-E-48): each
    /// message the context holds stands in for its first copy in the input. Message content,
    /// transforms, and wire templates are not materialized here; [`Sources`] prepares only the
    /// messages the cutter actually reaches (S-E-51).
    fn split_input<'v>(
        &self,
        input: &'v Value,
        context: &Value,
    ) -> Result<(Cow<'v, [Value]>, usize), Fault> {
        let mut held = self.split_items(context)?;
        if held.is_empty() {
            // A flat list of message handles already has exactly the items the cut reads.
            if let Value::List(items) = input
                && items
                    .iter()
                    .all(|item| matches!(item, Value::Message(_) | Value::Built(_)))
            {
                return Ok((Cow::Borrowed(items), 0));
            }
            return Ok((Cow::Owned(self.split_items(input)?), 0));
        }
        let mut items = self.split_items(input)?;
        #[expect(
            clippy::mutable_key_type,
            reason = "Key hashes Arc pointers for Built values, not their interior OnceLock"
        )]
        let mut drop_counts = HashMap::with_capacity(held.len());
        for kept in &held {
            *drop_counts.entry(context_key(kept)).or_insert(0) += 1;
        }
        items.retain(|item| {
            if let Some(count) = drop_counts.get_mut(&context_key(item))
                && *count > 0
            {
                *count -= 1;
                return false;
            }
            true
        });
        let context_len = held.len();
        held.append(&mut items);
        Ok((Cow::Owned(held), context_len))
    }

    /// The message handles of a split's input or context, without validating or materializing
    /// unread messages.
    pub(super) fn split_items(&self, value: &Value) -> Result<Vec<Value>, Fault> {
        Ok(match value {
            Value::Null | Value::Missing => Vec::new(),
            Value::Text(_) => vec![value.clone()],
            Value::Item(..) => self.call_frame(value)?.to_vec(),
            Value::List(items) if items.iter().any(|item| matches!(item, Value::Item(..))) => {
                self.call_frame(value)?.to_vec()
            }
            other => items_of(other)?,
        })
    }

    /// `model(alias).split(messages, limit, overlap=, context=, from=, cut_keep=)`, read as
    /// `read` says (S-E-43 to S-E-51), each chunk measured by `measure`.
    pub(super) fn split(
        &mut self,
        alias: &str,
        arguments: &[Value],
        read: Read,
        measure: &Measure,
    ) -> Result<Value, Fault> {
        let limit = split_limit(alias, arguments.get(1))?;
        let overlap = match arguments.get(2).and_then(Value::as_int) {
            Some(Int::Small(n)) if *n > 0 => usize::try_from(*n).unwrap_or(usize::MAX),
            Some(n @ Int::Big(_)) if !n.is_negative() => usize::MAX,
            _ => 0,
        };
        let anchor = match text_at(arguments, 4).as_deref() {
            Some("start") => Anchor::Start,
            Some("end") => Anchor::End,
            _ => Anchor::Hybrid,
        };
        let settings = SplitSettings {
            limit,
            overlap,
            anchor,
            cut_keep: cut_keep_at(arguments, 5),
            most: self.limits.max_comprehension_size,
        };
        let context = arguments.get(3).cloned().unwrap_or(Value::Null);
        let max_messages = self.limits.bounds.max_messages;
        let (chunks, measured) = self.cut(
            alias,
            (&arguments[0], &context),
            measure,
            |sources, held| {
                let check = |limit, context: &[usize], chunks: &[Vec<split::Piece>]| {
                    sources
                        .check_chunks(context, chunks, limit)
                        .map_err(|fault| sources.token_fault(fault))
                };
                split::split_with_check(
                    sources,
                    held,
                    measure,
                    settings,
                    read,
                    max_messages.map(|limit| (limit, &check as split::CheckChunks<'_>)),
                )
                .map(|(found, measured)| (found.chunks, measured))
            },
            |_, _, measured| Ok(measured),
        )?;
        // A stored plan proves geometry only. A consuming call checks its actual input size.
        if measured && self.alias_tokens(alias)?.split_measure.is_none() {
            let fit = Fit::Measured(
                Arc::from(alias),
                self.alias_tokens(alias)?.sent.clone(),
                limit,
            );
            self.fitted(&chunks, &fit);
        }
        Ok(Value::List(chunks.into()))
    }

    /// The chunks `cut` makes of `input` with `context` held at the start of each (S-E-48),
    /// each as the messages of the input it holds (S-E-45), with the calls its measure needs.
    fn cut<T, U>(
        &mut self,
        alias: &str,
        (input, context): (&Value, &Value),
        measure: &Measure,
        cut: impl Fn(&Sources<'_>, &[usize]) -> Result<(Vec<Vec<split::Piece>>, T), TokenError>,
        details: impl FnOnce(&Sources<'_>, &[Vec<split::Piece>], T) -> Result<U, Fault>,
    ) -> Result<(Vec<Value>, U), Fault> {
        let text_measure = matches!(measure,Measure::Texts(_, form) if !form.wire());
        // A measure that renders texts reads no message as a request sends it.
        let wire = match measure {
            _ if text_measure => Wire::None,
            Measure::Rendered(_, builder) => Wire::Text(builder),
            _ => Wire::Message {
                positions: matches!(measure, Measure::Registered { .. }),
            },
        };
        let (items, held) = self.split_input(input, context)?;
        let context_indexes: Vec<usize> = (0..held).collect();
        let mut sources = Sources::new(
            alias,
            self.input,
            self.watch.clone(),
            &items,
            wire,
            measure.cuts_calls(),
            measure.cuts_calls()
                || matches!(measure, Measure::Remote(_, _, RequestForm::Wire, Some(_))),
        );
        sources.builder_interrupt = self.builder_interrupt;
        if split::stock_classifier_tokenizer(measure).is_some() {
            sources.rendered_scope = Some((Key(input.clone()), Key(context.clone())));
        }
        let (found, seed) = self.cut_parts(alias, &sources, &context_indexes, cut)?;
        let details = details(&sources, &found, seed)?;
        let values = found
            .iter()
            .map(|chunk| sources.values(chunk, self.limits.bounds.max_messages))
            .collect::<Result<_, _>>()?;
        Ok((values, details))
    }

    fn cut_parts<T>(
        &mut self,
        alias: &str,
        sources: &Sources<'_>,
        context: &[usize],
        cut: impl Fn(&Sources<'_>, &[usize]) -> Result<T, TokenError>,
    ) -> Result<T, Fault> {
        self.with_calls(alias, Some(sources), |_| {
            sources.clear_fault();
            cut(sources, context).map_err(|e| {
                if let Some(stop) = sources.watch.stopped() {
                    return stop;
                }
                if e.code == SPLIT_INPUT_FAULT
                    && let Some(fault) = sources.take_fault()
                {
                    return fault;
                }
                fault(alias, &e)
            })
        })
    }

    /// `model(alias).<op>(trim(x, N, context=, from=, cut_keep=), ...)` (S-E-52, S-E-54):
    /// [`split::trim`] of `x` to `N`, measured as `op` sends its input. `arguments` are the
    /// trim's own then `op`'s catalog id. A trim with its size left out (S-E-53) also holds
    /// the call's tools and policy, and is cut to the room they leave under
    /// `<op>.input.max_input_tokens` ([`split::trim_to_room`]), its part counted as the call sends
    /// it ([`Sending`]).
    fn trim(
        &mut self,
        alias: &str,
        tokens: &AliasTokens,
        arguments: &[Value],
    ) -> Result<Value, Fault> {
        let Some(operation) = text_at(arguments, 5) else {
            return Err(Fault::error(
                FailureType::Internal,
                format!("Inference model '{alias}' trims for no operation"),
            ));
        };
        let called = short_operation(&operation);
        if tokens.request.hosts(called) {
            return self.trim_hosted(alias, tokens, arguments, called);
        }
        let from_start = text_at(arguments, 3).as_deref() == Some("start");
        let cut_keep = cut_keep_at(arguments, 4);
        let context = arguments.get(2).cloned().unwrap_or(Value::Null);
        let counted = matches!(arguments.get(1), None | Some(Value::Null | Value::Missing));
        let sent = |at: usize| payload(arguments.get(at).unwrap_or(&Value::Null), self.input);
        let policy = if called == "score" && counted {
            vec![sent(7)?]
        } else {
            Vec::new()
        };
        let measure = self.trim_measure(alias, tokens, &operation)?;
        let trim_evidence = self.scan.trim_evidence;
        let evidence = |sources: &Sources<'_>, found: &[Vec<split::Piece>], limit| {
            trim_evidence
                .then(|| sources.trimmed(&found[0], limit))
                .transpose()
        };
        let limit = if counted {
            let Some(limit) = tokens.input_limit(called) else {
                return Err(Fault::error(
                    FailureType::Internal,
                    format!(
                        "Inference model '{alias}' trims for {called}() without a size and sets \
                         no {called}.input.max_input_tokens, which the load checks"
                    ),
                ));
            };
            limit
        } else {
            split_limit(alias, arguments.get(1))?
        };
        // A registered text builder's entire rendering is already measured, including the
        // builder's own text, and no separate tools or policy are counted with it.
        let stock_classifier = if called == "classify" && !from_start {
            split::stock_classifier_tokenizer(&measure)
        } else {
            None
        };
        let use_call_room =
            counted && stock_classifier.is_none() && !matches!(measure, Measure::Registered { .. });
        let mut rest = policy;
        if use_call_room && crate::providers::request::tools_position(called).is_some() {
            rest.push(sent(6)?);
        }
        let sending = use_call_room.then(|| self.sending(alias, tokens, called, rest));
        let (parts, trimmed) = self.cut(
            alias,
            (&arguments[0], &context),
            &measure,
            |sources, held| {
                if sources.items.len() <= held.len() {
                    return Ok((vec![Vec::new()], limit));
                }
                let (part, size) = if let Some(sending) = &sending {
                    let sending = sending.as_ref().map_err(token_error)?;
                    let call =
                        |part: Option<&[split::Piece]>| sending.trim_candidate(sources, part);
                    split::trim_to_room_sized(
                        sources, held, &measure, limit, from_start, cut_keep, None, &call,
                    )?
                } else {
                    // The stock classifier sends the text the cutter counts.
                    let part = match stock_classifier {
                        Some(tokenizer) => split::trim_stock_classifier(
                            sources, held, &measure, tokenizer, limit, cut_keep,
                        ),
                        None => {
                            split::trim(sources, held, &measure, limit, from_start, cut_keep, None)
                        }
                    }?;
                    (part, limit)
                };
                Ok((vec![part], size))
            },
            evidence,
        )?;
        self.fitted(
            &parts,
            &Fit::Trimmed(Arc::from(alias), called, counted, trimmed),
        );
        if self.decision.is_some()
            && let Some(details) = trimmed
        {
            self.record_drops(details.chars_dropped);
        }
        // A trim of no input is past the split's end, as `split(...)[-1]` of no chunk is.
        Ok(match parts.into_iter().next() {
            Some(Value::List(part)) if part.is_empty() => Value::Missing,
            Some(part) => part,
            None => Value::Missing,
        })
    }

    /// A registered builder measures complete candidates, with the same arguments the
    /// provider receives. The selected value is the actual argument of that provider call.
    fn trim_hosted(
        &mut self,
        alias: &str,
        tokens: &AliasTokens,
        arguments: &[Value],
        called: &'static str,
    ) -> Result<Value, Fault> {
        self.require_level(Cost::Paid, self.plan.schedule.remote_tokens.level)?;
        let counted = matches!(arguments.get(1), None | Some(Value::Null | Value::Missing));
        let limit = if counted {
            tokens.input_limit(called).ok_or_else(|| {
                Fault::error(
                    FailureType::Internal,
                    format!(
                        "Inference model '{alias}' trims for {called}() without an input limit"
                    ),
                )
            })?
        } else {
            split_limit(alias, arguments.get(1))?
        };
        let input = &arguments[0];
        let adjacent = arguments.get(2).unwrap_or(&Value::Null);
        let (items, held) = self.split_input(input, adjacent)?;
        if items.len() == held {
            return Ok(Value::Missing);
        }
        let mut sources = Sources::new(
            alias,
            self.input,
            self.watch.clone(),
            &items,
            Wire::Hosted {
                score: called == "score",
            },
            false,
            false,
        );
        sources.builder_interrupt = self.builder_interrupt;
        let context: Vec<_> = (0..held).collect();
        let mut rest = Vec::new();
        if called == "score" {
            rest.push(arguments.get(7).cloned().unwrap_or(Value::Null));
        }
        rest.push(arguments.get(6).cloned().unwrap_or(Value::Null));
        let sending = self.sending(alias, tokens, called, Vec::new())?;
        let encoder = self.tokenizer(alias, tokens);
        let key = (Key(input.clone()), Key(adjacent.clone()));
        let candidates = RefCell::new(self.pending_trims.remove(&key).unwrap_or_default());
        let count = |pieces: &[split::Piece], cap| {
            let found = candidates.borrow().get(pieces).cloned();
            let value = if let Some(value) = found {
                value
            } else {
                let value = sources
                    .values(pieces, None)
                    .map_err(|fault| token_error(&fault))?;
                candidates
                    .borrow_mut()
                    .insert(pieces.to_vec(), value.clone());
                value
            };
            sending.hosted_candidate(value, &rest, sources.input, cap)
        };
        let part = match self.cut_parts(alias, &sources, &context, |sources, context| {
            split::trim_built(
                sources,
                context,
                encoder.clone(),
                limit,
                text_at(arguments, 3).as_deref() == Some("start"),
                cut_keep_at(arguments, 4),
                &count,
            )
        }) {
            Ok(part) => part,
            Err(fault) => {
                if fault.is_pending() {
                    self.pending_trims.insert(key, candidates.into_inner());
                }
                return Err(fault);
            }
        };
        let value = candidates.into_inner().remove(&part).ok_or_else(|| {
            Fault::error(
                FailureType::Internal,
                "the selected trim candidate was not measured",
            )
        })?;
        if let Value::List(items) = &value {
            check_message_count(self.limits.bounds.max_messages, items.len())?;
        }
        let details = self
            .scan
            .trim_evidence
            .then(|| sources.trimmed(&part, limit))
            .transpose()?;
        self.fitted(
            std::slice::from_ref(&value),
            &Fit::Trimmed(Arc::from(alias), called, counted, details),
        );
        if self.decision.is_some()
            && let Some(details) = details
        {
            self.record_drops(details.chars_dropped);
        }
        Ok(value)
    }

    /// What counts `alias`'s `operation` (`score`, `classify`, `spans` or `complete`) of an
    /// input as the call sends it beside `rest`, its arguments after the input as it sends
    /// them (S-E-24).
    ///
    /// # Errors
    ///
    /// `no_tokens_section` for an alias without a tokenizer.
    fn sending(
        &mut self,
        alias: &str,
        tokens: &AliasTokens,
        operation: &'static str,
        rest: Vec<crate::services::call::Payload>,
    ) -> Result<Sending<'s>, Fault> {
        let counting = match tokens.counter.clone() {
            Some(Counter::Local(tokenizer)) => Counting::Local(tokenizer, tokens.margins),
            Some(counter @ (Counter::Calls | Counter::Remote)) => {
                let source = tokens
                    .source
                    .clone()
                    .expect("an alias that counts declares where");
                let answers = self.answers(alias);
                match counter {
                    Counter::Calls => Counting::Calls(
                        Arc::clone(&self.calls_tokenizer(alias).tokenizer),
                        source,
                        answers,
                    ),
                    _ => Counting::Remote(source, answers),
                }
            }
            None => return Err(no_tokens_section(alias)),
        };
        // A hosted count can request a build before any scheduled model read
        // has synchronized the dispatcher with the current fold.
        if tokens.request.hosts(operation) {
            self.effects.admission_scope(&self.admission_scopes);
        }
        Ok(Sending {
            effects: self.effects,
            scopes: if tokens.request.hosts(operation) {
                SmallVec::from_slice(&self.admission_scopes)
            } else {
                SmallVec::new()
            },
            alias: Arc::from(alias),
            operation,
            request: Arc::clone(&tokens.request),
            spans: tokens
                .spans_builder
                .clone()
                .filter(|_| operation == "spans"),
            counting,
            admit: !self.answers_only(),
            rest,
        })
    }

    /// Records that each of `chunks` fits as `fit` says ([`Fitted`]).
    fn fitted(&self, chunks: &[Value], fit: &Fit) {
        let mut fitted = self.scan.fitted();
        for chunk in chunks {
            if let Value::List(messages) = chunk {
                fitted.insert(fitted_key(messages), (Arc::clone(messages), fit.clone()));
            }
        }
    }

    /// Whether `input` of `alias`'s `operation` is known to fit `limit` without a count: a
    /// chunk the alias's split measured in the form the operation sends, to a size within
    /// `limit`, or a part a trim fitted to the operation's room ([`Fitted`]).
    fn fits(
        &self,
        alias: &str,
        tokens: &AliasTokens,
        operation: &str,
        input: Option<&Value>,
        limit: usize,
    ) -> bool {
        let Some(Value::List(messages)) = input else {
            return false;
        };
        let fitted = self.scan.fitted();
        let Some((held, fit)) = fitted.get(&fitted_key(messages)) else {
            return false;
        };
        if !Arc::ptr_eq(held, messages) {
            return false;
        }
        match fit {
            Fit::Measured(by, form, size) => {
                **by == *alias
                    && *size <= limit
                    && sent_form(tokens, operation).as_ref() == Some(form)
            }
            Fit::Trimmed(by, trimmed_for, counted, _) => {
                *counted && **by == *alias && *trimmed_for == operation
            }
        }
    }

    pub(super) fn model_trim_details(
        &mut self,
        model: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Option<(&'static str, TrimMeasure)>, Fault> {
        let Some(&input) = self.policy.ir().node(model).children.first() else {
            return Ok(None);
        };
        if !matches!(
            self.policy.ir().node(input).op,
            Op::Model {
                operation: TRIM,
                ..
            }
        ) {
            return Ok(None);
        }
        let value = self.value(input, env)?;
        Ok(self.trim_details(&value))
    }

    fn trim_details(&self, input: &Value) -> Option<(&'static str, TrimMeasure)> {
        let Value::List(messages) = input else {
            return None;
        };
        let fitted = self.scan.fitted();
        let (_, Fit::Trimmed(_, operation, _, Some(details))) =
            fitted.get(&fitted_key(messages))?
        else {
            return None;
        };
        Some((*operation, *details))
    }

    /// Prepares a registered classifier before admission (S-E-3). Fails the call whose input holds more than its
    /// `<operation>.input.max_input_tokens` as the call sends it with `context_window_exceeded`,
    /// before it is sent (S-E-24). The input is never cut: a rule fits it with `trim()` or
    /// `split()`. A spans call whose builder renders its input passes the text it sends. A
    /// chunk a split of the alias cut is counted as the split measured it, when the call sends
    /// it in the form the split measured and the split's size is within the limit, and a part
    /// a trim fitted to the operation's room was counted as the call sends it ([`Fitted`]).
    /// Any other input is counted once for the scan's call, which every binding and round
    /// reads ([`Built::counted`](crate::providers::request::Built::counted)).
    pub(super) fn within_input_limit(
        &mut self,
        id: NodeId,
        request: &Request,
        class: Cost,
    ) -> Result<(), Fault> {
        let Effect::Model { alias, operation } = &request.effect;
        let called = short_operation(operation);
        self.check_input_limit(id, request, class, alias, called)
            .map_err(|mut fault| {
                fault.note_model_call(alias, called);
                fault
            })
    }

    fn check_input_limit(
        &mut self,
        id: NodeId,
        request: &Request,
        class: Cost,
        alias: &str,
        called: &'static str,
    ) -> Result<(), Fault> {
        // An alias the policy read no tokens section of sets no limit it counts.
        let Some(tokens) = self.policy.tokens().get(alias).cloned() else {
            return Ok(());
        };
        let hosted = tokens.request.hosts(called);
        let classify = called == "classify" && hosted;
        let limit = tokens.input_limit(called);
        if limit.is_none() && !classify {
            return Ok(());
        }
        // A host builder can add text the split did not measure. Count the built request
        // that will be sent, including a trimmed request with its actual tools and policy.
        if !hosted
            && limit.is_some_and(|limit| {
                self.fits(alias, &tokens, called, request.arguments.first(), limit)
            })
        {
            return Ok(());
        }
        let (key, call) = match self.effects.call(
            request,
            self.input,
            !self.answers_only(),
            &self.admission_scopes,
        ) {
            Some(Err(fault)) if fault.is_pending() => {
                return Err(
                    self.pending_preparation(class, self.plan.schedule.own[id.index()].level)
                );
            }
            Some(Err(fault)) => return Err(fault),
            Some(Ok((key, call))) => (Some(key), call),
            None => (
                None,
                Arc::new(Call::of_provider(
                    request,
                    self.input,
                    tokens.request.hosts("classify"),
                    None,
                    |op| tokens.request.sends_message_parts(op),
                )?),
            ),
        };
        if classify {
            self.note_ask();
            let ready = if let Some(ready) = call.built.request() {
                ready
            } else {
                let Some(built) = self.effects.build(
                    &call,
                    key,
                    &tokens.request,
                    !self.answers_only(),
                    &self.admission_scopes,
                )?
                else {
                    return Err(
                        self.pending_preparation(class, self.plan.schedule.own[id.index()].level)
                    );
                };
                call.built.keep_request(built, false)
            }
            .map_err(|error| {
                Fault::error(FailureType::registered(error.code), error.message(alias))
            })?;
            if ready.text.as_deref() == Some("") {
                return Ok(());
            }
        } else if !hosted && call.empty_classification() {
            return Ok(());
        }
        let Some(limit) = limit else {
            return Ok(());
        };
        // An external input count keeps its paid kind during finder discovery.
        if tokens.counts_by_call() {
            self.require_level(Cost::Paid, self.plan.schedule.remote_tokens.level)?;
        }
        let sent = self.with_token_site(id, |run| {
            run.with_calls(alias, None, |run| {
                run.sending(alias, &tokens, called, Vec::new())?
                    .fits(&call, key, limit)
                    .map_err(|e| fault(alias, &e))
            })
        });
        if class == Cost::Finder
            && !self.answers_only()
            && sent.as_ref().is_err_and(Fault::is_pending)
        {
            self.finder_pending = true;
            self.note_admission_hold();
            self.admission_effects().finder_preflight_pending();
        }
        if !sent? {
            return Err(Fault::error(
                FailureType::ContextWindowExceeded,
                format!(
                    "Inference model '{alias}' has a {called} input over its \
                     {called}.input.max_input_tokens of {limit} tokens, so it was not sent"
                ),
            ));
        }
        Ok(())
    }

    /// What a trim is measured by: the text `operation`'s input builder renders for a
    /// classification or spans read that has one, else the request `operation` sends: a
    /// score as the alias's split measures it, a completion's, or the messages as they are
    /// (S-E-52, S-E-44).
    fn trim_measure(
        &mut self,
        alias: &str,
        tokens: &AliasTokens,
        operation: &str,
    ) -> Result<Measure, Fault> {
        let builder = match operation {
            "compiler_form:model.classify" => tokens.classify_builder.clone(),
            "compiler_form:model.spans" => tokens.spans_builder.clone(),
            _ => None,
        };
        if let Some(builder) = builder {
            if matches!(tokens.counter, Some(Counter::Remote)) {
                return Err(Fault::error(
                    FailureType::TokenCountUnavailable,
                    format!(
                        "Inference model '{alias}' counts tokens only through a tokenize \
                         endpoint, which counts requests, not the text its input builder \
                         '{builder}' renders"
                    ),
                ));
            }
            let tokenizer = self
                .tokenizer(alias, tokens)
                .ok_or_else(|| no_tokens_section(alias))?;
            let spans = operation == "compiler_form:model.spans";
            if let Some(host) = tokens.request.placement_builder(spans) {
                return Ok(Measure::Registered {
                    tokenizer,
                    builder: Arc::clone(host),
                    spans,
                });
            }
            return Ok(Measure::Rendered(tokenizer, builder));
        }
        let sent = sent_form(tokens, short_operation(operation)).ok_or_else(|| {
            Fault::error(
                FailureType::Internal,
                format!("Inference model '{alias}' renders the {operation} input it trims"),
            )
        })?;
        self.measure(alias, tokens, &sent)
    }

    /// A split read only through a slice or an index, built from the end it reads (S-E-51):
    /// the value of index or slice `id`, or `None` when it does not bound a split.
    pub(super) fn bounded_split(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
    ) -> Option<Result<Value, Fault>> {
        if self.settled_only {
            return None;
        }
        let projection = self.plan.bounded_splits[id.index()].as_deref().copied()?;
        let (chunks, rank) = self.with_rank(projection.class, |run| {
            run.token_operation(projection.split, projection.read, env)
        });
        self.rank = self.rank.max(rank);
        if projection.restarts {
            self.note_settled_call(
                id,
                self.plan.schedule.own[projection.split.index()],
                &chunks,
            );
        }
        Some(chunks.map(|chunks| {
            if !projection.indexed {
                return chunks;
            }
            let Value::List(chunks) = chunks else {
                unreachable!("a split is a list of chunks");
            };
            match projection.read {
                // A tail index is present only when the bounded split filled the read.
                Read::Newest(count) if chunks.len() == count => chunks[0].clone(),
                Read::Newest(_) => Value::Missing,
                Read::Oldest(count) => chunks.get(count - 1).cloned().unwrap_or(Value::Missing),
                Read::All => unreachable!("an indexed split reads a bounded number of chunks"),
            }
        }))
    }

    /// A local or host `input_tokens` (S-E-8, S-E-39): a text's text count, or the request
    /// count of what a completion sends for the messages and tools, quoting included (S-E-7),
    /// with the alias's margins. An input of no message makes no count (S-E-3).
    fn input_tokens(
        &mut self,
        alias: &str,
        tokens: &AliasTokens,
        arguments: &[Value],
    ) -> Result<Value, Fault> {
        let local = match tokens.counter.clone() {
            Some(Counter::Local(tokenizer)) => Some(tokenizer),
            _ => None,
        };
        match arguments.first() {
            Some(Value::Text(text)) => {
                if let Some(tokenizer) = &tokens.pinned_tokenizer {
                    let pins = Arc::clone(self.scan.token_pins());
                    let count = crate::tokens::cache::with_scan_pins(&pins, || {
                        tokenizer.block_counts(&[&text.text])
                    })
                    .map_err(|e| fault(alias, &e))?[0];
                    return Ok(Value::Int(Int::Small(as_i64(count))));
                }
                let Some(tokenizer) = &local else {
                    return self.host_text_count(alias, text.text.clone());
                };
                let pins = Arc::clone(self.scan.token_pins());
                let count = crate::tokens::cache::with_scan_pins(&pins, || {
                    tokenizer.rendering_count_with_digest(&text.text, || text.text.digest())
                })
                .map_err(|e| fault(alias, &e))?;
                return Ok(Value::Int(Int::Small(as_i64(count))));
            }
            None | Some(Value::Missing | Value::Null) => return Ok(Value::Missing),
            Some(Value::List(items)) if items.is_empty() => return Ok(Value::Missing),
            Some(_) => {}
        }
        let messages = self.completion_sent(alias, &arguments[0])?;
        if messages.is_empty() {
            return Ok(Value::Missing);
        }
        let tools = match arguments.get(1) {
            Some(Value::Null | Value::Missing) | None => Vec::new(),
            Some(Value::List(items)) => items
                .iter()
                .map(|item| tool_template(&payload(item, self.input)?))
                .collect::<Result<_, _>>()?,
            Some(_) => {
                return Err(Fault::invalid_input(
                    "tools that are not a list of tool definitions",
                ));
            }
        };
        let count = if let Some(tokenizer) = &local {
            let pins = Arc::clone(self.scan.token_pins());
            crate::tokens::cache::with_scan_pins(&pins, || {
                tokenizer.request_count(&messages, &tools, tokens.margins)
            })
            .map_err(|e| fault(alias, &e))?
        } else {
            let texts = request_texts(&messages, &tools).map_err(|e| fault(alias, &e))?;
            let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
            self.host_count(alias, |answers| summed(&answers.counts(&texts)?))?
        };
        Ok(Value::Int(Int::Small(as_i64(count))))
    }

    /// The messages a completion of `input` sends (S-E-7, S-E-8): each message as the request
    /// writes it, content sent as parts kept as its parts, quoted when they end on a turn the
    /// model does not answer.
    fn completion_sent(&self, alias: &str, input: &Value) -> Result<Vec<Template>, Fault> {
        let (_, messages) = self.wire(input, true, false, None)?;
        if messages.is_empty() {
            return Ok(messages);
        }
        crate::template::completion::completion_messages(&messages)
            .map_err(|error| refusal(alias, &error.to_string()))
    }

    /// An explicit text count returns the host's one integer, even above the cap.
    fn host_text_count(&mut self, alias: &str, text: TextBytes) -> Result<Value, Fault> {
        let arguments = vec![
            Value::List(Arc::from([Value::Text(Text::built(text))])),
            Value::Int(Int::Small(HOST_TEXT_COUNT_CAP)),
        ];
        match self.ask_token_call_with(alias, "input_tokens", arguments)? {
            TokenRead::Ready(Value::Json(Json::Array(ref counts), _)) => match counts.as_ref() {
                [Json::Int(count)] if !count.is_negative() => Ok(Value::Int(count.clone())),
                _ => Err(invalid_count(alias)),
            },
            TokenRead::Ready(_) => Err(invalid_count(alias)),
            TokenRead::Waiting(wait) => Err(self.suspend(wait)),
        }
    }

    /// A count the host's tokenizer makes: `read` over the binding's answered counts, asking
    /// for the ones it lacks (S-E-38).
    fn host_count(
        &mut self,
        alias: &str,
        read: impl Fn(&Answers) -> Result<usize, TokenError>,
    ) -> Result<usize, Fault> {
        let answers = self.answers(alias);
        self.with_calls(alias, None, |_| {
            read(&answers).map_err(|e| fault(alias, &e))
        })
    }

    /// Keep the token head when a span reader of this input sends the same request.
    pub(super) fn request_message_head(&self, source: Option<NodeId>, request: &mut Request) {
        let Effect::Model {
            alias,
            operation: "compiler_form:model.classify",
        } = &request.effect
        else {
            return;
        };
        let Some((input, tools)) = request.arguments.split_first() else {
            return;
        };
        let window = match input {
            Value::Text(text) => text
                .text
                .char_window_source()
                .map(|source| (source, &text.text)),
            _ => None,
        };
        let source = window.map_or(source, |(source, _)| Some(source.node));
        let Some(readers) =
            source.and_then(|source| self.effects.message_head_readers(alias, source))
        else {
            return;
        };
        if tools.iter().any(|tool| match tool {
            Value::Missing | Value::Null => false,
            Value::List(items) => !items.is_empty(),
            _ => true,
        }) {
            return;
        }
        if readers.iter().any(|&id| {
            let call = self.policy.ir().node(id);
            let Op::Model { alias: reader, .. } = &call.op else {
                unreachable!("only span calls read message heads")
            };
            let keep = call.span_suffix(self.policy.ir());
            let tokens = &self.policy.tokens()[reader];
            if let Some((source, sent)) = window {
                return match tokens.spans_builder.as_deref() {
                    Some(builder) => {
                        builder == source.builder
                            && self
                                .span_rendering(reader, builder, tokens, &source.input.0, keep)
                                .is_ok_and(|rendered| rendered.is_some_and(|r| r.text == *sent))
                    }
                    None => self
                        .plain_user_text(&source.input.0)
                        .is_some_and(|text| text == *sent),
                };
            }
            let classifier = &self.policy.tokens()[alias];
            if let (None, Some(builder)) = (
                &tokens.spans_builder,
                classifier.classify_builder.as_deref(),
            ) {
                return self.plain_user_text(input).is_some_and(|content| {
                    self.rendered(alias, builder, None, RenderInput::Spans, input)
                        .is_ok_and(|rendered| rendered.is_some_and(|r| r.text == content))
                });
            }
            keep.is_none()
                || tokens.spans_builder.as_deref().is_some_and(|builder| {
                    self.span_rendering(reader, builder, tokens, input, keep)
                        .is_ok_and(|rendered| rendered.is_some_and(|r| r.dropped == 0))
                })
        }) {
            request.arguments.resize(2, Value::Null);
            request.arguments.push(Value::Bool(true));
        }
    }

    fn plain_user_text(&self, input: &Value) -> Option<TextBytes> {
        let message = match input {
            Value::List(items) => match &**items {
                [item] => item,
                _ => return None,
            },
            item => item,
        };
        let crate::services::call::Payload::Message {
            role,
            content,
            links: None,
        } = payload(message, self.input).ok()?
        else {
            return None;
        };
        let multipart = match message {
            Value::Message(index) => self.chat().ok()?.messages[*index].parts.is_some(),
            Value::Built(built) => built.content(self.chat().ok()).ok()?.parts.is_some(),
            _ => false,
        };
        (&*role == "user" && !multipart).then_some(content)
    }

    /// The classification of a token window (S-E-56): every window of its cut in one request,
    /// which every head of the model shares. The request is made once per cut, and the
    /// reply's head column checked once per cut and alias, so reading every window of a cut
    /// costs one pass over it. A cut whose longest window holds more IDs than the alias's
    /// `classify.input.max_input_tokens` is not sent (S-E-24).
    pub(super) fn classify_window(
        &mut self,
        id: NodeId,
        alias: &str,
        window: &Window,
    ) -> Result<Value, Fault> {
        let tokens = self.alias_tokens(alias)?;
        let cut = &window.cut;
        let (request, reply) = self.window_reply(id, alias, &tokens, cut, None)?;
        if let Value::List(column) = &reply {
            // The application selected and validated this head before converting its values.
            return Ok(column[window.index].clone());
        }
        let column = head_column(alias, tokens.class_index, cut, &reply, |accepted| {
            if self.settled_only {
                Ok(())
            } else {
                self.effects
                    .model_reply_read(&request, self.input, accepted)
            }
        })?;
        Ok(Value::Float(column[window.index]))
    }

    pub(super) fn window_reply(
        &mut self,
        id: NodeId,
        alias: &str,
        tokens: &AliasTokens,
        cut: &Arc<WindowCut>,
        threshold: Option<Value>,
    ) -> Result<(Request, Value), Fault> {
        let reader = if threshold.is_some() {
            if tokens.spans_class_index.is_none() {
                return Err(Fault::error(
                    FailureType::Configuration,
                    format!(
                        "Inference model '{alias}' reads token-window spans through spans.output.class_index"
                    ),
                ));
            }
            "spans"
        } else {
            "classify"
        };
        if cut.windowing.is_some() && cut.windowing != tokens.windowing {
            let verb = if threshold.is_some() {
                "reads spans only of windows its own windowing cuts"
            } else {
                "classifies only windows its own windowing cuts"
            };
            return Err(Fault::error(
                FailureType::InvalidInput,
                format!("Inference model '{alias}' {verb}"),
            ));
        }
        if let Some(most) = tokens.input_limit(reader)
            && *cut
                .payload
                .longest
                .get_or_init(|| cut.payload.cut.longest_window())
                > most
        {
            return Err(Fault::error(
                FailureType::ContextWindowExceeded,
                format!(
                    "Inference model '{alias}' has a {reader} input over its \
                     {reader}.input.max_input_tokens of {most} tokens, so it was not sent"
                ),
            ));
        }
        let payload = &cut.payload;
        let native = threshold.is_some() && self.effects.reads_native_window_geometry(alias);
        let windows = if native || self.effects.packed_window_ids(alias) {
            Value::WindowIds(Arc::clone(payload))
        } else {
            Value::Json(payload.written_ids().clone(), Place::Built)
        };
        let mut arguments = vec![
            windows,
            Value::Int(Int::Small(as_i64(cut.text_chars))),
            Value::Int(Int::Small(as_i64(cut.covered_tokens))),
        ];
        let operation = if let Some(threshold) = threshold {
            let (offsets, rendering) = if native {
                (
                    Value::Window(Arc::new(Window {
                        cut: Arc::clone(cut),
                        index: 0,
                    })),
                    Value::Null,
                )
            } else {
                (
                    window_offset_rows(cut).clone(),
                    Value::Text(Text::built(Arc::clone(&cut.rendering))),
                )
            };
            arguments.extend([threshold, offsets, rendering]);
            "window_spans"
        } else {
            if self.effects.keeps_window_head(alias, cut.input) {
                arguments.push(Value::Bool(true));
            }
            "classify_windows"
        };
        let request = Request {
            effect: Effect::Model {
                alias: alias.to_owned(),
                operation,
            },
            arguments,
        };
        if !self.settled_only {
            self.effects.window_read(alias, cut);
        }
        let reply = super::unrefused(self.asked(id, Cost::Paid, &request)?, &request.effect)?;
        Ok((request, reply))
    }
}

impl WindowReadSource {
    /// Count readable content once without opening a message's tool calls or media.
    pub(crate) fn chars(&self, input: &Input) -> usize {
        *self
            .chars
            .get_or_init(|| source_chars(input, chat_of(input).ok(), &self.value))
    }
}

fn source_chars(
    input: &Input,
    chat: Option<&crate::services::conversation::Chat>,
    value: &Value,
) -> usize {
    match value {
        Value::List(values) => values
            .iter()
            .map(|value| source_chars(input, chat, value))
            .sum(),
        Value::Message(index) => chat
            .map(|chat| &chat.messages[*index])
            .filter(|message| message.unreadable.is_none())
            .and_then(|message| message.content.as_ref().ok())
            .map_or(0, |content| content.text.char_count()),
        Value::Built(message) if message.unreadable.is_none() => message
            .content(chat)
            .map_or(0, |content| content.text.text.char_count()),
        Value::Text(text) => text.text.char_count(),
        Value::Item(section, index) => {
            let Some(Part::Present(data)) = input.sections.get(&**section) else {
                return 0;
            };
            crate::engine::call::item_contents(data, *index)
                .map(|(_, text)| text.char_count())
                .sum()
        }
        _ => 0,
    }
}

/// A window cut's character offsets for a token-head decoder, built once per cut.
fn window_offset_rows(cut: &WindowCut) -> &Value {
    cut.payload.decoder_offsets.get_or_init(|| {
        let offsets = cut
            .window_offsets()
            .map(|row| {
                Json::Array(
                    row.flat_map(|(start, end)| {
                        [start, end].map(|point| Json::Int(Int::Small(as_i64(point))))
                    })
                    .collect(),
                )
            })
            .collect();
        Value::Json(Json::Array(offsets), crate::services::value::Place::Built)
    })
}

/// The head column `class_index` of a cut's window classification `reply`, checked once for
/// the cut and alias: every window's row holds the head, in [0, 1], as Quarry's
/// `_head_scores` reads it. Settlement has checked the whole reply.
fn head_column(
    alias: &str,
    class_index: usize,
    cut: &WindowCut,
    reply: &Value,
    record: impl FnOnce(bool) -> Result<(), Fault>,
) -> Result<Arc<[f64]>, Fault> {
    let mut heads = cut
        .heads
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, _, column)) = heads
        .iter()
        .find(|(of, read, _)| &**of == alias && Key(read.clone()) == Key(reply.clone()))
    {
        let column = column.clone();
        drop(heads);
        record(column.is_ok())?;
        return column;
    }
    let invalid = |cause: String| {
        Fault::error(
            FailureType::InvalidOutput,
            format!("Inference model '{alias}' {cause}"),
        )
    };
    let column = (|| {
        let rows = match reply {
            Value::Json(Json::Array(rows), _) if rows.len() == cut.window_lengths().len() => rows,
            Value::Json(Json::Array(rows), _) => {
                return Err(invalid(format!(
                    "returned {} classifier results for {} windows",
                    rows.len(),
                    cut.window_lengths().len()
                )));
            }
            _ => {
                return Err(invalid(
                    "returned a window classification that is not lists of numbers".to_owned(),
                ));
            }
        };
        let mut column = Vec::with_capacity(rows.len());
        for row in rows.iter() {
            let Json::Array(row) = row else {
                return Err(invalid(
                    "returned a classifier chunk without probabilities".to_owned(),
                ));
            };
            let head = match row.get(class_index) {
                Some(Json::Float(x)) => *x,
                Some(Json::Int(n)) => n.to_f64(),
                Some(_) => {
                    return Err(invalid(
                        "returned a Classifier probability that is not a number".to_owned(),
                    ));
                }
                None => {
                    return Err(invalid(format!(
                        "has no classifier head {class_index}: its result has {} classes",
                        row.len()
                    )));
                }
            };
            column.push(head);
        }
        if column.iter().any(|p| !(0.0..=1.0).contains(p)) {
            return Err(invalid(
                "returned a Classifier probability outside [0, 1]".to_owned(),
            ));
        }
        Ok(Arc::<[f64]>::from(column))
    })();
    heads.push((Arc::from(alias), reply.clone(), column.clone()));
    drop(heads);
    record(column.is_ok())?;
    column
}

/// The code points of `text`, of `length` code points, each of its character windows covers
/// (S-E-60), from the coverage start.
fn char_window_ranges(
    text: &str,
    length: usize,
    coverage: Coverage<'_>,
    windowing: crate::tokens::alias::Windows,
    most: Option<usize>,
) -> Result<Vec<(usize, usize)>, TokenError> {
    let coverage_start = match coverage {
        Coverage::All => 0,
        Coverage::LastMessage(Context::Prefix(end)) | Coverage::LastTurn(end) => {
            text[..end].chars().count()
        }
        Coverage::LastMessage(Context::Text(context)) => context.chars().count(),
    };
    windows::char_windows(
        windowing.cutter,
        length,
        coverage_start,
        windowing.size,
        windowing.overlap,
        most,
    )
}

/// The `keep_last=` of a `token_windows` call (S-E-60): `None` when the rule passes none.
fn keep_last(alias: &str, argument: Option<&Value>) -> Result<Option<usize>, Fault> {
    match argument {
        None | Some(Value::Missing | Value::Null) => Ok(None),
        Some(value)
            if let Some(Int::Small(n)) = value.as_int()
                && *n >= 1 =>
        {
            Ok(Some(usize::try_from(*n).unwrap_or(usize::MAX)))
        }
        // An integer past `i64` keeps every token when it is positive.
        Some(value)
            if let Some(n @ Int::Big(_)) = value.as_int()
                && !n.text().starts_with('-') =>
        {
            Ok(Some(usize::MAX))
        }
        Some(other) => Err(Fault::invalid_input(format!(
            "Inference model '{alias}' cannot cut token windows: keep_last must be an integer \
             of at least 1, got {}",
            other
                .scalar_text()
                .unwrap_or_else(|| Arc::from("a value that is not a number"))
        ))),
    }
}

fn invalid_count(alias: &str) -> Fault {
    Fault::error(
        FailureType::InvalidOutput,
        format!(
            "Inference model '{alias}' returned a token count that is not a non-negative integer"
        ),
    )
}

/// A tool definition as a chat template reads it, its keys in the order a request writes
/// them.
fn tool_template(tool: &crate::services::call::Payload) -> Result<Template, Fault> {
    let crate::services::call::Payload::Tool {
        kind,
        name,
        description,
        parameters,
    } = tool
    else {
        return Err(Fault::invalid_input("tools that are not tool definitions"));
    };
    let mut function = vec![("name", Template::from(&**name))];
    if let Some(description) = description {
        function.push(("description", Template::from(&**description)));
    }
    if let Some(parameters) = parameters {
        function.push(("parameters", json_template(parameters)?));
    }
    Ok(Template::from_pairs([
        ("type", Template::from(&**kind)),
        ("function", Template::from_pairs(function)),
    ]))
}

/// The sum of a request's text counts; a sum past the integer range is a reply no count can
/// be (S-E-26).
fn summed(counts: &[usize]) -> Result<usize, TokenError> {
    counts
        .iter()
        .try_fold(0usize, |sum, count| sum.checked_add(*count))
        .ok_or_else(|| {
            TokenError::new(
                "invalid_output",
                "returned token counts whose sum is past the integer range",
            )
        })
}
