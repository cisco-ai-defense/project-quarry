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

//! `split` and `trim` (S-E-43 to S-E-54): chunks filled with whole messages while the next
//! fits, a message over the limit cut inside into the longest pieces that fit (S-E-46), each
//! chunk measured as the alias sends it (S-E-44), and a slice of a split always that slice of
//! the whole split, built from the end it reads, counting only the messages it reaches
//! (S-E-51). Whole-split plans and each inside cut's result are kept across scans as spare cut
//! entries (PM-93, PM-98), so a later turn of a growing conversation recounts only its new end.

use std::borrow::Cow;
use std::cell::{Cell, OnceCell, RefCell, RefMut};
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use minijinja::value::{Value, ValueKind};

use super::remote::{
    CountSource, RemoteCounter, remote_request_count_up_to, remote_request_count_up_to_scoped,
};
use super::tokenizer::{Encoding, LocalTokenizer, Margins};
use super::windows::{ExactTail, TailTokenStarts, escaped_head, head_token_end, tail_token_starts};
use super::{
    AT_ONCE_BYTES, CoverMemo, PointIndex, TokenError, at_once, cache, parallel, pooled, waited,
};
use crate::eval::value::TextBytes;
use crate::extension::builders::TextBuilder;
use crate::foundation::key_hash::KeyHasher;
use crate::foundation::key_hash::text_digest;
use crate::template::builders::{self, Builders, Fence, Rendering};
use crate::template::completion::{self, completion_messages};

mod ranks;
mod shared;
pub(super) use ranks::Boundaries;
use ranks::{Marks, Positions};
use shared::{SharedWholeWirePlan, SharedWirePlan, shared_local_plan};

/// Python reuses an aligned encoding for tail fits at this many source code points.
const TAIL_ALIGNMENT_CHARS: usize = 1 << 16;

/// Where a split anchors its full chunks (S-E-43).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Anchor {
    /// Full chunks from the start; the last holds what is left.
    Start,
    /// Full chunks from the end; the first holds what is left.
    End,
    /// The start chunks, what is left replaced by one full chunk ending with the input.
    Hybrid,
}

/// `cut_keep` (S-E-49).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutKeep {
    /// The room the newest whole messages leave stays empty.
    None,
    /// The room is filled with the longest start of the next older message.
    Start,
    /// The room can hold the end of an older message that exceeds the limit on its own.
    Default,
}

/// One message a split reads: its role, its text, and its wire form for a request measure,
/// borrowed from the conversation.
#[derive(Clone, Debug)]
pub struct SplitMessage<'m> {
    /// The role.
    pub role: &'m str,
    /// The content's text: its text parts joined.
    pub text: &'m str,
    /// Whether it can be cut inside (S-E-45): its text, and, for a measure that sends calls as
    /// text ([`Measure::cuts_calls`]), its calls' argument texts after it.
    pub cuttable: bool,
    /// The message as a request sends it.
    pub wire: Value,
}

/// A lazy message source for [`split_with`] (S-E-51): the cutter asks only for the messages it
/// reaches and builds each reached message once.
pub trait SplitMessages {
    /// Total number of messages in the input, context included.
    fn len(&self) -> usize;

    /// Whether the input holds no messages.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reads message `index` on demand: its role, text, cuttability, and wire form.
    ///
    /// # Errors
    ///
    /// Returns a [`TokenError`] if preparing or validating the reached message fails.
    fn message(&self, index: usize) -> Result<SplitMessage<'_>, TokenError>;

    /// Renders the wire form of a trim candidate through its registered builder.
    ///
    /// # Errors
    ///
    /// The source cannot run the builder, or the callback fails.
    fn render_registered(
        &self,
        _builder: &Arc<dyn TextBuilder>,
        _messages: &[Value],
        _spans: bool,
    ) -> Result<String, TokenError> {
        Err(TokenError::configuration(
            "the message source cannot run registered text builders",
        ))
    }

    /// Storage for an already-read message's cut text, when the source shares it with the cutter.
    fn cut_text(&self, _index: usize, _cuts_calls: bool) -> Option<&OnceCell<CutText>> {
        None
    }

    /// The text owner for a reached message, when the source retains it.
    fn text_owner(&self, _index: usize) -> Option<&TextBytes> {
        None
    }
}

impl SplitMessages for &[SplitMessage<'_>] {
    fn len(&self) -> usize {
        <[SplitMessage<'_>]>::len(self)
    }

    fn message(&self, index: usize) -> Result<SplitMessage<'_>, TokenError> {
        Ok(self[index].clone())
    }
}

fn plan_bytes(chunks: &Vec<Vec<Piece>>) -> u64 {
    use crate::foundation::vec_bytes;
    vec_bytes(chunks) + chunks.iter().map(vec_bytes).sum::<u64>()
}

/// A piece of an input message: its index and the code-point range of its text it holds; a
/// whole message holds `0..len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Piece {
    /// The input message's index.
    pub message: usize,
    /// First code point.
    pub start: usize,
    /// End code point.
    pub end: usize,
    /// A projected piece can cover the same text as the original wire message.
    pub projected: bool,
}

use crate::extension::{Fit, RecordPlan, Render, Separator};

/// A validated record plan with its evidence boundary resolved.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct TextForm {
    plan: RecordPlan<String>,
    boundary: String,
}

impl TextForm {
    /// Bind an adapter's operations to its alias.
    /// # Errors
    /// Incompatible operations or a missing evidence boundary.
    pub fn bind(plan: RecordPlan<String>, boundary: String) -> Result<Self, TokenError> {
        plan.validate().map_err(TokenError::configuration)?;
        if matches!(plan.render, Render::Evidence) && boundary.is_empty() {
            return Err(TokenError::configuration("missing evidence boundary"));
        }
        Ok(Self { plan, boundary })
    }
    /// The standalone `constitution_pair` builder's public evidence operation.
    #[must_use]
    pub fn evidence(boundary: String) -> Self {
        Self {
            plan: RecordPlan {
                render: Render::Evidence,
                skip_empty: false,
                separator: Separator::Between("\n".to_owned()),
                after_space: false,
                fit: Fit::Ranked,
            },
            boundary,
        }
    }
    pub(crate) fn wire(&self) -> bool {
        matches!(self.plan.render, Render::Evidence)
    }
    fn between(&self) -> bool {
        matches!(self.plan.separator, Separator::Between(_))
    }
    fn ranked(&self) -> bool {
        self.plan.fit == Fit::Ranked
    }
    fn stable_json(&self) -> bool {
        self.ranked() && !self.wire()
    }
    fn escaped(&self) -> Option<(&str, usize)> {
        match (&self.plan.separator, self.plan.fit) {
            (Separator::Each(text), Fit::Escaped(n)) => Some((text, usize::from(n))),
            _ => None,
        }
    }
    fn tag(&self) -> Vec<u8> {
        serde_json::to_vec(self).expect("serializable record operations")
    }
}

/// How a chunk's messages become the request a request measure counts (S-E-44).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RequestForm {
    /// The messages as they are: a registered score builder, an alias that only classifies.
    Wire,
    /// `constitution`: each message as the user message of evidence it sends, with the
    /// boundary's tags removed. Holds the alias's boundary.
    Evidence(String),
    /// A completion request (S-E-7): quoted when the messages end on a turn the model does
    /// not answer.
    Completion,
}

/// What a chunk is measured by (S-E-44).
#[derive(Clone)]
pub enum Measure {
    /// The sum of the messages' blocks as a text builder writes them.
    Texts(Arc<LocalTokenizer>, TextForm),
    /// The chunk's messages as one request of `form`, with `margins`; for the `constitution`
    /// and completion forms, the sum of each message's own request count, with the framing
    /// paid once (S-E-44).
    Request(Arc<LocalTokenizer>, Margins, RequestForm),
    /// The chunk's messages as one request of `form`, each count a call of the alias: its
    /// tokenize endpoint's, the host's or an application adapter's (S-E-38, S-E-50), and
    /// summed as [`Measure::Request`] sums them. A message is cut inside with the encoder,
    /// the tokenizer the alias's encodings are calls of; a tokenize endpoint returns no
    /// positions, so without one such a split cuts between messages only.
    Remote(
        CountSource,
        Arc<dyn RemoteCounter + Send + Sync>,
        RequestForm,
        Option<Arc<LocalTokenizer>>,
    ),
    /// The text a built-in text builder renders for the chunk's messages, counted whole: a
    /// classify or spans input builder, for a trim measured as its operation sends its input
    /// (S-E-52).
    Rendered(Arc<LocalTokenizer>, String),
    /// A registered builder's complete request for the part, as the call sends it.
    Built(BuiltMeasure),
    /// As [`Measure::Rendered`], using the host's text builder and its wire messages.
    Registered {
        /// The tokenizer counting the rendering.
        tokenizer: Arc<LocalTokenizer>,
        /// The host callback producing the text.
        builder: Arc<dyn TextBuilder>,
        /// Whether the call reads a placed spans rendering.
        spans: bool,
    },
}

/// The encoder of a registered builder's trim, when its counter can encode text.
#[derive(Clone, Debug)]
pub struct BuiltMeasure(Option<Arc<LocalTokenizer>>);

type BuiltCount<'m> = &'m dyn Fn(&[Piece], usize) -> Result<usize, TokenError>;

impl std::fmt::Debug for Measure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Measure::Texts(t, form) => f.debug_tuple("Texts").field(t).field(form).finish(),
            Measure::Request(t, margins, form) => f
                .debug_tuple("Request")
                .field(t)
                .field(margins)
                .field(form)
                .finish(),
            Measure::Remote(source, _, form, _) => {
                f.debug_tuple("Remote").field(source).field(form).finish()
            }
            Measure::Built(t) => f.debug_tuple("Built").field(t).finish(),
            Measure::Rendered(t, builder) => {
                f.debug_tuple("Rendered").field(t).field(builder).finish()
            }
            Measure::Registered {
                tokenizer: t,
                builder,
                spans,
            } => f
                .debug_tuple("Registered")
                .field(t)
                .field(&builder.identity())
                .field(spans)
                .finish(),
        }
    }
}

impl Measure {
    /// Whether the score builder sends calls as text (`constitution`, `constitution_pair`):
    /// then a piece cuts a message's text and then its calls' argument texts, in order, and
    /// holds the part of each call's `raw_arguments` it reaches, with the call's name and ID
    /// (S-E-45).
    #[must_use]
    pub fn cuts_calls(&self) -> bool {
        if let Measure::Texts(_, form) = self {
            return form.wire();
        }
        matches!(
            self,
            Measure::Request(_, _, RequestForm::Evidence(_))
                | Measure::Remote(_, _, RequestForm::Evidence(_), _)
        )
    }

    /// Wire text counts on the host are additive across messages.
    fn host_wire(&self) -> bool {
        matches!(
            self,
            Measure::Remote(CountSource::Host, counter, RequestForm::Wire, _)
                if counter.counts_texts()
        )
    }

    fn is_capped(&self) -> bool {
        match self {
            Measure::Remote(source, ..) => *source == CountSource::Host,
            _ => true,
        }
    }

    /// Whether a chunk is measured by its pieces' own request counts, summed with the framing
    /// it pays once, as Quarry measures it (S-E-44, PM-100): `constitution`'s evidence
    /// messages and a completion request, counted locally or remotely. Such a chunk must also
    /// fit as its request is sent.
    fn sums(&self) -> bool {
        matches!(
            self,
            Measure::Request(_, _, RequestForm::Evidence(_) | RequestForm::Completion)
                | Measure::Remote(_, _, RequestForm::Evidence(_) | RequestForm::Completion, _)
        )
    }
}

/// A builder failure as a token error: its `configuration:` or `invalid_input:` prefix names
/// the type, `invalid_input` otherwise.
fn builder_error(message: impl std::fmt::Display) -> TokenError {
    let message = message.to_string();
    if message.contains("configuration:") {
        TokenError::configuration(message)
    } else {
        TokenError::invalid_input(message)
    }
}

/// The request a request measure counts for a chunk's wire messages.
fn request(form: &RequestForm, wire: Vec<Value>) -> Result<Vec<Value>, TokenError> {
    match form {
        RequestForm::Wire => Ok(wire),
        RequestForm::Completion => completion_messages(&wire).map_err(builder_error),
        RequestForm::Evidence(boundary) => {
            let context = Value::from_pairs([
                ("messages", Value::from(wire)),
                ("boundary", Value::from(boundary.as_str())),
            ]);
            match Builders::shared()
                .render(builders::EVIDENCE, context)
                .map_err(builder_error)?
            {
                Rendering::Messages(messages) => Ok(messages),
                // No evidence message: the chunk sends nothing.
                Rendering::Text(..) => Ok(Vec::new()),
            }
        }
    }
}

/// A `constitution_pair` boundary's four fence tags.
fn pair_fence(boundary: &str) -> Result<Arc<Fence>, TokenError> {
    Fence::cached(&[
        format!("<CONSTITUTION-{boundary}>"),
        format!("</CONSTITUTION-{boundary}>"),
        format!("<CONVERSATION-{boundary}>"),
        format!("</CONVERSATION-{boundary}>"),
    ])
    .map_err(builder_error)
}

/// A split's arguments.
#[derive(Clone, Copy, Debug)]
pub struct SplitSettings {
    /// The limit, at least 1.
    pub limit: usize,
    /// `overlap=` tokens (S-E-47).
    pub overlap: usize,
    /// `from=`.
    pub anchor: Anchor,
    /// `cut_keep=`, `from="end"` only.
    pub cut_keep: CutKeep,
    /// `max_comprehension_size` when enforced (S-E-50).
    pub most: Option<usize>,
}

/// Which chunks a read reaches (S-E-51): all, the newest `k` (`[-k:]`), or the oldest `k`
/// (`[:k]`); `k = 0` reads none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Read {
    /// The whole split.
    All,
    /// The newest chunks.
    Newest(usize),
    /// The oldest chunks.
    Oldest(usize),
}

/// A split: its chunks in conversation order, each its context indexes then its pieces, and
/// the measurements each inside cut made (a benchmark target of 8, never a failure).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Split {
    /// The chunks.
    pub chunks: Vec<Vec<Piece>>,
    /// Measurements per inside cut.
    pub measurements: Vec<usize>,
}

fn escaped_record(role: &str, text: &str) -> String {
    let mut out = String::from("{\"role\": ");
    crate::template::pyjson::write_str(role, false, &mut out);
    out.push_str(", \"content\": ");
    crate::template::pyjson::write_str(text, false, &mut out);
    out.push('}');
    out
}

/// Which end of a piece its candidates move: the end of a start piece `[fixed, b)`, or the
/// start of an end piece `[a, fixed)`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Start,
    End,
}

/// The stable part of a counted JSON block and the room left for the changing part.
struct StableFit<'a> {
    tokenizer: &'a LocalTokenizer,
    reference: String,
    seam: usize,
    side: Side,
    stable: usize,
    room: usize,
}

impl StableFit<'_> {
    /// Check the shared part and both ASCII symbols at the seam. A fence removed by the
    /// rendering or a changed symbol beside the cut can invalidate the shared part.
    fn changing<'t>(&self, block: &'t str) -> Option<&'t str> {
        match self.side {
            Side::Start => block
                .strip_prefix(&self.reference[..=self.seam])
                .map(|_| &block[self.seam..]),
            Side::End => block
                .strip_suffix(&self.reference[self.seam - 1..])
                .map(|prefix| &block[..=prefix.len()]),
        }
    }
}

/// One inside cut (S-E-46) as its cache key reads it, before its candidates are listed: the
/// message, the end of the piece that stays (`fixed`), which side moves, which of the
/// message's boundary lists the candidates come from (0 whitespace, 1 all), the bound they
/// pass (a start piece's candidates end after it, an end piece's start before it; none for
/// the whole list) and `extra`, the longest candidate.
#[derive(Clone, Copy)]
struct Cut {
    message: usize,
    fixed: usize,
    side: Side,
    list: u8,
    bound: Option<usize>,
    extra: Option<usize>,
}

/// The candidates of one cut (S-E-46), ranked shortest first: ascending positions for a start
/// piece and descending ones for an end piece, then `extra`, the longest.
struct Candidates<'c> {
    message: usize,
    fixed: usize,
    side: Side,
    positions: &'c Positions,
    ranks: Range<usize>,
    extra: Option<usize>,
    /// The source code point at the start of a partial suffix encoding.
    origin: usize,
}

impl Candidates<'_> {
    fn len(&self) -> usize {
        self.ranks.len() + usize::from(self.extra.is_some())
    }

    fn piece(&self, rank: usize) -> Piece {
        let count = self.ranks.len();
        let position = if rank < count {
            match self.side {
                Side::Start => self.origin + self.positions.at(self.ranks.start + rank),
                Side::End => self.origin + self.positions.at(self.ranks.end - 1 - rank),
            }
        } else {
            self.extra.unwrap_or(self.fixed)
        };
        match self.side {
            Side::Start => Piece {
                message: self.message,
                start: self.fixed,
                end: position,
                projected: true,
            },
            Side::End => Piece {
                message: self.message,
                start: position,
                end: self.fixed,
                projected: true,
            },
        }
    }
}

/// Python's whitespace for a piece's overlap (`" \n\t"`).
fn overlap_space(c: char) -> bool {
    matches!(c, ' ' | '\n' | '\t')
}

struct LoadedMessage<'a> {
    message: SplitMessage<'a>,
    digest: OnceLock<cache::Key>,
    wire_digest: OnceCell<[u8; 33]>,
}

struct Splitter<'a> {
    messages: &'a dyn SplitMessages,
    /// Reached messages cached after their first read so [`SplitMessages::message`] runs at
    /// most once per message and metadata reads borrow without cloning `wire`.
    loaded: Vec<OnceCell<LoadedMessage<'a>>>,
    fence: OnceCell<Arc<Fence>>,
    context: &'a [usize],
    measure: &'a Measure,
    built: Option<BuiltCount<'a>>,
    settings: SplitSettings,
    /// The rule's output message bound. A provisional request can exceed it while fitting.
    max_output_messages: Option<u64>,
    encodings: RefCell<HashMap<usize, Arc<Encoding>>>,
    boundaries: RefCell<HashMap<usize, Arc<Boundaries>>>,
    /// Per cut message, the code points where a whitespace run starts, for overlaps (S-E-47).
    spaces: RefCell<HashMap<usize, Arc<Vec<usize>>>>,
    /// Each piece's block count under a text measure, so a growing chunk is summed, not
    /// recounted.
    piece_counts: RefCell<HashMap<Piece, Option<usize>>>,
    /// A one-message fit may render the whole block before falling back to counting it.
    single_block: Option<(Piece, Option<String>)>,
    /// A bounded escaped-body split counts each reached group as one host request.
    grouped_counter: Option<&'a super::answered::Answers>,
    /// Per message cut from the end, where its last end piece starts, so a piece with an
    /// overlap always moves the cut back.
    end_floor: RefCell<HashMap<usize, usize>>,
    measurements: RefCell<Vec<usize>>,
    /// A text form's separator count, counted once.
    separator: OnceCell<usize>,
    /// Each piece's evidence message under the `constitution` form, rendered once.
    evidence: RefCell<HashMap<Piece, Vec<Value>>>,
    /// Each piece's quoted parts under the completion form, written once, so a growing chunk
    /// quotes only its new message.
    quoted: RefCell<HashMap<Piece, Vec<Value>>>,
    /// Cut text of each reached message whose source does not retain it.
    cut_texts: OnceCell<Vec<OnceCell<CutText>>>,
    /// The room a chunk is fitted to: the limit, or less while a summed measure's newest chunk
    /// is built again to fit its request as sent ([`Splitter::newest_chunk`]).
    room: Cell<usize>,
    /// Whole wire walks can batch the next block once they reach it. The chunk bound
    /// limits the number of messages in the speculative batch.
    host_chunks_left: Cell<Option<usize>>,
    host_block: Cell<Option<usize>>,
    host_wire_plan: bool,
    read: Read,
    restored_wire_cut: Cell<bool>,
    wire_cuts: RefCell<HashMap<crate::services::call::CallKey, shared::WireCutFamily>>,
    /// Under a summed measure, each piece's count as its own request, and whether it is exact
    /// (else a lower bound past the cap it was counted to).
    alone: RefCell<HashMap<Piece, (usize, bool)>>,
    /// A summed measure's framing, measured once ([`Splitter::framing`]).
    framing: OnceCell<i128>,
    /// The context's count as one request, under a summed measure.
    context_count: OnceCell<usize>,
    /// The last chunk a summed measure sized exactly, and its size: a chunk that grows by one
    /// piece at either end is sized from it, with a running total while
    /// it packs, so packing a chunk of n pieces reads n counts, not n squared.
    last_sum: RefCell<Option<(Vec<Piece>, i128)>>,
    /// Under a summed measure, the counts of requests of more than one piece as they are sent
    /// (the framing's pair, a chunk's check as sent), and whether each is exact (else a lower
    /// bound past the cap it was counted to), so one request is counted once a split; a remote
    /// count is a call of the alias.
    sent_counts: RefCell<HashMap<Vec<Piece>, (usize, bool)>>,
    /// Which blocks the measurements under way expect over the room, if any: each such
    /// measurement first bounds its largest uncounted block by the cover proof (S-E-44).
    proving: Cell<Option<Proving>>,
    /// The cover proof's memos, one for each kind of block it bounds, whose blocks share their
    /// start or their end with the kind's last block.
    rest_cover: RefCell<CoverMemo>,
    candidate_cover: RefCell<CoverMemo>,
    /// Whether piece-scoped remote count caching is enabled (disabled for synthetic probes).
    cache_pieces: bool,
    classifier_trim: bool,
}

/// What lies before a chunk built from the end: either an unread older message index, or a
/// remaining prefix of a message already read.
#[derive(Clone, Copy)]
enum Before {
    Whole(usize),
    Piece(Piece),
    Tail { whole: Piece, kept: Piece },
}

/// The blocks a measurement expects over the room, which the cover proof (S-E-44) bounds
/// before anything is encoded: the rest of a message being cut, checked before its next piece
/// is cut, and a cut's candidates whose estimates are over the room.
#[derive(Clone, Copy)]
enum Proving {
    Rest,
    Candidates,
}

impl<'a> Splitter<'a> {
    fn new(
        messages: &'a dyn SplitMessages,
        context: &'a [usize],
        measure: &'a Measure,
        settings: SplitSettings,
    ) -> Splitter<'a> {
        let count = messages.len();
        Splitter {
            messages,
            fence: OnceCell::new(),
            loaded: (0..count).map(|_| OnceCell::new()).collect(),
            context,
            measure,
            built: None,
            settings,
            max_output_messages: None,
            encodings: RefCell::new(HashMap::new()),
            boundaries: RefCell::new(HashMap::new()),
            spaces: RefCell::new(HashMap::new()),
            piece_counts: RefCell::new(HashMap::new()),
            single_block: None,
            grouped_counter: None,
            end_floor: RefCell::new(HashMap::new()),
            measurements: RefCell::new(Vec::new()),
            separator: OnceCell::new(),
            evidence: RefCell::new(HashMap::new()),
            quoted: RefCell::new(HashMap::new()),
            cut_texts: OnceCell::new(),
            room: Cell::new(settings.limit),
            host_chunks_left: Cell::new(None),
            host_block: Cell::new(None),
            host_wire_plan: false,
            read: Read::All,
            restored_wire_cut: Cell::new(false),
            wire_cuts: RefCell::default(),
            alone: RefCell::new(HashMap::new()),
            framing: OnceCell::new(),
            context_count: OnceCell::new(),
            last_sum: RefCell::new(None),
            sent_counts: RefCell::new(HashMap::new()),
            proving: Cell::new(None),
            rest_cover: RefCell::new(CoverMemo::default()),
            candidate_cover: RefCell::new(CoverMemo::default()),
            cache_pieces: true,
            classifier_trim: false,
        }
    }

    fn without_piece_cache(mut self) -> Self {
        self.cache_pieces = false;
        self
    }

    /// Reads message `message` from the source on demand, caching it so each reached message
    /// is read at most once and metadata reads borrow directly without cloning `wire`.
    fn load(&self, message: usize) -> Result<&SplitMessage<'a>, TokenError> {
        let cell = &self.loaded[message];
        if let Some(found) = cell.get() {
            return Ok(&found.message);
        }
        let loaded = self.messages.message(message)?;
        Ok(&cell
            .get_or_init(|| LoadedMessage {
                message: loaded,
                digest: OnceLock::new(),
                wire_digest: OnceCell::new(),
            })
            .message)
    }

    fn source_digest(&self, message: usize) -> &cache::Key {
        let loaded = self.loaded[message].get().expect("the source was read");
        if let Some(owner) = self
            .messages
            .text_owner(message)
            .filter(|owner| std::ptr::eq(&raw const ***owner, loaded.message.text))
        {
            return owner.digest_ref();
        }
        loaded
            .digest
            .get_or_init(|| text_digest(loaded.message.text))
    }

    fn cut_digest(&self, message: usize, cut: &CutText) -> cache::Key {
        *match &cut.joined {
            Some(joined) => cut.digest.get_or_init(|| {
                let loaded = self.loaded[message].get().expect("the source was read");
                let content = loaded.message.text.as_bytes();
                let mut hash = KeyHasher::new();
                hash.update(content);
                hash.update(&joined.as_bytes()[content.len()..]);
                hash.finish()
            }),
            None => self.source_digest(message),
        }
    }

    fn cut_source(&self, message: usize) -> Result<(&str, &CutText), TokenError> {
        let source = self.load(message)?;
        let calls = self.measure.cuts_calls();
        let cut = self.messages.cut_text(message, calls).unwrap_or_else(|| {
            &self
                .cut_texts
                .get_or_init(|| (0..self.loaded.len()).map(|_| OnceCell::new()).collect())[message]
        });
        Ok((
            source.text,
            cut.get_or_init(|| {
                let points = self
                    .messages
                    .text_owner(message)
                    .filter(|owner| std::ptr::eq(&raw const ***owner, source.text))
                    .and_then(TextBytes::input_points);
                CutText::new(source.text, &source.wire, calls, points)
            }),
        ))
    }

    fn cut_text(&self, message: usize) -> Result<&str, TokenError> {
        let (content, cut) = self.cut_source(message)?;
        Ok(cut.text(content))
    }

    fn indexed(&self, message: usize) -> Result<(&str, &PointIndex), TokenError> {
        let (content, cut) = self.cut_source(message)?;
        Ok(cut.indexed(content))
    }

    fn length(&self, message: usize) -> Result<usize, TokenError> {
        Ok(self.indexed(message)?.1.len())
    }

    fn text(&self, piece: &Piece) -> Result<&str, TokenError> {
        let (text, points) = self.indexed(piece.message)?;
        Ok(&text[points.byte(text, piece.start)..points.byte(text, piece.end)])
    }

    /// The input message before `message` that the context does not hold.
    fn previous(&self, message: usize) -> Option<usize> {
        (0..message).rev().find(|m| !self.context.contains(m))
    }

    fn whole(&self, message: usize) -> Result<Piece, TokenError> {
        Ok(Piece {
            message,
            start: 0,
            end: self.length(message)?,
            projected: false,
        })
    }

    /// A text form's block of one piece, or None when the form sends nothing for it.
    fn block(&self, form: &TextForm, piece: &Piece) -> Result<Option<Cow<'_, str>>, TokenError> {
        if let Some((whole, block)) = &self.single_block
            && whole == piece
        {
            return Ok(block.as_deref().map(Cow::Borrowed));
        }
        self.render_block(form, piece)
            .map(|block| block.map(Cow::Owned))
    }

    fn render_block(&self, form: &TextForm, piece: &Piece) -> Result<Option<String>, TokenError> {
        let role = self.load(piece.message)?.role;
        let text = self.text(piece)?;
        if form.plan.skip_empty && (role.is_empty() || text.is_empty()) {
            return Ok(None);
        }
        Ok(match &form.plan.render {
            Render::Strip(tag) => {
                let fence = if let Some(fence) = self.fence.get() {
                    fence
                } else {
                    let compiled = Fence::cached(&[format!("<{tag}>"), format!("</{tag}>")])
                        .map_err(builder_error)?;
                    self.fence.get_or_init(|| compiled)
                };
                Some(fence.remove_owned(escaped_record(role, text)))
            }
            Render::Json => Some(escaped_record(role, text)),
            Render::Evidence => {
                let boundary = &form.boundary;
                let record = builders::pair_record(&self.wire(piece)?).map_err(builder_error)?;
                let Some(record) = record.as_str() else {
                    // A record with media is measured as the request that sends it, and the
                    // model's media processor decides its tokens: no local count (S-E-42).
                    return Err(TokenError::new(
                        "token_count_unavailable",
                        format!(
                            "cannot split the input: message {} holds media, whose \
                             constitution_pair evidence a local tokenizer cannot count",
                            piece.message
                        ),
                    ));
                };
                Some(pair_fence(boundary)?.remove(record))
            }
        })
    }

    /// Whether one rendered message fits with its framing, without asking for its count.
    fn single_message_fit(
        &mut self,
        message: usize,
        limit: usize,
    ) -> Result<Option<Piece>, TokenError> {
        let Measure::Texts(tokenizer, form) = self.measure else {
            return Ok(None);
        };
        let Some(answers) = tokenizer.byte_bound_answers() else {
            return Ok(None);
        };
        let piece = self.whole(message)?;
        let block = self.render_block(form, &piece)?;
        let framing = match &form.plan.separator {
            Separator::Between(_) => 0,
            Separator::Fixed(n) => usize::from(*n),
            Separator::Each(text) => text.len(),
        };
        let bytes = block
            .as_ref()
            .map_or(0, |block| block.len().saturating_add(framing));
        self.single_block = Some((piece, block));
        if bytes <= limit && answers.byte_bound()? {
            return Ok(Some(piece));
        }
        Ok(None)
    }

    /// Count a separator once per split.
    fn separator(&self, tokenizer: &LocalTokenizer, form: &TextForm) -> Result<usize, TokenError> {
        if let Some(count) = self.separator.get() {
            return Ok(*count);
        }
        let count = match &form.plan.separator {
            Separator::Fixed(n) => usize::from(*n),
            Separator::Each(text) | Separator::Between(text) => tokenizer.block_counts(&[text])?[0],
        };
        Ok(*self.separator.get_or_init(|| count))
    }

    /// The bytes a message's measure reads, as key parts: its role, its text and whether it
    /// can be cut for the judge text forms. Other measures also key the wire fields.
    /// For engine-owned messages, an identical string `content` is already keyed by the
    /// source digest. Distinguish that projection from a full wire form with the first byte.
    fn identity<'s>(&'s self, message: usize, parts: &mut Vec<&'s [u8]>) -> Result<(), TokenError> {
        let source = self.load(message)?;
        parts.push(source.role.as_bytes());
        parts.push(self.source_digest(message));
        parts.push(if source.cuttable { &[1] } else { &[0] });
        if !matches!(
            self.measure,
            Measure::Texts(_, form) if !form.wire()
        ) {
            let cell = &self.loaded[message]
                .get()
                .expect("the source was read")
                .wire_digest;
            if cell.get().is_none() {
                let same_content = self.messages.text_owner(message).is_some()
                    && source
                        .wire
                        .get_attr("content")
                        .is_ok_and(|content| content.as_str() == Some(source.text));
                let wire = if same_content {
                    // Keep the content field's position for templates that read map order.
                    Value::from_pairs(pairs_of(&source.wire)?.into_iter().map(|(key, value)| {
                        let value = if key.as_str() == Some("content") {
                            Value::from("")
                        } else {
                            value
                        };
                        (key, value)
                    }))
                } else {
                    source.wire.clone()
                };
                let written = crate::template::pyjson::Dumps::python(false)
                    .dumps(&wire)
                    .map_err(builder_error)?;
                let mut digest = [u8::from(same_content); 33];
                digest[1..].copy_from_slice(&text_digest(&written));
                let _ = cell.set(digest);
            }
            parts.push(cell.get().expect("the wire digest was set"));
        }
        Ok(())
    }

    /// The size of a chunk of the context and `pieces` (S-E-44), exact up to `cap`; past it, a
    /// lower bound of the size that exceeds the cap (capped sums and the width proof). A summed
    /// measure sums the pieces' own counts ([`Splitter::summed`]); every other measure counts
    /// the chunk as it is sent.
    fn size(&self, pieces: &[Piece], cap: usize) -> Result<usize, TokenError> {
        if self.measure.host_wire() && cap != usize::MAX {
            let probe = self.host_probe();
            let mut total = 0usize;
            for &index in self.context {
                total = total.saturating_add(self.alone(&self.whole(index)?, probe)?);
                if total > cap {
                    return Ok(total);
                }
            }
            let from_start = self.settings.anchor == Anchor::Start
                || self.settings.anchor == Anchor::Hybrid && self.host_chunks_left.get().is_some();
            let ordered = |i| {
                if from_start {
                    pieces[i]
                } else {
                    pieces[pieces.len() - 1 - i]
                }
            };
            if !pieces.is_empty() {
                self.count_host_block(ordered(pieces.len() - 1), probe)?;
            }
            for index in 0..pieces.len() {
                total = total.saturating_add(self.alone(&ordered(index), probe)?);
                if total > cap {
                    break;
                }
            }
            return Ok(total);
        }
        if self.measure.sums() {
            return self.summed(pieces, cap);
        }
        let all = self.with_context_pieces(pieces)?;
        self.sent(&all, cap)
    }

    fn host_probe(&self) -> usize {
        self.settings
            .limit
            .checked_next_power_of_two()
            .unwrap_or(usize::MAX)
    }

    /// Whether the first block alone exceeds the capped start split's combined room by
    /// the width proof. The walk still measures and fits each chunk in order. This only
    /// skips a one-chunk check that cannot succeed and prefetch for later messages.
    fn start_block_exceeds_chunk_budget(&self) -> Result<bool, TokenError> {
        let (Anchor::Start, Some(most), Measure::Texts(tokenizer, form)) =
            (self.settings.anchor, self.settings.most, self.measure)
        else {
            return Ok(false);
        };
        let Some(width) = tokenizer.width().filter(|_| tokenizer.caches()) else {
            return Ok(false);
        };
        let Some(first) = (0..self.messages.len()).find(|m| !self.context.contains(m)) else {
            return Ok(false);
        };
        let chars = self
            .settings
            .limit
            .saturating_mul(most)
            .saturating_mul(width);
        if self.load(first)?.text.len() <= chars {
            return Ok(false);
        }
        Ok(self
            .block(form, &self.whole(first)?)?
            .is_some_and(|block| block.chars().count() > chars))
    }

    /// The one-chunk fast path. Walk from the selected end and stop at the first
    /// overflow, before the walk would reach any older input it might not need.
    fn whole_wire(&self) -> Result<Option<Vec<Piece>>, TokenError> {
        let limit = self.settings.limit;
        let probe = self.host_probe();
        let mut total = self.size(&[], limit)?;
        let reverse = self.settings.anchor == Anchor::End;
        let mut pieces = Vec::new();
        for offset in 0..self.messages.len() {
            let index = if reverse {
                self.messages.len() - 1 - offset
            } else {
                offset
            };
            if self.context.contains(&index) {
                continue;
            }
            let piece = self.whole(index)?;
            self.count_host_block(piece, probe)?;
            total = total.saturating_add(self.alone(&piece, probe)?);
            if total > limit {
                return Ok(None);
            }
            pieces.push(piece);
        }
        if reverse {
            pieces.reverse();
        }
        Ok(Some(pieces))
    }

    /// Batch whole wire messages from the reached block. Only whole reads use this path.
    /// Stop at an unreadable message so the walk reports that fault in demand order.
    fn count_host_block(&self, piece: Piece, probe: usize) -> Result<(), TokenError> {
        const BLOCK: usize = 64;
        let Some(left) = self.host_chunks_left.get() else {
            return Ok(());
        };
        if let Measure::Remote(CountSource::Host, counter, RequestForm::Wire, _) = self.measure
            && (self.settings.anchor == Anchor::End || self.host_wire_plan)
            && let Some(identity) = counter.shared_split_identity()
        {
            return self.shared_wire_block(counter.as_ref(), identity, piece, probe, left);
        }
        let index = piece.message;
        let from_start = self.settings.anchor != Anchor::End;
        if left <= 1
            || piece.projected
            || self.host_block.get().is_some_and(|earlier| {
                if from_start {
                    index <= earlier
                } else {
                    index >= earlier
                }
            })
        {
            return Ok(());
        }
        let mut pieces = Vec::new();
        let remaining = if from_start {
            (BLOCK - index % BLOCK).min(self.messages.len() - index)
        } else {
            index % BLOCK + 1
        };
        // Near the output cap a single message can exhaust the remaining chunks. Stop the
        // batch at that message so a later host fault cannot precede the chunk-limit error.
        let mut room = (left <= BLOCK).then_some(left);
        for offset in 0..remaining.min(left) {
            if room == Some(0) {
                break;
            }
            let at = if from_start {
                index + offset
            } else {
                index - offset
            };
            if self.context.contains(&at) {
                continue;
            }
            let Ok(piece) = self.whole(at) else {
                break;
            };
            if let Some(room) = &mut room {
                let source = self.load(at)?;
                let at_most = if source.cuttable {
                    source.text.len().max(1)
                } else {
                    1
                };
                *room = room.saturating_sub(at_most);
            }
            pieces.push(piece);
        }
        if pieces.len() > 1 {
            self.sent(&pieces, probe)?;
        }
        self.host_block
            .set(Some(pieces.last().map_or(index, |piece| piece.message)));
        Ok(())
    }

    fn shared_wire_identity(&self) -> Option<&[u8; 32]> {
        match self.measure {
            Measure::Remote(CountSource::Host, counter, RequestForm::Wire, _)
                if counter.counts_texts() =>
            {
                counter.shared_split_identity()
            }
            _ => None,
        }
    }

    fn wire_block_bounds(&self, index: usize) -> (usize, usize) {
        const BLOCK: usize = 32;
        let start = index - index % BLOCK;
        if start + BLOCK >= self.messages.len() {
            (index, index + 1)
        } else {
            (start, start + BLOCK)
        }
    }

    fn wire_block_key(
        &self,
        identity: &[u8; 32],
        start: usize,
        end: usize,
        cap: usize,
    ) -> Result<crate::services::call::CallKey, TokenError> {
        let cap = (cap as u64).to_le_bytes();
        let mut parts: Vec<&[u8]> = vec![identity, &cap];
        for index in start..end {
            self.identity(index, &mut parts)?;
        }
        Ok(crate::services::shared::key(b"wire-count-block/1", &parts))
    }

    fn wire_block_names(
        &self,
        identity: &[u8; 32],
        index: usize,
        cap: usize,
    ) -> Result<Vec<crate::services::call::CallKey>, TokenError> {
        let (start, end) = self.wire_block_bounds(index);
        let mut names = vec![self.wire_block_key(identity, start, end, cap)?];
        let reverse = self.settings.anchor == Anchor::End;
        let (mut start, mut end) = (start, end);
        while names.len() < 99 {
            let index = if reverse {
                let Some(previous) = start.checked_sub(1) else {
                    break;
                };
                previous
            } else {
                if end >= self.messages.len() {
                    break;
                }
                end
            };
            (start, end) = self.wire_block_bounds(index);
            let Ok(key) = self.wire_block_key(identity, start, end, cap) else {
                break; // The walk reports malformed messages in demand order.
            };
            names.push(key);
        }
        Ok(names)
    }

    fn shared_wire_block(
        &self,
        counter: &dyn RemoteCounter,
        identity: &[u8; 32],
        piece: Piece,
        cap: usize,
        chunks_left: usize,
    ) -> Result<(), TokenError> {
        const BLOCK: usize = 32;
        let reverse = self.settings.anchor == Anchor::End;
        if piece.projected
            || self.messages.len() <= BLOCK
            || chunks_left <= BLOCK
            || self.host_block.get().is_some_and(|previous| {
                if reverse {
                    piece.message >= previous
                } else {
                    piece.message <= previous
                }
            })
        {
            return Ok(());
        }
        let (start, end) = self.wire_block_bounds(piece.message);
        let key = self.wire_block_key(identity, start, end, cap)?;
        if !counter.considered_wire_block(key) {
            counter
                .prefetch_wire_blocks(self.wire_block_names(identity, piece.message, cap)?, None)?;
        }
        let pieces = (start..end)
            .map(|index| self.whole(index))
            .collect::<Result<Vec<_>, _>>()?;
        counter.wire_block(key, &self.request(&RequestForm::Wire, &pieces)?, cap)?;
        self.host_block
            .set(Some(if reverse { start } else { end - 1 }));
        Ok(())
    }

    /// How much the cover proof raises the bounds of `pending` (piece, block text, bound), when
    /// the measurement proves (S-E-44): the largest block's bound becomes its cover floor where
    /// that is higher.
    fn raised_by_cover(
        &self,
        tokenizer: &LocalTokenizer,
        pending: &mut [(Piece, Cow<'_, str>, usize)],
    ) -> usize {
        if let Some(mut memo) = self.cover()
            && let Some((_, block, bound)) = pending.iter_mut().max_by_key(|(_, b, _)| b.len())
            && let Some(fewest) = tokenizer.cover_floor(
                &cache::block_count_key(tokenizer.digest(), block),
                block,
                &mut memo,
            )
            && fewest > *bound
        {
            let raised = fewest - *bound;
            *bound = fewest;
            return raised;
        }
        0
    }

    /// The count of `all` (the context's pieces included when the caller lists them) as the
    /// measure sends them in one request, exact up to `cap`; past it, a lower bound of the count
    /// that exceeds the cap.
    fn sent(&self, all: &[Piece], cap: usize) -> Result<usize, TokenError> {
        if all.is_empty() {
            // No message is sent, and no chat template renders a request of none: a request of
            // none costs its margin once.
            return match self.measure {
                Measure::Request(_, margins, _) => margins.of(0),
                _ => Ok(0),
            };
        }
        match self.measure {
            Measure::Texts(tokenizer, form) => {
                let separator = if self.grouped_counter.is_some() {
                    None
                } else {
                    Some(self.separator(tokenizer, form)?)
                };
                let mut counted = 0usize;
                let mut lower = 0usize;
                let mut blocks = 0usize;
                let mut pending = Vec::new();
                for piece in all {
                    let cached = self.piece_counts.borrow().get(piece).copied();
                    match cached {
                        Some(Some(count)) => {
                            counted = counted.saturating_add(count);
                            blocks += 1;
                        }
                        Some(None) => {}
                        None => match self.block(form, piece)? {
                            None => {
                                self.piece_counts.borrow_mut().insert(*piece, None);
                            }
                            Some(block) => {
                                let bound = tokenizer
                                    .width()
                                    .map_or(0, |w| block.chars().count().div_ceil(w));
                                lower += bound;
                                blocks += 1;
                                pending.push((*piece, block, bound));
                            }
                        },
                    }
                }
                let joins = if form.between() {
                    blocks.saturating_sub(1)
                } else {
                    blocks
                };
                let fixed = if joins == 0 {
                    0
                } else {
                    (match separator {
                        Some(separator) => separator,
                        None => self.separator(tokenizer, form)?,
                    })
                    .saturating_mul(joins)
                };
                if counted.saturating_add(fixed).saturating_add(lower) > cap {
                    return Ok(counted.saturating_add(fixed).saturating_add(lower));
                }
                lower += self.raised_by_cover(tokenizer, &mut pending);
                if counted.saturating_add(fixed).saturating_add(lower) > cap {
                    return Ok(counted.saturating_add(fixed).saturating_add(lower));
                }
                // Capped sums: stop once the counted blocks and the others' bounds pass the cap.
                for (piece, block, bound) in pending {
                    let fixed_and_counted = fixed.saturating_add(counted);
                    let remaining = cap.saturating_sub(fixed_and_counted);
                    let count = if !piece.projected
                        && form.stable_json()
                        && let Some(count) = tokenizer.flat_fit_count(&block, remaining)
                    {
                        let count = count?;
                        if count > remaining {
                            return Ok(fixed_and_counted.saturating_add(count));
                        }
                        count
                    } else {
                        tokenizer.block_counts_up_to(&[&block], cap)?[0]
                    };
                    if count <= cap || tokenizer.caches() {
                        self.piece_counts.borrow_mut().insert(piece, Some(count));
                    }
                    counted = counted.saturating_add(count);
                    lower -= bound;
                    if counted.saturating_add(fixed).saturating_add(lower) > cap {
                        return Ok(counted.saturating_add(fixed).saturating_add(lower));
                    }
                }
                Ok(counted.saturating_add(fixed))
            }
            Measure::Built(..) if all.is_empty() => Ok(0),
            Measure::Built(..) => {
                self.built
                    .expect("a registered trim has a candidate counter")(all, cap)
            }
            Measure::Request(tokenizer, ..)
            | Measure::Rendered(tokenizer, ..)
            | Measure::Registered { tokenizer, .. } => self.rendered_count(tokenizer, all, cap),
            Measure::Remote(source, counter, form, _) => {
                self.sent_remote(source, counter.as_ref(), form, all, cap)
            }
        }
    }

    fn sent_remote(
        &self,
        source: &CountSource,
        counter: &dyn RemoteCounter,
        form: &RequestForm,
        all: &[Piece],
        cap: usize,
    ) -> Result<usize, TokenError> {
        let scope = (self.cache_pieces && !all.is_empty()).then_some((form, all));
        if let Some((form, pieces)) = scope
            && let Some(count) = counter.known_pieces(form, pieces)
        {
            return Ok(count);
        }
        let pieces = match (source, form) {
            (CountSource::Host, _) | (_, RequestForm::Evidence(_)) => &[],
            (_, RequestForm::Wire | RequestForm::Completion) => all,
        };
        remote_request_count_up_to_scoped(
            source,
            counter,
            &self.request(form, all)?,
            &[],
            pieces,
            scope,
            cap,
        )
    }

    fn rendered_count(
        &self,
        tokenizer: &LocalTokenizer,
        all: &[Piece],
        cap: usize,
    ) -> Result<usize, TokenError> {
        if self.classifier_trim
            && let Some(answers) = tokenizer.host_answers()
        {
            return answers.rendered_fit(
                self.rendered_pieces(all),
                cap,
                || self.rendering(all).map(|(text, _)| text),
                || self.classifier_rendering_input(all),
            );
        }
        let (rendering, margin) = self.rendering(all)?;
        self.count_rendering(tokenizer, &rendering, margin, cap)
    }

    /// Preserve the caller's range when the renderer can use it verbatim in the request.
    fn classifier_rendering_input(&self, pieces: &[Piece]) -> Option<TextBytes> {
        let [piece] = pieces else {
            return None;
        };
        let source = self.messages.text_owner(piece.message)?;
        if source.len() < 65_536 || source.input_points().is_none() {
            return None;
        }
        let (text, index) = self.indexed(piece.message).ok()?;
        if !std::ptr::eq(&raw const **source, text) {
            return None;
        }
        let start = index.byte(text, piece.start);
        let end = index.byte(text, piece.end);
        if end - start < 65_536 {
            return None;
        }
        source.input_slice(start..end, piece.start..piece.end)
    }

    /// The stock classifier joins selected messages as `role: content`.
    /// A plain-text piece needs neither a projected wire object nor template markers.
    fn classifier_piece_rendering(
        &self,
        builder: &str,
        pieces: &[Piece],
    ) -> Result<Option<String>, TokenError> {
        let [piece] = pieces else {
            return Ok(None);
        };
        if !self.classifier_trim {
            return Ok(None);
        }
        let message = self.load(piece.message)?;
        let Ok(role) = message.wire.get_attr("role") else {
            return Ok(None);
        };
        let Some(role) = role.as_str() else {
            return Ok(None);
        };
        if !crate::template::builders::reads_role(builder, role) {
            return Ok(Some(String::new()));
        }
        let Ok(text) = message.wire.get_attr("content") else {
            return Ok(None);
        };
        let Some(text) = text.as_str() else {
            return Ok(None);
        };
        let text = if piece.projected {
            self.text(piece)?
        } else {
            text
        };
        let mut output = String::with_capacity(role.len() + 2 + text.len());
        output.push_str(role);
        output.push_str(": ");
        output.push_str(text);
        Ok(Some(output))
    }

    /// A native rendering depends only on its pieces within one suspended split or trim.
    /// A registered builder still runs whenever its existing caller reads it.
    fn rendered_pieces<'p>(&self, pieces: &'p [Piece]) -> Option<&'p [Piece]> {
        (self.cache_pieces && !matches!(self.measure, Measure::Registered { .. })).then_some(pieces)
    }

    fn count_rendering(
        &self,
        tokenizer: &LocalTokenizer,
        rendering: &str,
        margin: usize,
        cap: usize,
    ) -> Result<usize, TokenError> {
        let mut cover = self.cover();
        counted(
            tokenizer,
            rendering,
            margin,
            cap,
            cover.as_deref_mut(),
            true,
        )
        .map(waited)
    }

    /// The text a local request or rendered measure counts for `all` (the context's pieces
    /// included when the caller lists them) and the margin it adds: the request's rendering by
    /// the chat template and its margins, or the builder's text and none.
    fn rendering(&self, all: &[Piece]) -> Result<(String, usize), TokenError> {
        match self.measure {
            Measure::Request(tokenizer, margins, form) => {
                let sent = self.request(form, all)?;
                Ok((
                    tokenizer.render_request(&sent, &[])?,
                    margins.of(sent.len())?,
                ))
            }
            Measure::Rendered(_, builder) => {
                if let Some(text) = self.classifier_piece_rendering(builder, all)? {
                    return Ok((text, 0));
                }
                let wire: Vec<Value> =
                    all.iter().map(|p| self.wire(p)).collect::<Result<_, _>>()?;
                let context = Value::from_pairs([("messages", Value::from(wire))]);
                match Builders::shared()
                    .render_without_segment_map(builder, context)
                    .map_err(builder_error)?
                {
                    Rendering::Text(text, _) => Ok((text, 0)),
                    Rendering::Messages(_) => Err(TokenError::configuration(format!(
                        "builder {builder} renders messages, not a text a split measures"
                    ))),
                }
            }
            Measure::Registered { builder, spans, .. } => {
                let wire = all
                    .iter()
                    .map(|p| self.wire(p))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((self.messages.render_registered(builder, &wire, *spans)?, 0))
            }
            Measure::Texts(..) | Measure::Remote(..) | Measure::Built(..) => {
                unreachable!("only a local request or rendered measure renders a text to count")
            }
        }
    }

    /// A summed measure's size of a chunk (S-E-44, PM-100), as Quarry measures it: a
    /// chunk of one piece and no context is that piece's own request count; otherwise the
    /// framing the chunk pays once (or, beside a context, the context's count) plus each
    /// piece's own count less the framing, none below 0 and none for a piece that counts
    /// nothing. Exact up to `cap`; past it, a lower bound of the size that exceeds the cap:
    /// cached counts are summed first, and the rest counted in order only while the sum is
    /// within the cap. A chunk one piece longer at either end than the last chunk sized exactly
    /// is sized from that chunk's size.
    fn summed(&self, pieces: &[Piece], cap: usize) -> Result<usize, TokenError> {
        if self.context.is_empty() {
            match pieces {
                [] => return self.sent(&[], cap),
                [piece] => return self.alone(piece, cap),
                _ => {}
            }
        }
        let framing = self.framing()?;
        let cap = signed(cap);
        let grown = self.last_sum.borrow().as_ref().and_then(|(last, total)| {
            let n = pieces.len();
            if last.len() + 1 != n {
                return None;
            }
            if pieces[..n - 1] == last[..] {
                Some((*total, pieces[n - 1]))
            } else if pieces[1..] == last[..] {
                Some((*total, pieces[0]))
            } else {
                None
            }
        });
        let (total, exact) = if let Some((total, piece)) = grown {
            if total > cap {
                return Ok(unsigned(total));
            }
            let room = unsigned(cap - total + framing);
            let count = self.alone(&piece, room)?;
            (total + signed(own_part(count, framing)), count <= room)
        } else {
            let mut total = if self.context.is_empty() {
                framing
            } else {
                signed(self.context_count()?)
            };
            let mut pending: Vec<&Piece> = Vec::new();
            for piece in pieces {
                let cached = self.alone.borrow().get(piece).copied();
                match cached {
                    Some((count, true)) => total += signed(own_part(count, framing)),
                    _ => pending.push(piece),
                }
            }
            let mut exact = true;
            for piece in pending {
                if total > cap {
                    exact = false;
                    break;
                }
                // Counted to the cap the rest of the chunk leaves it, with the framing back.
                let room = unsigned(cap - total + framing);
                let count = self.alone(piece, room)?;
                exact &= count <= room;
                total += signed(own_part(count, framing));
            }
            (total, exact)
        };
        if exact {
            self.last_sum.replace(Some((pieces.to_vec(), total)));
        }
        Ok(unsigned(total))
    }

    /// A piece's count as its own request under a summed measure, exact up to `cap`; past it,
    /// a lower bound that exceeds the cap. Kept for the split, so a growing chunk counts only
    /// its new piece.
    fn alone(&self, piece: &Piece, cap: usize) -> Result<usize, TokenError> {
        let cached = self.alone.borrow().get(piece).copied();
        if let Some((count, exact)) = cached
            && (exact || !self.classifier_trim && count > cap)
        {
            return Ok(count);
        }
        let count = self.sent(&[*piece], cap)?;
        let exact = count <= cap || !self.measure.is_capped();
        self.alone.borrow_mut().insert(*piece, (count, exact));
        Ok(count)
    }

    /// `all` counted as it is sent ([`Splitter::sent`]), exact up to `cap`, each request of more
    /// than one piece counted once a split.
    fn sent_once(&self, all: &[Piece], cap: usize) -> Result<usize, TokenError> {
        if !self.keeps_sent_count(all.len()) {
            return self.sent(all, cap);
        }
        if let Some(&(count, exact)) = self.sent_counts.borrow().get(all)
            && (exact || !self.classifier_trim && count > cap)
        {
            return Ok(count);
        }
        let count = self.sent(all, cap)?;
        let exact = count <= cap || !self.measure.is_capped();
        self.sent_counts
            .borrow_mut()
            .insert(all.to_vec(), (count, exact));
        Ok(count)
    }

    /// Keep contextual fit counts only for requests that could be within the output bound.
    fn keeps_sent_count(&self, pieces: usize) -> bool {
        self.max_output_messages
            .is_none_or(|limit| pieces as u64 <= limit)
    }

    /// The context's count as one request under a summed measure, counted once, exact below
    /// the limit: a count at or over it fails, so it is counted no further than that.
    ///
    /// # Errors
    ///
    /// `conversation_too_large` when the context alone fills the limit.
    fn context_count(&self) -> Result<usize, TokenError> {
        if let Some(count) = self.context_count.get() {
            return Ok(*count);
        }
        let context: Vec<Piece> = self
            .context
            .iter()
            .map(|&m| self.whole(m))
            .collect::<Result<_, _>>()?;
        let cap = self.settings.limit - usize::from(!self.classifier_trim);
        let count = self.sent(&context, cap)?;
        if count >= self.settings.limit {
            return Err(no_room());
        }
        Ok(*self.context_count.get_or_init(|| count))
    }

    /// The framing a summed measure's chunk pays once (S-E-44, PM-100): what a message's own
    /// count holds beyond what it adds to a chunk. Measured as Quarry measures it, from
    /// the end the split builds from (the oldest message for `"start"`, the newest for `"end"`
    /// and `"hybrid"`), reading at most [`FRAMING_READ`] input messages past those that count
    /// nothing: without a context, the first two, their own counts less the count of the two
    /// (with the messages that count nothing between them) as one request; beside a context,
    /// the first, its own count plus the context's less the count of the two together. A
    /// message whose own count is over the limit, which the chunks hold only in pieces, takes
    /// part as its least piece, the code point beside the other message: without a context,
    /// the one toward the anchor when it is the second read, else the one away from it; beside
    /// a context, its last code point from the newest, its first from the oldest. A message
    /// over the limit that cannot be cut, or any under a remote measure, ends the read with
    /// what was found. So a bounded read counts nothing past its chunks and the message that
    /// closes them, and measures the framing as the whole split does (S-E-51). 0 when none is
    /// found.
    ///
    /// # Errors
    ///
    /// `conversation_too_large` when the framing leaves no room within the limit.
    fn framing(&self) -> Result<i128, TokenError> {
        self.measure_framing(false)
    }

    fn measure_framing(&self, newest_trim: bool) -> Result<i128, TokenError> {
        if let Some(framing) = self.framing.get() {
            return Ok(*framing);
        }
        let limit = self.settings.limit;
        // Exact up to the limit, rounded up to a power of two.
        let probe = limit.checked_next_power_of_two().unwrap_or(usize::MAX);
        let context: Vec<Piece> = self
            .context
            .iter()
            .map(|&m| self.whole(m))
            .collect::<Result<_, _>>()?;
        let from_start = self.settings.anchor == Anchor::Start;
        let body = (0..self.messages.len()).filter(|m| !self.context.contains(m));
        let reading: Vec<usize> = if from_start {
            body.take(FRAMING_READ).collect()
        } else {
            body.rev().take(FRAMING_READ).collect()
        };
        let mut first: Option<(Piece, usize)> = None;
        let mut framing = 0i128;
        let wire_overlap =
            self.carries_zero_wire_overlap() && self.settings.anchor == Anchor::Hybrid;
        for message in reading {
            let whole = self.whole(message)?;
            let own = self.alone(&whole, probe)?;
            if own == 0 {
                continue;
            }
            if newest_trim && self.context.is_empty() && own >= limit {
                break;
            }
            if wire_overlap && context.is_empty() && own > limit {
                // Python's whole wire split restarts the pair past an oversized message.
                first = None;
                continue;
            }
            if !context.is_empty() {
                framing = if own > limit {
                    self.least_piece_framing(&context, message, from_start)?
                } else {
                    let mut together = context.clone();
                    together.push(whole);
                    signed(own) + signed(self.context_count()?)
                        - signed(self.sent_once(&together, usize::MAX)?)
                };
                break;
            }
            // A message over the limit stands in the pair as its least piece, the code point
            // beside the pair's other message: toward the anchor when it is the second read,
            // away from it when it is the first.
            let (piece, own) = if own > limit {
                let Some(piece) = self.least_piece(message, from_start == first.is_some())? else {
                    break;
                };
                (piece, self.alone(&piece, usize::MAX)?)
            } else {
                (whole, own)
            };
            let Some((other, other_count)) = first else {
                first = Some((piece, own));
                continue;
            };
            let (older, newer) = if other.message < piece.message {
                (other, piece)
            } else {
                (piece, other)
            };
            let together: Vec<Piece> = (older.message..=newer.message)
                .filter(|m| !self.context.contains(m))
                .map(|m| match m {
                    m if m == older.message => Ok(older),
                    m if m == newer.message => Ok(newer),
                    m => self.whole(m),
                })
                .collect::<Result<_, _>>()?;
            let combined = self.sent_once(&together, usize::MAX)?;
            framing = signed(other_count) + signed(own) - signed(combined);
            if framing >= signed(limit) {
                framing -=
                    self.completion_quote_excess(&together, [(other, other_count), (piece, own)])?;
            }
            break;
        }
        // Local wire splits use the framing only to measure overlap. Their fit limit is still
        // enforced by the exact rendering, so this estimate cannot exhaust their budget.
        if !wire_overlap && context.is_empty() && framing >= signed(limit) {
            return Err(no_room());
        }
        Ok(*self.framing.get_or_init(|| framing))
    }

    /// The standalone quoting overhead cannot exhaust the room of an unquoted pair.
    /// Recount only the quoted probe pieces in the pair's wire form.
    fn completion_quote_excess(
        &self,
        together: &[Piece],
        probes: [(Piece, usize); 2],
    ) -> Result<i128, TokenError> {
        if !matches!(
            self.measure,
            Measure::Request(_, _, RequestForm::Completion)
                | Measure::Remote(_, _, RequestForm::Completion, _)
        ) {
            return Ok(0);
        }
        let wire = together
            .iter()
            .map(|piece| self.wire(piece))
            .collect::<Result<Vec<_>, _>>()?;
        if !completion::sent_as_is(&wire) {
            return Ok(0);
        }
        let mut excess = 0;
        for (piece, quoted) in probes {
            let wire = [self.wire(&piece)?];
            if completion::sent_as_is(&wire) {
                continue;
            }
            let raw = match self.measure {
                Measure::Request(tokenizer, margins, _) => {
                    tokenizer.request_count(&wire, &[], *margins)?
                }
                Measure::Remote(source, counter, ..) => self.sent_remote(
                    source,
                    counter.as_ref(),
                    &RequestForm::Wire,
                    &[piece],
                    usize::MAX,
                )?,
                _ => unreachable!("only a completion measure recounts a probe"),
            };
            excess += signed(quoted) - signed(raw);
        }
        Ok(excess)
    }

    /// The least piece of `message` that the framing reads: its first code point, or its last;
    /// none for a message that cannot be cut, under a remote measure, or for an empty text.
    fn least_piece(
        &self,
        message: usize,
        first_code_point: bool,
    ) -> Result<Option<Piece>, TokenError> {
        let length = self.length(message)?;
        if !self.load(message)?.cuttable
            || matches!(self.measure, Measure::Remote(..))
            || length == 0
        {
            return Ok(None);
        }
        let (start, end) = if first_code_point {
            (0, 1)
        } else {
            (length - 1, length)
        };
        Ok(Some(Piece {
            message,
            start,
            end,
            projected: true,
        }))
    }

    /// What the least piece of `message`, a message over the limit alone, shares with the
    /// context: the piece's own count plus the context's
    /// less the count of the two together; 0 for a message that cannot be cut.
    fn least_piece_framing(
        &self,
        context: &[Piece],
        message: usize,
        from_start: bool,
    ) -> Result<i128, TokenError> {
        let Some(piece) = self.least_piece(message, from_start)? else {
            return Ok(0);
        };
        let mut together = context.to_vec();
        together.push(piece);
        Ok(
            signed(self.alone(&piece, usize::MAX)?) + signed(self.context_count()?)
                - signed(self.sent_once(&together, usize::MAX)?),
        )
    }

    /// How many tokens a chunk of the context and `pieces` is over the split's limit as its
    /// request is sent, counted to `cap`: a summed measure's chunk must also fit as it is sent,
    /// as Quarry checks it (`chunk_excess`). 0 under every other measure, whose size is
    /// what is sent.
    fn excess(&self, pieces: &[Piece], cap: usize) -> Result<usize, TokenError> {
        if !self.measure.sums() {
            return Ok(0);
        }
        let limit = self.settings.limit;
        if let ([piece], true) = (pieces, self.context.is_empty()) {
            // A lone piece is sent as its own request, counted once.
            return Ok(self.alone(piece, cap)?.saturating_sub(limit));
        }
        Ok(self
            .sent_once(&self.with_context_pieces(pieces)?, cap)?
            .saturating_sub(limit))
    }

    /// The context's pieces followed by `pieces`.
    fn with_context_pieces(&self, pieces: &[Piece]) -> Result<Vec<Piece>, TokenError> {
        let mut out = Vec::with_capacity(self.context.len() + pieces.len());
        for &m in self.context {
            out.push(self.whole(m)?);
        }
        out.extend_from_slice(pieces);
        Ok(out)
    }

    /// A restored chunk carries geometry only. Check the limit against its actual request,
    /// including context, before keeping the geometry or giving it to a rule.
    fn restored_chunk_fits(&self, pieces: &[Piece]) -> Result<bool, TokenError> {
        let request = self.with_context_pieces(pieces)?;
        let limit = self.settings.limit;
        let count = match self.measure {
            Measure::Remote(CountSource::Host, counter, form @ RequestForm::Wire, _)
                if counter.counts_texts() && limit != self.host_probe() =>
            {
                counter.selected_fit(&self.request(form, &request)?, limit)?
            }
            _ => self.sent(&request, limit)?,
        };
        Ok(count <= limit)
    }

    /// `chunks` as a summed measure sends them: a chunk over the
    /// limit as its request is sent is divided in two, its first half first, until each part
    /// fits. Unchanged under every other measure.
    ///
    /// # Errors
    ///
    /// `conversation_too_large` for a part of one piece still over the limit as it is sent.
    fn fitted(&self, chunks: Vec<Vec<Piece>>) -> Result<Vec<Vec<Piece>>, TokenError> {
        if !self.measure.sums() {
            return Ok(chunks);
        }
        // Fit eligible local requests in parallel (C-159). For oversized provisional
        // requests, fit one at a time without retaining a copy of the context for each.
        if matches!(self.measure, Measure::Request(..)) && pooled() {
            let requests: Vec<Vec<Piece>> = chunks
                .iter()
                .filter(|chunk| !(self.context.is_empty() && chunk.len() == 1))
                .filter(|chunk| self.keeps_sent_count(self.context.len() + chunk.len()))
                .map(|chunk| self.with_context_pieces(chunk))
                .collect::<Result<_, _>>()?;
            self.prefetch_sent(&requests, self.settings.limit);
        }
        let mut parts = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let mut pending = vec![chunk];
            while let Some(mut part) = pending.pop() {
                if self.excess(&part, self.settings.limit)? == 0 {
                    parts.push(part);
                    continue;
                }
                if part.len() == 1 {
                    return Err(TokenError::new(
                        "conversation_too_large",
                        format!(
                            "cannot split the input: a part of one message exceeds \
                             max_input_tokens {} as it is sent",
                            self.settings.limit
                        ),
                    ));
                }
                let later = part.split_off(part.len() / 2);
                pending.push(later);
                pending.push(part);
            }
        }
        Ok(parts)
    }

    /// Whether a message that cannot be cut, and that the fit check just found over the room
    /// in a chunk of its own, fits a chunk of its own beside the context as it is sent
    /// (Quarry's `fits_alone`). Under every measure but a summed one, that fit check
    /// measured what is sent, at the limit, so the answer is no without another count; without
    /// a context, the piece's own count is what is sent.
    fn fits_alone(&self, piece: Piece) -> Result<bool, TokenError> {
        let limit = self.settings.limit;
        if !self.measure.sums() {
            return Ok(false);
        }
        if self.context.is_empty() {
            return Ok(self.alone(&piece, limit)? <= limit);
        }
        let mut all: Vec<Piece> = self
            .context
            .iter()
            .map(|&m| self.whole(m))
            .collect::<Result<_, _>>()?;
        all.push(piece);
        Ok(self.sent_once(&all, limit)? <= limit)
    }

    /// The request a request measure counts for a chunk: each message's evidence message,
    /// rendered once a piece, for the `constitution` form, which renders each on its own; the
    /// chunk's messages as `form` sends them otherwise.
    fn request(&self, form: &RequestForm, pieces: &[Piece]) -> Result<Vec<Value>, TokenError> {
        if *form == RequestForm::Completion {
            let wire: Vec<Value> = pieces
                .iter()
                .map(|p| self.wire(p))
                .collect::<Result<_, _>>()?;
            if completion::sent_as_is(&wire) {
                return Ok(wire);
            }
            let mut parts = Vec::new();
            for (piece, message) in pieces.iter().zip(&wire) {
                let known = self.quoted.borrow().get(piece).cloned();
                let quoted = if let Some(quoted) = known {
                    quoted
                } else {
                    let quoted = completion::quoted_parts(message).map_err(builder_error)?;
                    self.quoted.borrow_mut().insert(*piece, quoted.clone());
                    quoted
                };
                parts.extend(quoted);
            }
            return Ok(vec![completion::quoting(parts)]);
        }
        if !matches!(form, RequestForm::Evidence(_)) {
            let wire: Vec<Value> = pieces
                .iter()
                .map(|p| self.wire(p))
                .collect::<Result<_, _>>()?;
            return request(form, wire);
        }
        let mut sent = Vec::new();
        for piece in pieces {
            let known = self.evidence.borrow().get(piece).cloned();
            let messages = if let Some(messages) = known {
                messages
            } else {
                let messages = request(form, vec![self.wire(piece)?])?;
                self.evidence.borrow_mut().insert(*piece, messages.clone());
                messages
            };
            sent.extend(messages);
        }
        Ok(sent)
    }

    /// What a search or a whole split is about to measure, counted at once on the scan pool
    /// (C-159) when its work runs at once there ([`super::pooled`]); otherwise nothing, and the
    /// measurements count one at a time with their proofs (S-E-44). `chunks` are the chunks to
    /// be measured, without the context, `pieces` the pieces new to them and `others` the size
    /// of their other pieces. Under a text form, each new block whose width bound does not
    /// already prove its chunk over the room, so the proofs keep their savings (PM-103); under
    /// a local summed measure, each new piece's own request count, to the framing's probe
    /// ([`Splitter::prefetch_alone`]); under another local measure, the blocks of each chunk's
    /// rendering. The work is speculative: a failure is left for the measurement that meets it,
    /// so a split reports the failure it reaches first.
    fn prefetch(&self, pieces: &[Piece], chunks: &[Vec<Piece>], others: usize) {
        if !pooled() {
            return;
        }
        match self.measure {
            Measure::Texts(tokenizer, form) => {
                self.prefetch_blocks(tokenizer, form, pieces, others);
            }
            Measure::Request(..) if self.measure.sums() => self.prefetch_alone(pieces),
            Measure::Request(tokenizer, ..) | Measure::Rendered(tokenizer, ..) => {
                self.prefetch_renderings(tokenizer, chunks);
            }
            Measure::Remote(..) | Measure::Built(..) | Measure::Registered { .. } => {}
        }
    }

    /// The counts a whole split of an alias whose counts are calls (S-E-38) reads for its
    /// messages' own sizes, listed as needed in one pass, so the evaluator asks for them all
    /// at once rather than one round each: each whole message's block under a text form, and
    /// its own request count under a request measure. The reads fail while their calls are
    /// unanswered; the measurement meets any other failure again.
    fn gather_calls(&self, pieces: &[Piece]) {
        match self.measure {
            Measure::Texts(tokenizer, form) if !tokenizer.caches() => {
                let _ = self.separator(tokenizer, form);
                let blocks: Vec<_> = pieces
                    .iter()
                    .filter(|piece| !self.piece_counts.borrow().contains_key(*piece))
                    .filter_map(|piece| self.block(form, piece).ok().flatten())
                    .collect();
                let blocks: Vec<&str> = blocks.iter().map(AsRef::as_ref).collect();
                let _ = tokenizer.block_counts_up_to(&blocks, self.settings.limit);
            }
            // A piece's own count is read by a summed measure, and its texts are every
            // request's that holds it when the counts are of texts.
            Measure::Remote(_, counter, ..) if self.measure.sums() || counter.counts_texts() => {
                for piece in pieces {
                    let _ = self.alone(piece, usize::MAX);
                }
            }
            _ => {}
        }
    }

    /// A text form's new blocks, counted at once ([`Splitter::prefetch`]).
    fn prefetch_blocks(
        &self,
        tokenizer: &Arc<LocalTokenizer>,
        form: &TextForm,
        pieces: &[Piece],
        others: usize,
    ) {
        let Ok(separator) = self.separator(tokenizer, form) else {
            return;
        };
        let mut wanted: Vec<Piece> = Vec::new();
        let mut blocks = Vec::new();
        for piece in pieces {
            if self.piece_counts.borrow().contains_key(piece) {
                continue;
            }
            let Ok(Some(block)) = self.block(form, piece) else {
                continue;
            };
            let bound = tokenizer
                .width()
                .map_or(0, |w| block.chars().count().div_ceil(w));
            if others + bound + separator <= self.room.get() {
                wanted.push(*piece);
                blocks.push((block.into_owned(), OnceLock::new()));
            }
        }
        let bytes = blocks.iter().map(|(block, _)| block.len()).sum();
        let tokenizer = Arc::clone(tokenizer);
        let counts = at_once(bytes, blocks, move |(block, digest), wait| {
            tokenizer
                .fit_count_with(block, wait, || *digest.get_or_init(|| text_digest(block)))
                .transpose()
        });
        for (piece, count) in wanted.into_iter().zip(counts) {
            if let Ok(count) = count {
                self.piece_counts.borrow_mut().insert(piece, Some(count));
            }
        }
    }

    /// The uncounted blocks of each chunk's rendering under a local request or rendered measure
    /// that does not sum, counted at once into the block-count cache, where the measurement
    /// reads them ([`Splitter::prefetch`]).
    fn prefetch_renderings(&self, tokenizer: &Arc<LocalTokenizer>, chunks: &[Vec<Piece>]) {
        if tokenizer.counts_code_points() {
            return;
        }
        let tier1 = cache::active_tier1();
        let mut seen: HashSet<String> = HashSet::new();
        let mut blocks = Vec::new();
        for chunk in chunks {
            let Ok(with_ctx) = self.with_context_pieces(chunk) else {
                continue;
            };
            let Ok((rendering, margin)) = self.rendering(&with_ctx) else {
                continue;
            };
            if matches!(self.measure, Measure::Request(_, _, RequestForm::Wire))
                && tokenizer.words_exceed(&rendering, self.room.get().saturating_sub(margin))
            {
                continue;
            }
            for block in tokenizer.blocks(&rendering) {
                let key = cache::block_count_key(tokenizer.digest(), block);
                if cache::block_count(&tier1, &key).is_none() && seen.insert(block.to_owned()) {
                    blocks.push((block.to_owned(), key));
                }
            }
        }
        let bytes = blocks.iter().map(|(block, _)| block.len()).sum();
        let tokenizer = Arc::clone(tokenizer);
        // The counts stay in the cache; a failure is met again by the measurement.
        let _ = at_once(bytes, blocks, move |(block, key), wait| {
            tokenizer.count_once(key, block, wait).transpose()
        });
    }

    /// The encodings of the whole messages among `pieces` that a whole split must cut, made at
    /// once (C-159) when its work runs at once on the pool ([`super::pooled`]): each cuttable
    /// message no chunk can hold whole, by its block's count or width bound under a text form,
    /// by its own request count under a summed measure without a context, and by its text's
    /// width bound under every local measure. A cut lists its candidates from its message's
    /// encoding (S-E-46), so each of these is encoded by the split anyway; the others are
    /// encoded when a cut first reads them. Speculative, as [`Splitter::prefetch`] is.
    fn prefetch_cut_encodings(&self, pieces: &[Piece]) {
        let (Measure::Texts(tokenizer, _)
        | Measure::Request(tokenizer, ..)
        | Measure::Rendered(tokenizer, ..)
        | Measure::Registered { tokenizer, .. }) = self.measure
        else {
            return;
        };
        if !pooled() || tokenizer.counts_code_points() {
            return;
        }
        // A single record pays only per-record charges.
        let fixed = match self.measure {
            Measure::Texts(_, form) if !form.between() => {
                let Ok(separator) = self.separator(tokenizer, form) else {
                    return;
                };
                separator
            }
            _ => 0,
        };
        let room = self.room.get();
        let mut wanted: Vec<usize> = Vec::new();
        let mut texts = Vec::new();
        for piece in pieces {
            let message = piece.message;
            let Ok(source) = self.load(message) else {
                continue;
            };
            if !source.cuttable || self.encodings.borrow().contains_key(&message) || piece.projected
            {
                continue;
            }
            let over_bound = |text: &str| {
                tokenizer
                    .width()
                    .is_some_and(|w| text.chars().count().div_ceil(w) + fixed > room)
            };
            let Ok((content, cut)) = self.cut_source(message) else {
                continue;
            };
            let cut_text = cut.text(content);
            let over = if let Measure::Texts(_, form) = self.measure {
                match self.piece_counts.borrow().get(piece) {
                    Some(Some(count)) => count + fixed > room,
                    Some(None) => false,
                    None => {
                        matches!(self.block(form, piece), Ok(Some(block)) if over_bound(&block))
                    }
                }
            } else {
                let alone = self.context.is_empty()
                    && self
                        .alone
                        .borrow()
                        .get(piece)
                        .is_some_and(|(count, _)| *count > room);
                alone || over_bound(cut_text)
            };
            if over {
                wanted.push(message);
                let digest = tokenizer.caches().then(|| self.cut_digest(message, cut));
                texts.push((cut_text.to_owned(), digest));
            }
        }
        let bytes = texts.iter().map(|(text, _)| text.len()).sum();
        let tokenizer = Arc::clone(tokenizer);
        let encodings = at_once(bytes, texts, move |(text, digest), wait| {
            tokenizer
                .encode_cached_with_digest(text, wait, || {
                    digest.expect("a local tokenizer has a digest")
                })
                .transpose()
        });
        for (message, encoding) in wanted.into_iter().zip(encodings) {
            if let Ok(encoding) = encoding {
                self.encodings.borrow_mut().insert(message, encoding);
            }
        }
    }

    /// Each piece's own request count under a local summed measure, counted at once, exact up
    /// to the limit's power-of-two probe, as [`Splitter::alone`] keeps it.
    fn prefetch_alone(&self, pieces: &[Piece]) {
        let probe = self
            .settings
            .limit
            .checked_next_power_of_two()
            .unwrap_or(usize::MAX);
        let wanted: Vec<Vec<Piece>> = pieces
            .iter()
            .filter(|p| !self.alone.borrow().contains_key(p))
            .map(|p| vec![*p])
            .collect();
        for (request, count) in self.counted_at_once(wanted, probe) {
            self.alone
                .borrow_mut()
                .insert(request[0], (count, count <= probe));
        }
    }

    /// Each request's count as it is sent under a local summed measure, counted at once to
    /// `cap`, as [`Splitter::sent_once`] keeps it.
    fn prefetch_sent(&self, requests: &[Vec<Piece>], cap: usize) {
        let wanted: Vec<Vec<Piece>> = requests
            .iter()
            .filter(|r| !self.sent_counts.borrow().contains_key(*r))
            .cloned()
            .collect();
        for (request, count) in self.counted_at_once(wanted, cap) {
            self.sent_counts
                .borrow_mut()
                .insert(request, (count, count <= cap));
        }
    }

    /// The requests' counts as a local summed measure sends them ([`Splitter::sent`]), exact up
    /// to `cap`, when the work runs at once on the pool ([`super::pooled`]): each request
    /// written here in order ([`Splitter::rendering`]), and only the counts run at once (C-159).
    /// A request that cannot be written or counted is left out, for the measurement that reads
    /// it, which reports the failure where the split meets it. Nothing under another measure.
    fn counted_at_once(&self, requests: Vec<Vec<Piece>>, cap: usize) -> Vec<(Vec<Piece>, usize)> {
        let Measure::Request(tokenizer, ..) = self.measure else {
            return Vec::new();
        };
        if !self.measure.sums() || requests.is_empty() || !pooled() {
            return Vec::new();
        }
        let mut wanted: Vec<Vec<Piece>> = Vec::new();
        let mut renderings: Vec<(String, usize)> = Vec::new();
        for request in requests {
            if let Ok(rendering) = self.rendering(&request) {
                wanted.push(request);
                renderings.push(rendering);
            }
        }
        let bytes = renderings.iter().map(|(r, _)| r.len()).sum();
        let tokenizer = Arc::clone(tokenizer);
        let counts = at_once(bytes, renderings, move |(rendering, margin), wait| {
            counted(&tokenizer, rendering, *margin, cap, None, wait).transpose()
        });
        wanted
            .into_iter()
            .zip(counts)
            .filter_map(|(request, count)| Some((request, count.ok()?)))
            .collect()
    }

    fn bounded_chunks(&self, last: usize) -> Result<Option<Vec<Vec<Piece>>>, TokenError> {
        let count = match (self.settings.anchor, self.read) {
            (Anchor::Start, Read::Oldest(k)) | (Anchor::End, Read::Newest(k)) => k,
            (Anchor::Hybrid, Read::Newest(1)) => 1,
            _ => return Ok(None),
        };
        // For nonadditive measures an overflowing prefix or suffix can still
        // belong to a request that fits as a whole (S-E-51).
        if !matches!(self.measure, Measure::Texts(..))
            && !self.measure.sums()
            && !self.measure.host_wire()
            && self.previous(last).is_some()
        {
            let all = self.input_pieces()?;
            if self.fits(&all)? {
                return Ok(Some(vec![all]));
            }
        }
        Ok(Some(match self.settings.anchor {
            Anchor::Start => self.chunks_from_start(0, Some(count))?,
            Anchor::End => self.chunks_from_end(Some(count))?,
            Anchor::Hybrid => vec![self.newest_chunk(self.whole(last)?)?.0],
        }))
    }

    fn input_pieces(&self) -> Result<Vec<Piece>, TokenError> {
        (0..self.messages.len())
            .filter(|m| !self.context.contains(m))
            .map(|m| self.whole(m))
            .collect()
    }

    fn fits(&self, pieces: &[Piece]) -> Result<bool, TokenError> {
        self.fits_at(pieces, self.room.get())
    }

    fn fits_at(&self, pieces: &[Piece], room: usize) -> Result<bool, TokenError> {
        if let Measure::Request(tokenizer, _, RequestForm::Wire) = self.measure
            && tokenizer.has_word_floor()
            && (!pieces.is_empty() || !self.context.is_empty())
        {
            let (rendering, margin) = self.rendering(&self.with_context_pieces(pieces)?)?;
            if tokenizer.words_exceed(&rendering, room.saturating_sub(margin)) {
                return Ok(false);
            }
            return Ok(self.count_rendering(tokenizer, &rendering, margin, room)? <= room);
        }
        Ok(self.size(pieces, room)? <= room)
    }

    /// Whether a chunk fits whose piece `next` is the rest of a message being cut: its rests
    /// are mostly over the room, each sharing its start or its end with the one before, so
    /// the cover proof bounds them (S-E-44).
    fn fits_with_rest(&self, pieces: &[Piece], next: &Piece) -> Result<bool, TokenError> {
        if !next.projected {
            return self.fits(pieces);
        }
        self.proving(Proving::Rest, || self.fits(pieces))
    }

    /// `measure` with the cover proof bounding the blocks of `kind`.
    fn proving<T>(
        &self,
        kind: Proving,
        measure: impl FnOnce() -> Result<T, TokenError>,
    ) -> Result<T, TokenError> {
        let before = self.proving.replace(Some(kind));
        let found = measure();
        self.proving.set(before);
        found
    }

    /// The cover proof's memo for the blocks under way, when the measurement expects them over
    /// the room.
    fn cover(&self) -> Option<RefMut<'_, CoverMemo>> {
        Some(match self.proving.get()? {
            Proving::Rest => self.rest_cover.borrow_mut(),
            Proving::Candidates => self.candidate_cover.borrow_mut(),
        })
    }

    /// A piece's wire message (S-E-45): the whole message, or the piece's projection.
    fn wire(&self, piece: &Piece) -> Result<Value, TokenError> {
        let message = self.load(piece.message)?;
        if !piece.projected {
            return Ok(message.wire.clone());
        }
        let calls = calls_of(&message.wire, self.measure.cuts_calls());
        let (text, points) = self.indexed(piece.message)?;
        project(message, piece, &calls, Projection::Indexed(text, points))
    }

    /// The local tokenizer a cut inside a message encodes with (S-E-41).
    fn tokenizer(&self, message: usize) -> Result<&LocalTokenizer, TokenError> {
        match self.measure {
            Measure::Texts(t, _)
            | Measure::Request(t, _, _)
            | Measure::Rendered(t, ..)
            | Measure::Built(BuiltMeasure(Some(t)))
            | Measure::Registered { tokenizer: t, .. }
            | Measure::Remote(_, _, _, Some(t)) => Ok(t),
            Measure::Built(BuiltMeasure(None)) | Measure::Remote(_, _, _, None) => {
                Err(TokenError::new(
                    "token_count_unavailable",
                    format!(
                        "cannot split the input: message {message} is over max_input_tokens {} \
                     alone, and cutting inside it needs token positions, which a tokenize \
                     endpoint does not return",
                        self.settings.limit
                    ),
                ))
            }
        }
    }

    /// The encoding of a message's text alone (S-E-41), once per split.
    fn encoding(&self, message: usize) -> Result<Arc<Encoding>, TokenError> {
        if let Some(found) = self.encodings.borrow().get(&message) {
            return Ok(found.clone());
        }
        let (content, cut) = self.cut_source(message)?;
        let found = self
            .tokenizer(message)?
            .encode_cached_with_digest(cut.text(content), true, || self.cut_digest(message, cut))
            .map(waited)?;
        self.encodings.borrow_mut().insert(message, found.clone());
        Ok(found)
    }

    /// The candidate cut positions of a message (S-E-46): its encoding's token boundaries,
    /// whitespace-ending ones first. They are kept across scans beside the encoding they come
    /// from, a spare entry of 300 s by tokenizer and text (PM-92), so a later turn that cuts the
    /// same message to another room reads them again without rebuilding them.
    fn boundaries(&self, message: usize) -> Result<Arc<Boundaries>, TokenError> {
        if let Some(found) = self.boundaries.borrow().get(&message) {
            return Ok(found.clone());
        }
        let (content, cut) = self.cut_source(message)?;
        let tokenizer = self.tokenizer(message)?;
        // Built-in input builders place text independently of the wire piece. Either side
        // of whitespace is a boundary in their rendering.
        let after_space = matches!(self.measure, Measure::Rendered(..))
            || matches!(self.measure, Measure::Texts(_, form) if form.plan.after_space
            );
        let key = tokenizer.caches().then(|| {
            cache::key(
                "split-boundaries-v3",
                tokenizer.digest(),
                &[&self.cut_digest(message, cut), &[u8::from(after_space)]],
            )
        });
        if let Some(found) = key.as_ref().and_then(cache::cut::<Boundaries>) {
            self.boundaries.borrow_mut().insert(message, found.clone());
            return Ok(found);
        }
        let build = |encoding: &Encoding| {
            let (text, points) = cut.indexed(content);
            Arc::new(Boundaries::new(
                text,
                points.len(),
                &encoding.offsets,
                after_space,
            ))
        };
        let found = if tokenizer.counts_code_points() {
            let (text, points) = cut.indexed(content);
            Arc::new(Boundaries::code_points(text, points.len(), after_space))
        } else if let Some(answers) = tokenizer.host_answers() {
            let (encoding, found) =
                answers.encoding_boundaries(cut.text(content), after_space, build)?;
            self.encodings.borrow_mut().insert(message, encoding);
            found
        } else {
            build(self.encoding(message)?.as_ref())
        };
        if let Some(key) = key {
            cache::store_cut(&key, Arc::clone(&found), found.allocated_bytes());
        }
        self.boundaries.borrow_mut().insert(message, found.clone());
        Ok(found)
    }

    /// The code points of a message where a run of overlap whitespace starts.
    fn space_starts(&self, message: usize) -> Result<Arc<Vec<usize>>, TokenError> {
        if let Some(found) = self.spaces.borrow().get(&message) {
            return Ok(found.clone());
        }
        let mut starts = Vec::new();
        let mut before_is_space = true;
        for (index, c) in self.cut_text(message)?.chars().enumerate() {
            let is_space = overlap_space(c);
            if is_space && !before_is_space {
                starts.push(index);
            }
            before_is_space = is_space;
        }
        let starts = Arc::new(starts);
        self.spaces.borrow_mut().insert(message, starts.clone());
        Ok(starts)
    }

    /// The key of a cut's result (PM-93): the measure, the limit, the cut, the message cut
    /// and every other piece of the chunk by what its measure reads. Shared wire cuts
    /// use their pinned remote tokenizer identity.
    fn cut_key(
        &self,
        cut: Cut,
        before: &[Piece],
        after: &[Piece],
        remote: Option<&[u8; 32]>,
    ) -> Result<Option<cache::Key>, TokenError> {
        let (identity, tag) = if let Some(identity) = remote {
            (*identity, b"host-wire".to_vec())
        } else if let Some(host) = self.host_text_cut(cut.list, before, after) {
            host
        } else if let Some((tokenizer, tag)) = measure_tag(self.measure) {
            (tokenizer.identity(), tag)
        } else {
            return Ok(None);
        };
        let numbers = [
            self.room.get(),
            usize::from(cut.side == Side::End),
            usize::from(cut.list),
            cut.fixed,
            cut.bound.map_or(0, |b| b + 1),
            cut.extra.map_or(0, |e| e + 1),
        ];
        let numbers: Vec<u8> = numbers
            .iter()
            .flat_map(|n| (*n as u64).to_le_bytes())
            .collect();
        let context: Vec<Piece> = self
            .context
            .iter()
            .map(|&m| self.whole(m))
            .collect::<Result<_, _>>()?;
        // Each other piece's place in the chunk and range, beside its message's identity.
        let mut ranges: Vec<[u8; 25]> = Vec::new();
        for (side, pieces) in [(0u64, &context[..]), (1, before), (2, after)] {
            for piece in pieces {
                let mut range = [0u8; 25];
                range[..8].copy_from_slice(&side.to_le_bytes());
                range[8..16].copy_from_slice(&(piece.start as u64).to_le_bytes());
                range[16..24].copy_from_slice(&(piece.end as u64).to_le_bytes());
                range[24] = u8::from(piece.projected);
                ranges.push(range);
            }
        }
        // A summed measure's chunk of more than the piece pays the framing, which the whole
        // input decides.
        let lone = context.is_empty() && before.is_empty() && after.is_empty();
        let framing = if self.measure.sums() && !lone {
            self.framing()?
        } else {
            0
        }
        .to_le_bytes();
        let mut parts: Vec<&[u8]> = vec![&tag, &numbers, &framing];
        self.identity(cut.message, &mut parts)?;
        let others = context.iter().chain(before).chain(after);
        for (piece, range) in others.zip(&ranges) {
            parts.push(range);
            self.identity(piece.message, &mut parts)?;
        }
        Ok(Some(cache::key("split-cut-v7", identity, &parts)))
    }

    /// A verified host tokenizer shares rank geometry by its asset and host fit mode.
    /// An unpinned Pair keeps the existing cache scope of a single rendered record.
    fn host_text_cut(
        &self,
        list: u8,
        before: &[Piece],
        after: &[Piece],
    ) -> Option<(cache::Key, Vec<u8>)> {
        let Measure::Texts(tokenizer, form) = self.measure else {
            return None;
        };
        if !form.ranked() {
            return None;
        }
        let answers = tokenizer.host_answers()?;
        let ranked = list == 2;
        let identity = match (ranked, answers.pinned_identity()) {
            (true, Some(identity)) => identity,
            _ if form.wire()
                && self.context.is_empty()
                && before.is_empty()
                && after.is_empty() =>
            {
                answers.host_tokenizer_cache_identity()?
            }
            _ => return None,
        };
        let mut tag = form.tag();
        if ranked {
            // A width proof can replace the overflow count that steers interpolation.
            tag.extend_from_slice(&(tokenizer.width().unwrap_or(0) as u64).to_le_bytes());
        }
        Some((identity, tag))
    }

    /// The longest fitting candidate of `cut` (S-E-46), in a chunk of `before`, the piece, and
    /// `after`, from the cut cache when a scan made this cut before; only a cut not cached
    /// lists its candidates, from the message's encoding.
    fn longest(
        &self,
        cut: Cut,
        before: &[Piece],
        after: &[Piece],
    ) -> Result<Option<Piece>, TokenError> {
        let wire = self.shared_inside_cut(cut.message)?;
        let key = self.cut_key(cut, before, after, wire)?;
        let shared_key = wire
            .zip(key)
            .map(|(_, key)| crate::services::shared::key(b"wire-inside-cut/1", &[&key]));
        if let Some(shared_key) = shared_key {
            cache::shared_plan_fault(shared_key)?;
        }
        let found = key.as_ref().and_then(cache::cut::<CutFound>);
        let found = match (found, shared_key) {
            (Some(found), _) => Some(found),
            (None, Some(shared_key)) => {
                self.read_inside_cut(cut, key.expect("shared cut key"), shared_key, before, after)?
            }
            _ => None,
        };
        if let Some(found) = found {
            if let Some(shared_key) = shared_key {
                self.restored_wire_cut.set(true);
                shared::remember_cut(
                    self,
                    cut.message,
                    shared_key,
                    shared::CutGeometry::Inside(found.piece),
                )?;
            }
            // A cut read from the cache measures nothing.
            self.measurements.borrow_mut().push(0);
            return Ok(found.piece.map(|(start, end)| Piece {
                message: cut.message,
                start,
                end,
                projected: true,
            }));
        }
        if self.measure.host_wire() && self.host_metadata_overflows(cut)? {
            return Ok(None);
        }
        let (best, measured) = match self.search_suffix(cut, before, after)? {
            Some(found) => found,
            None => self.search_whole(cut, before, after)?,
        };
        if measured == 0 {
            return Ok(None);
        }
        self.measurements.borrow_mut().push(measured);
        if let Some(key) = key {
            let found = Arc::new(CutFound {
                piece: best.map(|p| (p.start, p.end)),
            });
            cache::store_cut(&key, Arc::clone(&found), 0);
            if let Some(shared_key) = shared_key
                && !shared::remember_cut(
                    self,
                    cut.message,
                    shared_key,
                    shared::CutGeometry::Inside(found.piece),
                )?
            {
                shared::put_cut(shared_key, &*found)?;
            }
        }
        Ok(best)
    }

    fn search_whole(
        &self,
        cut: Cut,
        before: &[Piece],
        after: &[Piece],
    ) -> Result<(Option<Piece>, usize), TokenError> {
        let found = self.boundaries(cut.message)?;
        let list = if cut.list == 0 {
            &found.white
        } else {
            &found.all
        };
        let ranks = match (cut.side, cut.bound) {
            (_, None) => 0..list.len(),
            (Side::Start, Some(floor)) => list.before(floor.saturating_add(1))..list.len(),
            (Side::End, Some(ceiling)) => 0..list.before(ceiling),
        };
        let candidates = Candidates {
            message: cut.message,
            fixed: cut.fixed,
            side: cut.side,
            positions: list,
            ranks,
            extra: cut.extra,
            origin: 0,
        };
        if candidates.len() == 0 {
            return Ok((None, 0));
        }
        self.search(&candidates, &found, None, before, after)
    }

    /// A bounded end cut begins with the short candidates at the end of this message.
    /// When the short search needs earlier boundaries, encode only the omitted prefix.
    fn search_suffix(
        &self,
        cut: Cut,
        before: &[Piece],
        after: &[Piece],
    ) -> Result<Option<(Option<Piece>, usize)>, TokenError> {
        if self.settings.anchor != Anchor::End
            || !matches!(self.read, Read::Newest(_))
            || cut.side != Side::End
            || !matches!(self.measure, Measure::Texts(..) | Measure::Request(..))
            || self.encodings.borrow().contains_key(&cut.message)
            || self.boundaries.borrow().contains_key(&cut.message)
        {
            return Ok(None);
        }
        let (content, layout) = self.cut_source(cut.message)?;
        let text = layout.text(content);
        if cut.fixed != layout.indexed(content).1.len() {
            return Ok(None);
        }
        let tokenizer = self.tokenizer(cut.message)?;
        let after_space = matches!(self.measure, Measure::Texts(_, form) if form.plan.after_space);
        let bytes = self.room.get().saturating_mul(4).max(4096);
        if bytes > text.len() / 2
            || cache::encoding_digest(tokenizer.digest(), &self.cut_digest(cut.message, layout))
                .is_some()
        {
            return Ok(None);
        }
        let Some(seams) = tokenizer.suffix_seams() else {
            return Ok(None);
        };
        if cut.list == 0 && !text.chars().any(char::is_whitespace) {
            // The projected whole message is still a candidate, even with no whitespace.
            let Some(start) = cut.extra else {
                return Ok(Some((None, 0)));
            };
            let piece = Piece {
                message: cut.message,
                start,
                end: cut.fixed,
                projected: true,
            };
            let all: Vec<_> = before
                .iter()
                .copied()
                .chain([piece])
                .chain(after.iter().copied())
                .collect();
            return Ok(Some((self.fits(&all)?.then_some(piece), 1)));
        }
        let start = text.ceil_char_boundary(text.len() - bytes);
        let Some(seam) = seams.find(&text[start..], false) else {
            return Ok(None);
        };
        let (prefix, suffix) = text.split_at(start + seam);
        let encoding = tokenizer.encode_cached(suffix)?;
        let length = suffix.chars().count();
        let origin = cut.fixed - length;
        let found = Boundaries::new(suffix, length, &encoding.offsets, after_space);
        let positions = if cut.list == 0 {
            &found.white
        } else {
            &found.all
        };
        let candidates = Candidates {
            message: cut.message,
            fixed: cut.fixed,
            side: cut.side,
            positions,
            ranks: 0..positions.before(cut.bound.unwrap_or(cut.fixed).saturating_sub(origin)),
            extra: None,
            origin,
        };
        let (piece, measured) =
            self.search(&candidates, &found, Some(&encoding.offsets), before, after)?;
        if piece.is_some() {
            return Ok(Some((piece, measured)));
        }
        // The seam excludes crossing model tokens and added tokens. The identity processor
        // emits both parts as-is, so concatenation gives the whole encoding and its offsets.
        let mut whole = Arc::unwrap_or_clone(tokenizer.encode_cached(prefix)?);
        whole.ids.extend_from_slice(&encoding.ids);
        whole.offsets.extend(
            encoding
                .offsets
                .iter()
                .map(|&(a, b)| (a + origin, b + origin)),
        );
        self.encodings
            .borrow_mut()
            .insert(cut.message, Arc::new(whole));
        Ok(None)
    }

    fn shared_inside_cut(&self, message: usize) -> Result<Option<&[u8; 32]>, TokenError> {
        let Some(identity) = self.shared_wire_identity() else {
            return Ok(None);
        };
        if self.messages.len() < 2 || cache::active_shared().is_none() {
            return Ok(None);
        }
        Ok((self.load(message)?.text.len() >= 65_536).then_some(identity))
    }

    fn read_inside_cut(
        &self,
        cut: Cut,
        local: cache::Key,
        key: crate::services::call::CallKey,
        before: &[Piece],
        after: &[Piece],
    ) -> Result<Option<Arc<CutFound>>, TokenError> {
        let cached = match shared::family_cut(self, cut.message, key)? {
            Some(shared::CutGeometry::Inside(piece)) => Some(CutFound { piece }),
            Some(shared::CutGeometry::Overlap(_)) => return Err(shared::reject_cut(key)),
            None => shared::read_cut::<serde_json::Value>(key)?
                .map(|found| {
                    serde_json::from_value::<CutFound>(found).map_err(|_| shared::reject_cut(key))
                })
                .transpose()?,
        };
        let result = cached.filter(|found| {
            found.piece.is_none_or(|(start, end)| {
                start < end
                    && match cut.side {
                        Side::Start => {
                            start == cut.fixed && cut.bound.is_none_or(|bound| end > bound)
                        }
                        Side::End => {
                            end == cut.fixed && cut.bound.is_none_or(|bound| start < bound)
                        }
                    }
            })
        });
        if cached.is_none() {
            return Ok(None);
        }
        let Some(found) = result else {
            return Err(shared::reject_cut(key));
        };
        if let Some((start, end)) = found.piece {
            if end > self.length(cut.message)? {
                return Err(shared::reject_cut(key));
            }
            let mut chunk = Vec::with_capacity(before.len() + 1 + after.len());
            chunk.extend_from_slice(before);
            chunk.push(Piece {
                message: cut.message,
                start,
                end,
                projected: true,
            });
            chunk.extend_from_slice(after);
            if !self.restored_chunk_fits(&chunk)? {
                return Err(shared::reject_oversized_plan(key));
            }
        }
        let found = Arc::new(found);
        cache::store_cut(&local, Arc::clone(&found), 0);
        Ok(Some(found))
    }

    /// Empty content may cost more tokens than a nonempty piece. Only the fixed wire
    /// metadata can prove overflow. Its text count is already warm from the empty probe.
    fn host_metadata_overflows(&self, cut: Cut) -> Result<bool, TokenError> {
        let limit = self.settings.limit;
        let empty = Piece {
            message: cut.message,
            start: cut.fixed,
            end: cut.fixed,
            projected: true,
        };
        if self.alone(&empty, limit)? <= limit {
            return Ok(false);
        }
        let source = self.load(cut.message)?;
        let holds_text = source
            .wire
            .get_attr("content")
            .is_ok_and(|content| content.as_str().is_some() || content.kind() == ValueKind::Seq);
        if matches!(cut.side, Side::Start)
            && source.role == "assistant"
            && ["tool_calls", "refusal"].iter().any(|key| {
                source
                    .wire
                    .get_attr(key)
                    .is_ok_and(|value| !value.is_undefined())
            })
        {
            // A prefix that reaches the message end may carry different metadata.
            return Ok(false);
        }
        let wire = self.wire(&empty)?;
        let metadata = Value::from_pairs(
            pairs_of(&wire)?
                .into_iter()
                .filter(|(key, _)| key.as_str() != Some("content")),
        );
        let Measure::Remote(source, counter, _, _) = self.measure else {
            unreachable!("only a host wire measure counts fixed wire metadata");
        };
        if holds_text && counter.metadata_width_proves_overflow(&metadata, limit) {
            return Ok(true);
        }
        Ok(
            remote_request_count_up_to(source, counter.as_ref(), &[metadata], &[], &[], limit)?
                > limit,
        )
    }

    /// S-E-46's search and how many candidates it measured. Estimates grow with the piece, so
    /// the longest candidate within a target is found by bisection over the ranked candidates,
    /// never by listing them.
    #[expect(
        clippy::too_many_lines,
        reason = "the candidate ordering and fit probes share one search"
    )]
    fn search(
        &self,
        candidates: &Candidates<'_>,
        boundaries: &Boundaries,
        suffix_offsets: Option<&[(usize, usize)]>,
        before: &[Piece],
        after: &[Piece],
    ) -> Result<(Option<Piece>, usize), TokenError> {
        let count = candidates.len();
        let limit = self.room.get();
        let others = {
            let mut rest: Vec<Piece> = before.to_vec();
            if self.measure.host_wire() {
                rest.push(Piece {
                    message: candidates.message,
                    start: candidates.fixed,
                    end: candidates.fixed,
                    projected: true,
                });
            }
            rest.extend_from_slice(after);
            self.size(
                &rest,
                if self.measure.host_wire() {
                    limit
                } else {
                    usize::MAX
                },
            )?
        };
        let whole_encoding;
        let offsets: &[(usize, usize)] = if let Some(offsets) = suffix_offsets {
            offsets
        } else if !boundaries.needs_offsets() {
            &[]
        } else {
            whole_encoding = self.encoding(candidates.message)?;
            &whole_encoding.offsets
        };
        let estimate = |rank: usize| {
            let piece = candidates.piece(rank);
            others
                + boundaries.tokens_inside(
                    offsets,
                    piece.start - candidates.origin,
                    piece.end - candidates.origin,
                )
        };
        // Estimates are ordered for an exact suffix. The longest retained candidate must
        // overflow so both the initial probe and its successor are present.
        if candidates.origin != 0 && (count < 2 || estimate(count - 1) <= limit) {
            return Ok((None, 0));
        }
        // The longest rank below `end` whose estimate is at most `target`.
        let last_within = |end: usize, target: usize| {
            let (mut low, mut high) = (0, end);
            while low < high {
                let middle = usize::midpoint(low, high);
                if estimate(middle) <= target {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            low.checked_sub(1)
        };
        let chunk = |piece: Piece| -> Vec<Piece> {
            let mut pieces = before.to_vec();
            pieces.push(piece);
            pieces.extend_from_slice(after);
            pieces
        };
        // A measurement decides whether the candidate fits, which the capped sums and the
        // width proof answer exactly. The overshoot that steers the search is how far a
        // candidate's exact size passed its estimate, counted only once the search reads it,
        // so the proofs never change which piece is kept (S-E-44).
        let mut over: Vec<(Piece, usize)> = Vec::new();
        let mut exact: HashMap<Piece, usize> = HashMap::new();
        let mut tried = Marks::new(count);
        let mut best = None;
        let try_rank = |rank: usize,
                        best: &mut Option<usize>,
                        over: &mut Vec<(Piece, usize)>|
         -> Result<(), TokenError> {
            let piece = candidates.piece(rank);
            if self.size(&chunk(piece), limit)? <= limit {
                *best = Some(rank);
            } else {
                over.push((piece, estimate(rank)));
            }
            Ok(())
        };
        let start = last_within(count, limit).unwrap_or(0);
        let first: Vec<usize> = [Some(start), (start + 1 < count).then_some(start + 1)]
            .into_iter()
            .flatten()
            .collect();
        // Both are measured. When they can be counted at once on the pool, their counts are
        // made first, together. The longer, whose estimate is over the room, is first bounded
        // by the cover proof only when the two are short: a long candidate's cold cover
        // proof costs about what its count does and seldom settles it, so it is counted
        // outright (T1c: +8% wall on the one-thread PM-112 split with the proof, the same
        // encodes).
        let pieces: Vec<Piece> = first.iter().map(|&r| candidates.piece(r)).collect();
        let mut bytes = 0usize;
        for p in &pieces {
            bytes += self.text(p)?.len();
        }
        if pieces.len() > 1 && parallel(bytes) {
            let chunks: Vec<Vec<Piece>> = pieces.iter().map(|&p| chunk(p)).collect();
            self.prefetch(&pieces, &chunks, others);
        }
        let long = bytes >= AT_ONCE_BYTES;
        for &rank in &first {
            tried.set(rank);
            if rank == start || long {
                try_rank(rank, &mut best, &mut over)?;
            } else {
                self.proving(Proving::Candidates, || try_rank(rank, &mut best, &mut over))?;
            }
        }
        // Shorter each time until one fits or none is left: the longest whose estimate is at
        // most the room less the largest overshoot. A wire estimate can be off by the
        // entire room when the encoding used merges that the piece loses. Halve the
        // remaining ranks in that case. After a fit, revisit skipped ranks up to the
        // closest measured failure, since measured sizes may be nonmonotone.
        let mut below = start;
        let mut failed_above = start;
        while best.is_none() && below > 0 {
            let mut overshoot = 0usize;
            for (piece, estimated) in &over {
                let size = if let Some(size) = exact.get(piece) {
                    *size
                } else {
                    let size = self.size(&chunk(*piece), usize::MAX)?;
                    exact.insert(*piece, size);
                    size
                };
                overshoot = overshoot.max(size.saturating_sub(*estimated));
            }
            let target = limit.saturating_sub(overshoot);
            failed_above = below;
            if let Some(next) = last_within(below, target) {
                tried.set(next);
                try_rank(next, &mut best, &mut over)?;
                below = next;
            } else if self.measure.host_wire() {
                // The overshoot can exhaust the whole estimate when a piece loses the whole
                // encoding's merges. Probe beside the halfway estimate in the same host batch:
                // its predecessor may fit when it does not, and its successor can close the
                // bracket without speculatively sending thousands of overlapping pieces.
                let middle = below / 2;
                let last = (middle + 1).min(below - 1);
                let ranks = middle.saturating_sub(1)..=last;
                let pieces: Vec<_> = ranks
                    .clone()
                    .rev()
                    .map(|rank| candidates.piece(rank))
                    .collect();
                if pieces.len() > 1 {
                    self.prefetch_paid_correction(&pieces, limit, None)?;
                }
                for rank in ranks.rev() {
                    tried.set(rank);
                    try_rank(rank, &mut best, &mut over)?;
                    below = rank;
                    if best.is_some() {
                        break;
                    }
                    failed_above = rank;
                }
            } else {
                below -= 1;
                tried.set(below);
                try_rank(below, &mut best, &mut over)?;
            }
        }
        if let Some(fit) = best {
            let reference = if fit + 2 < failed_above {
                self.stable_fit(
                    candidates.piece(fit),
                    candidates.side,
                    limit,
                    others,
                    0,
                    None,
                )?
            } else {
                None
            };
            let mut skipped = (fit + 1..failed_above)
                .rev()
                .filter(|&rank| !tried.contains(rank));
            let paid = self.measure.host_wire()
                || matches!(self.measure, Measure::Texts(tokenizer, _) if !tokenizer.caches());
            let checked = self.proving(Proving::Candidates, || {
                let mut checked = 0;
                while let Some(rank) = skipped.next() {
                    // Try the longest skipped boundary on its own. If it fails, read the
                    // remaining paid corrections in capped batches to avoid serial probes.
                    let group = if paid && checked > 0 {
                        std::iter::once(rank)
                            .chain(skipped.by_ref().take(7))
                            .collect::<Vec<_>>()
                    } else {
                        vec![rank]
                    };
                    if group.len() > 1 {
                        let pieces: Vec<_> =
                            group.iter().map(|&rank| candidates.piece(rank)).collect();
                        self.prefetch_paid_correction(&pieces, limit, reference.as_ref())?;
                    }
                    for rank in group {
                        checked += 1;
                        let piece = candidates.piece(rank);
                        let fits = match self.stable_recheck(reference.as_ref(), piece)? {
                            Some(fits) => fits,
                            None => self.size(&chunk(piece), limit)? <= limit,
                        };
                        if fits {
                            best = Some(rank);
                            return Ok(checked);
                        }
                    }
                }
                Ok(checked)
            })?;
            return Ok((
                best.map(|rank| candidates.piece(rank)),
                tried.count() + checked,
            ));
        }
        if candidates.origin != 0 {
            // Real sizes need not follow their estimates. The whole search can still find
            // a fit among the omitted candidates.
            return Ok((None, tried.count()));
        }
        // Only a cut with no fitting candidate fails: before it does, the candidates the
        // estimates passed over are measured, longest first, until one fits. Each is first
        // bounded by the cover proof (S-E-44), which decides most of them without an encode;
        // neighbouring candidates' blocks differ only where the candidates end, so each is
        // spelled again only there. The proof is exact about fitting, so the piece kept is the
        // one full counts would keep.
        self.proving(Proving::Candidates, || {
            let mut rank = count;
            while best.is_none() && rank > 0 {
                rank -= 1;
                if !tried.contains(rank) {
                    tried.set(rank);
                    try_rank(rank, &mut best, &mut over)?;
                }
            }
            Ok(())
        })?;
        Ok((best.map(|rank| candidates.piece(rank)), tried.count()))
    }

    /// Refine skipped candidates' estimates using an exact count already paid by the search.
    /// A proved seam inside that block lets the count of its short changing end determine the
    /// count of the stable part without encoding it again.
    fn stable_fit(
        &self,
        fit: Piece,
        side: Side,
        limit: usize,
        others: usize,
        reserve: usize,
        prepared: Option<Cow<'_, str>>,
    ) -> Result<Option<StableFit<'_>>, TokenError> {
        let Measure::Texts(tokenizer, form) = self.measure else {
            return Ok(None);
        };
        if !form.stable_json()
            || !(tokenizer.caches() || tokenizer.has_host_candidate_seams())
            || self.text(&fit)?.len() < AT_ONCE_BYTES
        {
            return Ok(None);
        }
        let Some(total) = self.piece_counts.borrow().get(&fit).copied().flatten() else {
            return Ok(None);
        };
        let reference = match prepared {
            Some(block) => block,
            None => self
                .block(form, &fit)?
                .expect("the ranked JSON form renders every piece"),
        };
        let Some((_, body)) = reference.split_once(", \"content\": \"") else {
            return Ok(None);
        };
        let Some(content) = body.strip_suffix("\"}") else {
            return Ok(None);
        };
        let reserve = content.ceil_char_boundary(reserve.min(content.len() / 8));
        let Some(at) = tokenizer.candidate_seam(&content[reserve..], side == Side::Start) else {
            return Ok(None);
        };
        let seam = reference.len() - body.len() + reserve + at;
        let changing = match side {
            Side::Start => &reference[seam..],
            Side::End => &reference[..seam],
        };
        let changing_count = tokenizer.block_counts(&[changing])?[0];
        let Some(stable) = total.checked_sub(changing_count) else {
            return Ok(None);
        };
        let separator = self.separator(tokenizer, form)?;
        let fixed = others.saturating_add(separator).saturating_add(stable);
        let Some(room) = limit.checked_sub(fixed) else {
            return Ok(None);
        };
        Ok(Some(StableFit {
            tokenizer,
            reference: reference.into_owned(),
            seam,
            side,
            stable,
            room,
        }))
    }

    /// The cached stable count plus a bound for the changed part (S-E-44). The tokenizer
    /// counts only that part if the bound cannot decide the fit.
    fn stable_recheck(
        &self,
        reference: Option<&StableFit<'_>>,
        piece: Piece,
    ) -> Result<Option<bool>, TokenError> {
        let Some(reference) = reference else {
            return Ok(None);
        };
        let Measure::Texts(_, form) = self.measure else {
            return Ok(None);
        };
        let Some(block) = self.block(form, &piece)? else {
            return Ok(None);
        };
        let Some(changing) = reference.changing(&block) else {
            return Ok(None);
        };
        let size =
            reference
                .tokenizer
                .sized(&[changing], reference.room, self.cover().as_deref_mut())?;
        let fits = size <= reference.room;
        if fits {
            self.piece_counts
                .borrow_mut()
                .insert(piece, Some(reference.stable + size));
        }
        Ok(Some(fits))
    }

    /// Read consecutive correction candidates together. Counts of their own wire messages
    /// or builder blocks can be shared with the subsequent fit checks.
    fn prefetch_paid_correction(
        &self,
        pieces: &[Piece],
        limit: usize,
        reference: Option<&StableFit<'_>>,
    ) -> Result<(), TokenError> {
        if self.measure.host_wire() {
            self.sent(pieces, self.host_probe())?;
        } else if let Measure::Texts(tokenizer, form) = self.measure {
            let blocks: Vec<_> = pieces
                .iter()
                .map(|piece| self.block(form, piece))
                .collect::<Result<Vec<_>, _>>()?;
            let blocks: Vec<_> = blocks.iter().filter_map(Option::as_deref).collect();
            if let Some(reference) = reference {
                let mut changing = Vec::with_capacity(blocks.len());
                let mut whole = Vec::new();
                for block in blocks {
                    if let Some(end) = reference.changing(block) {
                        changing.push(end);
                    } else {
                        whole.push(block);
                    }
                }
                tokenizer.block_counts_up_to(&changing, reference.room)?;
                tokenizer.block_counts_up_to(&whole, limit)?;
            } else {
                tokenizer.block_counts_up_to(&blocks, limit)?;
            }
        }
        Ok(())
    }

    /// The longest start `[from, b)` of a message's text that fits before `after`.
    fn start_piece(
        &self,
        message: usize,
        from: usize,
        after: &[Piece],
    ) -> Result<Option<Piece>, TokenError> {
        let end = self.length(message)?;
        // A piece of whitespace alone is no cut at whitespace: a candidate must pass the first
        // character that is not whitespace.
        let first_text = from
            + self
                .text(&Piece {
                    message,
                    start: from,
                    end,
                    projected: true,
                })?
                .chars()
                .take_while(|c| c.is_whitespace())
                .count();
        for (list, floor) in [(0, first_text), (1, from)] {
            let cut = Cut {
                message,
                fixed: from,
                side: Side::Start,
                list,
                bound: Some(floor),
                extra: Some(end),
            };
            if let Some(piece) = self.longest(cut, &[], after)? {
                return Ok(Some(piece));
            }
        }
        Ok(None)
    }

    /// The longest end `[a, to)` of a message's text that fits before `after`.
    fn end_piece(
        &self,
        message: usize,
        to: usize,
        after: &[Piece],
        newest: bool,
    ) -> Result<Option<Piece>, TokenError> {
        if newest
            && to != 0
            && let Measure::Texts(tokenizer, form) = self.measure && form.ranked()
            && to == self.length(message)?
            // Pair's blank overhead includes the last tool call with empty arguments.
            // The ordinary zero-length projection below is the blank for text-only records.
            && (form.stable_json()
                || calls_of(&self.load(message)?.wire, true).is_empty())
        {
            return self.ranked_suffix(tokenizer, form, self.whole(message)?, after);
        }
        // A message cut on its own prefers whitespace. A suffix added beside whole messages
        // in the newest chunk can use the remaining room at any token boundary (C-841).
        let longest_suffix =
            !after.is_empty() && !matches!(self.measure, Measure::Texts(_, form) if form.wire());
        let trailing = if longest_suffix {
            0
        } else {
            self.text(&Piece {
                message,
                start: 0,
                end: to,
                projected: true,
            })?
            .chars()
            .rev()
            .take_while(|c| c.is_whitespace())
            .count()
        };
        let bounds = [(0, to - trailing), (1, to)];
        for &(list, ceiling) in &bounds[usize::from(longest_suffix)..] {
            let cut = Cut {
                message,
                fixed: to,
                side: Side::End,
                list,
                bound: Some(ceiling),
                extra: Some(0),
            };
            if let Some(piece) = self.longest(cut, &[], after)? {
                return Ok(Some(piece));
            }
        }
        Ok(None)
    }

    /// A judge's newest suffix, sized as its rendered records are sent.
    fn ranked_suffix(
        &self,
        tokenizer: &Arc<LocalTokenizer>,
        form: &TextForm,
        whole: Piece,
        after: &[Piece],
    ) -> Result<Option<Piece>, TokenError> {
        let message = whole.message;
        let to = whole.end;
        let cache_key = self.cut_key(
            Cut {
                message,
                fixed: to,
                side: Side::End,
                // Keep token-rank fits separate from the two boundary lists.
                list: 2,
                bound: None,
                extra: None,
            },
            &[],
            after,
            None,
        )?;
        if let Some(found) = cache_key.as_ref().and_then(cache::cut::<CutFound>) {
            self.measurements.borrow_mut().push(0);
            return Ok(found.piece.map(|(start, end)| Piece {
                start,
                end,
                projected: true,
                ..whole
            }));
        }
        let limit = self.room.get();
        let following = self.size(after, limit)?;
        let join = if form.wire() && (!after.is_empty() || !self.context.is_empty()) {
            self.separator(tokenizer, form)?
        } else {
            0
        };
        let room = limit.saturating_sub(following.saturating_add(join));
        let fixed = if form.between() {
            0
        } else {
            self.separator(tokenizer, form)?
        };
        let mut reference: Option<StableFit<'_>> = None;
        let mut measure = |piece| {
            if let Some(answers) = tokenizer
                .host_answers()
                .filter(|answers| !form.stable_json() || answers.uncapped_tokenizer().is_none())
            {
                // Pair's pinned count replaces a capped host reply. Match that reply's
                // overflow sentinel because its value steers the next rank.
                let overflow = if form.wire() && answers.pinned_identity().is_some() {
                    room.saturating_add(1)
                } else {
                    usize::MAX
                };
                return answers
                    .rendered_fit(
                        None,
                        room,
                        || {
                            self.render_block(form, &piece)
                                .map(|block| block.expect("the judge form renders every piece"))
                        },
                        || None,
                    )
                    .map(|count| count.min(overflow).saturating_add(fixed));
            }
            if !form.stable_json() {
                return self.sent(&[piece], usize::MAX);
            }
            let block = self
                .block(form, &piece)?
                .expect("the ranked JSON form renders every piece");
            if let Some(previous) = &reference
                && let Some(changing) = previous.changing(&block)
            {
                // Above-budget counts still steer Python's search.
                let tokens = tokenizer.block_counts(&[changing])?[0];
                return Ok(previous.stable + tokens + fixed);
            }
            // Interpolation needs the exact count even above the room. A lower
            // bound cannot decide this fit. Keep the rendered block for the seam.
            let count = tokenizer.block_counts_up_to(&[&block], usize::MAX)?[0];
            self.piece_counts.borrow_mut().insert(piece, Some(count));
            let tokens = count.saturating_add(fixed);
            if tokens != room {
                reference = self.stable_fit(piece, Side::End, usize::MAX, 0, 2048, Some(block))?;
            }
            Ok(tokens)
        };
        let empty = measure(Piece {
            start: to,
            projected: true,
            ..whole
        })?;
        let Some(guess) = room.checked_sub(empty).filter(|&keep| keep > 0) else {
            return Ok(None);
        };
        let found = self.measured_suffix(tokenizer, whole, room, empty, guess, measure)?;
        if let Some(key) = cache_key {
            let piece = found.map(|piece| (piece.start, piece.end));
            cache::store_cut(&key, Arc::new(CutFound { piece }), 0);
        }
        Ok(found)
    }

    /// Fit the suffix at encoder starts, with Python's first exact-fit stopping rule.
    fn classifier_suffix(
        &self,
        tokenizer: &Arc<LocalTokenizer>,
        whole: Piece,
        standalone: usize,
        newer: &[Piece],
    ) -> Result<Option<Piece>, TokenError> {
        let end = whole.end;
        if end == 0 {
            return Ok(None);
        }
        let limit = self.settings.limit;
        let piece = |start| Piece {
            start,
            projected: true,
            ..whole
        };
        let overhead = self.alone(&piece(end), standalone)?;
        let Some(guess) = standalone.checked_sub(overhead).filter(|&n| n != 0) else {
            return Ok(None);
        };
        let following = if self.context.is_empty() && !newer.is_empty() {
            let ordered: Vec<_> = newer.iter().copied().rev().collect();
            let count = self.sent_once(&ordered, limit)?;
            (count <= limit).then_some(count)
        } else {
            None
        };
        let (empty, room) = following.map_or((overhead, standalone), |n| (n, limit));
        let measure = |candidate| {
            if following.is_some() {
                let all: Vec<_> = std::iter::once(candidate)
                    .chain(newer.iter().copied().rev())
                    .collect();
                self.sent_once(&all, room)
            } else {
                self.alone(&candidate, room)
            }
        };
        self.measured_suffix(tokenizer, whole, room, empty, guess, measure)
    }

    /// Rank suffixes by the tokenizer's aligned starts and verify each rendered fit.
    /// Python stops on the first fit that fills the room. If even one source token is too
    /// large as rendered, find a fitting end by counting code-point suffixes.
    fn measured_suffix(
        &self,
        tokenizer: &Arc<LocalTokenizer>,
        whole: Piece,
        room: usize,
        empty: usize,
        guess: usize,
        mut measure: impl FnMut(Piece) -> Result<usize, TokenError>,
    ) -> Result<Option<Piece>, TokenError> {
        let end = whole.end;
        let piece = |start| Piece {
            start,
            projected: true,
            ..whole
        };
        let (text, index) = self.indexed(whole.message)?;
        let mut aligned = None;
        let owner = self.messages.text_owner(whole.message);
        let reusable = tokenizer
            .host_answers()
            .filter(|_| end >= TAIL_ALIGNMENT_CHARS);
        // For long host inputs Python first aligns at a rounded rank. Its accepted
        // start can differ from the one found by an unrounded local probe.
        let mut exact = if reusable.is_none() {
            ExactTail::new(tokenizer, text, index, guess, false)?
        } else {
            None
        };
        let mut measured = 0;
        let mut measure = |candidate| {
            measured += 1;
            measure(candidate)
        };
        let candidate = largest_filled_fit(end.saturating_mul(4), empty, room, guess, |keep| {
            if aligned.is_none()
                && let Some(answers) = reusable
            {
                let anchor = TailTokenStarts::fit_anchor(keep);
                aligned = Some(answers.tail_alignment(
                    whole.message,
                    anchor,
                    || *self.source_digest(whole.message),
                    || tail_token_starts(tokenizer, text, index, anchor, true, owner),
                )?);
            }
            let local = exact
                .as_mut()
                .map(|tail| tail.start(keep))
                .transpose()?
                .flatten();
            let start = if let Some(start) =
                local.or_else(|| aligned.as_ref().and_then(|starts| starts.start(keep)))
            {
                start
            } else {
                tail_token_starts(tokenizer, text, index, keep, false, owner)?
                    .start(keep)
                    .expect("an encoding through the requested suffix holds its start")
            };
            let candidate = piece(start);
            Ok((measure(candidate)?, candidate))
        })?;
        let found = if candidate.is_some() {
            candidate
        } else {
            // A source token can span several code points and still be too large as rendered.
            let kept = longest_by_counts(end, room, 1, |n| measure(piece(end - n)))?;
            (kept != 0).then(|| piece(end - kept))
        };
        self.measurements.borrow_mut().push(measured);
        Ok(found)
    }

    /// Pack a stock classifier trim using Python's one-message counts and framing. The
    /// complete request is checked separately since a newline can change the token count.
    fn classifier_trim(&self, tokenizer: &Arc<LocalTokenizer>) -> Result<Vec<Piece>, TokenError> {
        let Some(last) = self.previous(self.messages.len()) else {
            return Ok(Vec::new());
        };
        let limit = self.settings.limit;
        let context = self.context_count()?;
        let framing = self.measure_framing(true)?;
        let paid = if self.context.is_empty() {
            framing
        } else {
            signed(context)
        };
        let mut budget = unsigned(signed(limit) - paid);
        if budget == 0 {
            return Err(no_room());
        }
        let cap = unsigned(signed(budget) + framing.max(0))
            .checked_next_power_of_two()
            .unwrap_or(usize::MAX);
        let mut too_small = 0;
        let mut over = None;
        let mut counts = HashMap::new();
        loop {
            let guess =
                match self.classifier_trim_at(tokenizer, last, framing, cap, budget, &mut counts) {
                    Ok(part) => {
                        let all = self.with_context_pieces(&part)?;
                        if self.sent_once(&all, limit)? <= limit {
                            return Ok(all);
                        }
                        let exact = self.sent_once(&all, usize::MAX)?;
                        if exact <= limit {
                            return Ok(all);
                        }
                        over = Some(budget);
                        ((budget as u128 * limit as u128) / exact as u128) as usize
                    }
                    Err(error) if error.code == "conversation_too_large" && over.is_some() => {
                        too_small = budget;
                        budget
                    }
                    Err(error) => return Err(error),
                };
            let upper = over.expect("the classifier trim exceeded its limit");
            budget = if too_small < guess && guess < upper {
                guess
            } else {
                usize::midpoint(too_small, upper)
            };
            if budget <= too_small {
                return Err(TokenError::new(
                    "conversation_too_large",
                    "cannot split the input: no end of the input fits max_input_tokens as it is sent",
                ));
            }
        }
    }

    fn classifier_trim_at(
        &self,
        tokenizer: &Arc<LocalTokenizer>,
        last: usize,
        framing: i128,
        cap: usize,
        budget: usize,
        counts: &mut HashMap<usize, usize>,
    ) -> Result<Vec<Piece>, TokenError> {
        let mut newer = Vec::new();
        let mut room = budget;
        let mut next = Some(last);
        while let Some(message) = next.filter(|_| room > 0 || newer.is_empty()) {
            let whole = self.whole(message)?;
            if !counts.contains_key(&message) {
                counts.extend(self.classifier_block(tokenizer, message, framing, cap, room)?);
            }
            let count = match counts.get(&message) {
                Some(&count) => count,
                None => self.alone(&whole, cap)?,
            };
            let cost = own_part(count, framing);
            if cost <= room {
                newer.push(whole);
                room -= cost;
                next = self.previous(message);
                continue;
            }
            let standalone = unsigned(signed(room) + framing);
            if !self.load(message)?.cuttable {
                if newer.is_empty()
                    && self.sent_once(&self.with_context_pieces(&[whole])?, self.settings.limit)?
                        <= self.settings.limit
                {
                    newer.push(whole);
                }
            } else if self.settings.cut_keep == CutKeep::Start {
                let prefix = |end| Piece {
                    end,
                    projected: true,
                    ..whole
                };
                let overhead = self.alone(&prefix(0), standalone)?;
                if overhead < standalone && whole.end != 0 {
                    let n = longest_by_counts(whole.end, standalone, standalone - overhead, |n| {
                        self.alone(&prefix(n), standalone)
                    })?;
                    if n != 0 {
                        newer.push(prefix(n));
                    }
                }
            } else if cost > budget
                && (self.settings.cut_keep == CutKeep::Default || newer.is_empty())
                && let Some(piece) = self.classifier_suffix(tokenizer, whole, standalone, &newer)?
            {
                newer.push(piece);
            }
            break;
        }
        if newer.is_empty() {
            return Err(self.no_piece(last));
        }
        newer.reverse();
        Ok(newer)
    }

    /// Count one aligned block of messages whose byte bounds prove the walk reads all of it.
    /// A fault beyond the frontier is left for the walk to reach after settling this block.
    fn classifier_block(
        &self,
        tokenizer: &LocalTokenizer,
        message: usize,
        framing: i128,
        cap: usize,
        mut room: usize,
    ) -> Result<Vec<(usize, usize)>, TokenError> {
        let answers = tokenizer
            .host_answers()
            .expect("the stock classifier uses host counts");
        if !answers.byte_bound_enabled()
            || !self.context.is_empty()
            || self.messages.len() < FRAMING_READ - 1
        {
            return Ok(Vec::new());
        }
        let width = 1usize << (message + 1).trailing_zeros().min(6);
        if width == 1 {
            return Ok(Vec::new());
        }
        let mut block = Vec::new();
        for at in (message + 1 - width..=message).rev() {
            if room == 0 {
                break;
            }
            let Ok(source) = self.load(at) else { break };
            let Ok(content) = source.wire.get_attr("content") else {
                break;
            };
            let Some(content) = content.as_str() else {
                break;
            };
            if !source.role.is_ascii() || !content.is_ascii() {
                break;
            }
            let maximum = source.role.len() + 2 + content.len();
            let Some(left) = room.checked_sub(own_part(maximum, framing)) else {
                break;
            };
            block.push(at);
            room = left;
        }
        if block.len() <= 1 {
            return Ok(Vec::new());
        }
        if !answers.byte_bound()? {
            return Ok(Vec::new());
        }
        let width = 1 << block.len().ilog2();
        block.truncate(width);
        let mut held = Vec::new();
        let mut asked = Vec::new();
        let mut texts = Vec::new();
        let mut longest = 0;
        for at in block {
            let pieces = [self.whole(at)?];
            if let Some((index, length)) = answers
                .rendered_input(self.rendered_pieces(&pieces), || {
                    self.rendering(&pieces).map(|(text, _)| text)
                })?
            {
                texts.push(index);
                asked.push(at);
                longest = longest.max(length);
            } else {
                held.push((at, 0));
            }
        }
        if !texts.is_empty() {
            let cap_by_bytes = cap.min(longest.checked_next_power_of_two().unwrap_or(cap));
            let mut counts = answers.rendered_fits(texts.clone(), cap_by_bytes)?;
            if cap_by_bytes < cap && counts.iter().any(|&count| count > cap_by_bytes) {
                counts = answers.rendered_fits(texts, cap)?;
            }
            held.extend(asked.into_iter().zip(counts));
        }
        Ok(held)
    }

    /// The failure of message `message`, which cannot be cut, over the limit as it is sent
    /// alone, with a diagnostic that identifies the message and the limit.
    fn uncut(&self, message: usize) -> TokenError {
        TokenError::new(
            "conversation_too_large",
            format!(
                "cannot split the input: a message that cannot be cut exceeds \
                 max_input_tokens (message {message}, max_input_tokens {})",
                self.settings.limit
            ),
        )
    }

    /// The failure of message `message`, over the limit alone, of which no piece cut at its
    /// encoding's token boundaries fits (S-E-46, KI-494).
    fn no_piece(&self, message: usize) -> TokenError {
        if let Measure::Request(_, margins, _) = self.measure
            && margins
                .of(self.context.len() + 1)
                .is_ok_and(|tokens| tokens > self.settings.limit)
        {
            return TokenError::new(
                "conversation_too_large",
                "cannot split the input: max_input_tokens fits not even an empty message",
            );
        }
        TokenError::new(
            "conversation_too_large",
            format!(
                "cannot split the input: no piece of message {message} cut at a token \
                 boundary fits max_input_tokens {}",
                self.settings.limit
            ),
        )
    }

    /// The overlap a chunk from the start begins with (S-E-47): the newest whole messages of
    /// the chunk before that fit within `overlap` tokens and leave room for `next`.
    fn start_overlap(&self, previous: &[Piece], next: Piece) -> Result<Vec<Piece>, TokenError> {
        let mut kept: Vec<Piece> = Vec::new();
        let zero_wire = self.carries_zero_wire_overlap();
        if self.settings.overlap == 0 && !zero_wire {
            return Ok(kept);
        }
        for piece in previous.iter().rev() {
            if piece.projected {
                break;
            }
            let mut candidate = vec![*piece];
            candidate.extend_from_slice(&kept);
            let fits_overlap = if zero_wire {
                self.has_zero_wire_contribution(&candidate)?
            } else {
                self.own_size(&candidate)? <= self.settings.overlap
            };
            if !fits_overlap {
                break;
            }
            let mut with_next = candidate.clone();
            with_next.push(next);
            if !self.fits(&with_next)? {
                break;
            }
            kept = candidate;
        }
        Ok(kept)
    }

    /// Python can carry whole wire messages even with a zero-token overlap, for example a
    /// tool call the local chat template omits when it counts the request.
    fn carries_zero_wire_overlap(&self) -> bool {
        self.settings.overlap == 0
            && matches!(self.settings.anchor, Anchor::Start | Anchor::Hybrid)
            && matches!(self.measure, Measure::Request(_, _, RequestForm::Wire))
    }

    fn has_zero_wire_contribution(&self, pieces: &[Piece]) -> Result<bool, TokenError> {
        if self.context.is_empty() && self.settings.anchor == Anchor::Hybrid {
            // The whole hybrid split uses the framing inferred from its newest pair. Each
            // message carried from the left pays its own count less that framing.
            let cap = unsigned(self.framing()?);
            for piece in pieces {
                if !self.fits_at(std::slice::from_ref(piece), cap)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        let baseline = self.size(&[], usize::MAX)?;
        self.fits_at(pieces, baseline)
    }

    /// The overlap a chunk from the end ends with (S-E-47): the oldest whole messages of the
    /// chunk after it that fit within `overlap` tokens and leave room for `previous`.
    fn end_overlap(&self, after: &[Piece], previous: Piece) -> Result<Vec<Piece>, TokenError> {
        let mut kept: Vec<Piece> = Vec::new();
        if self.settings.overlap == 0 {
            return Ok(kept);
        }
        for piece in after {
            if piece.projected {
                break;
            }
            let mut candidate = kept.clone();
            candidate.push(*piece);
            if self.own_size(&candidate)? > self.settings.overlap {
                break;
            }
            let mut with_previous = vec![previous];
            with_previous.extend_from_slice(&candidate);
            if !self.fits(&with_previous)? {
                break;
            }
            kept = candidate;
        }
        Ok(kept)
    }

    /// Where the piece after `[start, end)` of a message cut from the start begins (S-E-47):
    /// at the whitespace nearest `start` from which the text to `end` holds at most `overlap`
    /// tokens of the message's encoding, so it repeats that text; `end` when none does.
    fn piece_overlap_start(
        &self,
        message: usize,
        start: usize,
        end: usize,
    ) -> Result<usize, TokenError> {
        self.piece_overlap(message, start, end, Side::Start)
    }

    /// Where the piece before `[start, end)` of a reverse cut ends (S-E-47).
    fn piece_overlap_end(
        &self,
        message: usize,
        start: usize,
        end: usize,
    ) -> Result<usize, TokenError> {
        self.piece_overlap(message, start, end, Side::End)
    }

    fn piece_overlap(
        &self,
        message: usize,
        start: usize,
        end: usize,
        side: Side,
    ) -> Result<usize, TokenError> {
        let reverse = side == Side::End;
        let edge = if reverse { start } else { end };
        if self.settings.overlap == 0 {
            return Ok(edge);
        }
        let key = if let Some(identity) = self.shared_inside_cut(message)? {
            let shape = [start, end, self.settings.overlap, usize::from(reverse)]
                .map(|n| (n as u64).to_le_bytes());
            let mut parts: Vec<&[u8]> = vec![identity];
            parts.extend(shape.iter().map(|part| &part[..]));
            self.identity(message, &mut parts)?;
            Some(crate::services::shared::key(b"wire-cut-overlap/3", &parts))
        } else {
            None
        };
        if let Some(key) = key {
            cache::shared_plan_fault(key)?;
            let digest = key.0[5..].try_into().expect("fixed key digest length");
            if let Some(found) = cache::cut::<usize>(&digest) {
                shared::remember_cut(self, message, key, shared::CutGeometry::Overlap(*found))?;
                return Ok(*found);
            }
            let cached = match shared::family_cut(self, message, key)? {
                Some(shared::CutGeometry::Overlap(at)) => Some(at),
                Some(shared::CutGeometry::Inside(_)) => return Err(shared::reject_cut(key)),
                None => shared::read_cut::<serde_json::Value>(key)?
                    .map(|value| {
                        value
                            .as_u64()
                            .and_then(|at| usize::try_from(at).ok())
                            .ok_or_else(|| shared::reject_cut(key))
                    })
                    .transpose()?,
            };
            if let Some(at) = cached {
                if at != edge && (at <= start || at >= end) {
                    return Err(shared::reject_cut(key));
                }
                cache::store_cut(&digest, Arc::new(at), 0);
                shared::remember_cut(self, message, key, shared::CutGeometry::Overlap(at))?;
                return Ok(at);
            }
        }
        let spaces = self.space_starts(message)?;
        let inside =
            &spaces[spaces.partition_point(|&p| p <= start)..spaces.partition_point(|&p| p < end)];
        let (mut low, mut high) = (0, inside.len());
        let estimate = if inside.is_empty() {
            None
        } else {
            let boundaries = self.boundaries(message)?;
            let encoding = boundaries
                .needs_offsets()
                .then(|| self.encoding(message))
                .transpose()?;
            Some((boundaries, encoding))
        };
        while let Some((boundaries, encoding)) = estimate.as_ref().filter(|_| low < high) {
            let middle = usize::midpoint(low, high);
            let (from, to) = if reverse {
                (start, inside[middle])
            } else {
                (inside[middle], end)
            };
            let offsets = encoding
                .as_ref()
                .map_or(&[][..], |encoding| encoding.offsets.as_slice());
            let fits = boundaries.tokens_inside(offsets, from, to) <= self.settings.overlap;
            if fits == reverse {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        let at = if reverse {
            low.checked_sub(1).map_or(edge, |index| inside[index])
        } else {
            inside.get(low).copied().unwrap_or(edge)
        };
        if let Some(key) = key {
            let digest = key.0[5..].try_into().expect("fixed key digest length");
            cache::store_cut(&digest, Arc::new(at), 0);
            if !shared::remember_cut(self, message, key, shared::CutGeometry::Overlap(at))? {
                shared::put_cut(key, &at)?;
            }
        }
        Ok(at)
    }

    /// The tokens `pieces` add to a chunk, without the context: under `constitution_pair`, each
    /// record with the line break that joins it to the next, as Quarry charges an
    /// overlap's records (S-E-47).
    fn own_size(&self, pieces: &[Piece]) -> Result<usize, TokenError> {
        if self.measure.sums() {
            let framing = self.framing()?;
            let mut total = 0usize;
            for piece in pieces {
                total = total.saturating_add(own_part(self.alone(piece, usize::MAX)?, framing));
            }
            return Ok(total);
        }
        let with = self.size(pieces, usize::MAX)?;
        let without = self.size(&[], usize::MAX)?;
        let own = with.saturating_sub(without);
        let Measure::Texts(tokenizer, form) = self.measure else {
            return Ok(own);
        };
        if !form.between() {
            return Ok(own);
        }
        // The chunk joins its records with one line break fewer than its records; the pieces'
        // records join the record they come before (or after) with one more.
        let records = {
            let counts = self.piece_counts.borrow();
            pieces
                .iter()
                .any(|p| matches!(counts.get(p), Some(Some(_))))
        };
        Ok(if records {
            own + self.separator(tokenizer, form)?
        } else {
            own
        })
    }

    /// Chunks from the start of messages `from..` (S-E-43, S-E-45, S-E-47); the last chunk
    /// holds what is left. With `most`, each chunk is fitted as it is built ([`fitted`]) and
    /// the build stops after `most` fitted chunks, so it counts nothing past them and the
    /// message that closes the last (S-E-51); without it, the chunks are returned unfitted.
    ///
    /// [`fitted`]: Splitter::fitted
    fn chunks_from_start(
        &self,
        from: usize,
        most: Option<usize>,
    ) -> Result<Vec<Vec<Piece>>, TokenError> {
        let emit = |chunks: &mut Vec<Vec<Piece>>, chunk: Vec<Piece>| -> Result<(), TokenError> {
            if most.is_some() {
                chunks.extend(self.fitted(vec![chunk])?);
            } else {
                chunks.push(chunk);
            }
            if most.is_none()
                && let Some(limit) = self.settings.most
                && chunks.len() > limit
            {
                return Err(size_limit("chunks", limit + 1, limit));
            }
            Ok(())
        };
        let mut chunks: Vec<Vec<Piece>> = Vec::new();
        let mut current: Vec<Piece> = Vec::new();
        let mut index = from;
        let mut carried: Option<Piece> = None;
        // The end a piece carried with an overlap must pass, so every cut moves forward.
        let mut must_pass: Option<usize> = None;
        loop {
            if self.host_chunks_left.get().is_some() {
                self.host_chunks_left.set(Some(
                    self.settings
                        .most
                        .unwrap_or(usize::MAX)
                        .saturating_sub(chunks.len()),
                ));
            }
            if let Some(most) = most
                && chunks.len() >= most
            {
                chunks.truncate(most);
                return Ok(chunks);
            }
            let next = if let Some(piece) = carried.take() {
                piece
            } else {
                while index < self.messages.len() && self.context.contains(&index) {
                    index += 1;
                }
                if index == self.messages.len() {
                    break;
                }
                index += 1;
                self.whole(index - 1)?
            };
            let mut candidate = current.clone();
            candidate.push(next);
            if self.fits_with_rest(&candidate, &next)? {
                current = candidate;
                must_pass = None;
                continue;
            }
            if !current.is_empty() {
                let overlap = self.start_overlap(&current, next)?;
                emit(&mut chunks, std::mem::replace(&mut current, overlap))?;
                carried = Some(next);
                continue;
            }
            // The piece alone is over the limit: its longest start that fits is a full piece.
            if !self.load(next.message)?.cuttable {
                // A message that cannot be cut is a chunk of its own when it fits as sent.
                if !self.fits_alone(next)? {
                    return Err(self.uncut(next.message));
                }
                emit(&mut chunks, vec![next])?;
                continue;
            }
            let Some(mut piece) = self.start_piece(next.message, next.start, &[])? else {
                return Err(self.no_piece(next.message));
            };
            if let Some(floor) = must_pass.take()
                && piece.end <= floor
            {
                // The overlap left no room to move on: this piece starts where the last ended.
                let Some(moved) = self.start_piece(next.message, floor, &[])? else {
                    return Err(self.no_piece(next.message));
                };
                piece = moved;
            }
            emit(&mut chunks, vec![piece])?;
            if piece.end < next.end {
                let start = self.piece_overlap_start(next.message, piece.start, piece.end)?;
                if start < piece.end {
                    must_pass = Some(piece.end);
                }
                carried = Some(Piece {
                    start,
                    projected: true,
                    ..next
                });
            }
        }
        if !current.is_empty() {
            emit(&mut chunks, current)?;
        }
        if let Some(most) = most {
            chunks.truncate(most);
        }
        Ok(chunks)
    }

    /// The full chunk that ends with message `last` (or its piece ending at `to`), filled with
    /// the newest whole messages that fit, and the end piece of the message over the limit
    /// alone (S-E-43); with `cut_keep="start"`, the room is filled with the longest start of
    /// the next older message, and a newest message over the limit keeps its start while the
    /// chunk before holds it from its end (S-E-49). Returns it and the first message it does
    /// not hold whole, with where its held part starts.
    fn end_chunk(
        &self,
        last: Piece,
        initial: Vec<Piece>,
        newest: bool,
    ) -> Result<(Vec<Piece>, Option<Before>), TokenError> {
        let cut_keep = if newest {
            self.settings.cut_keep
        } else {
            CutKeep::None
        };
        // A full end chunk can use the end of an older message that already needs to be split.
        let fill_with_end = newest
            && (self.settings.anchor == Anchor::Hybrid
                || cut_keep == CutKeep::Default
                    && !matches!(self.measure, Measure::Remote(_, _, _, None)));
        let mut chunk: Vec<Piece> = initial;
        let mut next = Some(last);
        let grouped_counter = if newest { self.grouped_counter } else { None };
        let mut used = 0;
        while let Some(piece) = next {
            if let Some(host) = grouped_counter {
                self.count_record_group(host, piece, self.room.get() - used)?;
            }
            let mut candidate = vec![piece];
            candidate.extend_from_slice(&chunk);
            let fits = if grouped_counter.is_some() {
                used = self.size(&candidate, self.room.get())?;
                used <= self.room.get()
            } else {
                self.fits_with_rest(&candidate, &piece)?
            };
            if fits {
                chunk = candidate;
                let previous = self.previous(piece.message);
                next = previous.map(|m| self.whole(m)).transpose()?;
                continue;
            }
            let cuttable = self.load(piece.message)?.cuttable;
            if chunk.is_empty() {
                if !cuttable {
                    // A message that cannot be cut is a chunk of its own when it fits as sent.
                    if piece.projected || !self.fits_alone(piece)? {
                        return Err(self.uncut(piece.message));
                    }
                    let before = self.previous(piece.message).map(Before::Whole);
                    return Ok((vec![piece], before));
                }
                if cut_keep == CutKeep::Start && !piece.projected {
                    let Some(kept) = self.kept_start(piece.message, &[])? else {
                        return Err(self.no_piece(piece.message));
                    };
                    // The chunk before holds the whole message from its end, so its start is
                    // read twice.
                    return Ok((vec![kept], Some(Before::Piece(piece))));
                }
                let Some(mut kept) = self.end_piece(piece.message, piece.end, &[], newest)? else {
                    return Err(self.no_piece(piece.message));
                };
                let floor = self.end_floor.borrow().get(&piece.message).copied();
                if let Some(floor) = floor
                    && kept.start >= floor
                {
                    // The overlap left no room to move on: this piece ends where the last began.
                    let Some(moved) = self.end_piece(piece.message, floor, &[], false)? else {
                        return Err(self.no_piece(piece.message));
                    };
                    kept = moved;
                }
                return Ok((vec![kept], self.before_end_piece(piece, kept)));
            }
            if fill_with_end
                && cuttable
                && !self.fits(&[piece])?
                && let Some(end) = self.end_piece(piece.message, piece.end, &chunk, newest)?
            {
                let mut filled = vec![end];
                filled.extend_from_slice(&chunk);
                return Ok((filled, self.before_end_piece(piece, end)));
            }
            if cut_keep == CutKeep::Start
                && cuttable
                && let Some(start) = self.kept_start(piece.message, &chunk)?
            {
                let mut filled = vec![start];
                filled.extend_from_slice(&chunk);
                return Ok((filled, Some(Before::Piece(piece))));
            }
            return Ok((chunk, Some(Before::Piece(piece))));
        }
        Ok((chunk, None))
    }

    /// Describe the preceding piece without measuring overlap until it is read.
    fn before_end_piece(&self, whole: Piece, kept: Piece) -> Option<Before> {
        if kept.start > whole.start {
            Some(Before::Tail { whole, kept })
        } else {
            self.previous(whole.message).map(Before::Whole)
        }
    }

    fn preceding_piece(&self, before: Before) -> Result<Piece, TokenError> {
        match before {
            Before::Whole(message) => self.whole(message),
            Before::Piece(piece) => Ok(piece),
            Before::Tail { whole, kept } => {
                let end = self.piece_overlap_end(whole.message, kept.start, kept.end)?;
                self.end_floor
                    .borrow_mut()
                    .insert(whole.message, kept.start);
                Ok(Piece {
                    end,
                    projected: true,
                    ..whole
                })
            }
        }
    }

    /// The start of `message` that `cut_keep="start"` keeps before `after` (S-E-49): for
    /// the escaped-body form, its cut by escaped tokens; otherwise the longest
    /// start that fits (S-E-46).
    fn kept_start(&self, message: usize, after: &[Piece]) -> Result<Option<Piece>, TokenError> {
        if let Measure::Texts(tokenizer, form) = self.measure
            && let Some((separator, holdback)) = form.escaped()
        {
            return self.escaped_start(tokenizer, form, separator, holdback, message, after);
        }
        if after.is_empty() || self.measure.host_wire() {
            self.start_piece(message, 0, after)
        } else {
            self.start_piece_before(message, after)
        }
    }

    /// The byte bound admits only older messages the current chunk must measure.
    fn count_record_group(
        &self,
        host: &super::answered::Answers,
        first: Piece,
        mut room: usize,
    ) -> Result<(), TokenError> {
        if self.piece_counts.borrow().contains_key(&first) {
            return Ok(());
        }
        let Measure::Texts(_, form) = self.measure else {
            unreachable!("grouped record measure")
        };
        let (separator, _) = form.escaped().expect("escaped record measure");
        let first_block = self.block(form, &first)?;
        let first_fills = first.end - first.start >= room;
        room = room.saturating_sub(
            first_block
                .as_ref()
                .map_or(0, |text| text.len() + separator.len()),
        );
        let mut group = vec![(first, first_block)];
        if !first.projected
            && !first_fills
            && room > 0
            && let Some(previous) = self.previous(first.message)
            && host.byte_bound_enabled()
            && host.byte_bound()?
        {
            let mut next = Some(previous);
            while let Some(previous) = next {
                let piece = self.whole(previous)?;
                if self.piece_counts.borrow().contains_key(&piece)
                    || piece.end - piece.start >= room
                {
                    break;
                }
                let block = self.block(form, &piece)?;
                room = room.saturating_sub(
                    block
                        .as_ref()
                        .map_or(0, |text| text.len() + separator.len()),
                );
                group.push((piece, block));
                if room == 0 {
                    break;
                }
                next = self.previous(previous);
            }
        }
        let mut pieces = Vec::with_capacity(group.len());
        let mut inputs = Vec::with_capacity(group.len() + 1);
        for (piece, block) in group {
            if let Some(block) = block {
                pieces.push(piece);
                inputs.push(escaped_count_input(host, block.into_owned())?);
            } else {
                self.piece_counts.borrow_mut().insert(piece, None);
            }
        }
        if !inputs.is_empty() {
            inputs.push(escaped_count_input(host, separator.to_owned())?);
            let counts = host.rendered_fits(inputs, self.host_probe())?;
            let _ = self.separator.set(counts[pieces.len()]);
            self.piece_counts
                .borrow_mut()
                .extend(pieces.into_iter().zip(counts.into_iter().map(Some)));
        }
        Ok(())
    }

    /// The escaped prefix of `message` before `after` (S-E-49,
    /// `_process_role_content_only_message`): the first tokens of the message's JSON-escaped
    /// text that leave the room beside `after` and the context for the separator, the empty
    /// message and the configured holdback more, less an escape the cut divides. A complete
    /// marker can bound the encoded prefix (S-E-41). None is kept when no code point fits.
    fn escaped_start(
        &self,
        tokenizer: &Arc<LocalTokenizer>,
        form: &TextForm,
        separator: &str,
        holdback: usize,
        message: usize,
        after: &[Piece],
    ) -> Result<Option<Piece>, TokenError> {
        let source = self.load(message)?;
        let room = self
            .settings
            .limit
            .saturating_sub(self.size(after, usize::MAX)?);
        if room <= holdback {
            return Ok(None);
        }
        let empty = escaped_record(source.role, "");
        let (separator, empty) = if let Some(answers) = self.grouped_counter {
            let inputs = vec![
                escaped_count_input(answers, separator.to_owned())?,
                escaped_count_input(answers, empty)?,
            ];
            let counts = answers.rendered_fits(inputs, room)?;
            (counts[0], counts[1])
        } else {
            (
                self.separator(tokenizer, form)?,
                tokenizer.block_counts(&[&empty])?[0],
            )
        };
        let Some(keep) = room
            .checked_sub(separator)
            .and_then(|room| room.checked_sub(empty))
            .and_then(|room| room.checked_sub(holdback))
            .filter(|k| *k > 0)
        else {
            return Ok(None);
        };
        let end = if let Some(end) = escaped_head(tokenizer, source.text, keep)? {
            Some(end)
        } else {
            let encoding = tokenizer.encode_retained_from(
                || {
                    cache::key(
                        "split-escaped-body-v1",
                        tokenizer.digest(),
                        &[self.source_digest(message)],
                    )
                },
                || {
                    let mut body = String::with_capacity(source.text.len());
                    crate::template::pyjson::write_str_body(source.text, false, &mut body);
                    body
                },
            )?;
            head_token_end(&encoding, keep)
        };
        let kept = end.map_or_else(
            || source.text.chars().count(),
            |end| crate::template::pyjson::unescaped_prefix_len(source.text, end),
        );
        Ok((kept > 0).then_some(Piece {
            message,
            start: 0,
            end: kept,
            projected: true,
        }))
    }

    /// The longest start of `message` that fits before `chunk`.
    fn start_piece_before(
        &self,
        message: usize,
        chunk: &[Piece],
    ) -> Result<Option<Piece>, TokenError> {
        for list in [0, 1] {
            let cut = Cut {
                message,
                fixed: 0,
                side: Side::Start,
                list,
                bound: None,
                extra: None,
            };
            if let Some(found) = self.longest(cut, &[], chunk)? {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// Chunks from the end (S-E-43): full chunks from the end back, the first holding what is
    /// left, in conversation order. Under a summed measure the newest is built to fit as it is
    /// sent and the older ones are fitted ([`fitted`]): once all are built, oldest first, or,
    /// with `most`, each as it is built, the build stopping after `most` fitted chunks and
    /// returning the newest `most`, so it counts nothing past them and the message that closes
    /// the last (S-E-51).
    ///
    /// [`fitted`]: Splitter::fitted
    fn chunks_from_end(&self, most: Option<usize>) -> Result<Vec<Vec<Piece>>, TokenError> {
        let Some(last) = self.previous(self.messages.len()) else {
            return Ok(Vec::new());
        };
        // Each built chunk's fitted parts, newest first.
        let mut built: Vec<Vec<Vec<Piece>>> = Vec::new();
        let mut parts = 0usize;
        let mut next = Some(Before::Whole(last));
        let mut initial = Vec::new();
        while let Some(step) = next {
            if most.is_some_and(|m| parts >= m) {
                break;
            }
            if self.host_chunks_left.get().is_some() {
                self.host_chunks_left.set(Some(
                    self.settings
                        .most
                        .unwrap_or(usize::MAX)
                        .saturating_sub(parts),
                ));
            }
            let piece = self.preceding_piece(step)?;
            let (chunk, before) = if built.is_empty() {
                self.newest_chunk(piece)?
            } else {
                self.end_chunk(piece, std::mem::take(&mut initial), false)?
            };
            let overlap_after = (self.settings.overlap > 0
                && before.is_some()
                && !built.is_empty()
                && most.is_some())
            .then(|| chunk.clone());
            // A whole split fits its older chunks once all are built, oldest first.
            let fitted = if built.is_empty() || most.is_none() {
                vec![chunk]
            } else {
                self.fitted(vec![chunk])?
            };
            parts += fitted.len();
            let done = most.is_some_and(|m| parts >= m);
            if !done
                && self.settings.overlap > 0
                && let Some(before) = before
            {
                let before_piece = self.preceding_piece(before)?;
                let after = overlap_after.as_deref().unwrap_or(&fitted[0]);
                initial = self.end_overlap(after, before_piece)?;
                next = Some(Before::Piece(before_piece));
            } else {
                next = if done { None } else { before };
            }
            built.push(fitted);
            if let Some(most) = self.settings.most
                && built.len() > most
            {
                return Err(size_limit("chunks", most + 1, most));
            }
        }
        let mut chunks: Vec<Vec<Piece>> = built.into_iter().rev().flatten().collect();
        if let Some(most) = most {
            chunks.drain(..chunks.len().saturating_sub(most));
            return Ok(chunks);
        }
        let newest = chunks.pop();
        let mut chunks = self.fitted(chunks)?;
        chunks.extend(newest);
        Ok(chunks)
    }

    /// The newest chunk, ending with `last` (`end_chunk` with `newest`). Under a summed measure
    /// it must also fit as its request is sent: a chunk over the limit as sent is built again
    /// for a smaller budget, the room less the framing (or the context) a chunk pays once:
    /// the budget whose chunk would fit if its cost grew with its size, unless that is outside
    /// the budgets still open, between the largest known too small and the smallest known
    /// over, then the middle of them.
    ///
    /// # Errors
    ///
    /// As `end_chunk`, and `conversation_too_large` when no budget gives a chunk that fits.
    fn newest_chunk(&self, last: Piece) -> Result<(Vec<Piece>, Option<Before>), TokenError> {
        if !self.measure.sums() {
            return self.end_chunk(last, Vec::new(), true);
        }
        let outcome = self.fit_newest(last);
        self.room.set(self.settings.limit);
        outcome
    }

    /// [`Splitter::newest_chunk`]'s search under a summed measure; it leaves the room as the
    /// last build set it.
    fn fit_newest(&self, last: Piece) -> Result<(Vec<Piece>, Option<Before>), TokenError> {
        let limit = signed(self.settings.limit);
        // Each build starts from the cuts the split had made before it.
        let floors = self.end_floor.borrow().clone();
        let mut built = self.end_chunk(last, Vec::new(), true);
        // What a chunk pays beside the budget, found once a chunk is over.
        let mut paid = 0i128;
        let (mut budget, mut too_small, mut over) = (0i128, 0i128, None::<i128>);
        loop {
            let guess = match built {
                Err(error) if error.code == "conversation_too_large" && over.is_some() => {
                    too_small = budget;
                    None
                }
                Err(error) => return Err(error),
                Ok((chunk, before)) => {
                    let excess = self.excess(&chunk, usize::MAX)?;
                    if excess == 0 {
                        return Ok((chunk, before));
                    }
                    if over.is_none() {
                        paid = if self.context.is_empty() {
                            self.framing()?
                        } else {
                            signed(self.context_count()?)
                        };
                        budget = limit - paid;
                    }
                    over = Some(budget);
                    // None when the product overflows, a limit near 2^64: no guess, the middle.
                    budget
                        .checked_mul(limit)
                        .map(|product| product / (limit + signed(excess)))
                }
            };
            let upper = over.unwrap_or(i128::MAX);
            budget = match guess {
                Some(guess) if too_small < guess && guess < upper => guess,
                _ => i128::midpoint(too_small, upper),
            };
            if budget <= too_small {
                return Err(TokenError::new(
                    "conversation_too_large",
                    "cannot split the input: no end of the input fits max_input_tokens as it \
                     is sent",
                ));
            }
            self.room.set(unsigned(budget + paid));
            self.end_floor.replace(floors.clone());
            built = self.end_chunk(last, Vec::new(), true);
        }
    }

    /// The whole `"hybrid"` split: the start chunks, the last of them, what is left, replaced
    /// by the full chunk that ends with the input unless that chunk does not hold it
    /// (`model_split_messages`).
    fn hybrid(&self, last: usize) -> Result<Vec<Vec<Piece>>, TokenError> {
        let mut chunks = self.chunks_from_start(0, None)?;
        self.host_chunks_left.set(None);
        let end = self.newest_chunk(self.whole(last)?)?.0;
        if let Some(leftover) = chunks.pop()
            && !holds(&end, &leftover)
        {
            chunks.push(leftover);
        }
        let mut chunks = self.fitted(chunks)?;
        if chunks.last() != Some(&end) {
            chunks.push(end);
        }
        Ok(chunks)
    }
}

/// An escaped-body count request contains only nonempty records and separators.
fn escaped_count_input(
    answers: &super::answered::Answers,
    text: String,
) -> Result<usize, TokenError> {
    Ok(answers
        .rendered_input(None, || Ok(text))?
        .expect("an escaped-body count text is nonempty")
        .0)
}

/// A mapping's items as pairs, in order.
/// A local rendering's count as it is sent, exact up to `cap`; past it, a lower bound that
/// exceeds the cap: its blocks sized to the cap less `margin` (S-E-44), then the margin. With
/// `wait` false, `None` at a block another thread is counting (`tokens::at_once`).
fn counted(
    tokenizer: &LocalTokenizer,
    rendering: &str,
    margin: usize,
    cap: usize,
    cover: Option<&mut CoverMemo>,
    wait: bool,
) -> Result<Option<usize>, TokenError> {
    Ok(tokenizer
        .sized_with(
            &tokenizer.blocks(rendering),
            cap.saturating_sub(margin),
            cover,
            wait,
        )?
        .map(|count| count.saturating_add(margin)))
}

fn pairs_of(map: &Value) -> Result<Vec<(Value, Value)>, TokenError> {
    let invalid = |e: minijinja::Error| TokenError::invalid_input(e.to_string());
    map.try_iter()
        .map_err(invalid)?
        .map(|key| {
            let value = map.get_item(&key).map_err(invalid)?;
            Ok((key, value))
        })
        .collect()
}

/// A message's tool calls and each one's argument text (`raw_arguments`): its arguments when
/// they are a string, else none.
fn calls_of(wire: &Value, cuts_calls: bool) -> Vec<(Value, Value)> {
    if !cuts_calls {
        return Vec::new();
    }
    let calls = wire
        .get_item(&Value::from("tool_calls"))
        .unwrap_or(Value::UNDEFINED);
    if !calls.is_true() {
        return Vec::new();
    }
    let Ok(listed) = calls.try_iter() else {
        return Vec::new();
    };
    listed
        .map(|call| {
            let raw = call
                .get_item(&Value::from("function"))
                .and_then(|f| f.get_item(&Value::from("arguments")))
                .ok()
                .unwrap_or(Value::UNDEFINED);
            (call, raw)
        })
        .collect()
}

/// A message's cut text (S-E-45) and its lazily built UTF-8 coordinate index. Measures
/// that send calls as text append their argument texts to the original content.
pub struct CutText {
    joined: Option<String>,
    points: OnceCell<PointIndex>,
    digest: OnceLock<cache::Key>,
}

impl CutText {
    fn new(content: &str, wire: &Value, cuts_calls: bool, length: Option<usize>) -> Self {
        let joined = if cuts_calls {
            append_arguments(content, wire)
        } else {
            None
        };
        let points = if let Some(length) = length.filter(|_| joined.is_none()) {
            OnceCell::from(PointIndex::with_length(length))
        } else {
            OnceCell::new()
        };
        Self {
            joined,
            points,
            digest: OnceLock::new(),
        }
    }

    fn text<'a>(&'a self, content: &'a str) -> &'a str {
        self.joined.as_deref().unwrap_or(content)
    }

    pub(crate) fn indexed<'a>(&'a self, content: &'a str) -> (&'a str, &'a PointIndex) {
        let text = self.text(content);
        (text, self.points.get_or_init(|| PointIndex::new(text)))
    }
}

fn append_arguments(content: &str, wire: &Value) -> Option<String> {
    let calls = calls_of(wire, true);
    let mut arguments = calls
        .iter()
        .filter_map(|(_, raw)| raw.as_str())
        .filter(|raw| !raw.is_empty());
    let first = arguments.next()?;
    let mut text = content.to_owned();
    text.push_str(first);
    text.extend(arguments);
    Some(text)
}

/// A cut call keeps the argument text it sends and that text's source coordinates.
#[derive(Debug)]
pub struct CutCall {
    pub(crate) call: usize,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) raw: TextBytes,
    pub(crate) locations: OnceLock<crate::services::json::ScalarLocations>,
}

impl PartialEq for CutCall {
    fn eq(&self, other: &Self) -> bool {
        (self.call, self.start, self.end, &self.raw)
            == (other.call, other.start, other.end, &other.raw)
    }
}

impl Eq for CutCall {}

impl std::hash::Hash for CutCall {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        (self.call, self.start, self.end).hash(state);
    }
}

/// Walk the argument texts in the same coordinate space as the cutter. The wire projection
/// and the evaluator use the same selection, including the placement of empty calls.
pub(crate) struct CallPieces<'a> {
    range: std::ops::Range<usize>,
    content_chars: usize,
    length: usize,
    offset: usize,
    /// The next argument's byte position in joined text, or its borrowed argument index.
    next: usize,
    projection: Projection<'a>,
}

pub(crate) enum Projection<'a> {
    Indexed(&'a str, &'a PointIndex),
    Borrowed(&'a BorrowedCut),
}

/// Coordinate indexes over the original strings, reusable across pieces of a cached plan.
pub(crate) struct BorrowedCut {
    content: PointIndex,
    arguments: Vec<PointIndex>,
    length: usize,
}

impl BorrowedCut {
    pub(crate) fn new<'a>(content: &str, arguments: impl Iterator<Item = &'a str>) -> Self {
        let content = PointIndex::new(content);
        let arguments: Vec<_> = arguments.map(PointIndex::new).collect();
        let length = content.len() + arguments.iter().map(PointIndex::len).sum::<usize>();
        Self {
            content,
            arguments,
            length,
        }
    }
}

pub(crate) struct CallPiece<'a> {
    pub range: std::ops::Range<usize>,
    pub raw: &'a str,
    pub whole: bool,
}

impl<'a> CallPieces<'a> {
    pub(crate) fn new(
        content: &str,
        range: std::ops::Range<usize>,
        projection: Projection<'a>,
    ) -> Self {
        let (content_chars, length, next) = match projection {
            Projection::Indexed(text, points) => (
                points.point(text, content.len()),
                points.len(),
                content.len(),
            ),
            Projection::Borrowed(cut) => (cut.content.len(), cut.length, 0),
        };
        Self {
            range,
            content_chars,
            length,
            offset: content_chars,
            next,
            projection,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.length
    }

    pub(crate) fn content<'r>(&self, content: &'r str) -> (std::ops::Range<usize>, &'r str) {
        let end = self.range.end.min(self.content_chars);
        let start = self.range.start.min(end);
        let (text, points) = match self.projection {
            Projection::Indexed(text, points) => (text, points),
            Projection::Borrowed(cut) => (content, &cut.content),
        };
        (
            start..end,
            &content[points.byte(text, start)..points.byte(text, end)],
        )
    }

    pub(crate) fn take<'r>(&mut self, raw: &'r str) -> Option<CallPiece<'r>> {
        let offset = self.offset;
        let (text, points, byte, point, size) = match self.projection {
            Projection::Indexed(text, points) => {
                let byte = self.next;
                self.next += raw.len();
                (
                    text,
                    points,
                    byte,
                    offset,
                    points.point(text, self.next) - offset,
                )
            }
            Projection::Borrowed(cut) => {
                let points = &cut.arguments[self.next];
                self.next += 1;
                (raw, points, 0, 0, points.len())
            }
        };
        self.offset += size;
        let low = self.range.start.saturating_sub(offset);
        let high = self.range.end.saturating_sub(offset).min(size);
        let held = if size == 0 {
            (self.range.start <= offset && offset < self.range.end)
                || (offset == self.range.end && self.range.end == self.length)
        } else {
            low < high
        };
        if !held {
            return None;
        }
        let whole = low == 0 && high == size;
        let raw = if whole {
            raw
        } else {
            &raw[points.byte(text, point + low) - byte..points.byte(text, point + high) - byte]
        };
        Some(CallPiece {
            range: low..high,
            raw,
            whole,
        })
    }
}

/// A piece `[start, end)` of a message as its request sends it (S-E-45, `_piece`): the
/// message holding that range of its text as a string, without media parts; its tool calls and
/// refusal stay with the piece that ends its text. With `calls`, the range is of the message's
/// text and then its calls' argument texts: each call the range reaches keeps the part of its
/// argument text it holds, with its name and ID, a call it does not reach is left out, and the
/// refusal stays with the piece that ends that text.
fn project(
    message: &SplitMessage<'_>,
    piece: &Piece,
    calls: &[(Value, Value)],
    projection: Projection<'_>,
) -> Result<Value, TokenError> {
    let mut selection = CallPieces::new(message.text, piece.start..piece.end, projection);
    let (_, content) = selection.content(message.text);
    let mut pairs = pairs_of(&message.wire)?;
    let set = |pairs: &mut Vec<(Value, Value)>, key: &str, value: Option<Value>| {
        let at = pairs.iter().position(|(k, _)| k.as_str() == Some(key));
        match (at, value) {
            (Some(at), Some(value)) => pairs[at].1 = value,
            (Some(at), None) => {
                pairs.remove(at);
            }
            (None, Some(value)) => pairs.push((Value::from(key), value)),
            (None, None) => {}
        }
    };
    let has =
        |pairs: &Vec<(Value, Value)>, key: &str| pairs.iter().any(|(k, _)| k.as_str() == Some(key));
    if calls.is_empty() {
        set(&mut pairs, "content", Some(Value::from(content)));
        if piece.end < selection.len() && message.role == "assistant" {
            if has(&pairs, "tool_calls") {
                set(&mut pairs, "tool_calls", None);
            }
            if has(&pairs, "refusal") {
                set(&mut pairs, "refusal", Some(Value::from(())));
            }
        }
        return Ok(Value::from_pairs(pairs));
    }
    let mut kept = Vec::new();
    for (call, raw) in calls {
        if let Some(part) = selection.take(raw.as_str().unwrap_or("")) {
            if part.whole {
                kept.push(call.clone());
            } else {
                let mut call_pairs = pairs_of(call)?;
                let function = call
                    .get_item(&Value::from("function"))
                    .map_err(|e| TokenError::invalid_input(e.to_string()))?;
                let mut function_pairs = pairs_of(&function)?;
                set(
                    &mut function_pairs,
                    "arguments",
                    Some(Value::from(part.raw)),
                );
                set(
                    &mut call_pairs,
                    "function",
                    Some(Value::from_pairs(function_pairs)),
                );
                kept.push(Value::from_pairs(call_pairs));
            }
        }
    }
    set(&mut pairs, "content", Some(Value::from(content)));
    set(
        &mut pairs,
        "tool_calls",
        (!kept.is_empty()).then(|| Value::from(kept)),
    );
    if piece.end < selection.len() && has(&pairs, "refusal") {
        set(&mut pairs, "refusal", Some(Value::from(())));
    }
    Ok(Value::from_pairs(pairs))
}

/// The wire messages a part of `messages` sends: each piece's message, projected as the split
/// measured it when the piece holds only some of it (S-E-45); `calls` as the measure's
/// [`Measure::cuts_calls`].
///
/// # Errors
///
/// A wire form that is not a mapping.
pub fn part_messages(
    messages: &dyn SplitMessages,
    part: &[Piece],
    calls: bool,
) -> Result<Vec<Value>, TokenError> {
    let mut borrowed = HashMap::new();
    part.iter()
        .map(|piece| {
            let message = messages.message(piece.message)?;
            if !piece.projected {
                return Ok(message.wire);
            }
            let arguments = calls_of(&message.wire, calls);
            let projection = if let Some(cut) = messages
                .cut_text(piece.message, calls)
                .and_then(OnceCell::get)
            {
                let (text, points) = cut.indexed(message.text);
                Projection::Indexed(text, points)
            } else {
                let cut = borrowed.entry(piece.message).or_insert_with(|| {
                    BorrowedCut::new(
                        message.text,
                        arguments.iter().map(|(_, raw)| raw.as_str().unwrap_or("")),
                    )
                });
                Projection::Borrowed(cut)
            };
            project(&message, piece, &arguments, projection)
        })
        .collect()
}

/// Whether `chunk` holds every piece of `part`.
fn holds(chunk: &[Piece], part: &[Piece]) -> bool {
    part.iter().all(|p| {
        chunk.iter().any(|q| {
            q.message == p.message
                && (!q.projected || p.projected)
                && q.start <= p.start
                && p.end <= q.end
        })
    })
}

/// Maximum number of input messages a summed measure's framing reads, newest first.
const FRAMING_READ: usize = 33;

/// Python's `_largest_fit` with one candidate per rank and `filled=True`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "match Python's float interpolation and positive integer conversion"
)]
fn largest_filled_fit(
    most: usize,
    empty: usize,
    limit: usize,
    mut guess: usize,
    mut measure: impl FnMut(usize) -> Result<(usize, Piece), TokenError>,
) -> Result<Option<Piece>, TokenError> {
    let mut low = 0;
    let mut high = None::<(usize, usize)>;
    let mut width = most.saturating_add(1);
    let mut best = None;
    loop {
        let rank = guess.clamp(low + 1, high.map_or(most, |(rank, _)| rank - 1));
        let (tokens, piece) = measure(rank)?;
        if tokens <= limit {
            low = rank;
            best = Some((tokens, piece));
            if tokens == limit || low == most {
                return Ok(Some(piece));
            }
        } else {
            high = Some((rank, tokens));
        }
        let low_tokens = best.map_or(empty, |(tokens, _)| tokens);
        if let Some((upper, high_tokens)) = high {
            let gap = upper - low;
            if gap <= 1 {
                return Ok(best.map(|(_, piece)| piece));
            }
            guess = if gap > width / 2 {
                usize::midpoint(low, upper)
            } else {
                let step = (limit as f64 + 0.5 - low_tokens as f64) * gap as f64
                    / (high_tokens - low_tokens) as f64;
                low.saturating_add(step as usize)
            };
            width = gap;
        } else if low_tokens <= empty {
            guess = low.saturating_mul(2);
        } else {
            let rise = (low_tokens - empty) as f64 / low as f64;
            let step = (limit - low_tokens).saturating_add(1) as f64 / rise;
            guess = low.saturating_add(step.ceil() as usize);
        }
    }
}

/// Find the longest fitting text with Python's count-based exponential bracket.
fn longest_by_counts(
    length: usize,
    limit: usize,
    guess: usize,
    mut measure: impl FnMut(usize) -> Result<usize, TokenError>,
) -> Result<usize, TokenError> {
    let (mut low, mut high) = (0, guess.min(length));
    while measure(high)? <= limit {
        if high == length {
            return Ok(length);
        }
        low = high;
        high = length.min(high.saturating_mul(2));
    }
    while high - low > 1 {
        let middle = usize::midpoint(low, high);
        if measure(middle)? <= limit {
            low = middle;
        } else {
            high = middle;
        }
    }
    Ok(low)
}

fn signed(count: usize) -> i128 {
    i128::try_from(count).unwrap_or(i128::MAX)
}

fn unsigned(value: i128) -> usize {
    usize::try_from(value.max(0)).unwrap_or(usize::MAX)
}

/// What a piece of own count `count` adds to a summed measure's chunk: its count less the
/// framing, none below 0, none for a piece that counts nothing.
fn own_part(count: usize, framing: i128) -> usize {
    if count == 0 {
        0
    } else {
        unsigned(signed(count) - framing)
    }
}

fn no_room() -> TokenError {
    TokenError::new(
        "conversation_too_large",
        "cannot split the input: the split context leaves no room within max_input_tokens",
    )
}

fn size_limit(what: &str, count: usize, most: usize) -> TokenError {
    TokenError::new(
        "size_limit",
        format!("split {what}: at least {count}, exceeding max_comprehension_items={most}"),
    )
}

/// `read`'s chunks of the whole split.
fn chunk_range(len: usize, read: Read) -> std::ops::Range<usize> {
    match read {
        Read::All => 0..len,
        Read::Newest(k) => len.saturating_sub(k)..len,
        Read::Oldest(k) => 0..len.min(k),
    }
}

fn slice(mut chunks: Vec<Vec<Piece>>, read: Read) -> Vec<Vec<Piece>> {
    let range = chunk_range(chunks.len(), read);
    chunks.truncate(range.end);
    if range.start == 0 {
        chunks
    } else {
        chunks.split_off(range.start)
    }
}

/// An inside cut's result, kept across scans: the piece's code-point range.
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
struct CutFound {
    piece: Option<(usize, usize)>,
}

/// A measure's tokenizer and the bytes that name it in a cache key; None for a remote
/// measure, each of whose counts is a call of the alias.
fn measure_tag(measure: &Measure) -> Option<(&LocalTokenizer, Vec<u8>)> {
    let (Measure::Texts(t, _) | Measure::Request(t, ..) | Measure::Rendered(t, ..)) = measure
    else {
        return None;
    };
    // Counts made by calls are each a call the result cache keeps: no cut or plan of theirs is.
    if !t.caches() {
        return None;
    }
    let named = |tag: u8, text: &str| {
        let mut bytes = vec![tag];
        bytes.extend((text.len() as u64).to_le_bytes());
        bytes.extend_from_slice(text.as_bytes());
        bytes
    };
    match measure {
        Measure::Texts(t, form) => Some((t, form.tag())),
        Measure::Request(t, margins, form) => {
            let mut bytes = match form {
                RequestForm::Wire => vec![3],
                RequestForm::Evidence(boundary) => named(4, boundary),
                RequestForm::Completion => vec![5],
            };
            bytes.extend((margins.once as u64).to_le_bytes());
            bytes.extend((margins.per_message as u64).to_le_bytes());
            Some((t, bytes))
        }
        Measure::Remote(..) | Measure::Built(..) | Measure::Registered { .. } => None,
        Measure::Rendered(t, builder) => Some((t, named(6, builder))),
    }
}

/// The key of a whole split's plan (PM-98): the measure, the arguments and every input message
/// as the measure reads it. Only a read of the whole split has one: a bounded read reaches
/// only the messages near its end, and keying it by every message would read the whole input
/// it is built not to read (S-E-51); its counts and cuts are cached instead.
fn plan_key(
    splitter: &Splitter<'_>,
    settings: SplitSettings,
) -> Result<Option<cache::Key>, TokenError> {
    let Some((tokenizer, tag)) = measure_tag(splitter.measure) else {
        return Ok(None);
    };
    let mut numbers: Vec<usize> = vec![
        settings.limit,
        settings.overlap,
        settings.anchor as usize,
        settings.cut_keep as usize,
        usize::from(settings.most.is_some()),
        settings.most.unwrap_or(0),
        splitter.context.len(),
    ];
    numbers.extend(splitter.context.iter().copied());
    let numbers: Vec<u8> = numbers
        .iter()
        .flat_map(|n| (*n as u64).to_le_bytes())
        .collect();
    let mut parts: Vec<&[u8]> = vec![&tag, &numbers];
    for message in 0..splitter.messages.len() {
        splitter.identity(message, &mut parts)?;
    }
    let kind = if settings.anchor != Anchor::Start
        && matches!(
            splitter.measure,
            Measure::Texts(_,form) if form.ranked()
        ) {
        "split-plan-judge-tail-v3"
    } else if splitter.carries_zero_wire_overlap() {
        "split-plan-v12"
    } else {
        "split-plan-v11"
    };
    Ok(Some(cache::key(kind, tokenizer.identity(), &parts)))
}

/// `model(a).split(messages, limit, ...)` read as `read` says (S-E-43 to S-E-51). `context`
/// lists the input messages the context holds; they open every chunk and are not split. A
/// bounded read builds only the chunks it reads. Additive counts stop at the closing
/// message. A nonadditive request must also be checked for whole fit.
///
/// # Errors
///
/// `invalid_input` for a limit below 1, `conversation_too_large` for a message that cannot be
/// cut and alone exceeds the limit, `size_limit` past `max_comprehension_size`,
/// `token_count_unavailable` for a cut inside a message on a remote measure, and tokenizer
/// errors.
pub fn split(
    messages: &[SplitMessage<'_>],
    context: &[usize],
    measure: &Measure,
    settings: SplitSettings,
    read: Read,
) -> Result<Split, TokenError> {
    split_with(&messages, context, measure, settings, read)
}

/// [`split`] over a lazy [`SplitMessages`] source: reads and builds only the messages the
/// split reaches (S-E-51).
///
/// # Errors
///
/// As [`split`], plus any error returned by [`SplitMessages::message`] for a reached message.
pub fn split_with(
    messages: &dyn SplitMessages,
    context: &[usize],
    measure: &Measure,
    settings: SplitSettings,
    read: Read,
) -> Result<Split, TokenError> {
    split_with_check(messages, context, measure, settings, read, None).map(|(split, _)| split)
}

/// Validates selected chunks before their context is copied into each output.
pub(crate) type CheckChunks<'a> =
    &'a dyn Fn(u64, &[usize], &[Vec<Piece>]) -> Result<(), TokenError>;

pub(crate) fn split_with_check(
    messages: &dyn SplitMessages,
    context: &[usize],
    measure: &Measure,
    settings: SplitSettings,
    read: Read,
    check: Option<(u64, CheckChunks<'_>)>,
) -> Result<(Split, bool), TokenError> {
    split_counted(messages, context, measure, settings, read, None, check)
}

#[expect(
    clippy::too_many_lines,
    reason = "one selection and acceptance path for bounded and whole splits"
)]
fn split_counted(
    messages: &dyn SplitMessages,
    context: &[usize],
    measure: &Measure,
    settings: SplitSettings,
    read: Read,
    built: Option<BuiltCount<'_>>,
    check: Option<(u64, CheckChunks<'_>)>,
) -> Result<(Split, bool), TokenError> {
    if settings.limit < 1 {
        return Err(TokenError::invalid_input(format!(
            "cannot split the input: max_input_tokens is {}, less than 1",
            settings.limit
        )));
    }
    if let Some(most) = settings.most
        && messages.len() > most
    {
        return Err(size_limit("input messages", messages.len(), most));
    }
    let empty = Split {
        chunks: Vec::new(),
        measurements: Vec::new(),
    };
    let Some(last) = (0..messages.len()).rev().find(|m| !context.contains(m)) else {
        return Ok((empty, true));
    };
    if matches!(read, Read::Newest(0) | Read::Oldest(0)) {
        return Ok((empty, true));
    }
    let mut splitter = Splitter::new(messages, context, measure, settings);
    splitter.built = built;
    splitter.read = read;
    splitter.grouped_counter = match (read, settings.anchor, context, measure) {
        (Read::Newest(1), Anchor::End | Anchor::Hybrid, [], Measure::Texts(tokenizer, form))
            if form.escaped().is_some() =>
        {
            tokenizer.host_answers()
        }
        _ => None,
    };
    splitter.max_output_messages = check.map(|(limit, _)| limit);
    let shared_plan = SharedWirePlan::for_split(&splitter, read, last)?;
    let whole_plan = if shared_plan.is_none() {
        SharedWholeWirePlan::for_split(&splitter, read)
    } else {
        None
    };
    splitter.host_wire_plan = whole_plan.is_some();
    let cached = match (&shared_plan, &whole_plan) {
        (Some(plan), _) => plan.get(&splitter)?,
        (_, Some(plan)) => plan.get(&splitter, last)?,
        _ => None,
    };
    let shared_hit = cached.is_some();
    if !shared_hit
        && messages.len() == 1
        && context.is_empty()
        && let Some(whole) = splitter.single_message_fit(last, settings.limit)?
    {
        let chunks = vec![vec![whole]];
        if let Some((limit, check)) = check {
            check(limit, context, &chunks)?;
        }
        return Ok((Split { chunks, ..empty }, true));
    }
    let (whole, select, measured) = if let Some(cached) = cached {
        let select = shared_plan
            .as_ref()
            .map_or(read, |plan| plan.selection(read));
        (cached, select, false)
    } else if let Some(chunks) = splitter.bounded_chunks(last)? {
        (
            Split {
                chunks,
                measurements: splitter.measurements.take(),
            },
            Read::All,
            true,
        )
    } else {
        let (whole, measured) = whole_split(&splitter, settings, last, read, check)?;
        (whole, read, measured)
    };
    if let Some(most) = settings.most
        && whole.chunks.len() > most
    {
        return Err(size_limit("chunks", most + 1, most));
    }
    if let Some((limit, check)) = check {
        check(
            limit,
            context,
            &whole.chunks[chunk_range(whole.chunks.len(), select)],
        )?;
    }
    if !shared_hit {
        if let Some(plan) = shared_plan {
            plan.put(&whole)?;
        } else if let Some(plan) = whole_plan {
            plan.put(&splitter, &whole)?;
        }
    }
    let chunks = slice(whole.chunks, select);
    Ok((
        Split {
            chunks: with_context(&splitter, chunks)?,
            measurements: whole.measurements,
        },
        measured && !splitter.restored_wire_cut.get(),
    ))
}

/// Each chunk opened by the context's messages.
fn with_context(
    splitter: &Splitter<'_>,
    chunks: Vec<Vec<Piece>>,
) -> Result<Vec<Vec<Piece>>, TokenError> {
    if chunks.is_empty() || splitter.context.is_empty() {
        return Ok(chunks);
    }
    let context: Vec<Piece> = splitter
        .context
        .iter()
        .map(|&m| splitter.whole(m))
        .collect::<Result<_, _>>()?;
    Ok(chunks
        .into_iter()
        .map(|chunk| {
            let mut out = Vec::with_capacity(context.len() + chunk.len());
            out.extend_from_slice(&context);
            out.extend(chunk);
            out
        })
        .collect())
}

/// The whole split's geometry, without the context prefix that each selected chunk receives.
#[expect(
    clippy::too_many_lines,
    reason = "the whole split's local and request-backed fitting paths"
)]
fn whole_split(
    splitter: &Splitter<'_>,
    settings: SplitSettings,
    last: usize,
    read: Read,
    check: Option<(u64, CheckChunks<'_>)>,
) -> Result<(Split, bool), TokenError> {
    if splitter.start_block_exceeds_chunk_budget()? {
        return Ok((
            Split {
                chunks: splitter.chunks_from_start(0, None)?,
                measurements: splitter.measurements.borrow().clone(),
            },
            true,
        ));
    }
    if let Measure::Remote(CountSource::Host, counter, form @ RequestForm::Wire, _) =
        splitter.measure
        && counter.counts_texts()
    {
        splitter
            .host_chunks_left
            .set(Some(settings.most.unwrap_or(usize::MAX)));
        if let Some(whole) = splitter.whole_wire()? {
            return Ok((
                Split {
                    chunks: vec![whole],
                    measurements: Vec::new(),
                },
                true,
            ));
        }
        let chunks = match settings.anchor {
            Anchor::Start => splitter.chunks_from_start(0, None)?,
            Anchor::End => splitter.chunks_from_end(None)?,
            Anchor::Hybrid => splitter.hybrid(last)?,
        };
        if let Some((limit, check)) = check {
            check(
                limit,
                splitter.context,
                &chunks[chunk_range(chunks.len(), read)],
            )?;
        }
        // Each projected piece is a new request. Check the selected pieces together
        // after packing, in output order. Whole messages are already fitted by their
        // additive counts.
        let mut result = Ok(());
        for chunk in chunks
            .iter()
            .filter(|chunk| chunk.iter().any(|piece| piece.projected))
        {
            let request = splitter.with_context_pieces(chunk)?;
            let count = if settings.limit == splitter.host_probe() {
                splitter.sent(&request, settings.limit)
            } else {
                counter.selected_fit(&splitter.request(form, &request)?, settings.limit)
            };
            match count {
                Ok(count) if count <= settings.limit => {}
                Ok(_) => {
                    return Err(TokenError::new(
                        "conversation_too_large",
                        "cannot split the input: a part of one message exceeds max_input_tokens as it is sent",
                    ));
                }
                Err(error) if error.code == super::answered::PENDING => result = Err(error),
                Err(error) => return Err(error),
            }
        }
        result?;
        return Ok((
            Split {
                chunks,
                measurements: splitter.measurements.borrow().clone(),
            },
            true,
        ));
    }
    let key = plan_key(splitter, settings)?;
    let shared = key.and_then(|key| cache::active_shared().map(|tier| (tier, key)));
    if let Some((_, key)) = &shared {
        cache::shared_plan_fault(crate::services::shared::key(b"split-plan/2", &[key]))?;
    }
    if let Some(found) = key.as_ref().and_then(cache::cut::<(Vec<Vec<Piece>>, bool)>) {
        // A plan read from the cache measures nothing.
        return Ok((
            Split {
                chunks: found.0.clone(),
                measurements: Vec::new(),
            },
            found.1,
        ));
    }
    if let Some((tier, key)) = &shared
        && let Some(found) = shared_local_plan(splitter, tier, *key)?
    {
        let plan = Arc::new((found.chunks.clone(), false));
        cache::store_cut(key, Arc::clone(&plan), plan_bytes(&plan.0));
        return Ok((found, false));
    }
    // The plan is stored if absent and never waited for, so it is made holding no entry: a
    // whole split reaches every message, and their counts, then the encodings of the messages
    // it must cut, run at once.
    let all = splitter.input_pieces()?;
    splitter.gather_calls(&all);
    splitter.prefetch(&all, std::slice::from_ref(&all), 0);
    splitter.prefetch_cut_encodings(&all);
    let chunks = if splitter.fits(&all)? && splitter.excess(&all, settings.limit)? == 0 {
        vec![all]
    } else {
        match settings.anchor {
            Anchor::Start => splitter.fitted(splitter.chunks_from_start(0, None)?)?,
            Anchor::End => splitter.chunks_from_end(None)?,
            Anchor::Hybrid => splitter.hybrid(last)?,
        }
    };
    if let Some(key) = key {
        let plan = Arc::new((chunks.clone(), true));
        cache::store_cut(&key, Arc::clone(&plan), plan_bytes(&plan.0));
    }
    if let Some((tier, key)) = &shared {
        use crate::services::shared;
        let shared_key = shared::key(b"split-plan/2", &[key]);
        if shared::put(tier, shared_key, &chunks).map_err(TokenError::tier)? {
            cache::active_tier1().replace_shared(shared_key);
        }
    }
    Ok((
        Split {
            chunks,
            measurements: splitter.measurements.borrow().clone(),
        },
        true,
    ))
}

/// A trimmed call's count of messages as it sends them (S-E-52, S-E-53), given the part's wire
/// messages (`part_messages`).
pub type Count<'f> = &'f dyn Fn(&[Value]) -> Result<usize, TokenError>;

/// `trim(x, N, from=...)` with `N` written (S-E-52, S-E-54): the newest chunk of the
/// `from="end"` split, or the oldest of the `from="start"` split, built from that end alone.
/// From the start, a part that `sent`, the part's messages counted as the call sends them
/// alone, finds over `N` is divided in two, its context kept, and its first half kept, until
/// it is not over; a part of one piece still over fails with `conversation_too_large`.
///
/// # Errors
///
/// As `split`.
pub fn trim(
    messages: &dyn SplitMessages,
    context: &[usize],
    measure: &Measure,
    limit: usize,
    from_start: bool,
    cut_keep: CutKeep,
    sent: Option<Count<'_>>,
) -> Result<Vec<Piece>, TokenError> {
    let mut part = trim_part(
        messages, context, measure, limit, from_start, cut_keep, None,
    )?;
    let Some(sent) = sent.filter(|_| from_start) else {
        return Ok(part);
    };
    while sent(&part_messages(messages, &part, measure.cuts_calls())?)? > limit {
        let held = context.len().min(part.len());
        let rest = part.len() - held;
        if rest <= 1 {
            return Err(TokenError::new(
                "conversation_too_large",
                format!(
                    "cannot split the input: a part of one message exceeds max_input_tokens \
                     {limit} as it is sent"
                ),
            ));
        }
        part.truncate(held + rest / 2);
    }
    Ok(part)
}

/// Counts a registered builder's candidates as complete requests on the splitter's thread.
pub(crate) fn trim_built(
    messages: &dyn SplitMessages,
    context: &[usize],
    encoder: Option<Arc<LocalTokenizer>>,
    limit: usize,
    from_start: bool,
    cut_keep: CutKeep,
    count: BuiltCount<'_>,
) -> Result<Vec<Piece>, TokenError> {
    trim_part(
        messages,
        context,
        &Measure::Built(BuiltMeasure(encoder)),
        limit,
        from_start,
        cut_keep,
        Some(count),
    )
}

fn trim_part(
    messages: &dyn SplitMessages,
    context: &[usize],
    measure: &Measure,
    limit: usize,
    from_start: bool,
    cut_keep: CutKeep,
    built: Option<BuiltCount<'_>>,
) -> Result<Vec<Piece>, TokenError> {
    let settings = SplitSettings {
        limit,
        overlap: 0,
        anchor: if from_start {
            Anchor::Start
        } else {
            Anchor::End
        },
        cut_keep: if from_start { CutKeep::None } else { cut_keep },
        most: None,
    };
    let read = if from_start {
        Read::Oldest(1)
    } else {
        Read::Newest(1)
    };
    let (split, measured) = split_counted(messages, context, measure, settings, read, built, None)?;
    let chunk = if from_start {
        split.chunks.into_iter().next()
    } else {
        split.chunks.into_iter().last()
    };
    if let Some(chunk) = chunk {
        if !measured
            && Splitter::new(messages, context, measure, settings).sent(&chunk, limit)? > limit
        {
            return Err(TokenError::new(
                "invalid_output",
                "read an oversized chunk in a shared split plan",
            ));
        }
        Ok(chunk)
    } else {
        Ok(Vec::new())
    }
}

pub(crate) fn stock_classifier_tokenizer(measure: &Measure) -> Option<&Arc<LocalTokenizer>> {
    match measure {
        Measure::Rendered(tokenizer, builder)
            if tokenizer.host_answers().is_some()
                && crate::extension::builder(builder)
                    .is_some_and(|builder| builder.bounded_classifier_trim) =>
        {
            Some(tokenizer)
        }
        _ => None,
    }
}

pub(crate) fn trim_stock_classifier(
    messages: &dyn SplitMessages,
    context: &[usize],
    measure: &Measure,
    tokenizer: &Arc<LocalTokenizer>,
    limit: usize,
    cut_keep: CutKeep,
) -> Result<Vec<Piece>, TokenError> {
    let settings = SplitSettings {
        cut_keep,
        ..settings_of(limit)
    };
    let mut splitter = Splitter::new(messages, context, measure, settings);
    splitter.classifier_trim = true;
    splitter.classifier_trim(tokenizer)
}

/// A trimmed call's count of a part as it sends it with the rest of the call (S-E-53): the
/// part's pieces, or, for `None`, one message with no text in their place.
pub type CallCount<'f> = &'f dyn Fn(Option<&[Piece]>) -> Result<usize, TokenError>;

/// `trim(x)` with the size left out (S-E-53): the size is the call's room, `input_limit`, the
/// operation's `input.max_input_tokens`, less what `call` counts for one message with no text
/// beyond what the split measures for it. The kept part is then counted by `call` with the
/// rest of the call, and split again smaller while it is over `input_limit`: the next size is
/// the one that would fit if the part's cost grew with its size, unless that is outside the
/// sizes still open, then the middle of them (`_fitting_size`). A trim with no part, of an
/// input of only its context, keeps none.
///
/// # Errors
///
/// `invalid_input` for a room below 1, `conversation_too_large` when no part fits as sent, and
/// as `split`.
#[expect(
    clippy::too_many_arguments,
    reason = "a trim's arguments and the call's two counts"
)]
pub fn trim_to_room(
    messages: &dyn SplitMessages,
    context: &[usize],
    measure: &Measure,
    input_limit: usize,
    from_start: bool,
    cut_keep: CutKeep,
    sent: Option<Count<'_>>,
    call: CallCount<'_>,
) -> Result<Vec<Piece>, TokenError> {
    trim_to_room_sized(
        messages,
        context,
        measure,
        input_limit,
        from_start,
        cut_keep,
        sent,
        call,
    )
    .map(|(part, _)| part)
}

/// A trim to the operation's room, with the size at which its part fit.
///
/// # Errors
///
/// As [`trim_to_room`].
#[expect(
    clippy::too_many_arguments,
    reason = "a trim's arguments and the call's two counts"
)]
pub fn trim_to_room_sized(
    messages: &dyn SplitMessages,
    context: &[usize],
    measure: &Measure,
    input_limit: usize,
    from_start: bool,
    cut_keep: CutKeep,
    sent: Option<Count<'_>>,
    call: CallCount<'_>,
) -> Result<(Vec<Piece>, usize), TokenError> {
    // What the rest of the call adds, measured beside one message with no text, which every
    // form renders as the call does.
    let wire = Value::from_pairs([("role", Value::from("user")), ("content", Value::from(""))]);
    let blank = [SplitMessage {
        role: "user",
        text: "",
        cuttable: false,
        wire: wire.clone(),
    }];
    let blank_slice: &[SplitMessage<'_>] = &blank;
    let measured = Splitter::new(&blank_slice, &[], measure, settings_of(input_limit))
        .without_piece_cache()
        .size(
            &[Piece {
                message: 0,
                start: 0,
                end: 0,
                projected: false,
            }],
            usize::MAX,
        )?;
    let rest = call(None)?.saturating_sub(measured);
    if rest >= input_limit {
        let room = i128::try_from(input_limit).unwrap_or(i128::MAX)
            - i128::try_from(rest).unwrap_or(i128::MAX);
        return Err(TokenError::invalid_input(format!(
            "cannot split the input: max_input_tokens is {room}, less than 1"
        )));
    }
    let room = input_limit - rest;
    let too_large = || {
        TokenError::new(
            "conversation_too_large",
            "cannot split the input: no part of it fits max_input_tokens as it is sent",
        )
    };
    let (mut size, mut too_small, mut over): (usize, usize, Option<usize>) = (room, 0, None);
    loop {
        let guess = match trim(messages, context, measure, size, from_start, cut_keep, sent) {
            Err(error) if error.code == "conversation_too_large" && over.is_some() => {
                too_small = size;
                size
            }
            Err(error) => return Err(error),
            Ok(part) if part.is_empty() => return Ok((part, size)),
            Ok(part) => {
                let counted = call(Some(&part))?;
                if counted <= input_limit {
                    return Ok((part, size));
                }
                over = Some(size);
                let excess = counted - input_limit;
                size.saturating_mul(room) / room.saturating_add(excess)
            }
        };
        let upper = over.unwrap_or(usize::MAX);
        size = if too_small < guess && guess < upper {
            guess
        } else {
            usize::midpoint(too_small, upper)
        };
        if size <= too_small {
            return Err(too_large());
        }
    }
}

/// The settings of a split to `limit` that only measures.
fn settings_of(limit: usize) -> SplitSettings {
    SplitSettings {
        limit,
        overlap: 0,
        anchor: Anchor::End,
        cut_keep: CutKeep::None,
        most: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newest_guardrail_at_exact_budget_counts_only_the_next_nonempty_record() {
        let answers = Arc::new(super::super::answered::Answers::by_texts());
        let tokenizer = Arc::new(LocalTokenizer::by_calls("exact", Arc::clone(&answers)));
        let form = TextForm::bind(
            crate::extension::RecordPlan {
                render: Render::Json,
                skip_empty: true,
                separator: Separator::Each(", ".to_owned()),
                after_space: true,
                fit: Fit::Escaped(2),
            },
            String::new(),
        )
        .unwrap();
        let measure = Measure::Texts(tokenizer, form);
        let settings = SplitSettings {
            cut_keep: CutKeep::Start,
            ..settings_of(2)
        };
        let answer = |text| {
            let mut fits = answers.take_reads().fits;
            assert_eq!(fits.len(), 1);
            let fit = fits.pop().unwrap();
            assert_eq!(fit.cap(), 2);
            assert_eq!(
                fit.texts.iter().map(|t| &**t).collect::<Vec<_>>(),
                [escaped_record("user", text).as_str(), ", "]
            );
            answers.answer_fit(fit, vec![1, 1]);
        };
        for older in ["", "y"] {
            let input = [older, "x"].map(|text| SplitMessage {
                role: "user",
                text,
                cuttable: true,
                wire: Value::from_pairs([
                    ("role", Value::from("user")),
                    ("content", Value::from(text)),
                ]),
            });
            let newest = || split(&input, &[], &measure, settings, Read::Newest(1));
            assert_eq!(newest().unwrap_err().code, "pending");
            // The second read reuses x. Only the older nonempty record needs a count.
            answer(if older.is_empty() { "x" } else { older });
            let result = newest().unwrap();
            let chunk = &result.chunks[0];
            assert_eq!(chunk.len(), if older.is_empty() { 2 } else { 1 });
            let last = chunk.last().unwrap();
            assert_eq!((last.message, last.start, last.end), (1, 0, 1));
            assert_eq!(answers.take_reads().fits.len(), 0);
        }
    }

    #[cfg(feature = "fakes")]
    fn pinned_characters(name: &str) -> Arc<LocalTokenizer> {
        use sha2::{Digest, Sha256};

        let vocab: HashMap<_, _> = (0u32..128)
            .map(|id| (char::from_u32(id).unwrap().to_string(), id))
            .chain((0..256).map(|byte| (format!("<0x{byte:02X}>"), 256 + byte)))
            .chain([("▁".to_owned(), 512), ("<unk>".to_owned(), 513)])
            .collect();
        let asset = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 513, "content": "<unk>", "single_word": false, "lstrip": false,
                 "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            "pre_tokenizer": {
                "type": "Split", "pattern": {"String": " "},
                "behavior": "MergedWithPrevious", "invert": false,
            },
            "decoder": {"type": "Replace", "pattern": {"String": name}, "content": " "},
            "model": {"type": "BPE", "byte_fallback": true, "vocab": vocab, "merges": []},
        })
        .to_string()
        .into_bytes();
        let revision = Sha256::digest(&asset).into();
        LocalTokenizer::load_pinned(name, asset, revision)
            .unwrap()
            .0
    }

    #[cfg(feature = "fakes")]
    fn ranked_json_cut(text: &str, pinned: &Arc<LocalTokenizer>) -> Split {
        let answers =
            super::super::answered::Answers::by_texts().with_pinned(Some(Arc::clone(pinned)));
        let tokenizer = Arc::new(LocalTokenizer::by_calls("pinned-judge", Arc::new(answers)));
        let input = [SplitMessage {
            role: "user",
            text,
            cuttable: true,
            wire: Value::from_pairs([
                ("role", Value::from("user")),
                ("content", Value::from(text)),
            ]),
        }];
        split(
            &input,
            &[],
            &Measure::Texts(
                tokenizer,
                TextForm::bind(
                    crate::extension::RecordPlan {
                        render: crate::extension::Render::Strip("EXAMPLE".to_owned()),
                        skip_empty: false,
                        separator: crate::extension::Separator::Fixed(1),
                        after_space: false,
                        fit: crate::extension::Fit::Ranked,
                    },
                    String::new(),
                )
                .unwrap(),
            ),
            SplitSettings {
                limit: 96,
                overlap: 0,
                anchor: Anchor::End,
                cut_keep: CutKeep::None,
                most: None,
            },
            Read::Newest(1),
        )
        .unwrap()
    }

    #[cfg(feature = "fakes")]
    #[test]
    fn a_rounded_pinned_ranked_json_encodes_only_the_needed_suffix() {
        let pinned = pinned_characters("rounded-ranked-json-suffix");
        let text = "ab".repeat(35_000);
        let before = pinned.encoded().1;

        let result = ranked_json_cut(&text, &pinned);

        assert_eq!(result.chunks[0][0].start, text.len() - 64);
        let encoded = pinned.encoded().1 - before;
        assert!(encoded < 8 * 1024, "{encoded} bytes encoded");
    }

    #[cfg(feature = "fakes")]
    #[test]
    fn a_pinned_ranked_json_reuses_the_newest_cut_geometry() {
        let pinned = pinned_characters("cached-ranked-json-suffix");
        let text = "abc ".repeat(200);

        let cold = ranked_json_cut(&text, &pinned);
        let warm = ranked_json_cut(&text, &pinned);

        assert!(matches!(&cold.measurements[..], [probes] if *probes > 0));
        assert_eq!(warm.chunks, cold.chunks);
        assert_eq!(warm.measurements, [0]);
    }

    #[test]
    fn a_newest_chunk_defers_overlap_until_the_preceding_chunk_is_read() {
        let tokenizer = LocalTokenizer::load(
            concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/char_tokenizer"),
            None,
        )
        .unwrap();
        let measure = Measure::Request(
            tokenizer,
            Margins {
                once: 0,
                per_message: 0,
            },
            RequestForm::Wire,
        );
        let input = ["a b c d e f", "ok"].map(|text| SplitMessage {
            role: "user",
            text,
            cuttable: true,
            wire: Value::from_pairs([
                ("role", Value::from("user")),
                ("content", Value::from(text)),
            ]),
        });
        let messages = input.as_slice();
        let splitter = Splitter::new(
            &messages,
            &[],
            &measure,
            SplitSettings {
                limit: 7,
                overlap: 3,
                anchor: Anchor::End,
                cut_keep: CutKeep::Default,
                most: None,
            },
        );

        let (chunk, before) = splitter.newest_chunk(splitter.whole(1).unwrap()).unwrap();

        assert_eq!(chunk.len(), 2);
        assert!(splitter.spaces.borrow().is_empty());
        let remaining = splitter.preceding_piece(before.unwrap()).unwrap();
        assert!(remaining.end > chunk[0].start);
        assert!(splitter.spaces.borrow().contains_key(&0));
    }
}
