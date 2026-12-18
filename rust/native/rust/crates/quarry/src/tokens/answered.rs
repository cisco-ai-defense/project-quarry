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

//! Counts and encodings made by calls of the alias (S-E-38). A cut
//! or a split reads them from what the calls answered so far; a text it reads that no call
//! answered yet is recorded as needed, and the read fails with [`PENDING`], so the evaluator
//! asks for the needed calls and runs the cut again once they are answered. Each count and
//! encoding is a call of its alias, counted toward `max_model_calls` and kept by the result
//! cache, so nothing here outlives the rule binding that holds it.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use ahash::RandomState;
use minijinja::value::{Value, ValueKind};

use super::CandidateSeams;
use super::remote::{RemoteCountRequest, RemoteCounter};
use super::split::{Boundaries, Piece};
use super::windows::TailTokenStarts;
use super::{Encoding, LocalTokenizer, TokenError, cache, wire_cache};
use crate::eval::value::TextBytes;
use crate::services::call::HOST_TEXT_COUNT_CAP;
use crate::services::value::Key;
use crate::template::pyjson::Dumps;

/// The code of a read that waits for calls ([`Answers::take_needs`] lists them).
pub const PENDING: &str = "pending";

/// The texts a read needs that no call answered yet, each listed once, in the order read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Needs {
    /// Texts to encode, with the result each read needs.
    pub encodes: Vec<EncodeNeed>,
    pub(crate) encoding_inputs: Vec<EncodeInput>,
    /// Positions in `encodes` whose readers only require a count.
    pub(crate) ids_count_only: HashSet<usize>,
    /// Texts to count, without special tokens.
    pub counts: Vec<Arc<str>>,
    /// Independent, capped requests for text counts.
    pub capped: Vec<(usize, Vec<Arc<str>>)>,
    /// Selected wire chunks, each checked as its own capped request.
    pub(crate) fits: Vec<FitNeed>,
    pub(crate) byte_bound: bool,
    /// Requests to count.
    pub requests: Vec<RequestNeed>,
}

/// A requested encoding, in the order the cut first reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EncodeNeed {
    /// Token IDs and the code-point offsets they cover.
    Offsets(Arc<str>),
    /// The same token IDs without offsets.
    Ids(Arc<str>),
}

/// The scan's pending encodes retain the input view into the callback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum EncodeInput {
    Offsets(TextBytes),
    Ids(TextBytes),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FitNeed {
    key: FitKey,
    pub texts: Vec<TextBytes>,
}

impl FitNeed {
    pub(crate) fn cap(&self) -> usize {
        self.key.cap
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FitKey {
    cap: usize,
    texts: Vec<usize>,
}

/// A request a read needs counted by a call of the alias.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestNeed {
    /// Its key, which its answer is recorded by.
    pub key: Arc<str>,
    /// Its messages as the measure sends them.
    pub messages: Vec<Value>,
    /// The pieces of the split's input its messages are, when it sends them as written or
    /// quoted ([`RemoteCountRequest::pieces`]).
    pub pieces: Vec<super::split::Piece>,
    /// The split's request form and piece slice identifying this request inside the active
    /// `with_calls` scope.
    pub(crate) cache_pieces: Option<(super::split::RequestForm, Vec<super::split::Piece>)>,
    /// The rendered request's tools, present only when the messages are already prepared.
    pub(crate) built_tools: Option<Vec<Value>>,
}

impl Needs {
    /// Whether nothing is needed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.encodes.is_empty()
            && self.encoding_inputs.is_empty()
            && self.counts.is_empty()
            && self.capped.is_empty()
            && self.fits.is_empty()
            && !self.byte_bound
            && self.requests.is_empty()
    }
}

#[derive(Default)]
struct Known {
    // These scan-local tables hash whole renderings on the lookups.
    encodings: HashMap<TextBytes, EncodedInput, RandomState>,
    counts: HashMap<TextBytes, usize, RandomState>,
    texts: Vec<TextAnswers>,
    fits: HashMap<FitKey, Vec<usize>>,
    rendered_scopes: HashMap<RenderedScope, usize>,
    rendered_pieces: Vec<HashMap<Box<[Piece]>, usize>>,
    rendering_scope: Option<usize>,
    tail_alignments: HashMap<(usize, usize, usize), Arc<TailTokenStarts>>,
    requests: HashMap<Arc<str>, usize>,
    piece_scope_active: bool,
    piece_requests: HashMap<super::split::RequestForm, HashMap<Box<[super::split::Piece]>, usize>>,
    byte_bound: Option<bool>,
    wire_blocks: wire_cache::Blocks,
    needs: Needs,
    /// What `needs` lists by kind, so a need is listed once at any size.
    listed: [HashSet<Arc<str>, RandomState>; 2],
    listed_encodings: [HashSet<TextBytes, RandomState>; 2],
}

#[derive(Clone, Debug)]
pub(crate) enum TokenIds {
    Full(Arc<Encoding>),
    Ids(Arc<Vec<u32>>),
}

impl TokenIds {
    pub(super) fn as_slice(&self) -> &[u32] {
        match self {
            Self::Full(encoding) => &encoding.ids,
            Self::Ids(ids) => ids,
        }
    }

    pub(super) fn allocation(&self) -> crate::services::cache::SharedAllocation {
        use crate::services::cache::SharedAllocation;
        match self {
            Self::Full(encoding) => SharedAllocation::encoding(encoding),
            Self::Ids(ids) => SharedAllocation::ids(ids),
        }
    }
}

#[derive(Default)]
struct EncodedInput {
    encoding: Option<Arc<EncodingAnswer>>,
    ids: Option<Arc<Vec<u32>>>,
    id_count: Option<usize>,
}

struct EncodingAnswer {
    data: Arc<Encoding>,
    boundaries: [OnceLock<Arc<Boundaries>>; 2],
}

/// Exact counts and cap-specific replies for one rendered text. A batched fit still
/// keys the complete ordered request, since a host answers those texts together.
struct TextAnswers {
    text: TextBytes,
    count: TextCount,
    fits: Vec<(usize, usize)>,
}

#[derive(Clone, Copy, Default)]
enum TextCount {
    #[default]
    Pending,
    Exact(usize),
    AtLeast(usize),
}

impl TextCount {
    /// An exact count, or a lower bound that proves overflow at `cap`.
    fn up_to(self, cap: usize) -> Option<usize> {
        match self {
            Self::Pending => None,
            Self::Exact(count) => Some(count),
            Self::AtLeast(count) => (count > cap).then_some(count),
        }
    }
}

impl Known {
    /// The need of `kind` for `text` when it is new, listed.
    fn list(&mut self, kind: usize, text: &Arc<str>) -> bool {
        self.listed[kind].insert(Arc::clone(text))
    }

    fn rendered_index(&self, pieces: Option<&[Piece]>) -> Option<usize> {
        self.rendered_pieces[self.rendering_scope?]
            .get(pieces?)
            .copied()
    }

    fn keep_rendering(&mut self, pieces: Option<&[Piece]>, text: TextBytes) -> Option<usize> {
        if text.is_empty() {
            return None;
        }
        let index = self.intern_rendered(text);
        if let (Some(scope), Some(pieces)) = (self.rendering_scope, pieces) {
            self.rendered_pieces[scope].insert(pieces.into(), index);
        }
        Some(index)
    }

    fn intern_rendered(&mut self, text: TextBytes) -> usize {
        *self.counts.entry(text.clone()).or_insert_with(|| {
            let index = self.texts.len();
            self.texts.push(TextAnswers {
                text,
                count: TextCount::Pending,
                fits: Vec::new(),
            });
            index
        })
    }

    fn intern(&mut self, text: Arc<str>) -> usize {
        if let Some(&index) = self.counts.get(&*text) {
            return index;
        }
        self.intern_rendered(text.into())
    }

    /// Share the text with every retry of its count, even while the host has yet to reply.
    fn count_input(&mut self, text: &str) -> Arc<str> {
        if let Some((shared, _)) = self.counts.get_key_value(text) {
            return Arc::clone(shared.as_arc());
        }
        let shared: Arc<str> = Arc::from(text);
        self.intern_rendered(Arc::clone(&shared).into());
        shared
    }
}

const ENCODE: usize = 0;
const IDS: usize = 1;
const COUNT: usize = 0;
const REQUEST: usize = 1;

/// The stock classifier's input and context identify its rendering across rounds.
pub(crate) type RenderedScope = (Key, Key);

/// RAII guard for a single `with_calls` split/trim scope, caching remote request counts by
/// piece slice so restarts skip rebuilding and hashing `Value` messages.
pub(crate) struct PieceScope(Arc<Answers>);

impl Drop for PieceScope {
    fn drop(&mut self) {
        let mut known = self.0.lock();
        known.piece_scope_active = false;
        known.piece_requests.clear();
        known.rendering_scope = None;
    }
}

/// Tokenizer answers and pending reads for one rule binding. A pinned host
/// tokenizer answers those same reads synchronously in Rust.
#[derive(Default)]
pub struct Answers {
    known: Mutex<Known>,
    /// Whether a request is counted as the host counts it: the sum of its texts' counts, each
    /// text one count call; else each request is one count call of its own.
    by_texts: bool,
    pinned: Option<Arc<LocalTokenizer>>,
    byte_bound_enabled: bool,
    width: Option<usize>,
    shared_width: Option<usize>,
    shared_split_identity: Option<[u8; 32]>,
    host_tokenizer_cache_identity: Option<super::cache::Key>,
}

impl std::fmt::Debug for Answers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let known = self.lock();
        f.debug_struct("Answers")
            .field("encodings", &known.encodings.len())
            .field("counts", &known.counts.len())
            .finish()
    }
}

fn pending() -> TokenError {
    TokenError::new(PENDING, "waiting for the alias's tokenizer calls")
}

impl Answers {
    pub(super) fn is_host(&self) -> bool {
        self.by_texts
    }

    /// Keep the aligned starts used by the same rendered trim across pending fits.
    pub(super) fn tail_alignment(
        &self,
        message: usize,
        anchor: usize,
        source: impl FnOnce() -> super::cache::Key,
        build: impl FnOnce() -> Result<TailTokenStarts, TokenError>,
    ) -> Result<Arc<TailTokenStarts>, TokenError> {
        if let Some(identity) = self.host_tokenizer_cache_identity {
            let key = super::cache::key(
                "host-tail-alignment-v1",
                identity,
                &[&source(), &anchor.to_le_bytes()],
            );
            if let Some(found) = super::cache::cut(&key) {
                return Ok(found);
            }
            let aligned = Arc::new(build()?);
            super::cache::store_cut(&key, Arc::clone(&aligned), aligned.allocated_bytes());
            return Ok(aligned);
        }
        let key = {
            let known = self.lock();
            let key = known.rendering_scope.map(|scope| (scope, message, anchor));
            if let Some(found) = key.and_then(|key| known.tail_alignments.get(&key)) {
                return Ok(Arc::clone(found));
            }
            key
        };
        let aligned = Arc::new(build()?);
        if let Some(key) = key {
            self.lock()
                .tail_alignments
                .insert(key, Arc::clone(&aligned));
        }
        Ok(aligned)
    }

    /// A rendered fit's search can use the tokenizer's overflow value to select
    /// its next candidate. Keep that reply at the cap that produced it.
    pub(super) fn rendered_fit(
        &self,
        pieces: Option<&[Piece]>,
        cap: usize,
        render: impl FnOnce() -> Result<String, TokenError>,
        input: impl FnOnce() -> Option<TextBytes>,
    ) -> Result<usize, TokenError> {
        let cap = cap.min(usize::try_from(i64::MAX).unwrap_or(usize::MAX));
        let limit = self.width.map(|width| cap.saturating_mul(width));
        let mut known = self.lock();
        let index = if let Some(index) = known.rendered_index(pieces) {
            if limit.is_some_and(|limit| past_limit(&known.texts[index].text, limit)) {
                return Ok(cap + 1);
            }
            index
        } else {
            drop(known);
            let text = render()?;
            if limit.is_some_and(|limit| past_limit(&text, limit)) {
                return Ok(cap + 1);
            }
            let text = match input() {
                Some(input) => TextBytes::with_prefix(text, input),
                None => text.into(),
            };
            known = self.lock();
            let Some(index) = known.keep_rendering(pieces, text) else {
                return Ok(0);
            };
            index
        };
        if let Some(tokenizer) = &self.pinned {
            let text = known.texts[index].text.clone();
            drop(known);
            return tokenizer.block_counts(&[&text]).map(|counts| counts[0]);
        }
        Self::single_fit(&mut known, index, cap, true)
    }

    pub(super) fn rendered_input(
        &self,
        pieces: Option<&[Piece]>,
        render: impl FnOnce() -> Result<String, TokenError>,
    ) -> Result<Option<(usize, usize)>, TokenError> {
        let known = self.lock();
        if let Some(index) = known.rendered_index(pieces) {
            return Ok(Some((index, known.texts[index].text.len())));
        }
        drop(known);
        let text = render()?;
        let length = text.len();
        let index = self.lock().keep_rendering(pieces, text.into());
        Ok(index.map(|index| (index, length)))
    }

    pub(super) fn rendered_fits(
        &self,
        texts: Vec<usize>,
        cap: usize,
    ) -> Result<Vec<usize>, TokenError> {
        let mut known = self.lock();
        if let Some(tokenizer) = &self.pinned {
            let texts: Vec<_> = texts
                .iter()
                .map(|&index| known.texts[index].text.clone())
                .collect();
            drop(known);
            return tokenizer.block_counts(&texts.iter().map(|text| &**text).collect::<Vec<_>>());
        }
        if let [index] = texts.as_slice() {
            return Self::single_fit(&mut known, *index, cap, false)
                .map(|count| vec![count.min(cap.saturating_add(1))]);
        }
        let key = FitKey { cap, texts };
        if let Some(counts) = known.fits.get(&key) {
            return Ok(counts.clone());
        }
        Self::need_fit(&mut known, key)
    }

    fn single_fit(
        known: &mut Known,
        index: usize,
        cap: usize,
        exact: bool,
    ) -> Result<usize, TokenError> {
        let answers = &known.texts[index];
        if exact
            && let TextCount::Exact(count) = answers.count
            && count <= cap
        {
            return Ok(count);
        }
        if let Some((_, count)) = answers.fits.iter().find(|&&(at, _)| at == cap) {
            return Ok(*count);
        }
        Self::need_fit(
            known,
            FitKey {
                cap,
                texts: vec![index],
            },
        )
    }

    fn need_fit<T>(known: &mut Known, key: FitKey) -> Result<T, TokenError> {
        if !known.needs.fits.iter().any(|need| need.key == key) {
            let texts = key
                .texts
                .iter()
                .map(|&index| known.texts[index].text.clone())
                .collect();
            known.needs.fits.push(FitNeed { key, texts });
        }
        Err(pending())
    }

    pub(crate) fn with_byte_bound(mut self, enabled: bool) -> Self {
        self.byte_bound_enabled = enabled;
        self
    }

    pub(crate) fn byte_bound_enabled(&self) -> bool {
        self.byte_bound_enabled
    }

    pub(crate) fn byte_bound(&self) -> Result<bool, TokenError> {
        let mut known = self.lock();
        if let Some(bounded) = known.byte_bound {
            return Ok(bounded);
        }
        known.needs.byte_bound = true;
        Err(pending())
    }

    pub(crate) fn answer_byte_bound(&self, bounded: bool) {
        self.lock().byte_bound = Some(bounded);
    }

    pub(crate) fn answer_fit(&self, fit: FitNeed, counts: Vec<usize>) {
        let mut known = self.lock();
        if let ([index], [count]) = (fit.key.texts.as_slice(), counts.as_slice()) {
            let answers = &mut known.texts[*index];
            if *count <= fit.key.cap {
                answers.count = TextCount::Exact(*count);
            }
            if let Some((_, kept)) = answers.fits.iter_mut().find(|(cap, _)| *cap == fit.key.cap) {
                *kept = *count;
            } else {
                answers.fits.push((fit.key.cap, *count));
            }
        } else {
            let overflow = fit.key.cap.saturating_add(1);
            known.fits.insert(
                fit.key,
                counts
                    .into_iter()
                    .map(|count| count.min(overflow))
                    .collect(),
            );
        }
    }

    pub(crate) fn enter_piece_scope(
        self: &Arc<Answers>,
        scope: Option<&RenderedScope>,
    ) -> PieceScope {
        let mut known = self.lock();
        known.piece_requests.clear();
        known.rendering_scope = scope.map(|scope| {
            if let Some(&scope) = known.rendered_scopes.get(scope) {
                return scope;
            }
            let index = known.rendered_pieces.len();
            known.rendered_scopes.insert(scope.clone(), index);
            known.rendered_pieces.push(HashMap::new());
            index
        });
        known.piece_scope_active = true;
        drop(known);
        PieceScope(Arc::clone(self))
    }

    pub(crate) fn count_built_messages(
        &self,
        messages: &[Value],
        tools: &[Value],
    ) -> Result<usize, TokenError> {
        self.request_count(messages, tools, &[], None, true)
    }

    fn request_count(
        &self,
        messages: &[Value],
        tools: &[Value],
        pieces: &[super::split::Piece],
        scope: Option<(&super::split::RequestForm, &[super::split::Piece])>,
        built: bool,
    ) -> Result<usize, TokenError> {
        let mut known = self.lock();
        if known.piece_scope_active
            && let Some((form, cache_pieces)) = scope
            && !cache_pieces.is_empty()
            && let Some(&count) = known
                .piece_requests
                .get(form)
                .and_then(|by_piece| by_piece.get(cache_pieces))
        {
            return Ok(count);
        }
        let key = request_key(built, messages, tools);
        if let Some(&count) = known.requests.get(key.as_str()) {
            if known.piece_scope_active
                && let Some((form, cache_pieces)) = scope
                && !cache_pieces.is_empty()
            {
                known
                    .piece_requests
                    .entry(form.clone())
                    .or_default()
                    .insert(cache_pieces.into(), count);
            }
            return Ok(count);
        }
        let key = Arc::from(key);
        if known.list(REQUEST, &key) {
            known.needs.requests.push(RequestNeed {
                key,
                messages: messages.to_vec(),
                pieces: pieces.to_vec(),
                cache_pieces: scope
                    .filter(|(_, cache_pieces)| !cache_pieces.is_empty())
                    .map(|(form, cache_pieces)| (form.clone(), cache_pieces.to_vec())),
                built_tools: built.then(|| tools.to_vec()),
            });
        }
        Err(pending())
    }

    /// Answers whose request counts are the sums of their texts' counts, as the host's
    /// tokenizer counts a request (S-E-38).
    #[must_use]
    pub fn by_texts() -> Answers {
        Self::by_texts_with_width(None)
    }

    pub(crate) fn by_texts_with_width(width: Option<usize>) -> Answers {
        Answers {
            by_texts: true,
            width,
            ..Answers::default()
        }
    }

    pub(crate) fn with_shared_split(mut self, identity: Option<[u8; 32]>) -> Self {
        self.shared_split_identity = identity;
        self
    }

    pub(crate) fn with_host_tokenizer_cache_identity(
        mut self,
        identity: Option<super::cache::Key>,
    ) -> Self {
        self.host_tokenizer_cache_identity = identity;
        self
    }

    pub(super) fn host_tokenizer_cache_identity(&self) -> Option<super::cache::Key> {
        self.host_tokenizer_cache_identity
    }

    pub(crate) fn with_pinned(mut self, tokenizer: Option<Arc<LocalTokenizer>>) -> Self {
        self.pinned = tokenizer;
        self
    }

    pub(super) fn candidate_seams(&self) -> Option<&Arc<CandidateSeams>> {
        self.pinned.as_ref()?.pinned_seams.as_ref()
    }

    pub(super) fn pinned_identity(&self) -> Option<[u8; 32]> {
        self.pinned.as_deref().map(LocalTokenizer::identity)
    }

    pub(super) fn pinned_tokenizer(&self) -> Option<&LocalTokenizer> {
        self.pinned.as_deref()
    }

    pub(super) fn uncapped_tokenizer(&self) -> Option<&LocalTokenizer> {
        self.pinned_tokenizer().filter(|_| self.width.is_none())
    }

    pub(crate) fn sharing_host_width(mut self, width: Option<usize>) -> Self {
        self.shared_width = width;
        self
    }

    fn lock(&self) -> MutexGuard<'_, Known> {
        self.known.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The encoding of `text`, or [`PENDING`] with the text recorded as needed.
    ///
    /// # Errors
    ///
    /// [`PENDING`] while no call answered it.
    pub fn encoding(&self, text: &str) -> Result<Arc<Encoding>, TokenError> {
        self.encoding_source(text, || TextBytes::from(text))
    }

    pub(super) fn encoding_source(
        &self,
        text: &str,
        own: impl FnOnce() -> TextBytes,
    ) -> Result<Arc<Encoding>, TokenError> {
        self.read_encoding(text, own, |answer| Arc::clone(&answer.data))
    }

    fn read_encoding<T>(
        &self,
        text: &str,
        own: impl FnOnce() -> TextBytes,
        read: impl FnOnce(&Arc<EncodingAnswer>) -> T,
    ) -> Result<T, TokenError> {
        let mut known = self.lock();
        if let Some(tokenizer) = &self.pinned {
            if let Some(found) = known
                .encodings
                .get(text)
                .and_then(|input| input.encoding.as_ref())
            {
                return Ok(read(found));
            }
            drop(known);
            let encoding = tokenizer.encode_cached(text)?;
            return Ok(read(
                self.lock()
                    .encodings
                    .entry(own())
                    .or_default()
                    .encoding
                    .get_or_insert_with(|| {
                        Arc::new(EncodingAnswer {
                            data: encoding,
                            boundaries: Default::default(),
                        })
                    }),
            ));
        }
        let shared = if let Some((shared, input)) = known.encodings.get_key_value(text) {
            if let Some(found) = &input.encoding {
                return Ok(read(found));
            }
            shared.clone()
        } else {
            let shared = own();
            known
                .encodings
                .insert(shared.clone(), EncodedInput::default());
            shared
        };
        if known.listed_encodings[ENCODE].insert(shared.clone()) {
            known
                .needs
                .encoding_inputs
                .push(EncodeInput::Offsets(shared));
        }
        Err(pending())
    }

    pub(super) fn ids_source(
        &self,
        text: &str,
        own: impl FnOnce() -> TextBytes,
        digest: impl FnOnce() -> cache::Key,
    ) -> Result<TokenIds, TokenError> {
        let mut known = self.lock();
        let shared = if let Some((shared, input)) = known.encodings.get_key_value(text) {
            if let Some(ids) = &input.ids {
                return Ok(TokenIds::Ids(Arc::clone(ids)));
            }
            if let Some(found) = &input.encoding {
                return Ok(TokenIds::Full(Arc::clone(&found.data)));
            }
            shared.clone()
        } else {
            let shared = own();
            known
                .encodings
                .insert(shared.clone(), EncodedInput::default());
            shared
        };
        if let Some(tokenizer) = &self.pinned {
            drop(known);
            let ids = cache::token_ids(tokenizer.identity(), &digest(), || {
                tokenizer.pinned_ids(text)
            })?;
            self.share_token_ids(shared, TokenIds::Ids(Arc::clone(&ids)));
            return Ok(TokenIds::Ids(ids));
        }
        if known.listed_encodings[IDS].insert(shared.clone()) {
            known.needs.encoding_inputs.push(EncodeInput::Ids(shared));
        } else {
            let needs = &mut known.needs;
            needs.ids_count_only.retain(
                |&at| !matches!(&needs.encoding_inputs[at], EncodeInput::Ids(text) if text == &shared),
            );
        }
        Err(pending())
    }

    pub(super) fn id_count_source(
        &self,
        text: &str,
        own: impl FnOnce() -> TextBytes,
    ) -> Result<usize, TokenError> {
        let mut known = self.lock();
        let known_input = known.encodings.get_key_value(text);
        if let Some((_, input)) = known_input
            && let Some(count) = input
                .ids
                .as_ref()
                .map(|ids| ids.len())
                .or_else(|| input.encoding.as_ref().map(|found| found.data.ids.len()))
                .or(input.id_count)
        {
            return Ok(count);
        }
        if let Some(tokenizer) = &self.pinned {
            drop(known);
            return tokenizer.special_count(text);
        }
        let shared = if let Some((shared, _)) = known_input {
            shared.clone()
        } else {
            let shared = own();
            known
                .encodings
                .insert(shared.clone(), EncodedInput::default());
            shared
        };
        if !known.listed_encodings[ENCODE].contains(&shared)
            && known.listed_encodings[IDS].insert(shared.clone())
        {
            let index = known.needs.encoding_inputs.len();
            known.needs.ids_count_only.insert(index);
            known.needs.encoding_inputs.push(EncodeInput::Ids(shared));
        }
        Err(pending())
    }

    pub(crate) fn share_id_count(&self, text: TextBytes, count: usize) {
        self.lock().encodings.entry(text).or_default().id_count = Some(count);
    }

    pub(crate) fn share_token_ids(&self, text: TextBytes, ids: TokenIds) {
        match ids {
            TokenIds::Full(encoding) => self.share_encoding(text, encoding),
            TokenIds::Ids(ids) => {
                self.lock().encodings.entry(text).or_default().ids = Some(ids);
            }
        }
    }

    /// The text counts of `texts`, or [`PENDING`] with every one no call answered recorded as
    /// needed.
    ///
    /// # Errors
    ///
    /// [`PENDING`] while a text has no answered count.
    pub fn counts(&self, texts: &[&str]) -> Result<Vec<usize>, TokenError> {
        if let Some(tokenizer) = &self.pinned {
            return tokenizer.block_counts(texts);
        }
        let mut known = self.lock();
        let mut found = Vec::with_capacity(texts.len());
        let mut missing = false;
        for text in texts {
            if let Some(&index) = known.counts.get(*text)
                && let TextCount::Exact(count) = known.texts[index].count
            {
                found.push(count);
                continue;
            }
            missing = true;
            let shared = known.count_input(text);
            if known.list(COUNT, &shared) {
                known.needs.counts.push(shared);
            }
        }
        if missing { Err(pending()) } else { Ok(found) }
    }

    /// Counts the host's text blocks exactly through `cap`. Keep the texts of each request
    /// together so a host can count several independent fits concurrently.
    pub(super) fn counts_up_to(
        &self,
        texts: &[&str],
        cap: usize,
    ) -> Result<Vec<usize>, TokenError> {
        self.capped_counts(texts, cap, self.width)
    }

    fn capped_counts(
        &self,
        texts: &[&str],
        cap: usize,
        width: Option<usize>,
    ) -> Result<Vec<usize>, TokenError> {
        if !self.by_texts || !host_cap(cap) {
            return self.counts(texts);
        }
        let limit = width.map(|width| cap.saturating_mul(width));
        if let Some(tokenizer) = &self.pinned {
            let within = |text| !limit.is_some_and(|limit| past_limit(text, limit));
            let fitting: Vec<_> = texts.iter().copied().filter(|&text| within(text)).collect();
            let mut counts = tokenizer.block_counts_up_to(&fitting, cap)?.into_iter();
            return Ok(texts
                .iter()
                .map(|&text| {
                    if within(text) {
                        counts.next().expect("one count per text")
                    } else {
                        cap + 1
                    }
                })
                .collect());
        }
        let mut known = self.lock();
        let mut found = Vec::with_capacity(texts.len());
        let mut missing = Vec::new();
        for &text in texts {
            if let Some(count) = known
                .counts
                .get(text)
                .and_then(|&index| known.texts[index].count.up_to(cap))
            {
                found.push(count);
            } else if limit.is_some_and(|limit| past_limit(text, limit)) {
                found.push(cap + 1);
            } else {
                missing.push(text);
            }
        }
        if missing.is_empty() {
            return Ok(found);
        }
        // Each occurrence contributes its count on the retry. Send a repeated text only
        // once per batch, in first-use order.
        if missing.len() > 1 {
            let mut seen = HashSet::with_capacity(missing.len());
            missing.retain(|&text| seen.insert(text));
        }
        if !known.needs.capped.iter().any(|(existing, asked)| {
            *existing == cap && asked.iter().map(AsRef::as_ref).eq(missing.iter().copied())
        }) {
            let inputs = missing
                .into_iter()
                .map(|text| known.count_input(text))
                .collect();
            known.needs.capped.push((cap, inputs));
        }
        Err(pending())
    }

    pub(super) fn source_width(&self) -> Option<usize> {
        self.width
    }

    /// Records one capped text reply. Overflow remains a lower bound and cannot answer
    /// a later exact count.
    pub fn answer_capped(&self, text: Arc<str>, count: usize, cap: usize) {
        if count <= cap {
            self.answer_count(text, count);
            return;
        }
        let lower_bound = cap + 1;
        let mut known = self.lock();
        let index = known.intern(text);
        let count = &mut known.texts[index].count;
        match count {
            TextCount::Pending => *count = TextCount::AtLeast(lower_bound),
            TextCount::AtLeast(previous) => *previous = (*previous).max(lower_bound),
            TextCount::Exact(_) => {}
        }
    }

    /// The texts reads needed since the last call, which the evaluator asks for.
    pub fn take_needs(&self) -> Needs {
        let mut needs = self.take_reads();
        needs.encodes = std::mem::take(&mut needs.encoding_inputs)
            .into_iter()
            .map(|input| match input {
                EncodeInput::Offsets(text) => EncodeNeed::Offsets(Arc::clone(text.as_arc())),
                EncodeInput::Ids(text) => EncodeNeed::Ids(Arc::clone(text.as_arc())),
            })
            .collect();
        needs
    }

    pub(crate) fn take_reads(&self) -> Needs {
        let mut known = self.lock();
        known.listed.iter_mut().for_each(HashSet::clear);
        known.listed_encodings.iter_mut().for_each(HashSet::clear);
        std::mem::take(&mut known.needs)
    }

    /// Records the answered encoding of `text`.
    pub fn answer_encoding(&self, text: Arc<str>, encoding: Encoding) {
        self.share_encoding(text.into(), Arc::new(encoding));
    }

    pub(crate) fn share_encoding(&self, text: TextBytes, encoding: Arc<Encoding>) {
        self.lock().encodings.entry(text).or_default().encoding = Some(Arc::new(EncodingAnswer {
            data: encoding,
            boundaries: Default::default(),
        }));
    }

    /// The exact cut coordinates belong to the encoding and survive a suspended fit probe.
    pub(super) fn encoding_boundaries(
        &self,
        text: &str,
        after_space: bool,
        build: impl FnOnce(&Encoding) -> Arc<Boundaries>,
    ) -> Result<(Arc<Encoding>, Arc<Boundaries>), TokenError> {
        let answer = self.read_encoding(text, || TextBytes::from(text), Arc::clone)?;
        let boundaries =
            answer.boundaries[usize::from(after_space)].get_or_init(|| build(&answer.data));
        Ok((Arc::clone(&answer.data), Arc::clone(boundaries)))
    }

    /// Records the answered text count of `text`.
    pub fn answer_count(&self, text: Arc<str>, count: usize) {
        let mut known = self.lock();
        let index = known.intern(text);
        known.texts[index].count = TextCount::Exact(count);
    }

    /// Records the answered count of the request `key` names.
    pub fn answer_request(&self, key: Arc<str>, count: usize) {
        self.lock().requests.insert(key, count);
    }

    pub(crate) fn answer_request_scoped(
        &self,
        key: Arc<str>,
        cache_pieces: Option<(super::split::RequestForm, Vec<super::split::Piece>)>,
        count: usize,
    ) {
        let mut known = self.lock();
        if known.piece_scope_active
            && let Some((form, pieces)) = cache_pieces
            && !pieces.is_empty()
        {
            known
                .piece_requests
                .entry(form)
                .or_default()
                .insert(pieces.into_boxed_slice(), count);
        }
        known.requests.insert(key, count);
    }
}

/// Encodes a request count key preserving exact JSON types (`true` vs `1`) and wire map key
/// order, falling back to a typed structural encoding for non-JSON `MiniJinja` values.
fn request_key(built: bool, messages: &[Value], tools: &[Value]) -> String {
    let dumps = Dumps::python(false);
    let encode = |values: &[Value]| {
        let seq = Value::from(values.to_vec());
        dumps.dumps(&seq).unwrap_or_else(|_| {
            let mut out = String::new();
            write_typed_key(&seq, &mut out);
            out
        })
    };
    format!("{built}\u{0}{}\u{0}{}", encode(messages), encode(tools))
}

fn write_typed_key(value: &Value, out: &mut String) {
    use std::fmt::Write as _;
    match value.kind() {
        ValueKind::Undefined => out.push('u'),
        ValueKind::None => out.push('n'),
        ValueKind::Bool => out.push(if value.is_true() { 'T' } else { 'F' }),
        ValueKind::Number => {
            let _ = write!(out, "N{value};");
        }
        ValueKind::String => {
            let text = value.as_str().unwrap_or_default();
            let _ = write!(out, "S{}:{text};", text.len());
        }
        ValueKind::Seq => {
            out.push('[');
            for item in value.try_iter().into_iter().flatten() {
                write_typed_key(&item, out);
                out.push(',');
            }
            out.push(']');
        }
        ValueKind::Map => {
            out.push('{');
            for key in value.try_iter().into_iter().flatten() {
                write_typed_key(&key, out);
                out.push('=');
                let item = value.get_item(&key).unwrap_or(Value::UNDEFINED);
                write_typed_key(&item, out);
                out.push(',');
            }
            out.push('}');
        }
        _ => {
            let rendered = format!("{value:?}");
            let _ = write!(out, "O{}:{rendered};", rendered.len());
        }
    }
}

/// The texts the host's tokenizer counts for a request, as Quarry's
/// `_tokenizer_texts` lists them: each message's text parts as written, then its other fields
/// (role, tool calls, a tool result's call id) as `json.dumps` writes them, and the tools'
/// JSON. A text is counted as the model reads it, not escaped inside a JSON string.
///
/// # Errors
///
/// `invalid_input` for a message holding a part that is not text.
pub fn request_texts(messages: &[Value], tools: &[Value]) -> Result<Vec<String>, TokenError> {
    Ok(bounded_request_texts(messages, tools, None, None)?.0)
}

// Leave room for the overflow marker and reserve the explicit text-count cap.
fn host_cap(cap: usize) -> bool {
    cap < usize::try_from(i64::MAX).unwrap_or(usize::MAX)
        && i64::try_from(cap) != Ok(HOST_TEXT_COUNT_CAP)
}

fn past_limit(text: &str, limit: usize) -> bool {
    text.len() > limit && text.chars().take(limit.saturating_add(1)).count() > limit
}

/// JSON quoting and escaping cannot shorten the raw string values. A cheap lower bound
/// on their combined length can rule out a large field before serializing any of it.
fn strings_fit(value: &Value, room: &mut usize, depth: usize) -> bool {
    if let Some(text) = value.as_str() {
        if past_limit(text, *room) {
            return false;
        }
        *room -= text.chars().count();
        return true;
    }
    if depth == 0 {
        return true;
    }
    match value.kind() {
        ValueKind::Map => value.try_iter().map_or(true, |mut keys| {
            keys.all(|key| {
                strings_fit(&key, room, depth - 1)
                    && value
                        .get_item(&key)
                        .map_or(true, |item| strings_fit(&item, room, depth - 1))
            })
        }),
        ValueKind::Seq => value.try_iter().map_or(true, |mut items| {
            items.all(|item| strings_fit(&item, room, depth - 1))
        }),
        _ => true,
    }
}

fn bounded_request_texts(
    messages: &[Value],
    tools: &[Value],
    source_limit: Option<usize>,
    shared_limit: Option<usize>,
) -> Result<(Vec<String>, usize), TokenError> {
    let dumps = Dumps::python(false);
    let mut texts = Vec::new();
    let mut oversized = 0;
    let mut record = |value: &Value, json: bool, proved: bool| -> Result<(), TokenError> {
        if proved
            || source_limit.is_some_and(|mut limit| {
                if json {
                    !strings_fit(value, &mut limit, 8)
                } else {
                    value.as_str().is_some_and(|text| past_limit(text, limit))
                }
            })
        {
            oversized += 1;
            return Ok(());
        }
        let text = if json {
            dumps
                .dumps(value)
                .map_err(|error| TokenError::invalid_input(error.to_string()))?
        } else if value.is_undefined() || value.is_none() {
            String::new()
        } else {
            value.to_string()
        };
        texts.push(text);
        Ok(())
    };
    for (index, message) in messages.iter().enumerate() {
        let content = message.get_attr("content").unwrap_or(Value::UNDEFINED);
        let mut has_text = false;
        if content.as_str().is_some() {
            record(&content, false, false)?;
            has_text = true;
        } else if content.kind() == ValueKind::Seq {
            for part in content.try_iter().into_iter().flatten() {
                let is_text = part.kind() == ValueKind::Map
                    && part.get_attr("type").ok().as_ref().and_then(Value::as_str) == Some("text");
                if !is_text {
                    return Err(TokenError::invalid_input(format!(
                        "{} message at index {index} holds a part that is not text, which \
                         cannot be counted",
                        "Model request"
                    )));
                }
                record(
                    &part.get_attr("text").unwrap_or(Value::UNDEFINED),
                    false,
                    false,
                )?;
                has_text = true;
            }
        }
        let fields: Vec<(Value, Value)> = message
            .try_iter()
            .into_iter()
            .flatten()
            .filter(|key| key.as_str() != Some("content"))
            .map(|key| {
                let value = message.get_item(&key).unwrap_or(Value::UNDEFINED);
                (key, value)
            })
            .collect();
        let metadata = Value::from_pairs(fields);
        let proved =
            has_text && shared_limit.is_some_and(|limit| metadata_overflows(&metadata, limit));
        record(&metadata, true, proved)?;
    }
    if !tools.is_empty() {
        record(&Value::from(tools.to_vec()), true, false)?;
    }
    Ok((texts, oversized))
}

fn metadata_overflows(metadata: &Value, mut limit: usize) -> bool {
    metadata
        .get_attr("tool_calls")
        .is_ok_and(|calls| calls.is_true())
        && !strings_fit(metadata, &mut limit, 8)
}

impl RemoteCounter for Answers {
    fn shared_split_identity(&self) -> Option<&[u8; 32]> {
        self.shared_split_identity.as_ref()
    }

    fn considered_wire_block(&self, key: crate::services::call::CallKey) -> bool {
        self.lock().wire_blocks.considered(key)
    }

    fn prefetch_wire_blocks(
        &self,
        keys: Vec<crate::services::call::CallKey>,
        plan: Option<crate::services::call::CallKey>,
    ) -> Result<Option<Arc<crate::services::shared::Frame>>, TokenError> {
        let application = cache::active_shared().is_some_and(|tier| tier.application_callbacks());
        if application {
            return plan.map_or(Ok(None), |key| {
                Ok(wire_cache::Blocks::read(vec![key])?.remove(&key).flatten())
            });
        }
        let mut missing: Vec<_> = plan.into_iter().collect();
        missing.extend(self.lock().wire_blocks.missing(&keys));
        let mut prefetched = wire_cache::Blocks::read(missing)?;
        let frame = plan.and_then(|key| prefetched.remove(&key).flatten());
        self.lock().wire_blocks.remember(keys, prefetched);
        Ok(frame)
    }

    fn take_wire_frame(
        &self,
        key: crate::services::call::CallKey,
    ) -> Option<Arc<crate::services::shared::Frame>> {
        self.lock().wire_blocks.take_frame(key)
    }

    fn wire_block(
        &self,
        key: crate::services::call::CallKey,
        messages: &[Value],
        cap: usize,
    ) -> Result<(), TokenError> {
        if self.lock().wire_blocks.used(key) {
            return Ok(());
        }
        let need = wire_cache::Need::new(key, cap, messages)?;
        if cache::active_shared().is_some_and(|tier| tier.application_callbacks())
            && !self.considered_wire_block(key)
        {
            let missing = self.lock().wire_blocks.missing(&[key]);
            let prefetched = wire_cache::Blocks::read(missing)?;
            self.lock().wire_blocks.remember(vec![key], prefetched);
        }
        let mut known = self.lock();
        if let Some(counts) = known.wire_blocks.get(&need) {
            known.wire_blocks.accept(key);
            drop(known);
            for (text, count) in need.texts.into_iter().zip(counts.iter().copied()) {
                self.answer_capped(text, count, cap);
            }
            return Ok(());
        }
        drop(known);
        let texts: Vec<_> = need.texts.iter().map(AsRef::as_ref).collect();
        // Width proofs belong to the alias. Fill shared frames only with host answers.
        let mut counts = self.capped_counts(&texts, cap, None)?;
        for count in &mut counts {
            *count = (*count).min(cap.saturating_add(1));
        }
        self.lock().wire_blocks.accept(key);
        wire_cache::Blocks::put(&need, counts)
    }

    fn counts_texts(&self) -> bool {
        self.by_texts
    }

    fn selected_fit(&self, messages: &[Value], cap: usize) -> Result<usize, TokenError> {
        if !host_cap(cap) {
            let texts = request_texts(messages, &[])?;
            return Ok(self
                .counts(&texts.iter().map(String::as_str).collect::<Vec<_>>())?
                .into_iter()
                .fold(0usize, usize::saturating_add));
        }
        let limit = self.width.map(|width| cap.saturating_mul(width));
        let shared = self.shared_width.map(|width| cap.saturating_mul(width));
        let (texts, oversized) = bounded_request_texts(messages, &[], limit, shared)?;
        if oversized > 0 {
            return Ok(cap + 1);
        }
        let texts = {
            let mut known = self.lock();
            texts
                .into_iter()
                .map(|text| known.intern(Arc::from(text)))
                .collect()
        };
        Ok(self
            .rendered_fits(texts, cap)?
            .into_iter()
            .fold(0usize, usize::saturating_add))
    }

    fn metadata_width_proves_overflow(&self, metadata: &Value, cap: usize) -> bool {
        self.shared_width
            .is_some_and(|width| metadata_overflows(metadata, cap.saturating_mul(width)))
    }

    fn count_up_to(&self, request: &RemoteCountRequest, cap: usize) -> Result<usize, TokenError> {
        if self.by_texts && host_cap(cap) {
            let limit = self.width.map(|width| cap.saturating_mul(width));
            let shared = self.shared_width.map(|width| cap.saturating_mul(width));
            let (texts, oversized) =
                bounded_request_texts(&request.messages, &request.tools, limit, shared)?;
            let texts: Vec<_> = texts.iter().map(String::as_str).collect();
            return Ok(self
                .counts_up_to(&texts, cap)?
                .into_iter()
                .fold(oversized.saturating_mul(cap + 1), usize::saturating_add));
        }
        self.count(request)
    }

    /// The answered count of `request`, or [`PENDING`] with what it needs recorded: its texts'
    /// counts, when requests are counted by their texts, else its own count.
    fn count(&self, request: &RemoteCountRequest) -> Result<usize, TokenError> {
        if self.by_texts {
            let texts = request_texts(&request.messages, &request.tools)?;
            let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
            return self
                .counts(&texts)?
                .into_iter()
                .try_fold(0usize, usize::checked_add)
                .ok_or_else(|| {
                    TokenError::new(
                        "invalid_output",
                        "returned token counts whose sum is past the integer range",
                    )
                });
        }
        if !request.tools.is_empty() {
            return Err(TokenError::new(
                "unsupported",
                "a request count with tools by a call of the alias",
            ));
        }
        self.request_count(
            &request.messages,
            &request.tools,
            &request.pieces,
            None,
            false,
        )
    }

    fn count_up_to_scoped(
        &self,
        request: &RemoteCountRequest,
        scope: Option<(&super::split::RequestForm, &[super::split::Piece])>,
        cap: usize,
    ) -> Result<usize, TokenError> {
        if self.by_texts {
            return self.count_up_to(request, cap);
        }
        if !request.tools.is_empty() {
            return Err(TokenError::new(
                "unsupported",
                "a request count with tools by a call of the alias",
            ));
        }
        self.request_count(
            &request.messages,
            &request.tools,
            &request.pieces,
            scope,
            false,
        )
    }

    fn known_pieces(
        &self,
        form: &super::split::RequestForm,
        pieces: &[super::split::Piece],
    ) -> Option<usize> {
        if self.by_texts || pieces.is_empty() {
            return None;
        }
        let known = self.lock();
        if !known.piece_scope_active {
            return None;
        }
        known
            .piece_requests
            .get(form)
            .and_then(|by_piece| by_piece.get(pieces))
            .copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_read_lists_each_text_it_lacks_once_and_reads_it_once_answered() {
        let answers = Answers::default();
        assert_eq!(answers.counts(&["a", "b", "a"]).unwrap_err().code, PENDING);
        assert_eq!(answers.encoding("c").unwrap_err().code, PENDING);
        assert_eq!(answers.encoding("c").unwrap_err().code, PENDING);
        let needs = answers.take_needs();
        assert_eq!(needs.counts, [Arc::from("a"), Arc::from("b")]);
        assert_eq!(needs.encodes, [EncodeNeed::Offsets(Arc::from("c"))]);
        assert!(answers.take_needs().is_empty());
        answers.answer_count(Arc::from("a"), 1);
        answers.answer_count(Arc::from("b"), 2);
        let encoding = Encoding {
            ids: vec![7],
            offsets: vec![(0, 1)],
        };
        answers.answer_encoding(Arc::from("c"), encoding.clone());
        assert_eq!(answers.counts(&["b", "a"]).unwrap(), [2, 1]);
        assert_eq!(*answers.encoding("c").unwrap(), encoding);
    }

    #[test]
    fn a_request_counted_by_texts_counts_each_text_and_the_fields_as_json() {
        let message = Value::from_pairs([
            ("role", Value::from("user")),
            ("content", Value::from("hé")),
        ]);
        let texts = request_texts(&[message], &[]).unwrap();
        assert_eq!(texts, ["hé", r#"{"role": "user"}"#]);
    }

    #[test]
    fn request_keys_distinguish_json_types_and_map_order() {
        let answers = Answers::default();
        let bool_msg = Value::from_pairs([
            ("role", Value::from("user")),
            ("content", Value::from("x")),
            ("marker", Value::from(true)),
        ]);
        let int_msg = Value::from_pairs([
            ("role", Value::from("user")),
            ("content", Value::from("x")),
            ("marker", Value::from(1i64)),
        ]);
        assert_eq!(
            answers
                .count_built_messages(std::slice::from_ref(&bool_msg), &[])
                .unwrap_err()
                .code,
            PENDING
        );
        let needs = answers.take_needs();
        assert_eq!(needs.requests.len(), 1);
        answers.answer_request(Arc::clone(&needs.requests[0].key), 9);
        assert_eq!(answers.count_built_messages(&[bool_msg], &[]).unwrap(), 9);
        // `"marker": 1` must not collide with `"marker": true`.
        assert_eq!(
            answers
                .count_built_messages(std::slice::from_ref(&int_msg), &[])
                .unwrap_err()
                .code,
            PENDING
        );
        let needs = answers.take_needs();
        assert_eq!(needs.requests.len(), 1);
        answers.answer_request(Arc::clone(&needs.requests[0].key), 11);
        assert_eq!(answers.count_built_messages(&[int_msg], &[]).unwrap(), 11);

        // Wire map key order must also stay distinct.
        let ab = Value::from_pairs([("a", Value::from(1i64)), ("b", Value::from(2i64))]);
        let ba = Value::from_pairs([("b", Value::from(2i64)), ("a", Value::from(1i64))]);
        assert_eq!(
            answers
                .count_built_messages(std::slice::from_ref(&ab), &[])
                .unwrap_err()
                .code,
            PENDING
        );
        let needs = answers.take_needs();
        answers.answer_request(Arc::clone(&needs.requests[0].key), 4);
        assert_eq!(
            answers
                .count_built_messages(std::slice::from_ref(&ba), &[])
                .unwrap_err()
                .code,
            PENDING
        );
    }
}
