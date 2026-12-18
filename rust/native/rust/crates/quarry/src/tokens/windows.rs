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

//! Window cuts (S-E-55 to S-E-60): one feature, a cut defined by its anchor, coverage,
//! coverage start and reserved special tokens. Without a cutter, windows start every
//! `size - overlap` units from 0; the two end-anchored cuts cover the last message and the last
//! turn, encoding a long rendering from a pre-truncation start (S-E-58, S-E-59; PM-109).
//! A build names them as `windows.cutter` presets
//! ([`crate::extension::Extension::cutters`]).

use crate::extension::{Cutter, Suffix};
use std::cell::Cell;
use std::sync::{Arc, OnceLock};

use super::answered::{Answers, TokenIds};
use super::tokenizer::{Encoding, LocalTokenizer};
use super::{PointIndex, TokenError, cache};
use crate::eval::value::TextBytes;
use crate::foundation::key_hash::KeyHasher;
use crate::foundation::key_hash::text_digest;
use crate::template::pyjson::{escaped_prefix, write_str_body};

#[cfg(kani)]
mod kani_proofs;
mod role_prefix;
use role_prefix::Prefixes;
pub(crate) use role_prefix::RolePrefixInput;

/// Unit ranges `[start, end)`.
pub type Ranges = Vec<(usize, usize)>;
pub(crate) type WindowPayloadKey = (usize, usize, Cutter, Ranges, Option<cache::Key>);

// The standalone token-start search and offset placement use these bounds.
const TOKEN_MARGIN: usize = 16;
const GROWTH: f64 = 1.25;
const RUN_PAD: usize = 64;
const MAX_PERIOD: usize = 64;
const MAX_WIDEN_DIVISOR: usize = 8;
const VERIFY: usize = 2048;

const MIN_SAVINGS: usize = 2;

/// A window geometry the configuration admits: a size of at least 1 and an overlap below it
/// (S-G-63), so every step moves forward.
fn check_geometry(size: usize, overlap: usize) -> Result<(), TokenError> {
    if size == 0 || overlap >= size {
        return Err(TokenError::configuration(format!(
            "windows of size {size} and overlap {overlap}: the size must be at least 1 and the \
             overlap smaller than the size"
        )));
    }
    Ok(())
}

/// Windows of `size` units every `size - overlap` units from 0; the last ends at the end and
/// may be shorter (S-E-55). With `most`, it stops once it has cut more than that many.
///
/// # Errors
///
/// `configuration` for a size of 0 or an overlap not below the size.
pub fn plain(
    length: usize,
    size: usize,
    overlap: usize,
    most: Option<usize>,
) -> Result<Ranges, TokenError> {
    check_geometry(size, overlap)?;
    Ok(plain_ranges(length, size, overlap, most))
}

fn plain_ranges(length: usize, size: usize, overlap: usize, most: Option<usize>) -> Ranges {
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < length && most.is_none_or(|m| ranges.len() <= m) {
        let end = start + size.min(length - start);
        ranges.push((start, end));
        if end == length {
            break;
        }
        start += size - overlap;
    }
    ranges
}

/// The end-anchored cut of S-E-57: one window `[0, L)` when `0 < L <= S`; otherwise windows
/// `[e - S, e)` for `e = L, L - step, ...`, stopping before the first `e <= C`, and the aligned
/// first window `[0, S)` once a start would be at or below 0.
///
/// # Errors
///
/// As [`plain`].
pub fn end_anchored(
    length: usize,
    coverage_start: usize,
    size: usize,
    overlap: usize,
    most: Option<usize>,
) -> Result<Ranges, TokenError> {
    check_geometry(size, overlap)?;
    if length == 0 {
        return Ok(Vec::new());
    }
    if length <= size {
        return Ok(vec![(0, length)]);
    }
    let step = size - overlap;
    let mut ranges = Vec::new();
    let mut end = length;
    loop {
        if end <= size {
            ranges.push((0, size));
            break;
        }
        ranges.push((end - size, end));
        end -= step;
        if end <= coverage_start || most.is_some_and(|m| ranges.len() > m) {
            break;
        }
    }
    ranges.reverse();
    Ok(ranges)
}

/// The cut of an input of `length` units whose coverage starts at `coverage_start`: the
/// keep-last bound drops the head first, shifting the coverage start (S-E-60). Returns the
/// ranges, in the input's units, and how many units the bound dropped.
///
/// # Errors
///
/// `invalid_input` for a keep-last bound of 0 (S-E-60); `configuration` for a geometry the
/// configuration refuses: a size of 0, an overlap not below the size, or, for the privacy
/// preset, not below the size less its 2 special tokens.
pub fn cut(
    cutter: Cutter,
    length: usize,
    coverage_start: usize,
    size: usize,
    overlap: usize,
    keep_last: Option<usize>,
    most: Option<usize>,
) -> Result<(Ranges, usize), TokenError> {
    if keep_last == Some(0) {
        return Err(TokenError::invalid_input(
            "keep_last must be an integer of at least 1, got 0",
        ));
    }
    let dropped = keep_last.map_or(0, |k| length.saturating_sub(k));
    let kept = length - dropped;
    let start = coverage_start.saturating_sub(dropped);
    let ranges = match cutter {
        Cutter::Plain => plain(kept, size, overlap, most)?,
        Cutter::Prefix(_) => end_anchored(kept, start, size, overlap, most)?,
        Cutter::Framed(_) => end_anchored(kept, start, size.saturating_sub(2), overlap, most)?,
    };
    Ok((
        ranges
            .into_iter()
            .map(|(a, b)| (a + dropped, b + dropped))
            .collect(),
        dropped,
    ))
}

/// A token cut: where the encoding starts (code points of the rendering), the encoding of the
/// rendering from there, the windows' ranges in its tokens, and how many tokens the keep-last
/// bound dropped, recorded only when the whole rendering was encoded.
#[derive(Clone, Debug)]
pub struct TokenCut {
    /// The code point the encoding starts at; 0 when the whole rendering is encoded.
    pub start: usize,
    /// The encoded tokens available to the windows, with offsets relative to `start`.
    pub encoding: Arc<Encoding>,
    /// The windows, as token ranges of `encoding` (inner tokens for the framed cutter).
    pub ranges: Ranges,
    /// Tokens the keep-last bound dropped, when the whole rendering was encoded.
    pub dropped: Option<usize>,
    /// The cutter.
    pub cutter: Cutter,
    /// The rendering's total number of code points.
    pub text_chars: usize,
    windows: Arc<[WindowRange]>,
    omitted: usize,
    // A suffix can discard offsets without discarding the original ID sequence. Equality
    // accounting can otherwise only distinguish the retained ranges.
    original_ids: Option<TokenIds>,
    prefixes: Option<Arc<Prefixes>>,
}

/// The ranges of one token window in its rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowRange {
    /// The window's code-point range.
    pub chars: (usize, usize),
    /// The same range in UTF-8 bytes.
    pub bytes: (usize, usize),
}

/// A cut whose consumer only needs IDs during the verdict. Placement is a separate read.
#[derive(Debug)]
pub(crate) struct DeferredCut {
    cutter: Cutter,
    ids: TokenIds,
    pub(crate) ranges: Ranges,
    pub(crate) start: usize,
    pub(crate) dropped: Option<usize>,
    pub(crate) text_chars: usize,
    host_identity: Option<cache::Key>,
    sent_ids_digest: OnceLock<cache::Key>,
    read_digest: OnceLock<cache::Key>,
    prefixes: Option<Arc<Prefixes>>,
}

impl DeferredCut {
    pub(crate) fn place(
        &self,
        answers: &super::answered::Answers,
        text: &TextBytes,
        first: usize,
    ) -> Result<Arc<[WindowRange]>, TokenError> {
        let mut points = Points::new(text);
        points.whole_owner = Some(text);
        points.host_identity = self.host_identity;
        if let TokenIds::Full(encoding) = &self.ids {
            return Ok(resolve_ranges(
                &points,
                encoding,
                self.start,
                self.cutter,
                &self.ranges[first..],
            ));
        }
        let ids = self.ids.as_slice();
        let mut start = self.ranges[first].0;
        if self.prefixes.is_some() {
            // Different role-header widths can move a later window's start left.
            start = self.ranges[first..]
                .iter()
                .fold(start, |start, &(low, _)| start.min(low));
        }
        let keep = ids.len() - start;
        let placed = place_suffix(answers, &points, self.start, keep, Some(ids))?;
        let CandidateEncoding::Placed {
            encoding, omitted, ..
        } = placed
        else {
            unreachable!("positioning asks for a validated encoding");
        };
        if omitted == 0 && encoding.ids != ids {
            return Err(TokenError::new(
                "invalid_output",
                "the tokenizer's token IDs differ from its encoding's",
            ));
        }
        let ranges: Vec<_> = self.ranges[first..]
            .iter()
            .map(|&(start, end)| (start - omitted, end - omitted))
            .collect();
        Ok(resolve_ranges(
            &points,
            &encoding,
            self.start,
            self.cutter,
            &ranges,
        ))
    }
}

#[derive(Debug, Default)]
pub(crate) struct CutMemos {
    pub(crate) classifier_rows: OnceLock<(cache::Key, KeyHasher)>,
    sent_ids_digest: OnceLock<cache::Key>,
    read_digest: OnceLock<cache::Key>,
}

#[derive(Clone, Debug)]
pub(crate) enum CutResult {
    Placed { cut: TokenCut, memos: Arc<CutMemos> },
    Deferred(Arc<DeferredCut>),
}

impl CutResult {
    fn cache_storage(&self) -> (u64, Vec<crate::services::cache::SharedAllocation>) {
        use crate::foundation::{arc_bytes, vec_bytes};
        use crate::services::cache::SharedAllocation;

        let mut shared = Vec::new();
        let mut track = |allocation| {
            if !shared.contains(&allocation) {
                shared.push(allocation);
            }
        };
        let bytes = match self {
            Self::Placed { cut, memos } => {
                track(SharedAllocation::encoding(&cut.encoding));
                if let Some(ids) = &cut.original_ids {
                    track(ids.allocation());
                }
                arc_bytes(memos.as_ref()) + arc_bytes(cut.windows.as_ref()) + vec_bytes(&cut.ranges)
            }
            Self::Deferred(cut) => {
                track(cut.ids.allocation());
                arc_bytes(cut.as_ref()) + vec_bytes(&cut.ranges)
            }
        };
        (
            bytes
                + self
                    .prefixes()
                    .map_or(0, |prefixes| arc_bytes(prefixes) + prefixes.heap_bytes()),
            shared,
        )
    }

    /// Reuse the digest of the classifier's transmitted rows from this immutable cut.
    pub(crate) fn sent_ids_digest(&self, build: impl FnOnce() -> cache::Key) -> cache::Key {
        let digest = match self {
            Self::Placed { memos, .. } => &memos.sent_ids_digest,
            Self::Deferred(cut) => &cut.sent_ids_digest,
        };
        *digest.get_or_init(build)
    }

    /// Read accounting uses the encoding and cut ranges, independently of the reply cache.
    pub(crate) fn read_digest(&self) -> cache::Key {
        let (digest, ids, omitted) = match self {
            Self::Placed { cut, memos } => (
                &memos.read_digest,
                cut.original_ids
                    .as_ref()
                    .map_or(cut.encoding.ids.as_slice(), TokenIds::as_slice),
                cut.omitted,
            ),
            Self::Deferred(cut) => (&cut.read_digest, cut.ids.as_slice(), 0),
        };
        *digest.get_or_init(|| {
            let mut hash = KeyHasher::new();
            hash.update(encoding_ids_digest(ids));
            for &(start, end) in self.ranges() {
                hash.update(((start + omitted) as u64).to_le_bytes());
                hash.update(((end + omitted) as u64).to_le_bytes());
            }
            if let Some(prefixes) = self.prefixes() {
                hash.update(prefixes.digest());
            }
            hash.finish()
        })
    }

    /// Scan-local identity. A shared payload keeps the addressed allocation alive.
    pub(crate) fn payload_key(&self) -> WindowPayloadKey {
        let prefix = self.prefixes().map(Prefixes::digest);
        match self {
            Self::Placed { cut, .. } => (
                Arc::as_ptr(&cut.encoding) as usize,
                cut.start,
                cut.cutter,
                cut.ranges.clone(),
                prefix,
            ),
            Self::Deferred(cut) => (
                Arc::as_ptr(cut) as usize,
                cut.start,
                cut.cutter,
                cut.ranges.clone(),
                prefix,
            ),
        }
    }

    fn prefixes(&self) -> Option<&Prefixes> {
        match self {
            Self::Placed { cut, .. } => cut.prefixes.as_deref(),
            Self::Deferred(cut) => cut.prefixes.as_deref(),
        }
    }

    pub(crate) fn covered_tokens(&self) -> usize {
        covered_tokens_of(self.ranges(), self.prefixes().is_some())
    }

    pub(crate) fn ranges(&self) -> &Ranges {
        match self {
            Self::Placed { cut, .. } => &cut.ranges,
            Self::Deferred(cut) => &cut.ranges,
        }
    }

    pub(crate) fn ids_at(&self, index: usize) -> impl Iterator<Item = u32> + '_ {
        let (ids, cutter) = match self {
            Self::Placed { cut, .. } => (cut.encoding.ids.as_slice(), cut.cutter),
            Self::Deferred(cut) => (cut.ids.as_slice(), cut.cutter),
        };
        let prefix = self.prefixes().map_or(&[][..], |rows| rows.at(index));
        ids_in_range(ids, self.ranges()[index], cutter, prefix)
    }

    pub(crate) fn window_len(&self, index: usize) -> usize {
        match self {
            Self::Placed { cut, .. } => cut.id_count(index),
            Self::Deferred(cut) => {
                let (start, end) = cut.ranges[index];
                end - start
                    + cut
                        .prefixes
                        .as_deref()
                        .map_or(0, |rows| rows.at(index).len())
            }
        }
    }

    pub(crate) fn longest_window(&self) -> usize {
        match self {
            Self::Placed { cut, .. } => cut.longest_window(),
            Self::Deferred(cut) => (0..cut.ranges.len())
                .map(|index| self.window_len(index))
                .max()
                .unwrap_or(0),
        }
    }
}

fn encoding_ids_digest(ids: &[u32]) -> cache::Key {
    let mut hash = KeyHasher::new();
    hash.update_token_ids(ids.iter().copied().map(Some))
        .expect("the encoding holds validated token IDs");
    hash.finish()
}

fn ids_in_range<'a>(
    ids: &'a [u32],
    (start, end): (usize, usize),
    cutter: Cutter,
    prefix: &'a [u32],
) -> impl Iterator<Item = u32> + 'a {
    let ends = (cutter.framed()).then(|| (ids[0], ids[ids.len() - 1]));
    let shift = usize::from(ends.is_some());
    prefix
        .iter()
        .copied()
        .chain(ends.map(|(first, _)| first))
        .chain(ids[start + shift..end + shift].iter().copied())
        .chain(ends.map(|(_, last)| last))
}

impl TokenCut {
    /// The tokens its windows cover, each once, without a window's special tokens
    /// (Quarry's `TokenWindows.covered_tokens`): the model's input tokens of the
    /// classification of its windows (S-E-56).
    #[must_use]
    pub fn covered_tokens(&self) -> usize {
        covered_tokens_of(&self.ranges, self.prefixes.is_some())
    }

    pub(crate) fn original_token_ranges(&self) -> Ranges {
        self.ranges
            .iter()
            .map(|&(a, b)| (a + self.omitted, b + self.omitted))
            .collect()
    }

    /// Each window's token IDs: the range's IDs, wrapped by the encoding's two special tokens
    /// for the framed cutter (S-E-59).
    #[must_use]
    pub fn window_ids(&self) -> Vec<Vec<u32>> {
        (0..self.ranges.len())
            .map(|index| self.ids_at(index).collect())
            .collect()
    }

    /// The IDs of a single window, without copying its overlapping token range.
    ///
    /// # Panics
    ///
    /// Panics if the index does not identify a window of this cut.
    pub fn ids_at(&self, index: usize) -> impl Iterator<Item = u32> + '_ {
        ids_in_range(
            &self.encoding.ids,
            self.ranges[index],
            self.cutter,
            self.prefix(index),
        )
    }

    fn prefix(&self, index: usize) -> &[u32] {
        self.prefixes.as_deref().map_or(&[], |rows| rows.at(index))
    }

    pub(crate) fn id_count(&self, index: usize) -> usize {
        let (start, end) = self.ranges[index];
        end - start + usize::from(self.cutter.framed()) * 2 + self.prefix(index).len()
    }

    /// The largest ID row, including a framed window's special tokens.
    pub(crate) fn longest_window(&self) -> usize {
        (0..self.ranges.len())
            .map(|index| self.id_count(index))
            .max()
            .unwrap_or(0)
    }

    /// Ranges resolved when the evaluator's cut was made.
    pub(crate) fn resolved_ranges(&self) -> &Arc<[WindowRange]> {
        &self.windows
    }

    /// Every token's code-point offsets in the rendered text, including special ends.
    pub(crate) fn window_offsets(
        &self,
    ) -> impl Iterator<Item = impl Iterator<Item = (usize, usize)> + Clone> + Clone {
        let boundary = (self.cutter.framed()).then_some((0, 0));
        let shift = usize::from(boundary.is_some());
        let origin = self.start;
        self.ranges
            .iter()
            .enumerate()
            .map(move |(index, &(start, end))| {
                let offsets = self.encoding.offsets[start + shift..end + shift]
                    .iter()
                    .map(move |&(low, high)| {
                        if high > low {
                            (origin + low, origin + high)
                        } else {
                            (0, 0)
                        }
                    });
                std::iter::repeat_n((0, 0), self.prefix(index).len())
                    .chain(boundary)
                    .chain(offsets)
                    .chain(boundary)
            })
    }

    /// Each window's character window: the code points of the rendering its tokens cover.
    #[must_use]
    pub fn window_chars(&self) -> Ranges {
        self.ranges
            .iter()
            .map(|&(a, b)| window_char_range(&self.encoding, self.start, self.cutter, a, b))
            .collect()
    }
}

fn covered_tokens_of(ranges: &[(usize, usize)], role_prefixed: bool) -> usize {
    if role_prefixed {
        return ranges
            .first()
            .zip(ranges.last())
            .map_or(0, |(first, last)| last.1 - first.0);
    }
    let mut sorted = ranges.to_vec();
    sorted.sort_unstable();
    let (mut covered, mut end) = (0, 0);
    for (low, high) in sorted {
        if high > end {
            covered += high - low.max(end);
            end = high;
        }
    }
    covered
}

fn window_char_range(
    encoding: &Encoding,
    start: usize,
    cutter: Cutter,
    a: usize,
    b: usize,
) -> (usize, usize) {
    let shift = usize::from(cutter.framed());
    let covering = encoding.offsets[a + shift..b + shift]
        .iter()
        .filter(|(s, e)| e > s);
    let (low, high) = covering.fold((usize::MAX, 0), |(low, high), (s, e)| {
        (low.min(*s), high.max(*e))
    });
    if low == usize::MAX {
        (0, 0)
    } else {
        (start + low, start + high)
    }
}

/// UTF-8 indexing for a rendering, tracking the earliest byte read by the cut.
struct Points<'t> {
    text: &'t str,
    whole_digest: Option<cache::Key>,
    whole_owner: Option<&'t TextBytes>,
    host_ids: bool,
    host_identity: Option<cache::Key>,
    defer_positions: bool,
    index: Index<'t>,
    /// The first byte any slice read, so a cut's result is known to depend on the text from
    /// there only.
    lowest: Cell<usize>,
}

enum Index<'t> {
    Owned(PointIndex),
    Borrowed(&'t PointIndex),
}

impl<'t> Points<'t> {
    fn new(text: &'t str) -> Points<'t> {
        Self::with_index(text, Index::Owned(PointIndex::new(text)))
    }

    fn with_index(text: &'t str, index: Index<'t>) -> Points<'t> {
        Points {
            text,
            whole_digest: None,
            whole_owner: None,
            host_ids: false,
            host_identity: None,
            defer_positions: false,
            index,
            lowest: Cell::new(text.len()),
        }
    }

    fn own(&self, text: &str) -> TextBytes {
        if let Some(owner) = self.whole_owner {
            if std::ptr::eq(self.text, text) {
                return owner.clone();
            }
            if owner.input_points().is_some()
                && let Some(start) = text.as_ptr().addr().checked_sub(self.text.as_ptr().addr())
                && let Some(end) = start.checked_add(text.len())
                && self.text.is_char_boundary(start)
                && self.text.is_char_boundary(end)
            {
                let points = self.coordinates();
                if let Some(slice) = owner.input_slice(
                    start..end,
                    points.point(self.text, start)..points.point(self.text, end),
                ) {
                    return slice;
                }
            }
        }
        TextBytes::from(text)
    }

    fn digest(&self, text: &str) -> cache::Key {
        self.whole_digest
            .filter(|_| std::ptr::eq(self.text, text))
            .unwrap_or_else(|| text_digest(text))
    }

    /// A validated offsets reply already has the IDs an opted-in host would send.
    fn host_token_ids(&self, answers: &Answers, text: &str) -> Result<TokenIds, TokenError> {
        let digest = std::cell::OnceCell::new();
        let digest = || *digest.get_or_init(|| self.digest(text));
        if let Some(identity) = self.host_identity
            && let Some(encoding) = cache::encoding_digest(identity, &digest())
        {
            return Ok(TokenIds::Full(encoding));
        }
        answers.ids_source(text, || self.own(text), digest)
    }

    /// Keep only the count from an IDs-only call when a revision pins the host tokenizer.
    fn count_ids(
        &self,
        answers: &super::answered::Answers,
        text: &str,
    ) -> Result<usize, TokenError> {
        let Some(identity) = self.host_identity else {
            return answers.id_count_source(text, || self.own(text));
        };
        let digest = self.digest(text);
        let key = cache::key("host-window-id-count-v1", identity, &[&digest]);
        let tier = cache::active_tier1();
        if let Some(count) = cache::block_count(&tier, &key) {
            return Ok(count);
        }
        let count = if let Some(encoding) = cache::encoding_digest(identity, &digest) {
            encoding.ids.len()
        } else {
            answers.id_count_source(text, || self.own(text))?
        };
        if let cache::Slot::Fill(slot) = cache::count_slot(&tier, &key, false) {
            slot.count(count);
        }
        Ok(count)
    }

    /// Reuse an exact offsets reply of this revision-pinned host tokenizer.
    fn encode_host(
        &self,
        answers: &super::answered::Answers,
        text: &str,
    ) -> Result<Arc<Encoding>, TokenError> {
        let read = || answers.encoding_source(text, || self.own(text));
        let Some(identity) = self.host_identity else {
            return read();
        };
        // Pinned reads already fill the same Tier 1 encoding slot in LocalTokenizer.
        if answers.pinned_identity() == Some(identity) {
            return read();
        }
        let digest = self.digest(text);
        let tier = cache::active_tier1();
        match cache::encoding_digest_slot(&tier, identity, &digest, false) {
            cache::Slot::Found(encoding) => Ok(encoding),
            cache::Slot::Fill(slot) => {
                let encoding = read()?;
                slot.encoding(Arc::clone(&encoding));
                Ok(encoding)
            }
            cache::Slot::Busy(_) => read(),
        }
    }

    fn len(&self) -> usize {
        self.coordinates().len()
    }

    fn byte(&self, point: usize) -> usize {
        self.coordinates().byte(self.text, point)
    }

    fn coordinates(&self) -> &PointIndex {
        match &self.index {
            Index::Owned(index) => index,
            Index::Borrowed(index) => index,
        }
    }

    /// The code point that starts at byte `byte` of the text, counted from the end, so a byte
    /// near the end costs only the text after it.
    fn point_of(&self, byte: usize) -> Result<usize, TokenError> {
        if !self.text.is_char_boundary(byte) {
            return Err(TokenError::invalid_input(format!(
                "byte {byte} is not a code point boundary of a rendering of {} bytes",
                self.text.len()
            )));
        }
        Ok(if byte == 0 || self.len() == self.text.len() {
            byte
        } else {
            self.len() - self.text[byte..].chars().count()
        })
    }

    fn slice(&self, start: usize, end: usize) -> &'t str {
        self.slice_bytes(self.byte(start), self.byte(end))
    }

    fn slice_bytes(&self, start: usize, end: usize) -> &'t str {
        self.lowest.set(self.lowest.get().min(start));
        &self.text[start..end]
    }

    fn eq(&self, a: usize, b: usize, length: usize) -> bool {
        self.slice(a, a + length) == self.slice(b, b + length)
    }
}

/// `_periodic_run_start`: where the run that repeats with a period of at most 64 and holds
/// `cut` starts.
fn periodic_run_start(points: &Points<'_>, cut: usize) -> Option<usize> {
    let top = MAX_PERIOD.min(cut).min(points.len() - cut);
    for period in 1..=top {
        if !points.eq(cut - period, cut, period) {
            continue;
        }
        let periodic_from = |at: usize| points.eq(at, at + period, cut - at);
        let mut good = cut - period;
        let mut step = period;
        // Gallop back while the run continues; a candidate at or below 0 ends the gallop.
        let mut candidate = good.checked_sub(step).filter(|c| *c > 0);
        while let Some(at) = candidate
            && periodic_from(at)
        {
            good = at;
            step *= 2;
            candidate = good.checked_sub(step).filter(|c| *c > 0);
        }
        let (mut low, mut high) = (candidate.unwrap_or(0), good);
        while low < high {
            let middle = usize::midpoint(low, high);
            if periodic_from(middle) {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        return Some(low);
    }
    None
}

/// `_next_tail_cut`: `candidate` moved before any run that repeats and holds it; 0 when that
/// adds more than an eighth of the text beyond `previous`.
fn next_tail_cut(points: &Points<'_>, candidate: usize, previous: usize) -> usize {
    let mut cut = candidate;
    while cut > 0 {
        match periodic_run_start(points, cut) {
            None => break,
            Some(start) => cut = start.saturating_sub(RUN_PAD),
        }
    }
    if previous.saturating_sub(cut) > points.len() / MAX_WIDEN_DIVISOR {
        return 0;
    }
    cut
}

/// `_pre_truncation_start`.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the pre-truncation budget is a float product of a token count, rounded up"
)]
fn pre_truncation_start(
    length: usize,
    context: usize,
    size: usize,
    keep_last: Option<usize>,
    chars_per_token: f64,
    count_context: bool,
    probe_span: usize,
) -> usize {
    let span = |tokens: usize| {
        let wide = (tokens as f64 * chars_per_token).ceil();
        if wide >= usize::MAX as f64 {
            usize::MAX
        } else {
            wide as usize
        }
    };
    let mut found = context.saturating_sub(span(size));
    if let Some(keep) = keep_last.filter(|k| *k > 0) {
        found = found.max(length.saturating_sub(span(keep)));
    }
    let saved = found + if count_context { found.min(context) } else { 0 };
    if found > 0 && saved < MIN_SAVINGS * (4 * probe_span + 1) {
        return 0;
    }
    found
}

/// The IDs of the tokens that cover text.
fn text_ids(encoding: &Encoding) -> impl DoubleEndedIterator<Item = u32> + Clone + '_ {
    encoding
        .ids
        .iter()
        .zip(&encoding.offsets)
        .filter_map(|(&id, (start, end))| (end > start).then_some(id))
}

fn probes<'t>(points: &Points<'t>, cut: usize, near: usize, span: usize) -> Vec<&'t str> {
    let end = points.len().min(cut.saturating_add(span));
    let mut starts = vec![cut];
    for at in [cut.saturating_sub(near), cut.saturating_sub(span)] {
        if !starts.contains(&at) {
            starts.push(at);
        }
    }
    starts.iter().map(|&at| points.slice(at, end)).collect()
}

/// Whether the probes' encodings all end alike: the cut converges.
fn converges(probes: &[Arc<Encoding>], slack: usize) -> bool {
    let from_cut = text_ids(&probes[0]).rev();
    let required = from_cut.clone().count().saturating_sub(slack);
    probes[1..].iter().all(|other| {
        from_cut
            .clone()
            .take(required)
            .eq(text_ids(other).rev().take(required))
    })
}

/// What one of a cut's encodes found.
enum Found {
    Encoding(Arc<Encoding>),
    Count(usize),
}

/// One of a cut's encodes: `text`'s special count when `counts`, else its encoding; with `wait`
/// false, `None` while another thread makes it (`tokens::at_once`).
fn one_encode(
    tokenizer: &LocalTokenizer,
    text: &str,
    counts: bool,
    wait: bool,
    digest: impl FnOnce() -> cache::Key,
) -> Option<Result<Found, TokenError>> {
    if counts {
        tokenizer
            .special_count_with_digest(text, wait, digest)
            .map(|found| found.map(Found::Count))
            .transpose()
    } else {
        tokenizer
            .encode_cached_with_digest(text, wait, digest)
            .map(|found| found.map(Found::Encoding))
            .transpose()
    }
}

/// Read the encodings and an optional special-token count together ([`super::at_once`]).
/// The count's index gives its place in the request order. The result keeps the
/// encodings in text order and returns the count separately.
fn encode_all(
    tokenizer: &Arc<LocalTokenizer>,
    points: &Points<'_>,
    texts: &[&str],
    counted: Option<(usize, &str)>,
) -> Result<(Vec<Arc<Encoding>>, usize), TokenError> {
    let existing_digest = |text: &str| {
        points
            .whole_digest
            .filter(|_| std::ptr::eq(points.text, text))
    };
    let mut jobs: Vec<_> = texts
        .iter()
        .map(|&text| (text, false, existing_digest(text)))
        .collect();
    if let Some((at, counted)) = counted.filter(|(_, counted)| !counted.is_empty()) {
        jobs.insert(at, (counted, true, existing_digest(counted)));
    }
    let bytes = jobs.iter().map(|(text, _, _)| text.len()).sum();
    // The map's items outlive this call on helpers that start late, so each owns its text.
    let host = tokenizer.host_answers();
    let owned: Vec<_> = if host.is_none() && super::parallel(bytes) {
        jobs.iter()
            .map(|&(text, counts, digest)| {
                (
                    text.to_owned(),
                    counts,
                    digest.map_or_else(OnceLock::new, OnceLock::from),
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    let found = if let Some(answers) = host {
        jobs.iter()
            .map(|&(text, counts, _)| {
                if counts && points.host_ids {
                    return points.count_ids(answers, text).map(Found::Count);
                }
                let encoding = points.encode_host(answers, text)?;
                Ok(if counts {
                    Found::Count(encoding.ids.len())
                } else {
                    Found::Encoding(encoding)
                })
            })
            .collect()
    } else if owned.is_empty() {
        jobs.iter()
            .map(|&(text, counts, digest)| {
                one_encode(tokenizer, text, counts, true, || {
                    digest.unwrap_or_else(|| text_digest(text))
                })
            })
            .map(super::waited)
            .collect()
    } else {
        let tokenizer = Arc::clone(tokenizer);
        super::at_once(bytes, owned, move |(text, counts, digest), wait| {
            one_encode(&tokenizer, text, *counts, wait, || {
                *digest.get_or_init(|| text_digest(text))
            })
        })
    };
    let mut encodings = Vec::with_capacity(texts.len());
    let mut count = 0;
    for found in found {
        match found? {
            Found::Encoding(encoding) => encodings.push(encoding),
            Found::Count(counted) => count = counted,
        }
    }
    Ok((encodings, count))
}

/// Covering token starts from an aligned suffix, in reverse encoder order.
pub(super) struct TailTokenStarts {
    offset: usize,
    starts: Vec<usize>,
    exhaustive: bool,
}

impl TailTokenStarts {
    pub(super) fn allocated_bytes(&self) -> u64 {
        crate::foundation::vec_bytes(&self.starts)
    }

    pub(super) fn fit_anchor(keep: usize) -> usize {
        keep.next_multiple_of(TOKEN_MARGIN)
    }

    pub(super) fn start(&self, keep: usize) -> Option<usize> {
        if self.offset != 0 && self.starts.len() < keep.saturating_add(TOKEN_MARGIN) {
            return None;
        }
        if self.starts.len() <= keep {
            return self.exhaustive.then_some(0);
        }
        Some(self.offset + self.starts[keep - 1])
    }
}

/// Token starts from an exact seam into the source. A probe that contains more
/// than `keep` tokens after another proved seam already has the right start:
/// Python can only expand the probe toward the front, across that same seam.
pub(super) struct ExactTail<'a> {
    tokenizer: &'a LocalTokenizer,
    seams: &'a super::cover::CandidateSeams,
    points: Points<'a>,
    origin: usize,
    starts: Vec<usize>,
}

impl<'a> ExactTail<'a> {
    pub(super) fn new(
        tokenizer: &'a LocalTokenizer,
        text: &'a str,
        index: &'a PointIndex,
        guess: usize,
        whole: bool,
    ) -> Result<Option<Self>, TokenError> {
        let mut bytes = guess.saturating_mul(5).max(4096);
        if whole && text.len() >= 8192 {
            // A whole probe can stitch whatever part the suffix leaves out.
            bytes = bytes.min(text.len() / 2);
        }
        let Some(seams) = tokenizer
            .covering_suffix_seams()
            .filter(|_| bytes <= text.len() / 2)
        else {
            return Ok(None);
        };
        let start = text.ceil_char_boundary(text.len() - bytes);
        let Some(seam) = seams.find(&text[start..], false) else {
            return Ok(None);
        };
        let points = Points::with_index(text, Index::Borrowed(index));
        let byte = start + seam;
        let origin = points.point_of(byte)?;
        let encoded = tokenizer.encode_cached(&text[byte..])?;
        let starts = encoded
            .offsets
            .iter()
            .filter_map(|&(a, b)| (a < b).then_some(origin + a))
            .collect();
        Ok(Some(Self {
            tokenizer,
            seams,
            points,
            origin,
            starts,
        }))
    }

    pub(super) fn start(&mut self, keep: usize) -> Result<Option<usize>, TokenError> {
        let wanted = keep.saturating_add(TOKEN_MARGIN);
        let first = self.points.len().saturating_sub(wanted);
        let mut cut = next_tail_cut(&self.points, first, first);
        if self.starts.len() <= keep {
            if cut != 0 {
                return Ok(None);
            }
            self.extend_to_start()?;
            if self.starts.len() <= keep {
                return Ok(Some(0));
            }
        }
        let rank = self.starts.len() - keep;
        let points = &self.points;
        while cut > self.origin {
            let byte = points.byte(cut);
            // Including the preceding character permits a seam at the cut itself.
            let previous = points.byte(cut - 1);
            let Some(delta) = self.seams.find(&points.text[previous..], false) else {
                return Ok(None);
            };
            let seam_byte = previous + delta;
            let seam = points.coordinates().point(points.text, seam_byte);
            if seam <= self.starts[rank - 1] {
                return Ok(Some(self.starts[rank]));
            }
            // Recreate the covering-token count of this exact probe. When it has enough
            // tokens but its answer lies before the seam, the reference's alignment check
            // still matters and we fall back to it.
            let prefix = self
                .tokenizer
                .encode_cached(&points.text[byte..seam_byte])?;
            let stable = self.starts.len() - self.starts.partition_point(|&point| point < seam);
            let covered = stable + prefix.offsets.iter().filter(|&&(a, b)| a < b).count();
            if covered >= wanted {
                return Ok(None);
            }
            cut = grow_tail_cut(points, cut, wanted, covered);
        }
        Ok(Some(self.starts[rank]))
    }

    /// The reference reached the whole source. The proved seam makes its offsets the
    /// disjoint prefix followed by the cached tail.
    fn extend_to_start(&mut self) -> Result<(), TokenError> {
        if self.origin != 0 {
            let prefix = self
                .tokenizer
                .encode_cached(&self.points.text[..self.points.byte(self.origin)])?;
            let mut starts: Vec<_> = prefix
                .offsets
                .iter()
                .filter_map(|&(a, b)| (a < b).then_some(a))
                .collect();
            starts.append(&mut self.starts);
            self.starts = starts;
            self.origin = 0;
        }
        Ok(())
    }

    fn whole_starts(mut self, collected: usize) -> Result<TailTokenStarts, TokenError> {
        if self.starts.len() < collected {
            self.extend_to_start()?;
        }
        Ok(TailTokenStarts {
            offset: 0,
            exhaustive: self.starts.len() < collected,
            starts: self.starts.into_iter().rev().take(collected).collect(),
        })
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "match Python's floating-point alignment growth"
)]
fn grow_tail_cut(points: &Points<'_>, cut: usize, wanted: usize, covered: usize) -> usize {
    let length = points.len() - cut;
    let mut grown = length.saturating_mul(2);
    if covered < wanted {
        let calculated = wanted as f64 * GROWTH * length as f64 / covered.max(1) as f64;
        grown = grown.max(calculated.ceil() as usize);
    }
    next_tail_cut(
        points,
        (cut - 1).min(points.len().saturating_sub(grown)),
        cut,
    )
}

/// The aligned suffix used by Python's `tail_token_starts` when fitting classifier inputs.
pub(super) fn tail_token_starts(
    tokenizer: &Arc<LocalTokenizer>,
    text: &str,
    index: &PointIndex,
    keep: usize,
    retain_adjacent: bool,
    owner: Option<&TextBytes>,
) -> Result<TailTokenStarts, TokenError> {
    let mut points = Points::with_index(text, Index::Borrowed(index));
    points.whole_owner = owner.filter(|owner| std::ptr::eq(&raw const ***owner, text));
    let wanted = keep.saturating_add(TOKEN_MARGIN);
    let collected = wanted.saturating_add(if retain_adjacent { TOKEN_MARGIN } else { 0 });
    let first = points.len().saturating_sub(wanted);
    let mut cut = next_tail_cut(&points, first, first);
    loop {
        // Keep the reference's probe order. Once it needs whole-source offsets, a
        // proved tail can supply those offsets without encoding the whole source.
        if cut == 0
            && let Some(tail) = ExactTail::new(tokenizer, text, index, keep, true)?
        {
            return tail.whole_starts(collected);
        }
        let mut texts = vec![points.slice(cut, points.len())];
        if cut != 0 {
            texts.extend(probes(&points, cut, 1, VERIFY));
        }
        let (encodings, _) = encode_all(tokenizer, &points, &texts, None)?;
        let starts: Vec<_> = encodings[0]
            .offsets
            .iter()
            .rev()
            .filter_map(|&(start, end)| (end > start).then_some(start))
            .take(collected)
            .collect();
        if cut == 0 || starts.len() >= wanted && converges(&encodings[1..], TOKEN_MARGIN / 2) {
            return Ok(TailTokenStarts {
                offset: cut,
                exhaustive: cut == 0 && starts.len() < collected,
                starts,
            });
        }
        cut = grow_tail_cut(&points, cut, wanted, starts.len());
    }
}

/// Where the first `keep` text-covering tokens end. If the next token continues
/// the same code point, exclude it. `None` means all the encoded text fits.
pub(super) fn head_token_end(encoding: &Encoding, keep: usize) -> Option<usize> {
    let mut spans = encoding.offsets.iter().copied().filter(|(s, e)| e > s);
    let ((start, end), (next, _)) = (spans.nth(keep - 1)?, spans.next()?);
    Some(if next == start { start } else { end })
}

/// Find an escaped-body cut from a prefix of the escaped source. The caller owns the
/// whole-text cache and handles the whole-text case when no smaller prefix suffices.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "match Python's floating-point alignment growth"
)]
pub(super) fn escaped_head(
    tokenizer: &Arc<LocalTokenizer>,
    source: &str,
    keep: usize,
) -> Result<Option<usize>, TokenError> {
    let wanted = keep.saturating_add(TOKEN_MARGIN);
    let mut limit = wanted.saturating_mul(10);
    while let Some(prefix) = escaped_prefix(source, limit) {
        if let Some(end) = tokenizer.marker_prefix_end(&prefix, keep)? {
            return Ok(Some(end));
        }
        let encoding = tokenizer.encode_cached(&prefix)?;
        let covering = encoding
            .offsets
            .iter()
            .filter(|(start, end)| end > start)
            .take(wanted)
            .count();
        if covering == wanted {
            let extended = escaped_prefix(source, limit.saturating_add(VERIFY));
            let whole;
            let expanded = if let Some(extended) = &extended {
                extended
            } else {
                whole = {
                    let mut body = String::with_capacity(source.len());
                    write_str_body(source, false, &mut body);
                    body
                };
                &whole
            };
            let from = limit.saturating_sub(VERIFY);
            let points = Points::new(expanded);
            let probes = [points.slice(from, limit), points.slice(from, points.len())];
            let (probes, _) = encode_all(tokenizer, &points, &probes, None)?;
            let old = text_ids(&probes[0]);
            let verify = old.clone().count().saturating_sub(TOKEN_MARGIN / 2);
            if old.take(verify).eq(text_ids(&probes[1]).take(verify)) {
                return Ok(head_token_end(&encoding, keep));
            }
        }
        let observed = limit as f64 / covering.max(1) as f64;
        let calculated = (wanted as f64 * observed * GROWTH).ceil() as usize;
        limit = limit.saturating_mul(2).max(calculated);
    }
    Ok(None)
}

const DENSITY_CHARS: usize = 1 << 16;
const END_RANGES_MIN_CHARS: usize = 1 << 20;
const END_RANGES_SHARE: usize = 4;
const DEFER_POSITIONS_MIN_CHARS: usize = 1 << 18;

enum CandidateEncoding {
    Placed {
        encoding: Arc<Encoding>,
        omitted: usize,
        first_id: Option<u32>,
        original_ids: Option<TokenIds>,
    },
    Ids(TokenIds),
}

impl CandidateEncoding {
    fn len(&self) -> usize {
        match self {
            Self::Placed {
                encoding, omitted, ..
            } => encoding.ids.len() + omitted,
            Self::Ids(ids) => ids.as_slice().len(),
        }
    }

    fn first_id(&self) -> Option<u32> {
        match self {
            Self::Placed { first_id, .. } => *first_id,
            Self::Ids(ids) => ids.as_slice().first().copied(),
        }
    }
}

impl From<Arc<Encoding>> for CandidateEncoding {
    fn from(encoding: Arc<Encoding>) -> Self {
        Self::Placed {
            first_id: encoding.ids.first().copied(),
            encoding,
            omitted: 0,
            original_ids: None,
        }
    }
}

/// Place only the IDs the cap can keep. The suffix must agree with the end of the
/// complete ID sequence, with room for an alignment margin before those IDs.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the density estimate follows Python's ids_with_end_ranges"
)]
fn place_suffix(
    answers: &super::answered::Answers,
    whole: &Points<'_>,
    start: usize,
    keep: usize,
    known_ids: Option<&[u32]>,
) -> Result<CandidateEncoding, TokenError> {
    let text = whole.slice(start, whole.len());
    let length = whole.len() - start;
    let sample = whole.slice(whole.len() - DENSITY_CHARS, whole.len());
    let density = whole.count_ids(answers, sample)? as f64 / DENSITY_CHARS as f64;
    let share = if known_ids.is_some() {
        0
    } else {
        END_RANGES_SHARE
    };
    if known_ids.is_some() && density == 0.0 {
        return Err(TokenError::new(
            "invalid_output",
            "cannot position a cut with zero token density",
        ));
    }
    if density * (length as f64) >= share as f64 * (keep as f64) {
        let points = Points::new(text);
        let mut size =
            (GROWTH * keep.saturating_add(TOKEN_MARGIN) as f64 / density).ceil() as usize;
        while size < length {
            let first = length - size;
            let cut = next_tail_cut(&points, first, first);
            if cut == 0 {
                break;
            }
            let end_text = points.slice(cut, length);
            let ids = known_ids
                .is_none()
                .then(|| whole.host_token_ids(answers, text));
            let end = whole.encode_host(answers, end_text);
            let original_ids = ids.transpose()?;
            let ids = known_ids.unwrap_or_else(|| {
                original_ids
                    .as_ref()
                    .expect("the candidate's IDs")
                    .as_slice()
            });
            let end = end?;
            let count = keep.min(ids.len());
            let omitted = ids.len() - count;
            if end.ids.len() >= count.saturating_add(TOKEN_MARGIN / 2)
                && end.ids.ends_with(&ids[omitted..])
            {
                let end_first = end.ids.len() - count;
                let offsets = end.offsets[end_first..]
                    .iter()
                    .map(|&(low, high)| {
                        if high == 0 {
                            (0, 0)
                        } else {
                            (cut + low, cut + high)
                        }
                    })
                    .collect();
                return Ok(CandidateEncoding::Placed {
                    encoding: Arc::new(Encoding {
                        ids: ids[omitted..].to_vec(),
                        offsets,
                    }),
                    omitted,
                    first_id: ids.first().copied(),
                    original_ids: original_ids.filter(|_| omitted != 0),
                });
            }
            size = size.saturating_mul(2);
        }
    }
    whole
        .encode_host(answers, text)
        .map(CandidateEncoding::from)
}

/// Whether a late end-anchored cut converges, from either the exact retained proof or this round's
/// validated offsets replies. The candidate and context still belong to the current round.
enum SuffixAlignment {
    Proven(bool),
    Probes(Option<cache::Key>, Vec<Arc<Encoding>>),
}

impl SuffixAlignment {
    fn converges(self, slack: u16) -> bool {
        match self {
            Self::Proven(agrees) => agrees,
            Self::Probes(key, probes) => {
                let agrees = converges(&probes, usize::from(slack));
                if let Some(key) = key {
                    cache::store_cut(&key, Arc::new(agrees), 0);
                }
                agrees
            }
        }
    }
}

/// Find the first token carrying new source text before `keep_last` drops the head.
fn prefix_coverage(candidate: &CandidateEncoding, boundary: usize) -> usize {
    let CandidateEncoding::Placed {
        encoding,
        omitted: 0,
        ..
    } = candidate
    else {
        unreachable!("prefix coverage requires complete offsets")
    };
    encoding
        .offsets
        .iter()
        .position(|&(a, b)| a < b && b > boundary)
        .unwrap_or(encoding.ids.len())
}

fn prefix_round(
    search: Suffix,
    tokenizer: &Arc<LocalTokenizer>,
    points: &Points<'_>,
    cut: usize,
    keep_last: Option<usize>,
    counted: Option<&str>,
) -> Result<(CandidateEncoding, SuffixAlignment, usize), TokenError> {
    let mut texts = if cut == 0 {
        Vec::new()
    } else {
        probes(
            points,
            cut,
            search.near.get().into(),
            search.span.get().into(),
        )
    };
    let key = points
        .host_identity
        .filter(|_| !texts.is_empty())
        .map(|identity| {
            let mut probes = texts.iter().map(|text| text.as_bytes()).collect::<Vec<_>>();
            let slack = search.slack.to_le_bytes();
            probes.push(&slack);
            cache::key("suffix-agreement", identity, &probes)
        });
    let kept = key.as_ref().and_then(cache::cut::<bool>);
    if kept.is_some() {
        texts.clear();
    }
    let alignment = |probes| {
        if cut == 0 {
            SuffixAlignment::Proven(true)
        } else if let Some(kept) = kept {
            SuffixAlignment::Proven(*kept)
        } else {
            SuffixAlignment::Probes(key, probes)
        }
    };
    // A prefix needs source offsets to locate a token crossing the seam.
    if counted.is_some()
        && points.defer_positions
        && points.len() - cut >= DEFER_POSITIONS_MIN_CHARS
        && let Some(answers) = tokenizer.host_answers()
    {
        let text = points.slice(cut, points.len());
        let ids = points.host_token_ids(answers, text);
        let others = encode_all(tokenizer, points, &texts, counted.map(|text| (0, text)));
        let candidate = CandidateEncoding::Ids(ids?);
        let (probes, count) = others?;
        return Ok((candidate, alignment(probes), count));
    }
    // A post-processor can repeat the sequence, resetting offsets. A retained
    // suffix cannot tell us whether an omitted copy already crossed the prefix.
    if counted.is_some()
        && points.host_ids
        && points.len() - cut >= END_RANGES_MIN_CHARS
        && let (Some(keep), Some(answers)) = (keep_last, tokenizer.host_answers())
    {
        let placed = place_suffix(answers, points, cut, keep, None);
        let others = encode_all(tokenizer, points, &texts, counted.map(|text| (0, text)));
        let placed = placed?;
        let (probes, count) = others?;
        return Ok((placed, alignment(probes), count));
    }
    texts.insert(0, points.slice(cut, points.len()));
    let (found, count) = encode_all(tokenizer, points, &texts, counted.map(|text| (1, text)))?;
    let mut encodings = found.into_iter();
    let placed = CandidateEncoding::from(encodings.next().expect("the candidate was encoded"));
    Ok((placed, alignment(encodings.collect()), count))
}

/// Measure context using the inner offsets. Validate every probe before testing agreement.
fn offset_round(
    search: Suffix,
    tokenizer: &Arc<LocalTokenizer>,
    points: &Points<'_>,
    cut: usize,
    context_end: usize,
) -> Result<(CandidateEncoding, SuffixAlignment, usize), TokenError> {
    let length = points.len();
    let mut texts = vec![points.slice(cut, length)];
    if cut > 0 {
        texts.extend(probes(
            points,
            cut,
            search.near.get().into(),
            search.span.get().into(),
        ));
    }
    let (found, _) = encode_all(tokenizer, points, &texts, None)?;
    for encoding in &found {
        let offsets = &encoding.offsets;
        if encoding.ids.len() < 2
            || offsets.len() < 2
            || offsets.first() != Some(&(0, 0))
            || offsets.last() != Some(&(0, 0))
        {
            return Err(TokenError::new(
                "invalid_output",
                format!(
                    "tokenizer {} must add one special token at each end for {}",
                    tokenizer.source(),
                    crate::extension::cutter_name(Cutter::Framed(search))
                        .unwrap_or("the last-turn cut")
                ),
            ));
        }
    }
    let encoded = found[0].clone();
    let offsets = &encoded.offsets;
    let inner = &offsets[1..offsets.len() - 1];
    let bound = context_end.saturating_sub(cut);
    // Counted, not bisected: a post-processor may repeat the sequence, so offsets need not
    // be ordered.
    let context_count = inner.iter().filter(|(_, e)| *e <= bound).count();

    Ok((
        CandidateEncoding::from(encoded),
        SuffixAlignment::Probes(None, found.into_iter().skip(1).collect()),
        context_count,
    ))
}

#[expect(
    clippy::cast_precision_loss,
    reason = "observed density is a ratio of code points to tokens"
)]
fn suffix_tail(
    tokenizer: &Arc<LocalTokenizer>,
    points: &Points<'_>,
    context: Covered<'_>,
    windowing: TokenWindowing,
    search: Suffix,
) -> Result<(usize, CandidateEncoding, usize), TokenError> {
    let TokenWindowing {
        cutter,
        size,
        keep_last,
        ..
    } = windowing;
    let length = points.len();
    let prefix = match context {
        Covered::Point(end) => Some(end),
        Covered::Text(text) => points.text.starts_with(text).then(|| text.chars().count()),
    };
    let context_end = prefix.unwrap_or(0);
    let start = |density| {
        prefix.map_or(0, |end| {
            pre_truncation_start(
                length,
                end,
                size,
                keep_last,
                density,
                cutter.prefix(),
                search.span.get().into(),
            )
        })
    };
    let mut density = f64::from(search.density.get());
    let first = start(density);
    let mut cut = next_tail_cut(points, first, first);
    let margin = usize::from(search.margin);
    loop {
        let (encoded, alignment, count) = if cutter.framed() {
            offset_round(search, tokenizer, points, cut, context_end)?
        } else {
            let counted = match context {
                Covered::Text(text) if prefix.is_none() => Some(text),
                _ if search.standalone_context => Some(points.slice(cut, context_end.max(cut))),
                _ => None,
            };
            let (candidate, alignment, standalone) =
                prefix_round(search, tokenizer, points, cut, keep_last, counted)?;
            let count = match (prefix, counted) {
                (Some(end), None) => prefix_coverage(&candidate, end.saturating_sub(cut)),
                _ => standalone,
            };
            let candidate = match candidate {
                CandidateEncoding::Placed {
                    encoding,
                    omitted: 0,
                    ..
                } if points.defer_positions && length - cut >= DEFER_POSITIONS_MIN_CHARS => {
                    CandidateEncoding::Ids(TokenIds::Full(encoding))
                }
                other => other,
            };
            (candidate, alignment, count)
        };
        let tokens = encoded.len() - 2 * usize::from(cutter.framed());
        let enough = keep_last.is_some_and(|k| tokens >= k.saturating_add(margin))
            || count >= size.saturating_add(margin);
        if cut == 0 || enough && alignment.converges(search.slack) {
            return Ok((cut, encoded, count));
        }
        let mut back = (2 * cut).saturating_sub(length).min(cut - 1);
        if search.observed_percent != 0 {
            density *= 2.0;
            if !enough {
                let observed = (length - cut) as f64 / tokens.max(1) as f64;
                density = density.max(observed * (f64::from(search.observed_percent) / 100.0));
            }
            back = back.min(start(density));
        }
        cut = next_tail_cut(points, back, cut);
    }
}

/// The settings of one token cut.
#[derive(Clone, Copy, Debug)]
pub struct TokenWindowing {
    /// The cutter.
    pub cutter: Cutter,
    /// `windows.size`.
    pub size: usize,
    /// `windows.overlap`.
    pub overlap: usize,
    /// The keep-last bound (S-E-60).
    pub keep_last: Option<usize>,
    /// `max_comprehension_size` when limits are enforced.
    pub most: Option<usize>,
}

/// The rendering of the messages before the last one a last-message cut covers (S-E-58).
#[derive(Clone, Copy, Debug)]
pub enum Context<'a> {
    /// The context renders as the rendering's first bytes, this many: an exact prefix, as a
    /// join builder's segment map gives it (`SegmentMap::context_end`, in bytes).
    Prefix(usize),
    /// The context rendered on its own, as a JSON rendering's is.
    Text(&'a str),
}

/// Where a preset's coverage starts (S-E-57).
#[derive(Clone, Copy, Debug)]
pub enum Coverage<'a> {
    /// The whole rendering (the plain cut).
    All,
    /// The last-message cut: the rendering of the messages before the last message.
    LastMessage(Context<'a>),
    /// The last-turn cut: the byte the last turn starts at ([`last_turn_start`]).
    LastTurn(usize),
}

/// A token windowing's geometry and bound, checked before anything is encoded.
fn check_token_geometry(windowing: TokenWindowing) -> Result<(), TokenError> {
    if windowing.keep_last == Some(0) {
        return Err(TokenError::invalid_input(
            "keep_last must be an integer of at least 1, got 0",
        ));
    }
    let inner = if windowing.cutter.framed() {
        windowing.size.saturating_sub(2)
    } else {
        windowing.size
    };
    check_geometry(inner, windowing.overlap)
}

/// The token windows of a rendering (S-E-55 to S-E-59) cut as `windowing` says, the coverage
/// starting as `coverage` says.
///
/// # Errors
///
/// `invalid_output` when the framed cutter's tokenizer does not add one special token at
/// each end; `size_limit` past `most` windows; tokenizer failures.
pub fn token_windows(
    tokenizer: &Arc<LocalTokenizer>,
    text: &str,
    coverage: Coverage<'_>,
    windowing: TokenWindowing,
) -> Result<TokenCut, TokenError> {
    match token_windows_with_digest(
        tokenizer,
        (text, None, None),
        coverage,
        windowing,
        (None, false, false),
        None,
        || text_digest(text),
    )? {
        CutResult::Placed { cut, .. } => Ok(cut),
        CutResult::Deferred(_) => unreachable!("the standalone cutter requests positions"),
    }
}

pub(crate) fn token_windows_with_digest(
    tokenizer: &Arc<LocalTokenizer>,
    (text, length, role_prefix): (&str, Option<usize>, Option<RolePrefixInput<'_>>),
    coverage: Coverage<'_>,
    windowing: TokenWindowing,
    (host_identity, host_ids, defer_positions): (Option<cache::Key>, bool, bool),
    whole_owner: Option<&TextBytes>,
    digest: impl FnOnce() -> cache::Key,
) -> Result<CutResult, TokenError> {
    let TokenWindowing {
        cutter, keep_last, ..
    } = windowing;
    check_token_geometry(windowing)?;
    let index = length.map_or_else(|| PointIndex::new(text), PointIndex::with_length);
    let mut points = Points::with_index(text, Index::Owned(index));
    points.whole_owner = whole_owner;
    points.host_ids = host_ids;
    points.host_identity = host_identity;
    points.defer_positions = defer_positions;
    let covered = window_coverage(cutter, coverage, &points)?;
    let Some(identity) = tokenizer
        .caches()
        .then_some(tokenizer.digest())
        .or(host_identity)
    else {
        return cut_tokens(tokenizer, &points, covered, windowing, role_prefix);
    };
    // A cut is kept across scans as a spare entry (PM-93). Its key holds everything that
    // decides it but the text, of which it holds only the region from a little before the
    // first start a tail cut tries; a cut that read earlier text keeps the digest of what it
    // read before the region, checked on a hit. So a tail cut's lookup never reads the whole
    // rendering.
    let (kind, point, context_text) = match covered {
        None => (0u8, 0usize, ""),
        Some(Covered::Point(point)) => (1, point, ""),
        Some(Covered::Text(context)) => (2, 0, context),
    };
    let region = points.byte(match covered {
        Some(Covered::Point(point)) => {
            let search = cutter.search().expect("covered end");
            pre_truncation_start(
                points.len(),
                point,
                windowing.size,
                keep_last,
                f64::from(search.density.get()),
                cutter.prefix(),
                search.span.get().into(),
            )
            .saturating_sub(2 * usize::from(search.span.get()))
        }
        _ => 0,
    });
    let mut numbers: Vec<u8> = [
        windowing.size,
        windowing.overlap,
        keep_last.unwrap_or(0),
        windowing.most.unwrap_or(0),
        window_cut_flags(kind, defer_positions, keep_last, windowing.most),
        point,
        points.len(),
        text.len(),
    ]
    .iter()
    .flat_map(|n| (*n as u64).to_le_bytes())
    .collect();
    numbers.extend(serde_json::to_vec(&cutter).expect("numeric cutter plan"));
    points.whole_digest = (region == 0).then(digest);
    let region_digest = points
        .whole_digest
        .unwrap_or_else(|| text_digest(&text[region..]));
    let key = window_cut_key(
        identity,
        &numbers,
        context_text,
        &region_digest,
        role_prefix.map(|roles| roles.digest(text)),
    );
    let before = Cell::new(None);
    let read_before = |from: usize| {
        if let Some((_, key)) = before.get().filter(|(seen, _)| *seen == from) {
            return Some(key);
        }
        // `from` came from another rendering's `points.lowest`: if multi-byte UTF-8 alignment
        // differs before `region`, `from` may not lie on a character boundary in `text`.
        let slice = text.get(from..region)?;
        let key = cache::key("window-cut-read-v1", identity, &[&text_digest(slice)]);
        before.set(Some((from, key)));
        Some(key)
    };
    if let Some(kept) = cache::cut::<KeptCut>(&key) {
        if kept
            .before
            .is_none_or(|digest| read_before(kept.from) == Some(digest))
        {
            return Ok(kept.cut.clone());
        }
        // Bytes before the region differ: a miss, removed by identity so this cut is stored.
        cache::remove_cut(&key, &kept);
    }
    // Made with no entry held (a cut is stored if absent, never waited for), so its encodes can
    // run at once.
    let found = cut_tokens(tokenizer, &points, covered, windowing, role_prefix)?;
    let from = points.lowest.get();
    let kept = KeptCut {
        before: (from < region).then(|| {
            read_before(from).expect("points.lowest and region are UTF-8 boundaries of text")
        }),
        from,
        cut: found.clone(),
    };
    cache::store_cut_sized(&key, Arc::new(kept), |kept| kept.cut.cache_storage());
    Ok(found)
}

/// Locate the context in code points, or keep the context rendered on its own.
fn window_coverage<'a>(
    cutter: Cutter,
    coverage: Coverage<'a>,
    points: &Points<'_>,
) -> Result<Option<Covered<'a>>, TokenError> {
    Ok(match (cutter, coverage) {
        (Cutter::Prefix(_), Coverage::LastMessage(Context::Prefix(end)))
        | (Cutter::Framed(_), Coverage::LastTurn(end)) => {
            Some(Covered::Point(points.point_of(end)?))
        }
        (Cutter::Prefix(_), Coverage::LastMessage(Context::Text(context))) => {
            Some(Covered::Text(context))
        }
        (Cutter::Framed(_), _) => Some(Covered::Point(0)),
        _ => None,
    })
}

/// Preserve the plain cut's key. Role-prefixed cuts also depend on message boundaries.
fn window_cut_key(
    identity: cache::Key,
    numbers: &[u8],
    context: &str,
    region: &cache::Key,
    role_layout: Option<cache::Key>,
) -> cache::Key {
    let context = text_digest(context);
    match role_layout {
        Some(layout) => cache::key(
            "role-prefix-window-cut-v1",
            identity,
            &[numbers, &context, region, &layout],
        ),
        None => cache::key("window-cut-v2", identity, &[numbers, &context, region]),
    }
}

fn window_cut_flags(
    kind: u8,
    defer_positions: bool,
    keep_last: Option<usize>,
    most: Option<usize>,
) -> usize {
    usize::from(kind)
        | (usize::from(defer_positions) << 2)
        | (usize::from(keep_last.is_some()) << 3)
        | (usize::from(most.is_some()) << 4)
}

/// A window cut kept across scans (PM-93): the cut, the first byte of the rendering it read,
/// and, when that is before its key's region, the digest of the bytes from there to the region.
struct KeptCut {
    cut: CutResult,
    from: usize,
    before: Option<cache::Key>,
}

/// What a tail cut's coverage reads (S-E-57): the code point a prefix context ends at or the
/// last turn starts at, or a context rendered on its own.
#[derive(Clone, Copy)]
enum Covered<'a> {
    Point(usize),
    Text(&'a str),
}

/// The cut: its encodes come from the encoding and count caches (spare entries for 300 s,
/// PM-91, PM-92).
fn cut_tokens(
    tokenizer: &Arc<LocalTokenizer>,
    points: &Points<'_>,
    covered: Option<Covered<'_>>,
    windowing: TokenWindowing,
    role_prefix: Option<RolePrefixInput<'_>>,
) -> Result<CutResult, TokenError> {
    let TokenWindowing {
        cutter,
        size,
        overlap,
        keep_last,
        most,
    } = windowing;
    let (start, encoding, context_count) =
        if let (Some(search), Some(context)) = (cutter.search(), covered) {
            suffix_tail(tokenizer, points, context, windowing, search)?
        } else {
            let text = points.slice(0, points.len());
            let encoding = tokenizer
                .encode_cached_with_digest(text, true, || {
                    points.whole_digest.unwrap_or_else(|| text_digest(text))
                })
                .map(super::waited)?;
            (0, CandidateEncoding::from(encoding), 0)
        };
    let length = match cutter {
        Cutter::Framed(_) => encoding.len() - 2,
        _ => encoding.len(),
    };
    let (mut ranges, dropped) = cut(
        cutter,
        length,
        context_count,
        size,
        overlap,
        keep_last,
        most,
    )?;
    if let Some(most) = most
        && ranges.len() > most
    {
        return Err(TokenError::new(
            "size_limit",
            format!(
                "windows: at least {}, exceeding max_comprehension_items={most}",
                ranges.len()
            ),
        ));
    }
    let prefixes = if let Some(input) = role_prefix {
        role_prefix::apply_role_prefix(
            tokenizer,
            points,
            input,
            windowing,
            (start, dropped, &encoding),
            &mut ranges,
        )?
        .map(Arc::new)
    } else {
        None
    };
    let dropped = (start == 0).then_some(dropped);
    let (encoding, omitted, original_ids) = match encoding {
        CandidateEncoding::Placed {
            encoding,
            omitted,
            original_ids,
            ..
        } => (encoding, omitted, original_ids),
        CandidateEncoding::Ids(ids) => {
            return Ok(CutResult::Deferred(Arc::new(DeferredCut {
                cutter,
                ids,
                ranges,
                start,
                dropped,
                text_chars: points.len(),
                host_identity: points.host_identity,
                sent_ids_digest: OnceLock::new(),
                read_digest: OnceLock::new(),
                prefixes,
            })));
        }
    };
    for (a, b) in &mut ranges {
        *a -= omitted;
        *b -= omitted;
    }
    let windows = resolve_ranges(points, &encoding, start, cutter, &ranges);
    Ok(CutResult::Placed {
        cut: TokenCut {
            start,
            encoding,
            ranges,
            dropped,
            cutter,
            text_chars: points.len(),
            windows,
            omitted,
            original_ids,
            prefixes,
        },
        memos: Arc::default(),
    })
}

fn resolve_ranges(
    points: &Points<'_>,
    encoding: &Encoding,
    start: usize,
    cutter: Cutter,
    ranges: &[(usize, usize)],
) -> Arc<[WindowRange]> {
    ranges
        .iter()
        .map(|&(a, b)| {
            let chars = window_char_range(encoding, start, cutter, a, b);
            let bytes = (points.byte(chars.0), points.byte(chars.1));
            WindowRange { chars, bytes }
        })
        .collect()
}

/// The raw rows of a window classification (S-E-56).
#[must_use]
pub fn window_rows_value(rows: Vec<Vec<f64>>) -> crate::services::value::Value {
    use crate::services::json::Json;
    use crate::services::value::Place;
    use crate::services::value::Value;
    Value::Json(
        Json::Array(
            rows.into_iter()
                .map(|row| Json::Array(row.into_iter().map(Json::Float).collect()))
                .collect(),
        ),
        Place::Built,
    )
}

/// Checks the shared reply at settlement. Each reader checks its own head afterwards.
pub(crate) fn check_window_rows(
    value: &crate::services::value::Value,
    windows: usize,
) -> Result<(), String> {
    use crate::services::json::Json;
    use crate::services::value::Value;
    let Value::Json(Json::Array(rows), _) = value else {
        return Err("returned a window classification that is not lists of numbers".to_owned());
    };
    if rows.len() != windows {
        return Err(format!(
            "returned {} classifier results for {windows} windows",
            rows.len(),
        ));
    }
    for row in rows.iter() {
        let Json::Array(items) = row else {
            return Err("returned a classifier chunk without probabilities".to_owned());
        };
        if items.is_empty() {
            return Err("returned a classifier chunk without probabilities".to_owned());
        }
        for probability in items.iter() {
            match probability {
                Json::Float(p) if p.is_finite() => (),
                Json::Int(_) => (),
                Json::Float(_) | Json::NonFinite(_) => {
                    return Err("returned a Classifier probability outside [0, 1]".to_owned());
                }
                _ => {
                    return Err("returned a Classifier probability that is not a number".to_owned());
                }
            }
        }
    }
    Ok(())
}

/// Character windows of a rendering of `length` code points (S-E-55, S-E-57).
///
/// # Errors
///
/// `size_limit` past `most` windows.
pub fn char_windows(
    cutter: Cutter,
    length: usize,
    coverage: usize,
    size: usize,
    overlap: usize,
    most: Option<usize>,
) -> Result<Ranges, TokenError> {
    let (ranges, _) = cut(cutter, length, coverage, size, overlap, None, most)?;
    if let Some(most) = most
        && ranges.len() > most
    {
        return Err(TokenError::new(
            "size_limit",
            format!(
                "windows: at least {}, exceeding max_comprehension_items={most}",
                ranges.len()
            ),
        ));
    }
    Ok(ranges)
}

/// The byte of the rendering `text` where the last turn, from input message `turn` on
/// ([`last_turn`]), starts (S-E-59): where the segment map places the first rendered message
/// from there; for a rendering that marks no messages (JSON), the start of `turn_text`, the
/// rendering of the messages from `turn` alone, which must end the rendering. The whole
/// rendering when `turn` is 0.
///
/// # Errors
///
/// `configuration` when the last turn's own rendering does not end the rendering,
/// or the failure of `turn_text`.
pub fn last_turn_start(
    text: &str,
    map: &crate::template::segments::SegmentMap,
    turn: usize,
    turn_text: impl FnOnce() -> Result<String, TokenError>,
) -> Result<usize, TokenError> {
    if turn == 0 {
        return Ok(0);
    }
    if let Some(start) = map.rendered_from(turn, text.len()) {
        return Ok(start);
    }
    let turn_text = turn_text()?;
    if !text.ends_with(&turn_text) {
        let cut = crate::extension::cutter_name(Cutter::FRAMED_LAST_TURN).map_or_else(
            || "the last-turn cut".to_owned(),
            |name| format!("cutter {name}"),
        );
        return Err(TokenError::configuration(format!(
            "{cut} needs an input builder that renders the last turn as the end of the \
             conversation"
        )));
    }
    Ok(text.len() - turn_text.len())
}

/// The input message the last turn starts at (S-E-59): the last message when it is the
/// assistant's, otherwise the one after the last assistant message, or the first when none is
/// the assistant's. Its coverage starts where the rendering of the messages from there starts
/// (`SegmentMap::rendered_from`).
#[must_use]
pub fn last_turn(roles: &[&str]) -> usize {
    match roles.last() {
        None => 0,
        Some(&"assistant") => roles.len() - 1,
        Some(_) => roles
            .iter()
            .rposition(|role| *role == "assistant")
            .map_or(0, |at| at + 1),
    }
}
