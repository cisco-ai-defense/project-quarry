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

//! Where a made text came from (S-F-24, S-G-18): a text a transform, `strip`, `replace` or a
//! message's joined parts made has runs that say which range of which source each range of
//! it copied, so a span found in it is placed in the scanned conversation.

use crate::foundation::failure_type::FailureType;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::collections::HashSet;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;
use std::sync::OnceLock;

use crate::foundation::key_hash::KeyHasher;
use crate::foundation::span::InputText;
use crate::foundation::span::Precision;
use crate::services::value::Place;

use crate::extension::python::length;

/// The most runs one transformed unit keeps; a larger map is coarsened into whole runs.
pub const MAX_RUNS_PER_UNIT: usize = 512;

/// How a run maps its output range to its source range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// Character for character, or by interpolation when the lengths differ.
    Linear,
    /// As a whole: any offset inside it stands for the whole source range.
    Whole,
}

/// One run of a made text: its output range, the index of the source it read, that source's
/// range, and its kind; offsets in code points.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Run {
    /// Output start.
    pub out_start: usize,
    /// Output end.
    pub out_end: usize,
    /// The index of its source.
    pub source: usize,
    /// Source start.
    pub source_start: usize,
    /// Source end.
    pub source_end: usize,
    /// How it maps.
    pub kind: Kind,
}

impl Run {
    fn exact(&self) -> bool {
        self.out_end - self.out_start == self.source_end - self.source_start
    }
}

/// A run as a transformation returns it: `[out_start, out_end, source_start, source_end]`,
/// `whole` for a replacement mapped as a whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawRun {
    /// Output start.
    pub out_start: usize,
    /// Output end.
    pub out_end: usize,
    /// Source start.
    pub source_start: usize,
    /// Source end.
    pub source_end: usize,
    /// Whether it is a whole run.
    pub whole: bool,
}

/// A text of the scanned conversation, read from `start` of the text at `place`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct At {
    /// The place of the whole text.
    pub place: Place,
    /// The offset this origin starts at in that text.
    pub start: usize,
}

/// Where a text came from: a text of the conversation or a made one.
#[derive(Clone, Debug)]
pub enum Origin {
    /// A text of the conversation.
    At(At),
    /// A made text.
    Derived(Arc<Derived>),
}

impl PartialEq for Origin {
    fn eq(&self, other: &Origin) -> bool {
        match (self, other) {
            (Origin::At(a), Origin::At(b)) => a == b,
            (Origin::Derived(a), Origin::Derived(b)) => Arc::ptr_eq(a, b) || a == b,
            _ => false,
        }
    }
}

/// A text Quarry made and its sorted, non-overlapping source ranges. A joined item can
/// also mark an empty range for model input evidence.
#[derive(Clone, Debug)]
pub struct Derived {
    /// The text.
    pub text: crate::eval::value::TextBytes,
    /// The texts it read.
    pub sources: Vec<Origin>,
    /// The runs.
    pub runs: Vec<Run>,
    pub(crate) media: Vec<MediaRun>,
    identity: OnceLock<[u8; 32]>,
}

/// An output range that identifies a media part without character coordinates.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MediaRun {
    pub(crate) out: (usize, usize),
    pub(crate) message: usize,
    pub(crate) part: usize,
}

type Provenance<'a> = (Vec<(&'a Place, usize, usize)>, bool, Vec<(usize, usize)>);

// Derived's structural equality without retaining any rendered or source text.
struct OriginHasher(KeyHasher);

impl Hasher for OriginHasher {
    fn write(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    fn finish(&self) -> u64 {
        unreachable!("origin identities use the full digest")
    }
}

impl PartialEq for Derived {
    /// The same text made the same way from the same places, as each evaluation of one
    /// transform of one input makes it, so a span found in one is found in the other.
    fn eq(&self, other: &Derived) -> bool {
        if std::ptr::eq(self, other) {
            return true;
        }
        let mut stack = vec![(self, other)];
        let mut seen: Option<HashSet<(usize, usize)>> = None;
        while let Some((left, right)) = stack.pop() {
            if left.text != right.text
                || left.runs != right.runs
                || left.media != right.media
                || left.sources.len() != right.sources.len()
            {
                return false;
            }
            for (a, b) in left.sources.iter().zip(&right.sources) {
                match (a, b) {
                    (Origin::At(a), Origin::At(b)) => {
                        if a != b {
                            return false;
                        }
                    }
                    (Origin::Derived(a), Origin::Derived(b)) => {
                        if Arc::ptr_eq(a, b) {
                            continue;
                        }
                        let pair = (Arc::as_ptr(a) as usize, Arc::as_ptr(b) as usize);
                        if seen.get_or_insert_with(HashSet::new).insert(pair) {
                            stack.push((a, b));
                        }
                    }
                    _ => return false,
                }
            }
        }
        true
    }
}

/// How closely an end of a piece is known; ordered from the most precise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Close {
    Exact,
    Interpolated,
    Enclosing,
}

impl Close {
    fn precision(self) -> Precision {
        match self {
            Self::Exact => Precision::Exact,
            Self::Interpolated => Precision::Interpolated,
            Self::Enclosing => Precision::Enclosing,
        }
    }
}

/// A range of one text of the conversation and how closely its ends are known.
#[derive(Clone, Debug)]
pub(crate) struct Piece {
    at: At,
    low: usize,
    high: usize,
    low_close: Close,
    high_close: Close,
}

impl Piece {
    /// Message text can follow text of the same or next message in conversation order.
    fn follows(&self, previous: &Self) -> bool {
        let (Place::Message(index), Place::Message(prior)) = (&self.at.place, &previous.at.place)
        else {
            return false;
        };
        match index.checked_sub(*prior) {
            Some(0) => self.at.start + self.low >= previous.at.start + previous.high,
            Some(1) => true,
            _ => false,
        }
    }
}

/// Where a text of the conversation sits: its event position, field, rank among its item's
/// texts and the input item of section text (S-D-27, S-G-18).
#[derive(Clone, Debug)]
pub struct Located {
    /// The event position.
    pub position: usize,
    /// The field.
    pub field: Arc<str>,
    /// The rank among its item's texts.
    pub rank: usize,
    /// The input item of input-section text.
    pub source: Option<Arc<InputText>>,
}

/// One located endpoint of a span summary.
#[derive(Clone)]
struct LocatedEnd {
    located: Located,
    offset: usize,
    close: Close,
}

impl LocatedEnd {
    fn cmp_point(&self, other: &Self) -> Ordering {
        (
            self.located
                .source
                .as_ref()
                .map(|source| (&*source.input, source.item.as_deref())),
            self.located.position,
            self.located.rank,
            self.offset,
        )
            .cmp(&(
                other
                    .located
                    .source
                    .as_ref()
                    .map(|source| (&*source.input, source.item.as_deref())),
                other.located.position,
                other.located.rank,
                other.offset,
            ))
    }
}

/// Composable summary of a non-empty sequence of located pieces for [`Derived::place`].
#[derive(Clone)]
struct SpanSummary {
    seq_first: LocatedEnd,
    seq_last: LocatedEnd,
    min_start: LocatedEnd,
    min_start_is_first: bool,
    max_end: LocatedEnd,
    max_end_is_last: bool,
    ordered: bool,
}

impl SpanSummary {
    fn single(
        located: Located,
        low: usize,
        high: usize,
        low_close: Close,
        high_close: Close,
    ) -> Self {
        let seq_first = LocatedEnd {
            located: located.clone(),
            offset: low,
            close: low_close,
        };
        let seq_last = LocatedEnd {
            located,
            offset: high,
            close: high_close,
        };
        Self {
            min_start: seq_first.clone(),
            min_start_is_first: true,
            max_end: seq_last.clone(),
            max_end_is_last: true,
            seq_first,
            seq_last,
            ordered: true,
        }
    }

    fn widen(&mut self, low_close: Close, high_close: Close) {
        self.seq_first.close = self.seq_first.close.max(low_close);
        self.seq_last.close = self.seq_last.close.max(high_close);
        if self.min_start_is_first {
            self.min_start.close = self.min_start.close.max(low_close);
        }
        if self.max_end_is_last {
            self.max_end.close = self.max_end.close.max(high_close);
        }
    }

    fn combine(self, right: Self) -> Self {
        let ordered = self.ordered
            && right.ordered
            && self.seq_last.cmp_point(&right.seq_first) != Ordering::Greater;
        let (min_start, min_start_is_first) =
            if right.min_start.cmp_point(&self.min_start) == Ordering::Less {
                (right.min_start, false)
            } else {
                (self.min_start, self.min_start_is_first)
            };
        let (max_end, max_end_is_last) =
            if right.max_end.cmp_point(&self.max_end) == Ordering::Greater {
                (right.max_end, right.max_end_is_last)
            } else {
                (self.max_end, false)
            };
        Self {
            seq_first: self.seq_first,
            seq_last: right.seq_last,
            min_start,
            min_start_is_first,
            max_end,
            max_end_is_last,
            ordered,
        }
    }
}

#[derive(Clone)]
enum PlaceOutcome {
    Empty,
    Unlocatable,
    Found(Box<SpanSummary>),
}

/// A placed span, before it becomes an [`crate::services::span::Span`].
#[derive(Clone, Debug)]
pub struct Placed {
    /// Where it starts.
    pub start: Located,
    /// Its start offset.
    pub start_offset: usize,
    /// Where it ends.
    pub end: Located,
    /// Its end offset.
    pub end_offset: usize,
    /// How it was placed.
    pub precision: Precision,
    /// The comparison offsets of an inexact span (S-G-18): where it was found, an exact end
    /// read as 0 for a start and the maximum for an end.
    pub compared: Option<(usize, usize)>,
    /// Whether its start and its end are each known exactly.
    pub exact_ends: (bool, bool),
}

#[derive(Default)]
struct EvidenceCollector {
    out: Vec<Piece>,
    seen: HashSet<(usize, usize, usize, Close, Close)>,
    emitted: HashSet<(Place, usize, usize, Precision)>,
    non_empty: HashMap<(usize, usize, usize), bool>,
}

impl Derived {
    /// A made text with one source and `runs` already checked.
    #[must_use]
    pub fn new(text: Arc<str>, sources: Vec<Origin>, runs: Vec<Run>) -> Derived {
        Self::with_text(text.into(), sources, runs)
    }

    pub(crate) fn with_text(
        text: crate::eval::value::TextBytes,
        sources: Vec<Origin>,
        runs: Vec<Run>,
    ) -> Derived {
        Derived {
            text,
            sources,
            runs,
            media: Vec::new(),
            identity: OnceLock::new(),
        }
    }

    /// The identity a span keeps to recognize the same made text when it is read again.
    pub(crate) fn identity(&self) -> &[u8; 32] {
        self.identity.get_or_init(|| {
            let identity = Self::identity_of(self.text.digest_ref(), &self.runs, &self.sources);
            if self.media.is_empty() {
                identity
            } else {
                let mut hash = OriginHasher(KeyHasher::new());
                hash.write(&identity);
                self.media.hash(&mut hash);
                hash.0.finish()
            }
        })
    }

    /// The identity of a rendering whose text can be hashed without assembling it.
    pub(crate) fn identity_of(
        text_digest: &[u8; 32],
        runs: &[Run],
        sources: &[Origin],
    ) -> [u8; 32] {
        let mut hash = OriginHasher(KeyHasher::new());
        hash.write(text_digest);
        runs.hash(&mut hash);
        sources.len().hash(&mut hash);
        for source in sources {
            match source {
                Origin::At(at) => {
                    hash.write_u8(0);
                    at.hash(&mut hash);
                    if let Some(cut) = at.place.cut_call() {
                        hash.write(cut.raw.digest_ref());
                    }
                }
                Origin::Derived(derived) => {
                    hash.write_u8(1);
                    hash.write(derived.identity());
                }
            }
        }
        hash.0.finish()
    }

    /// The first place of the conversation this text reads (Python's `home`), `None` for a
    /// text no source wrote.
    #[must_use]
    pub fn home(&self) -> Option<&Place> {
        match self.sources.iter().find(|source| {
            !matches!(
                source,
                Origin::At(At {
                    place: Place::Slice(Some(_)),
                    ..
                })
            )
        })? {
            Origin::At(at) => Some(&at.place),
            Origin::Derived(inner) => inner.home(),
        }
    }

    /// The runs whose output range meets `[start, end)`, in order.
    fn touched<const EVIDENCE: bool>(
        &self,
        start: usize,
        end: usize,
    ) -> impl Iterator<Item = &Run> {
        let first = self.runs.partition_point(|run| {
            if EVIDENCE {
                run.out_end < start
            } else {
                run.out_end <= start
            }
        });
        self.runs[first..]
            .iter()
            .take_while(move |run| run.out_start < end || (EVIDENCE && run.out_start == end))
            .filter(move |run| {
                if run.out_start == run.out_end {
                    EVIDENCE
                } else {
                    run.out_end > start && run.out_start < end
                }
            })
    }

    /// The direct sources touched by `[start, end)`, merged per source index in first-touched
    /// order.
    fn covered_runs<const EVIDENCE: bool>(
        &self,
        start: usize,
        end: usize,
    ) -> Vec<(usize, [usize; 2], [Close; 2])> {
        let mut covered: Vec<(usize, [usize; 2], [Close; 2])> = Vec::new();
        let mut index: HashMap<usize, usize> = HashMap::new();
        for run in self.touched::<EVIDENCE>(start, end) {
            let (low, high, low_close, high_close) = if EVIDENCE && run.out_start == run.out_end {
                (0, 0, Close::Exact, Close::Exact)
            } else {
                let (low, low_close) = mapped(run, start.max(run.out_start), false);
                let (high, high_close) = mapped(run, end.min(run.out_end), true);
                (low, high, low_close, high_close)
            };
            match index.entry(run.source) {
                std::collections::hash_map::Entry::Occupied(at) => {
                    let entry = &mut covered[*at.get()];
                    entry.1[1] = high;
                    entry.2[1] = high_close;
                }
                std::collections::hash_map::Entry::Vacant(at) => {
                    at.insert(covered.len());
                    covered.push((run.source, [low, high], [low_close, high_close]));
                }
            }
        }
        covered
    }

    /// Fast path when `[start, end)` lies inside a single exact linear run pointing directly
    /// to a conversation text.
    fn single_exact_at<const EVIDENCE: bool>(&self, start: usize, end: usize) -> Option<Piece> {
        let mut touched = self.touched::<EVIDENCE>(start, end);
        let run = touched.next()?;
        if run.kind == Kind::Linear
            && run.out_start <= start
            && start < end
            && end <= run.out_end
            && run.exact()
            && (!EVIDENCE || touched.next().is_none())
            && let Origin::At(at) = &self.sources[run.source]
        {
            let shift = |offset: usize| offset + run.source_start - run.out_start;
            return Some(Piece {
                at: at.clone(),
                low: shift(start),
                high: shift(end),
                low_close: Close::Exact,
                high_close: Close::Exact,
            });
        }
        None
    }

    fn has_evidence_pieces(
        &self,
        start: usize,
        end: usize,
        memo: &mut HashMap<(usize, usize, usize), bool>,
    ) -> bool {
        let key = (std::ptr::from_ref(self) as usize, start, end);
        if let Some(&cached) = memo.get(&key) {
            return cached;
        }
        let non_empty =
            self.covered_runs::<true>(start, end)
                .into_iter()
                .any(|(source, [low, high], _)| match &self.sources[source] {
                    Origin::At(_) => true,
                    Origin::Derived(inner) => inner.has_evidence_pieces(low, high, memo),
                });
        memo.insert(key, non_empty);
        non_empty
    }

    fn collect_evidence_pieces(
        &self,
        start: usize,
        end: usize,
        outer_low: Close,
        outer_high: Close,
        state: &mut EvidenceCollector,
    ) {
        if !state.seen.insert((
            std::ptr::from_ref(self) as usize,
            start,
            end,
            outer_low,
            outer_high,
        )) {
            return;
        }
        let covered = self.covered_runs::<true>(start, end);
        let entry_has_pieces =
            |(source, [low, high], _): &(usize, [usize; 2], [Close; 2]),
             memo: &mut HashMap<(usize, usize, usize), bool>| match &self.sources
                [*source]
            {
                Origin::At(_) => true,
                Origin::Derived(inner) => inner.has_evidence_pieces(*low, *high, memo),
            };
        let Some(first) = covered
            .iter()
            .position(|entry| entry_has_pieces(entry, &mut state.non_empty))
        else {
            return;
        };
        let last = covered
            .iter()
            .rposition(|entry| entry_has_pieces(entry, &mut state.non_empty))
            .unwrap_or(first);
        for (offset, (source, [low, high], [low_close, high_close])) in covered
            .into_iter()
            .skip(first)
            .take(last - first + 1)
            .enumerate()
        {
            let position = first + offset;
            let child_low = if position == first {
                low_close.max(outer_low)
            } else {
                low_close
            };
            let child_high = if position == last {
                high_close.max(outer_high)
            } else {
                high_close
            };
            match &self.sources[source] {
                Origin::At(at) => {
                    let precision = child_low.max(child_high).precision();
                    if state.emitted.insert((
                        at.place.clone(),
                        at.start + low,
                        at.start + high,
                        precision,
                    )) {
                        state.out.push(Piece {
                            at: at.clone(),
                            low,
                            high,
                            low_close: child_low,
                            high_close: child_high,
                        });
                    }
                }
                Origin::Derived(inner) => {
                    inner.collect_evidence_pieces(low, high, child_low, child_high, state);
                }
            }
        }
    }

    /// The placed ranges and the precision of each range's less precise end.
    pub(crate) fn pieces_with_precision<F, T>(
        &self,
        start: usize,
        end: usize,
        locate: F,
    ) -> impl Iterator<Item = (T, usize, usize, Precision)> + use<F, T>
    where
        F: Fn(&Place) -> Option<T>,
    {
        self.evidence_pieces(start, end)
            .into_iter()
            .filter_map(move |piece| {
                let found = locate(&piece.at.place)?;
                Some((
                    found,
                    piece.at.start + piece.low,
                    piece.at.start + piece.high,
                    piece.low_close.max(piece.high_close).precision(),
                ))
            })
    }

    fn evidence_pieces(&self, start: usize, end: usize) -> Vec<Piece> {
        if let Some(piece) = self.single_exact_at::<true>(start, end) {
            return vec![piece];
        }
        let mut state = EvidenceCollector::default();
        self.collect_evidence_pieces(start, end, Close::Exact, Close::Exact, &mut state);
        state.out
    }

    /// One range for each run of adjacent message text in a rendered window, and one
    /// for each other piece. The group's precision comes from its two outer endpoints.
    pub(crate) fn grouped_pieces<F, T>(
        &self,
        start: usize,
        end: usize,
        locate: F,
    ) -> impl Iterator<Item = (T, usize, usize, Precision)> + use<F, T>
    where
        F: Fn(&Place, &Place) -> Option<T>,
    {
        let mut pieces = self.evidence_pieces(start, end).into_iter().peekable();
        std::iter::from_fn(move || {
            loop {
                let first = pieces.next()?;
                let mut last = None;
                while let Some(next) =
                    pieces.next_if(|piece| piece.follows(last.as_ref().unwrap_or(&first)))
                {
                    last = Some(next);
                }
                let last = last.as_ref().unwrap_or(&first);
                if let Some(found) = locate(&first.at.place, &last.at.place) {
                    return Some((
                        found,
                        first.at.start + first.low,
                        last.at.start + last.high,
                        first.low_close.max(last.high_close).precision(),
                    ));
                }
            }
        })
    }

    fn summarize_place(
        &self,
        start: usize,
        end: usize,
        locate: &dyn Fn(&Place) -> Option<Located>,
        memo: &mut HashMap<(usize, usize, usize), PlaceOutcome>,
    ) -> PlaceOutcome {
        let key = (std::ptr::from_ref(self) as usize, start, end);
        if let Some(cached) = memo.get(&key) {
            return cached.clone();
        }
        let mut combined = PlaceOutcome::Empty;
        for (source, [low, high], [low_close, high_close]) in self.covered_runs::<false>(start, end)
        {
            let next = match &self.sources[source] {
                Origin::At(at) => match locate(&at.place) {
                    Some(found) => PlaceOutcome::Found(Box::new(SpanSummary::single(
                        found,
                        at.start + low,
                        at.start + high,
                        low_close,
                        high_close,
                    ))),
                    None => PlaceOutcome::Unlocatable,
                },
                Origin::Derived(inner) => match inner.summarize_place(low, high, locate, memo) {
                    PlaceOutcome::Found(mut summary) => {
                        summary.widen(low_close, high_close);
                        PlaceOutcome::Found(summary)
                    }
                    other => other,
                },
            };
            combined = match (combined, next) {
                (PlaceOutcome::Unlocatable, _) | (_, PlaceOutcome::Unlocatable) => {
                    memo.insert(key, PlaceOutcome::Unlocatable);
                    return PlaceOutcome::Unlocatable;
                }
                (PlaceOutcome::Empty, other) | (other, PlaceOutcome::Empty) => other,
                (PlaceOutcome::Found(left), PlaceOutcome::Found(right)) => {
                    PlaceOutcome::Found(Box::new(left.combine(*right)))
                }
            };
        }
        memo.insert(key, combined.clone());
        combined
    }

    /// The span of the conversation `text[start..end]` covers (Python's `span` with
    /// `_found_in`): from the first place it covers to the last in conversation order,
    /// enclosing when it reads its places out of order; `None` for text no source wrote or
    /// for a range whose places `locate` cannot place.
    pub fn place(
        &self,
        start: usize,
        end: usize,
        locate: &dyn Fn(&Place) -> Option<Located>,
    ) -> Option<Placed> {
        if let Some(piece) = self.single_exact_at::<false>(start, end) {
            let found = locate(&piece.at.place)?;
            return Some(Placed {
                start_offset: piece.at.start + piece.low,
                end_offset: piece.at.start + piece.high,
                start: found.clone(),
                end: found,
                precision: Precision::Exact,
                compared: None,
                exact_ends: (true, true),
            });
        }
        let mut memo = HashMap::new();
        let PlaceOutcome::Found(summary) = self.summarize_place(start, end, locate, &mut memo)
        else {
            return None;
        };
        let (first, last) = if summary.ordered {
            (summary.seq_first, summary.seq_last)
        } else {
            (summary.min_start, summary.max_end)
        };
        let start_exact = first.close == Close::Exact;
        let end_exact = last.close == Close::Exact;
        let precision = if summary.ordered {
            first.close.max(last.close).precision()
        } else {
            Precision::Enclosing
        };
        // A string match keeps its own offsets in this text, as Quarry's `_found`
        // does for a span with no `_found_at`: matches that map to one range stay apart.
        let compared = (precision != Precision::Exact).then_some((
            if start_exact { 0 } else { start },
            if end_exact { usize::MAX } else { end },
        ));
        Some(Placed {
            start_offset: first.offset,
            end_offset: last.offset,
            start: first.located,
            end: last.located,
            precision,
            compared,
            exact_ends: (start_exact, end_exact),
        })
    }

    /// Exact source intervals and media part identities for exported span ranges.
    pub(crate) fn provenance(
        &self,
        start: usize,
        end: usize,
    ) -> Result<Provenance<'_>, crate::foundation::fault::Fault> {
        // Most spans lie in one continuous run, including through a chain of transforms.
        // The general walk handles gaps, media, and chains long enough to poll.
        let mut direct = self;
        let (mut low, mut high) = (start, end);
        for _ in 0..255 {
            if !direct.media.is_empty() || low >= high {
                break;
            }
            let Some(run) = direct.touched::<false>(low, high).next() else {
                break;
            };
            if run.out_start > low || run.out_end < high {
                break;
            }
            low = mapped(run, low, false).0;
            high = mapped(run, high, true).0;
            match &direct.sources[run.source] {
                Origin::At(at) => {
                    let ranges = if low < high && matches!(at.place, Place::Message(_)) {
                        vec![(&at.place, at.start + low, at.start + high)]
                    } else {
                        Vec::new()
                    };
                    return Ok((ranges, false, Vec::new()));
                }
                Origin::Derived(inner) => direct = inner,
            }
        }
        let mut work = vec![(self, start, end)];
        let mut seen = HashSet::new();
        let mut ranges = Vec::new();
        let mut unmapped = false;
        let mut parts = Vec::new();
        let mut charged = 0_usize;
        let watch = crate::pattern::interrupt::binding_watch();
        while let Some((derived, start, end)) = work.pop() {
            if !seen.insert((std::ptr::from_ref(derived), start, end)) {
                continue;
            }
            let mut coverage = Vec::new();
            for run in derived.touched::<false>(start, end) {
                charged += 1;
                if charged > 32_768 {
                    return Err(crate::foundation::fault::Fault::error(
                        FailureType::SizeLimit,
                        "span source ranges exceed the projection limit",
                    ));
                }
                if charged.is_multiple_of(256)
                    && let Some(fault) = watch
                        .as_deref()
                        .and_then(crate::services::stop::StopView::stopped)
                {
                    return Err(fault);
                }
                let low = start.max(run.out_start);
                let high = end.min(run.out_end);
                coverage.push((low, high));
                let low = mapped(run, low, false).0;
                let high = mapped(run, high, true).0;
                match &derived.sources[run.source] {
                    Origin::At(at) => ranges.push((&at.place, at.start + low, at.start + high)),
                    Origin::Derived(inner) => work.push((inner, low, high)),
                }
            }
            let first_media = derived.media.partition_point(|run| run.out.1 <= start);
            for run in &derived.media[first_media..] {
                if run.out.0 >= end {
                    break;
                }
                coverage.push((start.max(run.out.0), end.min(run.out.1)));
                parts.push((run.message, run.part));
            }
            if !unmapped {
                if !derived.media.is_empty() {
                    coverage.sort_unstable();
                }
                let mut covered = start;
                for (low, high) in coverage {
                    if low > covered {
                        unmapped = true;
                        break;
                    }
                    covered = covered.max(high);
                }
                unmapped |= covered < end;
            }
        }
        parts.sort_unstable();
        parts.dedup();
        // Project ranges in conversation order and combine only actually overlapping ranges.
        ranges.retain(|(place, low, high)| matches!(place, Place::Message(_)) && low < high);
        ranges.sort_unstable_by_key(|(place, start, end)| match place {
            Place::Message(index) => (*index, *start, *end),
            _ => unreachable!("only chat messages are projected"),
        });
        Ok((ranges, unmapped, parts))
    }

    /// Where `text[start..end]` starts, in the source its first character reads, and ends, in
    /// the one its last character reads, each the offset a match found in that source itself
    /// has there (Python's `found_at`), as for a model's range of an input rendered from
    /// several texts; `None` for a range that reads no source.
    #[must_use]
    pub fn found_at(&self, start: usize, end: usize) -> Option<(usize, usize)> {
        let ((_, low), (_, high)) = self.source_ends(start, end)?;
        Some((low, high))
    }

    /// The direct source and its offset at each end of a made text's range.
    #[must_use]
    pub fn source_ends(
        &self,
        start: usize,
        end: usize,
    ) -> Option<((usize, usize), (usize, usize))> {
        let mut touched = self.touched::<false>(start, end);
        let first = touched.next()?;
        let last = touched.last().unwrap_or(first);
        Some((
            (
                first.source,
                mapped(first, start.max(first.out_start), false).0,
            ),
            (last.source, mapped(last, end.min(last.out_end), true).0),
        ))
    }

    /// The direct sources read by the runs touching this range.
    pub fn sources_in(&self, start: usize, end: usize) -> impl Iterator<Item = &Origin> {
        self.touched::<false>(start, end)
            .map(|run| &self.sources[run.source])
    }
}

/// Where offset `at` of a run's output, as a span's start or its end, lies in the run's
/// source, and how closely (Python's `_mapped`).
fn mapped(run: &Run, at: usize, end: bool) -> (usize, Close) {
    let edge = if end {
        run.source_end
    } else {
        run.source_start
    };
    if run.source_start == run.source_end {
        return (edge, Close::Enclosing);
    }
    if at == if end { run.out_end } else { run.out_start } {
        return (edge, Close::Exact);
    }
    if run.kind == Kind::Whole {
        return (edge, Close::Enclosing);
    }
    let out_length = run.out_end - run.out_start;
    let source_length = run.source_end - run.source_start;
    if out_length == source_length {
        return (run.source_start + at - run.out_start, Close::Exact);
    }
    let scaled = (at - run.out_start) * source_length;
    let offset = if end {
        scaled.div_ceil(out_length)
    } else {
        scaled / out_length
    };
    (run.source_start + offset, Close::Interpolated)
}

/// The map of a text of `text_length` characters a transformation made from one unit of
/// `source_length` characters (Python's `checked_map`): runs covering the text in order,
/// source ranges in order inside the unit, adjacent exact linear runs merged, and a map of
/// more than [`MAX_RUNS_PER_UNIT`] runs coarsened into whole runs. `None` maps the whole text
/// to the whole unit.
///
/// # Errors
///
/// The message Quarry gives a map that breaks the rule.
pub fn checked_map(
    text_length: usize,
    source_length: usize,
    runs: Option<&[RawRun]>,
) -> Result<Vec<Run>, &'static str> {
    let whole;
    let runs = if let Some(runs) = runs {
        runs
    } else {
        whole = if text_length > 0 {
            vec![RawRun {
                out_start: 0,
                out_end: text_length,
                source_start: 0,
                source_end: source_length,
                whole: true,
            }]
        } else {
            Vec::new()
        };
        &whole
    };
    let mut checked: Vec<Run> = Vec::new();
    for run in runs {
        let expected = checked.last().map_or(0, |last| last.out_end);
        if run.out_start != expected || !(run.out_start < run.out_end && run.out_end <= text_length)
        {
            return Err("runs that do not cover its text in order without overlap");
        }
        if !(run.source_start <= run.source_end && run.source_end <= source_length) {
            return Err("a run outside the part it read");
        }
        if checked
            .last()
            .is_some_and(|last| run.source_start < last.source_end)
        {
            return Err("runs whose source ranges move back or overlap");
        }
        if run.source_start == run.source_end && source_length > 0 {
            return Err("a run that reads no character of a part with text");
        }
        let kind = if run.whole { Kind::Whole } else { Kind::Linear };
        if let Some(last) = checked.last_mut()
            && kind == Kind::Linear
            && last.kind == Kind::Linear
            && last.exact()
            && run.out_end - run.out_start == run.source_end - run.source_start
            && last.source_end == run.source_start
        {
            last.out_end = run.out_end;
            last.source_end = run.source_end;
            continue;
        }
        checked.push(Run {
            out_start: run.out_start,
            out_end: run.out_end,
            source: 0,
            source_start: run.source_start,
            source_end: run.source_end,
            kind,
        });
    }
    if checked.last().map_or(0, |last| last.out_end) != text_length {
        return Err("runs that do not cover its text");
    }
    if checked.len() > MAX_RUNS_PER_UNIT {
        let size = checked.len().div_ceil(MAX_RUNS_PER_UNIT);
        checked = checked
            .chunks(size)
            .map(|group| {
                if group.len() == 1 {
                    group[0]
                } else {
                    Run {
                        out_start: group[0].out_start,
                        out_end: group[group.len() - 1].out_end,
                        source: 0,
                        source_start: group[0].source_start,
                        source_end: group[group.len() - 1].source_end,
                        kind: Kind::Whole,
                    }
                }
            })
            .collect();
    }
    Ok(checked)
}

/// The identity map of a text of `length` characters.
#[must_use]
pub fn identity(length: usize) -> Vec<Run> {
    if length == 0 {
        return Vec::new();
    }
    vec![Run {
        out_start: 0,
        out_end: length,
        source: 0,
        source_start: 0,
        source_end: length,
        kind: Kind::Linear,
    }]
}

/// The origin of `piece`, already sliced from characters `start..end` of the text at `origin`.
#[must_use]
pub fn excerpt(origin: &Origin, piece: &Arc<str>, start: usize, end: usize) -> Origin {
    match origin {
        Origin::At(at) => Origin::At(At {
            place: at.place.clone(),
            start: at.start + start,
        }),
        Origin::Derived(_) => {
            let runs = if end > start {
                vec![Run {
                    out_start: 0,
                    out_end: end - start,
                    source: 0,
                    source_start: start,
                    source_end: end,
                    kind: Kind::Linear,
                }]
            } else {
                Vec::new()
            };
            Origin::Derived(Arc::new(Derived::new(
                Arc::clone(piece),
                vec![origin.clone()],
                runs,
            )))
        }
    }
}

/// The origin of texts written one after another, each exactly at its origin, `None` for a
/// piece that came from no source (Python's `joined`).
#[must_use]
pub fn joined(pieces: &[(Arc<str>, Option<Origin>)]) -> Derived {
    let mut text = String::with_capacity(pieces.iter().map(|(piece, _)| piece.len()).sum());
    let mut sources = Vec::new();
    let mut runs = Vec::new();
    let mut part_ends = Vec::with_capacity(pieces.len());
    let mut offset = 0;
    for (piece, origin) in pieces {
        let length = length(piece);
        if let Some(origin) = origin {
            if length > 0
                || matches!(
                    origin,
                    Origin::At(At {
                        place: Place::Slice(Some(_)),
                        ..
                    })
                )
            {
                runs.push(Run {
                    out_start: offset,
                    out_end: offset + length,
                    source: sources.len(),
                    source_start: 0,
                    source_end: length,
                    kind: Kind::Linear,
                });
            }
            sources.push(origin.clone());
        }
        text.push_str(piece);
        part_ends.push(text.len());
        offset += length;
    }
    Derived::with_text(
        crate::eval::value::TextBytes::joined(text, part_ends),
        sources,
        runs,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(out: (usize, usize), source: (usize, usize), whole: bool) -> RawRun {
        RawRun {
            out_start: out.0,
            out_end: out.1,
            source_start: source.0,
            source_end: source.1,
            whole,
        }
    }

    #[test]
    fn checked_maps_merge_exact_runs_and_reject_broken_ones() {
        let merged = checked_map(
            6,
            6,
            Some(&[raw((0, 3), (0, 3), false), raw((3, 6), (3, 6), false)]),
        )
        .expect("a map");
        assert_eq!(merged, identity(6));
        assert_eq!(
            checked_map(4, 6, Some(&[raw((0, 3), (0, 3), false)])),
            Err("runs that do not cover its text")
        );
        assert_eq!(
            checked_map(
                4,
                6,
                Some(&[raw((0, 2), (2, 4), false), raw((2, 4), (0, 2), false)])
            ),
            Err("runs whose source ranges move back or overlap")
        );
    }

    #[test]
    fn a_map_of_too_many_runs_is_coarsened_into_whole_runs() {
        let runs: Vec<RawRun> = (0..1030)
            .map(|at| raw((at, at + 1), (2 * at, 2 * at + 2), true))
            .collect();
        let checked = checked_map(1030, 2060, Some(&runs)).expect("a map");
        // Groups of ceil(1030 / 512) = 3 runs, as Quarry's `_checked_map_length`.
        assert_eq!(checked.len(), 344);
        assert_eq!(checked[0].out_end, 3);
        assert_eq!(checked[0].source_end, 6);
        assert!(checked.iter().all(|run| run.kind == Kind::Whole));
    }

    #[test]
    fn a_match_in_a_whole_run_is_placed_at_the_whole_source_range() {
        let source = Origin::At(At {
            place: Place::Message(1),
            start: 0,
        });
        // "x " kept, a 25-character segment decoded to 21 characters, " y" kept.
        let runs = checked_map(
            25,
            31,
            Some(&[
                raw((0, 2), (0, 2), false),
                raw((2, 23), (2, 29), true),
                raw((23, 25), (29, 31), false),
            ]),
        )
        .expect("a map");
        let derived = Derived::new(Arc::from("x How to hack a system? y"), vec![source], runs);
        let locate = |_: &Place| {
            Some(Located {
                position: 1,
                field: Arc::from(""),
                rank: 0,
                source: None,
            })
        };
        let placed = derived.place(9, 13, &locate).expect("placed");
        assert_eq!((placed.start_offset, placed.end_offset), (2, 29));
        assert_eq!(placed.precision, Precision::Enclosing);
        // Two matches placed at one range stay apart by where each was found (S-G-18).
        assert_eq!(placed.compared, Some((9, 13)));
        let other = derived.place(14, 18, &locate).expect("placed");
        assert_eq!((other.start_offset, other.end_offset), (2, 29));
        assert_eq!(other.compared, Some((14, 18)));
        // An exact start reads 0, before every offset found in the run it starts.
        let across = derived.place(1, 5, &locate).expect("placed");
        assert_eq!(across.compared, Some((0, 5)));
        let kept = derived.place(0, 1, &locate).expect("placed");
        assert_eq!((kept.start_offset, kept.end_offset), (0, 1));
        assert_eq!(kept.precision, Precision::Exact);
    }

    #[test]
    fn derived_dag_place_stays_linear_and_keeps_out_of_order_min() {
        let depth = 14;
        let mut current = Origin::At(At {
            place: Place::Message(0),
            start: 0,
        });
        for _ in 0..depth {
            let joined = Arc::new(joined(&[
                (Arc::from("a"), Some(current.clone())),
                (Arc::from("a"), Some(current)),
            ]));
            let replaced = Derived::new(
                Arc::from("a"),
                vec![Origin::Derived(joined)],
                vec![Run {
                    out_start: 0,
                    out_end: 1,
                    source: 0,
                    source_start: 0,
                    source_end: 2,
                    kind: Kind::Whole,
                }],
            );
            current = Origin::Derived(Arc::new(replaced));
        }
        let Origin::Derived(dag) = current else {
            unreachable!("depth > 0")
        };

        let locate_calls = std::cell::Cell::new(0usize);
        let locate = |place: &Place| {
            locate_calls.set(locate_calls.get() + 1);
            match place {
                Place::Message(position) => Some(Located {
                    position: *position,
                    field: Arc::from(""),
                    rank: 0,
                    source: None,
                }),
                _ => None,
            }
        };
        let placed = dag.place(0, 1, &locate).expect("placed");
        assert_eq!((placed.start_offset, placed.end_offset), (0, 1));
        assert_eq!(placed.precision, Precision::Enclosing);
        assert_eq!(placed.exact_ends, (true, true));
        assert!(
            locate_calls.get() <= 4,
            "expected linear locate calls on depth-{depth} DAG, got {}",
            locate_calls.get()
        );

        let unlocatable_calls = std::cell::Cell::new(0usize);
        assert!(
            dag.place(0, 1, &|_| {
                unlocatable_calls.set(unlocatable_calls.get() + 1);
                None
            })
            .is_none()
        );
        assert_eq!(unlocatable_calls.get(), 1);

        // Unordered pieces whose outer run widens only the first piece must keep an earlier
        // minimum start located at a later index with its own exact closeness.
        let swapped = Arc::new(joined(&[
            (
                Arc::from("a"),
                Some(Origin::At(At {
                    place: Place::Message(2),
                    start: 0,
                })),
            ),
            (
                Arc::from("b"),
                Some(Origin::At(At {
                    place: Place::Message(1),
                    start: 0,
                })),
            ),
        ]));
        let wrapped = Derived::new(
            Arc::from("ab"),
            vec![Origin::Derived(swapped)],
            vec![Run {
                out_start: 0,
                out_end: 2,
                source: 0,
                source_start: 0,
                source_end: 2,
                kind: Kind::Whole,
            }],
        );
        let out_of_order = wrapped.place(1, 2, &locate).expect("placed");
        assert_eq!(
            (out_of_order.start.position, out_of_order.end.position),
            (1, 2)
        );
        assert_eq!(out_of_order.precision, Precision::Enclosing);
        assert_eq!(out_of_order.exact_ends, (true, true));
    }
}
