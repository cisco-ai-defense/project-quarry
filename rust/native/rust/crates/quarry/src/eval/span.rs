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

//! Spans and collections (S-A-21, S-D-27, S-G-16 to S-G-19, S-G-33): the span value, its
//! JSON form, the spans algebra (`union`, `outermost`, `inside`) and the collection a rule's
//! `collect:` returns.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::convert::Infallible;
use std::sync::Arc;

use serde_json::Map;
use serde_json::Value as J;
use serde_json::json;

use crate::foundation::span::InputText;
use crate::foundation::span::Invalid;
use crate::foundation::span::Precision;
use crate::foundation::span::Score;
use crate::services::span::Span;

impl PartialEq for Span {
    /// Equality of the public fields (S-G-18).
    fn eq(&self, other: &Span) -> bool {
        self.same_range(other) && self.score == other.score
    }
}

/// What tells two spans apart in the algebra, which keeps one of them: every public field but
/// the score.
type RangeKey<'a> = (
    usize,
    &'a str,
    usize,
    usize,
    usize,
    &'a str,
    Precision,
    Option<&'a str>,
    Option<&'a InputText>,
    Option<(usize, usize)>,
);

impl Span {
    /// For an inexact span found in a made text, the offsets that tell it apart from other
    /// matches placed at the same range: an exact start reads 0 and an exact end
    /// `usize::MAX` (S-G-18).
    #[must_use]
    pub fn compared(&self) -> Option<(usize, usize)> {
        self.compared
    }

    /// `Span(position, field, start, end, end_position=position, end_field=field)` of an exact
    /// match.
    ///
    /// # Errors
    ///
    /// `ValueError` when a span inside one text does not end after it starts (except `(0, 0)`
    /// for an empty text), or a span across texts ends at an earlier position.
    pub fn new(
        position: usize,
        field: &str,
        start: usize,
        end: usize,
        end_position: Option<usize>,
        end_field: Option<&str>,
    ) -> Result<Span, Invalid> {
        let end_position = end_position.unwrap_or(position);
        let end_field = end_field.unwrap_or(field);
        if end_position < position {
            return Err(Invalid::Value(
                "span must end at a later position than it starts",
            ));
        }
        if end_position == position && end_field == field && end <= start && (start, end) != (0, 0)
        {
            return Err(Invalid::Value("span end must be greater than start"));
        }
        Ok(Span {
            position,
            field: Arc::from(field),
            start,
            end,
            score: None,
            end_position,
            end_field: Arc::from(end_field),
            precision: Precision::Exact,
            label: None,
            source: None,
            rank: 0,
            end_rank: 0,
            whole: false,
            found: None,
            chars_dropped: 0,
            compared: None,
            provenance: None,
        })
    }

    /// An exact match in one text, ranked `rank` among its item's texts.
    #[must_use]
    pub(crate) fn exact(
        position: usize,
        field: Arc<str>,
        rank: usize,
        start: usize,
        end: usize,
    ) -> Span {
        Span {
            position,
            end_field: Arc::clone(&field),
            field,
            start,
            end,
            score: None,
            end_position: position,
            precision: Precision::Exact,
            label: None,
            source: None,
            rank,
            end_rank: rank,
            whole: false,
            found: None,
            chars_dropped: 0,
            compared: None,
            provenance: None,
        }
    }

    /// Whether the public fields other than the score are equal: one range of the algebra.
    fn same_range(&self, other: &Span) -> bool {
        #[cfg(feature = "fakes")]
        crate::services::work::record(crate::services::work::Work::UnionItem, 1);
        self.position == other.position
            && self.field == other.field
            && self.start == other.start
            && self.end == other.end
            && self.end_position == other.end_position
            && self.end_field == other.end_field
            && self.precision == other.precision
            && self.label == other.label
            && self.source == other.source
            && self.compared == other.compared
    }

    fn range_key(&self) -> RangeKey<'_> {
        #[cfg(feature = "fakes")]
        crate::services::work::record(crate::services::work::Work::UnionItem, 1);
        (
            self.position,
            &self.field,
            self.start,
            self.end,
            self.end_position,
            &self.end_field,
            self.precision,
            self.label.as_deref(),
            self.source.as_deref(),
            self.compared,
        )
    }

    pub(crate) fn across(&self) -> bool {
        self.end_position != self.position || self.end_field != self.field
    }

    /// `to_dict()` (S-G-18): `position`, `field`, `start`, `end` always; the end only across
    /// texts, `score` and `label` when set, `precision` when not exact.
    #[must_use]
    pub fn to_json(&self) -> J {
        self.write_json::<false>()
    }

    fn write_json<const INCLUDE_PROVENANCE: bool>(&self) -> J {
        let mut out = Map::new();
        out.insert("position".into(), json!(self.position));
        out.insert("field".into(), json!(&*self.field));
        out.insert("start".into(), json!(self.start));
        out.insert("end".into(), json!(self.end));
        if self.across() {
            out.insert("end_position".into(), json!(self.end_position));
            out.insert("end_field".into(), json!(&*self.end_field));
        }
        if let Some(score) = self.score {
            out.insert("score".into(), score.to_json());
        }
        if self.precision != Precision::Exact {
            out.insert("precision".into(), json!(self.precision.name()));
        }
        if let Some(label) = &self.label {
            out.insert("label".into(), json!(&**label));
        }
        if let Some(found) = &self.found {
            out.insert(
                "found_in".into(),
                json!({"message_index": found.message_index, "start": found.start, "end": found.end}),
            );
        }
        if let Some(source) = &self.source {
            let mut written = Map::new();
            written.insert("input".into(), json!(&*source.input));
            if let Some(item) = &source.item {
                written.insert("item".into(), json!(&**item));
            }
            out.insert("source".into(), J::Object(written));
        }
        if INCLUDE_PROVENANCE && let Some(origin) = &self.provenance {
            out.insert("message_index".into(), json!(origin.message_index));
            if origin.end_message_index != origin.message_index {
                out.insert("end_message_index".into(), json!(origin.end_message_index));
            }
            if !origin.source_ranges.is_empty() {
                out.insert("source_ranges".into(), json!(origin.source_ranges));
            }
            if origin.source_unmapped {
                out.insert("source_unmapped".into(), J::Bool(true));
            }
            if !origin.source_parts.is_empty() {
                out.insert("source_parts".into(), json!(origin.source_parts));
            }
        }
        J::Object(out)
    }

    /// Conversation order (S-D-27): position, the field's rank, start point, end point; the
    /// points of inexact spans placed at one range follow where each was found (S-G-18).
    #[must_use]
    pub(crate) fn order(&self, other: &Span) -> Ordering {
        #[cfg(feature = "fakes")]
        crate::services::work::record(crate::services::work::Work::UnionItem, 1);
        (
            self.position,
            self.rank,
            self.start_point(),
            self.end_point(),
            self.end_position,
        )
            .cmp(&(
                other.position,
                other.rank,
                other.start_point(),
                other.end_point(),
                other.end_position,
            ))
    }

    fn score_value(&self) -> f64 {
        self.score.map_or(-1.0, Score::value)
    }

    /// Where the span starts in its text, in conversation order: its start, then, for an
    /// inexact span found in a made text, where it was found there, which tells apart
    /// matches placed at one range (S-G-18); an exact start reads 0.
    pub(crate) fn start_point(&self) -> (usize, usize) {
        (self.start, self.compared.map_or(0, |(low, _)| low))
    }

    /// Where the span ends in its text: its end, then where it was found; an exact end reads
    /// past every found offset.
    pub(crate) fn end_point(&self) -> (usize, usize) {
        (self.end, self.compared.map_or(usize::MAX, |(_, high)| high))
    }

    /// Where a span not of a whole place starts in conversation order (Quarry's
    /// `_span_ends`): its position, its field's part of the item and its start point.
    fn start_key(&self) -> Key {
        (self.position, self.rank + 1, self.start_point())
    }

    /// Where a span not of a whole place ends in conversation order: one across positions
    /// that ends in a call's text ends after the whole call, covering every text of it
    /// (Quarry's `_span_ends`); any other at its end point in its end field.
    fn end_key(&self) -> Key {
        if self.end_position != self.position && !self.end_field.is_empty() {
            return (self.end_position, AFTER_ITEM, (0, usize::MAX));
        }
        (self.end_position, self.end_rank + 1, self.end_point())
    }

    /// Where the span starts and ends in conversation order, as `inside` compares a
    /// candidate: the place of a whole call, whose field names
    /// a text of it, from before its first text to after its last (`_whole_call_ends`); any
    /// other, the place of whole messages included, from `start_key` to `end_key`.
    fn ends(&self) -> (Key, Key) {
        if self.whole_call() {
            return (
                (self.position, BEFORE_ITEM, (0, 0)),
                (self.end_position, AFTER_ITEM, (0, usize::MAX)),
            );
        }
        (self.start_key(), self.end_key())
    }

    /// Whether the span is the place of a whole call: a whole place whose field names one of
    /// the call's texts, where that of messages starts in the first one's text.
    fn whole_call(&self) -> bool {
        self.whole && !self.field.is_empty()
    }

    /// The one text of the conversation or of an input item the span lies in.
    fn text_ref(&self) -> (usize, &Arc<str>, Option<&Arc<InputText>>) {
        (self.position, &self.field, self.source.as_ref())
    }

    fn text(&self) -> TextPlace {
        let (position, field, source) = self.text_ref();
        (position, Arc::clone(field), source.cloned())
    }
}

/// `outermost` of the spans of texts read one span at a time, each text's spans in order of
/// their start points (`Span::start_point`): of the spans that start at one point, the one
/// that ends furthest, then the highest scored, then the first, is kept when it ends past
/// every span of its text kept before it. A text's
/// spans are decided once a span of a later start point or of another text is read, so a
/// reader that stops early reads no further (S-C-13). Each span carries a tag, returned with
/// it when it is kept.
pub(crate) struct Sweep<T> {
    /// The span kept so far at the start point being read.
    best: Option<(Arc<Span>, T)>,
    /// The furthest end point kept in the text being read.
    furthest: Option<(usize, usize)>,
}

/// A span read earlier in its text than one read before it.
#[derive(Debug)]
pub(crate) struct Disorder;

impl<T> Default for Sweep<T> {
    fn default() -> Self {
        Sweep {
            best: None,
            furthest: None,
        }
    }
}

impl<T> Sweep<T> {
    /// Reads `span`, a span inside one text, returning the span it decides is kept, if any.
    pub(crate) fn push(
        &mut self,
        span: Arc<Span>,
        tag: T,
    ) -> Result<Option<(Arc<Span>, T)>, Disorder> {
        let Some((best, _)) = &self.best else {
            self.best = Some((span, tag));
            return Ok(None);
        };
        let same_text = best.text_ref() == span.text_ref();
        if same_text {
            match span.start_point().cmp(&best.start_point()) {
                Ordering::Less => return Err(Disorder),
                Ordering::Equal => {
                    if span.end_point() > best.end_point()
                        || (span.end_point() == best.end_point()
                            && span.score_value() > best.score_value())
                    {
                        self.best = Some((span, tag));
                    }
                    return Ok(None);
                }
                Ordering::Greater => {}
            }
        }
        let kept = self.close();
        if !same_text {
            self.furthest = None;
        }
        self.best = Some((span, tag));
        Ok(kept)
    }

    /// Ends the reading, returning the last span kept, if any.
    pub(crate) fn finish(&mut self) -> Option<(Arc<Span>, T)> {
        self.close()
    }

    fn close(&mut self) -> Option<(Arc<Span>, T)> {
        let (best, tag) = self.best.take()?;
        let end = best.end_point();
        if self.furthest.is_some_and(|furthest| furthest >= end) {
            return None;
        }
        self.furthest = Some(end);
        Some((best, tag))
    }
}

pub(super) const MATERIALIZATION_CHECK_INTERVAL: usize = 256;

fn deadline() -> impl Fn() -> Result<(), crate::foundation::fault::Fault> {
    let watch = crate::pattern::interrupt::binding_watch();
    move || {
        watch
            .as_deref()
            .and_then(crate::services::stop::StopView::stopped)
            .map_or(Ok(()), Err)
    }
}

/// `union(a, b)`: both lists' spans in conversation order, a span both hold once: the one
/// with the higher score, then the first list's.
#[must_use]
pub fn union(a: &[Arc<Span>], b: &[Arc<Span>]) -> Vec<Arc<Span>> {
    union_impl(a, b, || Ok::<(), Infallible>(())).unwrap_or_else(|never| match never {})
}

pub(super) fn union_checked(
    a: &[Arc<Span>],
    b: &[Arc<Span>],
) -> Result<Vec<Arc<Span>>, crate::foundation::fault::Fault> {
    union_impl(a, b, deadline())
}

fn union_impl<E>(
    a: &[Arc<Span>],
    b: &[Arc<Span>],
    stop: impl Fn() -> Result<(), E>,
) -> Result<Vec<Arc<Span>>, E> {
    stop()?;
    let mut kept: Vec<Arc<Span>> = Vec::with_capacity(a.len() + b.len());
    let mut held: HashMap<RangeKey<'_>, usize> = HashMap::with_capacity(a.len() + b.len());
    for (index, span) in a.iter().chain(b).enumerate() {
        if index.is_multiple_of(MATERIALIZATION_CHECK_INTERVAL) {
            stop()?;
        }
        match held.entry(span.range_key()) {
            Entry::Occupied(at) => {
                let at = *at.get();
                // Of one range, a whole place, which covers every text of its events, then
                // the highest score.
                let held = &kept[at];
                if (span.whole && !held.whole)
                    || (span.whole == held.whole && span.score_value() > held.score_value())
                {
                    kept[at] = Arc::clone(span);
                }
            }
            Entry::Vacant(slot) => {
                slot.insert(kept.len());
                kept.push(Arc::clone(span));
            }
        }
    }
    kept.sort_by(|x, y| x.order(y));
    stop()?;
    Ok(kept)
}

/// `outermost(spans)`: the spans no other span of the list covers, in conversation order; of
/// equal spans, the one with the highest score, then the first. A whole place covers the
/// spans of the events it spans; the spans of one text are kept by one [`Sweep`] over them
/// in order of their start points; a span across texts covers the spans between its ends
/// ([`Across`]), and of those across texts that start at one point, the one that ends
/// furthest, then the highest scored, then the first, is kept when it ends past every one
/// of its input item kept before it.
///
/// # Panics
///
/// Never: the sweep reads the spans sorted by text and start point.
#[must_use]
pub fn outermost(spans: &[Arc<Span>]) -> Vec<Arc<Span>> {
    outermost_impl(spans, || Ok::<(), Infallible>(())).unwrap_or_else(|never| match never {})
}

pub(super) fn outermost_checked(
    spans: &[Arc<Span>],
) -> Result<Vec<Arc<Span>>, crate::foundation::fault::Fault> {
    outermost_impl(spans, deadline())
}

fn outermost_impl<E>(
    spans: &[Arc<Span>],
    stop: impl Fn() -> Result<(), E>,
) -> Result<Vec<Arc<Span>>, E> {
    let distinct = union_impl(spans, &[], &stop)?;
    // A whole place covers each other span of the events it spans, and a whole place over
    // fewer of them.
    let wholes = Wholes::new(&distinct);
    stop()?;
    let mut kept: Vec<bool> = distinct
        .iter()
        .map(|span| !wholes.contain(span, span.whole))
        .collect();
    // The spans inside one text, a whole message's place among them, by text and start
    // point, in list order for one point.
    let mut order: Vec<usize> = (0..distinct.len())
        .filter(|at| kept[*at] && !distinct[*at].across())
        .collect();
    order.sort_by(|x, y| {
        let (a, b) = (&distinct[*x], &distinct[*y]);
        (a.text_ref(), a.start_point()).cmp(&(b.text_ref(), b.start_point()))
    });
    stop()?;
    let mut sweep = Sweep::default();
    let mut survives = vec![false; distinct.len()];
    for (index, at) in order.iter().enumerate() {
        if index.is_multiple_of(MATERIALIZATION_CHECK_INTERVAL) {
            stop()?;
        }
        let read = sweep.push(Arc::clone(&distinct[*at]), *at);
        if let Some((_, found)) = read.expect("spans sorted by text and start point") {
            survives[found] = true;
        }
    }
    if let Some((_, found)) = sweep.finish() {
        survives[found] = true;
    }
    for at in order {
        kept[at] &= survives[at];
    }
    let mut across: Vec<usize> = (0..distinct.len())
        .filter(|at| kept[*at] && !distinct[*at].whole && distinct[*at].across())
        .collect();
    if !across.is_empty() {
        let index = Across::new(across.iter().map(|at| &*distinct[*at]));
        stop()?;
        for (at, span) in distinct.iter().enumerate() {
            if at.is_multiple_of(MATERIALIZATION_CHECK_INTERVAL) {
                stop()?;
            }
            if kept[at] && (span.whole || !span.across()) {
                kept[at] &= !index.covers(span);
            }
        }
        across.sort_by(|x, y| {
            let (a, b) = (&distinct[*x], &distinct[*y]);
            (&a.source, a.start_key())
                .cmp(&(&b.source, b.start_key()))
                .then_with(|| b.end_key().cmp(&a.end_key()))
                .then_with(|| b.score_value().total_cmp(&a.score_value()))
                .then_with(|| x.cmp(y))
        });
        stop()?;
        let mut last: Option<(&Option<Arc<InputText>>, Key, Key)> = None;
        for (index, at) in across.into_iter().enumerate() {
            if index.is_multiple_of(MATERIALIZATION_CHECK_INTERVAL) {
                stop()?;
            }
            let span = &distinct[at];
            let (start, end) = (span.start_key(), span.end_key());
            let covered = last.is_some_and(|(source, first, furthest)| {
                *source == span.source && (first == start || furthest >= end)
            });
            if covered {
                kept[at] = false;
                continue;
            }
            last = Some((&span.source, start, end));
        }
    }
    let result = distinct
        .into_iter()
        .zip(kept)
        .filter_map(|(span, keep)| keep.then_some(span))
        .collect();
    stop()?;
    Ok(result)
}

/// One text of the conversation or of an input item: its position, field and input item.
pub type TextPlace = (usize, Arc<str>, Option<Arc<InputText>>);

/// The places of whole messages and calls of a list, indexed by their events: per input
/// item, their first and last events sorted by first event, last event descending, with the
/// furthest last event so far, so one search finds whether one place spans given events.
#[derive(Default)]
struct Wholes {
    by_source: HashMap<Option<Arc<InputText>>, Places>,
}

/// One input item's whole places: their first and last events, sorted, and the furthest
/// last event up to each.
struct Places {
    events: Vec<(usize, usize)>,
    furthest: Vec<usize>,
}

impl Places {
    fn contain(&self, first: usize, last: usize, strictly: bool) -> bool {
        if !strictly {
            let before = self.events.partition_point(|&(start, _)| start <= first);
            return before > 0 && self.furthest[before - 1] >= last;
        }
        // A place starting earlier and reaching as far, or one starting at the same event
        // and reaching further, which sorts first among those starting there.
        let earlier = self.events.partition_point(|&(start, _)| start < first);
        (earlier > 0 && self.furthest[earlier - 1] >= last)
            || self
                .events
                .get(earlier)
                .is_some_and(|&(start, end)| start == first && end > last)
    }
}

impl Wholes {
    fn new(spans: &[Arc<Span>]) -> Wholes {
        let mut found: HashMap<Option<Arc<InputText>>, Vec<(usize, usize)>> = HashMap::new();
        for span in spans.iter().filter(|span| span.whole) {
            found
                .entry(span.source.clone())
                .or_default()
                .push((span.position, span.end_position));
        }
        let by_source = found
            .into_iter()
            .map(|(source, mut events)| {
                events.sort_unstable_by_key(|&(first, last)| (first, std::cmp::Reverse(last)));
                let mut reach = 0;
                let furthest = events
                    .iter()
                    .map(|&(_, last)| {
                        reach = reach.max(last);
                        reach
                    })
                    .collect();
                (source, Places { events, furthest })
            })
            .collect();
        Wholes { by_source }
    }

    /// Whether one whole place of `span`'s input item spans every event `span` does; with
    /// `strictly`, one that spans more events than it.
    fn contain(&self, span: &Span, strictly: bool) -> bool {
        self.by_source
            .get(&span.source)
            .is_some_and(|places| places.contain(span.position, span.end_position, strictly))
    }
}

/// The start and end points of a span in its text (`Span::start_point`, `Span::end_point`).
type Point = (usize, usize);

/// A point in conversation order: an event position, a part of its
/// item, a text's rank plus one or [`AFTER_ITEM`] after every text of it, and a point in
/// that text.
type Key = (usize, usize, Point);

/// The part of an item after every text of it, where a span across positions that ends in a
/// call ends.
const AFTER_ITEM: usize = usize::MAX;

/// The part of an item before every text of it, `raw_arguments` included, where the place of
/// a whole call starts.
const BEFORE_ITEM: usize = 0;

/// The spans across texts of a list, indexed for the `inside` test: per input item, their
/// start keys sorted, with the furthest end key reached by any span starting at or before
/// each. A span inside one text covers no span across texts,
/// so these, with the whole places, are all that cover one.
#[derive(Default)]
struct Across {
    by_source: HashMap<Option<Arc<InputText>>, Reach>,
}

/// One input item's spans across texts: their start keys, sorted, and the furthest end key
/// up to each.
type Reach = (Vec<Key>, Vec<Key>);

impl Across {
    fn new<'a>(spans: impl Iterator<Item = &'a Span>) -> Across {
        let mut found: HashMap<Option<Arc<InputText>>, Vec<(Key, Key)>> = HashMap::new();
        for span in spans {
            found
                .entry(span.source.clone())
                .or_default()
                .push((span.start_key(), span.end_key()));
        }
        let by_source = found
            .into_iter()
            .map(|(source, mut ranges)| {
                ranges.sort_unstable();
                let starts = ranges.iter().map(|(start, _)| *start).collect();
                let mut reach = (0, 0, (0, 0));
                let ends = ranges
                    .iter()
                    .map(|(_, end)| {
                        reach = reach.max(*end);
                        reach
                    })
                    .collect();
                (source, (starts, ends))
            })
            .collect();
        Across { by_source }
    }

    /// Whether one indexed span of `span`'s input item starts at or before `span` and ends at
    /// or after it, at its ends as `inside` compares them (`Span::ends`).
    fn covers(&self, span: &Span) -> bool {
        let Some((starts, ends)) = self.by_source.get(&span.source) else {
            return false;
        };
        let (start, end) = span.ends();
        let before = starts.partition_point(|first| *first <= start);
        before > 0 && ends[before - 1] >= end
    }
}

/// The spans of a list indexed for the `inside` test: per text, the spans by start point with
/// the furthest end point so far, the spans across texts in conversation order and the
/// places of whole messages and calls by position.
#[derive(Default)]
pub struct Cover {
    texts: HashMap<TextPlace, (Vec<Point>, Vec<Point>)>,
    across: Across,
    wholes: Wholes,
}

impl Cover {
    /// The index of `spans`.
    #[must_use]
    pub fn new(spans: &[Arc<Span>]) -> Cover {
        let mut cover = Cover {
            texts: HashMap::new(),
            across: Across::new(
                spans
                    .iter()
                    .filter(|span| !span.whole && span.across())
                    .map(|span| &**span),
            ),
            wholes: Wholes::new(spans),
        };
        let mut ranges: HashMap<TextPlace, Vec<(Point, Point)>> = HashMap::new();
        for span in spans {
            if span.whole || span.across() {
                continue;
            }
            ranges
                .entry(span.text())
                .or_default()
                .push((span.start_point(), span.end_point()));
        }
        for (text, mut found) in ranges {
            found.sort_unstable();
            let starts = found.iter().map(|(start, _)| *start).collect();
            let mut reach = (0, 0);
            let ends = found
                .iter()
                .map(|(_, end)| {
                    reach = reach.max(*end);
                    reach
                })
                .collect();
            cover.texts.insert(text, (starts, ends));
        }
        cover
    }

    /// Whether some span of the list covers `candidate` (S-D-27, `inside`): a span, or the
    /// place of whole messages or of a whole call, which carries its ends (`Span::ends`).
    #[must_use]
    pub fn covers(&self, candidate: &Span) -> bool {
        // A candidate is inside a whole place that spans every event it spans, or a span
        // across texts around its ends; one in one text, a
        // whole message without calls included, inside a span of that text.
        if self.wholes.contain(candidate, false) || self.across.covers(candidate) {
            return true;
        }
        if candidate.across() || candidate.whole_call() {
            return false;
        }
        let Some((starts, ends)) = self.texts.get(&candidate.text()) else {
            return false;
        };
        let before = starts.partition_point(|start| *start <= candidate.start_point());
        before > 0 && ends[before - 1] >= candidate.end_point()
    }

    pub(crate) fn has_text(&self, place: &TextPlace) -> bool {
        self.texts.contains_key(place)
    }

    /// Whether a whole place of the conversation covers this event and all its texts.
    pub(crate) fn covers_whole_event(&self, position: usize) -> bool {
        self.wholes
            .by_source
            .get(&None)
            .is_some_and(|places| places.contain(position, position, false))
    }
}

/// Who produced a collection (S-G-19): `pattern` with the string's name, `union`, `view` or
/// `model`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Producer {
    /// The kind.
    pub kind: &'static str,
    /// The name.
    pub name: Arc<str>,
}

/// One producer's complete collection (S-G-19), as `collect:` returns it.
#[derive(Clone, Debug)]
pub struct Collection {
    /// The category, from the rule's metadata.
    pub category: Option<Arc<str>>,
    /// The producer.
    pub source: Producer,
    /// The spans, in order.
    pub items: Vec<Arc<Span>>,
}

/// The opaque ids of one result's collections (S-G-19): each run and each item numbered once
/// across the result.
#[derive(Debug, Default)]
pub struct Ids {
    runs: usize,
    items: usize,
}

impl Collection {
    /// Leading code points the collection's model producer did not read (S-G-19).
    #[must_use]
    pub fn chars_dropped(&self) -> usize {
        if self.source.kind == "model" {
            self.items.first().map_or(0, |span| span.chars_dropped)
        } else {
            0
        }
    }

    /// `to_dict()`: the type, category, source and items; `run_id` and each `item_id` are
    /// opaque and unique within the result (S-G-19), here numbered by `ids`, which one result
    /// shares across its collections.
    #[must_use]
    pub fn to_json(&self, ids: &mut Ids) -> J {
        self.write_json::<false>(ids)
    }

    /// The scan wire shape with original message provenance alongside event coordinates.
    #[must_use]
    pub fn to_wire_json(&self, ids: &mut Ids) -> J {
        self.write_json::<true>(ids)
    }

    fn write_json<const INCLUDE_PROVENANCE: bool>(&self, ids: &mut Ids) -> J {
        let run = ids.runs;
        ids.runs += 1;
        let items = self
            .items
            .iter()
            .map(|span| {
                let item = ids.items;
                ids.items += 1;
                J::Object(Map::from_iter([
                    ("item_id".into(), J::String(format!("item-{item}"))),
                    ("value".into(), span.write_json::<INCLUDE_PROVENANCE>()),
                ]))
            })
            .collect();
        J::Object(Map::from_iter([
            ("type".into(), J::String("span_collection".into())),
            ("category".into(), json!(self.category.as_deref())),
            (
                "source".into(),
                json!({"kind": self.source.kind, "name": &*self.source.name, "run_id": format!("run-{run}")}),
            ),
            ("items".into(), J::Array(items)),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foundation::span::MessageSpan;

    #[test]
    fn value_classes_validate_as_the_contract_says() {
        // S-G-16.
        assert_eq!(Score::new(1.0).map(Score::value), Ok(1.0));
        assert!(matches!(Score::new(1.5), Err(Invalid::Value(_))));
        assert!(matches!(Score::new(f64::NAN), Err(Invalid::Value(_))));
        assert_eq!(Score::new(0.25).unwrap().to_json(), json!({"value": 0.25}));
        // S-G-17.
        assert_eq!(
            MessageSpan::new(0, 3, 3, None, None),
            Err(Invalid::Value("span end must be greater than start"))
        );
        assert_eq!(
            MessageSpan::new(0, 0, 1, None, Some("")),
            Err(Invalid::Type("span label must be a non-empty string"))
        );
        // S-G-18.
        assert_eq!(
            Span::new(0, "", 0, 1, None, None).unwrap().to_json(),
            json!({"position": 0, "field": "", "start": 0, "end": 1})
        );
        assert_eq!(
            Span::new(0, "", 0, 3, Some(2), Some("")).unwrap().to_json(),
            json!({"position": 0, "field": "", "start": 0, "end": 3, "end_position": 2, "end_field": ""})
        );
        assert!(matches!(
            Span::new(0, "", 2, 2, None, None),
            Err(Invalid::Value(_))
        ));
        assert_eq!(
            Span::new(1, "", 0, 1, Some(0), None).map(|_| ()),
            Err(Invalid::Value(
                "span must end at a later position than it starts"
            ))
        );
        assert_eq!(
            Span::new(0, "", 0, 1, None, None).unwrap(),
            Span::new(0, "", 0, 1, None, None).unwrap()
        );
        assert!(Span::new(0, "", 0, 0, None, None).is_ok());
    }

    #[test]
    fn the_algebra_keeps_conversation_order() {
        let span =
            |position, start, end| Arc::new(Span::exact(position, Arc::from(""), 0, start, end));
        let a = [span(1, 0, 2), span(0, 3, 5)];
        let b = [span(0, 3, 5), span(0, 0, 9)];
        let both = union(&a, &b);
        let ranges: Vec<_> = both.iter().map(|s| (s.position, s.start, s.end)).collect();
        assert_eq!(ranges, [(0, 0, 9), (0, 3, 5), (1, 0, 2)]);
        let outer: Vec<_> = outermost(&both)
            .iter()
            .map(|s| (s.position, s.start))
            .collect();
        assert_eq!(outer, [(0, 0), (1, 0)]);
        assert!(Cover::new(&[span(0, 0, 9)]).covers(&span(0, 3, 5)));
        assert!(!Cover::new(&[span(0, 3, 5)]).covers(&span(0, 0, 9)));
        let cover = Cover::new(&both);
        assert!(cover.covers(&span(0, 4, 5)));
        assert!(!cover.covers(&span(0, 8, 10)));
        assert!(!cover.covers(&span(2, 0, 1)));
        // Equal ranges cover each other; a nested run is covered by its outer span.
        let nested = [span(0, 0, 4), span(0, 1, 2), span(0, 1, 2), span(0, 5, 6)];
        let outer: Vec<_> = outermost(&nested).iter().map(|s| s.start).collect();
        assert_eq!(outer, [0, 5]);
    }

    #[test]
    fn inexact_spans_placed_at_one_range_stay_apart_by_where_they_were_found() {
        // S-G-18: the matches of a decoded text that one range places differ by their found
        // offsets: union() keeps each, in found order, and outermost() the ones no other
        // covers there, as a sweep that reads them in order keeps them span by span.
        let found = |low, high| {
            let mut span = Span::exact(1, Arc::from(""), 0, 0, 16);
            span.precision = Precision::Enclosing;
            span.compared = Some((low, high));
            Arc::new(span)
        };
        let spans = [found(4, 5), found(0, 1), found(2, 3), found(0, 3)];
        let kept = union(&spans, &[]);
        let offsets: Vec<_> = kept.iter().map(|span| span.compared).collect();
        assert_eq!(
            offsets,
            [Some((0, 1)), Some((0, 3)), Some((2, 3)), Some((4, 5))]
        );
        let outer: Vec<_> = outermost(&spans).iter().map(|span| span.compared).collect();
        assert_eq!(outer, [Some((0, 3)), Some((4, 5))]);
        let mut sweep = Sweep::default();
        let mut swept = Vec::new();
        for span in &kept {
            swept.extend(sweep.push(Arc::clone(span), ()).expect("in order"));
        }
        swept.extend(sweep.finish());
        let swept: Vec<_> = swept.iter().map(|(span, ())| span.compared).collect();
        assert_eq!(swept, outer);
        // A span that starts before the one read last is out of order.
        assert!(sweep.push(found(2, 3), ()).is_ok());
        assert!(sweep.push(found(1, 2), ()).is_err());
        // `inside` tells them apart alike: a match is inside one found around it, not inside
        // another match placed at the same range.
        let cover = Cover::new(&[found(4, 5)]);
        assert!(!cover.covers(&found(2, 3)));
        let cover = Cover::new(&[found(0, 5)]);
        assert!(cover.covers(&found(2, 3)));
    }

    #[test]
    fn a_span_across_texts_covers_the_texts_between_its_ends() {
        // A span across positions covers what lies between its
        // ends whatever the field, and one that ends in a call covers every text of it.
        let text = |position, field: &str, rank, start, end| {
            Arc::new(Span::exact(position, Arc::from(field), rank, start, end))
        };
        let across = |start, end_position, end_field: &str, end_rank, end| {
            let mut span = Span::exact(0, Arc::from(""), 0, start, end);
            span.end_position = end_position;
            span.end_field = Arc::from(end_field);
            span.end_rank = end_rank;
            Arc::new(span)
        };
        let wide = across(1, 2, "", 0, 2);
        let cover = Cover::new(&[Arc::clone(&wide)]);
        for inside in [
            text(0, "", 0, 1, 3),
            text(1, "arguments.a", 2, 0, 9),
            text(2, "", 0, 0, 2),
            across(2, 2, "", 0, 1),
        ] {
            assert!(cover.covers(&inside));
        }
        for outside in [
            text(0, "", 0, 0, 1),
            text(2, "", 0, 1, 3),
            across(0, 1, "", 0, 1),
        ] {
            assert!(!cover.covers(&outside));
        }
        let into_call = Cover::new(&[across(1, 1, "arguments.a", 1, 0)]);
        assert!(into_call.covers(&text(1, "raw_arguments", 0, 0, 50)));
        assert!(into_call.covers(&text(1, "arguments.b", 2, 0, 50)));
        // outermost() keeps the widest span across texts in place of those it covers.
        let spans = [
            text(0, "", 0, 0, 1),
            text(0, "", 0, 1, 2),
            across(2, 1, "", 0, 1),
            Arc::clone(&wide),
            text(2, "", 0, 1, 3),
        ];
        let kept = outermost(&spans);
        assert_eq!(kept.len(), 3);
        assert!(Arc::ptr_eq(&kept[0], &spans[0]) && Arc::ptr_eq(&kept[1], &wide));
        assert!(Arc::ptr_eq(&kept[2], &spans[4]));
    }

    #[test]
    fn equality_reads_the_score() {
        // S-G-18: the public fields, the score included, decide equality; the algebra keeps
        // one span of a range, the higher-scored.
        let mut scored = Span::exact(0, Arc::from(""), 0, 0, 1);
        scored.score = Some(Score::new(0.5).unwrap());
        let plain = Span::exact(0, Arc::from(""), 0, 0, 1);
        assert_ne!(scored, plain);
        let kept = union(&[Arc::new(plain)], &[Arc::new(scored.clone())]);
        assert_eq!(kept.len(), 1);
        assert_eq!(*kept[0], scored);
    }

    #[test]
    fn outermost_keeps_the_highest_scored_of_equal_spans_then_the_first() {
        // S-G-18: of equal ranges, the span with the highest score survives, and of equal
        // scores the first; an unscored span loses to a scored one.
        let span = |position, start, end, score: Option<f64>| {
            let mut span = Span::exact(position, Arc::from(""), 0, start, end);
            span.score = score.map(|value| Score::new(value).unwrap());
            Arc::new(span)
        };
        let spans = [
            span(0, 1, 5, Some(0.6)),
            span(0, 1, 5, Some(0.9)),
            span(0, 1, 5, Some(0.9)),
            span(1, 0, 4, None),
            span(1, 0, 4, Some(0.5)),
        ];
        let kept = outermost(&spans);
        assert_eq!(kept.len(), 2);
        assert!(Arc::ptr_eq(&kept[0], &spans[1]));
        assert!(Arc::ptr_eq(&kept[1], &spans[4]));
    }
}
