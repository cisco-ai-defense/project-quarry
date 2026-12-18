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

//! Spans of the conversation (S-D-27), the list operations over them (`inside`, `union`,
//! `outermost`) and a rule's `collect:` collection (S-G-33), each list kept whole bounded by
//! `max_comprehension_size` (S-C-13).

#[cfg(kani)]
mod kani_proofs;
mod provenance;

use crate::foundation::failure_type::FailureType;
use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::hash_map::Entry;
use std::sync::Arc;
use std::sync::OnceLock;

use super::K;
use super::Run;
use super::stream::Stream;
use super::stream::Strings;
use crate::engine::call::item_contents;
use crate::engine::call::sent_values;
use crate::eval::effects::Effect;
use crate::eval::effects::Request;
use crate::eval::span::Collection;
use crate::eval::span::Cover;
use crate::eval::span::Producer;
use crate::eval::span::TextPlace;
use crate::eval::value::TextBytes;
use crate::eval::value::slice_char_range;
use crate::extension::builders::CopiedRun;
use crate::extension::python::Chars;
use crate::foundation::fault::Fault;
use crate::foundation::ir::Cost;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::PatternId;
use crate::foundation::ir::PatternRead;
use crate::foundation::numbers::Int;
use crate::foundation::span::InputText;
use crate::foundation::span::Score;
use crate::services::conversation::Part;
use crate::services::conversation::SectionData;
use crate::services::json::Json;
use crate::services::span::FoundIn;
use crate::services::span::FoundSource;
use crate::services::span::FoundSources;
use crate::services::span::Span;
use crate::services::value::Key;
use crate::services::value::Made;
use crate::services::value::Place;
use crate::services::value::Text;
use crate::services::value::Value;
use crate::services::value::Window;
use crate::services::value::child_place;
use crate::template::segments::SegmentMap;
use crate::transform::messages::origin_of;
use crate::transform::origin::At;
use crate::transform::origin::Derived;
use crate::transform::origin::Kind;
use crate::transform::origin::Located;
use crate::transform::origin::Origin;
use crate::transform::origin::Run as OriginRun;
use crate::transform::origin::joined;

type ArgumentIndexes<'a> = HashMap<(usize, usize, &'a [String]), HashMap<Arc<str>, usize>>;

/// One text a span can be found in: its item's event position, its field, the field's rank
/// among the item's texts, the input item of section text, and the text.
#[derive(Clone)]
pub(super) struct SpanText {
    pub(super) position: usize,
    pub(super) field: Arc<str>,
    pub(super) rank: usize,
    pub(super) source: Option<Arc<InputText>>,
    pub(super) text: Arc<str>,
    /// The source from which the text's window can be copied.
    place: Place,
    /// For a made text, its origin and message, through which its spans are placed.
    pub(super) made: Option<Made>,
}

/// A text of a value, or the fault of reading it: an unreadable text is one unknown text,
/// which a reader that streams the spans meets in its place (S-C-13).
pub(super) type Found = Result<SpanText, Fault>;

/// A text of a call by its field, with the text's length in code points.
type FieldEnd = (Arc<str>, usize);

/// A long text `messages.extract()` has read, held with the code-point index of its second
/// read on.
pub(super) type ExtractRead = (Arc<str>, Option<CharIndex>);

/// A call's texts by field, as `messages.extract()` reads its spans.
pub(super) type CallLeaves = HashMap<Arc<str>, Arc<str>>;

/// The rank of `raw_arguments` among a call's texts, and of a field the call does not have:
/// before every decoded argument value.
const RAW_RANK: usize = 0;

/// How much of the conversation's messages and calls `places` reads.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Reading {
    /// Their texts: each place from its first text to the end of its last, each call's
    /// arguments decoded.
    Texts,
    /// The events they span only, all a whole place `inside` covers with reads.
    Events,
    /// Their events and, for a run of messages that ends in a message's text, that text's
    /// end, but no call decoded: all `inside` compares of a candidate (`Span::ends`).
    Ends,
}

impl Run<'_> {
    /// The texts `$s.spans(value)` searches, `id` being the pattern node, but those of a call
    /// `skip` holds whole, whose arguments are not decoded (PM-71).
    pub(super) fn pattern_texts(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
        skip: Option<&Cover>,
    ) -> Result<Vec<Found>, Fault> {
        let argument = self.policy.ir().node(id).children[0];
        if let Some(cover) = skip
            && let Some(owner) = crate::load::reads::tool_argument_owner(self.policy.ir(), argument)
            && self.covered_call(owner, env, cover)?
        {
            return Ok(Vec::new());
        }
        let value = self.expanded_value(argument, env)?;
        let mut texts = Vec::new();
        self.texts_skipping(&value, &mut texts, skip)?;
        Ok(texts)
    }

    /// Whether a whole-place span exclusion covers the call named by `owner`.
    pub(super) fn covered_call(
        &mut self,
        owner: NodeId,
        env: &mut Vec<Value>,
        cover: &Cover,
    ) -> Result<bool, Fault> {
        Ok(super::call_index(&self.value(owner, env)?)
            .is_some_and(|call| self.call_covered(cover, call)))
    }

    /// Evaluates `node` while keeping a wildcard argument container's JSON keys (S-A-20, S-D-27,
    /// S-G-37): `c.arguments.*` keeps the decoded JSON container so [`argument_paths`] names each
    /// scalar by its key/index path rather than flattening the container into an array, and
    /// expanding a non-JSON value is `Value::Missing`.
    pub(super) fn expanded_value(
        &mut self,
        node: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let mut current = node;
        let mut expanded = false;
        while matches!(self.policy.ir().node(current).op, Op::Expand) {
            current = self.policy.ir().node(current).children[0];
            expanded = true;
        }
        if expanded {
            return Ok(match self.value(current, env)? {
                value @ (Value::Json(..) | Value::Refused(_) | Value::Unreadable(_)) => value,
                _ => Value::Missing,
            });
        }
        self.value(node, env)
    }

    pub(super) fn map_value(
        &mut self,
        node: NodeId,
        item: &Value,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let mut value = self.expanded_value(node, env)?;
        if let Value::Text(Text {
            place: place @ Place::Slice(None),
            ..
        }) = &mut value
        {
            let source = match item {
                Value::Message(index) => Place::Message(*index),
                Value::Call(index) => Place::Call(*index),
                Value::DerivedCall(call) => Place::Call(call.call),
                _ => return Ok(value),
            };
            *place = Place::Slice(Some(self.event_of(&source)));
        }
        Ok(value)
    }

    /// The number of matches of `names` in one text, stopped at `cap` (S-D-24, PM-42), in
    /// one logical search.
    fn text_count(
        &mut self,
        names: &[PatternId],
        text: &SpanText,
        cap: Option<usize>,
    ) -> Result<usize, Fault> {
        let policy = self.policy;
        self.check_stop()?;
        let job = self.job(&text.text);
        self.search(text.text.len(), || {
            policy.bank().count(&job, names, &text.text, cap)
        })
    }

    /// The span of byte range `start` to `end` of `text`: in the text's own field, or, for a
    /// made text, placed through its origin (S-G-18); `None` when the range of a made text
    /// reads no place a span can name. `at` is the last byte and code-point offset read in
    /// the text, from which the range's offsets are counted.
    pub(super) fn place_range(
        &self,
        text: &SpanText,
        at: &mut (usize, usize),
        (start, end): (usize, usize),
    ) -> Option<Span> {
        #[cfg(feature = "fakes")]
        crate::services::work::record(crate::services::work::Work::PlacedSpan, 1);
        let mut points = CodePoints {
            text: &text.text,
            byte: at.0,
            point: at.1,
        };
        let (start, end) = (points.at(start), points.at(end));
        *at = (points.byte, points.point);
        let Some(made) = &text.made else {
            let mut span = Span::exact(
                text.position,
                Arc::clone(&text.field),
                text.rank,
                start,
                end,
            );
            span.source.clone_from(&text.source);
            return Some(span);
        };
        self.made_span(made, start, end)
    }

    /// The spans of `ranges`, byte ranges of `text` in order of start, each placed as
    /// [`Run::place_range`] places it; `None` when one reads no place a span can name.
    pub(super) fn placed(
        &self,
        text: &SpanText,
        ranges: impl IntoIterator<Item = (usize, usize)>,
    ) -> Option<Vec<Span>> {
        let mut at = (0, 0);
        ranges
            .into_iter()
            .map(|range| self.place_range(text, &mut at, range))
            .collect()
    }

    /// The span of code points `start` to `end` of made text `made`, placed through its
    /// origin with where it was found (S-G-18's `found_in`); `None` when the range reads no
    /// place a span can name.
    pub(super) fn made_span(&self, made: &Made, start: usize, end: usize) -> Option<Span> {
        self.found_span(made, start, end, false)
    }

    /// [`Run::made_span`]; with `in_sources`, for a range of a text made of several, such as
    /// a model's rendered input, an inexact span is told apart from others at its range by
    /// each end's offset in the text that end reads, as a match found in that text itself is
    /// (S-G-18, Quarry's `_found_at`).
    fn found_span(&self, made: &Made, start: usize, end: usize, in_sources: bool) -> Option<Span> {
        let locate = |place: &Place| self.locate(place);
        let mut placed = made.derived.place(start, end, &locate)?;
        if in_sources && placed.compared.is_some() {
            let (low, high) = made.derived.found_at(start, end)?;
            let (start_exact, end_exact) = placed.exact_ends;
            placed.compared = Some((
                if start_exact { 0 } else { low },
                if end_exact { usize::MAX } else { high },
            ));
        }
        let mut span = Span::exact(
            placed.start.position,
            Arc::clone(&placed.start.field),
            placed.start.rank,
            placed.start_offset,
            placed.end_offset,
        );
        span.end_position = placed.end.position;
        span.end_field = Arc::clone(&placed.end.field);
        span.end_rank = placed.end.rank;
        span.precision = placed.precision;
        span.source.clone_from(&placed.start.source);
        span.compared = placed.compared;
        span.found = Some(Arc::new(FoundIn {
            identity: *made.derived.identity(),
            message_index: made.message,
            start,
            end,
            sources: self.found_sources(&made.derived, start, end),
            origin: Some((Arc::clone(&made.derived), start, end)),
        }));
        Some(span)
    }

    fn found_sources(&self, derived: &Derived, start: usize, end: usize) -> Option<FoundSources> {
        let ((first, low), (last, high)) = derived.source_ends(start, end)?;
        let at = |index, offset| match &derived.sources[index] {
            Origin::At(at) => (
                FoundSource::At(self.locate_piece(&at.place)),
                at.start + offset,
            ),
            Origin::Derived(source) => (FoundSource::Derived(*source.identity()), offset),
        };
        let (start_source, start_offset) = at(first, low);
        let (end_source, end_offset) = at(last, high);
        let mut nested = Vec::new();
        if first != last {
            for origin in derived.sources_in(start, end) {
                if let Origin::Derived(source) = origin
                    && let Some(home) = source.home().and_then(|place| self.locate_piece(place))
                {
                    let item = (home.position, *source.identity());
                    if nested.last() != Some(&item) {
                        nested.push(item);
                    }
                }
            }
        }
        Some(FoundSources {
            first: start_source,
            start: start_offset,
            last: (first != last).then_some(end_source),
            end: end_offset,
            derived: nested,
        })
    }

    /// `any` or `all` over a list of spans read one span at a time (S-C-13): a decided fold
    /// stops reading, and a span that cannot be read is one unknown operand where it falls.
    pub(super) fn span_fold(
        &mut self,
        mut stream: Stream,
        env: &mut Vec<Value>,
        mut visit: impl FnMut(&mut Self, Result<(usize, &Value), Fault>, &mut Vec<Value>) -> Option<K>,
    ) -> Option<K> {
        let mut item = 0usize;
        while let Some(span) = stream.next(self, env) {
            let decided = match span {
                Ok(span) => {
                    let span = Value::Span(span);
                    let decided = visit(self, Ok((item, &span)), env);
                    item += 1;
                    decided
                }
                Err(fault) => visit(self, Err(fault), env),
            };
            if decided.is_some() {
                return decided;
            }
        }
        None
    }

    /// `len($s.spans(value))`, read text by text and stopped once it reaches `cap` (S-C-13,
    /// PM-42); never bounded by `max_comprehension_size`, since no list is kept.
    pub(super) fn span_count(
        &mut self,
        collection: NodeId,
        names: &[PatternId],
        cap: Option<usize>,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let texts = self.pattern_texts(collection, env, None)?;
        let mut count = 0usize;
        for text in texts {
            let remaining = cap.map(|cap| cap.saturating_sub(count));
            if remaining == Some(0) {
                break;
            }
            let text = text?;
            // A made text's spans are placed through its origin, which can fail; any other
            // text's matches are counted up to the cap without building spans (PM-42).
            count += if text.made.is_some() {
                let one = Stream::Strings(Box::new(Strings::of_text(names, text)));
                self.stream_count(one, remaining, &mut Vec::new())?
            } else {
                self.text_count(names, &text, remaining)?
            };
        }
        let count = cap.map_or(count, |cap| count.min(cap));
        Ok(Value::Int(crate::foundation::numbers::Int::Small(
            i64::try_from(count).unwrap_or(i64::MAX),
        )))
    }

    /// The texts of `value` spans are found in, each with its place (S-D-27): a message's
    /// text and its calls' argument values, a call's argument values, one text of the
    /// conversation or of an input item, a decoded argument value, at any depth. A text that
    /// cannot be read is a fault in its place.
    pub(super) fn span_texts(&self, value: &Value, out: &mut Vec<Found>) -> Result<(), Fault> {
        self.texts_skipping(value, out, None)
    }

    /// [`Run::span_texts`], but a call of the conversation a place of `skip` holds whole
    /// gives no text, and its arguments are not decoded (PM-71).
    #[expect(
        clippy::too_many_lines,
        reason = "one arm per kind of value keeps where each text is found in one place"
    )]
    fn texts_skipping(
        &self,
        value: &Value,
        out: &mut Vec<Found>,
        skip: Option<&Cover>,
    ) -> Result<(), Fault> {
        match value {
            Value::Message(index) => {
                match self.field(value, "content") {
                    Ok(Value::Text(text)) => out.push(Ok(SpanText {
                        position: self.chat()?.messages[*index].event,
                        field: Arc::from(""),
                        rank: 0,
                        source: None,
                        text: Arc::clone(text.text.as_arc()),
                        place: Place::Message(*index),
                        made: None,
                    })),
                    Ok(_) => {}
                    Err(fault) => out.push(Err(fault)),
                }
                for call in self.chat()?.messages[*index].calls.clone() {
                    self.texts_skipping(&Value::Call(call), out, skip)?;
                }
            }
            Value::Built(built) => {
                match self.field(value, "content") {
                    Ok(Value::Text(text)) => {
                        self.texts_skipping(&Value::Text(text), out, skip)?;
                    }
                    Ok(_) => {}
                    Err(fault) => out.push(Err(fault)),
                }
                if built.cut_calls.is_some() {
                    for call in built.call_values(self.present_chat()) {
                        self.texts_skipping(&call, out, skip)?;
                    }
                } else {
                    for call in built.calls.clone() {
                        self.texts_skipping(&Value::Call(call), out, skip)?;
                    }
                }
            }
            Value::Call(call) if skip.is_some_and(|cover| self.call_covered(cover, *call)) => {}
            Value::Call(_) | Value::DerivedCall(_) => {
                // Decoding a call's arguments is a step: a stop ends the reading between calls
                // (S-B-24).
                self.check_stop()?;
                match self.call_texts(value) {
                    Ok(arguments) => self.texts_skipping(&arguments, out, skip)?,
                    Err(fault) => out.push(Err(fault)),
                }
            }
            Value::Text(text) => match &text.place {
                Place::Message(index) => {
                    let message = &self.chat()?.messages[*index];
                    // Only the content is a message's text (S-D-27): a text read from another
                    // field of a message has no field a span can name.
                    let content = message.content.as_ref().is_ok_and(|content| {
                        Arc::ptr_eq(content.text.as_arc(), text.text.as_arc())
                    });
                    if !content {
                        return Err(Fault::unsupported(
                            "Spans of a message field other than its content",
                            "read spans of the message's content",
                        ));
                    }
                    out.push(Ok(SpanText {
                        position: message.event,
                        field: Arc::from(""),
                        rank: 0,
                        source: None,
                        text: Arc::clone(text.text.as_arc()),
                        place: text.place.clone(),
                        made: None,
                    }));
                }
                Place::CallField(call, path) => out.push(Ok(SpanText {
                    position: self.chat()?.calls[*call].event,
                    field: Arc::clone(path),
                    rank: self.field_rank(*call, path),
                    source: None,
                    text: Arc::clone(text.text.as_arc()),
                    place: text.place.clone(),
                    made: None,
                })),
                Place::CutArgument(..) => {
                    let placed = self.project_cut_argument(text.clone())?;
                    return self.texts_skipping(&Value::Text(placed), out, skip);
                }
                Place::ItemField(section, _, _) => match self.locate(&text.place) {
                    Some(at) => out.push(Ok(SpanText {
                        position: at.position,
                        place: text.place.clone(),
                        field: at.field,
                        rank: at.rank,
                        source: at.source,
                        text: Arc::clone(text.text.as_arc()),
                        made: None,
                    })),
                    None => out.push(Err(Fault::invalid_input(format!(
                        "the input does not carry {section}"
                    )))),
                },
                Place::Item(section, _) => {
                    if matches!(self.input.sections.get(&**section), Some(Part::Present(_))) {
                        out.push(Err(Fault::unsupported(
                            "Spans of an input-section field that is not text",
                            "read spans of a text field",
                        )));
                    } else {
                        out.push(Err(Fault::invalid_input(format!(
                            "the input does not carry {section}"
                        ))));
                    }
                }
                Place::Made(made) => {
                    let home = made.derived.home().and_then(|place| self.locate(place));
                    out.push(Ok(SpanText {
                        position: home.as_ref().map_or(0, |home| home.position),
                        field: Arc::from(""),
                        rank: 0,
                        source: home.and_then(|home| home.source),
                        text: Arc::clone(text.text.as_arc()),
                        place: text.place.clone(),
                        made: Some(made.clone()),
                    }));
                }
                Place::Call(_)
                | Place::CallArraySlice(..)
                | Place::CallItems(..)
                | Place::CutArgumentItems(..)
                | Place::Tool(_)
                | Place::Slice(_)
                | Place::Built => {}
            },
            Value::PlacedScalar(scalar, place) => {
                return self.texts_skipping(&Value::Text(scalar.to_text(place)), out, skip);
            }
            Value::Json(json, place) => {
                if let Some(call) = place.argument_call() {
                    let mut found = Vec::new();
                    if let Err(fault) = argument_fields(json, place, &mut found) {
                        out.push(Err(fault));
                        return Ok(());
                    }
                    if let Some(cut) = place.cut_call() {
                        let mut texts = Vec::with_capacity(found.len());
                        self.cut_argument_texts(cut, found, &mut texts)?;
                        for text in texts {
                            self.texts_skipping(&Value::Text(text), out, skip)?;
                        }
                        return Ok(());
                    }
                    let position = self.chat()?.calls[call].event;
                    let ranks = self.field_ranks(call);
                    for (path, text) in found {
                        out.push(Ok(SpanText {
                            position,
                            rank: ranks
                                .and_then(|ranks| ranks.get(&*path).copied())
                                .unwrap_or(RAW_RANK),
                            place: Place::CallField(call, Arc::clone(&path)),
                            field: path,
                            source: None,
                            text,
                            made: None,
                        }));
                    }
                } else if matches!(place, Place::Item(..)) {
                    return Err(Fault::unsupported(
                        "Spans of a structured input-section field",
                        "read spans of a text field",
                    ));
                } else if matches!(place, Place::Built) {
                    out.push(Err(Fault::invalid_input(
                        "a string's spans read only text of the scanned conversation",
                    )));
                }
            }
            Value::List(items) => {
                for item in items.iter() {
                    self.texts_skipping(item, out, skip)?;
                }
            }
            Value::Null | Value::Missing => {}
            Value::Unreadable(reason) => out.push(Err(Fault::invalid_input(&**reason))),
            Value::Refused(refusal) => out.push(Err(Fault::refused(refusal))),
            _ => {
                return Err(Fault::unsupported(
                    "Spans of a value that is not text",
                    "read spans of a text",
                ));
            }
        }
        Ok(())
    }

    /// Place a decoded scalar when a caller needs its origin.
    pub(super) fn project_cut_argument(&self, text: Text) -> Result<Text, Fault> {
        if let Place::CutArgument(cut, path, _) = &text.place {
            self.cut_argument_text(cut, path, Arc::clone(text.text.as_arc()))
        } else {
            Ok(text)
        }
    }

    pub(super) fn cut_argument_texts(
        &self,
        cut: &crate::tokens::split::CutCall,
        fields: Vec<(Arc<str>, Arc<str>)>,
        out: &mut Vec<Text>,
    ) -> Result<(), Fault> {
        for (path, text) in fields {
            out.push(self.cut_argument_text(cut, &path, text)?);
        }
        Ok(())
    }

    fn cut_argument_text(
        &self,
        cut: &crate::tokens::split::CutCall,
        path: &str,
        text: Arc<str>,
    ) -> Result<Text, Fault> {
        let locations = cut.locations.get_or_init(|| argument_locations(&cut.raw));
        let location = locations.get(path).ok_or_else(|| {
            Fault::error(
                FailureType::Internal,
                "A cut argument has no range in its argument text",
            )
        })?;
        let length = text.chars().count();
        let mut runs = Vec::new();
        let mut push = |start, end, kind| {
            if start < end {
                runs.push(OriginRun {
                    out_start: start,
                    out_end: end,
                    source: 0,
                    source_start: location.bound(start, false),
                    source_end: location.bound(end, true),
                    kind,
                });
            }
        };
        match location {
            crate::services::json::ScalarLocation::Exact { escapes, .. } => {
                let mut from = 0;
                for &(after, _) in escapes {
                    push(from, after - 1, Kind::Linear);
                    push(after - 1, after, Kind::Linear);
                    from = after;
                }
                push(from, length, Kind::Linear);
            }
            crate::services::json::ScalarLocation::Normalized { .. } => {
                push(0, length, Kind::Whole);
            }
        }
        let source = Origin::At(At {
            place: Place::CallField(cut.call, Arc::from("raw_arguments")),
            start: cut.start,
        });
        let text = TextBytes::from(text);
        let derived = Arc::new(Derived::with_text(text.clone(), vec![source], runs));
        Ok(Text {
            text,
            place: Place::Made(Made {
                derived,
                message: self.chat()?.calls[cut.call].message,
            }),
        })
    }

    /// Where the text at `place` sits, for spans placed through a made text: a message's
    /// text, a decoded argument value or `raw_arguments` of a call, or a content field of an
    /// item read as one message; `None` for a place a made span cannot name.
    pub(super) fn locate(&self, place: &Place) -> Option<Located> {
        self.locate_text(place, true)
    }

    /// Placement for individual evidence pieces, which keep their written order without ranks.
    pub(super) fn locate_piece(&self, place: &Place) -> Option<Located> {
        self.locate_text(place, false)
    }

    fn locate_text(&self, place: &Place, ranked: bool) -> Option<Located> {
        if let Place::ItemField(section, index, field) = place {
            let Part::Present(data) = self.input.sections.get(&**section)? else {
                return None;
            };
            return Some(Located {
                position: 0,
                field: Arc::clone(field),
                rank: data
                    .content
                    .iter()
                    .position(|name| name == field)
                    .unwrap_or(data.content.len()),
                source: Some(Arc::new(InputText {
                    input: Arc::clone(section),
                    item: item_id(data, *index),
                })),
            });
        }
        let chat = self.chat().ok()?;
        match place {
            Place::Message(index) => Some(Located {
                position: chat.messages[*index].event,
                field: Arc::from(""),
                rank: 0,
                source: None,
            }),
            Place::CallField(call, path) => Some(Located {
                position: chat.calls[*call].event,
                field: Arc::clone(path),
                rank: if ranked {
                    self.field_rank(*call, path)
                } else {
                    RAW_RANK
                },
                source: None,
            }),
            _ => None,
        }
    }

    /// Whether a place of `cover` holds call `call` of the conversation whole.
    fn call_covered(&self, cover: &Cover, call: usize) -> bool {
        self.chat()
            .is_ok_and(|chat| cover.covers_whole_event(chat.calls[call].event))
    }

    /// The text of field `field` of the input item `source` names, if the input carries it.
    fn input_field(&self, source: &InputText, field: &str) -> Option<Arc<str>> {
        let Some(Part::Present(data)) = self.input.sections.get(&*source.input) else {
            return None;
        };
        let item = if data.single {
            data.items.first()?
        } else {
            data.items.iter().find(|item| {
                item.iter().any(|(key, value)| {
                    &*key.text == "id"
                        && matches!((value, &source.item), (Json::String(id), Some(wanted)) if *id.text == **wanted)
                })
            })?
        };
        item.iter().find_map(|(key, value)| match value {
            Json::String(text) if &*key.text == field => Some(Arc::clone(text.text.as_arc())),
            _ => None,
        })
    }

    /// The content fields of the input item `source` names joined in declared order, with
    /// offset `start` of field `first` and offset `end` of field `last` in it.
    fn joined_fields(
        &self,
        source: &InputText,
        first: &str,
        start: usize,
        last: &str,
        end: usize,
    ) -> Option<(Arc<str>, usize, usize)> {
        let Some(Part::Present(data)) = self.input.sections.get(&*source.input) else {
            return None;
        };
        let mut joined = String::new();
        let (mut from, mut to) = (None, None);
        for name in &data.content {
            let offset = joined.chars().count();
            if **name == *first {
                from = Some(offset + start);
            }
            if **name == *last {
                to = Some(offset + end);
            }
            if let Some(text) = self.input_field(source, name) {
                joined.push_str(&text);
            }
        }
        Some((Arc::from(joined), from?, to?))
    }

    /// The rank of each decoded argument path of call `call` among its texts: its decoded
    /// argument values in the order the call writes them, from 1; cached on the call after
    /// one walk.
    fn field_ranks(&self, call: usize) -> Option<&HashMap<Arc<str>, usize>> {
        let chat = self.chat().ok()?;
        Some(chat.calls[call].field_ranks.get_or_init(|| {
            let mut ranks = HashMap::new();
            let Ok(arguments) = chat.calls[call].arguments(self.limits.max_nesting_depth) else {
                return ranks;
            };
            let mut built = HashMap::new();
            let mut next = 1usize;
            if argument_leaves(arguments, "arguments", 0, &mut |path, scalar| {
                if matches!(Value::of_json(scalar, &Place::Built)?, Value::Null) {
                    return Ok(());
                }
                let at = next;
                next += 1;
                built.entry(Arc::from(path)).or_insert(at);
                Ok(())
            })
            .is_ok()
            {
                ranks = built;
            }
            ranks
        }))
    }

    /// The rank of field `path` of call `call` among its texts, without decoding `arguments`
    /// for `raw_arguments`.
    fn field_rank(&self, call: usize, path: &str) -> usize {
        if path == "raw_arguments" {
            return RAW_RANK;
        }
        self.field_ranks(call)
            .and_then(|ranks| ranks.get(path).copied())
            .unwrap_or(RAW_RANK)
    }

    /// The spans of list `id`: its spans, or for a list of messages and calls, the place of
    /// each message's text and each call's arguments.
    pub(super) fn spans_value(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Vec<Arc<Span>>, Fault> {
        let value = self.value(id, env)?;
        self.places(&value, Reading::Texts)
    }

    /// The places a value occupies as spans (the span concept): its spans; one place for
    /// each run of messages of the conversation next to each other, from its first message's
    /// text to the end of its last text, a message's calls included; for a message of a
    /// derived value, its text and each of its calls; and for each call, its values. Read
    /// by `reading` short of [`Reading::Texts`], a place of the conversation's messages and
    /// calls holds only what `inside` compares of it, so no argument is decoded for it.
    pub(super) fn places(&self, value: &Value, reading: Reading) -> Result<Vec<Arc<Span>>, Fault> {
        self.places_with_cuts(value, reading, |_| {})
    }

    /// Reports argument ranges contributed by cut call views separately from ordinary spans.
    fn places_with_cuts(
        &self,
        value: &Value,
        reading: Reading,
        mut cut_place: impl FnMut(&Arc<Span>),
    ) -> Result<Vec<Arc<Span>>, Fault> {
        let items: &[Value] = match value {
            Value::List(items) => items,
            other => std::slice::from_ref(other),
        };
        let mut out = Vec::new();
        // The first and last message index of the run being read.
        let mut run: Option<(usize, usize)> = None;
        for item in items {
            if let Value::Message(index) = item {
                run = match run {
                    Some((first, last)) if *index == last + 1 => Some((first, *index)),
                    Some(done) => {
                        out.push(self.stretch(done, reading)?);
                        Some((*index, *index))
                    }
                    None => Some((*index, *index)),
                };
                continue;
            }
            if let Some(done) = run.take() {
                out.push(self.stretch(done, reading)?);
            }
            match item {
                Value::Span(span) => out.push(Arc::clone(span)),
                // A message of a derived value is placed where its text is: a text the value
                // made, through its origin, else the message its text reads; and each call it
                // holds at its own place.
                Value::Built(built) => {
                    let made = match self.field(item, "content")? {
                        Value::Text(Text {
                            text,
                            place: Place::Made(made),
                        }) => self.made_span(&made, 0, text.chars().count()),
                        _ => None,
                    };
                    match (made, &built.home) {
                        (Some(span), _) => out.push(Arc::new(span)),
                        (None, _) if built.cut_calls.is_some() => {}
                        (None, Some(Place::Message(index))) => {
                            let chat = self.chat()?;
                            let length = match self.field(&Value::Message(*index), "content")? {
                                Value::Text(text) => text.text.chars().count(),
                                _ => 0,
                            };
                            let mut place = Span::exact(
                                chat.messages[*index].event,
                                Arc::from(""),
                                0,
                                0,
                                length,
                            );
                            place.whole = true;
                            out.push(Arc::new(place));
                        }
                        (None, _) => {
                            return Err(Fault::unsupported(
                                "The place of a message that reads no conversation message",
                                "read the place of a conversation message",
                            ));
                        }
                    }
                    if let Some(calls) = &built.cut_calls {
                        for call in calls.iter() {
                            let place = self.cut_call_span(call)?;
                            cut_place(&place);
                            out.push(place);
                        }
                    } else {
                        for call in built.calls.clone() {
                            out.push(self.call_place(call, reading)?);
                        }
                    }
                }
                Value::Call(index) => out.push(self.call_place(*index, reading)?),
                Value::DerivedCall(derived) if let Some(cut) = &derived.cut => {
                    let place = self.cut_call_span(cut)?;
                    cut_place(&place);
                    out.push(place);
                }
                Value::DerivedCall(derived) => out.push(self.call_place(derived.call, reading)?),
                Value::Unreadable(reason) => return Err(Fault::invalid_input(&**reason)),
                Value::Refused(refusal) => return Err(Fault::refused(refusal)),
                Value::Null | Value::Missing => {}
                _ => {
                    return Err(Fault::unsupported(
                        "A list of spans of this value",
                        "read spans of texts or messages",
                    ));
                }
            }
        }
        if let Some(done) = run {
            out.push(self.stretch(done, reading)?);
        }
        Ok(out)
    }

    fn cut_call_span(&self, cut: &crate::tokens::split::CutCall) -> Result<Arc<Span>, Fault> {
        Ok(Arc::new(Span::exact(
            self.chat()?.calls[cut.call].event,
            Arc::from("raw_arguments"),
            RAW_RANK,
            cut.start,
            cut.end,
        )))
    }

    /// The place of messages `first` to `last` of the conversation, next to each other: from
    /// the start of the first one's text to the end of the last text of the last one, its
    /// last call's last value when it has calls. It covers every text of the events between.
    /// Short of [`Reading::Texts`], one that ends in a call ends after it, at its
    /// `raw_arguments`, which decodes none of its values.
    pub(super) fn stretch(
        &self,
        (first, last): (usize, usize),
        reading: Reading,
    ) -> Result<Arc<Span>, Fault> {
        let chat = self.chat()?;
        if reading != Reading::Texts {
            let mut place = Span::exact(chat.messages[first].event, Arc::from(""), 0, 0, 0);
            if let Some(call) = chat.messages[last].calls.clone().last() {
                place.end_position = chat.calls[call].event;
                place.end_field = Arc::from("raw_arguments");
            } else {
                place.end_position = chat.messages[last].event;
                if reading == Reading::Ends {
                    place.end = self.text_length(last)?;
                }
            }
            place.whole = true;
            return Ok(Arc::new(place));
        }
        let (end_position, end_field, end) =
            if let Some(call) = chat.messages[last].calls.clone().last() {
                let (_, (field, end)) = self.call_values(call)?;
                (chat.calls[call].event, field, end)
            } else {
                (
                    chat.messages[last].event,
                    Arc::from(""),
                    self.text_length(last)?,
                )
            };
        let mut place = Span::exact(chat.messages[first].event, Arc::from(""), 0, 0, end);
        place.end_position = end_position;
        place.end_field = end_field;
        place.whole = true;
        Ok(Arc::new(place))
    }

    /// The length in code points of message `index`'s text, 0 for one without text.
    fn text_length(&self, index: usize) -> Result<usize, Fault> {
        Ok(match self.field(&Value::Message(index), "content")? {
            Value::Text(text) => text.text.chars().count(),
            _ => 0,
        })
    }

    /// The first and last texts of call `call`'s values, each a field and the text's length:
    /// its decoded argument values in the order the call writes them, or its
    /// `raw_arguments` when it has none.
    fn call_values(&self, call: usize) -> Result<(FieldEnd, FieldEnd), Fault> {
        let chat = self.chat()?;
        let arguments = match chat.calls[call].arguments(self.limits.max_nesting_depth) {
            Ok(arguments) => arguments,
            Err(reason) => return Err(Fault::invalid_input(&**reason)),
        };
        let mut found = Vec::new();
        argument_paths(arguments, "arguments", 0, &mut found)?;
        let ends = found.first().zip(found.last()).map(|(first, last)| {
            (
                (Arc::clone(&first.0), first.1.chars().count()),
                (Arc::clone(&last.0), last.1.chars().count()),
            )
        });
        if let Some(ends) = ends {
            return Ok(ends);
        }
        let raw = chat.calls[call]
            .raw_arguments
            .as_ref()
            .map_err(|reason| Fault::invalid_input(&**reason))?;
        let raw = (Arc::from("raw_arguments"), raw.text.chars().count());
        Ok((raw.clone(), raw))
    }

    /// A call's place: from the start of its first value to the end of its last, or its
    /// `raw_arguments` when it has none. It covers every text of the call's event. Short of
    /// [`Reading::Texts`], it is placed at its `raw_arguments`, which decodes none of its
    /// values.
    fn call_place(&self, call: usize, reading: Reading) -> Result<Arc<Span>, Fault> {
        let chat = self.chat()?;
        if reading != Reading::Texts {
            let raw = Arc::from("raw_arguments");
            let mut place = Span::exact(chat.calls[call].event, raw, RAW_RANK, 0, 0);
            place.whole = true;
            return Ok(Arc::new(place));
        }
        let ((field, _), (end_field, end)) = self.call_values(call)?;
        let rank = self.field_rank(call, &field);
        let event = chat.calls[call].event;
        let mut place = Span::exact(event, field, rank, 0, end);
        place.end_field = end_field;
        place.whole = true;
        Ok(Arc::new(place))
    }

    /// A list of spans kept whole, called `what`: one span past `max_comprehension_size`
    /// fails the rule with `size_limit`, and no partial list is returned (S-C-13).
    pub(super) fn kept_spans(&self, spans: Vec<Arc<Span>>, what: &str) -> Result<Value, Fault> {
        self.bound_spans(spans.len(), || what.to_owned())?;
        Ok(Value::List(spans.into_iter().map(Value::Span).collect()))
    }

    /// The `size_limit` fault of `count` items of a list, called `what`, past
    /// `max_comprehension_size`, as Quarry words it.
    pub(super) fn bound_spans(
        &self,
        count: usize,
        what: impl FnOnce() -> String,
    ) -> Result<(), Fault> {
        match self.limits.max_comprehension_size {
            Some(bound) if count > bound => Err(Fault::error(
                FailureType::SizeLimit,
                format!(
                    "{}: at least {count}, exceeding max_comprehension_items={bound}",
                    what()
                ),
            )
            .with_reason(crate::foundation::fault::FaultReason::MaxComprehensionSize)),
            _ => Ok(()),
        }
    }

    /// `c inside S`: whether a span of `S` covers every character of `c`, a span or the place
    /// of a message or call; of a list of candidates, those some span covers. `S` is kept
    /// whole (S-C-13) and indexed once, so each candidate is one search.
    pub(super) fn inside(
        &mut self,
        children: &[NodeId],
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let [inner, outer] = self.strict_pair(children, env)?;
        let mut cuts = Vec::new();
        let outer =
            self.places_with_cuts(&outer, Reading::Events, |cut| cuts.push(Arc::clone(cut)))?;
        self.bound_spans(outer.len(), || "span source items".to_owned())?;
        let cover = Cover::new(&outer);
        let cuts = (!cuts.is_empty()).then(|| Cover::new(&cuts));
        let covered = |candidate: &Arc<Span>| {
            cover.covers(candidate)
                || cuts
                    .as_ref()
                    .is_some_and(|cuts| self.cut_covers(cuts, candidate))
        };
        match &inner {
            // The spans kept are values, at their places.
            Value::List(_) => {
                let kept: Vec<Arc<Span>> = self
                    .places(&inner, Reading::Texts)?
                    .into_iter()
                    .filter(covered)
                    .collect();
                self.kept_spans(kept, "inside spans")
            }
            Value::Null | Value::Missing => Ok(Value::Bool(false)),
            _ => {
                let candidates = self.places(&inner, Reading::Ends)?;
                Ok(Value::Bool(
                    !candidates.is_empty() && candidates.iter().all(covered),
                ))
            }
        }
    }

    /// A cut call view can hold decoded text at its JSON coordinates. A raw argument match
    /// is a span in a separate text and keeps the containment rules of C-330.
    fn cut_covers(&self, cuts: &Cover, candidate: &Span) -> bool {
        if candidate.source.is_some()
            || candidate.position != candidate.end_position
            || !candidate.field.starts_with("arguments.")
            || !candidate.end_field.starts_with("arguments.")
        {
            return false;
        }
        let field = Arc::<str>::from("raw_arguments");
        if !cuts.has_text(&(candidate.position, Arc::clone(&field), None)) {
            return false;
        }
        let Ok(chat) = self.chat() else {
            return false;
        };
        let Ok(index) = chat
            .calls
            .binary_search_by_key(&candidate.position, |call| call.event)
        else {
            return false;
        };
        let call = &chat.calls[index];
        let Ok(raw) = &call.raw_arguments else {
            return false;
        };
        if call.arguments(self.limits.max_nesting_depth).is_err() {
            return false;
        }
        let locations = call
            .argument_locations
            .get_or_init(|| argument_locations(&raw.text));
        let bound = |path: &str, offset, end| Some(locations.get(path)?.bound(offset, end));
        let (Some(start), Some(end)) = (
            bound(&candidate.field, candidate.start, false),
            bound(&candidate.end_field, candidate.end, true),
        ) else {
            return false;
        };
        cuts.covers(&Span::exact(
            candidate.position,
            field,
            RAW_RANK,
            start,
            end,
        ))
    }

    /// Rule `rule`'s `collect:` value as a collection (S-G-19, S-G-33), kept whole.
    pub(super) fn collect(&mut self, rule: usize, id: NodeId) -> Result<Collection, Fault> {
        let value = self.value(id, &mut Vec::new())?;
        let mut collection = self.collect_value(rule, id, &value)?;
        let mut recent = None;
        for (index, span) in collection.items.iter_mut().enumerate() {
            if index.is_multiple_of(256) {
                self.check_stop()?;
            }
            self.span_provenance(span, &mut recent)?;
        }
        Ok(collection)
    }

    pub(super) fn collect_value(
        &self,
        rule: usize,
        id: NodeId,
        value: &Value,
    ) -> Result<Collection, Fault> {
        let spans = self.places(value, Reading::Texts)?;
        self.bound_spans(spans.len(), || "collect producer items".to_owned())?;
        Ok(Collection {
            category: self.category(id),
            source: self.producer(rule, id),
            items: spans,
        })
    }

    /// The category of the spans of `id` (S-G-19): a model's `spans.output.category`, kept
    /// through the filters, `inside` and `outermost` that keep part of them, and a `union`'s
    /// when every list it joins has the same one.
    fn category(&self, id: NodeId) -> Option<Arc<str>> {
        self.category_memo(id, &mut HashMap::new())
    }

    fn category_memo(
        &self,
        id: NodeId,
        memo: &mut HashMap<NodeId, Option<Arc<str>>>,
    ) -> Option<Arc<str>> {
        if let Some(cached) = memo.get(&id) {
            return cached.clone();
        }
        let node = self.policy.ir().node(id);
        let result = match &node.op {
            Op::Filter | Op::Inside | Op::Call("compiler_form:outermost") => {
                self.category_memo(node.children[0], memo)
            }
            Op::Call("compiler_form:union") => {
                let mut children = node.children.iter();
                children.next().and_then(|&first| {
                    let first = self.category_memo(first, memo)?;
                    children
                        .all(|&child| self.category_memo(child, memo).as_ref() == Some(&first))
                        .then_some(first)
                })
            }
            Op::Model { alias, .. } => self.policy.tokens().get(alias)?.spans_category.clone(),
            _ => None,
        };
        memo.insert(id, result.clone());
        result
    }

    /// Who produced the spans of `id` (S-G-19): a string's spans through the filters, `inside`
    /// and `outermost` that keep part of them, a `union`, a model, or a view.
    fn producer(&self, rule: usize, id: NodeId) -> Producer {
        let ir = self.policy.ir();
        let node = ir.node(id);
        match &node.op {
            Op::Pattern {
                read: PatternRead::Spans,
                ..
            } => Producer {
                kind: "pattern",
                name: Arc::from(
                    self.policy.lowered()[rule]
                        .producers
                        .get(&id)
                        .map_or("", String::as_str),
                ),
            },
            Op::Filter | Op::Inside | Op::Call("compiler_form:outermost") => {
                self.producer(rule, node.children[0])
            }
            Op::Call("compiler_form:union") => Producer {
                kind: "union",
                name: Arc::from("union"),
            },
            Op::Model { alias, .. } => Producer {
                kind: "model",
                name: Arc::from(alias.as_str()),
            },
            _ => Producer {
                kind: "view",
                name: Arc::from("view"),
            },
        }
    }
}

/// The text a span producer reads in the rendering its input builder sends: the rendering as
/// a made text, whose ranges are placed through it, the code points the tail cut dropped from
/// its start, and the code points sent (S-E-9, S-E-36).
pub(super) struct SpanRendering {
    origin: Arc<Derived>,
    origin_offset: usize,
    join_identity: Option<JoinIdentity>,
    pub(super) text: TextBytes,
    pub(super) dropped: usize,
    sent: usize,
    finder_geometry: OnceLock<Value>,
}

/// Lazy provenance of the full join. Placing a span uses only the prepared suffix map;
/// comparing its reported range to other rendered ranges uses the whole text's identity.
struct JoinIdentity {
    input: Key,
    separator: &'static str,
    digest: OnceLock<[u8; 32]>,
}

impl SpanRendering {
    pub(super) fn new(derived: Arc<Derived>, keep_last: Option<usize>) -> Self {
        let length = derived.text.chars().count();
        let dropped = keep_last.map_or(0, |keep| length.saturating_sub(keep));
        let text = if dropped == 0 {
            derived.text.clone()
        } else {
            let (byte, _) = derived
                .text
                .char_indices()
                .nth(dropped)
                .expect("a nonempty span suffix starts within the text");
            (&derived.text[byte..]).into()
        };
        Self {
            origin: derived,
            origin_offset: dropped,
            join_identity: None,
            text,
            dropped,
            sent: length - dropped,
            finder_geometry: OnceLock::new(),
        }
    }

    /// A bounded plain join already holds the suffix's placement in its source texts.
    pub(super) fn bounded(
        origin: Derived,
        sent: usize,
        dropped: usize,
        input: Key,
        separator: &'static str,
    ) -> Self {
        Self {
            text: origin.text.clone(),
            origin: Arc::new(origin),
            origin_offset: 0,
            join_identity: (dropped != 0).then(|| JoinIdentity {
                input,
                separator,
                digest: OnceLock::new(),
            }),
            dropped,
            sent,
            finder_geometry: OnceLock::new(),
        }
    }

    fn full_identity(&self, run: &Run<'_>) -> Result<[u8; 32], Fault> {
        let Some(join) = &self.join_identity else {
            return Ok(*self.origin.identity());
        };
        run.check_stop()?;
        if let Some(digest) = join.digest.get() {
            return Ok(*digest);
        }
        // The deadline belongs to this binding. Concurrent readers can publish their result,
        // but a reader never waits past its own deadline for another binding's hashing work.
        let digest = run.span_join_identity(&join.input.0, join.separator)?;
        Ok(*join.digest.get_or_init(|| digest))
    }

    /// The geometry the finder can validate before sharing its reply. Source
    /// identity is local to the view. Nested origins still need its actual placement.
    fn finder_geometry(&self) -> Value {
        self.finder_geometry
            .get_or_init(|| self.build_finder_geometry(&self.origin))
            .clone()
    }

    fn build_finder_geometry(&self, derived: &Derived) -> Value {
        let flat = derived.sources.iter().all(|source| {
            matches!(source, Origin::At(at) if matches!(at.place, Place::Message(_) | Place::CallField(..) | Place::ItemField(..)))
        });
        let point = |value: usize| {
            Value::Int(Int::Small(
                i64::try_from(value).expect("the text length fits i64"),
            ))
        };
        let runs = derived.runs.iter().filter_map(|run| {
            if run.out_end <= self.origin_offset {
                return None;
            }
            Some(Value::List(Arc::from([
                point(run.out_start.saturating_sub(self.origin_offset)),
                point(run.out_end - self.origin_offset),
            ])))
        });
        Value::List(Arc::from([Value::Bool(flat), Value::List(runs.collect())]))
    }
}

/// One range a span producer reports (S-G-17): the index of the message sent, the code-point
/// range of its text, its score and its label.
struct Decoded {
    message: usize,
    start: usize,
    end: usize,
    score: Score,
    label: Option<Arc<str>>,
}

impl Run<'_> {
    /// `model(alias).spans(input, threshold)` (S-E-9): the input's messages are sent as they
    /// are, or rendered by the alias and cut to the rule's `last_chars` suffix. Each range
    /// becomes a span at the conversation place it covers, in conversation order. An input of
    /// no message, or a rendering of no text, sends nothing and has no span. More ranges than
    /// `max_comprehension_size` fail the rule before any is placed; the reply stays cached for
    /// other readers (S-C-13).
    pub(super) fn model_spans(
        &mut self,
        id: NodeId,
        alias: &str,
        arguments: &[Value],
        threshold: Value,
    ) -> Result<Value, Fault> {
        let input = arguments.first().unwrap_or(&Value::Missing);
        if let Some(Value::Window(window)) = match input {
            Value::List(items) => items.first(),
            other => Some(other),
        } {
            return self.spans_over_windows(id, alias, input, window, threshold);
        }
        if matches!(input, Value::Missing | Value::Null)
            || matches!(input, Value::List(items) if items.is_empty())
        {
            return Ok(Value::List(Arc::from([])));
        }
        let class = self.policy.ir().own_cost(id);
        self.require_site(id, class)?;
        let tokens = self.alias_tokens(alias)?;
        if tokens.spans_class_index.is_some() && matches!(threshold, Value::Null) {
            return Err(Fault::error(
                FailureType::Configuration,
                format!(
                    "model('{alias}').spans() requires a threshold: the alias is configured with spans.output.class_index"
                ),
            ));
        }
        let (sent, rendering, texts) = if let Some(builder) = &tokens.spans_builder {
            let keep = self.policy.ir().node(id).span_suffix(self.policy.ir());
            let Some(rendering) = self.span_rendering(alias, builder, &tokens, input, keep)? else {
                return Ok(Value::List(Arc::from([])));
            };
            let sent = Value::Text(Text::built(rendering.text.clone()));
            (sent, Some(rendering), Vec::new())
        } else {
            let mut owners = Vec::new();
            sent_values(input, self.input, &mut owners)?;
            if owners.is_empty() {
                return Ok(Value::List(Arc::from([])));
            }
            self.sendable(input)?;
            let texts = owners
                .iter()
                .map(|owner| self.sent_text(owner))
                .collect::<Result<Vec<_>, _>>()?;
            (input.clone(), None, texts)
        };
        let native_finder = self.effects.native_finder(alias);
        let mut request = Request {
            effect: Effect::Model {
                alias: alias.to_owned(),
                operation: "compiler_form:model.spans",
            },
            arguments: vec![sent, threshold],
        };
        if native_finder {
            let rendering = rendering.as_ref().ok_or_else(|| {
                Fault::error(
                    FailureType::Configuration,
                    format!("Inference model '{alias}' needs a finder text builder"),
                )
            })?;
            request.arguments.push(rendering.finder_geometry());
        }
        self.with_finder_prerequisite_at(
            class == Cost::Finder,
            self.plan.schedule.own[id.index()].level,
            |run| run.within_input_limit(id, &request, class),
        )?;
        let decoded = {
            let reply = super::unrefused(self.asked(id, class, &request)?, &request.effect)?;
            if native_finder {
                self.finder_ranges(alias, &reply)
            } else {
                decoded_spans(alias, &reply).and_then(|decoded| {
                    self.bound_spans(decoded.len(), || "model().spans() spans".to_owned())?;
                    Ok(decoded)
                })
            }
        };
        let placed = decoded.and_then(|decoded| {
            self.place_model_spans(alias, decoded, &texts, rendering.as_deref())
        });
        if !native_finder {
            self.report_model_spans(&request, &placed)?;
        }
        let placed = placed?;
        if self.decision.is_some()
            && let Some(rendering) = rendering
        {
            self.record_drops(rendering.dropped);
        }
        Ok(placed)
    }

    /// Reads the spans of one cut and checks their positions against its rendering.
    fn spans_over_windows(
        &mut self,
        id: NodeId,
        alias: &str,
        input: &Value,
        window: &Window,
        threshold: Value,
    ) -> Result<Value, Fault> {
        if let Value::List(items) = input
            && !items.iter().all(
                |item| matches!(item, Value::Window(other) if Arc::ptr_eq(&other.cut, &window.cut)),
            )
        {
            return Err(Fault::invalid_input(
                "model().spans() reads the windows of one cut",
            ));
        }
        self.require_site(id, self.policy.ir().own_cost(id))?;
        let tokens = self.alias_tokens(alias)?;
        let (request, reply) =
            self.window_reply(id, alias, &tokens, &window.cut, Some(threshold))?;
        let placed = (|| {
            let decoded = decoded_spans(alias, &reply)?;
            self.bound_spans(decoded.len(), || "model().spans() spans".to_owned())?;
            let (derived, _) = self.window_origin(window)?;
            let rendering = SpanRendering {
                text: derived.text.clone(),
                origin: derived,
                origin_offset: 0,
                join_identity: None,
                dropped: 0,
                sent: window.cut.text_chars,
                finder_geometry: OnceLock::new(),
            };
            self.place_model_spans(alias, decoded, &[], Some(&rendering))
        })();
        self.report_model_spans(&request, &placed)?;
        placed
    }

    fn report_model_spans(
        &self,
        request: &Request,
        placed: &Result<Value, Fault>,
    ) -> Result<(), Fault> {
        if placed.is_ok()
            || placed
                .as_ref()
                .is_err_and(|fault| fault.failure_type == FailureType::SizeLimit)
        {
            self.effects.model_reply_read(request, self.input, true)
        } else if placed
            .as_ref()
            .is_err_and(|fault| fault.failure_type == FailureType::InvalidOutput)
        {
            self.effects.model_reply_read(request, self.input, false)
        } else {
            Ok(())
        }
    }

    /// A supplied provider's decoder names the messages its spans call sent.
    pub(super) fn place_finder_provider_rows(
        &self,
        alias: &str,
        input: &Value,
        reply: &Value,
    ) -> Result<Value, Fault> {
        let decoded = decoded_spans(alias, reply)?;
        if !self.policy.finders()[alias].one_at_a_time {
            self.bound_spans(decoded.len(), || "model().spans() spans".to_owned())?;
        }
        if decoded.is_empty() {
            return Ok(Value::List(Arc::from([])));
        }
        let mut owners = Vec::new();
        sent_values(input, self.input, &mut owners)?;
        let texts = owners
            .iter()
            .map(|owner| self.sent_text(owner))
            .collect::<Result<Vec<_>, _>>()?;
        self.place_model_spans(alias, decoded, &texts, None)
    }

    fn place_model_spans(
        &self,
        alias: &str,
        decoded: Vec<Decoded>,
        texts: &[Text],
        rendering: Option<&SpanRendering>,
    ) -> Result<Value, Fault> {
        let mut spans = Vec::with_capacity(decoded.len());
        let mut text_lengths = HashMap::new();
        let mut derived = None;
        for found in decoded {
            let placed = match rendering {
                None => {
                    let text = texts.get(found.message).ok_or_else(outside_sent)?;
                    let length = text_lengths
                        .entry(found.message)
                        .or_insert_with(|| text.text.chars().count());
                    if found.end > *length {
                        return Err(outside_content());
                    }
                    self.text_span(text, found.start, found.end)
                }
                Some(rendering) => {
                    if found.message != 0 {
                        return Err(outside_sent());
                    }
                    if found.end > rendering.sent {
                        return Err(outside_content());
                    }
                    let made = match &derived {
                        Some(made) => made,
                        None => derived.insert(Made {
                            derived: Arc::clone(&rendering.origin),
                            message: 0,
                        }),
                    };
                    self.found_span(
                        made,
                        rendering.origin_offset + found.start,
                        rendering.origin_offset + found.end,
                        true,
                    )
                }
            };
            let Some(mut span) = placed else {
                return Err(Fault::error(
                    FailureType::InvalidOutput,
                    format!(
                        "Inference model '{alias}' returned a span of only the text the input \
                         builder added"
                    ),
                ));
            };
            if let Some(rendering) = rendering {
                span.chars_dropped = rendering.dropped;
                if let Some(found) = &mut span.found {
                    // The public offsets are in the full rendering even when the
                    // placement map only covers the suffix the model read.
                    let offset = rendering.dropped - rendering.origin_offset;
                    if offset > 0 {
                        let found = Arc::make_mut(found);
                        found.identity = rendering.full_identity(self)?;
                        found.start += offset;
                        found.end += offset;
                    }
                }
            }
            span.score = Some(found.score);
            span.label = found.label;
            spans.push(Arc::new(span));
        }
        spans.sort_by(|a, b| a.order(b));
        Ok(Value::List(spans.into_iter().map(Value::Span).collect()))
    }

    fn finder_ranges(&self, alias: &str, reply: &Value) -> Result<Vec<Decoded>, Fault> {
        let (listed, spans) = crate::pii::reply_spans(reply).ok_or_else(|| {
            Fault::error(
                FailureType::InvalidOutput,
                format!("Inference model '{alias}' returned no finder ranges"),
            )
        })?;
        if !self.policy.finders()[alias].one_at_a_time {
            self.bound_spans(listed, || "model().spans() spans".to_owned())?;
        }
        Ok(spans
            .iter()
            .map(|value| {
                let Value::Span(span) = value else {
                    unreachable!("validated finder spans")
                };
                Decoded {
                    message: 0,
                    start: span.start,
                    end: span.end,
                    score: span.score.expect("finder score"),
                    label: None,
                }
            })
            .collect())
    }

    /// Places copied host ranges through the same origins read by native span extraction.
    pub(super) fn host_origin(
        &self,
        alias: &str,
        text: &TextBytes,
        runs: &[CopiedRun],
        owners: &[Value],
    ) -> Result<Derived, Fault> {
        let invalid = || super::tokens::invalid_rendering(alias);
        let mut groups: indexmap::IndexMap<_, Vec<_>> = indexmap::IndexMap::new();
        for (index, run) in runs.iter().enumerate() {
            groups
                .entry((run.message, run.call.as_ref()))
                .or_default()
                .push((index, run));
        }
        let mut sources = Vec::with_capacity(runs.len());
        let mut placed = vec![None; runs.len()];
        let rendered = Chars::new(text);
        let mut indexes = HashMap::new();
        let mut arguments = HashMap::new();
        for ((message, call), group) in groups {
            self.check_stop()?;
            let owner = owners.get(message).ok_or_else(invalid)?;
            let source = match call {
                Some((index, path)) => self
                    .rendering_call_text(
                        owner,
                        (message, *index),
                        path.as_deref(),
                        &mut arguments,
                        &mut indexes,
                    )?
                    .ok_or_else(invalid)?,
                None => self.sent_text(owner)?,
            };
            let source_text = Chars::new(&source.text);
            let origin = origin_of(&source);
            for (index, run) in group {
                let length = run.end - run.start;
                let source_end = run.source_start.checked_add(length).ok_or_else(invalid)?;
                if source_end > source_text.len()
                    || source_text.slice(run.source_start, source_end)
                        != rendered.slice(run.start, run.end)
                {
                    return Err(invalid());
                }
                placed[index] = Some(OriginRun {
                    out_start: run.start,
                    out_end: run.end,
                    source: sources.len(),
                    source_start: run.source_start,
                    source_end,
                    kind: Kind::Linear,
                });
                // Separate origins let a rendering reorder ranges within one source text.
                sources.push(origin.clone());
            }
        }
        let placed = placed
            .into_iter()
            .map(|run| run.expect("each run belongs to a source"))
            .collect();
        Ok(Derived::with_text(text.clone(), sources, placed))
    }

    /// The source of one copied call range, read without enumerating other argument fields.
    fn rendering_call_text<'a>(
        &self,
        owner: &Value,
        (message, index): (usize, usize),
        path: Option<&'a [String]>,
        arguments: &mut HashMap<(usize, usize), Value>,
        indexes: &mut ArgumentIndexes<'a>,
    ) -> Result<Option<Text>, Fault> {
        let call = || -> Result<_, Fault> {
            Ok(match owner {
                Value::Message(message) => self.chat()?.messages[*message]
                    .calls
                    .clone()
                    .nth(index)
                    .map(Value::Call),
                Value::Built(built) => built.call_value(self.present_chat(), index),
                _ => None,
            })
        };
        let Some(path) = path else {
            let Some(call) = call()? else { return Ok(None) };
            return Ok(match self.field(&call, "raw_arguments")? {
                Value::Text(text) => Some(text),
                _ => None,
            });
        };
        let arguments = match arguments.entry((message, index)) {
            Entry::Occupied(found) => found.into_mut(),
            Entry::Vacant(slot) => {
                let Some(call) = call()? else { return Ok(None) };
                slot.insert(self.field(&call, "arguments")?)
            }
        };
        let Value::Json(arguments, place) = arguments else {
            return Ok(None);
        };
        let mut place = place.clone();
        let mut value = &*arguments;
        for (depth, step) in path.iter().enumerate() {
            let child = match value {
                Json::Object(entries) if entries.len() > 16 => indexes
                    .entry((message, index, &path[..depth]))
                    .or_insert_with(|| {
                        entries
                            .iter()
                            .enumerate()
                            .map(|(at, (key, _))| (Arc::clone(key.text.as_arc()), at))
                            .collect()
                    })
                    .get(step.as_str())
                    .map(|&at| &entries[at].1),
                Json::Object(_) => value.get(step),
                Json::Array(items)
                    if step.bytes().all(|byte| byte.is_ascii_digit())
                        && (step.len() == 1 || !step.starts_with('0')) =>
                {
                    step.parse::<usize>()
                        .ok()
                        .and_then(|index| items.get(index))
                }
                _ => None,
            };
            let Some(child) = child else { return Ok(None) };
            value = child;
            place = child_place(&place, step);
        }
        let Some(text) = Value::of_json(value, &place)?.scalar_text() else {
            return Ok(None);
        };
        self.project_cut_argument(Text {
            text: text.into(),
            place,
        })
        .map(Some)
    }

    /// The text a model input sends of `owner`, one message of it, at its place: a message's
    /// content, a derived message's, a text, or an item's content fields joined as the request
    /// joins them.
    pub(super) fn sent_text(&self, owner: &Value) -> Result<Text, Fault> {
        match owner {
            Value::Message(index) => self.chat()?.messages[*index]
                .content
                .clone()
                .map_err(|reason| Fault::invalid_input(&*reason)),
            Value::Built(built) => Ok(built.content(self.chat().ok())?.text.clone()),
            Value::Text(text) => Ok(text.clone()),
            Value::Item(section, index) => {
                let Some(Part::Present(data)) = self.input.sections.get(&**section) else {
                    return Err(Fault::invalid_input("the section is unreadable"));
                };
                let mut pieces = Vec::new();
                for (field, text) in item_contents(data, *index) {
                    let place = Place::ItemField(Arc::clone(section), *index, Arc::clone(field));
                    pieces.push((
                        Arc::clone(text.as_arc()),
                        Some(Origin::At(At { place, start: 0 })),
                    ));
                }
                let derived = Arc::new(joined(&pieces));
                Ok(Text {
                    text: derived.text.clone(),
                    place: Place::Made(Made {
                        derived,
                        message: 0,
                    }),
                })
            }
            _ => Err(Fault::unsupported(
                "Spans of a model input that is not messages",
                "read model spans of messages",
            )),
        }
    }

    /// The span of code points `start` to `end` of `text`, at its place; `None` for a range
    /// no place of the conversation holds.
    fn text_span(&self, text: &Text, start: usize, end: usize) -> Option<Span> {
        if let Place::Made(made) = &text.place {
            return self.made_span(made, start, end);
        }
        let located = self.locate(&text.place)?;
        let mut span = Span::exact(located.position, located.field, located.rank, start, end);
        span.source = located.source;
        Some(span)
    }
}

/// The rendering `text` of the sent messages `texts` as a made text: each run of it that holds
/// a message's text read from that text, an escape sequence as its whole source code point,
/// the builder's own text from no source (S-E-36).
pub(super) fn rendered_origin(text: &TextBytes, map: &SegmentMap, texts: &[Text]) -> Derived {
    let mut sources = Vec::new();
    let mut source_of: HashMap<usize, usize> = HashMap::new();
    let mut media = Vec::new();
    let runs = map
        .text_runs_with_media(text, |out, message, part| {
            if let Place::Message(index) = texts[message].place {
                media.push(crate::transform::origin::MediaRun {
                    out,
                    message: index,
                    part,
                });
            }
        })
        .into_iter()
        .map(|run| {
            let source = *source_of.entry(run.message).or_insert_with(|| {
                sources.push(origin_of(&texts[run.message]));
                sources.len() - 1
            });
            OriginRun {
                out_start: run.out.0,
                out_end: run.out.1,
                source,
                source_start: run.source.0,
                source_end: run.source.1,
                kind: if run.exact { Kind::Linear } else { Kind::Whole },
            }
        })
        .collect();
    let mut origin = Derived::with_text(text.clone(), sources, runs);
    origin.media = media;
    origin
}

/// A spans read's threshold (S-E-9): null when the call writes none, else a number from 0 to
/// 1; any other value fails the rule with `invalid_parameters` before the model is asked.
fn span_threshold(written: Option<&Value>) -> Result<Value, Fault> {
    let Some(value) = written.filter(|value| !matches!(value, Value::Null | Value::Missing)) else {
        return Ok(Value::Null);
    };
    let number = value
        .as_float()
        .or_else(|| value.as_int().and_then(|n| n.text().parse::<f64>().ok()))
        .unwrap_or(f64::NAN);
    if number.is_finite() && (0.0..=1.0).contains(&number) {
        Ok(match value {
            Value::PlacedScalar(scalar, _) => scalar.value(),
            _ => value.clone(),
        })
    } else {
        Err(Fault::error(
            FailureType::InvalidParameters,
            "span threshold must be finite and between 0 and 1",
        ))
    }
}

/// The ranges a spans reply holds: `[message, start, end, score, label]` rows, as the
/// transport reads them from the adapter's `MessageSpan` values (S-G-17).
fn decoded_spans(alias: &str, reply: &Value) -> Result<Vec<Decoded>, Fault> {
    let invalid = || {
        Fault::error(
            FailureType::InvalidOutput,
            format!(
                "Inference model '{alias}' returned spans that are not ranges of the messages \
                 it was sent"
            ),
        )
    };
    let Value::Json(Json::Array(rows), _) = reply else {
        return Err(invalid());
    };
    let index = |json: &Json| match json {
        Json::Int(number) => number.text().parse::<usize>().ok(),
        _ => None,
    };
    rows.iter()
        .map(|row| {
            let Json::Array(fields) = row else {
                return Err(invalid());
            };
            let [message, start, end, score, label] = &fields[..] else {
                return Err(invalid());
            };
            let (Some(message), Some(start), Some(end)) =
                (index(message), index(start), index(end))
            else {
                return Err(invalid());
            };
            let score = match score {
                Json::Float(value) => Score::new(*value).map_err(|_| invalid())?,
                Json::Int(value) => Score::new(value.text().parse::<f64>().map_err(|_| invalid())?)
                    .map_err(|_| invalid())?,
                _ => return Err(invalid()),
            };
            let label = match label {
                Json::Null => None,
                Json::String(text) if !text.text.is_empty() => Some(Arc::clone(text.text.as_arc())),
                _ => return Err(invalid()),
            };
            if end <= start {
                return Err(invalid());
            }
            Ok(Decoded {
                message,
                start,
                end,
                score,
                label,
            })
        })
        .collect()
}

fn outside_sent() -> Fault {
    Fault::error(
        FailureType::InvalidOutput,
        "span message index is outside the messages the model was sent",
    )
}

fn outside_content() -> Fault {
    Fault::error(
        FailureType::InvalidOutput,
        "span is outside message content",
    )
}

/// `messages.extract()` of a span whose ends the receiver does not hold, as Quarry's.
fn outside() -> Fault {
    Fault::error(
        FailureType::InvalidInput,
        "span is outside the texts of this Messages value",
    )
}

fn not_selected() -> Fault {
    Fault::error(
        FailureType::InvalidInput,
        "span message is not selected by this Messages value",
    )
}

enum ExtractText {
    Bytes(TextBytes),
    Arc(Arc<str>),
}

impl ExtractText {
    fn text(&self) -> &Arc<str> {
        match self {
            Self::Bytes(bytes) => bytes.as_arc(),
            Self::Arc(text) => text,
        }
    }
}

/// The length from which a text read twice by `messages.extract()` keeps a code-point index.
const CHAR_INDEX_MIN_BYTES: usize = 4096;
/// The code points between two entries of [`CharIndex::Strides`].
const CHAR_STRIDE: usize = 256;

fn extraction_range(start: usize, end: usize, left: usize, right: usize) -> (usize, usize) {
    let start = start.saturating_sub(left);
    let end = end.saturating_add(right).max(start);
    (start, end)
}

/// Where the code points of a long text start, for repeated `messages.extract()` reads of it
/// within one evaluation, which keeps it ([`Run::extract_slice`]).
pub(super) enum CharIndex {
    /// Every byte is ASCII, so byte offsets equal code-point offsets.
    Ascii,
    /// The byte offset of every `CHAR_STRIDE`-th code point, from 0.
    Strides(Box<[usize]>),
}

impl CharIndex {
    fn new(text: &str) -> Self {
        if text.is_ascii() {
            return Self::Ascii;
        }
        let strides = text
            .char_indices()
            .step_by(CHAR_STRIDE)
            .map(|(byte, _)| byte)
            .collect();
        Self::Strides(strides)
    }

    /// The code points `start..end` of `text`, which this indexes, clamped to it.
    fn slice<'t>(&self, text: &'t str, start: usize, end: usize) -> &'t str {
        if start >= end {
            return "";
        }
        let Self::Strides(strides) = self else {
            return &text[start.min(text.len())..end.min(text.len())];
        };
        let byte = |offset: usize| {
            let base = *strides.get(offset / CHAR_STRIDE)?;
            text[base..]
                .char_indices()
                .nth(offset % CHAR_STRIDE)
                .map(|(at, _)| base + at)
        };
        let Some(first) = byte(start) else {
            return "";
        };
        &text[first..byte(end).unwrap_or(text.len())]
    }
}

/// Whether `value`, the conversation or a view of it ([`Run::reads_at_places`]), holds its
/// messages or its calls: a view's list holds one kind, in conversation order.
fn is_plain_view(value: &Value) -> bool {
    match value {
        Value::Message(_) | Value::Call(_) | Value::Null | Value::Missing => true,
        Value::List(items) => matches!(
            items.first(),
            None | Some(Value::Message(_) | Value::Call(_))
        ),
        _ => false,
    }
}

/// Whether a view's list holds the item `target`, which `index` reads of an item of its kind,
/// found by binary search over its conversation order, as Quarry's `bisect` finds a
/// message.
fn view_holds(items: &[Value], target: usize, index: fn(&Value) -> Option<usize>) -> bool {
    items
        .binary_search_by(|item| index(item).map_or(std::cmp::Ordering::Less, |at| at.cmp(&target)))
        .is_ok()
}

fn contains_message(value: &Value, target: usize) -> bool {
    let message = |item: &Value| match item {
        Value::Message(index) => Some(*index),
        _ => None,
    };
    match value {
        Value::Message(index) => *index == target,
        Value::List(items) => {
            matches!(items.first(), Some(Value::Message(_))) && view_holds(items, target, message)
        }
        _ => false,
    }
}

fn contains_call(value: &Value, chat: &crate::services::conversation::Chat, target: usize) -> bool {
    let call = |item: &Value| match item {
        Value::Call(index) => Some(*index),
        _ => None,
    };
    match value {
        Value::Call(index) => *index == target,
        Value::Message(index) => chat.messages[*index].calls.contains(&target),
        Value::List(items) => match items.first() {
            Some(Value::Call(_)) => view_holds(items, target, call),
            // A view of messages holds the calls of the messages it holds.
            Some(Value::Message(_)) => contains_message(value, chat.calls[target].message),
            _ => false,
        },
        _ => false,
    }
}

/// Cut across the receiver's texts, with context in the first and last text only.
fn cut_messages(
    covered: &[SpanText],
    start: usize,
    end: usize,
    left: usize,
    right: usize,
) -> Result<Value, Fault> {
    let (head, tail) = (&covered[0].text, &covered[covered.len() - 1].text);
    let head_len = if head.is_ascii() {
        head.len()
    } else {
        head.chars().count()
    };
    let tail_len = if tail.is_ascii() {
        tail.len()
    } else {
        tail.chars().count()
    };
    if start > head_len || end > tail_len {
        return Err(Fault::invalid_input("span is outside the texts it covers"));
    }
    let start = start.saturating_sub(left);
    let end = end.saturating_add(right);
    let text = if covered.len() == 1 {
        slice_char_range(head, start, end).to_owned()
    } else {
        let mut text = String::from(slice_char_range(head, start, head_len));
        for middle in &covered[1..covered.len() - 1] {
            text.push_str(&middle.text);
        }
        text.push_str(slice_char_range(tail, 0, end));
        text
    };
    Ok(Value::Text(Text::built(text)))
}

/// After this many matches of one pattern of a declared string in one text, the next one's
/// window runs to the end of the text and the text's later spans are left out
/// (`text.extract`, Quarry's `MAX_PATTERN_SPANS`); `outermost()` reads its list capped
/// alike there.
pub(super) const MAX_TEXT_SPANS: usize = 256;

/// The text of `texts` that `span` is cut from, by its index, and the span's start and end
/// there: a span found in a made text is cut where it was found in that text; any other in
/// the text at its place.
fn extract_place(
    texts: &[SpanText],
    at_place: &HashMap<TextPlace, usize>,
    span: &Span,
) -> Option<(usize, usize, usize)> {
    let made = span.found.as_ref().and_then(|found| {
        texts
            .iter()
            .position(|text| {
                text.made
                    .as_ref()
                    .is_some_and(|made| made.derived.identity() == &found.identity)
            })
            .map(|at| (at, found.start, found.end))
    });
    if made.is_some() {
        return made;
    }
    (span.end_position == span.position && span.end_field == span.field)
        .then(|| {
            at_place
                .get(&(span.position, Arc::clone(&span.field), span.source.clone()))
                .copied()
        })
        .flatten()
        .filter(|at| texts[*at].made.is_none())
        .map(|at| (at, span.start, span.end))
}

/// What a gap between kept windows becomes, before the first and after the last.
const BETWEEN: &str = "\n…\n";
const BEFORE: &str = "…\n";
const AFTER: &str = "\n…";

impl Run<'_> {
    /// `text.extract(spans, left=, right=, head=)`: each text of the receiver cut down to the
    /// windows around the spans found in it, `left` characters before and `right` after each,
    /// the first `head` characters too, windows that overlap or touch merged, and each gap
    /// written `…` on its own line where that makes the text shorter in UTF-8 bytes; texts
    /// joined one per line, no spans keeping the whole text.
    pub(super) fn text_extract(
        &mut self,
        children: &[NodeId],
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let receiver = self.expanded_value(children[0], env)?;
        let mut found = Vec::new();
        self.span_texts(&receiver, &mut found)?;
        let texts = found
            .into_iter()
            .collect::<Result<Vec<SpanText>, Fault>>()?;
        if texts.is_empty() {
            return Ok(Value::Missing);
        }
        let left = self.count_argument(children[2], env)?;
        let right = self.count_argument(children[3], env)?;
        let head = self.count_argument(children[4], env)?;
        let mut spans = match self.cut_stream(children[1], env)? {
            Some(stream) => stream,
            None => Stream::listed(self.spans_value(children[1], env)?),
        };
        // Each text by its place, the first of equal places, and its length once read.
        let mut at_place: HashMap<TextPlace, usize> = HashMap::with_capacity(texts.len());
        for (at, text) in texts.iter().enumerate().rev() {
            at_place.insert(
                (text.position, Arc::clone(&text.field), text.source.clone()),
                at,
            );
        }
        let mut lengths: Vec<Option<usize>> = vec![None; texts.len()];
        let mut ranges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); texts.len()];
        // The matches of each pattern in each text so far; a list evaluated whole is not
        // capped.
        let mut counts: HashMap<(usize, u32), usize> = HashMap::new();
        let mut ended = vec![false; texts.len()];
        let mut kept = 0usize;
        let mut open = texts.len();
        // Once every text has run to its end, no further span is read.
        while open > 0
            && let Some(span) = spans.next(self, env)
        {
            let span = span?;
            let Some((at, start, end)) = extract_place(&texts, &at_place, &span) else {
                return Err(Fault::error(
                    FailureType::InvalidInput,
                    "text.extract() span is outside the text it cuts",
                ));
            };
            let length = *lengths[at].get_or_insert_with(|| texts[at].text.chars().count());
            if end > length {
                return Err(Fault::error(
                    FailureType::InvalidInput,
                    "text.extract() span is outside the text it cuts",
                ));
            }
            if ended[at] {
                continue;
            }
            kept += 1;
            self.bound_spans(kept, || self.extracted_named(children[1]))?;
            let mut over = false;
            for index in spans.matched().indexes() {
                let count = counts.entry((at, *index)).or_insert(0);
                *count += 1;
                over |= *count > MAX_TEXT_SPANS;
            }
            if over {
                ended[at] = true;
                open -= 1;
                ranges[at].push((start, length));
            } else {
                ranges[at].push((start, end));
            }
        }
        let mut pieces = Vec::new();
        for (at, (text, ranges)) in texts.iter().zip(&ranges).enumerate() {
            if at > 0 {
                pieces.push((Arc::from("\n"), None));
            }
            windows(text, ranges, left, right, head, &mut pieces);
        }
        let derived = Arc::new(joined(&pieces));
        Ok(Value::Text(Text {
            text: derived.text.clone(),
            place: Place::Made(Made {
                derived,
                message: 0,
            }),
        }))
    }

    pub(super) fn spans_threshold(
        &self,
        node: Option<NodeId>,
        value: Option<&Value>,
    ) -> Result<Value, Fault> {
        span_threshold(value).map_err(|fault| self.threshold_named(node, value, fault))
    }

    /// A spans threshold's fault, naming the scan parameter it reads, as Quarry names
    /// it: a literal is checked when the rule loads, so only a threshold read from parameters
    /// fails here.
    fn threshold_named(&self, node: Option<NodeId>, value: Option<&Value>, fault: Fault) -> Fault {
        let Some(node) = node else { return fault };
        if let Op::Param(name) = &self.policy.ir().node(node).op {
            return Fault::error(
                FailureType::InvalidParameters,
                format!("parameter '{name}' must be between 0 and 1, as a spans() threshold"),
            );
        }
        let mut stack = vec![node];
        let mut seen = HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            let node = self.policy.ir().node(id);
            if matches!(node.op, Op::Param(_)) {
                let number = match value {
                    Some(value) if let Some(number) = value.as_float() => number.to_string(),
                    Some(value) if let Some(number) = value.as_int() => number.text(),
                    _ => return fault,
                };
                return Fault::error(
                    FailureType::InvalidParameters,
                    format!(
                        "the spans() threshold computed from scan parameters, {number}, must be \
                         between 0 and 1"
                    ),
                );
            }
            stack.extend(node.children.iter().copied());
        }
        fault
    }

    /// `messages.extract(span, left=, right=)`: the span's text with `left` characters before
    /// it and `right` after, clamped to the text; `invalid_input` when the receiver does not
    /// hold the span's text, as Quarry's.
    pub(super) fn messages_extract(
        &mut self,
        children: &[NodeId],
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let [receiver, span] = self.strict_pair(&children[..2], env)?;
        let span = match span {
            Value::Span(span) => span,
            Value::Null | Value::Missing => return Ok(Value::Missing),
            _ => {
                return Err(Fault::unsupported(
                    "extract() of a value that is not a span",
                    "pass extract() a span",
                ));
            }
        };
        let across = span.end_position != span.position || span.end_field != span.field;
        let left = self.count_argument(children[2], env)?;
        let right = self.count_argument(children[3], env)?;
        // A span of input-section text names its item's field, which is read wherever the
        // messages are (S-G-18), as Quarry reads it; one from a field to a later one,
        // found in the item read as one message, reads its content fields joined in order.
        let (text, start, end) = if let Some(source) = &span.source {
            let found = if across {
                self.joined_fields(source, &span.field, span.start, &span.end_field, span.end)
            } else {
                self.input_field(source, &span.field)
                    .map(|text| (text, span.start, span.end))
            };
            match found {
                Some((text, start, end)) => (ExtractText::Arc(text), start, end),
                None => return Ok(Value::Missing),
            }
        } else if !across && &*span.field == "raw_arguments" {
            let (text, start, end) = self.raw_argument_in(&receiver, &span)?;
            (ExtractText::Bytes(text), start, end)
        } else if self.reads_at_places(children[0]) && is_plain_view(&receiver) {
            if across {
                let mut found = Vec::new();
                self.span_texts_in_range(&receiver, span.position..=span.end_position, &mut found)?;
                let texts = found
                    .into_iter()
                    .collect::<Result<Vec<SpanText>, Fault>>()?;
                return Self::extract_across(texts, &span, left, right);
            }
            (
                self.extract_plain_single(&receiver, &span)?,
                span.start,
                span.end,
            )
        } else {
            let mut found = Vec::new();
            self.span_texts(&receiver, &mut found)?;
            let texts = found
                .into_iter()
                .collect::<Result<Vec<SpanText>, Fault>>()?;
            let derived = match &receiver {
                Value::Built(_) => true,
                Value::List(items) => items.iter().any(|item| matches!(item, Value::Built(_))),
                _ => false,
            };
            if derived
                && let Some(found) = &span.found
                && let Some(extracted) = Self::extract_found(&texts, found, left, right)?
            {
                return Ok(extracted);
            }
            if across {
                return Self::extract_across(texts, &span, left, right);
            }
            let Some(text) = texts.into_iter().find(|text| {
                text.position == span.position
                    && text.field == span.field
                    && text.source == span.source
                    && text.made.is_none()
            }) else {
                return Err(not_selected());
            };
            (ExtractText::Arc(text.text), span.start, span.end)
        };
        let (start, end) = extraction_range(start, end, left, right);
        Ok(Value::Text(crate::services::value::Text::built(
            self.extract_slice(text.text(), start, end),
        )))
    }

    /// The code points `start..end` of `text`, clamped to it: sliced directly on its first
    /// read, and through a [`CharIndex`] this evaluation keeps from a long text's second read
    /// on, so many extractions from one text cost a lookup each, as Python's string indexing
    /// does, and no index outlives the evaluation.
    fn extract_slice(&mut self, text: &Arc<str>, start: usize, end: usize) -> String {
        if text.len() < CHAR_INDEX_MIN_BYTES {
            return slice_char_range(text, start, end).to_owned();
        }
        // The held text keeps its address from being reused for another text.
        let address = text.as_ptr() as usize;
        match self.extract_reads.entry(address) {
            Entry::Vacant(entry) => {
                entry.insert((Arc::clone(text), None));
                slice_char_range(text, start, end).to_owned()
            }
            Entry::Occupied(mut entry) => {
                let (held, index) = entry.get_mut();
                index
                    .get_or_insert_with(|| CharIndex::new(held))
                    .slice(held, start, end)
                    .to_owned()
            }
        }
    }

    /// Whether the receiver `node` is the conversation or a view of it, such as
    /// `user_messages` or `messages[1:]`, whose spans Quarry reads at their places in
    /// the conversation. Messages a rule took from it, such as a comprehension of them, are
    /// held texts there, every one read before the span's (`Messages._held_texts`), so a
    /// text that fails to read fails the extraction.
    fn reads_at_places(&self, mut node: NodeId) -> bool {
        loop {
            let found = self.policy.ir().node(node);
            match found.op {
                Op::Surface(_) => return true,
                Op::Slice(..) | Op::Index(_) => node = found.children[0],
                _ => return false,
            }
        }
    }

    /// Reads only the single conversation message or tool call addressed by `span` when
    /// `receiver` holds plain conversation messages/calls, avoiding traversal and decoding of
    /// unread messages and tool calls.
    fn extract_plain_single(
        &mut self,
        receiver: &Value,
        span: &Span,
    ) -> Result<ExtractText, Fault> {
        let chat = self.chat()?;
        if span.field.is_empty() {
            let target = chat
                .messages
                .binary_search_by_key(&span.position, |message| message.event)
                .map_err(|_| not_selected())?;
            if !contains_message(receiver, target) {
                return Err(not_selected());
            }
            let Value::Text(text) = self.field(&Value::Message(target), "content")? else {
                return Err(not_selected());
            };
            return Ok(ExtractText::Bytes(text.text));
        }
        let target_call = chat
            .calls
            .binary_search_by_key(&span.position, |call| call.event)
            .map_err(|_| not_selected())?;
        if !contains_call(receiver, chat, target_call) {
            return Err(not_selected());
        }
        let leaf = |texts: &CallLeaves| {
            texts
                .get(&span.field)
                .map(|text| ExtractText::Arc(Arc::clone(text)))
                .ok_or_else(not_selected)
        };
        if let Some(texts) = self.call_leaves.get(&target_call) {
            return leaf(texts);
        }
        let mut found = Vec::new();
        self.texts_skipping(&Value::Call(target_call), &mut found, None)?;
        let mut texts = CallLeaves::new();
        for text in found {
            let text = text?;
            if text.position == span.position && text.made.is_none() {
                texts.entry(text.field).or_insert(text.text);
            }
        }
        let read = leaf(&texts);
        self.call_leaves.insert(target_call, texts);
        read
    }

    /// Collects span texts from plain conversation messages/calls whose event lies in `range`,
    /// skipping unread messages and tool calls outside `range`.
    fn span_texts_in_range(
        &self,
        value: &Value,
        range: std::ops::RangeInclusive<usize>,
        out: &mut Vec<Found>,
    ) -> Result<(), Fault> {
        match value {
            Value::Message(index) => {
                let chat = self.chat()?;
                let message = &chat.messages[*index];
                if range.contains(&message.event) {
                    match self.field(value, "content") {
                        Ok(Value::Text(text)) => out.push(Ok(SpanText {
                            position: message.event,
                            field: Arc::from(""),
                            rank: 0,
                            source: None,
                            text: Arc::clone(text.text.as_arc()),
                            place: Place::Message(*index),
                            made: None,
                        })),
                        Ok(_) => {}
                        Err(fault) => out.push(Err(fault)),
                    }
                }
                for call in message.calls.clone() {
                    if range.contains(&chat.calls[call].event) {
                        self.call_place_texts(call, out)?;
                    }
                }
            }
            Value::Call(call) => {
                let chat = self.chat()?;
                if range.contains(&chat.calls[*call].event) {
                    self.call_place_texts(*call, out)?;
                }
            }
            Value::List(items) => {
                for item in items.iter() {
                    self.span_texts_in_range(item, range.clone(), out)?;
                }
            }
            Value::Null | Value::Missing => {}
            _ => unreachable!("only plain message/call values reach span_texts_in_range"),
        }
        Ok(())
    }

    /// The argument values a span across texts covers in call `call`.
    /// Uses `raw_arguments` when there are no decoded values.
    fn call_place_texts(&self, call: usize, out: &mut Vec<Found>) -> Result<(), Fault> {
        let mut texts = Vec::new();
        self.texts_skipping(&Value::Call(call), &mut texts, None)?;
        if !texts.is_empty() && texts.iter().all(Result::is_ok) {
            out.extend(texts);
            return Ok(());
        }
        let chat = self.chat()?;
        let raw = chat.calls[call]
            .raw_arguments
            .as_ref()
            .map_err(|reason| Fault::invalid_input(&**reason))?;
        let field: Arc<str> = Arc::from("raw_arguments");
        out.push(Ok(SpanText {
            position: chat.calls[call].event,
            field: Arc::clone(&field),
            rank: RAW_RANK,
            source: None,
            text: Arc::clone(raw.text.as_arc()),
            place: Place::CallField(call, field),
            made: None,
        }));
        Ok(())
    }

    /// A canonical raw range is readable even when the call ordinarily exposes decoded
    /// fields. A piece of a call supplies only the raw range it actually holds.
    fn raw_argument_in(
        &self,
        value: &Value,
        span: &Span,
    ) -> Result<(TextBytes, usize, usize), Fault> {
        let chat = self.chat()?;
        let call = chat
            .calls
            .binary_search_by_key(&span.position, |call| call.event)
            .map_err(|_| outside())?;
        let messages = match value {
            Value::List(messages) => &**messages,
            message => std::slice::from_ref(message),
        };
        // Whether a piece of the call is held, whose range the span may lie outside.
        let mut piece = false;
        for message in messages {
            let whole = match message {
                Value::Message(index) => chat.messages[*index].calls.contains(&call),
                Value::Built(built) => {
                    piece |= built
                        .cut_calls
                        .as_deref()
                        .is_some_and(|calls| calls.iter().any(|held| held.call == call));
                    if let Some(held) = built.cut_calls.as_deref().and_then(|calls| {
                        calls.iter().find(|held| {
                            held.call == call && held.start <= span.start && span.end <= held.end
                        })
                    }) {
                        return Ok((
                            held.raw.clone(),
                            span.start - held.start,
                            span.end - held.start,
                        ));
                    }
                    built.calls.contains(&call)
                }
                _ => false,
            };
            if whole {
                let raw = chat.calls[call]
                    .raw_arguments
                    .as_ref()
                    .map_err(|reason| Fault::invalid_input(&**reason))?;
                return Ok((raw.text.clone(), span.start, span.end));
            }
        }
        // Select only the calls the receiver holds.
        Err(if piece { outside() } else { not_selected() })
    }

    /// A derived match cuts the text it was found in. A rendered match uses the source
    /// occurrences at its ends so the renderer's separators and escapes are excluded.
    /// Without a matching text in the receiver, the caller can try the canonical span.
    fn extract_found(
        texts: &[SpanText],
        found: &FoundIn,
        left: usize,
        right: usize,
    ) -> Result<Option<Value>, Fault> {
        let matches = |text: &SpanText, origin: &FoundSource| match (origin, &text.made) {
            (FoundSource::Derived(identity), Some(made)) => identity == made.derived.identity(),
            (FoundSource::At(Some(place)), None) => {
                (place.position, &place.field, &place.source)
                    == (text.position, &text.field, &text.source)
            }
            _ => false,
        };
        let missing = || Fault::invalid_input("span source is not present in this Messages value");
        let repeated = || {
            Fault::invalid_input(
                "span runs into a message this Messages value holds more than once",
            )
        };
        let unique = |origin: &FoundSource| {
            let mut held = texts
                .iter()
                .enumerate()
                .filter(|(_, text)| matches(text, origin));
            let index = held.next().map(|(index, _)| index);
            if held.next().is_some() {
                return Err(repeated());
            }
            Ok(index)
        };
        let whole = FoundSource::Derived(found.identity);
        let (first, start, last, end) = if let Some(index) =
            texts.iter().position(|text| matches(text, &whole))
        {
            (index, found.start, index, found.end)
        } else {
            let Some(sources) = &found.sources else {
                return Ok(None);
            };
            let (start, end) = (sources.start, sources.end);
            let Some(last_source) = &sources.last else {
                // All of the match is in one occurrence. Another copy holds the same text at
                // the same offsets, so choosing it cannot change the extraction.
                return texts
                    .iter()
                    .find(|text| matches(text, &sources.first))
                    .map(|text| cut_messages(std::slice::from_ref(text), start, end, left, right))
                    .transpose();
            };
            let (Some(first), Some(last)) = (unique(&sources.first)?, unique(last_source)?) else {
                return Ok(None);
            };
            if first == last {
                return Err(repeated());
            }
            if first > last {
                return Err(missing());
            }
            let mut derived_sources = HashMap::<usize, Vec<&[u8; 32]>>::new();
            for (position, identity) in &sources.derived {
                derived_sources.entry(*position).or_default().push(identity);
            }
            for text in &texts[first..=last] {
                let sources = derived_sources.get(&text.position);
                let kept = match &text.made {
                    Some(made) => sources.is_some_and(|sources| {
                        sources
                            .iter()
                            .any(|source| *source == made.derived.identity())
                    }),
                    None => sources.is_none() || !text.field.is_empty(),
                };
                if !kept {
                    return Err(missing());
                }
            }
            (first, start, last, end)
        };
        cut_messages(&texts[first..=last], start, end, left, right).map(Some)
    }

    /// `messages.extract()` of a span across texts of the conversation: the rest of its first
    /// text, every text `receiver` holds between whole, and its last text up to its end,
    /// joined with nothing between, with `left` characters before it in its first text and
    /// `right` after it in its last (S-E-9); `invalid_input` when `receiver` holds no text at
    /// one of its ends, each read in the receiver's texts.
    fn extract_across(
        mut texts: Vec<SpanText>,
        span: &Span,
        left: usize,
        right: usize,
    ) -> Result<Value, Fault> {
        texts.retain(|text| {
            text.source.is_none() && (span.position..=span.end_position).contains(&text.position)
        });
        if texts.iter().any(|text| text.made.is_some()) {
            return Err(Fault::invalid_input(
                "span source is not present in this Messages value",
            ));
        }
        // In conversation order, each text once however often the receiver holds it.
        texts.sort_by_key(|text| (text.position, text.rank));
        texts.dedup_by(|a, b| a.position == b.position && a.field == b.field);
        let place = |position: usize, field: &str| {
            texts
                .iter()
                .position(|text| text.position == position && *text.field == *field)
        };
        let (Some(first), Some(last)) = (
            place(span.position, &span.field),
            place(span.end_position, &span.end_field),
        ) else {
            return Err(outside());
        };
        if last <= first {
            return Err(outside());
        }
        cut_messages(&texts[first..=last], span.start, span.end, left, right)
    }

    /// What the spans `text.extract()` keeps of list `id` are called in a size-limit fault:
    /// the declared string's spans it reads through filters and `outermost()`, as
    /// Quarry names them.
    fn extracted_named(&self, mut id: NodeId) -> String {
        let ir = self.policy.ir();
        loop {
            match &ir.node(id).op {
                Op::Filter | Op::Call("compiler_form:outermost") => id = ir.node(id).children[0],
                Op::Pattern {
                    read: PatternRead::Spans,
                    ..
                } => return self.matches_named(id),
                _ => return "text.extract().spans() spans".to_owned(),
            }
        }
    }

    /// A non-negative integer argument, zero when omitted.
    fn count_argument(&mut self, id: NodeId, env: &mut Vec<Value>) -> Result<usize, Fault> {
        let value = self.value(id, env)?;
        if matches!(value, Value::Null | Value::Missing) {
            return Ok(0);
        }
        extraction_count(value.as_int()).ok_or_else(|| {
            Fault::error(
                FailureType::InvalidInput,
                "text.extract() bounds are non-negative integers",
            )
        })
    }
}

fn extraction_count(value: Option<&Int>) -> Option<usize> {
    match value {
        Some(Int::Small(value)) if *value >= 0 => {
            Some(usize::try_from(*value).unwrap_or(usize::MAX))
        }
        // A positive bound beyond i64 already reaches the edge of any source text.
        Some(value @ Int::Big(_)) if !value.is_negative() => Some(usize::MAX),
        _ => None,
    }
}

/// The id of item `index` of `data`, `None` for a single section's item.
fn item_id(data: &SectionData, index: usize) -> Option<Arc<str>> {
    if data.single {
        return None;
    }
    data.items[index]
        .iter()
        .find_map(|(key, value)| match value {
            Json::String(id) if &*key.text == "id" => Some(Arc::clone(id.text.as_arc())),
            _ => None,
        })
}

/// `text` kept in the windows around `ranges` (code points), as `text.extract` renders one
/// text.
fn windows(
    text: &SpanText,
    ranges: &[(usize, usize)],
    left: usize,
    right: usize,
    head: usize,
    out: &mut Vec<(Arc<str>, Option<Origin>)>,
) {
    let origin = match &text.made {
        Some(made) => Origin::Derived(Arc::clone(&made.derived)),
        None => Origin::At(At {
            place: text.place.clone(),
            start: 0,
        }),
    };
    if ranges.is_empty() {
        out.push((Arc::clone(&text.text), Some(origin)));
        return;
    }
    let characters: Vec<char> = text.text.chars().collect();
    let size = characters.len();
    let slice = |start: usize, end: usize| -> String { characters[start..end].iter().collect() };
    // Whether writing `marker` for the gap `start..end` makes the text shorter in bytes.
    let shortens = |start: usize, end: usize, marker: &str| {
        end.saturating_sub(start) > marker.len()
            || slice(start, end.max(start)).len() > marker.len()
    };
    let mut windows: Vec<(usize, usize)> = ranges
        .iter()
        .map(|(start, end)| {
            (
                start.saturating_sub(left),
                end.saturating_add(right).min(size),
            )
        })
        .collect();
    if head > 0 {
        windows.push((0, head.min(size)));
    }
    windows.sort_unstable();
    let mut merged = vec![windows[0]];
    for (start, end) in windows.into_iter().skip(1) {
        let last = merged.last_mut().expect("one window");
        if shortens(last.1, start, BETWEEN) {
            merged.push((start, end));
        } else {
            last.1 = last.1.max(end);
        }
    }
    if !shortens(0, merged[0].0, BEFORE) {
        merged[0].0 = 0;
    }
    let last = merged.len() - 1;
    if !shortens(merged[last].1, size, AFTER) {
        merged[last].1 = size;
    }
    if merged == [(0, size)] {
        out.push((Arc::clone(&text.text), Some(origin)));
        return;
    }
    if merged[0].0 > 0 {
        out.push((Arc::from(BEFORE), None));
    }
    for (at, &(start, end)) in merged.iter().enumerate() {
        if at > 0 {
            out.push((Arc::from(BETWEEN), None));
        }
        let piece = Arc::from(slice(start, end));
        let source = crate::transform::origin::excerpt(&origin, &piece, start, end);
        out.push((piece, Some(source)));
    }
    if merged[last].1 < size {
        out.push((Arc::from(AFTER), None));
    }
}

/// Each scalar value of a decoded argument at its path under `path` (S-A-13, S-D-27): an
/// object's keys and a list's indexes extend the path, a `.` or `\` in a key escaped by a `\`.
/// An outer array slice's indexes start at `start`, and nested arrays' start at zero.
pub(super) fn argument_paths(
    json: &Json,
    path: &str,
    start: usize,
    out: &mut Vec<(Arc<str>, Arc<str>)>,
) -> Result<(), Fault> {
    argument_leaves(json, path, start, &mut |path, scalar| {
        argument_text(path, scalar, out)
    })
}

fn argument_text(
    path: &str,
    scalar: &Json,
    out: &mut Vec<(Arc<str>, Arc<str>)>,
) -> Result<(), Fault> {
    let text = match Value::of_json(scalar, &Place::Built)? {
        Value::Null => return Ok(()),
        Value::Text(text) => Arc::clone(text.text.as_arc()),
        other => other.scalar_text().expect("a scalar has a text"),
    };
    out.push((Arc::from(path), text));
    Ok(())
}

pub(super) fn argument_fields(
    json: &Json,
    place: &Place,
    out: &mut Vec<(Arc<str>, Arc<str>)>,
) -> Result<(), Fault> {
    placed_argument_leaves(json, place, &mut |path, scalar| {
        argument_text(path, scalar, out)
    })
}

pub(super) fn placed_argument_leaves(
    json: &Json,
    place: &Place,
    visit: &mut impl FnMut(&str, &Json) -> Result<(), Fault>,
) -> Result<(), Fault> {
    match (json, place) {
        (_, Place::CallField(_, path)) => argument_leaves(json, path, 0, visit),
        (_, Place::CallArraySlice(_, path, start) | Place::CutArgument(_, path, start)) => {
            argument_leaves(json, path, *start, visit)
        }
        (Json::Array(items), Place::CallItems(_, paths) | Place::CutArgumentItems(_, paths)) => {
            for (item, path) in items.iter().zip(paths.iter()) {
                argument_leaves(item, path, 0, visit)?;
            }
            Ok(())
        }
        _ => unreachable!("argument fields come from a call"),
    }
}

fn argument_leaves(
    json: &Json,
    path: &str,
    start: usize,
    visit: &mut impl FnMut(&str, &Json) -> Result<(), Fault>,
) -> Result<(), Fault> {
    match json {
        Json::Object(entries) => {
            for (key, value) in entries.iter() {
                let mut grown = String::with_capacity(path.len() + key.text.len() + 1);
                grown.push_str(path);
                grown.push('.');
                for character in key.text.chars() {
                    if matches!(character, '.' | '\\') {
                        grown.push('\\');
                    }
                    grown.push(character);
                }
                argument_leaves(value, &grown, 0, visit)?;
            }
        }
        Json::Array(items) => {
            for (index, value) in items.iter().enumerate() {
                argument_leaves(value, &format!("{path}.{}", start + index), 0, visit)?;
            }
        }
        scalar => {
            #[cfg(feature = "fakes")]
            crate::services::work::record(crate::services::work::Work::TextValue, 1);
            visit(path, scalar)?;
        }
    }
    Ok(())
}

fn argument_locations(raw: &str) -> crate::services::json::ScalarLocations {
    let Ok((json, locations)) = Json::located_scalars(raw) else {
        return HashMap::new();
    };
    let mut locations = locations.into_iter();
    let mut fields = HashMap::new();
    let mut points = CodePoints {
        text: raw,
        byte: 0,
        point: 0,
    };
    let _ = argument_leaves(&json, "arguments", 0, &mut |path, scalar| {
        let range = locations
            .next()
            .expect("a location for every parsed scalar");
        let point = points.at(range.start);
        let value = Value::of_json(scalar, &Place::Built)?;
        if let Some(decoded) = value.scalar_text() {
            let location = crate::services::json::ScalarLocation::new(point, &raw[range], &decoded);
            fields.insert(Arc::from(path), location);
        }
        Ok(())
    });
    fields
}

/// Byte offsets of one text to code-point offsets: each offset is counted from the last one
/// read, forward or back, so offsets read in any order near each other cost their distance.
pub(super) struct CodePoints<'t> {
    text: &'t str,
    byte: usize,
    point: usize,
}

impl<'t> CodePoints<'t> {
    pub(super) fn new(text: &'t str) -> CodePoints<'t> {
        CodePoints {
            text,
            byte: 0,
            point: 0,
        }
    }

    /// The code-point offset of byte offset `at`, a character boundary.
    pub(super) fn at(&mut self, at: usize) -> usize {
        if at >= self.byte {
            self.point += self.text[self.byte..at].chars().count();
        } else {
            self.point -= self.text[at..self.byte].chars().count();
        }
        self.byte = at;
        self.point
    }
}
