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

//! Lists of spans read one span at a time (S-C-13, PM-42, PM-71): a declared string's
//! matches, a filter of a list, `outermost()` of a list in conversation order and `union()`
//! of two such lists. A reader that stops once its value is known, such as `any`, `all`,
//! a count compared with a number or `text.extract()`, finds no further match, and a list
//! read this way is never bounded by `max_comprehension_size`, since none is kept. A reader
//! that stops early finds a text's matches in batches that grow fourfold, each a prefix of
//! the text's match sequence; a reader that reads every span, and a kept list, finds them in
//! one search.
//!
//! Whether a declared string's texts come in conversation order is read from where each
//! text lies, before any is searched; only texts out of that order are searched for whether
//! they hold a match. `outermost()` or
//! `union()` of matches out of that order, such as in a value that holds one message twice,
//! finds every span first and reads the whole-list result, still with no item limit, as
//! Quarry sorts them.
//!
//! Leading `not c inside S` guards through `and`, and `c inside S` guards through `or` in
//! `all`, leave unread every tool call that a successful closed place selection `S` holds
//! whole. Its arguments are neither decoded nor searched (PM-71).
//!
//! A closed, model-free list several early-stopping readers read is found once per binding
//! ([`Shared`]), so `len(S) > 0 and len(S) > 1 and ...` reads `S` only as far as its
//! furthest reader.

use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::sync::Arc;

use super::MemoKey;
use super::Run;
use super::spans::Found;
use super::spans::MAX_TEXT_SPANS;
use super::spans::Reading;
use super::spans::SpanText;
use crate::eval::span::Cover;
use crate::eval::span::MATERIALIZATION_CHECK_INTERVAL;
use crate::eval::span::Sweep;
use crate::eval::span::outermost_checked;
use crate::eval::span::union;
use crate::eval::span::union_checked;
use crate::foundation::fault::Fault;
use crate::foundation::ir::Cost;
use crate::foundation::ir::Ir;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::PatternId;
use crate::foundation::ir::Ty;
use crate::foundation::span_stream::{prunable_span_source, span_list};
use crate::load::reads::SpanGuard;
use crate::pattern::Range;
use crate::pattern::compiled::merge_ordered;
use crate::services::span::Span;
use crate::services::value::Value;
use crate::transform::origin::Derived;
use crate::transform::origin::Origin;

/// The matches of a text's first batch, which a reader that stops early rarely passes.
const FIRST_BATCH: usize = 64;
/// How many times larger each later batch of one text is.
const GROWTH: usize = 4;
/// A batch size that stands for every match of the text: one search with no cap.
const WHOLE: usize = usize::MAX;

/// One span of a list, or the fault of reading it in its place.
pub(super) type Item = Result<Arc<Span>, Fault>;

/// Which of a declared string's patterns, by their index among its strings, matched a span,
/// which `text.extract()` caps per pattern; `None` for a span
/// read from a list evaluated whole, which is never capped.
#[derive(Clone, Default)]
pub(super) enum Matched {
    #[default]
    None,
    One(u32),
    Many(Arc<[u32]>),
}

impl Matched {
    pub(super) fn indexes(&self) -> &[u32] {
        match self {
            Matched::None => &[],
            Matched::One(index) => std::slice::from_ref(index),
            Matched::Many(indexes) => indexes,
        }
    }
}

/// A list of spans read one span at a time.
pub(super) enum Stream {
    /// A declared string's matches, text by text.
    Strings(Box<Strings>),
    /// The spans of `inner` the filter's `test` keeps; `tested` when the last fault read was
    /// the test's.
    Filter {
        inner: Box<Stream>,
        test: NodeId,
        tested: bool,
    },
    /// `outermost()` of a list in conversation order.
    Outermost(Box<Outer>),
    /// `union()` of two lists in conversation order.
    Union(Box<Merge>),
    /// A list `text.extract()` cuts around, capped per pattern before `outermost()` reads it.
    Capped(Box<Cap>),
    /// A list evaluated whole.
    Listed(std::vec::IntoIter<Item>),
    /// A closed list several readers read ([`Run::span_reader`]), from span `next` on.
    Shared { key: MemoKey, next: usize },
}

/// A closed list of spans its readers share: the spans read so far, the rest of the list,
/// `None` once it ended, and the stop that ended its reading, so each reader that stops
/// early reads only as far as the furthest one read and the list is found once.
pub(super) struct Shared {
    read: Vec<Item>,
    rest: Option<Stream>,
    stopped: Option<Fault>,
}

/// The texts a declared string's matches are found in, and the text being read.
pub(super) struct Strings {
    names: Box<[PatternId]>,
    texts: VecDeque<Found>,
    reading: Option<Batch>,
    /// The size of each text's first batch, [`WHOLE`] for one search with no cap.
    first: usize,
    /// How many texts were begun, which tells the text being read apart from the one before.
    begun: usize,
    /// Whether the last item read was the fault of a whole text, all earlier texts read.
    between: bool,
}

/// One text's matches found so far: a prefix of its match sequence as byte ranges, with the
/// patterns each matched when the string has several, the next one to read, the size of the
/// batch that found them, the last byte and code-point offset placed, and the last range
/// read with the offsets before it.
struct Batch {
    text: SpanText,
    ranges: Vec<Range>,
    matched: Vec<Matched>,
    next: usize,
    size: usize,
    whole: bool,
    at: (usize, usize),
    last: Option<((usize, usize), (usize, usize))>,
}

/// `outermost()` of a list in conversation order, read through a [`Sweep`]; a fault read
/// after a whole text waits in `pending` behind the span the sweep settled before it.
pub(super) struct Outer {
    inner: Stream,
    sweep: Sweep<Matched>,
    done: bool,
    pending: Option<Fault>,
    last: Matched,
}

/// Two lists in conversation order merged as they are read: the spans of each start of a
/// text, both lists' spans that start there taken together, are `union()`ed. A fault read
/// while a start was taken waits in `pending` behind that start's spans.
pub(super) struct Merge {
    sides: [Stream; 2],
    heads: [Option<Item>; 2],
    ended: [bool; 2],
    ready: VecDeque<Arc<Span>>,
    pending: Option<Fault>,
    done: bool,
}

/// A list `text.extract()` cuts around, as Quarry caps what `outermost()` reads there:
/// past [`MAX_TEXT_SPANS`] spans of one pattern in one text, the next runs to the end of its
/// text and the text's later spans are left out.
pub(super) struct Cap {
    inner: Stream,
    text: usize,
    counts: HashMap<u32, usize>,
    last: Matched,
}

/// Where a span starts in conversation order, which a list in that order never goes back on:
/// its start point, which tells apart inexact spans placed at one range (S-G-18).
fn start_key(span: &Span) -> (usize, usize, (usize, usize)) {
    (span.position, span.rank, span.start_point())
}

impl Stream {
    /// A list evaluated whole, read one span at a time.
    pub(super) fn listed(spans: Vec<Arc<Span>>) -> Stream {
        Stream::Listed(spans.into_iter().map(Ok).collect::<Vec<_>>().into_iter())
    }

    /// The list's next span, `None` past its last. A fault is one item in its place; after a
    /// fault in a list `outermost()` or `union()` read, nothing more is read.
    pub(super) fn next(&mut self, run: &mut Run<'_>, env: &mut Vec<Value>) -> Option<Item> {
        match self {
            Stream::Strings(strings) => strings.next(run),
            Stream::Filter {
                inner,
                test,
                tested,
            } => loop {
                let span = match inner.next(run, env)? {
                    Ok(span) => span,
                    Err(fault) => {
                        *tested = false;
                        return Some(Err(fault));
                    }
                };
                env.push(Value::Span(Arc::clone(&span)));
                let kept = run.bool_of(*test, env);
                env.pop();
                match kept {
                    Ok(Value::Bool(true)) => return Some(Ok(span)),
                    Ok(_) => {}
                    Err(fault) => {
                        *tested = true;
                        return Some(Err(fault));
                    }
                }
            },
            Stream::Outermost(outer) => outer.next(run, env),
            Stream::Union(merge) => merge.next(run, env),
            Stream::Capped(cap) => cap.next(run, env),
            Stream::Listed(items) => items.next(),
            Stream::Shared { key, next } => {
                let item = run.shared_item(key, *next, env)?;
                *next += 1;
                Some(item)
            }
        }
    }

    /// Whether the list's spans come in conversation order, each start at or after the one
    /// before, as `outermost()` and `union()` read them.
    fn in_order(&self, run: &mut Run<'_>) -> Result<bool, Fault> {
        match self {
            Stream::Strings(strings) => run.texts_in_order(strings),
            Stream::Filter { inner, .. } => inner.in_order(run),
            Stream::Capped(cap) => cap.inner.in_order(run),
            Stream::Outermost(_) | Stream::Union(_) => Ok(true),
            // A reader's list, which no `outermost()` or `union()` reads.
            Stream::Listed(_) | Stream::Shared { .. } => Ok(false),
        }
    }

    /// Reads every span of the list in one search per text, for a reader that reads them all.
    fn read_whole(&mut self) {
        match self {
            Stream::Strings(strings) => strings.first = WHOLE,
            Stream::Filter { inner, .. } => inner.read_whole(),
            Stream::Outermost(outer) => outer.inner.read_whole(),
            Stream::Capped(cap) => cap.inner.read_whole(),
            Stream::Union(merge) => merge.sides.iter_mut().for_each(Stream::read_whole),
            Stream::Listed(_) | Stream::Shared { .. } => {}
        }
    }

    /// Whether the last fault read was that of a whole text, read after every earlier text.
    fn fault_between_texts(&self) -> bool {
        match self {
            Stream::Strings(strings) => strings.between,
            Stream::Filter { inner, tested, .. } => !tested && inner.fault_between_texts(),
            _ => false,
        }
    }

    /// The patterns that matched the last span read (see [`Matched`]).
    pub(super) fn matched(&self) -> Matched {
        match self {
            Stream::Strings(strings) => strings.matched(),
            Stream::Filter { inner, .. } => inner.matched(),
            Stream::Outermost(outer) => outer.last.clone(),
            Stream::Capped(cap) => cap.last.clone(),
            Stream::Union(_) | Stream::Listed(_) | Stream::Shared { .. } => Matched::None,
        }
    }

    /// The number of the text the last span read was found in.
    fn text_number(&self) -> usize {
        match self {
            Stream::Strings(strings) => strings.begun,
            Stream::Filter { inner, .. } => inner.text_number(),
            _ => 0,
        }
    }

    /// The span from the start of the last span read to the end of its text.
    fn rest(&self, run: &Run<'_>) -> Option<Arc<Span>> {
        match self {
            Stream::Strings(strings) => strings.rest(run),
            Stream::Filter { inner, .. } => inner.rest(run),
            _ => None,
        }
    }

    /// Leaves the rest of the text being read unread.
    fn end_text(&mut self) {
        match self {
            Stream::Strings(strings) => strings.reading = None,
            Stream::Filter { inner, .. } => inner.end_text(),
            _ => {}
        }
    }
}

/// The fault of a list read out of the order it was found to be in.
fn disorder() -> Fault {
    Fault::unsupported(
        "A list of spans read out of conversation order",
        "read the spans in conversation order",
    )
}

impl Strings {
    fn new(names: Box<[PatternId]>, texts: Vec<Found>) -> Strings {
        Strings {
            names,
            texts: texts.into(),
            reading: None,
            first: FIRST_BATCH,
            begun: 0,
            between: false,
        }
    }

    /// The matches of `names` in `text` alone.
    pub(super) fn of_text(names: &[PatternId], text: SpanText) -> Strings {
        Strings::new(names.into(), vec![Ok(text)])
    }

    fn next(&mut self, run: &mut Run<'_>) -> Option<Item> {
        self.between = false;
        loop {
            if let Some(batch) = &mut self.reading {
                if batch.next < batch.ranges.len() {
                    if batch.next.is_multiple_of(64)
                        && let Err(fault) = run.check_stop()
                    {
                        self.reading = None;
                        self.texts.clear();
                        return Some(Err(fault));
                    }
                    let range = batch.ranges[batch.next];
                    batch.next += 1;
                    batch.last = Some((range, batch.at));
                    if let Some(span) = run.place_range(&batch.text, &mut batch.at, range) {
                        return Some(Ok(Arc::new(span)));
                    }
                    // A made text's range that reads no place ends the text.
                    self.reading = None;
                    return Some(Err(Fault::unsupported(
                        "Spans of made text that reads no conversation place",
                        "read spans of conversation text",
                    )));
                }
                if batch.whole {
                    self.reading = None;
                    continue;
                }
                batch.size = batch.size.saturating_mul(GROWTH);
                if let Err(fault) = run.find_batch(&self.names, batch) {
                    self.reading = None;
                    return Some(Err(fault));
                }
                continue;
            }
            let text = match self.texts.pop_front()? {
                Ok(text) => text,
                Err(fault) => {
                    self.between = true;
                    return Some(Err(fault));
                }
            };
            self.begun += 1;
            let mut batch = Batch {
                text,
                ranges: Vec::new(),
                matched: Vec::new(),
                next: 0,
                size: self.first,
                whole: false,
                at: (0, 0),
                last: None,
            };
            if let Err(fault) = run.find_batch(&self.names, &mut batch) {
                return Some(Err(fault));
            }
            self.reading = Some(batch);
        }
    }

    fn matched(&self) -> Matched {
        let Some(batch) = &self.reading else {
            return Matched::None;
        };
        if batch.next == 0 {
            return Matched::None;
        }
        batch
            .matched
            .get(batch.next - 1)
            .cloned()
            .unwrap_or(Matched::One(0))
    }

    fn rest(&self, run: &Run<'_>) -> Option<Arc<Span>> {
        let batch = self.reading.as_ref()?;
        let ((start, _), mut at) = batch.last?;
        run.place_range(&batch.text, &mut at, (start, batch.text.text.len()))
            .map(Arc::new)
    }

    /// Leaves unread the tool-call texts `cover`, the whole places of a filter's
    /// `not c inside S`, holds: every span of them would be dropped (PM-71).
    fn drop_calls(&mut self, cover: &Cover) {
        self.texts.retain(|text| {
            let Ok(text) = text else {
                return true;
            };
            let call_text = &*text.field == "raw_arguments" || text.field.starts_with("arguments");
            !(call_text
                && text.made.is_none()
                && text.source.is_none()
                && cover.covers_whole_event(text.position))
        });
    }
}

impl Outer {
    fn next(&mut self, run: &mut Run<'_>, env: &mut Vec<Value>) -> Option<Item> {
        loop {
            if self.done {
                return self.pending.take().map(Err);
            }
            let span = match self.inner.next(run, env) {
                None => {
                    self.done = true;
                    let kept = self.sweep.finish();
                    return self.kept(kept);
                }
                Some(Err(fault)) => {
                    self.done = true;
                    // A whole text that cannot be read follows every text read before it, so
                    // the span the sweep holds is settled and comes first.
                    if self.inner.fault_between_texts()
                        && let Some(kept) = self.sweep.finish()
                    {
                        self.pending = Some(fault);
                        return self.kept(Some(kept));
                    }
                    return Some(Err(fault));
                }
                Some(Ok(span)) => span,
            };
            let read = if span.whole || span.across() {
                Err(disorder())
            } else {
                let matched = self.inner.matched();
                self.sweep.push(span, matched).map_err(|_| disorder())
            };
            match read {
                Ok(Some(kept)) => return self.kept(Some(kept)),
                Ok(None) => {}
                Err(fault) => {
                    self.done = true;
                    return Some(Err(fault));
                }
            }
        }
    }

    fn kept(&mut self, kept: Option<(Arc<Span>, Matched)>) -> Option<Item> {
        let (span, matched) = kept?;
        self.last = matched;
        Some(Ok(span))
    }
}

impl Merge {
    fn next(&mut self, run: &mut Run<'_>, env: &mut Vec<Value>) -> Option<Item> {
        loop {
            if let Some(span) = self.ready.pop_front() {
                return Some(Ok(span));
            }
            if let Some(fault) = self.pending.take() {
                self.done = true;
                return Some(Err(fault));
            }
            if self.done {
                return None;
            }
            for side in 0..2 {
                self.pull(side, run, env);
            }
            if let Some(fault) = self.head_fault() {
                self.done = true;
                return Some(Err(fault));
            }
            // The earliest start either list reads next, and each list's spans that start
            // there, the first list's first, as `union()` keeps them.
            let start = self
                .heads
                .iter()
                .filter_map(|head| match head {
                    Some(Ok(span)) => Some(start_key(span)),
                    _ => None,
                })
                .min();
            let Some(start) = start else {
                self.done = true;
                return None;
            };
            let mut taken: [Vec<Arc<Span>>; 2] = [Vec::new(), Vec::new()];
            for (side, spans) in taken.iter_mut().enumerate() {
                loop {
                    match &self.heads[side] {
                        Some(Ok(span)) if start_key(span) == start => {
                            spans.push(Arc::clone(span));
                            self.heads[side] = None;
                            self.pull(side, run, env);
                        }
                        Some(Ok(span)) if start_key(span) < start => {
                            self.heads[side] = Some(Err(disorder()));
                            break;
                        }
                        _ => break,
                    }
                }
            }
            // The spans taken start before what either list reads next, a fault included.
            if taken[0].len() + taken[1].len() <= MATERIALIZATION_CHECK_INTERVAL {
                self.ready.extend(union(&taken[0], &taken[1]));
            } else {
                match union_checked(&taken[0], &taken[1]) {
                    Ok(spans) => self.ready.extend(spans),
                    Err(fault) => {
                        self.done = true;
                        return Some(Err(fault));
                    }
                }
            }
            self.pending = self.head_fault();
        }
    }

    /// Reads list `side`'s next span into its head, unless it holds one or has ended.
    fn pull(&mut self, side: usize, run: &mut Run<'_>, env: &mut Vec<Value>) {
        if self.heads[side].is_none() && !self.ended[side] {
            self.heads[side] = self.sides[side].next(run, env);
            self.ended[side] = self.heads[side].is_none();
        }
    }

    /// A fault either list read, which ends the union.
    fn head_fault(&mut self) -> Option<Fault> {
        self.heads.iter_mut().find_map(|head| match head {
            Some(Err(_)) => head.take().and_then(Result::err),
            _ => None,
        })
    }
}

impl Cap {
    fn new(inner: Stream) -> Cap {
        Cap {
            inner,
            text: 0,
            counts: HashMap::new(),
            last: Matched::None,
        }
    }

    fn next(&mut self, run: &mut Run<'_>, env: &mut Vec<Value>) -> Option<Item> {
        let span = match self.inner.next(run, env)? {
            Ok(span) => span,
            Err(fault) => return Some(Err(fault)),
        };
        self.last = self.inner.matched();
        let text = self.inner.text_number();
        if text != self.text {
            self.text = text;
            self.counts.clear();
        }
        let mut over = false;
        for index in self.last.indexes() {
            let count = self.counts.entry(*index).or_insert(0);
            *count += 1;
            over |= *count > MAX_TEXT_SPANS;
        }
        if over && let Some(rest) = self.inner.rest(run) {
            self.inner.end_text();
            return Some(Ok(rest));
        }
        Some(Ok(span))
    }
}

impl Run<'_> {
    pub(super) fn finder_spans_like_strings(&self, alias: &str) -> bool {
        self.policy
            .finders()
            .get(alias)
            .is_some_and(|finder| finder.one_at_a_time)
    }

    /// Whether node `id` is a list of spans this module reads one span at a time: a declared
    /// string's spans, or a filter, `outermost()` or `union()` of such lists.
    pub(super) fn span_list(&self, id: NodeId) -> bool {
        span_list(self.policy.ir(), id, |alias| {
            self.policy
                .finders()
                .get(alias)
                .is_some_and(|finder| finder.one_at_a_time)
        })
    }

    /// List `id` as the stream node `reader` reads, or `None` as for [`Run::span_stream`].
    /// A closed, model-free list that several nodes read, or whose reader is itself read
    /// several times, as `len(S)` is in `len(S) > 0 and len(S) > 1`, is shared by the
    /// binding: found once, as far as its furthest reader reads.
    pub(super) fn span_reader(
        &mut self,
        id: NodeId,
        reader: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Option<Stream>, Fault> {
        if !self.span_list(id) {
            return Ok(None);
        }
        let facts = self.policy.ir().facts(id);
        let shared = facts.free.is_empty()
            && facts.cost < Cost::Paid
            && !facts.effect
            && !self.plan.reads_capture[id.index()]
            && (self.plan.readers[id.index()] > 1 || self.plan.readers[reader.index()] > 1);
        if !shared {
            return self.span_stream(id, env);
        }
        let key = self.key(id, env);
        // A list whose reading a stop ended is found anew.
        if self
            .shared
            .get(&key)
            .is_some_and(|entry| entry.stopped.is_some())
        {
            self.shared.remove(&key);
        }
        if !self.shared.contains_key(&key) {
            let Some(rest) = self.span_stream(id, env)? else {
                return Ok(None);
            };
            self.shared.insert(
                key.clone(),
                Shared {
                    read: Vec::new(),
                    rest: Some(rest),
                    stopped: None,
                },
            );
        }
        Ok(Some(Stream::Shared { key, next: 0 }))
    }

    /// Span `at` of the shared list `key`, read from the rest of the list when no reader read
    /// it yet; `None` past its last. A stop is never kept as a span: every reader past the
    /// spans read before it reads the stop, and the list is found anew after it.
    fn shared_item(&mut self, key: &MemoKey, at: usize, env: &mut Vec<Value>) -> Option<Item> {
        let entry = self.shared.get_mut(key)?;
        if let Some(item) = entry.read.get(at) {
            return Some(item.clone());
        }
        if let Some(stop) = &entry.stopped {
            return Some(Err(stop.clone()));
        }
        let mut rest = entry.rest.take()?;
        let item = rest.next(self, env);
        if let Some(entry) = self.shared.get_mut(key) {
            match &item {
                Some(Err(fault)) if fault.is_stop() => entry.stopped = Some(fault.clone()),
                Some(read) => {
                    entry.read.push(read.clone());
                    entry.rest = Some(rest);
                }
                None => {}
            }
        }
        item
    }

    /// The collection `id` quantifier `reader` reads through its filter's `test`, as a
    /// stream: a declared string's spans with the tool calls the test drops whole left unread
    /// (PM-71), or the list [`Run::span_reader`] reads; `None` when it is no list of spans.
    pub(super) fn quantified_spans(
        &mut self,
        id: NodeId,
        guard: SpanGuard,
        reader: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Option<Stream>, Fault> {
        if let Some(stream) = self.pruned_stream(id, guard, env, false)? {
            return Ok(Some(stream));
        }
        self.span_reader(id, reader, env)
    }

    /// List `id` as a stream, or `None` when [`Run::span_list`] does not name it.
    pub(super) fn span_stream(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Option<Stream>, Fault> {
        self.make_stream(id, env, false, None)
    }

    /// List `id` as the stream `text.extract()` cuts around, whose `outermost()` reads its
    /// list capped as [`Cap`] caps it.
    pub(super) fn cut_stream(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Option<Stream>, Fault> {
        self.make_stream(id, env, true, None)
    }

    fn make_stream(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
        cut: bool,
        cover: Option<&Cover>,
    ) -> Result<Option<Stream>, Fault> {
        if !self.span_list(id) {
            return Ok(None);
        }
        let node = self.policy.ir().node(id);
        match &node.op {
            Op::Pattern { strings, .. } => {
                let names = strings.clone();
                let texts = self.pattern_texts(id, env, cover)?;
                let mut strings = Strings::new(names, texts);
                if let Some(cover) = cover {
                    strings.drop_calls(cover);
                }
                Ok(Some(Stream::Strings(Box::new(strings))))
            }
            Op::Model {
                operation: "compiler_form:model.spans",
                ..
            } => {
                let value = self.span_source_value(id, env)?;
                self.places(&value, Reading::Texts)
                    .map(Stream::listed)
                    .map(Some)
            }
            Op::Filter => {
                let (source, test) = (
                    node.children[0],
                    *node.children.last().expect("a filter has a test"),
                );
                let guard = SpanGuard { test, when: false };
                let inner = match self.pruned_stream(source, guard, env, cut)? {
                    Some(stream) => stream,
                    None => match self.make_stream(source, env, cut, None)? {
                        Some(inner) => inner,
                        None => return Ok(None),
                    },
                };
                Ok(Some(Stream::Filter {
                    inner: Box::new(inner),
                    test,
                    tested: false,
                }))
            }
            Op::Call("compiler_form:outermost") => {
                let input = node.children[0];
                // An outermost of a compound union reads the union's source lists whole.
                // The outermost operation consumes the intermediate union.
                if !cut && self.policy.ir().node(input).op == Op::Call("compiler_form:union") {
                    let value = self.span_source_value(id, env)?;
                    return self
                        .places(&value, Reading::Texts)
                        .map(Stream::listed)
                        .map(Some);
                }
                let Some(mut inner) = self.make_stream(input, env, cut, None)? else {
                    return Ok(None);
                };
                if cut {
                    inner = Stream::Capped(Box::new(Cap::new(inner)));
                }
                if !inner.in_order(self)? {
                    let found = self
                        .drained(inner, env)
                        .and_then(|spans| outermost_checked(&spans));
                    return Ok(Some(Self::whole_list(found)));
                }
                Ok(Some(Stream::Outermost(Box::new(Outer {
                    inner,
                    sweep: Sweep::default(),
                    done: false,
                    pending: None,
                    last: Matched::None,
                }))))
            }
            Op::Call("compiler_form:union") => {
                self.make_union_stream(&node.children, env, cut, cover)
            }
            _ => Ok(None),
        }
    }

    fn make_union_stream(
        &mut self,
        children: &[NodeId],
        env: &mut Vec<Value>,
        cut: bool,
        cover: Option<&Cover>,
    ) -> Result<Option<Stream>, Fault> {
        let leaves = collect_union_leaves(self.policy.ir(), children);
        let mut streams = Vec::with_capacity(leaves.len());
        for leaf in leaves {
            let Some(stream) = self.make_stream(leaf, env, cut, cover)? else {
                return Ok(None);
            };
            streams.push(stream);
        }
        let mut all_in_order = true;
        for stream in &mut streams {
            if !stream.in_order(self)? {
                all_in_order = false;
                break;
            }
        }
        if !all_in_order {
            let found = (|| {
                let mut all = Vec::new();
                for stream in streams {
                    all.extend(self.drained(stream, env)?);
                }
                union_checked(&all, &[])
            })();
            return Ok(Some(Self::whole_list(found)));
        }
        let merge_pair = |a: Stream, b: Stream| {
            Stream::Union(Box::new(Merge {
                sides: [a, b],
                heads: [None, None],
                ended: [false, false],
                ready: VecDeque::new(),
                pending: None,
                done: false,
            }))
        };
        if streams.is_empty() {
            return Ok(Some(Stream::Listed(Vec::new().into_iter())));
        }
        if streams.len() == 1 {
            let only = streams.pop().expect("single stream");
            return Ok(Some(merge_pair(
                only,
                Stream::Listed(Vec::new().into_iter()),
            )));
        }
        while streams.len() > 1 {
            let mut next = Vec::with_capacity(streams.len().div_ceil(2));
            let mut iter = streams.into_iter();
            while let Some(left) = iter.next() {
                match iter.next() {
                    Some(right) => next.push(merge_pair(left, right)),
                    None => next.push(left),
                }
            }
            streams = next;
        }
        Ok(Some(streams.pop().expect("balanced merge root")))
    }

    /// Every span of `stream`, with no item limit, as Quarry sorts a list read out of
    /// conversation order.
    fn drained(
        &mut self,
        mut stream: Stream,
        env: &mut Vec<Value>,
    ) -> Result<Vec<Arc<Span>>, Fault> {
        stream.read_whole();
        let mut spans = Vec::new();
        while let Some(item) = stream.next(self, env) {
            spans.push(item?);
        }
        Ok(spans)
    }

    /// A list `outermost()` or `union()` built whole, or its one fault.
    fn whole_list(found: Result<Vec<Arc<Span>>, Fault>) -> Stream {
        match found {
            Ok(spans) => Stream::listed(spans),
            Err(fault) => Stream::Listed(vec![Err(fault)].into_iter()),
        }
    }

    /// Whether the texts of `strings` that hold a match each lie after the one before in
    /// conversation order, as Quarry's `_matching_texts` and `_texts_in_order` read
    /// them: texts of the conversation (no input-section text), each in its own place, or a
    /// text made from one such text alone, whose matches keep the order of the text they were
    /// made from. Where the texts lie is read first, and only texts out of that order are
    /// searched for whether they hold a match.
    fn texts_in_order(&mut self, strings: &Strings) -> Result<bool, Fault> {
        let texts: Vec<&SpanText> = strings.texts.iter().flatten().collect();
        if self.places_in_order(&texts) {
            return Ok(true);
        }
        let mut matching = Vec::with_capacity(texts.len());
        for text in texts {
            if self.holds_any(&strings.names, text)? {
                matching.push(text);
            }
        }
        Ok(self.places_in_order(&matching))
    }

    /// Whether each of `texts` lies after the one before in conversation order.
    fn places_in_order(&self, texts: &[&SpanText]) -> bool {
        let mut last: Option<(usize, usize)> = None;
        for text in texts {
            let Some(place) = self.text_order(text) else {
                return false;
            };
            if last.is_some_and(|last| place <= last) {
                return false;
            }
            last = Some(place);
        }
        true
    }

    /// Whether any of `names` matches in `text`.
    fn holds_any(&mut self, names: &[PatternId], text: &SpanText) -> Result<bool, Fault> {
        let policy = self.policy;
        let job = self.job(&text.text);
        for name in names {
            if self.search(text.text.len(), || {
                policy.bank().holds(&job, *name, &text.text)
            })? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Where `text` lies in conversation order, its position and its field's rank, or `None`
    /// for input-section text or a text made from several texts.
    fn text_order(&self, text: &SpanText) -> Option<(usize, usize)> {
        if text.source.is_some() {
            return None;
        }
        let Some(made) = &text.made else {
            return Some((text.position, text.rank));
        };
        let place = only_source(&made.derived)?;
        let located = self.locate(place)?;
        located
            .source
            .is_none()
            .then_some((located.position, located.rank))
    }

    /// The first `batch.size` ranges of the S-D-13 union of `names`' match sequences in the
    /// batch's text, or all of them, with the patterns that matched each: each pattern stops
    /// at that many matches, which holds the union's first that many (PM-42).
    fn find_batch(&mut self, names: &[PatternId], batch: &mut Batch) -> Result<(), Fault> {
        let policy = self.policy;
        self.check_stop()?;
        let job = self.job(&batch.text.text);
        let size = batch.size;
        let cap = (size != WHOLE).then_some(size);
        if let [name] = names {
            let mut ranges = self.search(batch.text.text.len(), || {
                policy.bank().sequence(&job, *name, &batch.text.text, cap)
            })?;
            self.check_stop()?;
            batch.whole = ranges.len() < size;
            ranges.truncate(size);
            batch.ranges = ranges;
            batch.matched.clear();
            return Ok(());
        }
        let mut sequences = Vec::with_capacity(names.len());
        let mut whole = true;
        for name in names {
            let ranges = self.search(batch.text.text.len(), || {
                policy.bank().sequence(&job, *name, &batch.text.text, cap)
            })?;
            whole &= ranges.len() < size;
            sequences.push(ranges.into_iter());
        }
        let limit = if whole { WHOLE } else { size };
        let mut ranges = Vec::new();
        let mut matched = Vec::new();
        let mut indexes = Vec::new();
        let take_indexes = |indexes: &mut Vec<u32>| {
            let matched = match indexes.as_slice() {
                [index] => Matched::One(*index),
                _ => Matched::Many(Arc::from(indexes.as_slice())),
            };
            indexes.clear();
            matched
        };
        merge_ordered(
            sequences,
            || self.check_stop(),
            |range, index| {
                if ranges.last() != Some(&range) {
                    if !indexes.is_empty() {
                        matched.push(take_indexes(&mut indexes));
                    }
                    if ranges.len() == limit {
                        return false;
                    }
                    ranges.push(range);
                }
                indexes.push(u32::try_from(index).expect("a string has fewer than 2^32 patterns"));
                true
            },
        )?;
        if !indexes.is_empty() {
            matched.push(take_indexes(&mut indexes));
        }
        batch.ranges = ranges;
        batch.matched = matched;
        batch.whole = whole;
        Ok(())
    }

    /// `$s.spans(value)` (S-D-27) kept as a list: one span past `max_comprehension_size`
    /// fails the rule as it is found (S-C-13).
    pub(super) fn string_spans(
        &mut self,
        id: NodeId,
        names: &[PatternId],
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let texts = self.pattern_texts(id, env, None)?;
        self.kept_matches(id, Strings::new(names.into(), texts), env)
    }

    /// The source a filter `[c for c in source if test]` keeps a list of: a declared
    /// string's spans whose tool calls the test drops whole are left unread (PM-71), and its
    /// other matches count toward `max_comprehension_size` as the list is found; any other
    /// source, the value of the source node.
    pub(super) fn filter_source(
        &mut self,
        source: NodeId,
        test: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let guard = SpanGuard { test, when: false };
        if !prunable_span_source(self.policy.ir(), source) {
            return self.selected_message_source(source, Some(test), env);
        }
        let Some(cover) = self.dropping(guard, env) else {
            return self.value(source, env);
        };
        let node = self.policy.ir().node(source);
        if node.op == Op::Call("compiler_form:union") {
            let spans = self.union_spans(&node.children, env, Some(&cover))?;
            return self.kept_spans(spans, "union() spans");
        }
        self.pruned_matches(source, env, &cover)
    }

    /// The spans a union or outermost consumes. A nested union contributes its distinct
    /// ranges to that operation. Each leaf still applies its own list limit.
    pub(super) fn span_operand(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
        cover: Option<&Cover>,
    ) -> Result<Vec<Arc<Span>>, Fault> {
        let node = self.policy.ir().node(id);
        match (&node.op, cover) {
            (Op::Call("compiler_form:union"), Some(_)) => {
                self.union_spans(&node.children, env, cover)
            }
            (Op::Call("compiler_form:union"), None) => {
                let spans = self.span_source_value(id, env)?;
                self.places(&spans, Reading::Texts)
            }
            (Op::Pattern { .. }, Some(cover)) => {
                let spans = self.pruned_matches(id, env, cover)?;
                self.places(&spans, Reading::Texts)
            }
            _ => self.spans_value(id, env),
        }
    }

    pub(super) fn union_spans(
        &mut self,
        children: &[NodeId],
        env: &mut Vec<Value>,
        cover: Option<&Cover>,
    ) -> Result<Vec<Arc<Span>>, Fault> {
        self.check_stop()?;
        if cover.is_some() {
            let leaves = collect_union_leaves(self.policy.ir(), children);
            let lists = self.strict(leaves.len(), |this, at| {
                this.span_operand(leaves[at], env, cover)
            })?;
            let total: usize = lists.iter().map(Vec::len).sum();
            let mut all = Vec::with_capacity(total);
            for list in lists {
                all.extend(list);
            }
            return union_checked(&all, &[]);
        }
        let both = self.strict(2, |this, at| this.span_operand(children[at], env, cover))?;
        union_checked(&both[0], &both[1])
    }

    fn pruned_matches(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
        cover: &Cover,
    ) -> Result<Value, Fault> {
        let Op::Pattern { strings, .. } = &self.policy.ir().node(id).op else {
            unreachable!("only a declared string's matches can be pruned here");
        };
        let names = strings.clone();
        let texts = self.pattern_texts(id, env, Some(cover))?;
        let mut strings = Strings::new(names, texts);
        strings.drop_calls(cover);
        self.kept_matches(id, strings, env)
    }

    /// Read a pattern or union through a filter that excludes whole places. Every branch of
    /// a union can skip the covered calls, independently of other readers of that branch.
    fn pruned_stream(
        &mut self,
        source: NodeId,
        guard: SpanGuard,
        env: &mut Vec<Value>,
        cut: bool,
    ) -> Result<Option<Stream>, Fault> {
        if !prunable_span_source(self.policy.ir(), source) {
            return Ok(None);
        }
        let Some(cover) = self.dropping(guard, env) else {
            return Ok(None);
        };
        self.make_stream(source, env, cut, Some(&cover))
    }

    /// The matches of `strings`, pattern node `id`, kept as a list: each text is searched
    /// once, as far as one match past `max_comprehension_size`.
    fn kept_matches(
        &mut self,
        id: NodeId,
        mut strings: Strings,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        strings.first = self
            .limits
            .max_comprehension_size
            .map_or(WHOLE, |bound| bound.saturating_add(1));
        let mut stream = Stream::Strings(Box::new(strings));
        let mut spans = Vec::new();
        while let Some(span) = stream.next(self, env) {
            spans.push(Value::Span(span?));
            self.bound_spans(spans.len(), || self.matches_named(id))?;
        }
        Ok(Value::List(spans.into()))
    }

    /// The number of spans of `stream`, stopped once it reaches `cap` (S-C-13, PM-42); with
    /// no cap, each text is searched once.
    pub(super) fn stream_count(
        &mut self,
        mut stream: Stream,
        cap: Option<usize>,
        env: &mut Vec<Value>,
    ) -> Result<usize, Fault> {
        if cap.is_none() {
            stream.read_whole();
        }
        let mut count = 0usize;
        while cap.is_none_or(|cap| count < cap) {
            match stream.next(self, env) {
                None => break,
                Some(span) => {
                    span?;
                    count += 1;
                }
            }
        }
        Ok(count)
    }

    /// Whole places whose spans settle a neutral operand for the reader. Walk the leading
    /// containment guards in order. Once a guard is not a successful closed place read,
    /// later guards cannot prune calls past it because doing so could hide its effects.
    pub(super) fn dropping(&mut self, guard: SpanGuard, env: &mut Vec<Value>) -> Option<Cover> {
        let ir = self.policy.ir();
        let fold = if guard.when { Op::Or } else { Op::And };
        let mut pending = Vec::new();
        let mut seen = HashSet::new();
        let mut test = Some(guard.test);
        let mut covered = Vec::new();
        while let Some(id) = test {
            if seen.insert(id) {
                let node = ir.node(id);
                if node.op == fold {
                    pending.extend(node.children.iter().rev().copied());
                } else if let Some(places) = self.guard_places(id, guard.when, env) {
                    covered.extend(places.into_iter().filter(|place| place.whole));
                } else {
                    break;
                }
            }
            test = pending.pop();
        }
        (!covered.is_empty()).then(|| Cover::new(&covered))
    }

    fn guard_places(
        &mut self,
        test: NodeId,
        when: bool,
        env: &mut Vec<Value>,
    ) -> Option<Vec<Arc<Span>>> {
        let ir = self.policy.ir();
        let node = ir.node(test);
        let inside = match (&node.op, when) {
            (Op::Inside, true) => node,
            (Op::Not, false) => ir.node(node.children[0]),
            _ => return None,
        };
        if inside.op != Op::Inside || ir.node(inside.children[0]).op != Op::Var(0) {
            return None;
        }
        let source = inside.children[1];
        let facts = ir.facts(source);
        if !facts.free.is_empty()
            || facts.cost != Cost::Pure
            || facts.effect
            || !selects_whole_places(ir, source)
        {
            return None;
        }
        let value = self.value(source, env).ok()?;
        let places = self.places(&value, Reading::Events).ok()?;
        let within = self
            .limits
            .max_comprehension_size
            .is_none_or(|bound| places.len() <= bound);
        within.then_some(places)
    }

    /// What a list of pattern node `id`'s matches is called in a size-limit fault: the
    /// string as written in the evaluating rule.
    pub(super) fn matches_named(&self, id: NodeId) -> String {
        let lowered = self.policy.lowered();
        let written = self
            .declaration
            .and_then(|rule| lowered.get(rule))
            .and_then(|rule| rule.producers.get(&id))
            .or_else(|| lowered.iter().find_map(|rule| rule.producers.get(&id)))
            .map_or("$", String::as_str);
        format!("{written}.spans() spans")
    }
}

/// The distinct non-`union` operands of a `union(...)` DAG in left-to-right first-seen order.
/// Because `union` is associative and idempotent and keeps the first occurrence on ties,
/// evaluating each distinct operand once preserves both the merged spans and the first fault.
fn collect_union_leaves(ir: &Ir, roots: &[NodeId]) -> Vec<NodeId> {
    let mut stack: Vec<NodeId> = roots.iter().rev().copied().collect();
    let mut seen_union = HashSet::new();
    let mut seen_leaf = HashSet::new();
    let mut leaves = Vec::new();
    while let Some(id) = stack.pop() {
        let node = ir.node(id);
        if node.op == Op::Call("compiler_form:union") {
            if seen_union.insert(id) {
                stack.extend(node.children.iter().rev().copied());
            }
        } else if seen_leaf.insert(id) {
            leaves.push(id);
        }
    }
    leaves
}

/// Whether a selection can yield whole conversation places (PM-71). `outermost()` and
/// `union()` preserve whole places even though their result type is a list of spans.
fn selects_whole_places(ir: &Ir, id: NodeId) -> bool {
    let mut stack = vec![id];
    let mut seen = HashSet::new();
    while let Some(current) = stack.pop() {
        if !seen.insert(current) {
            continue;
        }
        let node = ir.node(current);
        match node.op {
            Op::Call("compiler_form:outermost" | "compiler_form:union") => {
                stack.extend(node.children.iter().copied());
            }
            _ => {
                if !matches!(
                    node.ty.item().unwrap_or(&node.ty),
                    Ty::Message(_) | Ty::ToolCall | Ty::ToolResponse | Ty::SectionItem(_)
                ) {
                    return false;
                }
            }
        }
    }
    true
}

/// The one place of the conversation a made text reads, through made texts that each read
/// one text, or `None`.
fn only_source(derived: &Derived) -> Option<&crate::services::value::Place> {
    match derived.sources.as_slice() {
        [Origin::At(at)] => Some(&at.place),
        [Origin::Derived(inner)] => only_source(inner),
        _ => None,
    }
}
