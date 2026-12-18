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

//! What a check of a split's chunks or a cut's windows read, and where a model input sits in the conversation,
//! as explanations and decision paths record them (S-G-37, S-G-43): positions and fields,
//! never text. One record, [`ChunkSummary`], is read by both outputs, from the scan's record;
//! only a pass after the verdicts computes the chunks the verdict left unread.

use crate::foundation::failure_type::FailureType;
use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::Arc;

use serde_json::Map;
use serde_json::Value as J;
use serde_json::json;

use super::K;
use super::MemoKey;
use super::Run;
use super::equal;
use super::explain::scalar;
use super::items;
use super::spans::Reading;
use super::tokens::CutPlaces;
use crate::engine::call::item_contents;
use crate::eval::evidence::ChunkRecord;
use crate::eval::evidence::ChunkSummary;
use crate::eval::evidence::InputSpan;
use crate::eval::evidence::MAX_REFUSALS;
use crate::eval::evidence::Refused;
use crate::eval::evidence::deciding_chunk;
use crate::foundation::fault::Fault;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::Ty;
use crate::foundation::span::Precision;
use crate::load::decision::ChunkCheck;
use crate::load::decision::is_score_operation;
use crate::load::decision::oriented;
use crate::pattern::redact::excerpt;
use crate::services::conversation::Part;
use crate::services::value::Place;
use crate::services::value::Text;
use crate::services::value::Value;
use crate::transform::origin::Located;

/// What reading a check of chunks found.
pub(super) struct ChunksRead {
    /// The record.
    pub summary: ChunkSummary,
    /// Each refused call each chunk's test read, in chunk order, the first [`MAX_REFUSALS`].
    pub refusals: Vec<Refused>,
    /// The deciding item's comparison value, if its body combined it with other tests.
    decision_score: Option<f64>,
    /// The comparison's operator, the score on the left.
    pub operator: Option<&'static str>,
    /// The bound every chunk's comparison read, or null when no bound was read for a window.
    pub threshold: J,
    /// The split's alias, then each alias the tests read, once.
    pub models: Vec<String>,
    /// Distinct reportable arguments of the cut and its model calls in read order.
    pub arguments: Vec<(Cow<'static, str>, J)>,
    /// Whether a chunk's test waits on a call: a pass that may call reads the check again
    /// once it settles, so the record lists every chunk.
    pub pending: bool,
}

impl ChunksRead {
    pub(super) fn value(&self) -> J {
        if self.summary.windows == Some(0) {
            json!(0)
        } else {
            json!(
                self.decision_score
                    .or_else(|| self.summary.deciding_value())
            )
        }
    }
}

/// A run of the conversation's messages next to each other that a model input holds: from
/// code point `start` of message `first` to code point `end` of message `last`; `full_end`
/// when it reaches the end of the last one, its calls included.
struct Stretch {
    first: usize,
    start: usize,
    last: usize,
    end: usize,
    full_end: bool,
}

/// The windows a check of a cut's windows reads (S-E-55): every window of the cut, and where
/// they sit; `None` for a cut of an input of no message, which has no window.
struct Cut {
    windows: Arc<[Value]>,
    places: Option<CutPlaces>,
}

impl Cut {
    fn constructed(&self) -> bool {
        self.places
            .as_ref()
            .is_some_and(|places| places.constructed)
    }

    /// The ordinal in the cut of window `chunk`, a token window or a character window's text.
    fn window(&self, chunk: &Value) -> Result<usize, Fault> {
        let found = match chunk {
            Value::Window(window) => Some(window.index),
            Value::Text(text) => self.windows.iter().position(
                |window| matches!(window, Value::Text(own) if Arc::ptr_eq(own.text.as_arc(), text.text.as_arc())),
            ),
            _ => None,
        };
        found.ok_or_else(|| {
            Fault::unsupported(
                "The place of a window that is not one of its cut's",
                "read the windows of one cut",
            )
        })
    }

    /// Where window `at` sits in the model's input: its token range when the cut encoded
    /// the whole rendering, else its code points.
    fn range(&self, at: usize) -> Option<(&'static str, usize, usize)> {
        let places = self.places.as_ref()?;
        if let Some(tokens) = &places.tokens {
            let &(start, end) = tokens.get(at)?;
            return Some(("tokens", start, end));
        }
        let &(start, end) = places.chars.get(at.checked_sub(places.first)?)?;
        Some(("chars", start, end))
    }
}

/// The settled prefix a decision path can project without re-evaluating its chunks.
struct PathChunks<'a> {
    known: &'a [Option<bool>],
    listing: bool,
}

#[derive(Clone, Default)]
struct ChunkCalls {
    models: Vec<String>,
    arguments: Vec<(Cow<'static, str>, J)>,
    refusals: Vec<Refused>,
    refused_item: bool,
}

impl ChunkCalls {
    fn extend_from(&mut self, other: &Self) {
        self.refused_item |= other.refused_item;
        for model in &other.models {
            if !self.models.contains(model) {
                self.models.push(model.clone());
            }
        }
        for argument in &other.arguments {
            if !self.arguments.contains(argument) {
                self.arguments.push(argument.clone());
            }
        }
        for refusal in &other.refusals {
            if self.refusals.len() >= MAX_REFUSALS {
                break;
            }
            self.refusals.push(refusal.clone());
        }
    }
}

impl Run<'_> {
    /// What a check of chunks read, computing each chunk's test in an explanation pass
    /// and including its score, place and refusal when present.
    pub(super) fn read_chunks(
        &mut self,
        check: &ChunkCheck,
        env: &mut Vec<Value>,
    ) -> Option<ChunksRead> {
        self.chunk_details(check, env, None).ok()
    }

    /// The details of the settled chunks of a decision path's check, from its recorded
    /// prefix and the memo alone. The walk never probes unread chunks.
    pub(super) fn path_chunks(
        &mut self,
        check: &ChunkCheck,
        known: &[Option<bool>],
        listing: bool,
    ) -> Result<ChunksRead, Fault> {
        self.chunk_details(check, &mut Vec::new(), Some(&PathChunks { known, listing }))
    }

    fn chunk_details(
        &mut self,
        check: &ChunkCheck,
        env: &mut Vec<Value>,
        path: Option<&PathChunks<'_>>,
    ) -> Result<ChunksRead, Fault> {
        let was_reading = std::mem::replace(&mut self.chunk_replies, true);
        let read = self.chunk_records(check, env, path);
        self.chunk_replies = was_reading;
        read
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one pass reads outcomes and scores before placing the selected chunks"
    )]
    fn chunk_records(
        &mut self,
        check: &ChunkCheck,
        env: &mut Vec<Value>,
        path: Option<&PathChunks<'_>>,
    ) -> Result<ChunksRead, Fault> {
        let chunks = self
            .value(check.chunks, env)
            .and_then(|value| items(&value))?;
        let context = self.split_context(check, env)?;
        let cut = self.cut_of(check, env)?;
        let empty_cut = cut.as_ref().is_some_and(|cut| cut.windows.is_empty());
        let settled_only = self.settled_only;
        let compared = (!empty_cut && check.filter.is_none())
            .then(|| compared_score(self.policy.ir(), check.body, path.is_some()))
            .flatten();
        let explain_prefix = path.is_none()
            && cut.is_some()
            && compared.is_none()
            && matches!(self.policy.ir().node(check.node).op, Op::Quantifier(_));
        let Op::Model { alias, .. } = &self.policy.ir().node(check.cut).op else {
            unreachable!("a check of chunks cuts with a model");
        };
        let mut calls = ChunkCalls {
            models: vec![excerpt(alias)],
            arguments: if path.is_none() {
                self.reading(|run| run.model_arguments(check.cut, env).0)
            } else {
                Vec::new()
            },
            ..ChunkCalls::default()
        };
        let count = path.map_or(chunks.len(), |path| path.known.len());
        let mut records = Vec::with_capacity(count);
        let mut bound = None;
        let mut shared = true;
        let mut pending = false;
        let peers = chunks.len() > 1 && check.is_split(self.policy.ir());
        self.with_chunk_scope("chunks", peers, |run| {
            for (ordinal, chunk) in chunks.iter().take(count).enumerate() {
                run.admission_member(ordinal);
                let outcome = if let Some(path) = path {
                    path.known[ordinal]
                } else {
                    let k =
                        run.item_truth(check.filter, check.body, check.every, ordinal, chunk, env);
                    match k {
                        K::T => Some(true),
                        K::F => Some(false),
                        K::Pending(_) => {
                            pending |= !settled_only;
                            None
                        }
                        K::U(_) => None,
                    }
                };
                let mut value = None;
                calls.refused_item = false;
                env.push(chunk.clone());
                let result = (|| {
                    if let Some((score, limit, _)) = compared
                        && (path.is_none() || outcome.is_some())
                    {
                        // The chunk predicate owns admission. Evidence reads its result without
                        // re-offering a pending score ahead of the next peer chunk.
                        let read = run.with_settled_only(true, |run| run.value(score, env));
                        value = if path.is_some() {
                            number(&read?)
                        } else {
                            read.as_ref().ok().and_then(number)
                        };
                        if shared {
                            let current = run.with_settled_only(true, |run| run.value(limit, env));
                            let current = if path.is_some() {
                                Some(current?)
                            } else {
                                current.ok()
                            };
                            shared = match (&bound, current.as_ref()) {
                                (None, Some(value))
                                    if value.as_int().is_some() || value.as_float().is_some() =>
                                {
                                    true
                                }
                                (Some(previous), Some(current)) => equal(previous, current)?,
                                _ => false,
                            };
                            bound = current;
                        }
                    }
                    if path.is_none() {
                        run.reading(|run| {
                            run.chunk_calls_of(check, env, &mut calls);
                        });
                    }
                    Ok::<_, Fault>(())
                })();
                let note = if run.score_notes.is_some() && outcome.is_some() {
                    let roots = if let Some(filter) = check.filter {
                        let (member, body) = run.with_settled_only(true, |this| {
                            this.item_parts(
                                filter,
                                check.body,
                                check.every == crate::foundation::ir::Every::All,
                                env,
                            )
                        });
                        [member.map(|_| filter), body.map(|_| check.body)]
                    } else {
                        [None, Some(check.body)]
                    };
                    run.score_source(roots.into_iter().flatten(), env)
                        .and_then(|score| run.score_note(score, env))
                } else {
                    None
                };
                env.pop();
                result?;
                records.push(ChunkRecord {
                    context: None,
                    pieces: Vec::new(),
                    constructed: false,
                    outcome,
                    value,
                    refused: calls.refused_item,
                    window: None,
                    note,
                });
                if explain_prefix
                    && outcome == Some(check.every != crate::foundation::ir::Every::All)
                {
                    break;
                }
            }
            Ok::<_, Fault>(())
        })?;
        let operator = compared.map(|(_, _, operator)| operator);
        let number_value = |value: &Value| value.as_int().is_some() || value.as_float().is_some();
        let common = bound.filter(|value| shared && number_value(value));
        let all_scored =
            records.len() == chunks.len() && records.iter().all(|chunk| chunk.value.is_some());
        let deciding = deciding_chunk(
            &records,
            check.every == crate::foundation::ir::Every::All,
            operator.filter(|_| common.is_some() && (!settled_only || all_scored)),
        );
        let decision_comparison = if compared.is_none() {
            deciding.and_then(|at| self.deciding_comparison(check, &chunks[at], env))
        } else {
            None
        };
        let threshold = match (compared, records.is_empty()) {
            (Some((_, bound, _)), true) if self.policy.ir().facts(bound).free.is_empty() => {
                self.value(bound, env).ok().filter(number_value)
            }
            _ => common,
        };
        for (ordinal, record) in records.iter_mut().enumerate() {
            if path.is_some_and(|path| !path.listing) && Some(ordinal) != deciding {
                continue;
            }
            let (context, pieces, constructed, window) = self.record_places(
                &chunks[ordinal],
                cut.as_ref(),
                context.as_deref(),
                path.is_some(),
            )?;
            record.context = context;
            record.pieces = pieces;
            record.constructed = constructed;
            record.window = window;
        }
        Ok(ChunksRead {
            summary: ChunkSummary {
                chunks: records,
                deciding,
                windows: cut.as_ref().map(|cut| cut.windows.len()),
                tokens_dropped: cut
                    .as_ref()
                    .and_then(|cut| cut.places.as_ref()?.dropped)
                    .filter(|&dropped| dropped != 0),
                reasons: self.score_notes.is_some(),
            },
            refusals: calls.refusals,
            decision_score: decision_comparison.map(|(value, ..)| value),
            operator: operator.or(decision_comparison.map(|(_, operator, _)| operator)),
            threshold: if let Some((_, _, bound)) = decision_comparison {
                json!(bound)
            } else if check.is_split(self.policy.ir()) {
                threshold.as_ref().map_or(J::Null, scalar)
            } else {
                threshold
                    .as_ref()
                    .and_then(number)
                    .map_or(J::Null, |bound| json!(bound))
            },
            models: calls.models,
            arguments: calls.arguments,
            pending,
        })
    }

    /// The one settled comparison of a model score in the deciding item's predicate.
    /// Its score describes the check, but does not rank items of a compound predicate.
    fn deciding_comparison(
        &mut self,
        check: &ChunkCheck,
        chunk: &Value,
        env: &mut Vec<Value>,
    ) -> Option<(f64, &'static str, f64)> {
        let ir = self.policy.ir();
        self.reading(|run| {
            let mut pending = Vec::from_iter(check.filter.into_iter().chain([check.body]));
            let mut seen = HashSet::new();
            let mut found = None;
            env.push(chunk.clone());
            while let Some(id) = pending.pop() {
                if !seen.insert(id) {
                    continue;
                }
                if matches!(ir.node(id).op, Op::And | Op::Or | Op::AtLeast(_) | Op::Not) {
                    pending.extend(ir.node(id).children.iter().copied());
                }
                let Some(parts) = compared_score(ir, id, false) else {
                    continue;
                };
                if matches!(run.truth(id, env), K::T | K::F) {
                    if found.is_some() {
                        found = None;
                        break;
                    }
                    found = Some(parts);
                }
            }
            let value = found.and_then(|(score, bound, operator)| {
                let score = number(&run.value(score, env).ok()?)?;
                let bound = number(&run.value(bound, env).ok()?)?;
                Some((score, operator, bound))
            });
            env.pop();
            value
        })
    }

    #[allow(
        clippy::mutable_key_type,
        reason = "MemoKey hashes immutable Value content; SharedText's OnceLock is a lazy digest cache"
    )]
    fn chunk_calls_of(&mut self, check: &ChunkCheck, env: &mut Vec<Value>, calls: &mut ChunkCalls) {
        let mut memo = HashMap::new();
        if let Some(filter) = check.filter {
            let part = self.chunk_calls_in(filter, env, &mut memo);
            calls.extend_from(&part);
        }
        let part = self.chunk_calls_in(check.body, env, &mut memo);
        calls.extend_from(&part);
    }

    /// The model arguments and refusals of the check under this binding. A linked rule's
    /// calls belong to that rule's own evidence. Memoizes shared DAG subtrees so deep shared
    /// expressions stay linear.
    #[allow(
        clippy::mutable_key_type,
        reason = "MemoKey hashes immutable Value content; SharedText's OnceLock is a lazy digest cache"
    )]
    fn chunk_calls_in(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
        memo: &mut HashMap<MemoKey, ChunkCalls>,
    ) -> ChunkCalls {
        let shared = self.plan.readers[id.index()] > 1;
        let key = shared.then(|| self.key(id, env));
        if let Some(key) = &key
            && let Some(cached) = memo.get(key)
        {
            return cached.clone();
        }
        let mut calls = ChunkCalls::default();
        let node = self.policy.ir().node(id);
        match &node.op {
            Op::Model { alias, operation } => {
                let value = self.value(id, env);
                let model = excerpt(alias);
                if is_score_operation(operation)
                    && matches!(value, Ok(Value::Float(_) | Value::Refused(_)))
                {
                    if !calls.models.contains(&model) {
                        calls.models.push(model.clone());
                    }
                    for argument in self.model_arguments(id, env).0 {
                        if !calls.arguments.contains(&argument) {
                            calls.arguments.push(argument);
                        }
                    }
                }
                if let Ok(Value::Refused(refusal)) = value {
                    calls.refused_item = true;
                    if !calls.models.contains(&model) {
                        calls.models.push(model.clone());
                    }
                    if calls.refusals.len() < MAX_REFUSALS {
                        calls.refusals.push(Refused {
                            model,
                            operation: operation.rsplit('.').next().unwrap_or(operation).to_owned(),
                            reason: refusal.reason(),
                            check: refusal.check(),
                        });
                    }
                }
            }
            Op::Child(_) | Op::CallRule(_) | Op::Value(_) => {}
            Op::Quantifier(_) | Op::Filter | Op::Map => {
                let children = node.children.clone();
                let part = self.chunk_calls_in(children[0], env, memo);
                calls.extend_from(&part);
                if let Ok(collection) = self.value(children[0], env).and_then(|value| items(&value))
                {
                    for item in collection.iter() {
                        env.push(item.clone());
                        for child in &children[1..] {
                            let part = self.chunk_calls_in(*child, env, memo);
                            calls.extend_from(&part);
                        }
                        env.pop();
                    }
                }
            }
            _ => {
                for child in node.children.clone() {
                    let part = self.chunk_calls_in(child, env, memo);
                    calls.extend_from(&part);
                }
            }
        }
        if let Some(key) = key {
            memo.insert(key, calls.clone());
        }
        calls
    }

    /// Where the input of model call `model` sits in the conversation, read under `env`
    /// from the record: `None` for an input of no messages, or one not computed.
    pub(super) fn model_input(&mut self, model: NodeId, env: &mut Vec<Value>) -> Option<InputSpan> {
        self.model_input_places(model, env).ok().flatten()
    }

    /// A character window is a text value. Recover its place from the cut that bound it.
    pub(super) fn bound_window_span(
        &mut self,
        check: &ChunkCheck,
        model: NodeId,
        env: &mut Vec<Value>,
    ) -> Option<InputSpan> {
        let input = *self.policy.ir().node(model).children.first()?;
        if !matches!(self.policy.ir().node(input).op, Op::Var(0))
            || !matches!(env.last(), Some(Value::Text(_)))
        {
            return None;
        }
        let window = env.pop()?;
        let cut = self.cut_of(check, env);
        env.push(window);
        let cut = cut.ok()??;
        let index = cut.window(env.last()?).ok()?;
        let pieces = self.cut_pieces(&cut, index);
        let constructed = cut.constructed();
        (constructed || !pieces.is_empty()).then_some(InputSpan {
            pieces,
            constructed,
        })
    }

    /// The places of one model input, or the fault a decision path reports in their place.
    pub(super) fn model_input_places(
        &mut self,
        model: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Option<InputSpan>, Fault> {
        let input = *self
            .policy
            .ir()
            .node(model)
            .children
            .first()
            .ok_or_else(|| {
                Fault::error(
                    FailureType::Internal,
                    "The decision path could not read a score's input",
                )
            })?;
        let value = self.value(input, env)?;
        let items = match &value {
            Value::List(items) if items.is_empty() => return Ok(None),
            Value::List(items) => items,
            Value::Missing | Value::Null => return Ok(None),
            value => std::slice::from_ref(value),
        };
        self.input_span(items).map(Some)
    }

    /// Where chunk `chunk` sits ([`Run::chunk_places`]), or, of a check of `cut`'s windows,
    /// where the window sits in the conversation and in the model's input.
    #[expect(
        clippy::type_complexity,
        reason = "the context's places, the chunk's own, whether it was built, a window's range"
    )]
    fn record_places(
        &self,
        chunk: &Value,
        cut: Option<&Cut>,
        context: Option<&[Value]>,
        for_decision_path: bool,
    ) -> Result<
        (
            Option<Vec<J>>,
            Vec<J>,
            bool,
            Option<(&'static str, usize, usize)>,
        ),
        Fault,
    > {
        let Some(cut) = cut else {
            let (context, pieces, constructed) =
                self.chunk_places(chunk, context, for_decision_path)?;
            return Ok((context, pieces, constructed, None));
        };
        let at = cut.window(chunk)?;
        Ok((
            None,
            self.cut_pieces(cut, at),
            cut.constructed(),
            cut.range(at),
        ))
    }

    /// For a check of a cut's windows, the cut's windows and where they sit.
    fn cut_of(&mut self, check: &ChunkCheck, env: &mut Vec<Value>) -> Result<Option<Cut>, Fault> {
        let node = self.policy.ir().node(check.cut);
        let Op::Model { alias, operation } = &node.op else {
            return Ok(None);
        };
        if !(operation.ends_with("token_windows") || operation.ends_with("char_windows")) {
            return Ok(None);
        }
        let (alias, input) = (alias.clone(), node.children[0]);
        let windows = self.value(check.cut, env).and_then(|value| items(&value))?;
        let input = self.value(input, env)?;
        let places = self.cut_places(&alias, &input, &windows)?;
        Ok(Some(Cut { windows, places }))
    }

    /// The places of the conversation window `at` of `cut` covers through its origin.
    fn cut_pieces(&self, cut: &Cut, at: usize) -> Vec<J> {
        let Some(places) = &cut.places else {
            return Vec::new();
        };
        let Some(at) = at.checked_sub(places.first) else {
            return Vec::new();
        };
        let (Some(origin), Some(&(start, end))) = (&places.origin, places.chars.get(at)) else {
            return Vec::new();
        };
        self.window_origin_pieces(origin, start, end).collect()
    }

    /// The messages of a split's `context=`, as each of its chunks repeats them.
    fn split_context(
        &mut self,
        check: &ChunkCheck,
        env: &mut Vec<Value>,
    ) -> Result<Option<Vec<Value>>, Fault> {
        let node = self.policy.ir().node(check.cut);
        let Op::Model { operation, .. } = &node.op else {
            return Ok(None);
        };
        if !operation.ends_with("split") {
            return Ok(None);
        }
        let Some(&context) = node.children.get(3) else {
            return Ok(None);
        };
        let context = self.value(context, env)?;
        let items = self.split_items(&context)?;
        Ok((!items.is_empty()).then_some(items))
    }

    /// Where chunk `chunk` sits: the pieces of the context its split repeats first,
    /// the rest of the chunk, and whether it holds a message the rule built.
    /// An explanation presents a reordered chunk together in wire order.
    #[expect(
        clippy::type_complexity,
        reason = "the context's places, the chunk's own, and whether it was built"
    )]
    fn chunk_places(
        &self,
        chunk: &Value,
        context: Option<&[Value]>,
        for_decision_path: bool,
    ) -> Result<(Option<Vec<J>>, Vec<J>, bool), Fault> {
        let held = items(chunk)?;
        let context = context.filter(|_| for_decision_path || Self::is_conversation_view(&held));
        let (repeated, own) = held
            .split_at_checked(context.map_or(0, <[Value]>::len))
            .ok_or_else(|| {
                Fault::error(
                    FailureType::Internal,
                    "The decision path could not read a split chunk's context",
                )
            })?;
        let context = if repeated.is_empty() {
            None
        } else {
            Some(self.input_span(repeated)?.pieces)
        };
        let own = self.input_span(own)?;
        Ok((context, own.pieces, own.constructed))
    }

    fn is_conversation_view(items: &[Value]) -> bool {
        let mut previous = None;
        items.iter().all(|item| match Self::message_of(item) {
            Some(index) if previous.is_none_or(|previous| index >= previous) => {
                previous = Some(index);
                true
            }
            _ => false,
        })
    }

    /// The conversation message `item` is or is a split's piece of, when it is one.
    fn message_of(item: &Value) -> Option<usize> {
        match item {
            Value::Message(index) => Some(*index),
            Value::Built(built) if built.is_cut() && !built.constructed => match built.home {
                Some(Place::Message(index)) => Some(index),
                _ => None,
            },
            _ => None,
        }
    }

    /// The places of the conversation the messages `items` hold (S-G-37): one place for each
    /// run of messages next to each other, a split's piece of a message included where its
    /// range reaches the message next to it; each message of a derived value at the places
    /// its text was made from, then its calls; and whether a message a rule built, which has
    /// no place, is among them.
    pub(super) fn input_span(&self, items: &[Value]) -> Result<InputSpan, Fault> {
        let mut pieces = Vec::new();
        let mut constructed = false;
        let mut run: Option<Stretch> = None;
        let derived = items
            .iter()
            .any(|item| matches!(item, Value::Built(built) if !built.is_cut()));
        for item in items {
            if let (Some(open), Value::Built(built)) = (&mut run, item)
                && open.full_end
                && let Some(index) = Self::message_of(item)
                && index == open.last + 1
                && let Some(first) = built.cut_calls.as_deref().and_then(|calls| calls.first())
                && first.start == 0
                && first.call == self.chat()?.messages[index].calls.start
                && self.chat()?.messages[index]
                    .content
                    .as_ref()
                    .is_ok_and(|content| content.text.is_empty())
            {
                open.last = index;
                open.end = 0;
                open.full_end = false;
            }
            if !derived && let Some(stretch) = self.stretch_of(item)? {
                match &mut run {
                    Some(open)
                        if open.full_end
                            && stretch.start == 0
                            && stretch.first == open.last + 1 =>
                    {
                        open.last = stretch.last;
                        open.end = stretch.end;
                        open.full_end = stretch.full_end;
                    }
                    _ => {
                        if let Some(done) = run.replace(stretch) {
                            pieces.push(self.stretch_piece(&done)?);
                        }
                    }
                }
                continue;
            }
            if let Some(done) = run.take() {
                pieces.push(self.stretch_piece(&done)?);
            }
            match item {
                Value::Message(index) => {
                    if let Value::Text(text) = self.field(item, "content")? {
                        self.text_pieces(&text, &mut pieces);
                    }
                    for call in self.chat()?.messages[*index].calls.clone() {
                        pieces.extend(
                            self.places(&Value::Call(call), Reading::Texts)?
                                .iter()
                                .map(|place| piece(place)),
                        );
                    }
                }
                Value::Built(built) => {
                    constructed |= built.constructed;
                    self.built_pieces(item, built, &mut pieces)?;
                }
                Value::Item(section, index) => {
                    let Some(Part::Present(data)) = self.input.sections.get(&**section) else {
                        return Err(Fault::invalid_input("the section is unreadable"));
                    };
                    for (field, text) in item_contents(data, *index) {
                        let place =
                            Place::ItemField(Arc::clone(section), *index, Arc::clone(field));
                        if let Some(at) = self.locate(&place) {
                            pieces.push(placed_entry(&at, 0, text.char_count()));
                        }
                    }
                }
                Value::Text(text) => {
                    constructed |= matches!(text.place, Place::Built | Place::Slice(_));
                    self.text_pieces(text, &mut pieces);
                }
                Value::Window(window) => constructed |= self.window_pieces(window, &mut pieces)?,
                other => pieces.extend(
                    self.places(other, Reading::Texts)?
                        .iter()
                        .map(|place| piece(place)),
                ),
            }
        }
        if let Some(done) = run {
            pieces.push(self.stretch_piece(&done)?);
        }
        Ok(InputSpan {
            pieces,
            constructed,
        })
    }

    fn window_pieces(
        &self,
        window: &crate::services::value::Window,
        pieces: &mut Vec<J>,
    ) -> Result<bool, Fault> {
        // A matched-only guard resolves these positions in its evidence phase.
        let Some(range) = window.cut.placed_range(window.index) else {
            return Ok(false);
        };
        let (origin, built) = self.window_origin(window)?;
        pieces.extend(self.window_origin_pieces(&origin, range.chars.0, range.chars.1));
        Ok(built)
    }

    /// The places of derived message `item`: each range of the conversation's texts its text
    /// was made from, in its order, or the text it reads; then each of its calls. A message a
    /// rule built of text no place of the conversation holds has none.
    fn built_pieces(
        &self,
        item: &Value,
        built: &crate::transform::messages::Built,
        out: &mut Vec<J>,
    ) -> Result<(), Fault> {
        if let Value::Text(text) = self.field(item, "content")?
            && !self.text_pieces(&text, out)
            && !built.constructed
        {
            return Err(Fault::unsupported(
                "The place of a message that reads no conversation message",
                "read the place of a conversation message",
            ));
        }
        if let Some(calls) = &built.cut_calls {
            if built.cut_from_derived()
                && let Some(Place::Message(index)) = &built.home
                && built.content(self.chat().ok())?.text.text.is_empty()
                && let Some(at) = self.locate_piece(&Place::Message(*index))
            {
                out.push(placed_entry(&at, 0, 0));
            }
            for call in calls.iter().filter(|call| call.start < call.end) {
                let place = Place::CallField(call.call, Arc::from("raw_arguments"));
                if let Some(at) = self.locate_piece(&place) {
                    out.push(placed_entry(&at, call.start, call.end));
                }
            }
        } else {
            for call in built.calls.clone() {
                out.extend(
                    self.places(&Value::Call(call), Reading::Texts)?
                        .iter()
                        .map(|place| piece(place)),
                );
            }
        }
        Ok(())
    }

    /// The places of the conversation's texts `text` was made from, in its order, or the
    /// conversation text it reads, added to `out`; `false` for a text that reads none.
    fn text_pieces(&self, text: &Text, out: &mut Vec<J>) -> bool {
        let length = text.text.chars().count();
        match &text.place {
            Place::Made(made) => {
                out.extend(self.origin_pieces(&made.derived, 0, length));
                true
            }
            place => self.locate_piece(place).is_some_and(|at| {
                out.push(placed_entry(&at, 0, length));
                true
            }),
        }
    }

    /// A placed piece for each source range the rendering reads, preserving input sections.
    fn origin_pieces(
        &self,
        origin: &crate::transform::origin::Derived,
        start: usize,
        end: usize,
    ) -> impl Iterator<Item = J> {
        origin
            .pieces_with_precision(start, end, |place| self.origin_piece_location(place))
            .map(|((position, at), start, end, precision)| {
                origin_piece_entry(position, at.as_ref(), start, end, precision)
            })
    }

    fn window_origin_pieces(
        &self,
        origin: &crate::transform::origin::Derived,
        start: usize,
        end: usize,
    ) -> impl Iterator<Item = J> {
        origin
            .grouped_pieces(start, end, |first, last| {
                let (position, at) = self.origin_piece_location(first)?;
                let end_position = if first == last {
                    position
                } else {
                    self.origin_piece_location(last)?.0
                };
                Some((position, at, end_position))
            })
            .map(|((position, at, end_position), start, end, precision)| {
                let mut piece = origin_piece_entry(position, at.as_ref(), start, end, precision);
                if position != end_position {
                    piece["end_position"] = json!(end_position);
                    piece["end_field"] = json!("");
                }
                piece
            })
    }

    fn origin_piece_location(&self, place: &Place) -> Option<(usize, Option<Located>)> {
        match place {
            Place::Slice(Some(position)) => Some((*position, None)),
            place => self.locate_piece(place).map(|at| (at.position, Some(at))),
        }
    }

    /// The run of the conversation `item` holds: a message whole, or a split's piece of one;
    /// `None` for any other item.
    fn stretch_of(&self, item: &Value) -> Result<Option<Stretch>, Fault> {
        if matches!(item, Value::Built(built) if built.cut_calls.as_ref().is_some_and(|calls| !calls.is_empty()))
        {
            return Ok(None);
        }
        let Some(index) = Self::message_of(item) else {
            return Ok(None);
        };
        let length = match self.field(&Value::Message(index), "content")? {
            Value::Text(text) => text.text.chars().count(),
            _ => 0,
        };
        if let Value::Message(_) = item {
            return Ok(Some(Stretch {
                first: index,
                start: 0,
                last: index,
                end: length,
                full_end: true,
            }));
        }
        let Value::Text(Text {
            text,
            place: Place::Made(made),
        }) = self.field(item, "content")?
        else {
            return Ok(None);
        };
        let event = self.chat()?.messages[index].event;
        Ok(self
            .made_span(&made, 0, text.chars().count())
            .filter(|span| span.position == event && !span.across() && span.field.is_empty())
            .map(|span| Stretch {
                first: index,
                start: span.start,
                last: index,
                end: span.end,
                full_end: span.end >= length,
            }))
    }

    /// The place of run `run`: from its start to the end of its last message's last text,
    /// that message's calls included, when it reaches it, else to its end in that text.
    fn stretch_piece(&self, run: &Stretch) -> Result<J, Fault> {
        let chat = self.chat()?;
        let position = chat.messages[run.first].event;
        let (end_position, end_field, end) = if run.full_end {
            let whole = self.stretch((run.first, run.last), Reading::Texts)?;
            (whole.end_position, Arc::clone(&whole.end_field), whole.end)
        } else {
            (chat.messages[run.last].event, Arc::from(""), run.end)
        };
        let mut out = Map::new();
        out.insert("position".into(), json!(position));
        out.insert("field".into(), json!(""));
        out.insert("start".into(), json!(run.start));
        out.insert("end".into(), json!(end));
        if end_position != position || !end_field.is_empty() {
            out.insert("end_position".into(), json!(end_position));
            out.insert("end_field".into(), json!(&*end_field));
        }
        Ok(J::Object(out))
    }
}

/// A place as a model input's evidence names it: its position, field and range, and its end
/// across texts; no score, label or precision.
fn piece(place: &crate::services::span::Span) -> J {
    let mut out = Map::new();
    out.insert("position".into(), json!(place.position));
    out.insert("field".into(), json!(&*place.field));
    out.insert("start".into(), json!(place.start));
    out.insert("end".into(), json!(place.end));
    if place.across() {
        out.insert("end_position".into(), json!(place.end_position));
        out.insert("end_field".into(), json!(&*place.end_field));
    }
    J::Object(out)
}

/// A number's value.
fn number(value: &Value) -> Option<f64> {
    value
        .as_float()
        .or_else(|| value.as_int().map(crate::foundation::numbers::Int::to_f64))
}

fn origin_piece_entry(
    position: usize,
    at: Option<&Located>,
    start: usize,
    end: usize,
    precision: Precision,
) -> J {
    let mut piece = at.map_or_else(
        || json!({"position": position, "field": null, "start": start, "end": end}),
        |at| placed_entry(at, start, end),
    );
    if precision != Precision::Exact {
        piece["precision"] = json!(precision.name());
    }
    piece
}

/// A place of the conversation as a chunk's `pieces` list it: the event at `position`, its
/// `field`, and code points `start` to `end` there.
fn placed_entry(at: &Located, start: usize, end: usize) -> J {
    let mut entry = Map::new();
    entry.insert("position".into(), json!(at.position));
    entry.insert("field".into(), json!(&*at.field));
    if let Some(source) = &at.source {
        let mut entry_source = json!({"input": &*source.input});
        if let Some(item) = &source.item {
            entry_source["item"] = json!(&**item);
        }
        entry.insert("source".into(), entry_source);
    }
    entry.insert("start".into(), json!(start));
    entry.insert("end".into(), json!(end));
    J::Object(entry)
}

/// For a check of chunks whose test of each is one comparison of a number that reads a model
/// call, with no filter: that side, which is each chunk's score, the other side, its bound,
/// and the operator with the score on the left. A path prefers a direct score operation.
/// Otherwise the first operand that reads a call supplies the number as compared, such as
/// `if_refused(...)`'s fallback for a refused call.
fn compared_score(
    ir: &crate::foundation::ir::Ir,
    check: NodeId,
    for_decision_path: bool,
) -> Option<(NodeId, NodeId, &'static str)> {
    let node = ir.node(check);
    let Op::Compare(op) = node.op else {
        return None;
    };
    let direct = || {
        node.children.iter().position(|&id| {
            matches!(&ir.node(id).op, Op::Model { operation, .. } if is_score_operation(operation))
        })
    };
    let side = for_decision_path
        .then(direct)
        .flatten()
        .or_else(|| node.children.iter().position(|&id| reads_model(ir, id)))?;
    let score = node.children[side];
    matches!(ir.node(score).ty, Ty::Int | Ty::Number)
        .then(|| (score, node.children[1 - side], oriented(op, side == 0)))
}

/// Whether `id` or a node below it is a model call, outside a linked rule.
fn reads_model(ir: &crate::foundation::ir::Ir, id: NodeId) -> bool {
    let mut stack = vec![id];
    let mut seen = HashSet::new();
    while let Some(at) = stack.pop() {
        if !seen.insert(at) {
            continue;
        }
        let node = ir.node(at);
        if matches!(node.op, Op::Model { .. }) {
            return true;
        }
        stack.extend(node.children.iter().copied());
    }
    false
}
