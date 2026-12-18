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

//! A PII finder's spans reply read by the rule (KI-233): its spans of the input's messages
//! placed at those messages' events, in a made text through its origin (S-G-18), in
//! conversation order (S-E-9), and its count held to `max_comprehension_size` unless the rule
//! reads the finder's spans one at a time, as its rule's strings' matches were read
//! (`crate::pii::reads_one_at_a_time`).

use crate::foundation::failure_type::FailureType;
use std::collections::BTreeMap;
use std::sync::Arc;

use super::Run;
use super::spans::SpanText;
use crate::eval::effects::Effect;
use crate::eval::effects::Request;
use crate::foundation::fault::Fault;
use crate::foundation::span::Precision;
use crate::services::json::Json;
use crate::services::span::Span;
use crate::services::value::Value;

impl Run<'_> {
    /// `reply` as the rule reads it: a finder's spans reply placed at the conversation's
    /// events, any other reply unchanged.
    pub(super) fn finder_reply(&self, request: &Request, reply: Value) -> Result<Value, Fault> {
        let Effect::Model { alias, operation } = &request.effect;
        let Some(finder) = self.policy.finders().get(alias) else {
            return Ok(reply);
        };
        if *operation != "compiler_form:model.spans" {
            return Ok(reply);
        }
        if matches!(reply, Value::Json(Json::Array(_), _)) {
            return self.place_finder_provider_rows(alias, &request.arguments[0], &reply);
        }
        let Some((listed, spans)) = crate::pii::reply_spans(&reply) else {
            return Ok(reply);
        };
        if !finder.one_at_a_time
            && let Some(bound) = self.limits.max_comprehension_size
            && listed > bound
        {
            return Err(Fault::error(
                FailureType::SizeLimit,
                format!(
                    "model().spans() spans: at least {listed}, exceeding \
                     max_comprehension_items={bound}"
                ),
            )
            .with_reason(crate::foundation::fault::FaultReason::MaxComprehensionSize));
        }
        let mut messages = Vec::new();
        if let Some(input) = request.arguments.first() {
            self.input_texts(input, &mut messages)?;
        }
        // The spans inside one message, by the message, each with its place in the reply: one
        // forward pass over each message places them all.
        let mut within: BTreeMap<usize, Vec<(usize, &Span)>> = BTreeMap::new();
        let mut placed: Vec<Option<Span>> = vec![None; spans.len()];
        for (order, value) in spans.iter().enumerate() {
            let Value::Span(span) = value else {
                return Err(Fault::error(
                    FailureType::InvalidOutput,
                    format!("Inference model '{alias}' returned a spans reply that holds no span"),
                ));
            };
            if span.position == span.end_position {
                within.entry(span.position).or_default().push((order, span));
            } else {
                placed[order] = Some(self.across(alias, span, &messages)?);
            }
        }
        for (index, found) in within {
            let text = input_text(alias, &messages, index)?;
            let mut bytes = Bytes::new(&text.text);
            let ranges: Vec<(usize, usize)> = found
                .iter()
                .map(|(_, span)| (bytes.at(span.start), bytes.at(span.end)))
                .collect();
            let spans = self.placed(text, ranges).ok_or_else(made_text_unplaced)?;
            for ((order, _), span) in found.iter().zip(spans) {
                placed[*order] = Some(span);
            }
        }
        let mut placed: Vec<Span> = placed
            .into_iter()
            .zip(spans)
            .map(|(span, value)| {
                let mut span = span.expect("every span of the reply is placed");
                if let Value::Span(found) = value {
                    span.score = found.score;
                }
                span
            })
            .collect();
        placed.sort_by(Span::order);
        Ok(Value::List(
            placed
                .into_iter()
                .map(|span| Value::Span(Arc::new(span)))
                .collect(),
        ))
    }

    /// The text of each message of the model input `value`, in the order the call sends
    /// them: `None` for a message without text.
    fn input_texts(&self, value: &Value, out: &mut Vec<Option<SpanText>>) -> Result<(), Fault> {
        match value {
            Value::List(items) => items
                .iter()
                .try_for_each(|item| self.input_texts(item, out)),
            Value::Message(_) | Value::Built(_) => {
                let content = self.field(value, "content")?;
                let mut texts = Vec::new();
                if matches!(content, Value::Text(_)) {
                    self.span_texts(&content, &mut texts)?;
                }
                out.push(texts.pop().transpose()?);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// A finder's span across the input's messages `span.position` to `span.end_position`, by
    /// their index, as the span of the conversation that covers its piece of each message,
    /// each piece placed in its own text or through its made text's origin (S-G-18). A view
    /// that sends its messages out of conversation order covers more than the pieces: the
    /// span is `enclosing`, as Quarry places it. A span with an end outside the input's
    /// messages, or that covers no text of them, is `alias`'s `invalid_output`.
    fn across(
        &self,
        alias: &str,
        span: &Span,
        messages: &[Option<SpanText>],
    ) -> Result<Span, Fault> {
        let mut pieces: Vec<Span> = Vec::new();
        for index in span.position..=span.end_position {
            let ends = index == span.position || index == span.end_position;
            let text = match messages.get(index).and_then(Option::as_ref) {
                Some(text) => text,
                None if ends => return Err(no_message(alias)),
                // A message the builder rendered no text of holds no piece of the range.
                None => continue,
            };
            let mut bytes = Bytes::new(&text.text);
            let start = if index == span.position {
                bytes.at(span.start)
            } else {
                0
            };
            let end = if index == span.end_position {
                bytes.at(span.end)
            } else {
                text.text.len()
            };
            if start >= end {
                continue;
            }
            let piece = self
                .placed(text, [(start, end)])
                .and_then(|mut spans| spans.pop())
                .ok_or_else(made_text_unplaced)?;
            pieces.push(piece);
        }
        let (Some(first), Some(last)) = (
            pieces.iter().min_by(|a, b| a.order(b)),
            pieces
                .iter()
                .max_by_key(|piece| (piece.end_position, piece.end)),
        ) else {
            return Err(Fault::error(
                FailureType::InvalidOutput,
                format!(
                    "Inference model '{alias}' returned a span that covers no text of its input"
                ),
            ));
        };
        let ascending = pieces
            .windows(2)
            .all(|pair| (pair[0].end_position, pair[0].end) <= (pair[1].position, pair[1].start));
        let mut cover = first.clone();
        cover.end_position = last.end_position;
        cover.end_field = Arc::clone(&last.end_field);
        cover.end = last.end;
        cover.found = None;
        cover.compared = None;
        cover.precision =
            if !ascending || pieces.iter().any(|p| p.precision == Precision::Enclosing) {
                Precision::Enclosing
            } else if pieces
                .iter()
                .any(|p| p.precision == Precision::Interpolated)
            {
                Precision::Interpolated
            } else {
                Precision::Exact
            };
        Ok(cover)
    }
}

/// The text of the input's message `index`: a reply of `alias` that names a message the
/// input does not hold, or one without text, is its `invalid_output`.
fn input_text<'m>(
    alias: &str,
    messages: &'m [Option<SpanText>],
    index: usize,
) -> Result<&'m SpanText, Fault> {
    messages
        .get(index)
        .and_then(Option::as_ref)
        .ok_or_else(|| no_message(alias))
}

/// `alias`'s reply named a message outside its input, or one without text.
fn no_message(alias: &str) -> Fault {
    Fault::error(
        FailureType::InvalidOutput,
        format!("Inference model '{alias}' returned a span of no message of its input"),
    )
}

/// Byte offsets of a text's code points, read in a forward pass: each offset is counted on
/// from the last one read.
struct Bytes<'t> {
    text: &'t str,
    byte: usize,
    point: usize,
}

impl<'t> Bytes<'t> {
    fn new(text: &'t str) -> Bytes<'t> {
        Bytes {
            text,
            byte: 0,
            point: 0,
        }
    }

    /// The byte offset of code point `point`, or the text's length past its end.
    fn at(&mut self, point: usize) -> usize {
        let text = self.text;
        if point >= self.point {
            let skip = point - self.point;
            self.byte = text[self.byte..]
                .char_indices()
                .nth(skip)
                .map_or(text.len(), |(at, _)| self.byte + at);
        } else {
            self.byte = text[..self.byte]
                .char_indices()
                .rev()
                .nth(self.point - point - 1)
                .map_or(0, |(at, _)| at);
        }
        self.point = point;
        self.byte
    }
}

/// The fault of a finder's span in a made text that reads no place a span can name.
fn made_text_unplaced() -> Fault {
    Fault::unsupported(
        "Spans of a made text that reads no place a span can name",
        "find spans in the conversation's own texts",
    )
}
