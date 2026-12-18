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

//! Token-head decoding for request-backed classifiers. The host supplies probabilities;
//! Quarry supplies the token positions from the cut it sent.

use crate::foundation::failure_type::FailureType;
use std::collections::HashMap;
use std::collections::HashSet;

use crate::foundation::fault::Fault;
use crate::foundation::ir::Ir;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::Ty;
use crate::foundation::numbers::Int;
use crate::load::Policy;
use crate::services::call::Call;
use crate::services::call::Payload;
use crate::services::effect::Reply;
use crate::services::effect::Services;
use crate::services::effect::WindowTokenRows;
use crate::services::json::Json;
use crate::services::value::Place;
use crate::services::value::Value;
use crate::tokens::points::PointIndex;

/// The window input expressions each rule's request-backed span readers may read. A
/// windowing may be shared across aliases. An indirect input can read any cut of it.
#[derive(Default)]
pub(super) struct Reads {
    pub(super) windows: HashMap<String, HashSet<Option<NodeId>>>,
    pub(super) messages: HashMap<String, HashMap<NodeId, HashSet<NodeId>>>,
}

pub(super) fn rule_reads(policy: &Policy, services: &Services) -> Vec<Reads> {
    let hosts: HashMap<_, _> = services
        .aliases
        .iter()
        .filter_map(|(name, alias)| {
            let tokens = policy.tokens().get(name)?;
            (alias.transport.native_token_heads() && tokens.spans_class_index.is_some())
                .then_some((name.as_str(), alias))
        })
        .collect();
    if hosts.is_empty() {
        return Vec::new();
    }
    policy
        .lowered()
        .iter()
        .map(|rule| {
            let mut reads = Reads::default();
            let mut stack: Vec<_> = [Some(rule.condition), rule.collect, rule.conversation]
                .into_iter()
                .flatten()
                .collect();
            let mut seen = HashSet::new();
            while let Some(id) = stack.pop() {
                if !seen.insert(id) {
                    continue;
                }
                let node = policy.ir().node(id);
                stack.extend(node.children.iter().copied());
                if let Op::Child(index) | Op::CallRule(index) | Op::Value(index) = node.op {
                    let linked = &policy.lowered()[index];
                    stack.extend(
                        [Some(linked.condition), linked.collect, linked.conversation]
                            .into_iter()
                            .flatten(),
                    );
                }
                if let Op::Model {
                    alias,
                    operation: "compiler_form:model.spans",
                } = &node.op
                    && let Some(host) = hosts.get(alias.as_str())
                    && let Some(&input) = node.children.first()
                {
                    let input = policy.ir().node(input);
                    if matches!(&input.ty, Ty::TokenWindow)
                        || matches!(&input.ty, Ty::List(item) if **item == Ty::TokenWindow)
                    {
                        if let Some(windowing) = &host.windowing {
                            reads
                                .windows
                                .entry(windowing.clone())
                                .or_default()
                                .insert(source_cut(policy.ir(), input));
                        }
                    } else {
                        let span_builder = &policy.tokens()[alias].spans_builder;
                        for (name, classifier) in &services.aliases {
                            if classifier.transport.native_token_heads()
                                && classifier.model == host.model
                                && classifier.revision == host.revision
                                && classifier.endpoint == host.endpoint
                                && policy.tokens().get(name).is_some_and(|tokens| {
                                    (span_builder.is_none()
                                        || &tokens.classify_builder == span_builder)
                                        && !tokens.request.hosts("classify")
                                        && !tokens.request.indexed_messages
                                })
                            {
                                reads
                                    .messages
                                    .entry(name.clone())
                                    .or_default()
                                    .entry(node.children[0])
                                    .or_default()
                                    .insert(id);
                            }
                        }
                    }
                }
            }
            reads
        })
        .collect()
}

fn source_cut<'a>(ir: &'a Ir, mut input: &'a crate::foundation::ir::Node) -> Option<NodeId> {
    loop {
        let &first = input.children.first()?;
        match input.op {
            Op::Model {
                operation: "compiler_form:model.token_windows",
                ..
            } => return Some(first),
            Op::Index(_) | Op::Slice(..) | Op::Filter => input = ir.node(first),
            _ => return None,
        }
    }
}

/// Widen the selected probability after rounding to binary16 as the host contract does.
/// Only magnitudes below two could round into the range a probability reader accepts.
fn half_probability(value: f32) -> f64 {
    let wide = f64::from(value);
    if wide.abs() >= 2.0 || !wide.is_finite() {
        return wide;
    }
    let exponent = u64::from((value.to_bits() >> 23) & 0xff);
    // The smallest binary16 normal has binary32 exponent 113. There the step
    // is also the spacing of binary16 subnormals. The exponent biases are 1023
    // and 127, and a binary16 significand has ten fraction bits.
    let step_exponent = exponent.max(113) + 1023 - 127 - 10;
    let half_step = f64::from_bits(step_exponent << 52);
    (wide / half_step).round_ties_even() * half_step
}

type Range = (usize, usize);

/// Decode the selected head of ordinary classifier chunks, whose ranges the host supplied.
pub(super) fn decode_messages(
    alias: &str,
    class: usize,
    call: &Call,
    reply: &Reply,
    stopped: &dyn Fn() -> bool,
) -> Option<Result<Value, Fault>> {
    let invalid = |cause: &str| {
        Fault::error(
            FailureType::InvalidOutput,
            format!("Inference model '{alias}' {cause}"),
        )
    };
    let Some(head) = reply.window_token_head() else {
        return Some(
            reply
                .for_alias(alias)
                .and_then(|_| Err(invalid("returned a chunk without token probabilities"))),
        );
    };
    let chunks = match head {
        Ok(chunks) => chunks,
        Err(cause) => return Some(Err(invalid(cause))),
    };
    let (Payload::Text(text) | Payload::Message { content: text, .. }) =
        call.classification_input()
    else {
        return Some(Err(invalid("has no text for its token ranges")));
    };
    let Some(threshold) = threshold(call.args.first()) else {
        return Some(Err(Fault::error(
            FailureType::Internal,
            "a token-head span read has no threshold",
        )));
    };
    if chunks.is_empty() {
        return Some(Err(invalid("returned no token probabilities")));
    }
    if chunks
        .windows(2)
        .any(|pair| pair[0].classes != pair[1].classes)
    {
        return Some(Err(invalid(
            "returned chunks of token probabilities of different classes",
        )));
    }
    let points = PointIndex::new(text);
    let mut tokens = Vec::new();
    for chunk in chunks {
        if stopped() {
            return None;
        }
        let Some(offsets) = &chunk.offsets else {
            return Some(Err(invalid("returned no token ranges")));
        };
        let (ranges, tail) = offsets.as_ref().as_ref().as_chunks::<16>();
        if !tail.is_empty() {
            return Some(Err(invalid(
                "returned token ranges that are not pairs of integers",
            )));
        }
        let point = |bytes: &[u8]| {
            let value = i64::from_ne_bytes(bytes.try_into().expect("eight bytes per point"));
            usize::try_from(value).unwrap_or(usize::MAX)
        };
        let ranges = ranges
            .iter()
            .map(|pair| (point(&pair[..8]), point(&pair[8..])));
        let count = ranges.len();
        if let Err(cause) = read_window(
            chunk,
            ranges,
            count,
            class,
            points.len(),
            threshold,
            Some(&mut tokens),
        ) {
            return Some(Err(invalid(&cause)));
        }
    }
    pooled_spans(tokens, text, &points, threshold, stopped).map(Ok)
}

pub(super) fn decode(
    alias: &str,
    class: usize,
    call: &Call,
    reply: &Reply,
    stopped: &dyn Fn() -> bool,
) -> Option<Result<Value, Fault>> {
    let invalid = |cause: &str| {
        Fault::error(
            FailureType::InvalidOutput,
            format!("Inference model '{alias}' {cause}"),
        )
    };
    let Some(head) = reply.window_token_head() else {
        return Some(
            reply
                .for_alias(alias)
                .and_then(|_| Err(invalid("returned a chunk without token probabilities"))),
        );
    };
    let windows = match head {
        Ok(windows) => windows,
        Err(cause) => return Some(Err(invalid(cause))),
    };
    let (Some(threshold), Some(cut)) = (threshold(call.args.get(2)), &call.built.window_geometry)
    else {
        return Some(Err(Fault::error(
            FailureType::Internal,
            "a window span read has no cut geometry",
        )));
    };
    if windows.len() != cut.window_lengths().len() {
        return Some(Err(invalid(&format!(
            "returned a classification of {} chunks for {} windows",
            windows.len(),
            cut.window_lengths().len()
        ))));
    }
    if windows
        .windows(2)
        .any(|pair| pair[0].classes != pair[1].classes)
    {
        return Some(Err(invalid(
            "returned chunks of token probabilities of different classes",
        )));
    }
    let mut tokens = Vec::new();
    let mut active = false;
    let geometry = cut.window_lengths().zip(cut.window_offsets());
    let inputs = windows.iter().zip(geometry);
    for (index, (window, (count, offsets))) in inputs.clone().enumerate() {
        if stopped() {
            return None;
        }
        let recording = active.then_some(&mut tokens);
        let matched = match read_window(
            window,
            offsets,
            count,
            class,
            cut.text_chars,
            threshold,
            recording,
        ) {
            Ok(matched) => matched,
            Err(cause) => return Some(Err(invalid(&cause))),
        };
        if matched && !active {
            // No spans need positions until the first positive score. Replay the checked
            // prefix at that point so earlier ranges still set pooling order and delimit runs.
            for (window, (count, offsets)) in inputs.clone().take(index + 1) {
                if stopped() {
                    return None;
                }
                if let Err(cause) = read_window(
                    window,
                    offsets,
                    count,
                    class,
                    cut.text_chars,
                    threshold,
                    Some(&mut tokens),
                ) {
                    return Some(Err(invalid(&cause)));
                }
            }
            active = true;
        }
    }
    if !active {
        return Some(Ok(spans_value(Vec::new())));
    }

    let points = PointIndex::new(&cut.rendering);
    pooled_spans(tokens, &cut.rendering, &points, threshold, stopped).map(Ok)
}

fn pooled_spans(
    tokens: Vec<(Range, f64)>,
    text: &str,
    points: &PointIndex,
    threshold: f64,
    stopped: &dyn Fn() -> bool,
) -> Option<Value> {
    // Keep one entry per range in first-encounter order. Below-threshold ranges still
    // separate runs, and an overlapping window can raise an earlier range's probability.
    let mut indices = HashMap::<Range, usize>::new();
    let mut pooled = Vec::<(Range, f64)>::new();
    for (at, (range, score)) in tokens.into_iter().enumerate() {
        if at % 4_096 == 0 && stopped() {
            return None;
        }
        let index = pooled.len();
        let previous = *indices.entry(range).or_insert(index);
        if previous == index {
            pooled.push((range, score));
        } else if score > pooled[previous].1 {
            pooled[previous].1 = score;
        }
    }

    let mut spans = Vec::new();
    for (at, run) in pooled.split(|(_, score)| *score < threshold).enumerate() {
        if at % 4_096 == 0 && stopped() {
            return None;
        }
        if let (Some(&((start, _), _)), Some(&((_, end), _))) = (run.first(), run.last())
            && start < end
            && !text[points.byte(text, start)..points.byte(text, end)]
                .trim_matches(' ')
                .is_empty()
        {
            let score = run
                .iter()
                .map(|(_, score)| *score)
                .reduce(f64::max)
                .expect("a span has a nonempty run");
            let index = |point| {
                Json::Int(Int::Small(
                    i64::try_from(point).expect("cut coordinates fit"),
                ))
            };
            spans.push(Json::Array(
                vec![
                    index(0),
                    index(start),
                    index(end),
                    Json::Float(score),
                    Json::Null,
                ]
                .into(),
            ));
        }
    }
    Some(spans_value(spans))
}

fn threshold(value: Option<&Payload>) -> Option<f64> {
    match value? {
        Payload::Float(value) => Some(*value),
        Payload::Int(value) => value.parse().ok(),
        _ => None,
    }
}

fn read_window(
    window: &WindowTokenRows,
    offsets: impl Iterator<Item = Range> + Clone,
    count: usize,
    class: usize,
    text_chars: usize,
    threshold: f64,
    mut tokens: Option<&mut Vec<(Range, f64)>>,
) -> Result<bool, String> {
    let invalid_offsets = || "returned a token range outside the text sent".to_owned();
    if class >= window.classes {
        return Err(format!("has no token head class {class}"));
    }
    let omitted_specials = window.rows < count;
    if omitted_specials {
        let real = offsets.clone().filter(|&(_, end)| end != 0).count();
        if window.rows != real {
            return Err(format!(
                "returned token probabilities for only {} of its {count} token ranges",
                window.rows
            ));
        }
    }
    let mut real_row = 0;
    let mut matched = false;
    let bytes = window.bytes.as_ref().as_ref();
    for (at, (start, end)) in offsets.enumerate() {
        if start > end || end > text_chars {
            return Err(invalid_offsets());
        }
        if end == 0 {
            continue;
        }
        let row = if omitted_specials { real_row } else { at };
        let offset = (row * window.classes + class) * 4;
        let bits = bytes[offset..offset + 4]
            .try_into()
            .expect("four bytes per score");
        let score = half_probability(f32::from_ne_bytes(bits));
        if !(0.0..=1.0).contains(&score) {
            return Err("returned a token probability outside [0, 1]".to_owned());
        }
        matched |= score >= threshold;
        if let Some(tokens) = tokens.as_mut() {
            tokens.push(((start, end), score));
        }
        real_row += 1;
    }
    Ok(matched)
}

fn spans_value(rows: Vec<Json>) -> Value {
    Value::Json(Json::Array(rows.into()), Place::Built)
}
