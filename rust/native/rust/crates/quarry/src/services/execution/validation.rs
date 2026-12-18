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

//! Validate shared and fresh replies before publication.

use crate::foundation::failure_type::FailureType;
use crate::foundation::fault::Fault;
use crate::foundation::numbers::Int;
use crate::services::call::{Call, HOST_TEXT_COUNT_CAP, Payload};
use crate::services::effect::{Alias, Reply, ReplyFormat};
use crate::services::json::Json;
use crate::services::value::Value;
use std::sync::Arc;

/// Reject invalid values before settling the reply (S-H-12).
pub(super) fn validated(call: &Call, alias: &Alias, mut reply: Reply) -> Reply {
    fn finite(value: &Value) -> bool {
        match value {
            Value::Float(value) => value.is_finite(),
            Value::List(items) => items.iter().all(finite),
            _ => true,
        }
    }
    let whole_classification = match call.op {
        "classify" => alias.head.is_some(),
        _ => reply.format == ReplyFormat::ClassifierChunks,
    };
    if !reply.unsent
        && call.op == "classify"
        && !whole_classification
        && reply.format == ReplyFormat::ClassifierChunks
    {
        return Reply {
            usage: reply.usage,
            ..Reply::model_failure(
                "invalid_output",
                &call.service,
                "returned classifier chunks for a scalar classify alias",
                false,
            )
        };
    }
    if !reply.unsent
        && let Ok(value) = &mut reply.answer
        && !matches!(value, Value::Refused(_))
    {
        let checked = if call.op == "classify_windows" {
            call.window_count().map_or_else(
                || Err("returned a window classification without a window request".to_owned()),
                |count| crate::tokens::windows::check_window_rows(value, count),
            )
        } else if whole_classification {
            crate::providers::read::check_classification(value).map_err(str::to_owned)
        } else if call.op == "classify" {
            match value {
                Value::Float(score) if (0.0..=1.0).contains(score) => Ok(()),
                Value::Int(Int::Small(score @ (0 | 1))) => {
                    *value = Value::Float(if *score == 0 { 0.0 } else { 1.0 });
                    Ok(())
                }
                Value::Float(_) | Value::Int(_) => {
                    Err("returned a Classifier probability outside [0, 1]".to_owned())
                }
                _ => Err("returned a Classifier probability that is not a number".to_owned()),
            }
        } else {
            validate_counts(call, value).map_err(str::to_owned)
        };
        if let Err(cause) = checked {
            // Invalid probability rows are scan-local (S-E-6). A raw adapter
            // response with no rows may instead be accepted by its spans decoder.
            if reply.format == ReplyFormat::ClassifierChunks
                && !matches!(value, Value::List(rows) if rows.is_empty())
                && let Some(kept) = &mut reply.kept
            {
                kept.cacheable = false;
            }
            reply.answer = Err(Fault::error(
                FailureType::InvalidOutput,
                format!("Inference model '{}' {cause}", call.service),
            ));
            reply.cause = Some(Arc::from(cause));
        } else if !whole_classification && !finite(value) {
            reply.answer = Err(Fault::error(
                FailureType::InvalidOutput,
                "the reply holds a number that is not finite",
            ));
        }
    }
    reply
}

/// Validates token count replies before settling or caching (S-H-12):
/// - The explicit text count preserves a nonnegative integer at any magnitude.
/// - Capped text-count batches return one nonnegative integer per text. Keep a signed count
///   that also fits `usize` for interpolation and normalize larger integers (C-820).
/// - Uncapped text-count batches return one nonnegative integer fitting `usize` per text.
/// - Single-text and request count calls return one nonnegative integer fitting `usize`.
fn validate_counts(call: &Call, value: &mut Value) -> Result<(), &'static str> {
    let text_batch = matches!(
        call.op,
        "input_tokens" | crate::services::call::BYTE_BOUND_PROBE
    );
    if !text_batch && call.op != crate::services::call::COUNT_BUILT_REQUEST {
        return Ok(());
    }
    if text_batch
        && let Payload::List(texts) = &call.input
        && !texts.is_empty()
        && texts.iter().all(|item| matches!(item, Payload::Text(_)))
    {
        let cap = match call.args.as_slice() {
            [] => None,
            [Payload::Int(cap)] => {
                let Ok(cap) = cap.parse::<i64>() else {
                    return Ok(());
                };
                if cap < 0 {
                    return Ok(());
                }
                Some(cap)
            }
            _ => return Ok(()),
        };
        let exact_text = cap == Some(HOST_TEXT_COUNT_CAP) && exact_host_text_count(call);
        let overflow = cap
            .filter(|_| !exact_text)
            .and_then(|cap| cap.checked_add(1));
        let Value::Json(Json::Array(counts), _) = value else {
            return Err("returned no token count collection");
        };
        if counts.len() != texts.len() {
            return Err("returned a different number of token counts than requested texts");
        }
        let mut normalize = false;
        for count in counts.iter() {
            let Json::Int(count) = count else {
                return Err("returned a token count that is not a non-negative integer");
            };
            if count.is_negative() {
                return Err("returned a token count that is not a non-negative integer");
            }
            if overflow.is_some() {
                normalize |= match count {
                    Int::Small(n) => usize::try_from(*n).is_err(),
                    Int::Big(_) => true,
                };
            } else if !exact_text && !matches!(count, Int::Small(n) if usize::try_from(*n).is_ok())
            {
                return Err("returned a token count that is not a non-negative integer");
            }
        }
        if call.op == crate::services::call::BYTE_BOUND_PROBE {
            let bounded = counts.iter().zip(texts).all(|(count, input)| {
                matches!((count, input), (Json::Int(Int::Small(n)), Payload::Text(text))
                    if usize::try_from(*n).is_ok_and(|n| n <= text.len()))
            });
            *value = Value::Bool(bounded);
            return Ok(());
        }
        if let Some(overflow) = overflow
            && normalize
        {
            for count in Arc::make_mut(counts) {
                if !matches!(count, Json::Int(Int::Small(n)) if usize::try_from(*n).is_ok()) {
                    *count = Json::Int(Int::Small(overflow));
                }
            }
        }
        return Ok(());
    }
    // Single-text or request token count (`input_tokens` or `COUNT_BUILT_REQUEST`).
    match value {
        Value::Int(Int::Small(n)) if usize::try_from(*n).is_ok() => Ok(()),
        _ => Err("returned a token count that is not a non-negative integer"),
    }
}

pub(super) fn exact_host_text_count(call: &Call) -> bool {
    call.op == "input_tokens"
        && matches!(&call.input, Payload::List(texts)
            if matches!(texts.as_slice(), [Payload::Text(_)]))
        && matches!(call.args.as_slice(), [Payload::Int(cap)]
            if cap.parse::<i64>() == Ok(HOST_TEXT_COUNT_CAP))
}
