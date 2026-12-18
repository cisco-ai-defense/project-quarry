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

//! The messages a completion request sends (S-E-7, `_completion_messages`): the messages as
//! they are when they end on a user message or a tool result and their tool calls and results
//! pair one to one; otherwise one user message quoting each message as a compact JSON record
//! (its role, its content with each media part replaced by `{"media": i}`, its other fields,
//! tool call arguments that are JSON nested as JSON, and `media_parts`), each record followed
//! by its media parts.

use std::collections::HashSet;
use std::hash::Hash;

use minijinja::value::{Value, ValueKind};
use minijinja::{Error, ErrorKind};

use super::builders::inline_parts;
use super::pyjson::{self, Dumps};
use crate::services::json::Json;

/// The deepest JSON nesting any scan allows, under which quoted arguments are nested.
const MAX_ARGUMENT_DEPTH: usize = 100;
/// `CPython`'s default `sys.get_int_max_str_digits()`: arguments with a longer integer stay text.
const MAX_INTEGER_DIGITS: usize = 4300;

fn get(value: &Value, key: &str) -> Value {
    value
        .get_item(&Value::from(key))
        .unwrap_or(Value::UNDEFINED)
}

fn present(value: &Value) -> bool {
    !value.is_undefined() && !value.is_none()
}

/// `_answers_each_call_once`: every tool call has a true ID, the IDs are distinct, and the tool
/// results answer exactly those IDs, one each. Linear in the calls: the IDs made are a set,
/// and each result removes its own.
fn answers_each_call_once(messages: &[Value]) -> bool {
    let mut calls = Vec::new();
    let mut answers = Vec::new();
    for message in messages {
        let tool_calls = get(message, "tool_calls");
        if tool_calls.is_true()
            && let Ok(listed) = tool_calls.try_iter()
        {
            for call in listed {
                let id = get(&call, "id");
                if !id.is_true() {
                    return false;
                }
                calls.push(id);
            }
        }
        if get(message, "role").as_str() == Some("tool") {
            answers.push(get(message, "tool_call_id"));
        }
    }
    paired(calls, answers)
}

fn paired<T: Eq + Hash>(
    calls: impl IntoIterator<Item = T>,
    answers: impl IntoIterator<Item = T>,
) -> bool {
    let mut remaining = HashSet::new();
    calls.into_iter().all(|id| remaining.insert(id))
        && answers.into_iter().all(|id| remaining.remove(&id))
        && remaining.is_empty()
}

/// The usual wire history can pass through without rendering all its text and reading it back.
pub(crate) fn wire_sent_as_is(messages: &[Json]) -> bool {
    if !matches!(
        messages
            .last()
            .and_then(|message| message.get("role"))
            .and_then(Json::as_str),
        Some("user" | "tool")
    ) {
        return false;
    }
    let mut calls = Vec::new();
    let mut answers = Vec::new();
    for message in messages {
        if let Some(tool_calls) = message.get("tool_calls").filter(|value| !value.is_null()) {
            let Some(tool_calls) = tool_calls.as_array() else {
                return false;
            };
            for call in tool_calls {
                let Some(id) = call
                    .get("id")
                    .and_then(Json::as_str)
                    .filter(|id| !id.is_empty())
                else {
                    return false;
                };
                calls.push(id);
            }
        }
        if message.get("role").and_then(Json::as_str) == Some("tool") {
            let Some(id) = message.get("tool_call_id").and_then(Json::as_str) else {
                return false;
            };
            answers.push(id);
        }
    }
    paired(calls, answers)
}

/// Whether a parsed argument value nests no deeper than the limit, holds only finite numbers
/// and no integer longer than `CPython` reads (`load_tool_arguments`).
fn readable(value: &Value, depth: usize) -> bool {
    if let Some(digits) = pyjson::big_int_digits(value) {
        return digits.trim_start_matches('-').len() <= MAX_INTEGER_DIGITS;
    }
    match value.kind() {
        ValueKind::Number => {
            value.is_integer() || f64::try_from(value.clone()).is_ok_and(f64::is_finite)
        }
        ValueKind::Seq | ValueKind::Map => {
            depth <= MAX_ARGUMENT_DEPTH
                && value.try_iter().is_ok_and(|mut items| {
                    items.all(|item| {
                        let child = if value.kind() == ValueKind::Map {
                            value.get_item(&item).unwrap_or(Value::UNDEFINED)
                        } else {
                            item
                        };
                        readable(&child, depth + 1)
                    })
                })
        }
        _ => true,
    }
}

/// A mapping with `key` replaced by `value`, key order kept.
fn replaced(map: &Value, key: &str, value: &Value) -> Result<Value, Error> {
    let mut pairs = Vec::new();
    for name in map.try_iter()? {
        let item = if name.as_str() == Some(key) {
            value.clone()
        } else {
            map.get_item(&name)?
        };
        pairs.push((name, item));
    }
    Ok(Value::from_pairs(pairs))
}

/// `_nested_arguments`: a tool call whose arguments are JSON, with them nested as their value;
/// any other call as it is.
fn nested_arguments(call: &Value) -> Result<Value, Error> {
    let function = get(call, "function");
    if call.kind() != ValueKind::Map || function.kind() != ValueKind::Map {
        return Ok(call.clone());
    }
    let Some(text) = get(&function, "arguments").as_str().map(str::to_owned) else {
        return Ok(call.clone());
    };
    match pyjson::loads(&text) {
        Ok(parsed) if readable(&parsed, 1) => replaced(
            call,
            "function",
            &replaced(&function, "arguments", &parsed)?,
        ),
        _ => Ok(call.clone()),
    }
}

/// `_quoted_message`: one message's record as a text part, then its media parts.
fn quoted_message(source: &Value) -> Result<Vec<Value>, Error> {
    let mut record: Vec<(Value, Value)> = vec![(Value::from("role"), get(source, "role"))];
    let content = get(source, "content");
    let mut media: Vec<Value> = Vec::new();
    if content.kind() == ValueKind::Seq {
        let mut items = Vec::new();
        for part in content.try_iter()? {
            if part.kind() == ValueKind::Map && get(&part, "type").as_str() == Some("text") {
                let text = get(&part, "text");
                items.push(if text.is_undefined() {
                    Value::from("")
                } else {
                    text
                });
            } else {
                items.push(Value::from_pairs([("media", Value::from(media.len()))]));
                media.push(part);
            }
        }
        record.push((Value::from("content"), Value::from(items)));
    } else if present(&content) {
        record.push((Value::from("content"), content));
    }
    for key in source.try_iter()? {
        if matches!(key.as_str(), Some("role" | "content")) {
            continue;
        }
        let mut value = source.get_item(&key)?;
        if key.as_str() == Some("tool_calls") && value.is_true() {
            value = Value::from(
                value
                    .try_iter()?
                    .map(|call| nested_arguments(&call))
                    .collect::<Result<Vec<_>, _>>()?,
            );
        }
        record.push((key, value));
    }
    if !media.is_empty() {
        record.push((Value::from("media_parts"), Value::from(media.len())));
    }
    let compact = Dumps {
        ensure_ascii: false,
        indent: None,
        item_sep: ",",
        key_sep: ":",
        sort_keys: false,
        orjson: false,
    };
    let text = compact.dumps(&Value::from_pairs(record))?;
    let mut parts = vec![Value::from_pairs([
        ("type", Value::from("text")),
        ("text", Value::from(text)),
    ])];
    if !media.is_empty() {
        parts.extend(inline_parts(Value::from(media))?.try_iter()?);
    }
    Ok(parts)
}

/// Whether a completion request sends `messages` as they are (S-E-7): they end on a user
/// message or a tool result, and their tool calls and results pair one to one.
#[must_use]
pub fn sent_as_is(messages: &[Value]) -> bool {
    let answered = messages
        .last()
        .is_some_and(|m| matches!(get(m, "role").as_str(), Some("user" | "tool")));
    answered && answers_each_call_once(messages)
}

/// The content parts that quote one message in a completion request that quotes its messages
/// (`_quoted_message`): its record as a text part, then its media parts.
///
/// # Errors
///
/// As [`completion_messages`].
pub fn quoted_parts(message: &Value) -> Result<Vec<Value>, Error> {
    if message.kind() != ValueKind::Map {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "invalid_input: a message must be an object",
        ));
    }
    quoted_message(message)
}

/// The one user message that quotes messages, from their quoted parts in order.
#[must_use]
pub fn quoting(parts: Vec<Value>) -> Value {
    Value::from_pairs([
        ("role", Value::from("user")),
        ("content", Value::from(parts)),
    ])
}

/// The messages a completion request sends for `messages` (S-E-7).
///
/// # Errors
///
/// A media part that is not inline or a content part that is not an object (`invalid_input`,
/// `invalid_output` in the message), or a value JSON cannot write.
pub fn completion_messages(messages: &[Value]) -> Result<Vec<Value>, Error> {
    if sent_as_is(messages) {
        return Ok(messages.to_vec());
    }
    let mut parts = Vec::new();
    for message in messages {
        parts.extend(quoted_parts(message)?);
    }
    Ok(vec![quoting(parts)])
}
