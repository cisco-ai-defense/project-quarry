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

//! Collects type faults at the canonical positions in a YAML document.

use super::TypeFault;
use super::limits::LIMIT_KEYS;
use super::value::{Node, Value};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Bool,
    Int,
    Number,
    Str,
}

/// A typed position: its kind, whether null is a fault there, and the message of a fault.
struct Position {
    kind: Kind,
    null_is_fault: bool,
    message: String,
}

fn fits(kind: Kind, value: &Value) -> bool {
    matches!(
        (kind, value),
        (Kind::Bool, Value::Bool(_))
            | (Kind::Int, Value::Int(_))
            | (Kind::Number, Value::Int(_) | Value::Float(_))
            | (Kind::Str, Value::Str(_))
    )
}

/// A limit key's position, by the type of its default (`_limit_value`).
fn limit(name: &str, node: &Node) -> Option<Position> {
    if node.is_null() && matches!(name, "rule_timeout_seconds" | "explore_timeout_seconds") {
        return None;
    }
    let got = node.repr();
    let (kind, message) = match name {
        "rule_timeout_seconds" | "explore_timeout_seconds" => {
            (Kind::Number, format!("{name} must be a number, got {got}"))
        }
        "enforce" => (
            Kind::Bool,
            format!("{name} must be true or false, got {got}"),
        ),
        "match_work" => return None,
        _ => (
            Kind::Int,
            format!("{name} must be a non-negative integer, got {got}"),
        ),
    };
    Some(Position {
        kind,
        null_is_fault: true,
        message,
    })
}

fn budget(field: &str) -> Option<Position> {
    match field {
        "base_bytes" | "bytes_per_char" | "cap_bytes" => Some(Position {
            kind: Kind::Int,
            null_is_fault: true,
            message: format!("match_work: {field} must be a non-negative integer"),
        }),
        _ => None,
    }
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "the arms of `position` and `alias` return it as it is"
)]
fn plain(kind: Kind, message: String) -> Option<Position> {
    Some(Position {
        kind,
        null_is_fault: false,
        message,
    })
}

/// The position of an alias's or template's field, `rest` under it, with `owner` its name in
/// messages; the moved fields of earlier layouts read as their canonical place.
fn alias(owner: &str, rest: &[&str], node: &Node) -> Option<Position> {
    let required = |section: &str, field: &str, minimum: i64| {
        plain(
            Kind::Int,
            format!("{owner} {section} requires an integer '{field}' of at least {minimum}"),
        )
    };
    let optional = |field: &str, section: &str| {
        plain(
            Kind::Str,
            format!("{owner}{section} '{field}' must be a non-empty string or null"),
        )
    };
    match rest {
        [field @ ("model" | "adapter")] => Some(Position {
            kind: Kind::Str,
            null_is_fault: true,
            message: format!("{owner} requires a non-empty '{field}' string"),
        }),
        [
            field @ ("endpoint" | "aws_profile" | "region" | "revision" | "description"
            | "display_name"),
        ] => optional(field, ""),
        ["tokens", "adapter"] => plain(
            Kind::Str,
            format!("{owner} tokens requires a non-empty 'adapter' string"),
        ),
        [
            "tokens",
            field @ ("model" | "endpoint" | "revision" | "sha256" | "tokenizer_file"),
        ] => optional(field, " tokens"),
        ["tokens", "output", "count"] => optional("count", " tokens output"),
        ["tokens", "counts_within_bytes"] => plain(
            Kind::Bool,
            format!(
                "{owner} tokens counts_within_bytes must be true or false, got {}",
                node.repr()
            ),
        ),
        ["tokens", field @ ("margin" | "margin_per_message")] => required("tokens", field, 0),
        ["windows", "size"] => required("windows", "size", 1),
        ["windows", "overlap"] => required("windows", "overlap", 0),
        ["windows", "role_prefix"]
            if crate::extension::installed().role_prefix_builder.is_some() =>
        {
            plain(
                Kind::Bool,
                format!("{owner} windows role_prefix must be true or false"),
            )
        }
        ["score", "input", "boundary_seed"] => plain(
            Kind::Int,
            format!("{owner} score input requires an integer 'boundary_seed'"),
        ),
        ["score", "input", "max_input_tokens"] => required("score input", "max_input_tokens", 1),
        ["score", "input", "reasoning", "max_tokens"] => {
            required("score input reasoning", "max_tokens", 16)
        }
        [
            section @ ("classify" | "spans" | "complete"),
            "input",
            "max_input_tokens",
        ] => required(&format!("{section} input"), "max_input_tokens", 1),
        [section @ ("classify" | "spans"), "output", "class_index"]
        | [section @ ("classify" | "spans"), "class_index"] => {
            required(&format!("{section} output"), "class_index", 0)
        }
        _ => None,
    }
}

fn position(path: &[&str], node: &Node) -> Option<Position> {
    match path {
        ["limits", name] if LIMIT_KEYS.contains(name) => limit(name, node),
        ["limits", "match_work", field] => budget(field),
        ["cache", "ttl_seconds"] => {
            plain(Kind::Number, "Cache ttl_seconds must be a number".into())
        }
        ["cache", "max_bytes"] => plain(Kind::Int, "Cache max_bytes must be an integer".into()),
        [
            "rate_limits",
            provider,
            field @ ("requests_per_minute" | "max_concurrent"),
        ] => plain(
            Kind::Int,
            format!("Rate limit '{provider}' {field} must be a positive integer or null"),
        ),
        ["inputs", section, "single"] => plain(
            Kind::Bool,
            format!("Input '{section}' single must be true or false"),
        ),
        ["inputs", section, "content", _, "optional"] => plain(
            Kind::Bool,
            format!("Input '{section}' content field optional must be true or false"),
        ),
        ["inputs", section, "facts", fact, rest @ .., "optional"] => {
            let mut owner = format!("Input '{section}' fact '{fact}'");
            for nested in rest.chunks(2) {
                if let ["fields", name] = nested {
                    owner.push('.');
                    owner.push_str(name);
                }
            }
            plain(
                Kind::Bool,
                format!("{owner} optional must be true or false"),
            )
        }
        ["schedule", "window"] => plain(
            Kind::Int,
            "schedule.window must be a positive 32-bit integer".into(),
        ),
        ["models", name, rest @ ..] => alias(&format!("Inference model '{name}'"), rest, node),
        _ => None,
    }
}

fn walk(node: &Node, path: &mut Vec<String>, out: &mut Vec<TypeFault>) {
    let segments: Vec<&str> = path.iter().map(String::as_str).collect();
    if let Some(position) = position(&segments, node) {
        let fault = if node.is_null() {
            position.null_is_fault
        } else {
            !fits(position.kind, &node.value)
        };
        if fault {
            out.push(TypeFault {
                field: path.join("."),
                line: node.line,
                column: node.column,
                message: position.message,
            });
        }
        return;
    }
    match &node.value {
        Value::Map(entries) => {
            for (key, item) in entries {
                path.push(key.clone());
                walk(item, path, out);
                path.pop();
            }
        }
        Value::Seq(items) => {
            for (index, item) in items.iter().enumerate() {
                path.push(index.to_string());
                walk(item, path, out);
                path.pop();
            }
        }
        _ => {}
    }
}

/// Every value of the wrong type at a typed position, in document order.
pub(super) fn faults(document: &Node) -> Vec<TypeFault> {
    let mut out = Vec::new();
    walk(document, &mut Vec::new(), &mut out);
    out
}
