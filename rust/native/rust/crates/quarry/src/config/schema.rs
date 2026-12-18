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

//! The JSON Schema subset a completion alias declares (`complete.output.response_schema`).
//! Objects are closed, all properties are required, and the schema must use plain types
//! and stay within the provider's size limits.

use super::value::{Node, Value};
use crate::foundation::numbers::Int;
use crate::foundation::numbers::Number;

const MAX_DEPTH: usize = 10;
const MAX_PROPERTIES: usize = 5000;
const MAX_ENUM_VALUES: usize = 1000;
const MAX_STRING_LENGTH: usize = 120_000;
const MAX_LARGE_ENUM_LENGTH: usize = 15_000;
const LARGE_ENUM: usize = 250;
const SCALARS: [&str; 4] = ["string", "integer", "number", "boolean"];
const ANNOTATIONS: [&str; 2] = ["title", "description"];

type Check = std::result::Result<(), String>;

fn entries(node: &Node) -> &[(String, Node)] {
    node.as_map().unwrap_or_default()
}

fn only(node: &Node, allowed: &[&str], pointer: &str) -> Check {
    let mut unsupported: Vec<&str> = entries(node)
        .iter()
        .map(|(k, _)| k.as_str())
        .filter(|k| !allowed.contains(k) && !ANNOTATIONS.contains(k))
        .collect();
    unsupported.sort_unstable();
    if let Some(first) = unsupported.first() {
        let mut supported: Vec<&str> = allowed.iter().copied().chain(ANNOTATIONS).collect();
        supported.sort_unstable();
        return Err(format!(
            "{} at {} is not supported; supported here: {}",
            crate::foundation::quoting::py_repr_str(first),
            where_(pointer),
            supported.join(", ")
        ));
    }
    Ok(())
}

fn where_(pointer: &str) -> &str {
    if pointer.is_empty() { "/" } else { pointer }
}

fn number(node: &Node) -> Option<Number> {
    match &node.value {
        Value::Int(digits) => Int::parse(digits).map(Number::Int),
        Value::Float(value) if value.is_finite() => Some(Number::Float(*value)),
        _ => None,
    }
}

fn identifier(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[expect(
    clippy::too_many_lines,
    reason = "validation order determines the first error"
)]
fn check(node: &Node, pointer: &str, depth: usize) -> Check {
    let at = where_(pointer);
    if depth > MAX_DEPTH {
        return Err(format!("nests deeper than {MAX_DEPTH} levels at {at}"));
    }
    if node.as_map().is_none() {
        return Err(format!("must be a schema object at {at}"));
    }
    for annotation in ANNOTATIONS {
        if let Some(value) = node.get(annotation)
            && value.as_str().is_none()
        {
            return Err(format!("{annotation} at {at} must be a string"));
        }
    }
    let Some(kind) = node.get("type") else {
        let mut keywords: Vec<&str> = entries(node)
            .iter()
            .map(|(k, _)| k.as_str())
            .filter(|k| !ANNOTATIONS.contains(k))
            .collect();
        keywords.sort_unstable();
        if let Some(first) = keywords.first() {
            return Err(format!(
                "{} at {at} is not supported; every schema needs a plain type",
                crate::foundation::quoting::py_repr_str(first)
            ));
        }
        return Err(format!("schema at {at} needs a type"));
    };
    if let Value::Seq(items) = &kind.value {
        let nullable = items.len() == 2
            && items[0].as_str() == Some("string")
            && items[1].as_str() == Some("null");
        if !nullable {
            return Err(format!(
                "type {} at {at} is not supported; the only list type is [\"string\", \"null\"]",
                kind.repr()
            ));
        }
        return only(node, &["type"], pointer);
    }
    let Some(kind) = kind.as_str() else {
        return Err(format!("type at {at} must be a type name"));
    };
    match kind {
        "object" => {
            only(
                node,
                &["type", "properties", "required", "additionalProperties"],
                pointer,
            )?;
            let properties = node
                .get("properties")
                .and_then(Node::as_map)
                .filter(|p| !p.is_empty())
                .ok_or_else(|| format!("object at {at} needs at least one property"))?;
            for (name, _) in properties {
                if !identifier(name) {
                    return Err(format!(
                        "property {} at {at} is not a rule identifier",
                        crate::foundation::quoting::py_repr_str(name)
                    ));
                }
                if name == "right_after" {
                    return Err(format!(
                        "property {} at {at} is reserved by the rule grammar",
                        crate::foundation::quoting::py_repr_str(name)
                    ));
                }
            }
            let required: Option<Vec<&str>> = match node.get("required").map(|n| &n.value) {
                Some(Value::Seq(items)) => items.iter().map(Node::as_str).collect(),
                _ => None,
            };
            let mut names: Vec<&str> = properties.iter().map(|(k, _)| k.as_str()).collect();
            names.sort_unstable();
            if !required.is_some_and(|mut r| {
                r.sort_unstable();
                r == names
            }) {
                return Err(format!(
                    "object at {at} must list every property in required"
                ));
            }
            if node.get("additionalProperties").map(|n| &n.value) != Some(&Value::Bool(false)) {
                return Err(format!("object at {at} needs additionalProperties: false"));
            }
            for (name, child) in properties {
                check(child, &format!("{pointer}/properties/{name}"), depth + 1)?;
            }
            Ok(())
        }
        "array" => {
            only(node, &["type", "items", "minItems", "maxItems"], pointer)?;
            let mut bounds = [None, None];
            for (slot, bound) in bounds.iter_mut().zip(["minItems", "maxItems"]) {
                if let Some(value) = node.get(bound) {
                    match number(value) {
                        Some(Number::Int(n)) if !n.is_negative() => *slot = Some(n),
                        _ => return Err(format!("{bound} at {at} must be a non-negative integer")),
                    }
                }
            }
            if let [Some(minimum), Some(maximum)] = bounds
                && minimum > maximum
            {
                return Err(format!("minItems at {at} exceeds maxItems"));
            }
            let items = node
                .get("items")
                .ok_or_else(|| format!("array at {at} needs items"))?;
            check(items, &format!("{pointer}/items"), depth + 1)
        }
        "string" | "integer" | "number" | "boolean" => {
            let keywords: &[&str] = match kind {
                "string" => &["type", "enum"],
                "boolean" => &["type"],
                _ => &["type", "minimum", "maximum"],
            };
            only(node, keywords, pointer)?;
            if let Some(values) = node.get("enum") {
                let strings: Option<Vec<&str>> = match &values.value {
                    Value::Seq(items) if !items.is_empty() => {
                        items.iter().map(Node::as_str).collect()
                    }
                    _ => None,
                };
                let distinct = strings.as_ref().is_some_and(|s| {
                    let mut sorted = s.clone();
                    sorted.sort_unstable();
                    sorted.dedup();
                    sorted.len() == s.len()
                });
                if !distinct {
                    return Err(format!(
                        "enum at {at} must list one or more distinct strings"
                    ));
                }
                let strings = strings.unwrap_or_default();
                let length: usize = strings.iter().map(|s| s.chars().count()).sum();
                if strings.len() > LARGE_ENUM && length > MAX_LARGE_ENUM_LENGTH {
                    return Err(format!(
                        "enum at {at} has more than {LARGE_ENUM} values totalling over \
                         {MAX_LARGE_ENUM_LENGTH} characters"
                    ));
                }
            }
            for bound in ["minimum", "maximum"] {
                if let Some(value) = node.get(bound)
                    && number(value).is_none()
                {
                    return Err(format!("{bound} at {at} must be a number"));
                }
            }
            if let (Some(low), Some(high)) = (
                node.get("minimum").and_then(number),
                node.get("maximum").and_then(number),
            ) && low.compare(&high) == std::cmp::Ordering::Greater
            {
                return Err(format!("minimum at {at} exceeds maximum"));
            }
            Ok(())
        }
        other => Err(format!(
            "type {} at {at} is not supported; supported: object, array, {}",
            crate::foundation::quoting::py_repr_str(other),
            SCALARS.join(", ")
        )),
    }
}

fn check_size(schema: &Node) -> Check {
    let (mut properties, mut enum_values, mut length) = (0usize, 0usize, 0usize);
    let mut pending = vec![schema];
    while let Some(node) = pending.pop() {
        if let Some(names) = node.get("properties").and_then(Node::as_map) {
            properties += names.len();
            length += names.iter().map(|(k, _)| k.chars().count()).sum::<usize>();
            pending.extend(names.iter().map(|(_, v)| v));
        }
        if let Some(Value::Seq(values)) = node.get("enum").map(|n| &n.value) {
            enum_values += values.len();
            length += values
                .iter()
                .filter_map(Node::as_str)
                .map(|s| s.chars().count())
                .sum::<usize>();
        }
        if let Some(items) = node.get("items") {
            pending.push(items);
        }
    }
    for (count, limit, what) in [
        (properties, MAX_PROPERTIES, "object properties"),
        (enum_values, MAX_ENUM_VALUES, "enum values"),
        (
            length,
            MAX_STRING_LENGTH,
            "characters of property names and enum values",
        ),
    ] {
        if count > limit {
            return Err(format!("has {count} {what}; the limit is {limit}"));
        }
    }
    Ok(())
}

/// A non-finite number has no JSON form, so it is reported at
/// its own pointer before any keyword is checked.
fn finite(node: &Node, pointer: &str) -> Check {
    match &node.value {
        Value::Float(number) if !number.is_finite() => Err(format!(
            "value at {} is not a finite number",
            where_(pointer)
        )),
        Value::Seq(items) => items
            .iter()
            .enumerate()
            .try_for_each(|(index, item)| finite(item, &format!("{pointer}/{index}"))),
        Value::Map(entries) => entries
            .iter()
            .try_for_each(|(key, item)| finite(item, &format!("{pointer}/{key}"))),
        _ => Ok(()),
    }
}

/// `response_schema_text`: the schema checked and written as compact JSON, property order
/// kept.
///
/// # Errors
///
/// The first unsupported construct, named by its JSON pointer.
pub fn response_schema_text(schema: &Node) -> std::result::Result<String, String> {
    finite(schema, "")?;
    if schema.get("type").and_then(Node::as_str) != Some("object") {
        return Err("must be an object schema (type: object) at /".into());
    }
    check(schema, "", 0)?;
    check_size(schema)?;
    Ok(schema.to_json())
}
