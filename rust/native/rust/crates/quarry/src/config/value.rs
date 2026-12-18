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

//! The configuration document: a tree of values, each with the line and column it was written
//! at (S-G-56, S-G-57). Integers are kept exact as decimal digits, and mappings keep key order.

use std::fmt::Write as _;

use crate::foundation::quoting::py_repr_str;
use crate::template::pyfloat;

/// One value of a configuration document and where it was written; line and column are
/// 1-based, and 0 when the value did not come from a YAML file (`from_mapping`).
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// The value.
    pub value: Value,
    /// Its line.
    pub line: u32,
    /// Its column.
    pub column: u32,
}

/// A configuration value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// `null`.
    Null,
    /// A boolean.
    Bool(bool),
    /// An integer of any size, as canonical decimal digits (`-` and no leading zeros).
    Int(String),
    /// A finite float.
    Float(f64),
    /// A string.
    Str(String),
    /// A sequence.
    Seq(Vec<Node>),
    /// A mapping, in written order; keys are unique.
    Map(Vec<(String, Node)>),
}

/// A null with no position.
pub const NULL: Node = Node {
    value: Value::Null,
    line: 0,
    column: 0,
};

impl Node {
    /// A value with no position.
    #[must_use]
    pub fn new(value: Value) -> Node {
        Node {
            value,
            line: 0,
            column: 0,
        }
    }

    /// The mapping's entries, if it is one.
    #[must_use]
    pub fn as_map(&self) -> Option<&[(String, Node)]> {
        match &self.value {
            Value::Map(entries) => Some(entries),
            _ => None,
        }
    }

    /// The string, if it is one.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match &self.value {
            Value::Str(text) => Some(text),
            _ => None,
        }
    }

    /// The integer as an `i64`, if it is an integer in range.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match &self.value {
            Value::Int(digits) => digits.parse().ok(),
            _ => None,
        }
    }

    /// Whether it is null.
    #[must_use]
    pub fn is_null(&self) -> bool {
        matches!(self.value, Value::Null)
    }

    /// The entry `key` of a mapping.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Node> {
        self.as_map()?
            .iter()
            .find_map(|(name, node)| (name == key).then_some(node))
    }

    /// The value as Python's `repr` writes the value `PyYAML` or a host would hand Python.
    #[must_use]
    pub fn repr(&self) -> String {
        let mut out = String::new();
        self.value.write_repr(&mut out);
        out
    }

    /// The value as JSON, keys in written order, integers exact.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        self.value.write_json(&mut out);
        out
    }
}

impl Value {
    /// An integer from an `i64`.
    #[must_use]
    pub fn int(value: i64) -> Value {
        Value::Int(value.to_string())
    }

    /// The Python type name of the value, as `type(value).__name__` gives it.
    #[must_use]
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Null => "NoneType",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::Seq(_) => "list",
            Value::Map(_) => "dict",
        }
    }

    fn write_repr(&self, out: &mut String) {
        match self {
            Value::Null => out.push_str("None"),
            Value::Bool(true) => out.push_str("True"),
            Value::Bool(false) => out.push_str("False"),
            Value::Int(digits) => out.push_str(digits),
            Value::Float(number) => out.push_str(&pyfloat::repr(*number)),
            Value::Str(text) => out.push_str(&py_repr_str(text)),
            Value::Seq(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    item.value.write_repr(out);
                }
                out.push(']');
            }
            Value::Map(entries) => {
                out.push('{');
                for (index, (key, item)) in entries.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&py_repr_str(key));
                    out.push_str(": ");
                    item.value.write_repr(out);
                }
                out.push('}');
            }
        }
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Value::Null => out.push_str("null"),
            Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
            Value::Int(digits) => out.push_str(digits),
            Value::Float(number) => out.push_str(&pyfloat::repr(*number)),
            Value::Str(text) => write_json_string(text, out),
            Value::Seq(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    item.value.write_json(out);
                }
                out.push(']');
            }
            Value::Map(entries) => {
                out.push('{');
                for (index, (key, item)) in entries.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write_json_string(key, out);
                    out.push(':');
                    item.value.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

/// `text` as a JSON string, non-ASCII kept as written (`ensure_ascii=False`).
pub fn write_json_string(text: &str, out: &mut String) {
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
