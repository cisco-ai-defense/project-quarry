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

//! The writers of the machine-readable outputs: JSON with keys in the order the record gives
//! them, as Quarry's `orjson` output writes a dict, and CSV as Python's `csv` module
//! writes it.

use crate::foundation::numbers::Int;
use crate::services::json::Json;
use crate::template::pyfloat;
use serde_json::Value as J;

/// A JSON value whose objects keep their keys in insertion order.
#[derive(Clone, Debug, PartialEq)]
pub enum Out {
    /// `null`.
    Null,
    /// A boolean.
    Bool(bool),
    /// An integer.
    Int(i128),
    /// An integer outside the range of orjson.
    WideInt(Int),
    /// A float, written as `orjson` writes it.
    Float(f64),
    /// A string.
    Str(String),
    /// An array.
    List(Vec<Out>),
    /// An object, keys in order.
    Map(Vec<(String, Out)>),
}

impl Out {
    /// A string value.
    pub fn str(text: impl Into<String>) -> Out {
        Out::Str(text.into())
    }

    /// An optional string: `null` for none.
    pub fn opt_str(text: Option<impl Into<String>>) -> Out {
        text.map_or(Out::Null, |text| Out::Str(text.into()))
    }

    /// An array of strings.
    pub fn strs<S: AsRef<str>>(items: impl IntoIterator<Item = S>) -> Out {
        Out::List(
            items
                .into_iter()
                .map(|item| Out::str(item.as_ref()))
                .collect(),
        )
    }

    /// An unsigned count.
    pub fn count(value: impl Into<u64>) -> Out {
        Out::Int(i128::from(value.into()))
    }

    /// A `usize` count.
    pub fn size(value: usize) -> Out {
        Out::Int(i128::try_from(value).unwrap_or(i128::MAX))
    }

    /// `value`, whose objects keep the order `serde_json` gives them.
    pub fn json(value: &J) -> Out {
        match value {
            J::Null => Out::Null,
            J::Bool(value) => Out::Bool(*value),
            J::Number(number) => number
                .as_i64()
                .map(|int| Out::Int(i128::from(int)))
                .or_else(|| number.as_u64().map(|int| Out::Int(i128::from(int))))
                .unwrap_or_else(|| Out::Float(number.as_f64().unwrap_or(f64::NAN))),
            J::String(text) => Out::Str(text.clone()),
            J::Array(items) => Out::List(items.iter().map(Out::json).collect()),
            J::Object(map) => Out::Map(
                map.iter()
                    .map(|(key, value)| (key.clone(), Out::json(value)))
                    .collect(),
            ),
        }
    }

    /// A validated report value whose objects keep their written order.
    pub fn ordered_json(value: &Json) -> Result<Out, String> {
        Ok(match value {
            Json::Null => Out::Null,
            Json::Bool(value) => Out::Bool(*value),
            Json::Int(Int::Small(value)) => Out::Int(i128::from(*value)),
            Json::Int(value) => value
                .text()
                .parse::<u64>()
                .map_or_else(|_| Out::WideInt(value.clone()), Out::count),
            Json::Float(value) => Out::Float(*value),
            Json::NonFinite(_) => return Err("report JSON requires finite numbers".to_owned()),
            Json::Unreadable(fault) => {
                return Err(format!("report JSON cannot hold {}", fault.kind));
            }
            Json::String(value) => Out::Str(value.text.to_string()),
            Json::Array(values) => Out::List(
                values
                    .iter()
                    .map(Out::ordered_json)
                    .collect::<Result<_, _>>()?,
            ),
            Json::Object(entries) => Out::Map(
                entries
                    .iter()
                    .map(|(key, value)| Ok((key.text.to_string(), Out::ordered_json(value)?)))
                    .collect::<Result<_, String>>()?,
            ),
        })
    }

    pub fn get(&self, key: &str) -> Option<&Out> {
        let Out::Map(entries) = self else { return None };
        entries
            .iter()
            .find_map(|(name, value)| (name == key).then_some(value))
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Out::Str(value) => Some(value),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Out::Float(value) => Some(*value),
            Out::WideInt(value) => Some(value.to_f64()),
            Out::Int(value) => value.to_string().parse().ok(),
            _ => None,
        }
    }

    /// Whether this is `null`.
    pub fn is_null(&self) -> bool {
        matches!(self, Out::Null)
    }

    /// Whether JSON emission would exceed orjson's 64-bit integer range.
    pub fn has_wide_integer(&self) -> bool {
        match self {
            Out::WideInt(_) => true,
            Out::List(items) => items.iter().any(Self::has_wide_integer),
            Out::Map(entries) => entries.iter().any(|(_, item)| item.has_wide_integer()),
            _ => false,
        }
    }

    /// The value written on one line with no spaces, as `orjson.dumps` writes it.
    pub fn compact(&self) -> String {
        let mut text = String::new();
        self.write(&mut text, None);
        text
    }

    /// The value written with two-space indentation, as `orjson.dumps(...,
    /// option=OPT_INDENT_2)` writes it, with no trailing newline.
    pub fn pretty(&self) -> String {
        let mut text = String::new();
        self.write(&mut text, Some(0));
        text
    }

    fn write(&self, text: &mut String, indent: Option<usize>) {
        match self {
            Out::Null => text.push_str("null"),
            Out::Bool(value) => text.push_str(if *value { "true" } else { "false" }),
            Out::Int(value) => text.push_str(&value.to_string()),
            Out::WideInt(value) => text.push_str(&value.text()),
            Out::Float(value) => {
                text.push_str(&pyfloat::orjson(*value).unwrap_or_else(|| "null".to_owned()));
            }
            Out::Str(value) => text.push_str(&string(value)),
            Out::List(items) => {
                if items.is_empty() {
                    text.push_str("[]");
                    return;
                }
                text.push('[');
                for (at, item) in items.iter().enumerate() {
                    if at > 0 {
                        text.push(',');
                    }
                    newline(text, indent.map(|level| level + 1));
                    item.write(text, indent.map(|level| level + 1));
                }
                newline(text, indent);
                text.push(']');
            }
            Out::Map(entries) => {
                if entries.is_empty() {
                    text.push_str("{}");
                    return;
                }
                text.push('{');
                for (at, (key, value)) in entries.iter().enumerate() {
                    if at > 0 {
                        text.push(',');
                    }
                    newline(text, indent.map(|level| level + 1));
                    text.push_str(&string(key));
                    text.push(':');
                    if indent.is_some() {
                        text.push(' ');
                    }
                    value.write(text, indent.map(|level| level + 1));
                }
                newline(text, indent);
                text.push('}');
            }
        }
    }
}

fn newline(text: &mut String, indent: Option<usize>) {
    if let Some(level) = indent {
        text.push('\n');
        for _ in 0..level {
            text.push_str("  ");
        }
    }
}

/// `value` as a JSON string, escaped as `orjson` escapes it: quotes, backslashes and control
/// characters, nothing past ASCII.
fn string(value: &str) -> String {
    serde_json::to_string(value).expect("a string serializes")
}

/// Python's `str()` of a float.
pub fn python_float(value: f64) -> String {
    pyfloat::repr(value)
}

/// CSV rows as Python's `csv.writer` writes them: `,` between fields, a field quoted when it
/// holds `,`, `"`, `\r` or `\n`, each `"` doubled, and `\r\n` after each row.
#[derive(Default)]
pub struct Csv {
    text: String,
}

impl Csv {
    /// Appends one row.
    pub fn row<S: AsRef<str>>(&mut self, fields: impl IntoIterator<Item = S>) {
        for (at, field) in fields.into_iter().enumerate() {
            if at > 0 {
                self.text.push(',');
            }
            let field = field.as_ref();
            if field.contains([',', '"', '\r', '\n']) {
                self.text.push('"');
                self.text.push_str(&field.replace('"', "\"\""));
                self.text.push('"');
            } else {
                self.text.push_str(field);
            }
        }
        self.text.push_str("\r\n");
    }

    /// The rows written.
    pub fn into_text(self) -> String {
        self.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_keeps_key_order_and_writes_floats_as_orjson_does() {
        let value = Out::Map(vec![
            ("b".into(), Out::Float(1e-5)),
            ("a".into(), Out::List(vec![Out::Int(1), Out::Null])),
            ("c".into(), Out::Map(Vec::new())),
        ]);
        assert_eq!(value.compact(), r#"{"b":0.00001,"a":[1,null],"c":{}}"#);
        assert_eq!(
            value.pretty(),
            "{\n  \"b\": 0.00001,\n  \"a\": [\n    1,\n    null\n  ],\n  \"c\": {}\n}"
        );
    }

    #[test]
    fn csv_quotes_as_python_does() {
        let mut csv = Csv::default();
        csv.row(["a", "b,c", "say \"hi\"", ""]);
        assert_eq!(csv.into_text(), "a,\"b,c\",\"say \"\"hi\"\"\",\r\n");
    }
}
