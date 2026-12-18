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

//! Canonical JSON encodings used by archive, model and decision identities.

use std::fmt::Write as _;

use serde_json::Value as J;

use crate::services::json::Json as Exact;
use crate::services::json::NonFinite;
use crate::template::{pyfloat, pyjson};

/// `value` as Python's `json.dumps(value, sort_keys=True, separators=(",", ":"))` writes
/// it, ASCII escapes included: the text `tree_sha256` and the model identities hash.
#[must_use]
pub fn python_json(value: &J) -> String {
    let mut out = String::new();
    write(value, true, &mut out);
    out
}

/// `value` in S-F-9's canonical form: keys sorted by code point, compact separators, every
/// character other than those JSON escapes written as itself (Python's
/// `json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`).
#[must_use]
pub fn canonical_json(value: &J) -> String {
    let mut out = String::new();
    write(value, false, &mut out);
    out
}

/// Canonical configuration JSON with exact integers. The keys are sorted by code point.
pub(crate) fn exact_json(value: &Exact, ascii: bool) -> String {
    fn write(value: &Exact, ascii: bool, out: &mut String) {
        match value {
            Exact::Null => out.push_str("null"),
            Exact::Bool(true) => out.push_str("true"),
            Exact::Bool(false) => out.push_str("false"),
            Exact::Int(value) => out.push_str(&value.text()),
            Exact::Float(value) => out.push_str(&pyfloat::json(*value)),
            Exact::NonFinite(value) => out.push_str(match value {
                NonFinite::Nan => "NaN",
                NonFinite::Infinity => "Infinity",
                NonFinite::NegativeInfinity => "-Infinity",
            }),
            Exact::Unreadable(_) => unreachable!("configuration contains only JSON values"),
            Exact::String(text) => pyjson::write_str(&text.text, ascii, out),
            Exact::Array(values) => {
                out.push('[');
                for (at, value) in values.iter().enumerate() {
                    if at != 0 {
                        out.push(',');
                    }
                    write(value, ascii, out);
                }
                out.push(']');
            }
            Exact::Object(fields) => {
                let mut fields: Vec<_> = fields.iter().collect();
                fields.sort_by(|(a, _), (b, _)| a.text.cmp(&b.text));
                out.push('{');
                for (at, (key, value)) in fields.into_iter().enumerate() {
                    if at != 0 {
                        out.push(',');
                    }
                    pyjson::write_str(&key.text, ascii, out);
                    out.push(':');
                    write(value, ascii, out);
                }
                out.push('}');
            }
        }
    }
    let mut out = String::new();
    write(value, ascii, &mut out);
    out
}

fn write(value: &J, ascii: bool, out: &mut String) {
    match value {
        J::Null => out.push_str("null"),
        J::Bool(true) => out.push_str("true"),
        J::Bool(false) => out.push_str("false"),
        J::Number(number) => match (number.as_i64(), number.as_u64(), number.as_f64()) {
            (Some(int), _, _) => {
                let _ = write!(out, "{int}");
            }
            (None, Some(int), _) => {
                let _ = write!(out, "{int}");
            }
            (None, None, Some(float)) => out.push_str(&pyfloat::json(float)),
            _ => out.push_str("null"),
        },
        J::String(text) => pyjson::write_str(text, ascii, out),
        J::Array(items) => {
            out.push('[');
            for (at, item) in items.iter().enumerate() {
                if at > 0 {
                    out.push(',');
                }
                write(item, ascii, out);
            }
            out.push(']');
        }
        J::Object(fields) => {
            // serde_json's map is ordered by key, as `sort_keys` orders them.
            out.push('{');
            for (at, (key, item)) in fields.iter().enumerate() {
                if at > 0 {
                    out.push(',');
                }
                pyjson::write_str(key, ascii, out);
                out.push(':');
                write(item, ascii, out);
            }
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn python_json_matches_json_dumps() {
        // json.dumps({"b": [1, 0.5, 1e-05, 1e+16, 3.0], "a": "é\n\"", "c": None, "d": True},
        //            sort_keys=True, separators=(",", ":"))
        let value = json!({"b": [1, 0.5, 1e-5, 1e16, 3.0], "a": "é\n\"", "c": null, "d": true});
        assert_eq!(
            python_json(&value),
            concat!(
                r#"{"a":""#,
                "\\u00e9",
                r#"\n\"","b":[1,0.5,1e-05,1e+16,3.0],"c":null,"d":true}"#
            )
        );
    }
}
