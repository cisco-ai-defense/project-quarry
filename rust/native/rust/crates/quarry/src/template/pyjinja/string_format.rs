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

//! Python string formatting with the template sandbox's field resolution.

use super::{attributes, py_repr, py_str, pyunicode};
use crate::foundation::quoting::py_repr_str;
use minijinja::formatting::{FormatStyle, format};
use minijinja::value::{Kwargs, Value, ValueKind, from_args};
use minijinja::{Error, ErrorKind};
use std::borrow::Cow;
use std::fmt::Write as _;

pub(super) fn call(source: &str, method: &str, args: &[Value]) -> Result<Value, Error> {
    let (positional, keywords): (&[Value], Kwargs) = from_args(args)?;
    let mapping = if method == "format_map" {
        if keywords.args().next().is_some() {
            return Err(error(
                "TypeError",
                "format_map() takes no keyword arguments",
            ));
        }
        let [map] = positional else {
            return Err(error(
                "TypeError",
                format!(
                    "format_map() takes exactly one argument ({} given)",
                    positional.len()
                ),
            ));
        };
        Some(map)
    } else {
        None
    };
    Formatter {
        positional: if mapping.is_some() { &[] } else { positional },
        keywords,
        mapping,
        next: Some(0),
    }
    .render(source, 2)
    .map(Value::from)
}

struct Formatter<'a> {
    positional: &'a [Value],
    keywords: Kwargs,
    mapping: Option<&'a Value>,
    // None means an explicit numeric field switched off automatic numbering.
    next: Option<usize>,
}

impl Formatter<'_> {
    fn render(&mut self, mut source: &str, depth: u8) -> Result<String, Error> {
        let mut out = String::new();
        while let Some(at) = source.find(['{', '}']) {
            out.push_str(&source[..at]);
            let brace = source.as_bytes()[at];
            source = &source[at + 1..];
            if source.as_bytes().first() == Some(&brace) {
                out.push(char::from(brace));
                source = &source[1..];
            } else if brace == b'}' {
                return Err(error(
                    "ValueError",
                    "Single '}' encountered in format string",
                ));
            } else {
                if depth == 0 {
                    return Err(error("ValueError", "Max string recursion exceeded"));
                }
                let (field, rest) = split_field(source)?;
                let (conversion, spec, rest) = split_spec(rest)?;
                let value = convert(self.resolve(field)?, conversion)?;
                let spec = if spec.contains('{') {
                    Cow::Owned(self.render(spec, depth - 1)?)
                } else {
                    Cow::Borrowed(spec)
                };
                out.push_str(&present(value, &spec)?);
                source = rest;
            }
        }
        out.push_str(source);
        Ok(out)
    }

    fn resolve(&mut self, field: &str) -> Result<Value, Error> {
        let root_end = field.find(['.', '[']).unwrap_or(field.len());
        let root = &field[..root_end];
        let mut path = &field[root_end..];
        let mut value = if field.is_empty() {
            let Some(index) = self.next else {
                return Err(error(
                    "ValueError",
                    "cannot switch from manual field specification to automatic field numbering",
                ));
            };
            self.next = Some(index + 1);
            self.position(index)?
        } else if let Some(index) = index(root)? {
            // Jinja2 delegates numbering to string.Formatter, which treats the complete
            // field name as explicit only if it is an integer without a path.
            if path.is_empty() {
                if self.next.is_some_and(|next| next != 0) {
                    return Err(error(
                        "ValueError",
                        "cannot switch from manual field specification to automatic field numbering",
                    ));
                }
                self.next = None;
            }
            self.position(index)?
        } else {
            self.keyword(root)?
        };
        while !path.is_empty() {
            let (key, found, rest) = if let Some(name) = path.strip_prefix('.') {
                let end = name.find(['.', '[']).unwrap_or(name.len());
                let (name, rest) = name.split_at(end);
                if name.is_empty() {
                    return Err(error("ValueError", "Empty attribute in format string"));
                }
                (Value::from(name), attributes::dotted(&value, name)?, rest)
            } else if let Some(key) = path.strip_prefix('[') {
                let (key, rest) = key
                    .split_once(']')
                    .ok_or_else(|| error("ValueError", "Missing ']' in format string"))?;
                if key.is_empty() {
                    return Err(error("ValueError", "Empty attribute in format string"));
                }
                let key = index(key)?.map_or_else(|| Value::from(key), Value::from);
                let found = attributes::lookup(&value, &key)?;
                (key, found, rest)
            } else {
                return Err(error(
                    "ValueError",
                    "Only '.' or '[' may follow ']' in format field specifier",
                ));
            };
            if found.is_undefined() && !rest.is_empty() {
                return Err(attributes::missing(&value, &key));
            }
            value = found;
            path = rest;
        }
        Ok(value)
    }

    fn position(&self, index: usize) -> Result<Value, Error> {
        self.positional
            .get(index)
            .cloned()
            .ok_or_else(|| error("IndexError", "tuple index out of range"))
    }

    fn keyword(&self, name: &str) -> Result<Value, Error> {
        let missing = || error("KeyError", py_repr_str(name));
        if let Some(map) = self.mapping {
            return match map.kind() {
                ValueKind::Map => map
                    .as_object()
                    .and_then(|map| map.get_value(&Value::from(name)))
                    .ok_or_else(missing),
                ValueKind::Seq | ValueKind::String | ValueKind::Bytes => Err(error(
                    "TypeError",
                    format!(
                        "{} indices must be integers or slices, not str",
                        attributes::type_name(map)
                    ),
                )),
                _ => Err(error(
                    "TypeError",
                    format!(
                        "'{}' object is not subscriptable",
                        attributes::type_name(map)
                    ),
                )),
            };
        }
        if self.keywords.has(name) {
            self.keywords.get(name)
        } else {
            Err(missing())
        }
    }
}

// Delimiters inside brackets belong to the mapping key, not the replacement field.
fn split_field(source: &str) -> Result<(&str, &str), Error> {
    let mut rest = source;
    while let Some(at) = rest.find(['[', '{', '!', ':', '}']) {
        match rest.as_bytes()[at] {
            b'[' => {
                let index = &rest[at + 1..];
                let end = index
                    .find(']')
                    .ok_or_else(|| error("ValueError", "expected '}' before end of string"))?;
                rest = &index[end + 1..];
            }
            b'{' => return Err(error("ValueError", "unexpected '{' in field name")),
            _ => {
                let end = source.len() - rest.len() + at;
                return Ok(source.split_at(end));
            }
        }
    }
    Err(error(
        "ValueError",
        if source.is_empty() {
            "Single '{' encountered in format string"
        } else {
            "expected '}' before end of string"
        },
    ))
}

fn split_spec(mut rest: &str) -> Result<(Option<char>, &str, &str), Error> {
    let conversion = if let Some(conversion) = rest.strip_prefix('!') {
        let ch = conversion.chars().next().ok_or_else(|| {
            error(
                "ValueError",
                "end of string while looking for conversion specifier",
            )
        })?;
        rest = &conversion[ch.len_utf8()..];
        Some(ch)
    } else {
        None
    };
    if let Some(rest) = rest.strip_prefix('}') {
        return Ok((conversion, "", rest));
    }
    let spec = rest
        .strip_prefix(':')
        .ok_or_else(|| error("ValueError", "expected ':' after conversion specifier"))?;
    let mut nested = 0;
    for (at, ch) in spec.char_indices() {
        match ch {
            '{' => nested += 1,
            '}' if nested == 0 => return Ok((conversion, &spec[..at], &spec[at + 1..])),
            '}' => nested -= 1,
            _ => (),
        }
    }
    Err(error("ValueError", "unmatched '{' in format spec"))
}

fn index(key: &str) -> Result<Option<usize>, Error> {
    if key.is_ascii() {
        return if !key.is_empty() && key.bytes().all(|byte| byte.is_ascii_digit()) {
            key.parse().map(Some).map_err(|_| index_overflow())
        } else {
            Ok(None)
        };
    }
    let mut value = Some(0usize);
    for ch in key.chars() {
        let cp = u32::from(ch);
        let end = pyunicode::DECIMAL_ZEROES.partition_point(|&zero| zero <= cp);
        let Some(&zero) = pyunicode::DECIMAL_ZEROES[..end]
            .last()
            .filter(|&&zero| cp - zero < 10)
        else {
            return Ok(None);
        };
        value = value.and_then(|value| value.checked_mul(10)?.checked_add((cp - zero) as usize));
    }
    value.map(Some).ok_or_else(index_overflow)
}

fn index_overflow() -> Error {
    error("ValueError", "Too many decimal digits in format string")
}

fn convert(value: Value, conversion: Option<char>) -> Result<Value, Error> {
    Ok(match conversion {
        None => value,
        Some('s') => Value::from(py_str(&value)),
        Some('r') => Value::from(py_repr(&value)),
        Some('a') => {
            let mut out = String::new();
            for ch in py_repr(&value).chars() {
                match u32::from(ch) {
                    0..=0x7f => out.push(ch),
                    cp @ 0x80..=0xff => write!(out, "\\x{cp:02x}").expect("write to string"),
                    cp @ 0x100..=0xffff => write!(out, "\\u{cp:04x}").expect("write to string"),
                    cp => write!(out, "\\U{cp:08x}").expect("write to string"),
                }
            }
            Value::from(out)
        }
        Some(conversion) => {
            return Err(error(
                "ValueError",
                format!("Unknown conversion specifier {conversion}"),
            ));
        }
    })
}

fn present(value: Value, spec: &str) -> Result<String, Error> {
    if spec.is_empty() {
        return Ok(py_str(&value));
    }
    match value.kind() {
        ValueKind::Bool | ValueKind::Number | ValueKind::String => (),
        _ => {
            return Err(error(
                "TypeError",
                format!(
                    "unsupported format string passed to {}.__format__",
                    attributes::type_name(&value)
                ),
            ));
        }
    }
    let value = if value.kind() == ValueKind::Bool {
        Value::from(i32::from(value.is_true()))
    } else {
        value
    };
    if spec.contains(['{', '}']) {
        return Err(error("ValueError", "Invalid format specifier"));
    }
    let kind = attributes::type_name(&value);
    let format_code = spec.chars().last().filter(char::is_ascii_alphabetic);
    if let Some(code) = format_code
        && (kind == "str") != (code == 's')
    {
        return Err(unknown_code(code, kind));
    }
    format(FormatStyle::StrFormat, &format!("{{:{spec}}}"), &[value]).map_err(|cause| {
        let detail = cause.detail().unwrap_or_default();
        if detail.starts_with("invalid conversion type")
            && let Some(code) = spec.chars().last()
        {
            return unknown_code(code, kind);
        }
        error("ValueError", detail)
    })
}

fn unknown_code(code: char, kind: &str) -> Error {
    error(
        "ValueError",
        format!("Unknown format code '{code}' for object of type '{kind}'"),
    )
}

fn error(kind: &str, detail: impl std::fmt::Display) -> Error {
    Error::new(ErrorKind::InvalidOperation, format!("{kind}: {detail}"))
}
