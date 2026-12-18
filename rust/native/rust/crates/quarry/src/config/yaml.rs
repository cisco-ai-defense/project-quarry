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

//! Plain YAML 1.2 on `saphyr-parser` events (S-G-57): the core schema for untagged plain
//! scalars, quoted and block scalars as strings, and every construct outside plain YAML 1.2 an
//! error with its line and column: a repeated key (compared after resolution), a plain `<<`
//! merge key, any tag, `.inf` and `.nan`, a key that is not a string, more than one document,
//! a `%YAML` directive other than 1.2, a `%TAG` directive, a character outside YAML's printable
//! set, a lone-surrogate escape, input that is not UTF-8 and nesting past 128 collections.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Write as _;

use saphyr_parser::{Event, Parser, ScalarStyle, Span, Tag};

use super::value::{Node, Value};

/// A structural YAML error: the reader stops at the first one (S-G-56).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YamlError {
    /// 1-based line.
    pub line: u32,
    /// 1-based column.
    pub column: u32,
    /// What is wrong.
    pub message: String,
    /// The dotted path of the value at fault, such as `limits.rule_timeout` or
    /// `models.j.openai.weights.0` (a list item by index), when the error is a mapping
    /// value's or a list item's.
    pub field: Option<String>,
}

impl std::fmt::Display for YamlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {} column {}", self.line, self.column)?;
        if let Some(field) = &self.field {
            write!(f, ", {field}")?;
        }
        write!(f, ": {}", self.message)
    }
}

impl std::error::Error for YamlError {}

/// The deepest nesting of collections, the document's top-level mapping included.
pub const MAX_DEPTH: usize = 128;
/// The nodes aliases may expand to in one document, so a small file cannot expand without
/// bound.
const ALIAS_NODE_BUDGET: usize = 100_000;

fn position(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

fn error_at(span: Span, message: impl Into<String>) -> YamlError {
    YamlError {
        line: position(span.start.line()),
        column: position(span.start.col() + 1),
        message: message.into(),
        field: None,
    }
}

fn is_decimal(text: &str) -> bool {
    let digits = text.strip_prefix(['-', '+']).unwrap_or(text);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// `[-+]? ( \. [0-9]+ | [0-9]+ ( \. [0-9]* )? ) ( [eE] [-+]? [0-9]+ )?`
fn is_core_float(text: &str) -> bool {
    let bytes = text.strip_prefix(['-', '+']).unwrap_or(text).as_bytes();
    let digits = |from: usize| {
        bytes[from..]
            .iter()
            .take_while(|c| c.is_ascii_digit())
            .count()
    };
    let integer = digits(0);
    let mut at = integer;
    if bytes.get(at) == Some(&b'.') {
        at += 1;
        let fraction = digits(at);
        at += fraction;
        if integer == 0 && fraction == 0 {
            return false;
        }
    } else if integer == 0 {
        return false;
    }
    if matches!(bytes.get(at), Some(b'e' | b'E')) {
        at += 1;
        if matches!(bytes.get(at), Some(b'-' | b'+')) {
            at += 1;
        }
        let exponent = digits(at);
        if exponent == 0 {
            return false;
        }
        at += exponent;
    }
    at == bytes.len()
}

/// Canonical decimal digits of an unsigned number in `base`, of any length.
fn radix_digits(digits: &str, base: u32) -> String {
    // Little-endian base-10^9 limbs.
    let mut limbs: Vec<u64> = vec![0];
    for digit in digits.chars() {
        let mut carry = u64::from(digit.to_digit(base).unwrap_or(0));
        for limb in &mut limbs {
            let next = *limb * u64::from(base) + carry;
            *limb = next % 1_000_000_000;
            carry = next / 1_000_000_000;
        }
        if carry > 0 {
            limbs.push(carry);
        }
    }
    let mut out = limbs.last().copied().unwrap_or(0).to_string();
    for limb in limbs.iter().rev().skip(1) {
        let _ = write!(out, "{limb:09}");
    }
    out
}

/// The core schema's value of one untagged plain scalar.
fn resolve_plain(text: &str, span: Span) -> Result<Value, YamlError> {
    match text {
        "" | "~" | "null" | "Null" | "NULL" => return Ok(Value::Null),
        "true" | "True" | "TRUE" => return Ok(Value::Bool(true)),
        "false" | "False" | "FALSE" => return Ok(Value::Bool(false)),
        _ => {}
    }
    let unsigned = text.strip_prefix(['-', '+']).unwrap_or(text);
    if matches!(unsigned, ".inf" | ".Inf" | ".INF") || matches!(text, ".nan" | ".NaN" | ".NAN") {
        return Err(error_at(
            span,
            format!("{text} is not a finite number; configuration numbers are finite"),
        ));
    }
    if let Some(hex) = text.strip_prefix("0x")
        && !hex.is_empty()
        && hex.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Ok(Value::Int(radix_digits(hex, 16)));
    }
    if let Some(octal) = text.strip_prefix("0o")
        && !octal.is_empty()
        && octal.bytes().all(|b| (b'0'..=b'7').contains(&b))
    {
        return Ok(Value::Int(radix_digits(octal, 8)));
    }
    if is_decimal(text) {
        // YAML 1.2 allows leading zeros: 017 is seventeen.
        let negative = text.starts_with('-');
        let digits = unsigned.trim_start_matches('0');
        // Quarry's YAML loader converts a decimal integer with `int()`, which refuses
        // more than 4,300 digits; it reads one written with a leading zero as octal or a
        // float, which have no such limit.
        if digits.len() == unsigned.len()
            && let Some(message) = crate::foundation::numbers::decimal_digit_limit(digits.len())
        {
            return Err(error_at(span, message));
        }
        return Ok(Value::Int(if digits.is_empty() {
            "0".to_owned()
        } else if negative {
            format!("-{digits}")
        } else {
            digits.to_owned()
        }));
    }
    if is_core_float(text) {
        let number: f64 = text
            .parse()
            .map_err(|_| error_at(span, format!("{text} is not a number")))?;
        if !number.is_finite() {
            return Err(error_at(span, format!("{text} overflows a 64-bit float")));
        }
        return Ok(Value::Float(number));
    }
    Ok(Value::Str(text.to_owned()))
}

/// YAML's printable set (1.2.2 section 5.1).
fn check_printable(text: &str) -> Result<(), YamlError> {
    let (mut line, mut column) = (1u32, 1u32);
    let mut characters = text.chars().peekable();
    while let Some(character) = characters.next() {
        let printable = matches!(character,
            '\t' | '\n' | '\r' | '\u{20}'..='\u{7e}' | '\u{85}' | '\u{a0}'..='\u{d7ff}'
            | '\u{e000}'..='\u{fffd}' | '\u{10000}'..='\u{10ffff}');
        if !printable {
            return Err(YamlError {
                line,
                column,
                message: format!(
                    "character U+{:04X} is not allowed in YAML",
                    u32::from(character)
                ),
                field: None,
            });
        }
        // YAML's line breaks: LF, CRLF and a CR alone.
        if character == '\n' || (character == '\r' && characters.peek() != Some(&'\n')) {
            line += 1;
            column = 1;
        } else {
            column += 1;
        }
    }
    Ok(())
}

/// Directives sit before the first `---`; only `%YAML 1.2` is accepted.
fn check_directives(text: &str) -> Result<(), YamlError> {
    // YAML's line breaks: LF, CRLF and a CR alone (U+0085 is an ordinary character).
    for (index, line) in text
        .split("\r\n")
        .flat_map(|l| l.split(['\r', '\n']))
        .enumerate()
    {
        let line = line.trim_start_matches('\u{feff}');
        if line.starts_with("---") {
            return Ok(());
        }
        let at = |message: String| YamlError {
            line: position(index + 1),
            column: 1,
            message,
            field: None,
        };
        if let Some(rest) = line.strip_prefix('%') {
            let words: Vec<&str> = rest
                .split('#')
                .next()
                .unwrap_or("")
                .split_whitespace()
                .collect();
            match words.as_slice() {
                ["YAML", "1.2"] => {}
                ["YAML", version] => {
                    return Err(at(format!(
                        "%YAML {version} is not YAML 1.2; remove the directive and write YAML 1.2"
                    )));
                }
                ["TAG", ..] => {
                    return Err(at(
                        "tags are not supported (found a %TAG directive)".to_owned()
                    ));
                }
                _ => {}
            }
            continue;
        }
        if !line.split('#').next().unwrap_or("").trim().is_empty() {
            // Content before any `---` is an implicit document, which has no directives.
            return Ok(());
        }
    }
    Ok(())
}

enum Frame {
    Seq(Vec<Node>, usize, Span),
    Map(Vec<(String, Node)>, Option<String>, usize, Span),
}

struct Reader {
    stack: Vec<Frame>,
    documents: Vec<Node>,
    anchors: HashMap<usize, Node>,
    alias_budget: usize,
    error: Option<YamlError>,
}

/// Counts nodes and maximum collection nesting depth of an anchored subtree iteratively.
fn measure_alias(root: &Node) -> (usize, usize) {
    let mut nodes = 0usize;
    let mut max_depth = 0usize;
    let mut pending = vec![(root, 0usize)];
    while let Some((node, depth)) = pending.pop() {
        nodes += 1;
        match &node.value {
            Value::Seq(items) => {
                let next = depth + 1;
                max_depth = max_depth.max(next);
                for item in items {
                    pending.push((item, next));
                }
            }
            Value::Map(entries) => {
                let next = depth + 1;
                max_depth = max_depth.max(next);
                for (_, item) in entries {
                    pending.push((item, next));
                }
            }
            _ => {}
        }
    }
    (nodes, max_depth)
}

impl Reader {
    fn fail(&mut self, error: YamlError) {
        if self.error.is_none() {
            self.error = Some(error);
        }
    }

    fn node(value: Value, span: Span) -> Node {
        Node {
            value,
            line: position(span.start.line()),
            column: position(span.start.col() + 1),
        }
    }

    fn push(&mut self, node: Node, anchor: usize, span: Span, plain: bool) {
        if anchor > 0 {
            self.anchors.insert(anchor, node.clone());
        }
        match self.stack.last_mut() {
            None => self.documents.push(node),
            Some(Frame::Seq(items, _, _)) => items.push(node),
            Some(Frame::Map(entries, key, _, _)) => match key.take() {
                Some(name) => entries.push((name, node)),
                None => match node.value {
                    Value::Str(name) if plain && name == "<<" => {
                        self.fail(error_at(
                            span,
                            "merge keys (<<) are YAML 1.1; write the keys out",
                        ));
                    }
                    Value::Str(name) => {
                        if entries.iter().any(|(k, _)| *k == name) {
                            self.fail(error_at(span, format!("repeated key {name:?}")));
                        } else {
                            *key = Some(name);
                        }
                    }
                    other => {
                        let kind = match other {
                            Value::Null => "null",
                            Value::Bool(_) => "a boolean",
                            Value::Int(_) | Value::Float(_) => "a number",
                            _ => "a collection",
                        };
                        self.fail(error_at(
                            span,
                            format!("a mapping key must be a string, not {kind}; quote it"),
                        ));
                    }
                },
            },
        }
    }

    /// The dotted path of the value the next node is: each enclosing mapping's pending key and
    /// each enclosing list's next index. `None` for a mapping key or the document itself.
    fn value_path(&self) -> Option<String> {
        let mut parts = Vec::with_capacity(self.stack.len());
        for frame in &self.stack {
            match frame {
                Frame::Seq(items, ..) => parts.push(items.len().to_string()),
                Frame::Map(_, Some(key), ..) => parts.push(key.clone()),
                Frame::Map(_, None, ..) => return None,
            }
        }
        (!parts.is_empty()).then(|| parts.join("."))
    }

    fn refuse_tag(&mut self, tag: Option<&Cow<'_, Tag>>, span: Span) -> bool {
        if let Some(tag) = tag {
            self.fail(error_at(
                span,
                format!("tags are not supported (found {tag})"),
            ));
            return true;
        }
        false
    }

    fn open(&mut self, frame: Frame, span: Span) {
        if self.stack.len() >= MAX_DEPTH {
            self.fail(error_at(
                span,
                format!("nests deeper than {MAX_DEPTH} levels"),
            ));
            return;
        }
        self.stack.push(frame);
    }

    fn on_event(&mut self, event: Event<'_>, span: Span) {
        match event {
            Event::Scalar(text, style, anchor, tag) => {
                if self.refuse_tag(tag.as_ref(), span) {
                    return;
                }
                let plain = style == ScalarStyle::Plain;
                let value = if plain {
                    match resolve_plain(&text, span) {
                        Ok(value) => value,
                        Err(error) => {
                            let field = self.value_path();
                            return self.fail(YamlError { field, ..error });
                        }
                    }
                } else {
                    Value::Str(text.into_owned())
                };
                self.push(Self::node(value, span), anchor, span, plain);
            }
            Event::SequenceStart(anchor, tag) => {
                if !self.refuse_tag(tag.as_ref(), span) {
                    self.open(Frame::Seq(Vec::new(), anchor, span), span);
                }
            }
            Event::MappingStart(anchor, tag) => {
                if !self.refuse_tag(tag.as_ref(), span) {
                    self.open(Frame::Map(Vec::new(), None, anchor, span), span);
                }
            }
            Event::SequenceEnd => {
                if let Some(Frame::Seq(items, anchor, start)) = self.stack.pop() {
                    self.push(Self::node(Value::Seq(items), start), anchor, start, false);
                }
            }
            Event::MappingEnd => {
                if let Some(Frame::Map(entries, _, anchor, start)) = self.stack.pop() {
                    self.push(Self::node(Value::Map(entries), start), anchor, start, false);
                }
            }
            Event::Alias(id) => {
                let Some(node) = self.anchors.get(&id).cloned() else {
                    return self.fail(error_at(span, "alias names no anchor"));
                };
                let (nodes, depth) = measure_alias(&node);
                if self.stack.len().saturating_add(depth) > MAX_DEPTH {
                    return self.fail(error_at(
                        span,
                        format!("nests deeper than {MAX_DEPTH} levels"),
                    ));
                }
                if nodes > self.alias_budget {
                    return self.fail(error_at(span, "aliases expand past the node budget"));
                }
                self.alias_budget -= nodes;
                self.push(node, 0, span, false);
            }
            // A second document fails at its start, before its contents are read.
            Event::DocumentStart(_) if !self.documents.is_empty() => {
                self.fail(error_at(
                    span,
                    "holds more than one document; a configuration is one",
                ));
            }
            Event::DocumentStart(_)
            | Event::DocumentEnd
            | Event::StreamStart
            | Event::StreamEnd
            | Event::Nothing => {}
        }
    }
}

/// One document from bytes; `None` for a stream with no document.
///
/// # Errors
///
/// The first structural error, with its line and column.
pub fn read_bytes(bytes: &[u8]) -> Result<Option<Node>, YamlError> {
    let text = std::str::from_utf8(bytes).map_err(|error| YamlError {
        line: 1,
        column: 1,
        message: format!("not UTF-8: {error}"),
        field: None,
    })?;
    read(text)
}

/// One document from text; `None` for a stream with no document.
///
/// # Errors
///
/// The first structural error, with its line and column.
pub fn read(text: &str) -> Result<Option<Node>, YamlError> {
    check_printable(text)?;
    check_directives(text)?;
    let mut reader = Reader {
        stack: Vec::new(),
        documents: Vec::new(),
        anchors: HashMap::new(),
        alias_budget: ALIAS_NODE_BUDGET,
        error: None,
    };
    // Events are pulled one by one, so nesting never recurses.
    for event in Parser::new_from_str(text) {
        match event {
            Ok((event, span)) => reader.on_event(event, span),
            Err(error) => {
                let marker = error.marker();
                return Err(YamlError {
                    line: position(marker.line()),
                    column: position(marker.col() + 1),
                    message: error.info().to_owned(),
                    field: None,
                });
            }
        }
        if let Some(error) = reader.error.take() {
            return Err(error);
        }
    }
    match reader.documents.len() {
        0 => Ok(None),
        1 => Ok(reader.documents.pop()),
        n => Err(YamlError {
            line: 1,
            column: 1,
            message: format!("holds {n} documents; a configuration is one"),
            field: None,
        }),
    }
}
