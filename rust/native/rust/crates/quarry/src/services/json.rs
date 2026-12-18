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

//! The JSON reader every input text goes through: JSON text input (S-A-44), tool-call
//! arguments (S-A-43) and the values a host passes. It keeps what a faithful reading needs and
//! a generic decoder drops: every entry of an object that repeats a key, integers exactly
//! (S-A-2), a float past the binary64 range and the tokens `NaN` and `Infinity` as their own
//! value, and a string whose escapes leave an unpaired surrogate (S-A-18). Each of these is a
//! fault of the place that holds it, which the reader of that place decides; the reader here
//! only records them. It is iterative, so nesting depth never touches the stack.

use std::borrow::Cow;
use std::collections::HashMap;
use std::convert::Infallible;
use std::ops::Range;
use std::sync::Arc;

use serde::ser::{Error as _, SerializeMap, SerializeSeq};
use serde::{Serialize, Serializer};
use serde_json::value::RawValue;

use crate::eval::value::TextBytes;
use crate::foundation::numbers::Int;
use crate::foundation::numbers::float_text;

pub(crate) mod model;

pub(crate) type ScalarLocations = HashMap<Arc<str>, ScalarLocation>;

/// The position of a decoded scalar in its original JSON, in code points.
#[derive(Debug)]
pub(crate) enum ScalarLocation {
    Exact {
        start: usize,
        escapes: Vec<(usize, usize)>,
    },
    Normalized {
        start: usize,
        end: usize,
    },
}

impl ScalarLocation {
    pub(crate) fn new(start: usize, written: &str, decoded: &str) -> Self {
        let Some(inner) = written
            .strip_prefix('"')
            .and_then(|text| text.strip_suffix('"'))
        else {
            return if written == decoded {
                Self::Exact {
                    start,
                    escapes: Vec::new(),
                }
            } else {
                Self::Normalized {
                    start,
                    end: start + written.chars().count(),
                }
            };
        };
        let start = start + 1;
        let mut escapes = Vec::new();
        if inner.contains('\\') {
            let mut chars = inner.chars();
            let mut point = 0;
            let mut extra = 0;
            while let Some(character) = chars.next() {
                point += 1;
                if character != '\\' {
                    continue;
                }
                extra += 1;
                if chars.next() == Some('u') {
                    let unit = chars.by_ref().take(4).fold(0, |value, digit| {
                        (value << 4) | digit.to_digit(16).expect("valid Unicode escape")
                    });
                    extra += 4;
                    if (0xd800..0xdc00).contains(&unit)
                        && let Some(low) = chars
                            .as_str()
                            .strip_prefix("\\u")
                            .and_then(|tail| tail.get(..4))
                        && let Ok(low) = u16::from_str_radix(low, 16)
                        && (0xdc00..0xe000).contains(&low)
                    {
                        chars.nth(5);
                        extra += 6;
                    }
                }
                escapes.push((point, extra));
            }
        }
        Self::Exact { start, escapes }
    }

    pub(crate) fn bound(&self, offset: usize, end: bool) -> usize {
        match self {
            Self::Exact { start, escapes } => {
                let before = escapes.partition_point(|&(at, _)| at <= offset);
                start + offset + before.checked_sub(1).map_or(0, |at| escapes[at].1)
            }
            Self::Normalized { start, end: last } => {
                if end {
                    *last
                } else {
                    *start
                }
            }
        }
    }
}

/// A JSON value as sent.
#[derive(Clone, Debug, Default)]
pub enum Json {
    /// `null`.
    #[default]
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// A number written without a fraction or exponent.
    Int(Int),
    /// A number written with one, finite.
    Float(f64),
    /// `NaN`, `Infinity`, `-Infinity`, or a number past the float range (S-A-3).
    NonFinite(NonFinite),
    /// A string.
    String(JsonString),
    /// A list.
    Array(Arc<[Json]>),
    /// An object, every entry in sent order, repeated keys included.
    Object(Arc<[(JsonString, Json)]>),
    /// A host value that could not be represented as JSON, kept where admission reads it.
    Unreadable(Arc<Unreadable>),
}

/// A non-JSON host value's original type and why conversion stopped.
#[derive(Clone, Debug, PartialEq)]
pub struct Unreadable {
    /// The host's name for the type at this position.
    pub kind: String,
    /// The problem found reading it.
    pub reason: UnreadableReason,
    /// An already projected value whose separate host validation view failed.
    pub projected: Option<Json>,
    /// Python's representations of an object's keys that are not strings.
    pub foreign_keys: Vec<String>,
    /// The compact size of its host view when it differs from the projected value.
    pub measured_size: Option<u64>,
}

/// Problems a host snapshot can discover before structural admission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnreadableReason {
    /// A value of a type JSON cannot hold.
    Value,
    /// An object with a non-string key.
    Key,
    /// An open container reached a second time.
    Cycle,
    /// A container beyond the snapshot depth limit.
    Depth,
    /// A timeline entry too large to retain in the snapshot.
    Size,
    /// The failure from validating a Python container subclass's iterator view.
    Validation(String),
    /// A Python method raised when obtaining the validation view.
    HostValidation(String),
}

impl Drop for Json {
    /// Drops nested lists and objects from a heap stack, so a value nested to any depth drops
    /// without touching the call stack.
    fn drop(&mut self) {
        let mut stack = Vec::new();
        take_children(self, &mut stack);
        while let Some(mut value) = stack.pop() {
            take_children(&mut value, &mut stack);
        }
    }
}

/// Moves the containers directly inside `value`, when it owns them alone, onto `stack`.
fn take_children(value: &mut Json, stack: &mut Vec<Json>) {
    let nested = |item: &mut Json, stack: &mut Vec<Json>| {
        if matches!(item, Json::Array(_) | Json::Object(_)) {
            stack.push(std::mem::replace(item, Json::Null));
        }
    };
    match value {
        Json::Array(items) => {
            if let Some(items) = Arc::get_mut(items) {
                for item in items.iter_mut() {
                    nested(item, stack);
                }
            }
        }
        Json::Object(entries) => {
            if let Some(entries) = Arc::get_mut(entries) {
                for (_, item) in entries.iter_mut() {
                    nested(item, stack);
                }
            }
        }
        _ => {}
    }
}

/// The non-finite values, by the text Python's `json.dumps` writes for them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonFinite {
    /// `NaN`.
    Nan,
    /// `Infinity`, or a positive number past the range.
    Infinity,
    /// `-Infinity`, or a negative number past the range.
    NegativeInfinity,
}

/// A string of the input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonString {
    /// Its text; each unpaired surrogate is U+FFFD here, which is three UTF-8 bytes, as S-A-37
    /// counts an unpaired surrogate.
    pub text: TextBytes,
    /// Whether it held an unpaired surrogate, which makes it unreadable (S-A-18).
    pub lone_surrogate: bool,
}

impl JsonString {
    /// A valid string.
    #[must_use]
    pub fn new(text: &str) -> JsonString {
        JsonString {
            text: TextBytes::from(text),
            lone_surrogate: false,
        }
    }
}

impl From<String> for JsonString {
    fn from(text: String) -> Self {
        Self {
            text: text.into(),
            lone_surrogate: false,
        }
    }
}

impl From<&str> for JsonString {
    fn from(text: &str) -> Self {
        Self::new(text)
    }
}

impl From<String> for Json {
    fn from(text: String) -> Self {
        Self::String(text.into())
    }
}

impl From<&str> for Json {
    fn from(text: &str) -> Self {
        Self::String(text.into())
    }
}

impl From<TextBytes> for Json {
    fn from(text: TextBytes) -> Self {
        Self::String(JsonString {
            text,
            lone_surrogate: false,
        })
    }
}

impl<T: Into<Json>> From<Option<T>> for Json {
    fn from(value: Option<T>) -> Self {
        value.map_or(Self::Null, Into::into)
    }
}

impl<T: Into<Json>> From<Vec<T>> for Json {
    fn from(values: Vec<T>) -> Self {
        Self::Array(values.into_iter().map(Into::into).collect())
    }
}

impl PartialEq for Json {
    fn eq(&self, other: &Self) -> bool {
        enum Frame<'a> {
            Array(std::slice::Iter<'a, Json>, std::slice::Iter<'a, Json>),
            Object(
                std::slice::Iter<'a, (JsonString, Json)>,
                std::slice::Iter<'a, (JsonString, Json)>,
            ),
        }
        let mut stack: Vec<Frame<'_>> = Vec::new();
        let mut next = Some((self, other));
        loop {
            let Some((a, b)) = next else {
                let Some(frame) = stack.last_mut() else {
                    return true;
                };
                match frame {
                    Frame::Array(xs, ys) => {
                        if let (Some(x), Some(y)) = (xs.next(), ys.next()) {
                            next = Some((x, y));
                        } else {
                            stack.pop();
                        }
                    }
                    Frame::Object(xs, ys) => {
                        if let (Some((kx, vx)), Some((ky, vy))) = (xs.next(), ys.next()) {
                            if kx != ky {
                                return false;
                            }
                            next = Some((vx, vy));
                        } else {
                            stack.pop();
                        }
                    }
                }
                continue;
            };
            next = None;
            match (a, b) {
                (Self::Null, Self::Null) => {}
                (Self::Bool(x), Self::Bool(y)) if x == y => {}
                (Self::Int(x), Self::Int(y)) if x == y => {}
                (Self::Float(x), Self::Float(y)) if x == y => {}
                (Self::NonFinite(x), Self::NonFinite(y)) if x == y => {}
                (Self::String(x), Self::String(y)) if x == y => {}
                (Self::Array(x), Self::Array(y)) if x.len() == y.len() => {
                    if !x.is_empty() {
                        stack.push(Frame::Array(x.iter(), y.iter()));
                    }
                }
                (Self::Object(x), Self::Object(y)) if x.len() == y.len() => {
                    if !x.is_empty() {
                        stack.push(Frame::Object(x.iter(), y.iter()));
                    }
                }
                (Self::Unreadable(x), Self::Unreadable(y)) => {
                    let Unreadable {
                        kind: kx,
                        reason: rx,
                        projected: px,
                        foreign_keys: fx,
                        measured_size: mx,
                    } = &**x;
                    let Unreadable {
                        kind: ky,
                        reason: ry,
                        projected: py,
                        foreign_keys: fy,
                        measured_size: my,
                    } = &**y;
                    if kx != ky || rx != ry || fx != fy || mx != my {
                        return false;
                    }
                    match (px, py) {
                        (None, None) => {}
                        (Some(px), Some(py)) => next = Some((px, py)),
                        _ => return false,
                    }
                }
                _ => return false,
            }
        }
    }
}

impl From<serde_json::Value> for Json {
    fn from(value: serde_json::Value) -> Self {
        use serde_json::Value as V;
        match value {
            V::Null => Self::Null,
            V::Bool(value) => Self::Bool(value),
            V::Number(n) => {
                if let Some(n) = n.as_i64() {
                    Self::Int(Int::Small(n))
                } else if let Some(n) = n.as_u64() {
                    Self::Int(Int::from_words(false, &[n]))
                } else {
                    Self::Float(n.as_f64().expect("a serde JSON number is finite"))
                }
            }
            V::String(text) => Self::from(text),
            V::Array(values) => Self::from(values),
            V::Object(fields) => Self::object(fields.into_iter().map(|(k, v)| (k, v.into()))),
        }
    }
}

impl Serialize for Json {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Serialized(self, 0).serialize(serializer)
    }
}

struct Serialized<'a>(&'a Json, usize);

impl Serialize for Serialized<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self(value, depth) = *self;
        match value {
            Json::Unreadable(_) => Err(S::Error::custom("unreadable JSON value")),
            Json::Null => serializer.serialize_unit(),
            Json::Bool(value) => serializer.serialize_bool(*value),
            Json::Int(Int::Small(n)) => serializer.serialize_i64(*n),
            Json::Int(n) => RawValue::from_string(n.text())
                .map_err(S::Error::custom)?
                .serialize(serializer),
            Json::Float(n) if n.is_finite() => serializer.serialize_f64(*n),
            Json::Float(_) | Json::NonFinite(_) => Err(S::Error::custom("non-finite JSON number")),
            Json::String(text) if !text.lone_surrogate => serializer.serialize_str(&text.text),
            Json::String(_) => Err(S::Error::custom("JSON string has an unpaired surrogate")),
            Json::Array(_) | Json::Object(_) if depth == 256 => {
                Err(S::Error::custom("JSON exceeds its serialization depth"))
            }
            Json::Array(values) => {
                let mut sequence = serializer.serialize_seq(Some(values.len()))?;
                for value in values.iter() {
                    sequence.serialize_element(&Serialized(value, depth + 1))?;
                }
                sequence.end()
            }
            Json::Object(fields) => {
                let mut map = serializer.serialize_map(Some(fields.len()))?;
                for (name, value) in fields.iter() {
                    if name.lone_surrogate {
                        return Err(S::Error::custom("JSON key has an unpaired surrogate"));
                    }
                    map.serialize_entry(&*name.text, &Serialized(value, depth + 1))?;
                }
                map.end()
            }
        }
    }
}

impl std::fmt::Display for Json {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&serde_json::to_string(self).map_err(|_| std::fmt::Error)?)
    }
}

/// Why a text is not one JSON text. Its one rendering, which every entry point that reads a
/// conversation's text reports (`scan_file`, the command line), gives the place as
/// `orjson.JSONDecodeError` does: `<message>: line L column C (char N)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    /// The byte offset where reading stopped.
    pub offset: usize,
    /// Its 1-based line.
    pub line: usize,
    /// Its 1-based column, in characters.
    pub column: usize,
    /// The number of characters before it.
    pub char: usize,
    /// What was wrong there.
    pub message: &'static str,
}

impl ParseError {
    /// The error `message` at byte `offset` of `text`.
    fn at(text: &str, offset: usize, message: &'static str) -> ParseError {
        // A place inside a character counts from that character's start.
        let mut cut = offset.min(text.len());
        while !text.is_char_boundary(cut) {
            cut -= 1;
        }
        let before = &text[..cut];
        let start = before.rfind('\n').map_or(0, |at| at + 1);
        ParseError {
            offset,
            line: before.matches('\n').count() + 1,
            column: before[start..].chars().count() + 1,
            char: before.chars().count(),
            message,
        }
    }
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: line {} column {} (char {})",
            self.message, self.line, self.column, self.char
        )
    }
}

impl std::error::Error for ParseError {}

/// The most digits Python's `int()` reads from a text (`sys.int_info.default_max_str_digits`),
/// which bounds every integer Python's `json` decodes.
pub const PYTHON_INT_DIGITS: usize = 4300;

const PAST_DIGIT_LIMIT: &str = "an integer of more digits than Python reads";

/// Python's `==` between two decoded JSON values: `true`, `1` and `1.0` are equal and an
/// integer is never rounded, infinities equal themselves and `NaN` nothing, a string equals
/// only a string, and an object is compared as the `dict` it decodes to, whose repeated key
/// holds its last value. A string or key with an unpaired surrogate equals nothing.
#[must_use]
pub fn py_equal(a: &Json, b: &Json) -> bool {
    use crate::foundation::numbers::Number;
    enum Frame<'a> {
        Array(std::slice::Iter<'a, Json>, std::slice::Iter<'a, Json>),
        Object(
            std::collections::hash_map::IntoIter<&'a str, &'a Json>,
            HashMap<&'a str, &'a Json>,
        ),
    }
    let number = |value: &Json| match value {
        Json::Bool(flag) => Some(Number::Int(Int::Small(i64::from(*flag)))),
        Json::Int(number) => Some(Number::Int(number.clone())),
        Json::Float(number) if number.is_finite() => Some(Number::Float(*number)),
        _ => None,
    };
    let mut stack: Vec<Frame<'_>> = Vec::new();
    let mut next = Some((a, b));
    loop {
        let Some((left, right)) = next else {
            let Some(frame) = stack.last_mut() else {
                return true;
            };
            match frame {
                Frame::Array(xs, ys) => {
                    if let (Some(x), Some(y)) = (xs.next(), ys.next()) {
                        next = Some((x, y));
                    } else {
                        stack.pop();
                    }
                }
                Frame::Object(xs, y) => {
                    if let Some((key, value)) = xs.next() {
                        let Some(other) = y.get(key) else {
                            return false;
                        };
                        next = Some((value, *other));
                    } else {
                        stack.pop();
                    }
                }
            }
            continue;
        };
        next = None;
        match (left, right) {
            (Json::Null, Json::Null) => {}
            (Json::NonFinite(x), Json::NonFinite(y)) if x == y && *x != NonFinite::Nan => {}
            (Json::String(x), Json::String(y))
                if !x.lone_surrogate && !y.lone_surrogate && x.text == y.text => {}
            (Json::Array(x), Json::Array(y)) if x.len() == y.len() => {
                if !x.is_empty() {
                    stack.push(Frame::Array(x.iter(), y.iter()));
                }
            }
            (Json::Object(x), Json::Object(y)) => {
                let (Some(x), Some(y)) = (dict(x), dict(y)) else {
                    return false;
                };
                if x.len() != y.len() {
                    return false;
                }
                if !x.is_empty() {
                    stack.push(Frame::Object(x.into_iter(), y));
                }
            }
            _ => match (number(left), number(right)) {
                (Some(x), Some(y)) if x.compare(&y).is_eq() => {}
                _ => return false,
            },
        }
    }
}

/// An object as the `dict` Python decodes it to, whose repeated key holds its last value;
/// None when a key holds an unpaired surrogate.
fn dict(fields: &[(JsonString, Json)]) -> Option<HashMap<&str, &Json>> {
    let mut dict = HashMap::with_capacity(fields.len());
    for (key, value) in fields {
        if key.lone_surrogate {
            return None;
        }
        dict.insert(&*key.text, value);
    }
    Some(dict)
}

/// A fault a parsed value holds (S-A-43's rows, in their order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Nested past the depth limit.
    Depth,
    /// `NaN`, `Infinity` or a number past the float range.
    NonFinite,
    /// An object that repeats a key.
    RepeatedKey,
    /// A string or key with an unpaired surrogate.
    LoneSurrogate,
    /// A host value JSON cannot hold.
    Unreadable,
}

impl Fault {
    /// The fault in words, for an `invalid_input` message.
    #[must_use]
    pub fn describe(self) -> &'static str {
        match self {
            Fault::Depth => "nest deeper than max_nesting_depth",
            Fault::NonFinite => "contain a non-finite number",
            Fault::RepeatedKey => "repeat a key",
            Fault::LoneSurrogate => "contain an unpaired surrogate",
            Fault::Unreadable => "contain an unsupported JSON value",
        }
    }
}

impl Json {
    /// The structural view of a host value whose independent validation view failed.
    pub(crate) fn projected(&self) -> &Self {
        match self {
            Self::Unreadable(fault) => fault.projected.as_ref().unwrap_or(self),
            _ => self,
        }
    }

    pub(crate) fn foreign_keys(&self) -> &[String] {
        match self {
            Self::Unreadable(fault) => &fault.foreign_keys,
            _ => &[],
        }
    }

    /// An object in the order its fields are supplied.
    #[must_use]
    pub fn object<K: Into<JsonString>>(fields: impl IntoIterator<Item = (K, Json)>) -> Self {
        Self::Object(fields.into_iter().map(|(k, v)| (k.into(), v)).collect())
    }

    /// The object's fields, in order.
    #[must_use]
    pub fn as_object(&self) -> Option<&[(JsonString, Json)]> {
        match self {
            Self::Object(fields) => Some(fields),
            _ => None,
        }
    }

    /// The elements of an array.
    #[must_use]
    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Self::Array(values) => Some(values),
            _ => None,
        }
    }

    /// A string without unpaired surrogates.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) if !value.lone_surrogate => Some(&value.text),
            _ => None,
        }
    }

    /// An integer in the signed 64-bit range.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(Int::Small(n)) => Some(*n),
            _ => None,
        }
    }

    /// A number converted to binary64 for callers that explicitly use float fields.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(n) => Some(n.to_f64()).filter(|n| n.is_finite()),
            Self::Float(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    /// Whether this is a null value.
    #[must_use]
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Reads one JSON text, with JSON whitespace around it. `non_finite_tokens` admits `NaN`,
    /// `Infinity` and `-Infinity` where a value may stand, as Python's `json` module and a
    /// tool call's arguments do; RFC 8259 text input does not (S-A-44).
    ///
    /// # Errors
    ///
    /// When `text` is not one JSON text.
    pub fn parse(text: &str, non_finite_tokens: bool) -> Result<Json, ParseError> {
        read(text, non_finite_tokens, &mut Tree).map_err(syntax_only)
    }

    /// Decode one complete S-E-14 candidate. Bound work on malformed nested
    /// prefixes before trying the next brace in the reasoning text.
    pub(crate) fn verdict_candidate(text: &str) -> Option<Json> {
        Parser {
            max_depth: 128,
            skip_error_position: true,
            ..Parser::new(text, true, Some(PYTHON_INT_DIGITS))
        }
        .document(&mut Tree)
        .ok()
    }

    /// Decodes JSON and records the byte ranges of its scalar values in written order.
    pub(crate) fn located_scalars(text: &str) -> Result<(Json, Vec<Range<usize>>), ParseError> {
        let mut parser = Parser {
            locations: Some(Vec::new()),
            ..Parser::new(text, true, None)
        };
        let value = parser.document(&mut Tree).map_err(syntax_only)?;
        Ok((value, parser.locations.expect("locations requested")))
    }

    /// The number of containers on the deepest path (S-A-39): 0 for a scalar.
    #[must_use]
    pub fn depth(&self) -> usize {
        let mut deepest = 0;
        let mut stack: Vec<(&Json, usize)> = vec![(self, 0)];
        while let Some((value, depth)) = stack.pop() {
            match value {
                Json::Array(items) => {
                    deepest = deepest.max(depth + 1);
                    stack.extend(items.iter().map(|item| (item, depth + 1)));
                }
                Json::Object(entries) => {
                    deepest = deepest.max(depth + 1);
                    stack.extend(entries.iter().map(|(_, item)| (item, depth + 1)));
                }
                _ => {}
            }
        }
        deepest
    }

    /// The first fault of the value in S-A-43's order, with `max_depth` as the depth limit.
    #[must_use]
    pub fn fault(&self, max_depth: usize) -> Option<Fault> {
        if self.depth() > max_depth {
            return Some(Fault::Depth);
        }
        let mut found = [false; 4];
        self.visit(&mut |value| match value {
            Json::Unreadable(_) => found[3] = true,
            Json::NonFinite(_) => found[0] = true,
            Json::Float(number) if !number.is_finite() => found[0] = true,
            Json::String(string) if string.lone_surrogate => found[2] = true,
            Json::Object(entries) => {
                if entries.iter().any(|(key, _)| key.lone_surrogate) {
                    found[2] = true;
                }
                if repeated_key(entries).is_some() {
                    found[1] = true;
                }
            }
            _ => {}
        });
        [
            Fault::NonFinite,
            Fault::RepeatedKey,
            Fault::LoneSurrogate,
            Fault::Unreadable,
        ]
        .into_iter()
        .zip(found)
        .find_map(|(fault, present)| present.then_some(fault))
    }

    /// The first key that an object in the value, at any depth, repeats ([`repeated_key`]).
    #[must_use]
    pub fn repeated_key(&self) -> Option<Arc<str>> {
        let mut found = None;
        self.visit(&mut |value| {
            if found.is_none()
                && let Json::Object(entries) = value
            {
                found = repeated_key(entries).cloned();
            }
        });
        found
    }

    /// Calls `visit` on the value and every value inside it.
    pub fn visit(&self, visit: &mut impl FnMut(&Json)) {
        enum Frame<'a> {
            Array(std::slice::Iter<'a, Json>),
            Object(std::slice::Iter<'a, (JsonString, Json)>),
        }
        let mut stack: Vec<Frame<'_>> = Vec::new();
        let mut next = Some(self);
        loop {
            let Some(value) = next else {
                let Some(frame) = stack.last_mut() else {
                    return;
                };
                match frame {
                    Frame::Array(items) => {
                        if let Some(item) = items.next() {
                            next = Some(item);
                        } else {
                            stack.pop();
                        }
                    }
                    Frame::Object(entries) => {
                        if let Some((_, item)) = entries.next() {
                            next = Some(item);
                        } else {
                            stack.pop();
                        }
                    }
                }
                continue;
            };
            next = None;
            visit(value);
            match value {
                Json::Array(items) if !items.is_empty() => stack.push(Frame::Array(items.iter())),
                Json::Object(entries) if !entries.is_empty() => {
                    stack.push(Frame::Object(entries.iter()));
                }
                _ => {}
            }
        }
    }

    /// Heap storage reachable from this detached JSON tree.
    pub(crate) fn retained_bytes(&self) -> u64 {
        use crate::foundation::{arc_bytes, vec_bytes};
        let mut total = 0;
        self.visit(&mut |value| match value {
            Json::Int(value) => total += value.heap_bytes() as u64,
            Json::String(text) => total += text.text.retained_bytes(),
            Json::Array(items) => total += arc_bytes(items.as_ref()),
            Json::Object(entries) => {
                total += arc_bytes(entries.as_ref());
                total += entries
                    .iter()
                    .map(|(name, _)| name.text.retained_bytes())
                    .sum::<u64>();
            }
            Json::Unreadable(value) => {
                total += arc_bytes(value.as_ref())
                    + value.kind.capacity() as u64
                    + vec_bytes(&value.foreign_keys)
                    + value
                        .foreign_keys
                        .iter()
                        .map(|key| key.capacity() as u64)
                        .sum::<u64>()
                    + value.projected.as_ref().map_or(0, Self::retained_bytes);
            }
            _ => {}
        });
        total
    }

    /// The UTF-8 bytes of the value's compact JSON text, as Python's
    /// `json.dumps(value, separators=(",", ":"), ensure_ascii=False)` writes it (S-A-37).
    #[must_use]
    pub fn compact_size(&self) -> u64 {
        self.compact_size_within(u64::MAX)
    }

    /// [`Json::compact_size`] measured up to `limit`: the size when it is at most `limit`,
    /// otherwise some size past it, found without reading the rest of the value (S-A-36).
    #[must_use]
    pub fn compact_size_within(&self, limit: u64) -> u64 {
        self.measure_compact_size(limit, string_size)
    }

    /// An upper bound on compact size, stopping if the running bound passes `limit`.
    /// Each input byte can contribute at most six bytes to its JSON string.
    pub(crate) fn compact_size_bound(&self, limit: u64) -> u64 {
        self.measure_compact_size(limit, string_size_bound)
    }

    /// Tighten the string bounds only until the caller's size check has enough evidence.
    pub(crate) fn tighten_compact_size_bound(&self, needed: &mut u64) -> u64 {
        self.measure_compact_size(u64::MAX, |text| {
            let mut bound = string_size_bound(text);
            for bytes in text.as_bytes().chunks(4096) {
                if *needed == 0 {
                    break;
                }
                // Escaping is counted per byte, so a chunk may end inside a code point.
                let exact = crate::foundation::json_size::string_size(bytes);
                let saved = 6 * bytes.len() as u64 + 2 - exact;
                bound -= saved;
                *needed = needed.saturating_sub(saved);
            }
            bound
        })
    }

    fn measure_compact_size(&self, limit: u64, mut text_size: impl FnMut(&str) -> u64) -> u64 {
        let mut size = 0u64;
        let mut stack = Vec::new();
        let mut next = Some(self);
        while let Some(value) = next {
            if size > limit {
                return size;
            }
            if matches!(value, Json::Unreadable(fault) if fault.reason == UnreadableReason::Size) {
                return limit.saturating_add(1);
            }
            if let Json::Unreadable(fault) = value
                && let Some(bytes) = fault.measured_size
            {
                size = size.saturating_add(bytes);
                next = stack.pop();
                continue;
            }
            let bytes = match value.projected() {
                Json::Null | Json::Bool(true) => 4,
                Json::Bool(false) => 5,
                Json::Int(Int::Small(int)) => crate::foundation::json_size::int_size(*int),
                Json::Int(int) => int.text().len() as u64,
                Json::Float(float) => float_text(*float).len() as u64,
                Json::NonFinite(NonFinite::Nan) => 3,
                Json::NonFinite(NonFinite::Infinity) => 8,
                Json::NonFinite(NonFinite::NegativeInfinity) => 9,
                Json::String(string) => text_size(&string.text),
                Json::Unreadable(fault) if fault.reason == UnreadableReason::Cycle => {
                    return limit.saturating_add(1);
                }
                Json::Unreadable(_) => 0,
                Json::Array(items) => {
                    stack.extend(items.iter());
                    2 + items.len().saturating_sub(1) as u64
                }
                Json::Object(entries) => {
                    stack.extend(entries.iter().map(|(_, item)| item));
                    let structure = 2 + entries.len().saturating_sub(1) as u64;
                    entries.iter().fold(structure, |sum, (key, _)| {
                        sum.saturating_add(text_size(&key.text)).saturating_add(1)
                    })
                }
            };
            size = size.saturating_add(bytes);
            next = stack.pop();
        }
        size
    }

    /// The entry `key` of an object, when it appears exactly once.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Json> {
        let Json::Object(entries) = self else {
            return None;
        };
        let mut found = entries.iter().filter(|(name, _)| &*name.text == key);
        let first = found.next()?;
        found.next().is_none().then_some(&first.1)
    }
}

/// The first key, in sent order, that `entries` repeats.
#[must_use]
pub fn repeated_key(entries: &[(JsonString, Json)]) -> Option<&Arc<str>> {
    match entries {
        [] | [_] => return None,
        [(first, _), (second, _)] => {
            return (first.text == second.text).then(|| second.text.as_arc());
        }
        _ => {}
    }
    let mut seen = std::collections::HashSet::with_capacity(entries.len());
    entries
        .iter()
        .map(|(key, _)| key.text.as_arc())
        .find(|key| !seen.insert(&***key))
}

/// A string's compact JSON size with its quotes (S-A-37).
fn string_size(text: &str) -> u64 {
    crate::foundation::json_size::string_size(text.as_bytes())
}

fn string_size_bound(text: &str) -> u64 {
    (text.len() as u64).saturating_mul(6).saturating_add(2)
}

/// A scanned string, with the original token available to readers that keep lone surrogates.
pub struct StringToken<'a> {
    /// Byte offset of the opening quote in the document.
    pub start: usize,
    /// The quoted token as written.
    pub raw: &'a str,
    /// The decoded text, with a replacement character for each unpaired surrogate.
    pub text: Cow<'a, str>,
    /// Whether decoding encountered an unpaired surrogate.
    pub lone_surrogate: bool,
}

impl From<StringToken<'_>> for JsonString {
    fn from(token: StringToken<'_>) -> Self {
        Self {
            text: token.text.into_owned().into(),
            lone_surrogate: token.lone_surrogate,
        }
    }
}

/// A JSON scalar, scanned but with its number conversion left to the output.
pub enum Scalar<'a> {
    /// `null`.
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// A quoted string.
    String(StringToken<'a>),
    /// A number with no decimal point or exponent.
    Integer(&'a str),
    /// A number with a decimal point or exponent.
    Float(&'a str),
    /// A non-finite token (when admitted by the reader).
    NonFinite(NonFinite),
}

/// Constructs a result as the JSON reader closes values, with the root container at depth one.
pub trait Output<'a> {
    /// A completed value.
    type Value;
    /// A scanned object key.
    type Key;
    /// An error converting a value.
    type Error;

    /// Converts a scalar, with the depth of its enclosing containers.
    ///
    /// # Errors
    ///
    /// Returns an error if the output cannot represent the scalar.
    fn scalar(&mut self, scalar: Scalar<'a>, depth: usize) -> Result<Self::Value, Self::Error>;

    /// Converts a key at the depth of its object.
    ///
    /// # Errors
    ///
    /// Returns an error if the output cannot represent the key.
    fn key(&mut self, key: StringToken<'a>, depth: usize) -> Result<Self::Key, Self::Error>;

    /// Closes an array at `depth`.
    ///
    /// # Errors
    ///
    /// Returns an error if the output cannot construct the array.
    fn array(&mut self, items: Vec<Self::Value>, depth: usize) -> Result<Self::Value, Self::Error>;

    /// Closes an object at `depth`, with its entries in input order.
    ///
    /// # Errors
    ///
    /// Returns an error if the output cannot construct the object.
    fn object(
        &mut self,
        entries: Vec<(Self::Key, Self::Value)>,
        depth: usize,
    ) -> Result<Self::Value, Self::Error>;
}

/// Why a read could not produce an output.
#[derive(Debug)]
pub enum ReadError<E> {
    /// The text is not JSON.
    Syntax(ParseError),
    /// The output could not convert a scanned value.
    Output(E),
}

impl<E> std::fmt::Display for ReadError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Syntax(_) => "Input is not valid JSON",
            Self::Output(_) => "Could not convert a JSON value",
        })
    }
}

impl<E: std::error::Error + 'static> std::error::Error for ReadError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Syntax(error) => Some(error),
            Self::Output(error) => Some(error),
        }
    }
}

impl<E> From<ParseError> for ReadError<E> {
    fn from(error: ParseError) -> Self {
        Self::Syntax(error)
    }
}

fn syntax_only(error: ReadError<Infallible>) -> ParseError {
    match error {
        ReadError::Syntax(error) => error,
        ReadError::Output(never) => match never {},
    }
}

/// Reads a JSON document through an output that constructs its own values.
///
/// # Errors
///
/// Returns a syntax error or an error from `output`.
pub fn read<'a, O: Output<'a>>(
    text: &'a str,
    non_finite_tokens: bool,
    output: &mut O,
) -> Result<O::Value, ReadError<O::Error>> {
    Parser::new(text, non_finite_tokens, None).document(output)
}

struct Tree;

impl<'a> Output<'a> for Tree {
    type Value = Json;
    type Key = JsonString;
    type Error = Infallible;

    fn scalar(&mut self, token: Scalar<'a>, _depth: usize) -> Result<Json, Infallible> {
        Ok(match token {
            Scalar::Null => Json::Null,
            Scalar::Bool(value) => Json::Bool(value),
            Scalar::String(value) => Json::String(value.into()),
            Scalar::Integer(text) => Json::Int(Int::parse(text).expect("JSON integer syntax")),
            Scalar::Float(text) => {
                let value: f64 = text
                    .parse()
                    .expect("JSON number syntax is Rust float syntax");
                if value.is_infinite() {
                    Json::NonFinite(if value.is_sign_negative() {
                        NonFinite::NegativeInfinity
                    } else {
                        NonFinite::Infinity
                    })
                } else {
                    Json::Float(value)
                }
            }
            Scalar::NonFinite(value) => Json::NonFinite(value),
        })
    }

    fn key(&mut self, key: StringToken<'a>, _depth: usize) -> Result<JsonString, Infallible> {
        Ok(key.into())
    }

    fn array(&mut self, items: Vec<Json>, _depth: usize) -> Result<Json, Infallible> {
        Ok(Json::Array(Arc::from(items)))
    }

    fn object(
        &mut self,
        entries: Vec<(JsonString, Json)>,
        _depth: usize,
    ) -> Result<Json, Infallible> {
        Ok(Json::Object(Arc::from(entries)))
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    text: &'a str,
    at: usize,
    non_finite_tokens: bool,
    locations: Option<Vec<Range<usize>>>,
    /// The most digits an integer may have, where the text is read as Python reads it.
    int_digits: Option<usize>,
    max_depth: usize,
    /// Skip computing line/column/char offsets on syntax errors when the caller discards them.
    skip_error_position: bool,
}

/// A container being read.
enum Open<K, V> {
    Array(Vec<V>),
    Object(Vec<(K, V)>, Option<K>),
}

impl<'a> Parser<'a> {
    fn new(text: &'a str, non_finite_tokens: bool, int_digits: Option<usize>) -> Self {
        Self {
            bytes: text.as_bytes(),
            text,
            at: 0,
            non_finite_tokens,
            locations: None,
            int_digits,
            max_depth: usize::MAX,
            skip_error_position: false,
        }
    }

    fn error<T>(&self, message: &'static str) -> Result<T, ParseError> {
        Err(self.failure(message))
    }

    fn failure(&self, message: &'static str) -> ParseError {
        if self.skip_error_position {
            ParseError {
                offset: self.at,
                line: 0,
                column: 0,
                char: 0,
                message,
            }
        } else {
            ParseError::at(self.text, self.at, message)
        }
    }

    fn whitespace(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.bytes.get(self.at) {
            self.at += 1;
        }
    }

    fn document<O: Output<'a>>(&mut self, output: &mut O) -> Result<O::Value, ReadError<O::Error>> {
        let value = self.value(output)?;
        self.whitespace();
        if self.at != self.bytes.len() {
            return Err(self.failure("text after the value").into());
        }
        Ok(value)
    }

    /// Opens a JSON object at `self.at`, reusing a recorded outcome for a nested `{` when
    /// available. Returns `Some(value)` when the object closes immediately and `None` after
    /// pushing an open frame onto `stack`.
    fn open_object<O: Output<'a>>(
        &mut self,
        output: &mut O,
        stack: &mut Vec<Open<O::Key, O::Value>>,
    ) -> Result<Option<O::Value>, ReadError<O::Error>> {
        let depth = stack.len() + 1;
        self.at += 1;
        self.whitespace();
        if self.bytes.get(self.at) == Some(&b'}') {
            self.at += 1;
            output
                .object(Vec::new(), depth)
                .map(Some)
                .map_err(ReadError::Output)
        } else {
            let key = output.key(self.key()?, depth).map_err(ReadError::Output)?;
            stack.push(Open::Object(Vec::new(), Some(key)));
            Ok(None)
        }
    }

    /// Reads one value, iteratively.
    fn value<O: Output<'a>>(&mut self, output: &mut O) -> Result<O::Value, ReadError<O::Error>> {
        let mut stack: Vec<Open<O::Key, O::Value>> = Vec::new();
        loop {
            self.whitespace();
            // Read a value, or open a container.
            let mut value = match self.bytes.get(self.at) {
                Some(b'[' | b'{') if stack.len() >= self.max_depth => {
                    return Err(self.failure("too many nested containers").into());
                }
                Some(b'[') => {
                    self.at += 1;
                    self.whitespace();
                    if self.bytes.get(self.at) == Some(&b']') {
                        self.at += 1;
                        output
                            .array(Vec::new(), stack.len() + 1)
                            .map_err(ReadError::Output)?
                    } else {
                        stack.push(Open::Array(Vec::new()));
                        continue;
                    }
                }
                Some(b'{') => match self.open_object(output, &mut stack)? {
                    Some(object) => object,
                    None => continue,
                },
                _ => {
                    let start = self.at;
                    let value = self.scalar()?;
                    if let Some(locations) = &mut self.locations {
                        locations.push(start..self.at);
                    }
                    output
                        .scalar(value, stack.len())
                        .map_err(ReadError::Output)?
                }
            };
            // Close every container the value completes.
            loop {
                let depth = stack.len();
                let Some(open) = stack.last_mut() else {
                    return Ok(value);
                };
                self.whitespace();
                let next = self.bytes.get(self.at).copied();
                self.at += 1;
                match open {
                    Open::Array(items) => {
                        items.push(value);
                        match next {
                            Some(b',') => break,
                            Some(b']') => {
                                let Some(Open::Array(items)) = stack.pop() else {
                                    unreachable!("the top is an array")
                                };
                                value = output.array(items, depth).map_err(ReadError::Output)?;
                            }
                            _ => {
                                self.at -= 1;
                                return Err(self.failure("expected , or ]").into());
                            }
                        }
                    }
                    Open::Object(entries, key) => {
                        entries.push((key.take().expect("a value follows its key"), value));
                        match next {
                            Some(b',') => {
                                self.whitespace();
                                let key =
                                    output.key(self.key()?, depth).map_err(ReadError::Output)?;
                                let Some(Open::Object(_, slot)) = stack.last_mut() else {
                                    unreachable!("the top is an object")
                                };
                                *slot = Some(key);
                                break;
                            }
                            Some(b'}') => {
                                let Some(Open::Object(entries, _)) = stack.pop() else {
                                    unreachable!("the top is an object")
                                };
                                value = output.object(entries, depth).map_err(ReadError::Output)?;
                            }
                            _ => {
                                self.at -= 1;
                                return Err(self.failure("expected , or }").into());
                            }
                        }
                    }
                }
            }
        }
    }

    fn key(&mut self) -> Result<StringToken<'a>, ParseError> {
        if self.bytes.get(self.at) != Some(&b'"') {
            return self.error("expected a key");
        }
        let key = self.string()?;
        self.whitespace();
        if self.bytes.get(self.at) != Some(&b':') {
            return self.error("expected :");
        }
        self.at += 1;
        Ok(key)
    }

    fn literal(&mut self, word: &str) -> bool {
        if self.bytes[self.at..].starts_with(word.as_bytes()) {
            self.at += word.len();
            true
        } else {
            false
        }
    }

    fn scalar(&mut self) -> Result<Scalar<'a>, ParseError> {
        match self.bytes.get(self.at) {
            Some(b'"') => Ok(Scalar::String(self.string()?)),
            Some(b't') if self.literal("true") => Ok(Scalar::Bool(true)),
            Some(b'f') if self.literal("false") => Ok(Scalar::Bool(false)),
            Some(b'n') if self.literal("null") => Ok(Scalar::Null),
            Some(b'N') if self.non_finite_tokens && self.literal("NaN") => {
                Ok(Scalar::NonFinite(NonFinite::Nan))
            }
            Some(b'I') if self.non_finite_tokens && self.literal("Infinity") => {
                Ok(Scalar::NonFinite(NonFinite::Infinity))
            }
            Some(b'-')
                if self.non_finite_tokens && self.bytes[self.at..].starts_with(b"-Infinity") =>
            {
                self.at += "-Infinity".len();
                Ok(Scalar::NonFinite(NonFinite::NegativeInfinity))
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(_) => self.error("expected a value"),
            None => self.error("unexpected end"),
        }
    }

    fn digits(&mut self) -> usize {
        let start = self.at;
        while self.bytes.get(self.at).is_some_and(u8::is_ascii_digit) {
            self.at += 1;
        }
        self.at - start
    }

    fn number(&mut self) -> Result<Scalar<'a>, ParseError> {
        let start = self.at;
        if self.bytes[self.at] == b'-' {
            self.at += 1;
        }
        let int_start = self.at;
        let int_digits = self.digits();
        if int_digits == 0 || (int_digits > 1 && self.bytes[int_start] == b'0') {
            return self.error("a malformed number");
        }
        let mut integral = true;
        if self.bytes.get(self.at) == Some(&b'.') {
            self.at += 1;
            if self.digits() == 0 {
                return self.error("a malformed number");
            }
            integral = false;
        }
        if let Some(b'e' | b'E') = self.bytes.get(self.at) {
            self.at += 1;
            if let Some(b'+' | b'-') = self.bytes.get(self.at) {
                self.at += 1;
            }
            if self.digits() == 0 {
                return self.error("a malformed number");
            }
            integral = false;
        }
        let text = &self.text[start..self.at];
        Ok(if integral {
            if self.int_digits.is_some_and(|limit| int_digits > limit) {
                return self.error(PAST_DIGIT_LIMIT);
            }
            Scalar::Integer(text)
        } else {
            Scalar::Float(text)
        })
    }

    fn hex4(&mut self) -> Result<u32, ParseError> {
        let Some(digits) = self.text.get(self.at..self.at + 4) else {
            return self.error("a truncated \\u escape");
        };
        let Ok(unit) = u32::from_str_radix(digits, 16) else {
            return self.error("a malformed \\u escape");
        };
        if !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return self.error("a malformed \\u escape");
        }
        self.at += 4;
        Ok(unit)
    }

    fn string(&mut self) -> Result<StringToken<'a>, ParseError> {
        let start = self.at;
        self.at += 1;
        let mut text = String::new();
        let mut lone_surrogate = false;
        loop {
            let run_start = self.at;
            while let Some(&byte) = self.bytes.get(self.at) {
                if byte == b'"' || byte == b'\\' || byte < 0x20 {
                    break;
                }
                self.at += 1;
            }
            let run = &self.text[run_start..self.at];
            match self.bytes.get(self.at) {
                Some(b'"') => {
                    self.at += 1;
                    let text = if run_start == start + 1 {
                        Cow::Borrowed(run)
                    } else {
                        text.push_str(run);
                        Cow::Owned(text)
                    };
                    return Ok(StringToken {
                        start,
                        raw: &self.text[start..self.at],
                        text,
                        lone_surrogate,
                    });
                }
                Some(b'\\') => {
                    text.push_str(run);
                    self.at += 1;
                    let escape = self.bytes.get(self.at).copied();
                    self.at += 1;
                    let character = match escape {
                        Some(b'"') => '"',
                        Some(b'\\') => '\\',
                        Some(b'/') => '/',
                        Some(b'b') => '\u{8}',
                        Some(b'f') => '\u{c}',
                        Some(b'n') => '\n',
                        Some(b'r') => '\r',
                        Some(b't') => '\t',
                        Some(b'u') => {
                            let unit = self.hex4()?;
                            if (0xd800..0xdc00).contains(&unit)
                                && self.bytes[self.at..].starts_with(b"\\u")
                            {
                                let save = self.at;
                                self.at += 2;
                                let low = self.hex4()?;
                                if (0xdc00..0xe000).contains(&low) {
                                    let code = 0x10000 + ((unit - 0xd800) << 10) + (low - 0xdc00);
                                    char::from_u32(code).expect("a surrogate pair is a scalar")
                                } else {
                                    self.at = save;
                                    lone_surrogate = true;
                                    '\u{fffd}'
                                }
                            } else if let Some(character) = char::from_u32(unit) {
                                character
                            } else {
                                lone_surrogate = true;
                                '\u{fffd}'
                            }
                        }
                        _ => {
                            self.at -= 1;
                            return self.error("a malformed escape");
                        }
                    };
                    text.push(character);
                }
                Some(_) => return self.error("a raw control character in a string"),
                None => return self.error("an unterminated string"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_what_a_generic_decoder_drops() {
        let value = Json::parse(r#"{"x": 1, "x": 2}"#, false).unwrap();
        assert_eq!(value.fault(100), Some(Fault::RepeatedKey));
        assert!(value.get("x").is_none());
        let value = Json::parse(r#"{"x": 123456789012345678901234567890}"#, false).unwrap();
        assert!(
            matches!(value.get("x"), Some(Json::Int(int)) if int.text() == "123456789012345678901234567890")
        );
        assert!(matches!(
            Json::parse("1e400", false).unwrap(),
            Json::NonFinite(NonFinite::Infinity)
        ));
        assert!(Json::parse("NaN", false).is_err());
        assert!(matches!(
            Json::parse(" NaN ", true).unwrap(),
            Json::NonFinite(NonFinite::Nan)
        ));
        let value = Json::parse(r#""a\ud800""#, false).unwrap();
        assert!(matches!(&value, Json::String(s) if s.lone_surrogate));
        let value = Json::parse(r#""😀""#, false).unwrap();
        assert!(matches!(&value, Json::String(s) if &*s.text == "😀" && !s.lone_surrogate));
        assert!(Json::parse("\u{feff}{}", false).is_err());
        assert!(Json::parse("{\"x\": \"a\nb\"}", false).is_err());
        assert!(Json::parse("[1, 2", false).is_err());
        assert!(Json::parse("{\"x\": 1} x", false).is_err());
        assert!(Json::parse("01", false).is_err());
    }

    #[test]
    fn depth_and_size() {
        let deep = "[".repeat(200_000) + &"]".repeat(200_000);
        assert_eq!(Json::parse(&deep, false).unwrap().depth(), 200_000);
        let text = "{\"messages\":[{\"role\":\"user\",\"content\":\"a\\n\u{e9}\\u0001\\\"\u{1f600}\u{2028}\u{7f}\"}]}";
        assert_eq!(Json::parse(text, false).unwrap().compact_size(), 64);
        assert_eq!(
            Json::parse("[1e2, true]", false).unwrap().compact_size(),
            12
        );
    }

    #[test]
    fn a_strings_size_is_its_escaped_texts_length() {
        // Every ASCII character and a few multi-byte ones, against a JSON writer's escapes.
        let text: String = (0u8..0x80)
            .map(char::from)
            .chain(['\u{e9}', '\u{2028}', '\u{1f600}'])
            .collect();
        let written = serde_json::to_string(&text).unwrap();
        assert_eq!(string_size(&text), written.len() as u64);
    }
}
