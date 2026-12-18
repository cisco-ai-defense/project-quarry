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

//! Python's `json` module over minijinja values: `json.loads` (the reader `_template_message`
//! parses tool call arguments with) and `json.dumps` (Quarry's `tojson` filter and the builders).

use super::pyfloat;
use minijinja::Error;
use minijinja::ErrorKind;
use minijinja::value::Object;
use minijinja::value::ObjectRepr;
use minijinja::value::Value;
use minijinja::value::ValueKind;
use std::borrow::Cow;
use std::fmt;
use std::fmt::Write as _;
use std::sync::Arc;

use crate::foundation::fault::Fault;
use crate::foundation::numbers::Int;
use crate::services::json::Json;

/// `value` as a template value, keys in order.
pub(crate) fn json_template(value: &Json) -> Result<Value, Fault> {
    Ok(match value {
        Json::Null => Value::from(()),
        Json::Bool(value) => Value::from(*value),
        Json::Int(Int::Small(n)) => Value::from(*n),
        Json::Int(n) => int_value(&n.text()),
        Json::Float(x) => Value::from(*x),
        Json::NonFinite(_) => {
            return Err(Fault::invalid_input("a JSON number that is not finite"));
        }
        Json::Unreadable(fault) => {
            return Err(Fault::invalid_input(format!(
                "unsupported JSON value {}",
                fault.kind
            )));
        }
        Json::String(text) => Value::from(text.text.as_arc()),
        Json::Array(items) => Value::from(
            items
                .iter()
                .map(json_template)
                .collect::<Result<Vec<_>, _>>()?,
        ),
        Json::Object(entries) => Value::from_pairs(
            entries
                .iter()
                .map(|(key, item)| Ok((Value::from(&*key.text), json_template(item)?)))
                .collect::<Result<Vec<_>, Fault>>()?,
        ),
    })
}

/// An integer beyond 128 bits, which Python keeps exactly: its decimal digits. It prints and
/// serializes as those digits; it is not a number to minijinja's tests or arithmetic.
#[derive(Debug)]
pub struct BigInt(pub String);

impl Object for BigInt {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Plain
    }
    fn render(self: &Arc<Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The digits of an integer past 128 bits, which the reader keeps as a `BigInt` object.
#[must_use]
pub fn big_int_digits(value: &Value) -> Option<String> {
    value.downcast_object_ref::<BigInt>().map(|b| b.0.clone())
}

pub(super) fn int_value(text: &str) -> Value {
    // Python's json.loads keeps "-0" an int 0.
    if let Ok(i) = text.parse::<i64>() {
        Value::from(i)
    } else if let Ok(u) = text.parse::<u64>() {
        Value::from(u)
    } else if let Ok(i) = text.parse::<i128>() {
        Value::from(i)
    } else if let Ok(u) = text.parse::<u128>() {
        Value::from(u)
    } else {
        let digits = text.strip_prefix('-').map_or_else(
            || text.trim_start_matches('0').to_string(),
            |d| format!("-{}", d.trim_start_matches('0')),
        );
        Value::from_object(BigInt(digits))
    }
}

/// The error `loads` gives for a lone surrogate escape, which Python decodes and Rust text
/// cannot hold (S-E-65).
pub const LONE_SURROGATE: &str = "lone surrogate escape";

/// `loads(&value.to_string())` of a JSON value, without writing and reading its text: its
/// numbers as their text reads them (an integer as an integer, any other as a float) and its
/// objects' keys in their order.
#[must_use]
pub fn from_json(value: &serde_json::Value) -> Value {
    match value {
        serde_json::Value::Null => Value::from(()),
        serde_json::Value::Bool(flag) => Value::from(*flag),
        serde_json::Value::Number(number) => number.as_i64().map_or_else(
            || {
                number.as_u64().map_or_else(
                    || Value::from(number.as_f64().unwrap_or(f64::NAN)),
                    Value::from,
                )
            },
            Value::from,
        ),
        serde_json::Value::String(text) => Value::from(text.as_str()),
        serde_json::Value::Array(items) => {
            Value::from(items.iter().map(from_json).collect::<Vec<_>>())
        }
        serde_json::Value::Object(pairs) => Value::from_pairs(
            pairs
                .iter()
                .map(|(key, value)| (key.clone(), from_json(value)))
                .collect::<Vec<_>>(),
        ),
    }
}

/// `json.loads(text)` as Python reads it: NaN, Infinity and -Infinity are numbers, an integer
/// stays an integer of any size, a later duplicate key replaces the value in the first key's
/// place, control characters in strings are refused. Differs from Python only where Rust
/// cannot hold the result: a lone surrogate escape is an error here.
///
/// # Errors
///
/// The text is not JSON as Python reads it, or holds a lone surrogate escape
/// ([`LONE_SURROGATE`]).
pub fn loads(text: &str) -> Result<Value, String> {
    let mut p = Parser {
        s: text.as_bytes(),
        text,
        i: 0,
    };
    p.ws();
    let v = p.value(0)?;
    p.ws();
    if p.i != p.s.len() {
        return Err(format!("Extra data at {}", p.i));
    }
    Ok(v)
}

struct Parser<'a> {
    s: &'a [u8],
    text: &'a str,
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn eat(&mut self, lit: &str) -> bool {
        if self.text[self.i..].starts_with(lit) {
            self.i += lit.len();
            true
        } else {
            false
        }
    }
    fn value(&mut self, depth: usize) -> Result<Value, String> {
        if depth > 1000 {
            return Err("too deep".into());
        }
        let Some(&c) = self.s.get(self.i) else {
            return Err("Expecting value".into());
        };
        match c {
            b'{' => {
                self.i += 1;
                let mut pairs: Vec<(String, Value)> = Vec::new();
                // A repeated key keeps its first place and takes the last value, as a dict.
                let mut places: std::collections::HashMap<String, usize> =
                    std::collections::HashMap::new();
                self.ws();
                if self.eat("}") {
                    return Ok(Value::from_pairs(pairs));
                }
                loop {
                    self.ws();
                    if self.s.get(self.i) != Some(&b'"') {
                        return Err("Expecting property name".into());
                    }
                    let key = self.string()?;
                    self.ws();
                    if !self.eat(":") {
                        return Err("Expecting ':'".into());
                    }
                    self.ws();
                    let v = self.value(depth + 1)?;
                    if let Some(&at) = places.get(&key) {
                        pairs[at].1 = v;
                    } else {
                        places.insert(key.clone(), pairs.len());
                        pairs.push((key, v));
                    }
                    self.ws();
                    if self.eat(",") {
                        continue;
                    }
                    if self.eat("}") {
                        return Ok(Value::from_pairs(pairs));
                    }
                    return Err("Expecting ',' delimiter".into());
                }
            }
            b'[' => {
                self.i += 1;
                let mut items = Vec::new();
                self.ws();
                if self.eat("]") {
                    return Ok(Value::from(items));
                }
                loop {
                    self.ws();
                    items.push(self.value(depth + 1)?);
                    self.ws();
                    if self.eat(",") {
                        continue;
                    }
                    if self.eat("]") {
                        return Ok(Value::from(items));
                    }
                    return Err("Expecting ',' delimiter".into());
                }
            }
            b'"' => Ok(Value::from(self.string()?)),
            _ => {
                for (lit, v) in [
                    ("null", Value::from(())),
                    ("true", Value::from(true)),
                    ("false", Value::from(false)),
                    ("NaN", Value::from(f64::NAN)),
                    ("Infinity", Value::from(f64::INFINITY)),
                    ("-Infinity", Value::from(f64::NEG_INFINITY)),
                ] {
                    if self.eat(lit) {
                        return Ok(v);
                    }
                }
                self.number()
            }
        }
    }
    fn number(&mut self) -> Result<Value, String> {
        // -?(0|[1-9]\d*)(\.\d+)?([eE][-+]?\d+)?
        let start = self.i;
        let s = self.s;
        let mut i = self.i;
        if s.get(i) == Some(&b'-') {
            i += 1;
        }
        match s.get(i) {
            Some(b'0') => i += 1,
            Some(b'1'..=b'9') => {
                while matches!(s.get(i), Some(b'0'..=b'9')) {
                    i += 1;
                }
            }
            _ => return Err("Expecting value".into()),
        }
        let mut float = false;
        if s.get(i) == Some(&b'.') && matches!(s.get(i + 1), Some(b'0'..=b'9')) {
            float = true;
            i += 1;
            while matches!(s.get(i), Some(b'0'..=b'9')) {
                i += 1;
            }
        }
        if matches!(s.get(i), Some(b'e' | b'E')) {
            let mut j = i + 1;
            if matches!(s.get(j), Some(b'+' | b'-')) {
                j += 1;
            }
            if matches!(s.get(j), Some(b'0'..=b'9')) {
                float = true;
                while matches!(s.get(j), Some(b'0'..=b'9')) {
                    j += 1;
                }
                i = j;
            }
        }
        self.i = i;
        let text = &self.text[start..i];
        if float {
            text.parse::<f64>()
                .map(Value::from)
                .map_err(|e| e.to_string())
        } else {
            Ok(int_value(text))
        }
    }
    fn hex4(&mut self) -> Result<u32, String> {
        let h = self
            .text
            .get(self.i..self.i + 4)
            .ok_or("Invalid \\uXXXX escape")?;
        if !h.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("Invalid \\uXXXX escape".into());
        }
        self.i += 4;
        Ok(u32::from_str_radix(h, 16).expect("hex"))
    }
    fn string(&mut self) -> Result<String, String> {
        self.i += 1;
        let mut out = String::new();
        loop {
            let rest = &self.text[self.i..];
            let Some(c) = rest.chars().next() else {
                return Err("Unterminated string".into());
            };
            self.i += c.len_utf8();
            match c {
                '"' => return Ok(out),
                '\\' => {
                    let Some(&e) = self.s.get(self.i) else {
                        return Err("Unterminated string".into());
                    };
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let mut cp = self.hex4()?;
                            if (0xD800..0xDC00).contains(&cp)
                                && self.text[self.i..].starts_with("\\u")
                            {
                                let save = self.i;
                                self.i += 2;
                                let low = self.hex4()?;
                                if (0xDC00..0xE000).contains(&low) {
                                    cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                                } else {
                                    self.i = save;
                                }
                            }
                            match char::from_u32(cp) {
                                Some(ch) => out.push(ch),
                                None => return Err(LONE_SURROGATE.into()),
                            }
                        }
                        _ => return Err("Invalid \\escape".into()),
                    }
                }
                c if (c as u32) < 0x20 => return Err("Invalid control character".into()),
                c => out.push(c),
            }
        }
    }
}

/// `json.dumps` options.
pub struct Dumps<'a> {
    /// Escape non-ASCII as `\uXXXX`.
    pub ensure_ascii: bool,
    /// The indent text per level; `None` writes on one line.
    pub indent: Option<String>,
    /// Between items.
    pub item_sep: &'a str,
    /// Between a key and its value.
    pub key_sep: &'a str,
    /// Sort mapping keys.
    pub sort_keys: bool,
    /// orjson's spellings: floats as orjson writes them, NaN and the infinities as `null`, and
    /// an integer outside its 64-bit range refused (S-E-33).
    pub orjson: bool,
}

impl Dumps<'_> {
    /// `json.dumps(value)` with Python's defaults and `ensure_ascii` as given.
    #[must_use]
    pub fn python(ensure_ascii: bool) -> Dumps<'static> {
        Dumps {
            ensure_ascii,
            indent: None,
            item_sep: ", ",
            key_sep: ": ",
            sort_keys: false,
            orjson: false,
        }
    }
    /// `json.dumps(v)` with these options.
    ///
    /// # Errors
    ///
    /// The value holds what JSON cannot write (Python's `TypeError`), or, with `orjson`, an
    /// integer outside its 64-bit range.
    pub fn dumps(&self, v: &Value) -> Result<String, Error> {
        let mut out = String::new();
        self.write(v, 0, &mut out, None)?;
        Ok(out)
    }

    /// `json.dumps(v)`, calling `observe` with each string value's path (the keys and list
    /// indexes from the root) and the byte range of its literal's text, inside the quotes.
    ///
    /// # Errors
    ///
    /// As [`Dumps::dumps`].
    pub fn dumps_observed(
        &self,
        v: &Value,
        observe: &mut dyn FnMut(&[Value], usize, usize),
    ) -> Result<String, Error> {
        let mut out = String::new();
        let mut path = Vec::new();
        self.write(v, 0, &mut out, Some((&mut path, observe)))?;
        Ok(out)
    }

    fn write(
        &self,
        v: &Value,
        level: usize,
        out: &mut String,
        mut observer: Observer<'_, '_>,
    ) -> Result<(), Error> {
        match v.kind() {
            ValueKind::None => out.push_str("null"),
            ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
            ValueKind::Number if self.orjson => out.push_str(&orjson_number(v)?),
            ValueKind::Number => out.push_str(&number(v)),
            ValueKind::String => {
                let start = out.len() + 1;
                write_str(v.as_str().unwrap_or_default(), self.ensure_ascii, out);
                if let Some((path, observe)) = observer {
                    observe(path, start, out.len() - 1);
                }
            }
            // A list concatenation is a lazy iterable in minijinja and a list in jinja2; a
            // range is a range in both, which `json.dumps` refuses.
            ValueKind::Iterable if v.downcast_object_ref::<super::pyjinja::PyRange>().is_some() => {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "TypeError: Object of type range is not JSON serializable",
                ));
            }
            ValueKind::Seq | ValueKind::Map | ValueKind::Iterable => {
                let is_map = v.kind() == ValueKind::Map;
                let mut items: Vec<Value> = v.try_iter()?.collect();
                if is_map && self.sort_keys {
                    sort_keys(&mut items)?;
                }
                let (open, close) = if is_map { ('{', '}') } else { ('[', ']') };
                out.push(open);
                if items.is_empty() {
                    out.push(close);
                    return Ok(());
                }
                for (n, item) in items.iter().enumerate() {
                    if n > 0 {
                        out.push_str(self.item_sep);
                    }
                    if let Some(indent) = &self.indent {
                        out.push('\n');
                        out.push_str(&indent.repeat(level + 1));
                    }
                    if is_map {
                        let key = match item.kind() {
                            ValueKind::String => Cow::Borrowed(item.as_str().unwrap_or_default()),
                            ValueKind::Number => Cow::Owned(number(item)),
                            ValueKind::Bool => {
                                Cow::Borrowed(if item.is_true() { "true" } else { "false" })
                            }
                            ValueKind::None => Cow::Borrowed("null"),
                            _ => {
                                return Err(Error::new(
                                    ErrorKind::InvalidOperation,
                                    format!(
                                        "TypeError: keys must be str, int, float, bool or None, not {}",
                                        item.kind()
                                    ),
                                ));
                            }
                        };
                        write_str(&key, self.ensure_ascii, out);
                        out.push_str(self.key_sep);
                        let value = v.get_item(item)?;
                        self.write_child(&value, item, level, out, &mut observer)?;
                    } else {
                        self.write_child(item, &Value::from(n), level, out, &mut observer)?;
                    }
                }
                if let Some(indent) = &self.indent {
                    out.push('\n');
                    out.push_str(&indent.repeat(level));
                }
                out.push(close);
            }
            _ => {
                if let Some(d) = big_int_digits(v) {
                    if self.orjson {
                        return Err(Error::new(
                            ErrorKind::InvalidOperation,
                            "invalid_input: Integer exceeds 64-bit range",
                        ));
                    }
                    out.push_str(&d);
                } else {
                    return Err(Error::new(
                        ErrorKind::InvalidOperation,
                        format!(
                            "TypeError: Object of type {} is not JSON serializable",
                            v.kind()
                        ),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Mapping keys in the order Python's `sorted()` gives them: texts by code point, numbers and
/// booleans by value (`True == 1`). One key needs no comparison; keys of both kinds, or of
/// another kind, cannot be compared (`TypeError`).
fn sort_keys(keys: &mut [Value]) -> Result<(), Error> {
    if keys.len() < 2 {
        return Ok(());
    }
    if keys.iter().all(|key| key.kind() == ValueKind::String) {
        keys.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
        return Ok(());
    }
    let numbers: Option<Vec<Number>> = keys.iter().map(Number::of).collect();
    let Some(numbers) = numbers else {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "TypeError: '<' not supported between key types",
        ));
    };
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|&a, &b| numbers[a].compare(&numbers[b]));
    let sorted: Vec<Value> = order.into_iter().map(|at| keys[at].clone()).collect();
    keys.clone_from_slice(&sorted);
    Ok(())
}

/// A key's number as Python compares it: an integer exactly, a float as itself.
enum Number {
    Int(i128),
    Float(f64),
}

impl Number {
    fn of(key: &Value) -> Option<Number> {
        match key.kind() {
            ValueKind::Bool => Some(Number::Int(i128::from(key.is_true()))),
            ValueKind::Number if key.is_integer() => {
                i128::try_from(key.clone()).ok().map(Number::Int)
            }
            ValueKind::Number => f64::try_from(key.clone()).ok().map(Number::Float),
            _ => None,
        }
    }

    /// A total preorder matching Python's `<` on finite and infinite numbers, placing `NaN`
    /// last and equal to itself so `slice::sort_by` has a total order (Python's `list.sort`
    /// does not place `NaN` last because `<` with `NaN` is always false).
    fn compare(&self, other: &Number) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        match (self, other) {
            (Number::Int(a), Number::Int(b)) => a.cmp(b),
            (Number::Float(a), Number::Float(b)) => match (a.is_nan(), b.is_nan()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => a.partial_cmp(b).expect("non-NaN floats are ordered"),
            },
            (Number::Int(a), Number::Float(b)) => int_float(*a, *b),
            (Number::Float(a), Number::Int(b)) => int_float(*b, *a).reverse(),
        }
    }
}

/// The exact order of an integer and a float (`NaN` sorts after every integer).
fn int_float(int: i128, float: f64) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    if float.is_nan() {
        return Ordering::Less;
    }
    if float >= 2f64.powi(127) {
        return Ordering::Less;
    }
    if float < -(2f64.powi(127)) {
        return Ordering::Greater;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the float is within i128's range"
    )]
    let whole = float.floor() as i128;
    match int.cmp(&whole) {
        Ordering::Equal if float > float.floor() => Ordering::Less,
        order => order,
    }
}

/// A string observer of [`Dumps::dumps_observed`]: the path written so far, and the callback.
type Observer<'p, 'f> = Option<(
    &'p mut Vec<Value>,
    &'p mut (dyn FnMut(&[Value], usize, usize) + 'f),
)>;

impl Dumps<'_> {
    /// An item of a list or mapping at `step` of the path.
    fn write_child(
        &self,
        v: &Value,
        step: &Value,
        level: usize,
        out: &mut String,
        observer: &mut Observer<'_, '_>,
    ) -> Result<(), Error> {
        match observer {
            None => self.write(v, level + 1, out, None),
            Some((path, observe)) => {
                path.push(step.clone());
                let written = self.write(v, level + 1, out, Some((&mut **path, &mut **observe)));
                path.pop();
                written
            }
        }
    }
}

/// A number as Python writes it in JSON: an int's digits, a float by `pyfloat::json`.
fn number(v: &Value) -> String {
    if v.is_integer() {
        v.to_string()
    } else {
        pyfloat::json(f64::try_from(v.clone()).unwrap_or(f64::NAN))
    }
}

/// A JSON string literal as `json.dumps` writes it. Runs of characters written as they are
/// are copied whole.
pub fn write_str(s: &str, ensure_ascii: bool, out: &mut String) {
    out.reserve(s.len() + 2);
    out.push('"');
    write_str_body(s, ensure_ascii, out);
    out.push('"');
}

/// Write the escaped contents of a JSON string without its enclosing quotes.
pub(crate) fn write_str_body(s: &str, ensure_ascii: bool, out: &mut String) {
    let bytes = s.as_bytes();
    let mut at = 0;
    while at < bytes.len() {
        let run = plain_prefix(&bytes[at..], ensure_ascii);
        // A run ends before an ASCII byte or at the first byte of a code point.
        out.push_str(&s[at..at + run]);
        at += run;
        let Some(&byte) = bytes.get(at) else {
            break;
        };
        match byte {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x08 => out.push_str("\\b"),
            0x0c => out.push_str("\\f"),
            0x00..=0x1f => {
                let _ = write!(out, "\\u00{byte:02x}");
            }
            _ => {
                // Past `~` with `ensure_ascii`: each UTF-16 unit as `\uXXXX`.
                let c = s[at..]
                    .chars()
                    .next()
                    .expect("a code point follows the run");
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
                at += c.len_utf8();
                continue;
            }
        }
        at += 1;
    }
}

fn plain_prefix(bytes: &[u8], ensure_ascii: bool) -> usize {
    let scalar = |bytes: &[u8]| {
        bytes
            .iter()
            .position(|&b| b < 0x20 || b == b'"' || b == b'\\' || (ensure_ascii && b > 0x7e))
            .unwrap_or(bytes.len())
    };
    if ensure_ascii {
        return scalar(bytes);
    }
    let (words, tail) = bytes.as_chunks::<8>();
    for (index, bytes) in words.iter().enumerate() {
        let word = u64::from_le_bytes(*bytes);
        let escapes = zero_bytes(word & u64::from_le_bytes([0xe0; 8]))
            | zero_bytes(word ^ u64::from_le_bytes([b'"'; 8]))
            | zero_bytes(word ^ u64::from_le_bytes([b'\\'; 8]));
        if escapes != 0 {
            // A borrow can mark a later byte too. The first marked byte is an ASCII escape.
            return index * 8 + escapes.trailing_zeros() as usize / 8;
        }
    }
    words.len() * 8 + scalar(tail)
}

fn zero_bytes(word: u64) -> u64 {
    word.wrapping_sub(u64::from_le_bytes([1; 8])) & !word & u64::from_le_bytes([0x80; 8])
}

/// Source code points whose complete JSON escape fits in `points` escaped code points.
/// The rendering keeps non-ASCII code points as they are.
pub(crate) fn unescaped_prefix_len(s: &str, mut points: usize) -> usize {
    s.chars()
        .take_while(|&c| {
            let Some(left) = points.checked_sub(escaped_width(c)) else {
                return false;
            };
            points = left;
            true
        })
        .count()
}

fn escaped_width(c: char) -> usize {
    match c {
        '"' | '\\' | '\n' | '\r' | '\t' | '\u{8}' | '\u{c}' => 2,
        c if c < ' ' => 6,
        _ => 1,
    }
}

/// Render at most `points` escaped code points. `None` means the whole escaped
/// text fits. A truncated escape is retained for token alignment probes.
pub(crate) fn escaped_prefix(s: &str, mut points: usize) -> Option<String> {
    if s.len().saturating_mul(6) <= points {
        return None;
    }
    for (byte, c) in s.char_indices() {
        let width = escaped_width(c);
        if points < width {
            let end = if points == 0 {
                byte
            } else {
                byte + c.len_utf8()
            };
            let mut rendered = String::with_capacity(end);
            write_str_body(&s[..end], false, &mut rendered);
            if points != 0 {
                rendered.truncate(rendered.len() - (width - points));
            }
            return Some(rendered);
        }
        points -= width;
    }
    None
}

/// A number as orjson writes it: an integer within -2^63 to 2^64 - 1, a float by
/// `pyfloat::orjson`.
fn orjson_number(v: &Value) -> Result<String, Error> {
    if v.is_integer() {
        return orjson_integer(v.to_string());
    }
    Ok(
        pyfloat::orjson(f64::try_from(v.clone()).unwrap_or(f64::NAN))
            .unwrap_or_else(|| "null".into()),
    )
}

fn orjson_integer(text: String) -> Result<String, Error> {
    if text.parse::<i64>().is_ok() || text.parse::<u64>().is_ok() {
        Ok(text)
    } else {
        Err(Error::new(
            ErrorKind::InvalidOperation,
            "invalid_input: Integer exceeds 64-bit range",
        ))
    }
}

/// orjson's `dumps` options with `OPT_SORT_KEYS`.
const ORJSON: Dumps<'static> = Dumps {
    ensure_ascii: false,
    indent: None,
    item_sep: ",",
    key_sep: ":",
    sort_keys: true,
    orjson: true,
};

/// `orjson.dumps(value, option=OPT_SORT_KEYS)`: compact, sorted keys, non-ASCII as is, and
/// orjson's float and integer spellings (S-E-33).
/// Calls `observe` as [`Dumps::dumps_observed`] does.
///
/// # Errors
///
/// As [`Dumps::dumps`].
pub fn orjson_sorted_observed(
    v: &Value,
    observe: &mut dyn FnMut(&[Value], usize, usize),
) -> Result<String, Error> {
    ORJSON.dumps_observed(v, observe)
}
