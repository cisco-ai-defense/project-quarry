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

//! A minijinja environment configured as Quarry configures jinja2
//! (`hf_tokenizer._compiled_template`, itself transformers' setup), with the compatibility
//! layer that makes its output byte-equal to jinja2's (S-E-64).

#![expect(
    clippy::needless_pass_by_value,
    reason = "minijinja hands filters and functions owned values"
)]

mod attributes;
mod string_format;

use super::pyfloat;
use super::pyjson::{self, Dumps};
use super::pyunicode;
use crate::foundation::quoting::py_repr_str;
use minijinja::value::{Kwargs, Rest, Value, ValueKind};
use minijinja::{Environment, Error, ErrorKind, State};
use std::fmt::Write as _;

fn is_float(v: &Value) -> Option<f64> {
    if v.kind() == ValueKind::Number && !v.is_integer() {
        f64::try_from(v.clone()).ok()
    } else {
        None
    }
}

/// Python's `str.isspace` (S-E-64's 29 code points).
#[must_use]
pub fn py_isspace(c: char) -> bool {
    pyunicode::SPACE.binary_search(&(c as u32)).is_ok()
}

/// Python `repr()` of a template value, as `str(list)` and `str(dict)` write their items.
#[must_use]
pub fn py_repr(v: &Value) -> String {
    match v.kind() {
        ValueKind::String => py_repr_str(v.as_str().unwrap_or_default()),
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<String> = v
                .try_iter()
                .map_or_else(|_| Vec::new(), |i| i.map(|x| py_repr(&x)).collect());
            if v.downcast_object_ref::<PyTuple>().is_some() {
                if items.len() == 1 {
                    format!("({},)", items[0])
                } else {
                    format!("({})", items.join(", "))
                }
            } else {
                format!("[{}]", items.join(", "))
            }
        }
        ValueKind::Map => {
            let items: Vec<String> = v.try_iter().map_or_else(
                |_| Vec::new(),
                |i| {
                    i.map(|k| {
                        format!(
                            "{}: {}",
                            py_repr(&k),
                            py_repr(&v.get_item(&k).unwrap_or_default())
                        )
                    })
                    .collect()
                },
            );
            format!("{{{}}}", items.join(", "))
        }
        _ => py_str(v),
    }
}

/// Python `str()` of a template value.
pub fn py_str(v: &Value) -> String {
    match v.kind() {
        ValueKind::Undefined => String::new(),
        ValueKind::None => "None".into(),
        ValueKind::Bool => (if v.is_true() { "True" } else { "False" }).into(),
        ValueKind::Number => is_float(v).map_or_else(|| v.to_string(), pyfloat::repr),
        ValueKind::String => v.as_str().unwrap_or_default().to_string(),
        ValueKind::Seq | ValueKind::Map | ValueKind::Iterable => py_repr(v),
        _ => v.to_string(),
    }
}

/// Python `str.strip(chars)` and its one-sided forms.
#[must_use]
pub fn py_strip(s: &str, chars: Option<&str>, left: bool, right: bool) -> String {
    let set = |c: char| chars.map_or_else(|| py_isspace(c), |cs| cs.contains(c));
    let mut t = s;
    if left {
        t = t.trim_start_matches(set);
    }
    if right {
        t = t.trim_end_matches(set);
    }
    t.to_string()
}

/// `tojson` as Quarry and transformers define it:
/// `json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`, the
/// arguments in that order, positionally or by name. A keyword is given when it is named,
/// as `none` or as an undefined name too. `json.dumps` unpacks `separators` first, then writes
/// a top-level string without reading the indent or the separators' types
/// (`JSONEncoder.encode`); any other value reads the indent (`' ' * indent`), and both
/// separators must be text, since they are the C encoder's arguments with or without an
/// indent.
fn tojson(value: Value, args: Rest<Value>, kwargs: Kwargs) -> Result<Value, Error> {
    let names = ["ensure_ascii", "indent", "separators", "sort_keys"];
    let mut given: [Option<Value>; 4] = Default::default();
    if args.len() > 4 {
        return Err(Error::new(
            ErrorKind::TooManyArguments,
            "tojson takes at most 4 arguments",
        ));
    }
    for (slot, arg) in given.iter_mut().zip(args.iter()) {
        *slot = Some(arg.clone());
    }
    for (i, name) in names.iter().enumerate() {
        if kwargs.has(name) {
            if given[i].is_some() {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    format!("TypeError: tojson() got multiple values for argument '{name}'"),
                ));
            }
            given[i] = Some(kwargs.get::<Value>(name)?);
        }
    }
    kwargs.assert_all_used()?;
    let truthy = |v: &Option<Value>| v.as_ref().is_some_and(Value::is_true);
    let separators = match &given[2] {
        Some(v) if !v.is_none() => {
            let parts: Vec<Value> = v.try_iter()?.collect();
            let [item, key] = <[Value; 2]>::try_from(parts).map_err(|parts| {
                Error::new(
                    ErrorKind::InvalidOperation,
                    format!(
                        "ValueError: separators unpack to 2 values, not {}",
                        parts.len()
                    ),
                )
            })?;
            Some((item, key))
        }
        _ => None,
    };
    if value.kind() == ValueKind::String {
        return Ok(Value::from_safe_string(
            Dumps::python(truthy(&given[0])).dumps(&value)?,
        ));
    }
    let indent = indent(given[1].as_ref())?;
    let text = |part: &Value, which: &str| -> Result<String, Error> {
        match part.as_str() {
            Some(text) if part.kind() == ValueKind::String => Ok(text.to_owned()),
            _ => Err(Error::new(
                ErrorKind::InvalidOperation,
                format!(
                    "TypeError: tojson {which} separator {} is not text",
                    part.kind()
                ),
            )),
        }
    };
    let (item_sep, key_sep) = match &separators {
        Some((item, key)) => (text(item, "item")?, text(key, "key")?),
        None if indent.is_some() => (",".to_string(), ": ".to_string()),
        None => (", ".to_string(), ": ".to_string()),
    };
    let dumps = Dumps {
        ensure_ascii: truthy(&given[0]),
        indent,
        item_sep: &item_sep,
        key_sep: &key_sep,
        sort_keys: truthy(&given[3]),
        orjson: false,
    };
    Ok(Value::from_safe_string(dumps.dumps(&value)?))
}

/// The indent `json.dumps` writes for `indent`: None for none, a text as it is, and `' ' *
/// indent` for an integer or a boolean (a negative width writes none); an undefined name or
/// another value fails as the multiplication does.
fn indent(given: Option<&Value>) -> Result<Option<String>, Error> {
    let overflow = || {
        Error::new(
            ErrorKind::InvalidOperation,
            "OverflowError: tojson indent does not fit an index-sized integer",
        )
    };
    match given {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(None),
        Some(v) if v.is_undefined() => Err(Error::new(
            ErrorKind::UndefinedError,
            "tojson indent is undefined",
        )),
        Some(v) if v.kind() == ValueKind::String => {
            Ok(Some(v.as_str().unwrap_or_default().to_string()))
        }
        Some(v) if v.is_integer() || v.kind() == ValueKind::Bool => {
            let width = if v.kind() == ValueKind::Bool {
                i64::from(v.is_true())
            } else {
                i64::try_from(v.clone()).map_err(|_| overflow())?
            };
            let width = usize::try_from(width.max(0)).map_err(|_| overflow())?;
            let mut indent = String::new();
            indent.try_reserve_exact(width).map_err(|_| {
                Error::new(
                    ErrorKind::InvalidOperation,
                    "MemoryError: tojson indent is too wide",
                )
            })?;
            indent.extend(std::iter::repeat_n(' ', width));
            Ok(Some(indent))
        }
        Some(v) => Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("TypeError: tojson indent {}", v.kind()),
        )),
    }
}

/// A Python `range`, as jinja2's sandboxed `range` returns one: iterated as minijinja's
/// `range` iterates (its bounds and errors), and refused by `tojson` as `json.dumps` refuses
/// a range.
pub struct PyRange {
    items: Value,
    start: isize,
    stop: isize,
    step: isize,
}

impl PyRange {
    /// `range(lower, upper, step)`, with minijinja's bounds and errors.
    fn range(lower: isize, upper: Option<isize>, step: Option<isize>) -> Result<Value, Error> {
        let items = minijinja::functions::range(lower, upper, step)?;
        let (start, end) = upper.map_or((0, lower), |upper| (lower, upper));
        Ok(Value::from_object(Self {
            items,
            start,
            stop: end,
            step: step.unwrap_or(1),
        }))
    }
}

impl std::fmt::Debug for PyRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("<iterator>").finish()
    }
}

impl minijinja::value::Object for PyRange {
    fn repr(self: &std::sync::Arc<Self>) -> minijinja::value::ObjectRepr {
        minijinja::value::ObjectRepr::Iterable
    }
    fn enumerate(self: &std::sync::Arc<Self>) -> minijinja::value::Enumerator {
        match self.items.try_iter() {
            Ok(items) => minijinja::value::Enumerator::Iter(Box::new(items)),
            Err(_) => minijinja::value::Enumerator::NonEnumerable,
        }
    }
}

/// A Python tuple: a sequence that `repr` writes in parentheses.
#[derive(Debug)]
pub struct PyTuple(pub Vec<Value>);

impl minijinja::value::Object for PyTuple {
    fn repr(self: &std::sync::Arc<Self>) -> minijinja::value::ObjectRepr {
        minijinja::value::ObjectRepr::Seq
    }
    fn get_value(self: &std::sync::Arc<Self>, key: &Value) -> Option<Value> {
        let i = usize::try_from(key.clone()).ok()?;
        self.0.get(i).cloned()
    }
    fn enumerate(self: &std::sync::Arc<Self>) -> minijinja::value::Enumerator {
        minijinja::value::Enumerator::Seq(self.0.len())
    }
}

fn pair(k: Value, v: Value) -> Value {
    Value::from_object(PyTuple(vec![k, v]))
}

/// The items of a mapping as Python's `dict.items()`: (key, value) tuples.
///
/// # Errors
///
/// The value is not a mapping.
pub fn py_items(v: &Value) -> Result<Value, Error> {
    let mut out = Vec::new();
    for k in v.try_iter()? {
        let val = v.get_item(&k)?;
        out.push(pair(k, val));
    }
    Ok(Value::from(out))
}

/// Python's `<` between two values, as `sorted` uses it: numbers with numbers (bools are ints),
/// strings by code point, sequences item by item; any other pairing is a `TypeError`.
fn py_cmp(a: &Value, b: &Value) -> Result<std::cmp::Ordering, Error> {
    use ValueKind::{Bool, Number, Seq, String as Str};
    match (a.kind(), b.kind()) {
        (Number | Bool, Number | Bool) => Ok(a.cmp(b)),
        (Str, Str) => Ok(a.as_str().cmp(&b.as_str())),
        (Seq, Seq) => {
            let (x, y): (Vec<Value>, Vec<Value>) =
                (a.try_iter()?.collect(), b.try_iter()?.collect());
            for (p, q) in x.iter().zip(&y) {
                if p == q {
                    continue;
                }
                return py_cmp(p, q);
            }
            Ok(x.len().cmp(&y.len()))
        }
        (ka, kb) => Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("TypeError: '<' not supported between {ka} and {kb}"),
        )),
    }
}

/// jinja2 `dictsort(case_sensitive=False, by='key', reverse=False)`, positionally or by name:
/// Python's stable sort of the items by key (or value), strings by code point after
/// `str.lower()` unless case-sensitive, as (key, value) tuples.
fn dictsort(v: Value, args: Rest<Value>, kwargs: Kwargs) -> Result<Value, Error> {
    if v.kind() != ValueKind::Map {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "dictsort needs a mapping",
        ));
    }
    let names = ["case_sensitive", "by", "reverse"];
    let mut given: [Option<Value>; 3] = Default::default();
    if args.len() > 3 {
        return Err(Error::new(
            ErrorKind::TooManyArguments,
            "dictsort takes at most 3 arguments",
        ));
    }
    for (slot, arg) in given.iter_mut().zip(args.iter()) {
        *slot = Some(arg.clone());
    }
    for (i, name) in names.iter().enumerate() {
        if kwargs.has(name) {
            given[i] = Some(kwargs.get(name)?);
        }
    }
    kwargs.assert_all_used()?;
    let case_sensitive = given[0].as_ref().is_some_and(Value::is_true);
    let by_value = match given[1].as_ref().map_or(Some("key"), Value::as_str) {
        Some("key") => false,
        Some("value") => true,
        _ => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "You can only sort by either 'key' or 'value'",
            ));
        }
    };
    let reverse = given[2].as_ref().is_some_and(Value::is_true);
    let mut items: Vec<(Value, Value, Value)> = Vec::new();
    for k in v.try_iter()? {
        let val = v.get_item(&k)?;
        let x = if by_value { &val } else { &k };
        let key = match (case_sensitive, x.as_str()) {
            (false, Some(s)) => Value::from(s.to_lowercase()),
            _ => x.clone(),
        };
        items.push((key, k, val));
    }
    try_sort_by(&mut items, |a, b| {
        let (a, b) = if reverse { (&b.0, &a.0) } else { (&a.0, &b.0) };
        py_cmp(a, b)
    })?;
    Ok(Value::from(
        items
            .into_iter()
            .map(|(_, k, v)| pair(k, v))
            .collect::<Vec<_>>(),
    ))
}

/// Stable merge sort of `items` by a fallible comparator, returning the first error without
/// violating `slice::sort_by`'s total-order requirement.
fn try_sort_by<T, E>(
    items: &mut Vec<T>,
    mut cmp: impl FnMut(&T, &T) -> Result<std::cmp::Ordering, E>,
) -> Result<(), E> {
    let len = items.len();
    if len < 2 {
        return Ok(());
    }
    let mut order: Vec<usize> = (0..len).collect();
    let mut scratch = vec![0usize; len];
    let mut width = 1usize;
    while width < len {
        let mut start = 0;
        while start < len {
            let mid = (start + width).min(len);
            let end = (mid + width).min(len);
            let (mut left, mut right, mut out) = (start, mid, start);
            while left < mid && right < end {
                if cmp(&items[order[left]], &items[order[right]])? == std::cmp::Ordering::Greater {
                    scratch[out] = order[right];
                    right += 1;
                } else {
                    scratch[out] = order[left];
                    left += 1;
                }
                out += 1;
            }
            scratch[out..out + (mid - left)].copy_from_slice(&order[left..mid]);
            out += mid - left;
            scratch[out..out + (end - right)].copy_from_slice(&order[right..end]);
            start = end;
        }
        std::mem::swap(&mut order, &mut scratch);
        width *= 2;
    }
    let mut slots: Vec<Option<T>> = items.drain(..).map(Some).collect();
    items.extend(
        order
            .into_iter()
            .map(|i| slots[i].take().expect("every index appears once")),
    );
    Ok(())
}

/// Template text as Quarry compiles it: SHA-gated loop exits, and
/// `generation` blocks rewritten to `if true` blocks (minijinja has no custom tags), outside
/// comments and `raw` blocks, keeping the whitespace-control markers.
#[must_use]
pub fn prepare(text: &str) -> String {
    use sha2::Digest;
    let digest = sha2::Sha256::digest(text.as_bytes())
        .iter()
        .fold(String::new(), |mut hex, b| {
            let _ = write!(hex, "{b:02x}");
            hex
        });
    let mut t = text.to_string();
    let stops: &[&str] = match digest.as_str() {
        super::GEMMA_4_TEMPLATE_SHA256 => &["ns_tool_scan.stopped", "next_nt.found"],
        _ => crate::extension::installed()
            .chat_template_quirks
            .iter()
            .find(|quirk| quirk.sha256 == digest)
            .map_or(&[], |quirk| quirk.loop_stop_flags),
    };
    for flag in stops {
        let found = format!("{{%- set {flag} = true -%}}");
        t = t.replacen(&found, &format!("{found}{{%- break -%}}"), 1);
    }
    rewrite_generation(&t)
}

/// The end of a `{{ ... }}` or `{% ... %}` tag starting at `rest[0]`, skipping string literals.
fn tag_end(rest: &str, close: &str) -> usize {
    let b = rest.as_bytes();
    let mut i = 2;
    let mut quote: Option<u8> = None;
    while i < b.len() {
        match quote {
            Some(q) => {
                if b[i] == b'\\' {
                    i += 1;
                } else if b[i] == q {
                    quote = None;
                }
            }
            None => {
                if b[i] == b'\'' || b[i] == b'"' {
                    quote = Some(b[i]);
                } else if b[i..].starts_with(close.as_bytes()) {
                    return i + close.len();
                }
            }
        }
        i += 1;
    }
    rest.len()
}

fn rewrite_generation(t: &str) -> String {
    let tag = regex::Regex::new(r"\A\{%([-+]?)\s*(end)?generation\s*([-+]?)%\}").expect("regex");
    let raw_open = regex::Regex::new(r"\A\{%[-+]?\s*raw\s*[-+]?%\}").expect("regex");
    let raw_close = regex::Regex::new(r"\{%[-+]?\s*endraw\s*[-+]?%\}").expect("regex");
    let mut out = String::with_capacity(t.len());
    let mut i = 0;
    while i < t.len() {
        let rest = &t[i..];
        let end = if rest.starts_with("{#") {
            rest.find("#}").map_or(rest.len(), |e| e + 2)
        } else if rest.starts_with("{{") {
            tag_end(rest, "}}")
        } else if let Some(m) = raw_open.find(rest) {
            raw_close
                .find(&rest[m.end()..])
                .map_or(rest.len(), |c| m.end() + c.end())
        } else if let Some(c) = tag.captures(rest) {
            let (l, r) = (
                c.get(1).map_or("", |m| m.as_str()),
                c.get(3).map_or("", |m| m.as_str()),
            );
            if c.get(2).is_some() {
                let _ = write!(out, "{{%{l} endif {r}%}}");
            } else {
                let _ = write!(out, "{{%{l} if true {r}%}}");
            }
            i += c.get(0).expect("match").end();
            continue;
        } else if rest.starts_with("{%") {
            tag_end(rest, "%}")
        } else {
            rest.chars().next().expect("char").len_utf8()
        };
        out.push_str(&rest[..end]);
        i += end;
    }
    out
}

/// The syntax every template is compiled with: jinja2's delimiters, trim and lstrip blocks.
///
/// # Panics
///
/// Never: the settings are constant.
#[must_use]
pub fn syntax() -> minijinja::syntax::SyntaxConfig {
    minijinja::syntax::SyntaxConfig::builder()
        .trim_blocks(true)
        .lstrip_blocks(true)
        .build()
        .expect("syntax")
}

fn call_python_method(
    state: &mut State,
    value: &Value,
    method: &str,
    args: &[Value],
) -> Result<Value, Error> {
    if method == "items" && value.kind() == ValueKind::Map && args.is_empty() {
        return py_items(value);
    }
    if let Some(s) = value.as_str() {
        let (left, right) = match method {
            "format" | "format_map" => return string_format::call(s, method, args),
            "strip" => (true, true),
            "lstrip" => (true, false),
            "rstrip" => (false, true),
            "split" if args.is_empty() || args[0].is_none() && args.len() == 1 => {
                let parts: Vec<Value> = s
                    .split(py_isspace)
                    .filter(|p| !p.is_empty())
                    .map(Value::from)
                    .collect();
                return Ok(Value::from(parts));
            }
            _ => {
                return minijinja_contrib::pycompat::unknown_method_callback(
                    state, value, method, args,
                );
            }
        };
        let chars = match args {
            [] => None,
            [c] if c.is_none() => None,
            [c] => Some(
                c.as_str()
                    .ok_or_else(|| {
                        Error::new(ErrorKind::InvalidOperation, "strip arg must be None or str")
                    })?
                    .to_string(),
            ),
            _ => return Err(Error::from(ErrorKind::TooManyArguments)),
        };
        return Ok(Value::from(py_strip(s, chars.as_deref(), left, right)));
    }
    minijinja_contrib::pycompat::unknown_method_callback(state, value, method, args)
}

/// The environment: trim and lstrip blocks, loop controls, Python-compatible methods
/// (minijinja-contrib pycompat), `raise_exception`, `strftime_now`, and the compatibility layer.
///
/// # Panics
///
/// Never: the syntax settings are constant.
#[must_use]
pub fn environment() -> Environment<'static> {
    let mut env = Environment::new();
    env.set_syntax(syntax());
    env.set_unknown_method_callback(call_python_method);
    env.add_filter("trim", |v: Value, chars: Option<String>| -> Value {
        Value::from(py_strip(&py_str(&v), chars.as_deref(), true, true))
    });
    env.add_filter("tojson", tojson);
    env.add_function("range", PyRange::range);
    // jinja2 test_sequence: len(value) and value.__getitem__ both work. Undefined has both.
    env.add_test("sequence", |v: Value| {
        matches!(
            v.kind(),
            ValueKind::Seq
                | ValueKind::Map
                | ValueKind::String
                | ValueKind::Undefined
                | ValueKind::Bytes
        )
    });
    env.add_filter("dictsort", dictsort);
    env.add_filter("items", |v: Value| -> Result<Value, Error> {
        if v.is_undefined() {
            Ok(Value::from(Vec::<Value>::new()))
        } else {
            py_items(&v)
        }
    });
    // A Python int of any size is a number.
    env.add_test("number", |v: Value| {
        v.kind() == ValueKind::Number || pyjson::big_int_digits(&v).is_some()
    });
    env.add_test("integer", |v: Value| {
        v.is_integer() || pyjson::big_int_digits(&v).is_some()
    });
    env.add_filter("string", |v: Value| Value::from(py_str(&v)));
    attributes::register(&mut env);
    env.add_function("raise_exception", |msg: String| -> Result<Value, Error> {
        Err(Error::new(ErrorKind::InvalidOperation, msg))
    });
    env.add_function("strftime_now", |fmt: String| -> Result<String, Error> {
        let now = jiff::Zoned::now();
        jiff::fmt::strtime::format(fmt.as_str(), &now)
            .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))
    });
    env.set_formatter(move |out, state: &mut State, value| {
        let mut write_value = |value: &Value| {
            if matches!(
                value.kind(),
                ValueKind::Number | ValueKind::Seq | ValueKind::Map
            ) {
                return out
                    .write_str(&py_str(value))
                    .map_err(|_| Error::new(ErrorKind::WriteFailure, "write"));
            }
            minijinja::escape_formatter(out, state, value)
        };
        if let Some(marker) = value.downcast_object_ref::<super::builders::Marker>() {
            return marker.write(write_value);
        }
        write_value(value)
    });
    env
}
