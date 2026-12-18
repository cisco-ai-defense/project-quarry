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

//! Jinja2 attribute selectors, shared by the filters that accept them.

#![expect(
    clippy::needless_pass_by_value,
    reason = "MiniJinja hands filters owned values"
)]

use super::{
    PyRange, PyTuple, call_python_method, py_repr, py_str, pyjson, pyunicode, try_sort_by,
};
use crate::foundation::numbers::decimal_digit_limit;
use minijinja::value::{
    Enumerator, Kwargs, Object, ObjectRepr, Rest, Value, ValueIter, ValueKind, ValueOrKwargs,
};
use minijinja::{Environment, Error, ErrorKind, State, filters};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::sync::Arc;

struct AttributePath(Vec<Value>);

impl AttributePath {
    fn new(selector: Value) -> Result<Self, Error> {
        if let Some(path) = selector.as_str() {
            path.split('.')
                .map(path_component)
                .collect::<Result<_, _>>()
                .map(Self)
        } else if selector.is_none() {
            Ok(Self(Vec::new()))
        } else {
            Ok(Self(vec![selector]))
        }
    }

    fn read(&self, mut item: Value) -> Result<Value, Error> {
        for key in &self.0 {
            item = lookup(&item, key)?;
        }
        Ok(item)
    }

    fn read_required(&self, mut item: Value) -> Result<Value, Error> {
        for key in &self.0 {
            let found = lookup(&item, key)?;
            if found.is_undefined() {
                return Err(missing(&item, key));
            }
            item = found;
        }
        Ok(item)
    }

    // Jinja2's `attrgetter` raises at key-read time when an intermediate component is
    // missing, and returns an `Undefined` value when only the final component is missing
    // so `sort()` raises `UndefinedError` only if that key component is compared.
    fn read_sort_key(&self, mut item: Value) -> Result<SortKey, Error> {
        let Some((last, intermediates)) = self.0.split_last() else {
            return Ok(SortKey::Value(item));
        };
        for key in intermediates {
            let found = lookup(&item, key)?;
            if found.is_undefined() {
                return Err(missing(&item, key));
            }
            item = found;
        }
        let found = lookup(&item, last)?;
        if found.is_undefined() {
            return Ok(SortKey::Missing(missing_message(&item, last)));
        }
        Ok(SortKey::Value(found))
    }

    // Some MiniJinja filters already accept a missing intermediate component.
    fn read_optional(&self, item: Value) -> Result<Option<Value>, Error> {
        match self.read(item) {
            Ok(value) => Ok(Some(value)),
            Err(error) if error.kind() == ErrorKind::UndefinedError => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn read_or_default(&self, item: Value, default: &Value) -> Result<Value, Error> {
        Ok(match self.read_optional(item)? {
            Some(value) if !value.is_undefined() => value,
            _ => default.clone(),
        })
    }
}

fn path_component(part: &str) -> Result<Value, Error> {
    if part.is_empty() {
        return Ok(Value::from(part));
    }
    if part.is_ascii() {
        return if part.bytes().all(|byte| byte.is_ascii_digit()) {
            integer_component(part)
        } else {
            Ok(Value::from(part))
        };
    }

    let mut digits = String::with_capacity(part.len());
    let mut only_decimal = true;
    for ch in part.chars() {
        let cp = u32::from(ch);
        let end = pyunicode::DECIMAL_ZEROES.partition_point(|&zero| zero <= cp);
        if let Some(&zero) = pyunicode::DECIMAL_ZEROES[..end].last()
            && cp - zero < 10
        {
            digits.push(char::from(
                b'0' + u8::try_from(cp - zero).expect("decimal digit"),
            ));
        } else {
            let i = pyunicode::OTHER_DIGITS.partition_point(|&(_, last)| last < cp);
            if pyunicode::OTHER_DIGITS
                .get(i)
                .is_none_or(|&(first, _)| first > cp)
            {
                return Ok(Value::from(part));
            }
            only_decimal = false;
        }
    }
    if only_decimal {
        integer_component(&digits)
    } else {
        Err(Error::new(
            ErrorKind::InvalidOperation,
            format!(
                "ValueError: invalid literal for int() with base 10: {}",
                crate::foundation::quoting::py_repr_str(part)
            ),
        ))
    }
}

fn integer_component(digits: &str) -> Result<Value, Error> {
    if let Some(message) = decimal_digit_limit(digits.len()) {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("ValueError: {message}"),
        ));
    }
    Ok(pyjson::int_value(digits))
}

pub(super) fn type_name(item: &Value) -> &'static str {
    match item.kind() {
        ValueKind::Bool => "bool",
        ValueKind::Number if item.is_integer() => "int",
        ValueKind::Number => "float",
        ValueKind::Map => "dict",
        ValueKind::Seq if item.is_tuple() || item.downcast_object_ref::<PyTuple>().is_some() => {
            "tuple"
        }
        ValueKind::Seq => "list",
        ValueKind::String => "str",
        ValueKind::Bytes => "bytes",
        ValueKind::None => "NoneType",
        ValueKind::Undefined => "Undefined",
        _ if item.downcast_object_ref::<PyRange>().is_some() => "range",
        _ if item.downcast_object_ref::<pyjson::BigInt>().is_some() => "int",
        _ => "object",
    }
}

fn missing_message(item: &Value, key: &Value) -> String {
    let kind = type_name(item);
    if key.kind() == ValueKind::String {
        format!("'{kind} object' has no attribute {}", py_repr(key))
    } else {
        format!("{kind} object has no element {}", py_repr(key))
    }
}

pub(super) fn missing(item: &Value, key: &Value) -> Error {
    Error::new(ErrorKind::UndefinedError, missing_message(item, key))
}

fn item_value(item: &Value, key: &Value) -> Result<Option<Value>, Error> {
    let kind = item.kind();
    if kind == ValueKind::Map {
        Ok(item.as_object().and_then(|map| map.get_value(key)))
    } else if !matches!(
        kind,
        ValueKind::Seq | ValueKind::Iterable | ValueKind::String | ValueKind::Bytes
    ) || key.is_integer()
        || key.kind() == ValueKind::Bool
    {
        let found = item.get_item(key)?;
        Ok((!found.is_undefined()).then_some(found))
    } else {
        Ok(None)
    }
}

/// Bracketed format fields and filter selectors try an item before an attribute.
pub(super) fn lookup(item: &Value, key: &Value) -> Result<Value, Error> {
    match (item_value(item, key)?, key.as_str()) {
        (Some(found), _) => Ok(found),
        (None, Some(name)) => safe_attribute(item, name),
        (None, None) => Ok(Value::UNDEFINED),
    }
}

/// Dotted format fields try an attribute before an item.
pub(super) fn dotted(item: &Value, name: &str) -> Result<Value, Error> {
    let attribute = safe_attribute(item, name)?;
    if attribute.is_undefined() {
        Ok(item_value(item, &Value::from(name))?.unwrap_or(Value::UNDEFINED))
    } else {
        Ok(attribute)
    }
}

fn safe_attribute(item: &Value, name: &str) -> Result<Value, Error> {
    if name.starts_with('_') {
        return Ok(Value::UNDEFINED);
    }
    let kind = item.kind();
    if kind == ValueKind::Seq {
        let field = item.get_attr(name)?;
        if !field.is_undefined() {
            return Ok(field);
        }
    }
    if safe_method(kind, name) {
        return Ok(Value::from_object(BoundMethod {
            receiver: item.clone(),
            name: name.to_owned(),
        }));
    }
    if kind == ValueKind::Iterable
        && let Some(range) = item.downcast_object_ref::<PyRange>()
    {
        return Ok(match name {
            "start" => Value::from(range.start),
            "stop" => Value::from(range.stop),
            "step" => Value::from(range.step),
            _ => Value::UNDEFINED,
        });
    }
    let integer = item.is_integer()
        || kind == ValueKind::Plain && item.downcast_object_ref::<pyjson::BigInt>().is_some();
    Ok(match (name, kind) {
        ("real" | "numerator", ValueKind::Bool) => Value::from(i32::from(item.is_true())),
        ("real", ValueKind::Number) => item.clone(),
        ("real" | "numerator", _) if integer => item.clone(),
        ("imag", _) if integer || kind == ValueKind::Bool => Value::from(0),
        ("imag", ValueKind::Number) => Value::from(0.0),
        ("denominator", _) if integer || kind == ValueKind::Bool => Value::from(1),
        _ => Value::UNDEFINED,
    })
}

// First-class attributes can invoke only the immutable methods already implemented for
// their receiver by the template environment. Do not expose arbitrary object methods.
fn safe_method(kind: ValueKind, name: &str) -> bool {
    match kind {
        ValueKind::Map => matches!(name, "get" | "items" | "keys" | "values"),
        ValueKind::Seq => name == "count",
        ValueKind::String => matches!(
            name,
            "capitalize"
                | "count"
                | "endswith"
                | "find"
                | "format"
                | "format_map"
                | "isalnum"
                | "isalpha"
                | "isascii"
                | "isdigit"
                | "islower"
                | "isnumeric"
                | "isspace"
                | "isupper"
                | "join"
                | "lower"
                | "lstrip"
                | "replace"
                | "rfind"
                | "rstrip"
                | "split"
                | "splitlines"
                | "startswith"
                | "strip"
                | "title"
                | "upper"
        ),
        _ => false,
    }
}

struct BoundMethod {
    receiver: Value,
    name: String,
}

impl std::fmt::Debug for BoundMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "<built-in method {}>", self.name)
    }
}

impl Object for BoundMethod {
    fn call(self: &Arc<Self>, state: &mut State, args: &[Value]) -> Result<Value, Error> {
        call_python_method(state, &self.receiver, &self.name, args)
    }
}

fn argument(positional: Option<&Value>, kwargs: &Kwargs, name: &str) -> Result<Value, Error> {
    if kwargs.has(name) {
        if positional.is_some() {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("multiple values for argument '{name}'"),
            ));
        }
        kwargs.get(name)
    } else {
        Ok(positional.cloned().unwrap_or(Value::from(())))
    }
}

fn join(
    value: Value,
    separator: Option<String>,
    args: Rest<Value>,
    kwargs: Kwargs,
) -> Result<Value, Error> {
    let attribute = match args.as_slice() {
        [] => argument(None, &kwargs, "attribute")?,
        [attribute] => argument(Some(attribute), &kwargs, "attribute")?,
        _ => return Err(ErrorKind::TooManyArguments.into()),
    };
    kwargs.assert_all_used()?;
    let attribute = AttributePath::new(attribute)?;
    let separator = separator.as_deref().unwrap_or_default();
    if attribute.0.is_empty()
        && value.kind() == ValueKind::String
        && let Some(text) = value.as_str()
    {
        let mut output = String::with_capacity(text.len());
        let mut chars = text.chars();
        if let Some(first) = chars.next() {
            output.push(first);
            for ch in chars {
                output.push_str(separator);
                output.push(ch);
            }
        }
        return Ok(Value::from(output));
    }
    let mut output = String::new();
    for (index, item) in value.try_iter()?.checked().enumerate() {
        let selected = attribute.read(item?)?;
        if index > 0 {
            output.push_str(separator);
        }
        if selected.kind() == ValueKind::String
            && let Some(text) = selected.as_str()
        {
            output.push_str(text);
        } else {
            output.push_str(&py_str(&selected));
        }
    }
    Ok(Value::from(output))
}

fn map(state: &mut State, value: Value, args: Rest<ValueOrKwargs>) -> Result<Vec<Value>, Error> {
    let [raw_kwargs] = args.as_slice() else {
        return filters::map(state, value, args);
    };
    if !raw_kwargs.is_kwargs() {
        return filters::map(state, value, args);
    }
    let kwargs = Kwargs::try_from((**raw_kwargs).clone())?;
    if !kwargs.has("attribute") {
        return filters::map(state, value, args);
    }
    let selector = kwargs.get("attribute")?;
    let default = if kwargs.has("default") {
        kwargs.get("default")?
    } else {
        Value::UNDEFINED
    };
    kwargs.assert_all_used()?;
    let mut items = value.try_iter()?.checked().peekable();
    if items.peek().is_none() {
        return Ok(Vec::new());
    }
    let attribute = AttributePath::new(selector)?;
    if default.is_undefined() {
        items.map(|item| attribute.read(item?)).collect()
    } else {
        items
            .map(|item| attribute.read_or_default(item?, &default))
            .collect()
    }
}

fn select_attribute<const REJECT: bool>(
    state: &mut State,
    value: Value,
    selector: Value,
    test: Option<Cow<'_, str>>,
    args: Rest<ValueOrKwargs>,
) -> Result<Vec<Value>, Error> {
    let mut items = value.try_iter()?.checked().peekable();
    if items.peek().is_none() {
        return filters::select(state, Value::from(Vec::<Value>::new()), test, args);
    }
    let attribute = AttributePath::new(selector)?;
    let mut output = Vec::new();
    let mut test_args = Vec::new();
    if test.is_some() {
        test_args.push(Value::UNDEFINED);
        test_args.extend(args.into_values());
    }
    for item in items {
        let item = item?;
        let key = attribute.read(item.clone())?;
        let passed = if let Some(test) = &test {
            test_args[0] = key;
            state.perform_test(test, &test_args)?
        } else {
            key.is_true()
        };
        if passed != REJECT {
            output.push(item);
        }
    }
    Ok(output)
}

fn sum(state: &State, value: Value, args: Rest<Value>, kwargs: Kwargs) -> Result<Value, Error> {
    if args.len() > 2 {
        return Err(ErrorKind::TooManyArguments.into());
    }
    let attribute = argument(args.first(), &kwargs, "attribute")?;
    let start = argument(args.get(1), &kwargs, "start")?;
    kwargs.assert_all_used()?;
    let start = (!start.is_none() && !start.is_undefined()).then_some(start);
    let sum_kwargs = std::iter::empty::<(&str, Value)>().collect();
    if attribute.is_none() {
        return filters::sum(state, value, None, start, sum_kwargs);
    }
    let attribute = AttributePath::new(attribute)?;
    // Sum the selected values with MiniJinja's existing arithmetic and accumulator.
    let selected = Value::make_object_iterable((value, attribute), |(value, path)| {
        let selected: Box<dyn Iterator<Item = Value> + Send + Sync> = match value.try_iter() {
            Ok(iter) => Box::new(iter.checked().map(move |item| {
                item.and_then(|item| path.read_required(item))
                    .unwrap_or_else(Value::from)
            })),
            Err(error) => Box::new(std::iter::once(Value::from(error))),
        };
        selected
    });
    filters::sum(state, selected, None, start, sum_kwargs)
}

enum SortKey {
    Value(Value),
    Missing(String),
}

fn is_nan_value(value: &Value) -> bool {
    value.is_number() && !value.is_integer() && f64::try_from(value.clone()).is_ok_and(f64::is_nan)
}

fn compare_sort_keys(
    left: &[SortKey],
    right: &[SortKey],
    case_sensitive: bool,
) -> Result<Ordering, Error> {
    for (l, r) in left.iter().zip(right.iter()) {
        let order = match (l, r) {
            (SortKey::Value(l), SortKey::Value(r)) => {
                // In Python, `NaN != NaN` stops tuple comparison at this component instead
                // of advancing to the next attribute; returning Equal keeps a total order
                // for `try_sort_by` while skipping later components.
                if is_nan_value(l) && is_nan_value(r) {
                    return Ok(Ordering::Equal);
                }
                compare_keys(l, r, case_sensitive)
            }
            // Jinja2's default `Undefined` compares equal to another `Undefined` and raises
            // `UndefinedError` only when compared with a present value.
            (SortKey::Missing(_), SortKey::Missing(_)) => Ordering::Equal,
            (SortKey::Missing(message), _) | (_, SortKey::Missing(message)) => {
                return Err(Error::new(ErrorKind::UndefinedError, message.clone()));
            }
        };
        if order != Ordering::Equal {
            return Ok(order);
        }
    }
    Ok(Ordering::Equal)
}

fn compare_keys(left: &Value, right: &Value, case_sensitive: bool) -> Ordering {
    if !case_sensitive && let (Some(left), Some(right)) = (left.as_str(), right.as_str()) {
        if left.is_ascii() && right.is_ascii() {
            return left
                .bytes()
                .map(|b| b.to_ascii_lowercase())
                .cmp(right.bytes().map(|b| b.to_ascii_lowercase()));
        }
        return left.to_lowercase().cmp(&right.to_lowercase());
    }
    left.cmp(right)
}

fn list_items(value: &Value) -> Result<ValueIter, Error> {
    value.try_iter().map_err(|error| {
        Error::new(ErrorKind::InvalidOperation, "cannot convert value to list").with_source(error)
    })
}

fn sort(state: &State, value: Value, kwargs: Kwargs) -> Result<Value, Error> {
    let selector = argument(None, &kwargs, "attribute")?;
    if selector.is_none() {
        return filters::sort(state, value, kwargs);
    }
    let case_sensitive = kwargs
        .get::<Option<bool>>("case_sensitive")?
        .unwrap_or(false);
    let reverse = kwargs.get::<Option<bool>>("reverse")?.unwrap_or(false);
    kwargs.assert_all_used()?;
    let paths = match selector.as_str() {
        Some(text) => text
            .split(',')
            .map(|part| AttributePath::new(Value::from(part)))
            .collect::<Result<Vec<_>, _>>()?,
        _ => vec![AttributePath::new(selector)?],
    };
    let mut items = list_items(&value)?
        .checked()
        .map(|item| {
            let item = item?;
            let keys = paths
                .iter()
                .map(|path| path.read_sort_key(item.clone()))
                .collect::<Result<Vec<_>, _>>()?;
            Ok((keys, item))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    try_sort_by(&mut items, |(left, _), (right, _)| {
        if reverse {
            compare_sort_keys(right, left, case_sensitive)
        } else {
            compare_sort_keys(left, right, case_sensitive)
        }
    })?;
    Ok(Value::from_iter(items.into_iter().map(|(_, item)| item)))
}

fn extreme<const MAX: bool>(state: &State, value: Value, kwargs: Kwargs) -> Result<Value, Error> {
    let selector = argument(None, &kwargs, "attribute")?;
    if selector.is_none() {
        return if MAX {
            filters::max(state, value, kwargs)
        } else {
            filters::min(state, value, kwargs)
        };
    }
    let mut items = list_items(&value)?.checked().peekable();
    let case_sensitive = kwargs
        .get::<Option<bool>>("case_sensitive")?
        .unwrap_or(false);
    kwargs.assert_all_used()?;
    if items.peek().is_none() {
        return Ok(Value::UNDEFINED);
    }
    let path = AttributePath::new(selector)?;
    let wanted = if MAX {
        Ordering::Greater
    } else {
        Ordering::Less
    };
    let mut best = None::<(Value, Value)>;
    for item in items {
        let item = item?;
        let key = path.read_or_default(item.clone(), &Value::UNDEFINED)?;
        if best
            .as_ref()
            .is_none_or(|(previous, _)| compare_keys(&key, previous, case_sensitive) == wanted)
        {
            best = Some((key, item));
        }
    }
    Ok(best.map_or(Value::UNDEFINED, |(_, item)| item))
}

fn unique(state: &State, value: Value, kwargs: Kwargs) -> Result<Value, Error> {
    let selector = argument(None, &kwargs, "attribute")?;
    if selector.is_none() {
        return filters::unique(state, value, kwargs);
    }
    let path = AttributePath::new(selector)?;
    let case_sensitive = kwargs
        .get::<Option<bool>>("case_sensitive")?
        .unwrap_or(false);
    kwargs.assert_all_used()?;
    let mut seen = BTreeSet::new();
    let mut output = Vec::new();
    for item in value.try_iter()?.checked() {
        let item = item?;
        let key = path.read_or_default(item.clone(), &Value::UNDEFINED)?;
        let key = match key.as_str() {
            Some(text) if !case_sensitive => Value::from(text.to_lowercase()),
            _ => key,
        };
        if seen.insert(key) {
            output.push(item);
        }
    }
    Ok(Value::from(output))
}

#[derive(Debug)]
struct Group {
    grouper: Value,
    list: Vec<Value>,
}

impl Object for Group {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Seq
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        match (key.as_usize(), key.as_str()) {
            (Some(0), None) | (None, Some("grouper")) => Some(self.grouper.clone()),
            (Some(1), None) | (None, Some("list")) => {
                Some(Value::make_object_iterable(self.clone(), |group| {
                    Box::new(group.list.iter().cloned())
                }))
            }
            _ => None,
        }
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Seq(2)
    }

    fn render(self: &Arc<Self>, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("")
            .field(&self.grouper)
            .field(&self.list)
            .finish()
    }
}

fn groupby(value: Value, args: Rest<Value>, kwargs: Kwargs) -> Result<Value, Error> {
    let selector = match args.as_slice() {
        [] if kwargs.has("attribute") => kwargs.get("attribute")?,
        [] => return Err(ErrorKind::MissingArgument.into()),
        [attribute] => argument(Some(attribute), &kwargs, "attribute")?,
        _ => return Err(ErrorKind::TooManyArguments.into()),
    };
    let path = AttributePath::new(selector)?;
    let case_sensitive = kwargs
        .get::<Option<bool>>("case_sensitive")?
        .unwrap_or(false);
    let default = kwargs.get::<Option<Value>>("default")?.unwrap_or_default();
    kwargs.assert_all_used()?;
    let mut items = value
        .try_iter()?
        .checked()
        .map(|item| {
            let item = item?;
            let label = path.read_or_default(item.clone(), &default)?;
            Ok((label, item))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    items.sort_by(|(left, _), (right, _)| compare_keys(left, right, case_sensitive));
    let mut groups = items.into_iter().peekable();
    let mut output = Vec::new();
    while let Some((grouper, item)) = groups.next() {
        let mut list = vec![item];
        while let Some((_, item)) =
            groups.next_if(|(next, _)| compare_keys(next, &grouper, case_sensitive).is_eq())
        {
            list.push(item);
        }
        output.push(Value::from_object(Group { grouper, list }));
    }
    Ok(Value::from(output))
}

pub(super) fn register(env: &mut Environment<'static>) {
    env.add_filter("join", join);
    env.add_filter("map", map);
    env.add_filter("selectattr", select_attribute::<false>);
    env.add_filter("rejectattr", select_attribute::<true>);
    env.add_filter("sum", sum);
    env.add_filter("sort", sort);
    env.add_filter("min", extreme::<false>);
    env.add_filter("max", extreme::<true>);
    env.add_filter("groupby", groupby);
    env.add_filter("unique", unique);
}
