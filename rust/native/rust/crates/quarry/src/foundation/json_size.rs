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

//! The size of a value as compact JSON text, in UTF-8 bytes, bounded by a limit.
//!
//! The size is the length of Python's `json.dumps(value, separators=(",", ":"),
//! ensure_ascii=False)` in UTF-8, a lone surrogate counted as its three bytes. The walk stops
//! once the size passes the limit, so measuring a huge value costs no more than its first
//! `limit` bytes.

use std::borrow::Cow;

/// A tree of values that [`bounded_size`] reads one node at a time, without copying it.
pub trait Source {
    /// A node of the tree, as the walk holds it.
    type Node;
    /// The children of a list, or of a dict as its keys and values alternately.
    type Children: Iterator<Item = Result<Self::Node, Self::Error>>;
    /// A failure to read the tree.
    type Error;

    /// The value at `node`. `room` is the most bytes the value can take and still fit, which
    /// lets the source skip writing out a value that cannot fit.
    ///
    /// # Errors
    ///
    /// Any failure of the source to read the node.
    fn read<'n>(
        &mut self,
        node: &'n Self::Node,
        room: u64,
    ) -> Result<Value<'n, Self::Children>, Self::Error>;
}

/// One node of a [`Source`], as compact JSON measures it.
pub enum Value<'n, C> {
    /// `null`
    Null,
    /// `true` or `false`
    Bool(bool),
    /// An integer, written in decimal.
    Int(i64),
    /// A float, written as Python's `repr` with `NaN`, `Infinity` and `-Infinity`.
    Float(f64),
    /// A string's text in UTF-8, a lone surrogate as its three bytes.
    Text(Cow<'n, [u8]>),
    /// A value the source measured itself, by the bytes of its JSON text.
    Sized(u64),
    /// A value the source found larger than the room it was given.
    TooLarge,
    /// A list's items.
    List(C),
    /// A dict's keys and values, alternately.
    Dict(C),
    /// A value this measure does not read; the caller measures the whole tree another way.
    Unsupported,
}

/// The outcome of [`bounded_size`].
#[derive(Debug, PartialEq, Eq)]
pub enum Size {
    /// The value's size in bytes, at most the limit.
    Measured(u64),
    /// More than the limit, or more containers open at once than the depth allows.
    TooLarge,
    /// The tree holds a value the measure does not read, met before the limit was passed.
    Unsupported,
}

/// The compact JSON size of the tree at `root`, if it is at most `limit` bytes and opens at
/// most `max_depth` containers at once.
///
/// # Errors
///
/// The first error the source returns.
pub fn bounded_size<S: Source>(
    source: &mut S,
    root: S::Node,
    limit: u64,
    max_depth: usize,
) -> Result<Size, S::Error> {
    // Each open container's remaining children, and whether one of them was read.
    let mut open: Vec<(S::Children, bool)> = Vec::new();
    let mut used: u64 = 0;
    let mut next = Some(root);
    while let Some(node) = next.take() {
        // A separator can leave `used` one past the limit. The node is still read first, so
        // an unsupported one reports that rather than the size.
        let cost = match source.read(&node, limit.saturating_sub(used))? {
            Value::Unsupported => return Ok(Size::Unsupported),
            Value::TooLarge => return Ok(Size::TooLarge),
            Value::Null | Value::Bool(true) => 4,
            Value::Bool(false) => 5,
            Value::Int(number) => int_size(number),
            Value::Float(number) => float_size(number),
            Value::Text(text) => string_size(&text),
            Value::Sized(size) => size,
            Value::List(children) | Value::Dict(children) => {
                if open.len() >= max_depth {
                    return Ok(Size::TooLarge);
                }
                open.push((children, false));
                2
            }
        };
        used = used.saturating_add(cost);
        if used > limit {
            return Ok(Size::TooLarge);
        }
        while let Some((children, started)) = open.last_mut() {
            if let Some(child) = children.next() {
                // A colon before a dict's value, a comma before any other item but the first.
                used += u64::from(*started);
                *started = true;
                next = Some(child?);
                break;
            }
            open.pop();
        }
    }
    Ok(Size::Measured(used))
}

/// The bytes of a compact JSON string with this UTF-8 text: the text, its two quotes and
/// what escaping adds (S-A-37). Every byte escaping lengthens is ASCII. Only blocks with a
/// control, quote or backslash need individual escape sizes (PM-168).
#[must_use]
pub fn string_size(text: &[u8]) -> u64 {
    fn extra(text: &[u8]) -> u64 {
        text.iter()
            .map(|&byte| u64::from(ESCAPE_EXTRA[usize::from(byte)]))
            .sum::<u64>()
    }

    let (blocks, tail) = text.as_chunks::<32>();
    let mut bytes = 2 + text.len() as u64 + extra(tail);
    for block in blocks {
        #[expect(
            clippy::needless_bitwise_bool,
            reason = "a branchless reduction can vectorize"
        )]
        let escaped = block.iter().fold(false, |escaped, &byte| {
            escaped | (byte < b' ') | (byte == b'"') | (byte == b'\\')
        });
        if escaped {
            bytes += extra(block);
        }
    }
    bytes
}

/// The bytes an escape adds to each byte: 1 for `"`, `\\` and the controls with a short
/// escape, 5 for the other controls (`\u00XX`), 0 for every other byte.
const ESCAPE_EXTRA: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut byte = 0;
    while byte < 0x20 {
        table[byte] = 5;
        byte += 1;
    }
    table[b'"' as usize] = 1;
    table[b'\\' as usize] = 1;
    table[0x08] = 1;
    table[0x0c] = 1;
    table[b'\n' as usize] = 1;
    table[b'\r' as usize] = 1;
    table[b'\t' as usize] = 1;
    table
};

/// The bytes of an integer in decimal.
#[must_use]
pub fn int_size(number: i64) -> u64 {
    u64::from(number.unsigned_abs().checked_ilog10().unwrap_or(0)) + 1 + u64::from(number < 0)
}

/// The bytes of a float as Python's `repr` writes it, with JSON's `NaN`, `Infinity` and
/// `-Infinity`.
///
/// # Panics
///
/// Never: Rust's `{:e}` writes at most 17 digits and a decimal exponent.
#[must_use]
pub fn float_size(number: f64) -> u64 {
    if number.is_nan() {
        return 3;
    }
    if number.is_infinite() {
        return if number < 0.0 { 9 } else { 8 };
    }
    // Rust and Python both write the shortest digits that read back as the same float.
    let shortest = format!("{:e}", number.abs());
    let (mantissa, exponent) = shortest.split_once('e').expect("`{:e}` writes an exponent");
    let digits = i64::try_from(mantissa.bytes().filter(u8::is_ascii_digit).count())
        .expect("a float has at most 17 digits");
    // The decimal point's place, after the first `point` digits.
    let point = exponent
        .parse::<i64>()
        .expect("`{:e}` writes a decimal exponent")
        + 1;
    let body = if point <= -4 || point > 16 {
        // `1.25e-07`: Python's exponent has a sign and at least two digits.
        let exponent_digits = (point - 1).unsigned_abs().checked_ilog10().unwrap_or(0) + 1;
        digits + i64::from(digits > 1) + 2 + i64::from(exponent_digits.max(2))
    } else if point <= 0 {
        // `0.00125`
        2 - point + digits
    } else if point >= digits {
        // `1200.0`
        point + 2
    } else {
        // `12.5`
        digits + 1
    };
    body.unsigned_abs() + u64::from(number.is_sign_negative())
}

#[cfg(test)]
mod tests {
    use super::{Size, Source, Value, bounded_size};
    use std::borrow::Cow;
    use std::convert::Infallible;

    enum Json {
        Null,
        Bool(bool),
        Int(i64),
        Float(f64),
        Text(&'static str),
        List(Vec<Json>),
        Dict(Vec<(Json, Json)>),
        Set,
    }

    type Children<'a> = std::vec::IntoIter<Result<&'a Json, Infallible>>;

    struct Tree;

    impl<'a> Source for &'a Tree {
        type Node = &'a Json;
        type Children = Children<'a>;
        type Error = Infallible;

        fn read<'n>(
            &mut self,
            node: &'n &'a Json,
            _room: u64,
        ) -> Result<Value<'n, Children<'a>>, Infallible> {
            Ok(match node {
                Json::Null => Value::Null,
                Json::Bool(value) => Value::Bool(*value),
                Json::Int(value) => Value::Int(*value),
                Json::Float(value) => Value::Float(*value),
                Json::Text(text) => Value::Text(Cow::Borrowed(text.as_bytes())),
                Json::List(items) => {
                    Value::List(items.iter().map(Ok).collect::<Vec<_>>().into_iter())
                }
                Json::Dict(entries) => Value::Dict(
                    entries
                        .iter()
                        .flat_map(|(key, value)| [Ok(key), Ok(value)])
                        .collect::<Vec<_>>()
                        .into_iter(),
                ),
                Json::Set => Value::Unsupported,
            })
        }
    }

    #[test]
    fn bounded_size_is_the_compact_json_length_until_the_limit() {
        // {"a\n":[null,true,false,-12,0.5,1e-05,1e+16,123.0,"é\u0001"],"b":{}} is 69 bytes.
        let value = Json::Dict(vec![
            (
                Json::Text("a\n"),
                Json::List(vec![
                    Json::Null,
                    Json::Bool(true),
                    Json::Bool(false),
                    Json::Int(-12),
                    Json::Float(0.5),
                    Json::Float(1e-5),
                    Json::Float(1e16),
                    Json::Float(123.0),
                    Json::Text("é\u{1}"),
                ]),
            ),
            (Json::Text("b"), Json::Dict(vec![])),
        ]);
        let measure = |limit, depth| bounded_size(&mut &Tree, &value, limit, depth).unwrap();

        assert_eq!(measure(69, 2), Size::Measured(69));
        assert_eq!(measure(68, 2), Size::TooLarge);
        assert_eq!(measure(69, 1), Size::TooLarge);
        // Plain UTF-8, controls, a quote and a backslash across the size reader's blocks.
        let text =
            Json::Text("abcdefghijklmnopqrstuvwxyz01234é\t\"\\\u{1}abcdefghijklmnopqrstuvwxyz\nxy");
        assert_eq!(
            bounded_size(&mut &Tree, &text, 77, 1).unwrap(),
            Size::Measured(77)
        );
        assert_eq!(
            bounded_size(&mut &Tree, &text, 76, 1).unwrap(),
            Size::TooLarge
        );
        let unsupported = Json::List(vec![Json::Text("x"), Json::Set]);
        assert_eq!(
            bounded_size(&mut &Tree, &unsupported, 100, 1).unwrap(),
            Size::Unsupported
        );
    }
}
