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

//! Literal values as written: string escapes (S-D-3) and numbers (S-A-2, S-A-3).

use std::fmt;

/// Why a string literal has no text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// An escape decodes to a surrogate code point, which text cannot hold (S-D-3, C-48).
    Surrogate,
    /// Python's `literal_eval` rejects the literal, for example when it holds an unescaped
    /// line break or an escape past U+10FFFF.
    Invalid,
    /// The literal is not a quoted string.
    Malformed,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            DecodeError::Surrogate => "decodes to a lone surrogate, which no text holds",
            DecodeError::Invalid => "is not a valid escaped string literal",
            DecodeError::Malformed => "is not a string literal",
        })
    }
}

impl std::error::Error for DecodeError {}

/// The text a string literal's source writes, quotes included, as Python's `literal_eval`
/// reads it after keeping the backslash of every escape it does not know (S-D-3): `\\`,
/// `\"`, `\'`, `\a`, `\b`, `\f`, `\n`, `\r`, `\t`, `\v`, octal escapes, `\xHH`, `\uHHHH`,
/// `\UHHHHHHHH`, `\N{name}` and a backslash before a line break, which removes both.
///
/// # Errors
///
/// A [`DecodeError`] for a surrogate, an invalid escape, or a token that is not quoted.
pub fn decode_text(raw: &str) -> Result<String, DecodeError> {
    let inner = raw
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .ok_or(DecodeError::Malformed)?;
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars().peekable();
    while let Some(character) = chars.next() {
        if character != '\\' {
            if matches!(character, '\0' | '\r' | '\n') {
                return Err(DecodeError::Invalid);
            }
            out.push(character);
            continue;
        }
        let Some(next) = chars.next() else {
            out.push('\\');
            break;
        };
        match next {
            '\0' => return Err(DecodeError::Invalid),
            '\\' => out.push('\\'),
            '"' => out.push('"'),
            '\'' => out.push('\''),
            'a' => out.push('\u{7}'),
            'b' => out.push('\u{8}'),
            'f' => out.push('\u{c}'),
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            'v' => out.push('\u{b}'),
            '\n' => {}
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
            }
            '0'..='7' => {
                let mut value = next.to_digit(8).unwrap_or(0);
                for _ in 0..2 {
                    match chars.peek().and_then(|c| c.to_digit(8)) {
                        Some(digit) => {
                            value = value * 8 + digit;
                            chars.next();
                        }
                        None => break,
                    }
                }
                out.push(char::from_u32(value).ok_or(DecodeError::Surrogate)?);
            }
            'x' | 'u' | 'U' => {
                let count = match next {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                let lookahead: String = chars.clone().take(count).collect();
                if lookahead.len() == count && lookahead.chars().all(|c| c.is_ascii_hexdigit()) {
                    for _ in 0..count {
                        chars.next();
                    }
                    let value =
                        u32::from_str_radix(&lookahead, 16).map_err(|_| DecodeError::Malformed)?;
                    if value > 0x10_FFFF {
                        return Err(DecodeError::Invalid);
                    }
                    out.push(char::from_u32(value).ok_or(DecodeError::Surrogate)?);
                } else {
                    out.push('\\');
                    out.push(next);
                }
            }
            'N' => {
                if chars.next() != Some('{') {
                    return Err(DecodeError::Invalid);
                }
                let mut name = String::new();
                loop {
                    match chars.next() {
                        Some('}') => break,
                        Some(c) if c.is_ascii() && name.len() < 256 => name.push(c),
                        _ => return Err(DecodeError::Invalid),
                    }
                }
                out.push(unicode_names2::character(&name).ok_or(DecodeError::Invalid)?);
            }
            other => {
                out.push('\\');
                out.push(other);
            }
        }
    }
    Ok(out)
}

/// The text between a string literal's quotes, unchanged: a regex's pattern (S-D-3).
#[must_use]
pub fn raw_text(raw: &str) -> &str {
    raw.strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .unwrap_or(raw)
}

/// A number as written: an exact integer, or a float.
#[derive(Clone, Debug, PartialEq)]
pub enum Number {
    /// An integer, in canonical decimal (S-A-2).
    Integer(String),
    /// A float, the binary64 nearest its decimal value (S-A-3).
    Float(f64),
}

/// The number `raw` writes, with its sign.
#[must_use]
pub fn number(raw: &str, negative: bool) -> Option<Number> {
    if raw.chars().all(|c| c.is_ascii_digit()) && !raw.is_empty() {
        let digits = raw.trim_start_matches('0');
        let digits = if digits.is_empty() { "0" } else { digits };
        let sign = if negative && digits != "0" { "-" } else { "" };
        return Some(Number::Integer(format!("{sign}{digits}")));
    }
    let value: f64 = raw.parse().ok()?;
    if !value.is_finite() {
        return None;
    }
    Some(Number::Float(if negative { -value } else { value }))
}

/// The number `text` writes as a numeric literal of a rule: an optional `-`, then one
/// token of the lexer's `NUMBER` (`Lexer::number`), finite once lowered. `None` for any text
/// a rule cannot write as one number, such as `inf`, `+1` or `1e309`.
#[must_use]
pub fn number_literal(text: &str) -> Option<Number> {
    let (negative, raw) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let bytes = raw.as_bytes();
    let digits = |at: usize| {
        at + bytes[at..]
            .iter()
            .take_while(|byte| byte.is_ascii_digit())
            .count()
    };
    let exponent = |at: usize| {
        if !matches!(bytes.get(at), Some(b'e' | b'E')) {
            return at;
        }
        let sign = if matches!(bytes.get(at + 1), Some(b'+' | b'-')) {
            at + 2
        } else {
            at + 1
        };
        let end = digits(sign);
        if end > sign { end } else { at }
    };
    let integer = digits(0);
    let end = if bytes.get(integer) == Some(&b'.') && (integer > 0 || digits(1) > 1) {
        exponent(digits(integer + 1))
    } else {
        exponent(integer)
    };
    if end == 0 || end != bytes.len() {
        return None;
    }
    number(raw, negative)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_decode_as_python_reads_them() {
        assert_eq!(decode_text(r#""\x41é\n""#).unwrap(), "A\u{e9}\n");
        assert_eq!(decode_text(r#""\d""#).unwrap(), "\\d");
        assert_eq!(decode_text(r#""a\"b""#).unwrap(), "a\"b");
        assert_eq!(decode_text(r#""\ud800""#), Err(DecodeError::Surrogate));
        assert_eq!(decode_text(r#""\U00110000""#), Err(DecodeError::Invalid));
        assert_eq!(decode_text(r#""\x4""#).unwrap(), "\\x4");
        assert_eq!(raw_text(r#""\\d""#), "\\\\d");
    }

    #[test]
    fn numbers_are_exact_integers_or_floats() {
        assert_eq!(number("007", false), Some(Number::Integer("7".into())));
        assert_eq!(number("0", true), Some(Number::Integer("0".into())));
        assert_eq!(number("0.5", true), Some(Number::Float(-0.5)));
        assert_eq!(number("1e400", false), None);
        assert_eq!(number_literal("-2.5e1"), Some(Number::Float(-25.0)));
        for unwritable in ["1e309", "inf", "NaN", "+1", "1 ", ".", "1e", ""] {
            assert_eq!(number_literal(unwritable), None, "{unwritable}");
        }
    }
}
