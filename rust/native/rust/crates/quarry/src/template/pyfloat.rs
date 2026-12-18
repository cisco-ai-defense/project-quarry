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

//! Python's spellings of a float (S-E-64): `repr(float)`, which `str(float)` equals,
//! `json.dumps`, and orjson's (S-E-33), each from `zmij`'s shortest round-trip digits.

/// The significant digits and decimal exponent of `zmij`'s output, such as `1.5e-7`, `1e16`,
/// `0.0001` or `123.45`: digits d1d2... stand for d1.d2... x 10^exponent.
fn digits_exponent(value: f64) -> (String, i32) {
    let mut buffer = zmij::Buffer::new();
    let text = buffer.format(value).trim_start_matches('-');
    let (mantissa, exponent) = match text.find(['e', 'E']) {
        Some(at) => (&text[..at], text[at + 1..].parse::<i32>().unwrap_or(0)),
        None => (text, 0),
    };
    let (integer, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let all = format!("{integer}{fraction}");
    let lead = all.len() - all.trim_start_matches('0').len();
    let digits = all.trim_start_matches('0').trim_end_matches('0').to_owned();
    let width = |n: usize| i32::try_from(n).unwrap_or(i32::MAX);
    let exponent = exponent + width(integer.len()) - 1 - width(lead);
    (
        if digits.is_empty() {
            "0".to_owned()
        } else {
            digits
        },
        exponent,
    )
}

/// A finite non-zero float in positional form from 10^`low` up to below 10^16, otherwise
/// scientific; `pad` writes the exponent with at least two digits, as Python does.
fn spelled(value: f64, low: i32, pad: bool) -> String {
    let sign = if value.is_sign_negative() { "-" } else { "" };
    let (digits, exponent) = digits_exponent(value);
    if !(low..16).contains(&exponent) {
        let mantissa = if digits.len() == 1 {
            digits
        } else {
            format!("{}.{}", &digits[..1], &digits[1..])
        };
        let magnitude = exponent.unsigned_abs();
        let written = if pad {
            format!("{magnitude:02}")
        } else {
            magnitude.to_string()
        };
        let mark = if exponent < 0 { '-' } else { '+' };
        format!("{sign}{mantissa}e{mark}{written}")
    } else if exponent >= 0 {
        let point = usize::try_from(exponent).unwrap_or(0) + 1;
        if digits.len() <= point {
            format!("{sign}{digits}{}.0", "0".repeat(point - digits.len()))
        } else {
            format!("{sign}{}.{}", &digits[..point], &digits[point..])
        }
    } else {
        let zeros = usize::try_from(-exponent - 1).unwrap_or(0);
        format!("{sign}0.{}{digits}", "0".repeat(zeros))
    }
}

/// `repr(value)`: the shortest digits that round-trip, positional from 1e-4 up to 1e16,
/// otherwise scientific with a signed exponent of at least two digits.
#[must_use]
pub fn repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.into();
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .into();
    }
    spelled(value, -4, true)
}

/// `json.dumps(value)` with `allow_nan=True`: `repr`, except NaN and the infinities.
#[must_use]
pub fn json(value: f64) -> String {
    if value.is_nan() {
        "NaN".into()
    } else if value.is_infinite() {
        if value > 0.0 { "Infinity" } else { "-Infinity" }.into()
    } else {
        repr(value)
    }
}

/// orjson's spelling of a finite float: positional from 1e-5 up to 1e16, otherwise scientific
/// with an unpadded signed exponent (`1e-7`, `1e+16`); `None` for NaN and the infinities,
/// which orjson writes as `null`.
#[must_use]
pub fn orjson(value: f64) -> Option<String> {
    if !value.is_finite() {
        return None;
    }
    if value == 0.0 {
        return Some(
            if value.is_sign_negative() {
                "-0.0"
            } else {
                "0.0"
            }
            .into(),
        );
    }
    Some(spelled(value, -5, false))
}
