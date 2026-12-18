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

//! Numbers (S-A-1 to S-A-5, S-A-8): exact integers of any size, finite binary64 floats, exact
//! comparison between them, and their texts as Python writes them.

use std::cmp::Ordering;
use std::fmt::Write as _;

/// The default `CPython` diagnostic for converting a decimal integer with too many digits.
pub(crate) fn decimal_digit_limit(digits: usize) -> Option<String> {
    const LIMIT: usize = 4300;
    (digits > LIMIT).then(|| {
        format!(
            "Exceeds the limit ({LIMIT} digits) for integer string conversion: value has {digits} digits; use sys.set_int_max_str_digits() to increase the limit"
        )
    })
}

/// An exact integer: an `i64` when it fits, otherwise a big integer, so equal values have one
/// representation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Int {
    /// A value in `i64`'s range.
    Small(i64),
    /// A value outside it.
    Big(Big),
}

/// The magnitude and sign of an integer outside `i64`'s range: base 10^9 limbs, least
/// significant first, with no leading zero limb.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Big {
    negative: bool,
    limbs: Vec<u32>,
}

const BASE: u64 = 1_000_000_000;
const BASE_I128: i128 = 1_000_000_000;

impl Int {
    /// The integer written in decimal: an optional `-` and ASCII digits.
    ///
    /// # Panics
    ///
    /// Never: nine ASCII digits always fit a limb.
    #[must_use]
    pub fn parse(text: &str) -> Option<Int> {
        let (negative, digits) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text),
        };
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        if let Ok(value) = text.parse::<i64>() {
            return Some(Int::Small(value));
        }
        let mut limbs = Vec::with_capacity(digits.len() / 9 + 1);
        let mut end = digits.len();
        while end > 0 {
            let start = end.saturating_sub(9);
            limbs.push(
                digits[start..end]
                    .parse::<u32>()
                    .expect("nine ASCII digits fit u32"),
            );
            end = start;
        }
        Some(Int::from_limbs(negative, limbs))
    }

    /// The integer of magnitude `words` (base 2^64, least significant first) and sign
    /// `negative`, for a value read in binary, such as a Python integer past the interpreter's
    /// decimal digit limit (S-A-2). It takes time quadratic in the number of words.
    ///
    /// # Panics
    ///
    /// Never: each limb is a remainder modulo 10^9, which fits `u32`.
    #[must_use]
    pub fn from_words(negative: bool, words: &[u64]) -> Int {
        let mut limbs: Vec<u32> = Vec::with_capacity(words.len() * 64 / 29 + 1);
        for word in words.iter().rev() {
            let mut carry = u128::from(*word);
            for limb in &mut limbs {
                let value = (u128::from(*limb) << 64) + carry;
                *limb = u32::try_from(value % u128::from(BASE)).expect("a limb is below 10^9");
                carry = value / u128::from(BASE);
            }
            while carry > 0 {
                limbs.push(u32::try_from(carry % u128::from(BASE)).expect("a limb is below 10^9"));
                carry /= u128::from(BASE);
            }
        }
        Int::from_limbs(negative, limbs)
    }

    fn from_limbs(negative: bool, mut limbs: Vec<u32>) -> Int {
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        if limbs.len() <= 3 {
            let mut magnitude: i128 = 0;
            for limb in limbs.iter().rev() {
                magnitude = magnitude * BASE_I128 + i128::from(*limb);
            }
            let value = if negative { -magnitude } else { magnitude };
            if let Ok(small) = i64::try_from(value) {
                return Int::Small(small);
            }
        }
        Int::Big(Big { negative, limbs })
    }

    fn parts(&self) -> (bool, Vec<u32>) {
        match self {
            Int::Small(value) => {
                let mut magnitude = value.unsigned_abs();
                let mut limbs = Vec::new();
                while magnitude > 0 {
                    limbs.push(u32::try_from(magnitude % BASE).expect("a limb is below 10^9"));
                    magnitude /= BASE;
                }
                (*value < 0, limbs)
            }
            Int::Big(big) => (big.negative, big.limbs.clone()),
        }
    }

    /// Heap storage of this integer's limbs.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        match self {
            Self::Small(_) => 0,
            Self::Big(value) => value.limbs.capacity() * std::mem::size_of::<u32>(),
        }
    }

    /// The exact unsigned word when this integer fits one.
    #[must_use]
    pub fn to_u64(&self) -> Option<u64> {
        match self {
            Int::Small(value) => u64::try_from(*value).ok(),
            Int::Big(big) if !big.negative && big.limbs.len() <= 3 => {
                big.limbs.iter().rev().try_fold(0u64, |number, &limb| {
                    number.checked_mul(BASE)?.checked_add(u64::from(limb))
                })
            }
            Int::Big(_) => None,
        }
    }

    /// Whether the value is below zero.
    #[must_use]
    pub fn is_negative(&self) -> bool {
        match self {
            Int::Small(value) => *value < 0,
            Int::Big(big) => big.negative,
        }
    }

    /// The exact sum (S-A-5).
    #[must_use]
    pub fn add(&self, other: &Int) -> Int {
        if let (Int::Small(a), Int::Small(b)) = (self, other)
            && let Some(sum) = a.checked_add(*b)
        {
            return Int::Small(sum);
        }
        let (a_negative, a) = self.parts();
        let (b_negative, b) = other.parts();
        if a_negative == b_negative {
            return Int::from_limbs(a_negative, add_magnitudes(&a, &b));
        }
        match compare_magnitudes(&a, &b) {
            Ordering::Equal => Int::Small(0),
            Ordering::Greater => Int::from_limbs(a_negative, subtract_magnitudes(&a, &b)),
            Ordering::Less => Int::from_limbs(b_negative, subtract_magnitudes(&b, &a)),
        }
    }

    /// The exact difference (S-A-5).
    #[must_use]
    pub fn sub(&self, other: &Int) -> Int {
        self.add(&other.neg())
    }

    /// The exact negation.
    #[must_use]
    pub fn neg(&self) -> Int {
        match self {
            Int::Small(value) => {
                if let Some(negated) = value.checked_neg() {
                    Int::Small(negated)
                } else {
                    let (_, limbs) = self.parts();
                    Int::from_limbs(false, limbs)
                }
            }
            Int::Big(big) => Int::from_limbs(!big.negative, big.limbs.clone()),
        }
    }

    /// The exact product (S-A-5).
    ///
    /// # Panics
    ///
    /// Never: every limb stays below 10^9.
    #[must_use]
    pub fn mul(&self, other: &Int) -> Int {
        if let (Int::Small(a), Int::Small(b)) = (self, other)
            && let Some(product) = a.checked_mul(*b)
        {
            return Int::Small(product);
        }
        let (a_negative, a) = self.parts();
        let (b_negative, b) = other.parts();
        let mut out = vec![0u64; a.len() + b.len()];
        for (i, x) in a.iter().enumerate() {
            let mut carry = 0u64;
            for (j, y) in b.iter().enumerate() {
                let cell = out[i + j] + u64::from(*x) * u64::from(*y) + carry;
                out[i + j] = cell % BASE;
                carry = cell / BASE;
            }
            let mut k = i + b.len();
            while carry > 0 {
                let cell = out[k] + carry;
                out[k] = cell % BASE;
                carry = cell / BASE;
                k += 1;
            }
        }
        let limbs = out
            .into_iter()
            .map(|limb| u32::try_from(limb).expect("a limb is below 10^9"))
            .collect();
        Int::from_limbs(a_negative != b_negative, limbs)
    }

    /// The integer's text: decimal digits, with `-` for a negative value (S-A-8).
    #[must_use]
    pub fn text(&self) -> String {
        match self {
            Int::Small(value) => value.to_string(),
            Int::Big(big) => {
                let mut out = String::new();
                if big.negative {
                    out.push('-');
                }
                let mut limbs = big.limbs.iter().rev();
                if let Some(first) = limbs.next() {
                    let _ = write!(out, "{first}");
                }
                for limb in limbs {
                    let _ = write!(out, "{limb:09}");
                }
                out
            }
        }
    }

    /// The exact value of an integral, finite float.
    fn of_integral_float(value: f64) -> Int {
        debug_assert!(value.is_finite() && value.fract() == 0.0);
        if value.abs() < 9.0e18 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "an integral float below 9e18 in magnitude is exactly an i64"
            )]
            return Int::Small(value as i64);
        }
        let bits = value.to_bits();
        let exponent = i32::try_from((bits >> 52) & 0x7ff).expect("eleven bits fit i32") - 1075;
        let mantissa = (bits & ((1 << 52) - 1)) | (1 << 52);
        // An integral value this large has a non-negative binary exponent.
        let mut result = Int::Small(i64::try_from(mantissa).expect("53 bits fit i64"));
        let mut remaining = exponent;
        while remaining > 0 {
            let step = remaining.min(30);
            result = result.mul(&Int::Small(1 << step));
            remaining -= step;
        }
        if value < 0.0 { result.neg() } else { result }
    }

    /// The nearest float, for arithmetic with a float operand.
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "the nearest float is the intent"
        )]
        match self {
            Int::Small(value) => *value as f64,
            Int::Big(_) => self.text().parse::<f64>().unwrap_or(f64::INFINITY),
        }
    }
}

impl Ord for Int {
    fn cmp(&self, other: &Int) -> Ordering {
        if let (Int::Small(a), Int::Small(b)) = (self, other) {
            return a.cmp(b);
        }
        let (a_negative, a) = self.parts();
        let (b_negative, b) = other.parts();
        match (a_negative, b_negative) {
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
            (false, false) => compare_magnitudes(&a, &b),
            (true, true) => compare_magnitudes(&b, &a),
        }
    }
}

impl PartialOrd for Int {
    fn partial_cmp(&self, other: &Int) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn compare_magnitudes(a: &[u32], b: &[u32]) -> Ordering {
    a.len()
        .cmp(&b.len())
        .then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

fn add_magnitudes(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len().max(b.len()) + 1);
    let mut carry = 0u64;
    for i in 0..a.len().max(b.len()) {
        let sum = u64::from(*a.get(i).unwrap_or(&0)) + u64::from(*b.get(i).unwrap_or(&0)) + carry;
        out.push(u32::try_from(sum % BASE).expect("a limb is below 10^9"));
        carry = sum / BASE;
    }
    if carry > 0 {
        out.push(u32::try_from(carry).expect("a carry is below 10^9"));
    }
    out
}

/// `a - b` for magnitudes with `a >= b`.
fn subtract_magnitudes(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0i64;
    for (i, limb) in a.iter().enumerate() {
        let mut cell = i64::from(*limb) - i64::from(*b.get(i).unwrap_or(&0)) - borrow;
        borrow = 0;
        if cell < 0 {
            cell += i64::try_from(BASE).expect("10^9 fits i64");
            borrow = 1;
        }
        out.push(u32::try_from(cell).expect("a limb is below 10^9"));
    }
    out
}

/// A number: an exact integer or a finite float (S-A-1).
#[derive(Clone, Debug)]
pub enum Number {
    /// An integer.
    Int(Int),
    /// A finite binary64 float.
    Float(f64),
}

impl Number {
    /// The exact order of two numbers (S-A-4): an integer is never rounded to a float.
    ///
    /// # Panics
    ///
    /// When a float is not finite, which no number of the language is.
    #[must_use]
    pub fn compare(&self, other: &Number) -> Ordering {
        match (self, other) {
            (Number::Int(a), Number::Int(b)) => a.cmp(b),
            (Number::Float(a), Number::Float(b)) => a.partial_cmp(b).expect("floats are finite"),
            (Number::Int(a), Number::Float(b)) => compare_int_float(a, *b),
            (Number::Float(a), Number::Int(b)) => compare_int_float(b, *a).reverse(),
        }
    }

    /// The number's text (S-A-8).
    #[must_use]
    pub fn text(&self) -> String {
        match self {
            Number::Int(value) => value.text(),
            Number::Float(value) => float_text(*value),
        }
    }
}

/// The exact order of an integer and a finite float.
#[expect(
    clippy::float_cmp,
    reason = "an integral float is the exact comparison S-A-4 needs"
)]
fn compare_int_float(int: &Int, float: f64) -> Ordering {
    let floor = float.floor();
    match int.cmp(&Int::of_integral_float(floor)) {
        order @ (Ordering::Less | Ordering::Greater) => order,
        Ordering::Equal if float == floor => Ordering::Equal,
        Ordering::Equal => Ordering::Less,
    }
}

/// A finite float's text as Python's `repr` writes it (S-A-8): the shortest decimal that reads
/// back as the same float, the nearest such decimal when two are equally short, by `zmij`.
/// Uses positional notation with at least one fractional digit when the decimal
/// exponent is from -4 to 15, otherwise in exponent form with a sign and two or more digits.
///
/// # Panics
///
/// Never: `zmij` writes a decimal mantissa and an optional decimal exponent.
#[must_use]
pub fn float_text(value: f64) -> String {
    let mut buffer = zmij::Buffer::new();
    let written = buffer.format(value);
    let (sign, written) = match written.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", written),
    };
    let (mantissa, shift) = match written.split_once('e') {
        Some((mantissa, exponent)) => (
            mantissa,
            exponent
                .parse::<i32>()
                .expect("`zmij` writes a decimal exponent"),
        ),
        None => (written, 0),
    };
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    // The significant digits, and the decimal exponent of the first one.
    let all = format!("{whole}{fraction}");
    let leading = all.len() - all.trim_start_matches('0').len();
    let digits = all.trim_start_matches('0').trim_end_matches('0');
    let (digits, exponent) = if digits.is_empty() {
        ("0".to_owned(), 0)
    } else {
        let point = i32::try_from(whole.len()).expect("a short mantissa") + shift;
        (
            digits.to_owned(),
            point - 1 - i32::try_from(leading).expect("a short mantissa"),
        )
    };
    let mut out = String::from(sign);
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        if point <= 0 {
            out.push_str("0.");
            for _ in 0..-point {
                out.push('0');
            }
            out.push_str(&digits);
        } else {
            let point = usize::try_from(point).expect("the point is positive");
            if digits.len() <= point {
                out.push_str(&digits);
                for _ in digits.len()..point {
                    out.push('0');
                }
                out.push_str(".0");
            } else {
                out.push_str(&digits[..point]);
                out.push('.');
                out.push_str(&digits[point..]);
            }
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let _ = write!(
            out,
            "e{}{:02}",
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int(text: &str) -> Int {
        Int::parse(text).unwrap()
    }

    #[test]
    fn integers_are_exact() {
        let big = int("123456789012345678901234567890");
        assert_eq!(big.text(), "123456789012345678901234567890");
        assert_eq!(int("-0"), Int::Small(0));
        let max = int("9223372036854775807");
        assert_eq!(max.mul(&Int::Small(2)).text(), "18446744073709551614");
        assert_eq!(max.mul(&Int::Small(2)).sub(&max).sub(&max), Int::Small(0));
        assert!(int("-99999999999999999999") < int("-99999999999999999998"));
        assert_eq!(
            int("-9223372036854775808").neg().text(),
            "9223372036854775808"
        );
    }

    #[test]
    fn integers_compare_exactly_with_floats() {
        let n = |text: &str| Number::Int(int(text));
        assert_eq!(
            n("100000000000000000000").compare(&Number::Float(1e20)),
            Ordering::Equal
        );
        assert_eq!(
            n("9007199254740993").compare(&Number::Float(9_007_199_254_740_992.0)),
            Ordering::Greater
        );
        assert_eq!(n("0").compare(&Number::Float(-0.0)), Ordering::Equal);
        assert_eq!(n("1").compare(&Number::Float(1.5)), Ordering::Less);
        assert_eq!(n("-2").compare(&Number::Float(-1.5)), Ordering::Less);
        assert_eq!(n("-1").compare(&Number::Float(-1.5)), Ordering::Greater);
    }

    #[test]
    fn floats_render_as_python_repr() {
        for (value, text) in [
            (1e16, "1e+16"),
            (1e-5, "1e-05"),
            (100.0, "100.0"),
            (-0.0, "-0.0"),
            (0.0001, "0.0001"),
            (1.0, "1.0"),
            (0.1, "0.1"),
            (1.234_567_890_123_456_8e17, "1.2345678901234568e+17"),
            (1e15, "1000000000000000.0"),
            (0.300_000_000_000_000_04, "0.30000000000000004"),
            (1.5e-7, "1.5e-07"),
            // Two shortest decimals read back as this float; Python writes the nearer, and on
            // a tie the even one.
            (1e15 + 0.25, "1000000000000000.2"),
            (5e-324, "5e-324"),
            (9_007_199_254_740_992.0, "9007199254740992.0"),
            (2.5e-5, "2.5e-05"),
            (123_456_789_012_345.67, "123456789012345.67"),
        ] {
            assert_eq!(float_text(value), text);
        }
    }
}
