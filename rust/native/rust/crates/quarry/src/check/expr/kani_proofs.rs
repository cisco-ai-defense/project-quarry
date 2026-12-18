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

use super::within_distance;

/// A short decimal bound is exact when positive and rejects zero.
#[kani::proof]
#[kani::unwind(10)]
fn within_integer_literal() {
    let digits: [u8; 8] = kani::any();
    let len: u8 = kani::any();
    kani::assume((1..=8).contains(&len));
    let digits = &digits[..usize::from(len)];
    kani::assume(digits.iter().all(u8::is_ascii_digit));

    let Ok(literal) = std::str::from_utf8(digits) else {
        panic!("decimal digits are valid UTF-8");
    };
    let expected = digits
        .iter()
        .fold(0, |value, &digit| value * 10 + u64::from(digit - b'0'));
    if expected == 0 {
        assert!(within_distance(literal).is_err());
    } else {
        assert!(within_distance(literal) == Ok(expected));
    }
    kani::cover!(expected == 0, "zero literal");
    kani::cover!(expected > 0, "positive literal");
}

/// A positive decimal bound is exact through the largest u64 and rejects overflow.
#[kani::proof]
#[kani::unwind(24)]
fn within_large_literals() {
    let digit: u8 = kani::any();
    kani::assume(digit <= 9);
    let mut literal = String::with_capacity(20);
    literal.push_str("1844674407370955161");
    literal.push(char::from(b'0' + digit));

    let prefix = 18_446_744_073_709_551_610_u64;
    if digit <= 5 {
        assert!(within_distance(&literal) == Ok(prefix + u64::from(digit)));
    } else {
        assert!(within_distance(&literal).is_err());
    }
    kani::cover!(digit < 5, "large literal below u64::MAX");
    kani::cover!(digit == 5, "literal equal to u64::MAX");
    kani::cover!(digit > 5, "large literal above u64::MAX");
    assert!(within_distance("184467440737095516150").is_err());
}
