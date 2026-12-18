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

//! The checks of `valid "name"` use Python 3.13's digit and IP address semantics and
//! match the DEA pattern as Python's `re` reads it. If Python would raise while validating
//! a value, the check drops the match.

use crate::tables::{self, DEA_FIRST, DEA_SECOND, DECIMAL, WORD, within};

/// `int(c)` of one character: its decimal value, for a Unicode decimal digit.
fn int(c: char) -> Option<u32> {
    tables::decimal(c)
}

fn isdigit(c: char) -> bool {
    tables::is_digit(c)
}

/// `pii_analyzer`'s `_normalize_number`: full-width digits made ASCII, then only the digits.
/// The full-width digits are decimal digits, so mapping them keeps their test and value.
fn digits(text: &str) -> Vec<char> {
    text.chars()
        .map(|c| match c {
            '\u{ff10}'..='\u{ff19}' => {
                char::from_u32(u32::from(c) - 0xff10 + u32::from('0')).expect("an ASCII digit")
            }
            other => other,
        })
        .filter(|c| isdigit(*c))
        .collect()
}

/// Presidio's `__sanitize_value`: `text` without each of `characters`.
fn without(text: &str, characters: &str) -> Vec<char> {
    text.chars().filter(|c| !characters.contains(*c)).collect()
}

/// `[int(c) for c in chars]`.
fn ints(chars: &[char]) -> Option<Vec<u32>> {
    chars.iter().map(|c| int(*c)).collect()
}

/// Every other item from the last, as Python's `items[-1::-2]`, or from the second last,
/// as `items[-2::-2]`.
fn from_end(items: &[u32], skip: usize) -> impl Iterator<Item = u32> + '_ {
    items.iter().rev().skip(skip).step_by(2).copied()
}

/// Presidio's `AbaRoutingRecognizer`: the ABA checksum of the first nine digits.
#[must_use]
pub fn aba_routing_number(text: &str) -> bool {
    let chars = without(text, "-");
    let weights = [3, 7, 1, 3, 7, 1, 3, 7, 1];
    let mut total = 0;
    for (index, weight) in weights.iter().enumerate() {
        let Some(value) = chars.get(index).and_then(|c| int(*c)) else {
            return false;
        };
        total += value * weight;
    }
    total.is_multiple_of(10)
}

/// `pii_analyzer`'s `CreditCardRecognizer`: the Luhn checksum of the match's digits.
#[must_use]
pub fn credit_card_number(text: &str) -> bool {
    let Some(values) = ints(&digits(text)) else {
        return false;
    };
    let mut total: u32 = from_end(&values, 0).sum();
    for digit in from_end(&values, 1) {
        total += (digit * 2)
            .to_string()
            .chars()
            .map(|c| c as u32 - '0' as u32)
            .sum::<u32>();
    }
    total.is_multiple_of(10)
}

/// Presidio's `EmailRecognizer`: tldextract finds a domain with a public suffix.
#[must_use]
pub fn email(text: &str) -> bool {
    crate::email::has_fqdn(text)
}

/// Presidio's `IpRecognizer`: Python's `ipaddress` reads the match as an address.
#[must_use]
pub fn ip_address(text: &str) -> bool {
    !text.contains('/') && (ipv4(text) || ipv6(text))
}

fn ipv4(text: &str) -> bool {
    let octets: Vec<&str> = text.split('.').collect();
    !text.is_empty()
        && octets.len() == 4
        && octets.iter().all(|octet| {
            !octet.is_empty()
                && octet.bytes().all(|b| b.is_ascii_digit())
                && octet.len() <= 3
                && (*octet == "0" || !octet.starts_with('0'))
                && octet.parse::<u32>().is_ok_and(|value| value <= 255)
        })
}

fn ipv6(text: &str) -> bool {
    let (address, scope) = match text.split_once('%') {
        Some((address, scope)) => (address, Some(scope)),
        None => (text, None),
    };
    if scope.is_some_and(|scope| scope.is_empty() || scope.contains('%')) {
        return false;
    }
    if address.is_empty() || address.chars().count() > 45 {
        return false;
    }
    let mut parts: Vec<String> = address.splitn(10, ':').map(str::to_owned).collect();
    if parts.len() < 3 {
        return false;
    }
    if let Some(last) = parts.pop_if(|last| last.contains('.')) {
        if !ipv4(&last) {
            return false;
        }
        let value = last.split('.').fold(0u32, |value, octet| {
            (value << 8) | octet.parse::<u32>().expect("checked")
        });
        parts.push(format!("{:x}", (value >> 16) & 0xffff));
        parts.push(format!("{:x}", value & 0xffff));
    }
    if parts.len() > 9 {
        return false;
    }
    let mut skip = None;
    for (index, part) in parts.iter().enumerate().take(parts.len() - 1).skip(1) {
        if part.is_empty() {
            if skip.is_some() {
                return false;
            }
            skip = Some(index);
        }
    }
    let (high, low) = if let Some(skip) = skip {
        let mut high = skip;
        let mut low = parts.len() - skip - 1;
        if parts[0].is_empty() {
            high -= 1;
            if high > 0 {
                return false;
            }
        }
        if parts.last().is_some_and(String::is_empty) {
            low -= 1;
            if low > 0 {
                return false;
            }
        }
        if 8 < high + low + 1 {
            return false;
        }
        (high, low)
    } else {
        if parts.len() != 8 || parts[0].is_empty() || parts[7].is_empty() {
            return false;
        }
        (8, 0)
    };
    let hextet = |part: &String| {
        !part.is_empty() && part.len() <= 4 && part.bytes().all(|b| b.is_ascii_hexdigit())
    };
    parts[..high].iter().all(hextet) && parts[parts.len() - low..].iter().all(hextet)
}

/// `pii_analyzer`'s `ItDriverLicenseRecognizer`: the match holds a digit.
#[must_use]
pub fn it_drivers_license_number(text: &str) -> bool {
    text.chars().any(isdigit)
}

/// The prefecture codes of `pii_analyzer`'s `JpLicenseRecognizer.PREFECTURE_MAP`.
fn prefecture(code: u32) -> bool {
    matches!(code, 10..=14 | 20..=25 | 30 | 40..=55 | 60..=65 | 70..=74 | 80..=83 | 90..=97)
}

/// `pii_analyzer`'s `JpLicenseRecognizer`: twelve digits, a prefecture's code first and a
/// modulus 11 check digit eleventh.
#[must_use]
pub fn jp_drivers_license_number(text: &str) -> bool {
    let chars = digits(text);
    if chars.len() != 12 {
        return false;
    }
    let Some(values) = ints(&chars) else {
        return false;
    };
    if !prefecture(values[0] * 10 + values[1]) {
        return false;
    }
    let weighted: u32 = [5, 4, 3, 2, 7, 6, 5, 4, 3, 2]
        .iter()
        .zip(&values[..10])
        .map(|(weight, digit)| weight * digit)
        .sum();
    (11 - weighted % 11) % 10 == values[10]
}

/// `pii_analyzer`'s DEA certificate number pattern, matched at the start of `text` as
/// Python's `re` matches it with `IGNORECASE`: a registrant letter, a letter or `9`, seven
/// decimal digits, then a word boundary.
fn dea(text: &str) -> bool {
    let chars: Vec<char> = text.chars().take(10).collect();
    chars.len() >= 9
        && within(DEA_FIRST, chars[0])
        && (within(DEA_SECOND, chars[1]) || chars[1] == '9')
        && chars[2..9].iter().all(|c| within(DECIMAL, *c))
        && chars.get(9).is_none_or(|c| !within(WORD, *c))
}

/// `pii_analyzer`'s `MedicalLicenseRecognizer`: a DEA certificate number's check digit, or
/// an NPI number's Luhn checksum with the 80840 prefix.
#[must_use]
pub fn medical_license_number(text: &str) -> bool {
    if dea(text) {
        let chars = without(text, "- ");
        let Some(mut values) = ints(chars.get(2..).unwrap_or(&[])) else {
            return false;
        };
        let Some(check) = values.pop() else {
            return false;
        };
        let total = 2 * i64::from(from_end(&values, 0).sum::<u32>())
            + i64::from(from_end(&values, 1).sum::<u32>())
            - i64::from(check);
        return total.rem_euclid(10) == 0;
    }
    let prefixed = if text.starts_with("80840") {
        text.to_owned()
    } else {
        format!("80840{text}")
    };
    let Some(mut values) = ints(&without(&prefixed, "- ")) else {
        return false;
    };
    let Some(last) = values.pop() else {
        return false;
    };
    let mut total = last + from_end(&values, 1).sum::<u32>();
    let doubled: String = from_end(&values, 0)
        .map(|digit| (2 * digit).to_string())
        .collect();
    total += doubled.chars().map(|c| c as u32 - '0' as u32).sum::<u32>();
    total.is_multiple_of(10)
}

/// Presidio's `NhsRecognizer`: the NHS modulus 11 check of the match's digits.
#[must_use]
pub fn nhs_number(text: &str) -> bool {
    let mut total = 0;
    for (c, weight) in without(text, "- ").into_iter().zip((0..=10).rev()) {
        let Some(value) = int(c) else {
            return false;
        };
        total += value * weight;
    }
    total.is_multiple_of(11)
}

/// `pii_analyzer`'s `UaePassportRecognizer`: the match is not all digits.
#[must_use]
pub fn uae_passport_number(text: &str) -> bool {
    text.is_empty() || !text.chars().all(isdigit)
}

/// Presidio's `UsSsnRecognizer`: one kind of separator, not one digit repeated, no group of
/// zeros, and none of the sample numbers.
#[must_use]
pub fn us_ssn(text: &str) -> bool {
    let mut separators = Vec::new();
    for c in text.chars() {
        if ".- ".contains(c) && !separators.contains(&c) {
            separators.push(c);
        }
    }
    if separators.len() > 1 {
        return false;
    }
    let digits: Vec<char> = text.chars().filter(|c| isdigit(*c)).collect();
    if digits.iter().all(|c| *c == digits[0]) {
        return false;
    }
    let slice = |from: usize, to: usize| -> String {
        digits
            .get(from..to.min(digits.len()))
            .unwrap_or(&[])
            .iter()
            .collect()
    };
    if slice(3, 5) == "00" || slice(5, digits.len()) == "0000" {
        return false;
    }
    let all: String = digits.iter().collect();
    !["000", "666", "123456789", "98765432", "078051120"]
        .iter()
        .any(|prefix| all.starts_with(prefix))
}
