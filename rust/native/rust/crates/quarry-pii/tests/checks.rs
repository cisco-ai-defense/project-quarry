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

//! Every generated text must produce the expected `valid` decision for each check.

use serde::Deserialize;
use std::collections::BTreeMap;

const CASES: &str = include_str!("fixtures/checks.json");

#[derive(Deserialize)]
struct Case {
    text: String,
    accepts: BTreeMap<String, bool>,
}

#[test]
fn each_check_accepts_what_python_accepts() {
    let cases: Vec<Case> = serde_json::from_str(CASES).expect("the fixture is JSON");
    assert!(cases.len() > 2000);
    // Miri samples every 64th case to limit runtime. Normal tests run the complete table.
    let step = if cfg!(miri) { 64 } else { 1 };
    let mut differences = Vec::new();
    for case in cases.iter().step_by(step) {
        for (name, accepts) in &case.accepts {
            let check = quarry_pii::check(name).expect("every recorded check is ported");
            if check(&case.text) != *accepts {
                differences.push(format!("{name}({:?}): Python {accepts}", case.text));
            }
        }
    }
    assert!(
        differences.is_empty(),
        "{} differences:\n{}",
        differences.len(),
        differences.join("\n")
    );
}

#[test]
fn email_check_handles_long_punycode_labels_without_quadratic_decode() {
    // Valid canonical RFC 3492 Punycode for 30,000 distinct non-ASCII code points (0x100..).
    // No public suffix label can be this long, so decoding/re-encoding must not run O(L^2).
    const BASE: u32 = 36;
    const T_MIN: u32 = 1;
    const T_MAX: u32 = 26;
    const SKEW: u32 = 38;
    const DAMP: u32 = 700;

    let mut label = String::from("user@a.xn--");
    let mut bias = 72u32;
    for h in 0u32..30_000 {
        let delta = if h == 0 { 0x100 - 128 } else { h + 1 };
        let mut q = delta;
        let mut k = BASE;
        loop {
            let t = if k <= bias {
                T_MIN
            } else if k >= bias + T_MAX {
                T_MAX
            } else {
                k - bias
            };
            if q < t {
                break;
            }
            let d = u8::try_from(t + (q - t) % (BASE - t)).expect("punycode digit");
            label.push(char::from(if d < 26 { b'a' + d } else { b'0' + (d - 26) }));
            q = (q - t) / (BASE - t);
            k += BASE;
        }
        let q_digit = u8::try_from(q).expect("punycode digit");
        label.push(char::from(if q_digit < 26 {
            b'a' + q_digit
        } else {
            b'0' + (q_digit - 26)
        }));
        let mut d = if h == 0 { delta / DAMP } else { delta / 2 };
        d += d / (h + 1);
        let mut ak = 0u32;
        while d > ((BASE - T_MIN) * T_MAX) / 2 {
            d /= BASE - T_MIN;
            ak += BASE;
        }
        bias = ak + (((BASE - T_MIN + 1) * d) / (d + SKEW));
    }

    let check = quarry_pii::check("email").expect("email check");
    assert!(!check(&label));
    // Also exercise wildcard suffix (`*.ck`) with an oversized `xn--` second-level label.
    let under_wildcard = format!("{label}.ck");
    assert!(check(&under_wildcard));
}
