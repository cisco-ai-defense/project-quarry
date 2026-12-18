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

//! The phone and IBAN finders must return the expected ranges for every generated text.

use serde::Deserialize;
use std::collections::BTreeMap;

const CASES: &str = include_str!("fixtures/finders.json");

#[derive(Deserialize)]
struct Case {
    text: String,
    found: BTreeMap<String, Vec<(usize, usize)>>,
}

/// Byte ranges of `text` as code-point ranges, Python's offsets.
fn points(text: &str, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let point = |byte: usize| text[..byte].chars().count();
    ranges
        .iter()
        .map(|(start, end)| (point(*start), point(*end)))
        .collect()
}

#[test]
fn each_finder_finds_what_python_finds() {
    let cases: Vec<Case> = serde_json::from_str(CASES).expect("the fixture is JSON");
    assert!(cases.len() > 4000);
    let finders = quarry_pii::Finders::new();
    let step = if cfg!(miri) { 64 } else { 1 };
    let mut differences = Vec::new();
    // The replay finds what the fixture holds, so an empty run cannot pass.
    let (mut found, mut recorded) = (0, 0);
    for case in cases.iter().step_by(step) {
        for (name, expected) in &case.found {
            recorded += expected.len();
            let ranges = finders
                .find(name, &case.text, &mut || false)
                .expect("every recorded finder is ported")
                .expect("nothing stops the search");
            let ranges = points(&case.text, &ranges);
            found += ranges.len();
            if ranges != *expected {
                differences.push(format!(
                    "{name}({:?}): Python {expected:?}, Rust {ranges:?}",
                    case.text
                ));
            }
        }
    }
    assert!(
        differences.is_empty(),
        "{} differences:\n{}",
        differences.len(),
        differences.join("\n")
    );
    assert!(recorded > 0 && found == recorded, "{found} of {recorded}");
}

#[test]
fn a_stopped_search_ends_with_stopped() {
    let finders = quarry_pii::Finders::new();
    let text = "202-555-0145 DE89370400440532013000 ".repeat(400);
    for name in quarry_pii::TEXT_FINDERS {
        let mut asked = 0;
        let found = finders.find(name, &text, &mut || {
            asked += 1;
            asked == 2
        });
        assert_eq!(found, Some(Err(quarry_pii::Stopped)), "{name}");
        assert_eq!(asked, 2, "{name}");
    }
    assert_eq!(finders.find("email", "x@y.com", &mut || false), None);
}

#[test]
fn a_stopped_search_stops_inside_a_long_phone_candidate() {
    let finders = quarry_pii::Finders::new();
    // Total length is 65,602 (> WINDOW + MARGIN = 65,600), so `at = 0` enters
    // `extend_candidate` compaction and polls at byte 65,548. Without compaction polls, the
    // candidate returns `(0, 12)` and the next window `12 + 65,536 + 64 = 65,612 >= 65,602`
    // takes the fast path with zero polls, so only compaction can produce `Stopped`.
    for candidate_only in [
        format!("202-555-0145{}", ",".repeat(65_590)),
        format!("202-555-0145{}", "\u{00A0}".repeat(32_795)),
    ] {
        let mut asked = 0;
        let found = finders.find("phone_number", &candidate_only, &mut || {
            asked += 1;
            true
        });
        assert_eq!(found, Some(Err(quarry_pii::Stopped)));
        assert_eq!(asked, 1);
    }

    // Multiple short candidates terminated by `!` before a 200 KiB comma tail must stop at
    // `!` without rescanning the tail, and comma-separated candidates before a 1 MiB comma
    // tail must stop at the third separator run so only the last two candidates scan the tail.
    for (text, max_polls, label) in [
        (
            format!("{}{}", "1!".repeat(100), ",".repeat(200_000)),
            6,
            "!-delimited",
        ),
        (
            format!("{}{}", "1,".repeat(200), ",".repeat(1 << 20)),
            60,
            ",-delimited",
        ),
    ] {
        let mut asked = 0;
        assert_eq!(
            finders.find("phone_number", &text, &mut || {
                asked += 1;
                false
            }),
            Some(Ok(Vec::new())),
            "{label}"
        );
        assert!(
            asked <= max_polls,
            "{label} candidates rescanned comma tail ({asked} > {max_polls} polls)"
        );
    }

    // One PollBudget is shared across window search, lookahead, and consecutive short
    // candidates, so 100 chunks of ~130 KiB scanned poll ~198 times instead of once at step 64.
    let cross_stage = format!("1{}!", ",".repeat(65_000)).repeat(100);
    let mut asked = 0;
    assert_eq!(
        finders.find("phone_number", &cross_stage, &mut || {
            asked += 1;
            false
        }),
        Some(Ok(Vec::new()))
    );
    assert!(
        asked >= 190,
        "shared PollBudget should poll every 64 KiB across stages (got {asked})"
    );

    // Run consecutive-dash and long-whitespace candidates to completion and assert exact
    // total poll counts so removing polling from `inner_spaced_hyphens`, `skip_inner_space`,
    // or any later pass drops the count and fails.
    for (text, expected_polls, label) in [
        (format!("1{}1#", "-".repeat(140_000)), 17, "dashes"),
        (format!("1{}1#", " ".repeat(140_000)), 17, "spaces"),
    ] {
        let mut asked = 0;
        assert_eq!(
            finders.find("phone_number", &text, &mut || {
                asked += 1;
                false
            }),
            Some(Ok(Vec::new())),
            "{label}"
        );
        assert_eq!(asked, expected_polls, "{label}");

        // Also verify stopping on the last poll returns `Stopped`.
        let mut stop_asked = 0;
        assert_eq!(
            finders.find("phone_number", &text, &mut || {
                stop_asked += 1;
                stop_asked >= expected_polls
            }),
            Some(Err(quarry_pii::Stopped)),
            "{label} stop"
        );
        assert_eq!(stop_asked, expected_polls, "{label} stop");
    }
}

#[test]
fn a_long_phone_candidate_extracts_inner_numbers_linearly() {
    let finders = quarry_pii::Finders::new();
    let spaces = format!("202-555-0145{}ext 1", " ".repeat(200_000));
    assert_eq!(
        finders.find("phone_number", &spaces, &mut || false),
        Some(Ok(vec![(0, 12)]))
    );
    // Valid number sits inside the single 200 KB `" -"` candidate; inner_2 extracts it.
    let dashes = format!("202-555-0145{}1#", " -".repeat(100_000));
    assert_eq!(
        finders.find("phone_number", &dashes, &mut || false),
        Some(Ok(vec![(0, 12)]))
    );
    let long_dashes = format!("1{}1#", " -".repeat(100_000));
    assert_eq!(
        finders.find("phone_number", &long_dashes, &mut || false),
        Some(Ok(Vec::new()))
    );
    // 250-code-point Uzbek vanity number padded with Arabic-Indic zeros followed by `. /x1` or
    // `– /x1`: `second_number_start` trims to `. ` / `– ` (252 code points, over Lib::parse's
    // 250 limit), so only backtracking `\s*` on the trailing separator space emits `[0, 250)`.
    let mut padded = String::from("+");
    for _ in 0..11 {
        padded.push_str(&"٠".repeat(20));
        padded.push('\u{30fc}');
    }
    padded.push('٠');
    padded.push_str("xx\u{0669}\u{0669}8xx\u{30fc}\u{0669}\u{0669}1234567");
    assert_eq!(padded.chars().count(), 250);
    let padded_bytes = padded.len();
    for suffix in [". /x1", "– /x1"] {
        let text = format!("{padded}{suffix}");
        assert_eq!(
            finders.find("phone_number", &text, &mut || false),
            Some(Ok(vec![(0, padded_bytes)])),
            "suffix={suffix:?}"
        );
    }
    // Inner-separator edge cases across inner_0..inner_5 (prefix "99" prevents whole-candidate match).
    for (text, expected) in [
        ("99//202-555-0145", vec![(4, 16)]),
        ("99 - -202-555-0145", vec![(5, 18)]),
        ("99 - -99 -202-555-0145", vec![(10, 22)]),
        ("99–202-555-0145", vec![(5, 17)]),
        ("99.  .202-555-0145", vec![(6, 18)]),
    ] {
        assert_eq!(
            finders.find("phone_number", text, &mut || false),
            Some(Ok(expected)),
            "{text}"
        );
    }
}
