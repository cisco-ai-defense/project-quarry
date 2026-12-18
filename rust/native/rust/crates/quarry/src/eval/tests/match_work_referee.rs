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

//! Compares the meter's `allowance` and `trace` results with the fixture verdicts
//! (S-B-33, S-B-34). Exact byte boundaries and
//! saturation need a controlled trace that a public scan cannot set up.

use serde_json::{Value as J, json};

use crate::eval::meter::{Budget, MatchMeter};

const ROWS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/match-work.jsonl"
));
const VERDICTS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/match-work-verdicts.jsonl"
));

fn field(spec: &J, name: &str, default: u64) -> u64 {
    spec.get(name)
        .map_or(default, |value| value.as_u64().unwrap())
}

fn number(value: &J) -> usize {
    usize::try_from(value.as_u64().unwrap()).unwrap()
}

fn judge(spec: &J) -> Option<J> {
    let budget = Budget {
        base: field(spec, "base_bytes", 1_048_576),
        per_char: field(spec, "bytes_per_char", 65_536),
        cap: field(spec, "cap_bytes", 1_099_511_627_776),
    };
    match spec["kind"].as_str().unwrap() {
        "allowance" => Some(json!(budget.allowance(number(&spec["chars"])))),
        "trace" => {
            let mut meter = MatchMeter::new(budget);
            let mut admitted = Vec::new();
            for event in spec["events"].as_array().unwrap() {
                let event = event.as_array().unwrap();
                match event[0].as_str().unwrap() {
                    "frame" => {
                        let frame = event[1].as_u64().map(|id| usize::try_from(id).unwrap());
                        meter.count_frame(frame, || number(&event[2]));
                    }
                    "search" => admitted.push(meter.reserve(number(&event[1]))),
                    other => panic!("unknown event {other}"),
                }
            }
            let report = meter.report(0);
            Some(json!([
                report.exceeded,
                report.spent_bytes,
                report.allowance_bytes,
                report.chars,
                report.calls,
                admitted
            ]))
        }
        "scan" => None,
        other => panic!("unknown match work kind {other}"),
    }
}

#[test]
fn match_work_traces_agree_with_lean() {
    let rows: Vec<J> = ROWS
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let verdicts: Vec<J> = VERDICTS
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(rows.len(), verdicts.len(), "one Lean verdict per row");
    let mut checked = 0;
    for (row, lean) in rows.iter().zip(&verdicts) {
        assert_eq!(row["id"], lean[0], "verdicts pair with rows");
        if let Some(got) = judge(&row["match_work"]) {
            assert_eq!(got, lean[1], "{}", row["id"]);
            checked += 1;
        }
    }
    assert!(checked >= 15, "the meter referee checked {checked} rows");
}
