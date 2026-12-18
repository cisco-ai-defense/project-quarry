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

//! Compares deadline arithmetic, admission and reply timeliness with the fixture verdicts.
//! This test reads the timing and admission rows.

use std::time::{Duration, Instant};

use serde_json::{Value as Json, json};

use super::call_policy::fits;
use super::dispatch::on_time;
use crate::foundation::deadlines::{Deadlines, PhaseDeadline, ScopeDeadline};
use crate::foundation::fault::StopKind;

const ROWS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/deadlines.jsonl"
));
const VERDICTS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/deadline-verdicts.jsonl"
));

/// Milliseconds from the origin, or `None` for null, a missing field or `"max"`.
fn millis(spec: &Json, field: &str) -> Option<u64> {
    spec.get(field).and_then(Json::as_u64)
}

/// A duration the clock cannot count stands for `"max"`.
fn duration(spec: &Json, field: &str) -> Option<Duration> {
    match spec.get(field) {
        Some(Json::String(max)) if max == "max" => Some(Duration::MAX),
        _ => millis(spec, field).map(Duration::from_millis),
    }
}

fn stop(kind: StopKind) -> &'static str {
    match kind {
        StopKind::RuleTimeout => "rule_timeout",
        StopKind::InspectionDeadline => "inspection_deadline",
        StopKind::ExploreBudget => "explore_budget",
        other => panic!("not a time stop: {other:?}"),
    }
}

fn judge(origin: Instant, spec: &Json) -> Json {
    let at = |field: &str| millis(spec, field).map(|ms| origin + Duration::from_millis(ms));
    let ms = |instant: Option<Instant>| instant.map(|i| (i - origin).as_millis());
    let start = at("start").unwrap_or(origin);
    let deadlines = Deadlines::new(
        start,
        at("inspection"),
        duration(spec, "rule_timeout"),
        duration(spec, "explore"),
    );
    match spec["kind"].as_str().unwrap() {
        "binding" => deadlines.bindings.map_or(Json::Null, |scope| {
            json!([ms(Some(scope.at)), stop(scope.kind)])
        }),
        "explore" => deadlines
            .explore(at("now").unwrap())
            .map_or(Json::Null, |scope| {
                json!([ms(Some(scope.at)), stop(scope.kind)])
            }),
        "split" => {
            let evidence = at("evidence").map(|at| ScopeDeadline {
                at,
                kind: StopKind::ExploreBudget,
            });
            deadlines
                .split_completion(evidence)
                .map_or(Json::Null, |(cut, fault)| {
                    assert_eq!(fault.stop_kind, Some(StopKind::ExploreBudget), "split stop");
                    let rule_cut = fault.message.contains("rule deadline");
                    json!([ms(Some(cut)), rule_cut])
                })
        }
        "operation" => {
            let phase = match spec.get("explore_at") {
                Some(_) => PhaseDeadline::Explore(at("explore_at")),
                None => PhaseDeadline::Verdict,
            };
            let op = deadlines.operation(
                at("now").unwrap(),
                phase,
                spec["in_process"].as_bool().unwrap(),
            );
            let retry = match (op.cut, at("retry_at")) {
                (Some(cut), Some(retry)) => json!(cut.prevents_retry(retry.into())),
                _ => Json::Null,
            };
            json!([
                ms(op.at),
                ms(op.reader),
                stop(op.kind),
                op.cut.is_some(),
                retry
            ])
        }
        "admit" => {
            #[expect(clippy::cast_precision_loss, reason = "corpus estimates are small")]
            let estimate = millis(spec, "estimate").unwrap() as f64;
            json!(fits(estimate, at("cutoff").unwrap(), at("now").unwrap()))
        }
        "timely" => json!(on_time(
            at("cutoff"),
            at("finished").unwrap(),
            spec["past_deadline"].as_bool().unwrap(),
            at("now"),
        )),
        "fold" => Json::Null,
        kind => panic!("unknown deadline kind {kind}"),
    }
}

#[test]
fn deadlines_agree_with_lean() {
    let origin = Instant::now();
    let rows: Vec<Json> = ROWS
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let verdicts: Vec<Json> = VERDICTS
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(rows.len(), verdicts.len(), "one Lean verdict per row");
    let mut checked = 0;
    for (row, verdict) in rows.iter().zip(&verdicts) {
        assert_eq!(row["id"], verdict[0], "verdicts follow the corpus order");
        let spec = &row["deadline"];
        if spec["kind"] == "fold" {
            continue;
        }
        assert_eq!(judge(origin, spec), verdict[1], "{}", row["id"]);
        checked += 1;
    }
    assert!(checked > 40, "the referee checked {checked} rows");
}
