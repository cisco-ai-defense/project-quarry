// Copyright 2026 Cisco Systems, Inc. and its affiliates
// SPDX-License-Identifier: Apache-2.0

//! Differential tests for the development semantics document and Lean referees.

use crate::foundation::failure_type::FailureType;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::Arc;

use serde_json::{Value as FixtureValue, json};

use super::{alias, environment, run_with, texts, user, verdict};
use crate::eval::effects::{Fake, Request};
use crate::eval::tests::boolean_generator::{
    Cond, Rng, WORDS, generate, opaque_score, render, rule,
};
use crate::eval::{Plan, RuleOutcome, Scan, ScanOutcome, Truth, scan};
use crate::foundation::fault::Fault;
use crate::load::{Finder, Section, Source, load};
use crate::services::conversation::{Input, Limits};
use crate::services::json::Json;
use crate::services::span::Span;
use crate::services::value::Value;

const TOOL_ARGUMENTS: &str = r#"{"messages": [
    {"role": "user", "content": "hello world"},
    {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "sample", "arguments": "{\"a\": {\"b\": 1}}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "r1"},
    {"role": "assistant", "content": null, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "sample", "arguments": "{\"a\": 2}"}}]},
    {"role": "tool", "tool_call_id": "c2", "content": "r2"}]}"#;

type BooleanCase<'a> = (
    &'a str,
    &'a str,
    &'a str,
    usize,
    &'a str,
    Option<&'a [&'a str]>,
);

fn assert_boolean_cases(cases: &[BooleanCase<'_>]) {
    for &(name, condition, input, max_nesting_depth, expected, sent) in cases {
        let source = format!("rule \"{name}\"\n{condition}");
        let limits = Limits {
            max_nesting_depth,
            ..Limits::default()
        };
        let result = run_with(&source, input, &limits, &BTreeMap::new(), 0.9);
        assert_eq!(verdict(&result.outcomes[name]), expected, "{name}");
        if let Some(sent) = sent {
            assert_eq!(result.sent, sent, "{name}");
        }
    }
}

#[test]
fn boolean_evaluation_handles_model_and_input_failures() {
    let limits = Limits::default();
    let baseline = user(&["hello world"]);
    assert_boolean_cases(&[
        (
            "invalid_model_output",
            r#"condition:
    model("bad").classify(messages) > 0.5
"#,
            &baseline,
            limits.max_nesting_depth,
            "failure invalid_output",
            Some(&["bad"]),
        ),
        (
            "true_disjunction_masks_failure",
            r#"condition:
    model("bad").classify(messages) > 0.5 or model("hi").classify(messages) > 0.5
"#,
            &baseline,
            limits.max_nesting_depth,
            "match",
            Some(&["bad", "hi"]),
        ),
        (
            "false_conjunction_masks_failure",
            r#"condition:
    model("bad").classify(messages) > 0.5 and model("lo").classify(messages) > 0.5
"#,
            &baseline,
            limits.max_nesting_depth,
            "no match",
            Some(&["bad", "lo"]),
        ),
        (
            "disjunction_continues_after_failure",
            r#"condition:
    model("lo").classify(messages) > 0.5 or model("bad").classify(messages) > 0.5 or model("hi").classify(messages) > 0.5
"#,
            &baseline,
            limits.max_nesting_depth,
            "match",
            Some(&["lo", "bad", "hi"]),
        ),
        (
            "negation_preserves_failure",
            r#"condition:
    not model("bad").classify(messages) > 0.5
"#,
            &baseline,
            limits.max_nesting_depth,
            "failure invalid_output",
            Some(&["bad"]),
        ),
        (
            "matching_item_masks_invalid_input",
            r"condition:
    any c in tool_calls where c.arguments.a = 2
",
            TOOL_ARGUMENTS,
            1,
            "match",
            None,
        ),
        (
            "false_item_masks_invalid_input",
            r"condition:
    all c in tool_calls where c.arguments.a = 1
",
            TOOL_ARGUMENTS,
            1,
            "no match",
            None,
        ),
        (
            "invalid_input_without_matching_item",
            r"condition:
    any c in tool_calls where c.arguments.a = 3
",
            TOOL_ARGUMENTS,
            1,
            "failure invalid_input",
            None,
        ),
    ]);
}

#[test]
fn boolean_evaluation_preserves_verdicts_and_model_call_order() {
    let limits = Limits::default();
    let baseline = user(&["hello world"]);
    let quantified = user(&["ok0", "ok1", "bad2", "ok3", "ok4"]);
    assert_boolean_cases(&[
        (
            "impossible_string_count",
            r#"strings:
    $a = "hello"
    $b = "world"
condition: 3 of ($a, $b) in messages[0].content
"#,
            &baseline,
            limits.max_nesting_depth,
            "no match",
            None,
        ),
        (
            "comprehension_reports_invalid_input",
            r"condition:
    len([c for c in tool_calls if c.arguments.a = 2]) >= 1
",
            TOOL_ARGUMENTS,
            1,
            "failure invalid_input",
            None,
        ),
        (
            "leftmost_failure_wins",
            r#"condition:
    model("bad2").classify(messages) > 0.5 or model("bad").classify(messages) > 0.5
"#,
            &baseline,
            limits.max_nesting_depth,
            "failure provider_error",
            Some(&["bad2", "bad"]),
        ),
        (
            "local_true_branch_avoids_model",
            r#"condition:
    model("lo").classify(messages) > 0.5 or messages[-1].content contains "hello"
"#,
            &baseline,
            limits.max_nesting_depth,
            "match",
            Some(&[]),
        ),
        (
            "conjunction_stops_at_false_branch",
            r#"condition:
    (messages[0].content contains "x" or model("lo").classify(messages) > 0.5)
    and (messages[0].content contains "y" or model("hi").classify(messages) > 0.5)
"#,
            &baseline,
            limits.max_nesting_depth,
            "no match",
            Some(&["lo"]),
        ),
        (
            "disjunction_stops_at_true_branch",
            r#"condition:
    model("hi").classify(messages) > 0.5 or model("bad").classify(messages) > 0.5
"#,
            &baseline,
            limits.max_nesting_depth,
            "match",
            Some(&["hi"]),
        ),
        (
            "local_false_filter_avoids_model",
            r#"condition:
    model("hi").classify(messages) > 0.5 and messages[-1].content contains "zzz"
"#,
            &baseline,
            limits.max_nesting_depth,
            "no match",
            Some(&[]),
        ),
        (
            "quantifier_stops_after_deciding_item",
            r#"condition:
    any m in user_messages where model("k").classify(m) > 0.5
"#,
            &quantified,
            limits.max_nesting_depth,
            "match",
            Some(&["ok0", "ok1", "bad2"]),
        ),
    ]);
}

const REFEREE_CASES: usize = 2049;
const CORPUS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
type ModelCall = (String, usize);

#[derive(serde::Deserialize, serde::Serialize)]
struct RefereeCase {
    source: String,
    users: Vec<String>,
    cond: FixtureValue,
    answers: Vec<FixtureValue>,
    calls: Vec<Option<ModelCall>>,
}

fn opaque_truth(value: bool) -> FixtureValue {
    if value { json!(["t"]) } else { json!(["f"]) }
}

impl RefereeCase {
    fn check(&mut self, result: FixtureValue, call: Option<ModelCall>) -> FixtureValue {
        let id = self.answers.len();
        self.answers.push(result);
        self.calls.push(call);
        json!(id)
    }

    fn children<'a>(
        &mut self,
        op: &str,
        parts: impl IntoIterator<Item = (&'a Cond, Option<usize>)>,
        path: &mut Vec<usize>,
    ) -> FixtureValue {
        let mut tree = vec![json!(op)];
        for (position, (child, item)) in parts.into_iter().enumerate() {
            path.push(position);
            tree.push(self.encode(child, item, path));
            path.pop();
        }
        json!(tree)
    }

    fn encode(&mut self, cond: &Cond, item: Option<usize>, path: &mut Vec<usize>) -> FixtureValue {
        match cond {
            Cond::Paid(alias, index) => {
                let subject = index.or(item).expect("a subject");
                let Some(text) = self.users.get(subject) else {
                    return self.check(opaque_truth(false), None);
                };
                let answer = match opaque_score(alias, text.contains('a')) {
                    Ok(score) => opaque_truth(score > 0.5),
                    Err(fault) => json!([
                        "e",
                        fault.is_stop(),
                        fault.failure_type.as_str(),
                        fault.message.as_ref(),
                        3,
                        path
                    ]),
                };
                self.check(answer, Some(((*alias).to_owned(), subject)))
            }
            Cond::Pure(index, word) => {
                let subject = index.or(item).expect("a subject");
                let answer = self
                    .users
                    .get(subject)
                    .is_some_and(|text| text.contains(word));
                self.check(opaque_truth(answer), None)
            }
            Cond::Not(inner) => json!(["not", self.encode(inner, item, path)]),
            Cond::And(parts) => self.children("and", parts.iter().map(|p| (p, item)), path),
            Cond::Or(parts) => self.children("or", parts.iter().map(|p| (p, item)), path),
            Cond::Any(body) => self.children(
                "any",
                (0..self.users.len()).map(|i| (body.as_ref(), Some(i))),
                path,
            ),
            Cond::All(body) => self.children(
                "all",
                (0..self.users.len()).map(|i| (body.as_ref(), Some(i))),
                path,
            ),
            Cond::Of(need, index) => {
                let subject = index.or(item).expect("a subject");
                // Direct string tests use the threshold even if the target is missing (S-D-29).
                let mut tree = vec![json!("of"), json!(need)];
                for word in WORDS {
                    let found = self
                        .users
                        .get(subject)
                        .is_some_and(|text| text.contains(word));
                    tree.push(self.check(opaque_truth(found), None));
                }
                json!(tree)
            }
        }
    }

    fn new(source: String, users: Vec<String>) -> Self {
        Self {
            source,
            users,
            cond: FixtureValue::Null,
            answers: Vec::new(),
            calls: Vec::new(),
        }
    }

    fn condition(cond: &Cond, users: Vec<String>) -> Self {
        let mut case = Self::new(rule("rule \"R\"", &render(cond)), users);
        case.cond = case.encode(cond, None, &mut Vec::new());
        case
    }

    fn group(need: usize, parts: &[Cond], users: Vec<String>) -> Self {
        let mut source = String::new();
        for (index, part) in parts.iter().enumerate() {
            let declaration =
                format!("private rule \"G{index}\"\nmetadata:\n    category = \"referee_group\"");
            writeln!(source, "{}", rule(&declaration, &render(part))).unwrap();
        }
        writeln!(
            source,
            "rule \"R\"\nimports:\n    grp = category \"referee_group\"\ncondition:\n    {need} of (grp)"
        )
        .unwrap();
        let mut case = Self::new(source, users);
        let mut tree = vec![json!("of"), json!(need)];
        for (index, part) in parts.iter().enumerate() {
            tree.push(case.encode(part, None, &mut vec![index]));
        }
        case.cond = json!(tree);
        case
    }
}

#[test]
#[ignore = "regenerates the checked-in input fixture"]
fn generate_lean_referee_corpus() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut output = String::new();
    for i in 0..REFEREE_CASES {
        let cond = match i {
            0 => Cond::Or(vec![
                Cond::Paid("bad", Some(0)),
                Cond::Paid("bad2", Some(0)),
            ]),
            1 => Cond::Or(vec![
                Cond::Paid("bad", Some(0)),
                Cond::Paid("r_unsupported", Some(0)),
            ]),
            2 => Cond::Or(vec![
                Cond::Paid("r_unsupported", Some(0)),
                Cond::Paid("r_stop", Some(0)),
            ]),
            _ => generate(&mut rng, 0, false),
        };
        let count = 1 + rng.below(3);
        let users = (0..count).map(|_| WORDS[rng.below(3)].to_owned()).collect();
        let case = match i {
            3 | 4 => {
                let op = if i == 3 { "any" } else { "all" };
                let condition =
                    format!("{op} m in assistant_messages where model(\"bad\").classify(m) > 0.5");
                let mut case = RefereeCase::new(rule("rule \"R\"", &condition), users);
                case.cond = json!([op]);
                case
            }
            5 => RefereeCase::group(
                2,
                &[
                    Cond::Paid("bad", Some(0)),
                    Cond::Paid("hi", Some(0)),
                    Cond::Paid("lo", Some(0)),
                ],
                users,
            ),
            2048 => {
                let mut case = RefereeCase::new(
                    "rule \"R\"\ncondition:\n    any m in user_messages where m.content contains_any []\n"
                        .to_owned(),
                    vec!["text".to_owned()],
                );
                case.cond = json!(["any", ["any"]]);
                case
            }
            _ => RefereeCase::condition(&cond, users),
        };
        writeln!(output, "{}", serde_json::to_string(&case).unwrap()).unwrap();
    }
    assert!(output.len() < 1024 * 1024, "the fixture exceeds 1 MiB");
    std::fs::write(format!("{CORPUS_DIR}/conditions.jsonl"), output).unwrap();
}

#[test]
fn lazy_evaluation_agrees_with_lean() {
    let inputs = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/conditions.jsonl"
    ));
    let verdicts = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/verdicts.jsonl"
    ));
    assert_eq!(inputs.lines().count(), REFEREE_CASES);
    assert_eq!(verdicts.lines().count(), REFEREE_CASES);
    let mut environment = environment();
    for alias in ["r_unsupported", "r_stop"] {
        environment
            .models
            .insert(alias.to_owned(), environment.models["bad"].clone());
    }
    for (case, (input, expected)) in inputs.lines().zip(verdicts.lines()).enumerate() {
        let fixture: RefereeCase = serde_json::from_str(input).unwrap();
        let (want, reads): (FixtureValue, Vec<usize>) = serde_json::from_str(expected).unwrap();
        let every: BTreeSet<&ModelCall> = reads
            .iter()
            .filter_map(|&id| fixture.calls[id].as_ref())
            .collect();
        let users: Vec<&str> = fixture.users.iter().map(String::as_str).collect();
        let sources = [Source {
            name: "inline:0".to_owned(),
            text: fixture.source.clone(),
        }];
        let policy = load(&sources, &environment)
            .unwrap_or_else(|error| panic!("case {case}: {error}\n{}", fixture.source));
        let plan = Plan::new(&policy);
        let rule = policy
            .declarations()
            .iter()
            .position(|d| d.name == "R")
            .unwrap();
        let effects = Fake::new(|request: &Request, input: &Input| {
            let has_a = texts(request, input).iter().any(|text| text.contains('a'));
            opaque_score(alias(request), has_a).map(Value::Float)
        });
        let input = Json::parse(&user(&users), false).unwrap();
        let outcome = scan(
            &Scan {
                policy: &policy,
                plan: &plan,
                sections: &BTreeMap::new(),
                limits: &Limits::default(),
                rules: &[rule],
                params: &BTreeMap::new(),
                budgets: &BTreeMap::new(),
                unconverted: &[],
            },
            &input,
            &effects,
        );
        let sent: BTreeSet<ModelCall> = effects
            .sent()
            .iter()
            .map(|request| {
                let Some(Value::Message(subject)) = request.arguments.first() else {
                    panic!("case {case}: expected a message argument");
                };
                (alias(request).to_owned(), *subject)
            })
            .collect();
        let ScanOutcome::Rules(outcomes) = outcome else {
            panic!("case {case}: the scan is invalid");
        };
        let got = match &outcomes[0] {
            RuleOutcome::Evaluated(result) => match &result.verdict {
                Truth::True => opaque_truth(true),
                Truth::False => opaque_truth(false),
                Truth::Unknown(reason) => json!([
                    "e",
                    reason.fault.is_stop(),
                    reason.fault.failure_type.as_str(),
                    reason.fault.message.as_ref()
                ]),
            },
            other => panic!("case {case}: {other:?}"),
        };
        assert_eq!(got, want, "case {case}: {} over {users:?}", fixture.source);
        assert!(
            sent.iter().all(|call| every.contains(call)),
            "case {case}: sent {sent:?}, eager checks {every:?}\n{}",
            fixture.source
        );
    }
}

// ----- Event order against the Lean referee --------------------------------------------------

const ORDER_DIAGNOSTIC_CASE: usize = 9;
const ORDER_EXAMPLES: usize = 18;
const ORDER_CASES: usize = ORDER_EXAMPLES + 96;

#[derive(serde::Deserialize, serde::Serialize)]
struct OrderCase {
    source: String,
    input: FixtureValue,
    order: FixtureValue,
    answers: Vec<(FixtureValue, u8, usize)>,
    calls: Vec<Option<ModelCall>>,
    sections: Vec<(String, usize)>,
    timeline: Option<Vec<usize>>,
}

impl OrderCase {
    fn new(messages: Vec<FixtureValue>) -> Self {
        Self {
            source: String::new(),
            input: json!({ "messages": FixtureValue::Array(messages) }),
            order: FixtureValue::Null,
            answers: Vec::new(),
            calls: Vec::new(),
            sections: Vec::new(),
            timeline: None,
        }
    }

    fn finish(mut self, condition: &str, order: FixtureValue) -> Self {
        self.source = rule("rule \"R\"", condition);
        self.order = order;
        self
    }

    fn check(&mut self, position: usize, value: FixtureValue, call: Option<ModelCall>) -> usize {
        let id = self.answers.len();
        let cost = match call.as_ref().map(|(alias, _)| alias.as_str()) {
            None => 0,
            Some("pi") => 2,
            Some(_) => 3,
        };
        self.answers.push((value, cost, position));
        self.calls.push(call);
        id
    }

    fn text_arm(&mut self, role: &str, word: &str) -> FixtureValue {
        let tests: Vec<_> = self.input["messages"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .filter(|(_, msg)| msg["role"] == role)
            .map(|(position, msg)| (position, msg["content"].as_str().unwrap().contains(word)))
            .collect();
        let tests: Vec<_> = tests
            .into_iter()
            .map(|(position, holds)| (position, self.check(position, opaque_truth(holds), None)))
            .collect();
        json!(["events", false, 0, tests])
    }

    fn paid_arm(
        &mut self,
        role: &str,
        alias: &str,
        rng: &mut Rng,
        errors: bool,
        gated: bool,
    ) -> FixtureValue {
        let positions: Vec<_> = self.input["messages"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .filter(|(_, msg)| msg["role"] == role)
            .map(|(position, msg)| (position, msg["content"].as_str().unwrap().contains("go")))
            .collect();
        let tests: Vec<_> = positions
            .into_iter()
            .map(|(position, gate)| {
                let value = if errors && rng.below(3) == 0 {
                    let kind = if rng.below(3) == 0 {
                        "unsupported"
                    } else {
                        "invalid_output"
                    };
                    json!([
                        "e",
                        false,
                        kind,
                        format!("{alias} at {position}"),
                        3,
                        [usize::from(alias == "hi")]
                    ])
                } else {
                    opaque_truth(rng.below(2) == 0)
                };
                let check = self.check(position, value, Some((alias.to_owned(), position)));
                let test = if gated {
                    let gate = self.check(position, opaque_truth(gate), None);
                    json!(["and", gate, check])
                } else {
                    json!(check)
                };
                (position, test)
            })
            .collect();
        json!(["events", false, 3, tests])
    }
}

fn sample_message(role: &str, content: &str) -> FixtureValue {
    json!({ "role": role, "content": content })
}

fn flow_tree(
    op: &str,
    bound: Option<u64>,
    left: FixtureValue,
    right: FixtureValue,
) -> FixtureValue {
    FixtureValue::Array(vec![
        json!(op),
        json!(bound),
        FixtureValue::Array(vec![left]),
        FixtureValue::Array(vec![right]),
    ])
}

fn order_case(rng: &mut Rng, row: usize) -> OrderCase {
    let messages = ["user", "assistant", "user", "assistant", "user"]
        .into_iter()
        .map(|role| {
            let text = ["go", "mark", "go mark", "other"][rng.below(4)];
            sample_message(role, text)
        })
        .collect();
    let mut case = OrderCase::new(messages);
    let (op, bound) = match row % 6 {
        0 => ("before", None),
        1 => ("after", None),
        2 => ("before", Some(1)),
        3 => ("after", Some(2)),
        4 => ("until", None),
        _ => ("before", Some(3)),
    };
    let spelling = match (op, bound) {
        ("before", Some(1)) => "right_before".to_owned(),
        (_, Some(n)) => format!("{op}(within: {n})"),
        _ => op.to_owned(),
    };
    let left_text = "user_said(\"mark\")";
    let right_text = "assistant_said(\"mark\")";
    let left_paid = "(any m in user_messages where model(\"m\").classify(m) > 0.5)";
    let left_gated = "(any m in user_messages where m.content contains \"go\" and model(\"m\").classify(m) > 0.5)";
    let right_paid = "(any m in assistant_messages where model(\"hi\").classify(m) > 0.5)";
    let pure_left = case.text_arm("user", "mark");
    let pure_right = case.text_arm("assistant", "mark");
    let (left, right, left_arm, right_arm) = match row / 6 % 6 {
        0 => (left_text, right_text, pure_left, pure_right),
        1 => (
            left_paid,
            right_text,
            case.paid_arm("user", "m", rng, true, false),
            pure_right,
        ),
        2 => (
            left_text,
            right_paid,
            pure_left,
            case.paid_arm("assistant", "hi", rng, true, false),
        ),
        3 => (
            left_gated,
            right_text,
            case.paid_arm("user", "m", rng, false, true),
            pure_right,
        ),
        4 => (
            left_paid,
            right_paid,
            case.paid_arm("user", "m", rng, false, false),
            case.paid_arm("assistant", "hi", rng, false, false),
        ),
        _ => {
            let paid = case.paid_arm("user", "m", rng, true, false);
            let inner = flow_tree("before", None, paid, pure_right);
            let order = flow_tree(op, bound, json!(["nested", inner]), pure_left);
            let source = format!("({left_paid} before {right_text}) {spelling} {left_text}");
            return case.finish(&source, order);
        }
    };
    case.finish(
        &format!("{left} {spelling} {right}"),
        flow_tree(op, bound, left_arm, right_arm),
    )
}

fn order_diagnostic_case() -> OrderCase {
    let mut case = OrderCase::new(vec![json!({
        "role": "assistant", "content": "go",
        "tool_calls": [{"id": "c1", "type": "tool_use", "function": {"name": "read", "arguments": "{}"}}]
    })]);
    let yes = case.check(0, opaque_truth(true), None);
    let paid = case.check(
        0,
        json!(["e", false, "unsupported", "paid check failed", 3, [1]]),
        Some(("m".to_owned(), 0)),
    );
    let fault = case.check(
        1,
        json!(["e", false, "invalid_input", "Tool call 0 of the assistant message at index 0 has type 'tool_use'; a tool call's type must be 'function'", 0, [2]]),
        None,
    );
    let pure_arm = json!(["events", false, 0, [[0, yes]]]);
    let paid_arm = json!(["events", false, 3, [[0, paid]]]);
    let right = json!(["events", false, 0, [[1, fault]]]);
    case.finish(
        "(assistant_said(\"go\") or (any m in assistant_messages where model(\"m\").classify(m) > 0.5)) before (any c in tool_calls where c.name == \"read\")",
        json!(["before", null, [pure_arm, paid_arm], [right]]),
    )
}

fn order_examples(row: usize) -> OrderCase {
    if row == ORDER_DIAGNOSTIC_CASE {
        return order_diagnostic_case();
    }
    if row >= 11 {
        return order_review_example(row);
    }
    let tool_call = |id: &str, name: &str| json!({"id": id, "type": "function", "function": {"name": name, "arguments": "{}"}});
    let messages = vec![
        sample_message("user", "go"),
        json!({"role": "assistant", "content": "", "tool_calls": [tool_call("c1", "read")]}),
        json!({"role": "tool", "content": "ok", "tool_call_id": "c1"}),
        sample_message("user", "go"),
        json!({"role": "assistant", "content": "", "tool_calls": [tool_call("c2", "send")]}),
    ];
    let mut case = OrderCase::new(messages);
    let yes = case.check(0, opaque_truth(true), None);
    let no = case.check(0, opaque_truth(false), None);
    let read = case.check(2, opaque_truth(true), None);
    let send = case.check(6, opaque_truth(true), None);
    let read_arm = json!(["events", false, 0, [[2, read]]]);
    let send_arm = json!(["events", false, 0, [[6, send]]]);
    match row {
        0 => case.finish(
            "has_sequence(\"read\", \"send\")",
            json!(["sequence", 2, [[read, no], [no, send]]]),
        ),
        1 => case.finish(
            "has_sequence(\"send\", \"read\")",
            json!(["sequence", 2, [[no, read], [send, no]]]),
        ),
        2 => {
            let items: Vec<_> = [0, 4]
                .into_iter()
                .map(|position| {
                    let item = json!(["events", false, 0, [[position, yes]]]);
                    flow_tree("before", None, item, send_arm.clone())
                })
                .collect();
            case.finish("all m in user_messages where (m.content contains \"go\") before called_tool(\"send\")",
                json!(["all", items]))
        }
        3 => case.finish(
            "(any t in tools where t.name == \"read\") until called_tool(\"read\")",
            flow_tree("until", None, json!(["static", 0, no]), read_arm),
        ),
        4 => {
            let item = json!(["events", false, 0, [[3, yes]]]);
            case.finish("(any r in tool_responses where r.content == \"ok\") right_after called_tool(\"read\")",
                flow_tree("after", Some(1), item, read_arm))
        }
        5 => {
            let item = json!(["events", false, 0, [[3, yes]]]);
            let inner = flow_tree("before", Some(1), read_arm, item);
            case.finish("(called_tool(\"read\") right_before (any r in tool_responses where r.content == \"ok\")) before called_tool(\"send\")",
                flow_tree("before", None, json!(["nested", inner]), send_arm))
        }
        6..=8 => {
            case.sections.push(("memory.writes".to_owned(), 1));
            case.timeline = Some(vec![0, 1, 2, 7, 3, 4, 5, 6]);
            case.input["memory"] = json!({"writes": [{"id": "w1"}]});
            case.input["timeline"] = json!([
                {"message_index": 0}, {"message_index": 1}, {"tool_call_id": "c1"},
                {"input": "memory.writes", "id": "w1"}, {"message_index": 2},
                {"message_index": 3}, {"message_index": 4}, {"tool_call_id": "c2"}
            ]);
            let section = json!(["events", true, 0, [[7, yes]]]);
            match row {
                6 => case.finish("called_tool(\"read\") right_before (any w in memory.writes where w.id == \"w1\")",
                    flow_tree("before", Some(1), read_arm, section)),
                7 => {
                    let response = json!(["events", false, 0, [[3, yes]]]);
                    case.finish("(any r in tool_responses where r.content == \"ok\") right_after called_tool(\"read\")",
                        flow_tree("after", Some(1), response, read_arm))
                }
                _ => case.finish("(any t in tools where t.name == \"read\") until (any w in memory.writes where w.id == \"w1\")",
                    flow_tree("until", None, json!(["static", 0, no]), section)),
            }
        }
        10 => {
            let items: Vec<_> = [0, 4]
                .into_iter()
                .map(|position| {
                    let bound = json!(["events", false, 0, [[position, yes]]]);
                    let inner = flow_tree("before", None, bound, read_arm.clone());
                    (position, json!(["and", yes, ["flow", inner]]))
                })
                .collect();
            let arm = json!(["events", false, 0, items]);
            case.finish(
                "(any m in user_messages where m.content contains \"go\" and ((m.content contains \"go\") before called_tool(\"read\"))) before called_tool(\"send\")",
                flow_tree("before", None, arm, send_arm),
            )
        }
        _ => unreachable!(),
    }
}

fn order_review_example(row: usize) -> OrderCase {
    if row == 11 || row == 16 {
        let mut case = order_examples(if row == 11 { 6 } else { 7 });
        case.input["timeline"].as_array_mut().unwrap().swap(1, 2);
        case.timeline.as_mut().unwrap().swap(1, 2);
        return case;
    }
    if row == 17 {
        let mut case = OrderCase::new(vec![
            sample_message("user", "go"),
            sample_message("assistant", "ok"),
        ]);
        let left = case.text_arm("user", "go");
        let right = case.text_arm("assistant", "ok");
        return case.finish(
            "user_said(\"go\") before(within: 18446744073709551615) assistant_said(\"ok\")",
            flow_tree("before", Some(u64::MAX), left, right),
        );
    }
    let mut case = OrderCase::new(vec![
        sample_message("user", "start"),
        sample_message("assistant", "middle"),
        sample_message("user", "finish"),
        sample_message("assistant", "after"),
    ]);
    let finish = case.text_arm("user", "finish");
    let finder = "(any m in user_messages where len(model(\"pi\").spans(m)) > 0)";
    let classifier = "(any m in assistant_messages where model(\"hi\").classify(m) > 0.5)";
    let mut arm = |alias: &str, positions: [usize; 2], value: FixtureValue| {
        let cost = if alias == "pi" { 2 } else { 3 };
        let tests = positions.map(|pos| {
            (
                pos,
                case.check(pos, value.clone(), Some((alias.to_owned(), pos))),
            )
        });
        json!(["events", false, cost, tests])
    };
    let judge = arm("hi", [1, 3], opaque_truth(true));
    match row {
        12 | 13 => {
            let find = arm("pi", [0, 2], opaque_truth(row == 12));
            case.finish(
                &format!("({classifier} or {finder}) before user_said(\"finish\")"),
                json!(["before", null, [judge, find], [finish]]),
            )
        }
        14 => {
            let find = arm("pi", [0, 2], opaque_truth(true));
            let body = flow_tree("before", None, find, case.text_arm("assistant", "middle"));
            case.finish(
                &format!("({classifier} or ({finder} before assistant_said(\"middle\"))) right_before user_said(\"finish\")"),
                json!(["before", 1, [judge, ["nested", body]], [finish]]),
            )
        }
        15 => {
            let left = arm("m", [0, 2], opaque_truth(true));
            let body = flow_tree("after", None, judge, left);
            case.finish(
                &format!("({classifier} after (any m in user_messages where model(\"m\").classify(m) > 0.5)) right_before user_said(\"finish\")"),
                flow_tree("before", Some(1), json!(["nested", body]), finish),
            )
        }
        _ => unreachable!(),
    }
}

#[test]
#[ignore = "regenerates the checked-in event-order input fixture"]
fn generate_lean_order_corpus() {
    let mut rng = Rng(0xd1b5_4a32_d192_ed03);
    let mut output = String::new();
    for row in 0..ORDER_CASES {
        let case = if row < ORDER_EXAMPLES {
            order_examples(row)
        } else {
            order_case(&mut rng, row - ORDER_EXAMPLES)
        };
        writeln!(output, "{}", serde_json::to_string(&case).unwrap()).unwrap();
    }
    assert!(
        output.len() < 512 * 1024,
        "the order input fixture exceeds 512 KiB"
    );
    std::fs::write(format!("{CORPUS_DIR}/order.jsonl"), output).unwrap();
}

fn order_fault(answer: &[serde_json::Value]) -> Fault {
    use crate::foundation::fault::StopKind;

    let code = FailureType::registered(answer[2].as_str().unwrap());
    let message = answer[3].as_str().unwrap();
    if !answer[1].as_bool().unwrap() {
        return Fault::error(code, message);
    }
    let kind = match code {
        FailureType::RuleTimeout => StopKind::RuleTimeout,
        FailureType::MatchBudget => StopKind::MatchBudget,
        FailureType::Cancelled => StopKind::Cancelled,
        FailureType::ModelCallLimit => StopKind::ModelCallLimit,
        _ => panic!("unknown stop kind {code:?}"),
    };
    Fault::stop(kind, message)
}

fn scan_order_case(fixture: &OrderCase) -> (FixtureValue, Vec<ModelCall>) {
    let mut env = environment();
    env.models
        .get_mut("pi")
        .unwrap()
        .operations
        .insert("spans_unthresholded".to_owned());
    env.finders.insert(
        "pi".to_owned(),
        Finder {
            gates: false,
            one_at_a_time: true,
        },
    );
    env.inputs.extend(fixture.sections.iter().map(|(name, _)| {
        (
            name.clone(),
            Section {
                role: "user".to_owned(),
                ..Default::default()
            },
        )
    }));
    let policy = load(
        &[Source {
            name: "inline:0".to_owned(),
            text: fixture.source.clone(),
        }],
        &env,
    )
    .unwrap_or_else(|error| panic!("{error}\n{}", fixture.source));
    let plan = Plan::new(&policy);
    let effects = Fake::new(|request: &Request, _: &Input| {
        let call = order_call(request);
        let id = fixture
            .calls
            .iter()
            .position(|expected| expected.as_ref() == Some(&call))
            .unwrap_or_else(|| panic!("unexpected call {call:?} in {}", fixture.source));
        let answer = fixture.answers[id].0.as_array().unwrap();
        match answer[0].as_str().unwrap() {
            "t" if call.0 == "pi" => {
                let span = Span::new(call.1, "", 0, 1, None, None).unwrap();
                Ok(Value::List(Arc::from([Value::Span(Arc::new(span))])))
            }
            "f" if call.0 == "pi" => Ok(Value::List(Arc::from([]))),
            "t" => Ok(Value::Float(0.9)),
            "f" => Ok(Value::Float(0.1)),
            "e" => Err(order_fault(answer)),
            value => panic!("unknown opaque answer {value}"),
        }
    });
    let input = Json::parse(&fixture.input.to_string(), false).unwrap();
    let outcome = scan(
        &Scan {
            policy: &policy,
            plan: &plan,
            sections: &env.inputs,
            limits: &Limits::default(),
            rules: &[0],
            params: &BTreeMap::new(),
            budgets: &BTreeMap::new(),
            unconverted: &[],
        },
        &input,
        &effects,
    );
    let ScanOutcome::Rules(outcomes) = outcome else {
        panic!("invalid scan for {} over {}", fixture.source, fixture.input);
    };
    let encode_fault = |fault: &Fault| {
        json!([
            "e",
            fault.is_stop(),
            fault.failure_type.as_str(),
            fault.message.as_ref()
        ])
    };
    let verdict = match &outcomes[0] {
        RuleOutcome::Evaluated(result) => match &result.verdict {
            Truth::True => opaque_truth(true),
            Truth::False => opaque_truth(false),
            Truth::Unknown(reason) => encode_fault(&reason.fault),
        },
        RuleOutcome::Failed(fault) => encode_fault(fault),
        RuleOutcome::Skipped => panic!("unexpected skipped rule for {}", fixture.source),
    };
    (verdict, effects.sent().iter().map(order_call).collect())
}

fn order_call(request: &Request) -> ModelCall {
    let subject = match request.arguments.first() {
        Some(Value::Message(subject)) => *subject,
        Some(Value::List(items)) if let [Value::Message(subject)] = items.as_ref() => *subject,
        _ => panic!("expected a single message argument"),
    };
    (alias(request).to_owned(), subject)
}

#[test]
fn event_order_agrees_with_lean() {
    let inputs = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/order.jsonl"
    ));
    let verdicts = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/order-verdicts.jsonl"
    ));
    assert_eq!(inputs.lines().count(), ORDER_CASES);
    assert_eq!(verdicts.lines().count(), ORDER_CASES);
    let mut differences = Vec::new();
    for (row, (input, expected)) in inputs.lines().zip(verdicts.lines()).enumerate() {
        let fixture: OrderCase = serde_json::from_str(input).unwrap();
        let (want, reads, eager_verdict, eager): (FixtureValue, Vec<usize>, String, Vec<usize>) =
            serde_json::from_str(expected).unwrap();
        let collection: Vec<_> = fixture
            .calls
            .iter()
            .enumerate()
            .filter_map(|(id, call)| call.as_ref().map(|_| id))
            .collect();
        assert_eq!(
            eager.into_iter().collect::<BTreeSet<_>>(),
            collection.into_iter().collect(),
            "eager run must send each collection check in row {}",
            row + 1
        );
        let expected_calls: Vec<_> = reads
            .iter()
            .map(|&id| fixture.calls[id].clone().unwrap())
            .collect();
        let (got, calls) = scan_order_case(&fixture);
        assert_eq!(
            want[0].as_str(),
            Some(eager_verdict.as_str()),
            "verdict in row {}",
            row + 1
        );
        if row == ORDER_DIAGNOSTIC_CASE {
            // The terminal trace excludes the unused paid alternative's fault.
            use sha2::{Digest, Sha256};
            assert_eq!(
                <[u8; 32]>::from(Sha256::digest(input.as_bytes())),
                [
                    0xbf, 0xa0, 0x23, 0xbe, 0xec, 0x71, 0x22, 0x36, 0x6d, 0x08, 0x27, 0x45, 0xa1,
                    0x78, 0x1c, 0x45, 0x8d, 0x65, 0x6f, 0x2c, 0x9d, 0x2f, 0x91, 0x68, 0x12, 0x25,
                    0xc5, 0x79, 0xf1, 0xac, 0x53, 0x7b
                ]
            );
            assert_eq!(
                want,
                json!([
                    "e",
                    false,
                    "invalid_input",
                    "Tool call 0 of the assistant message at index 0 has type 'tool_use'; a tool call's type must be 'function'"
                ])
            );
            assert!(reads.is_empty(), "the pinned frontier sends no calls");
        }
        if got != want || calls != expected_calls {
            differences.push(format!(
                "row {}: expected {want} with calls {expected_calls:?}, got {got} with calls {calls:?}\n{}{}",
                row + 1, fixture.source, fixture.input
            ));
        }
    }
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}
