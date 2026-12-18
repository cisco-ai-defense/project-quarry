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

//! Tests Boolean order, match budgets, memoization, hoisting and bounded counts through
//! the public evaluator with fake effects. Under fixed outcomes, lazy evaluation gives
//! the same verdict as evaluating every check and sends a subset of the same effects.
//! The fixture verdicts come from Lean.

mod fixtures;

use crate::foundation::failure_type::FailureType;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::Arc;

use crate::eval::Plan;
use crate::eval::RuleOutcome;
use crate::eval::Scan;
use crate::eval::ScanOutcome;
use crate::eval::Truth;
use crate::eval::effects::{Effect, Fake, Request};
use crate::eval::meter::{Budget, BudgetReport};
use crate::eval::scan;
use crate::foundation::fault::Fault;
use crate::load::{Environment, Model, Policy, Source, Version, load};
use crate::services::conversation::{Input, Limits, Part};
use crate::services::json::Json;
use crate::services::value::Value;
use crate::services::work::{Work, measure};

const ALIASES: [&str; 10] = [
    "hi", "lo", "lo2", "k", "bad", "bad2", "slow", "pi", "m", "nan",
];

fn environment() -> Environment {
    let mut environment = Environment::empty(Version::parse("2.0.0a1").unwrap());
    let operations: BTreeSet<String> = ["score", "classify", "complete", "spans"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    for alias in ALIASES {
        environment.models.insert(
            alias.to_owned(),
            Model {
                operations: operations.clone(),
                response_schema: false,
                windowing: None,
                tokens: None,
            },
        );
    }
    environment
}

fn policy(text: &str) -> Policy {
    let sources = [Source {
        name: "inline:0".to_owned(),
        text: text.to_owned(),
    }];
    load(&sources, &environment()).unwrap_or_else(|error| panic!("{error}\n{text}"))
}

/// The texts of a request's first argument, a message or a messages value.
fn texts(request: &Request, input: &Input) -> Vec<String> {
    let Part::Present(chat) = &input.chat else {
        return Vec::new();
    };
    let content = |index: usize| {
        chat.messages[index]
            .content
            .as_ref()
            .map_or_else(|_| String::new(), |text| text.text.to_string())
    };
    match request.arguments.first() {
        Some(Value::Message(index)) => vec![content(*index)],
        Some(Value::List(items)) => items
            .iter()
            .filter_map(|item| match item {
                Value::Message(index) => Some(content(*index)),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn alias(request: &Request) -> &str {
    let Effect::Model { alias, .. } = &request.effect;
    alias
}

/// The fixture's replies (B-boolean.md, Test fixture), with `pi` and `m` answering `pi`.
fn reply(request: &Request, input: &Input, pi: f64) -> Result<Value, Fault> {
    let bad = texts(request, input)
        .iter()
        .any(|text| text.contains("bad"));
    match alias(request) {
        "hi" => Ok(Value::Float(0.9)),
        "lo" => Ok(Value::Float(0.1)),
        "lo2" => Ok(Value::Float(0.15)),
        "k" => Ok(Value::Float(if bad { 0.9 } else { 0.1 })),
        "bad" => Err(Fault::error(
            FailureType::InvalidOutput,
            "the reply is not a probability",
        )),
        "bad2" => Err(Fault::error(
            FailureType::ProviderError,
            "the provider failed",
        )),
        "pi" | "m" => Ok(Value::Float(pi)),
        "nan" => Ok(Value::Float(f64::NAN)),
        other => panic!("no reply for {other}"),
    }
}

/// How a sent call is listed: by alias, or by the text classified for `k`.
fn label(request: &Request, input: &Input) -> String {
    match alias(request) {
        "k" => texts(request, input).join(" "),
        other => other.to_owned(),
    }
}

struct Run {
    outcomes: BTreeMap<String, RuleOutcome>,
    sent: Vec<String>,
}

fn run_with(
    text: &str,
    input: &str,
    limits: &Limits,
    budgets: &BTreeMap<String, Budget>,
    pi: f64,
) -> Run {
    run_selected(text, input, limits, budgets, pi, None)
}

fn run_selected(
    text: &str,
    input: &str,
    limits: &Limits,
    budgets: &BTreeMap<String, Budget>,
    pi: f64,
    selected: Option<&str>,
) -> Run {
    let policy = policy(text);
    let plan = Plan::new(&policy);
    let rules: Vec<usize> = policy
        .declarations()
        .iter()
        .enumerate()
        .filter(|(_, declaration)| {
            declaration.is_public_rule() && selected.is_none_or(|name| declaration.name == name)
        })
        .map(|(index, _)| index)
        .collect();
    let budgets: BTreeMap<usize, Budget> = budgets
        .iter()
        .map(|(name, budget)| {
            let index = policy
                .declarations()
                .iter()
                .position(|declaration| &declaration.name == name)
                .expect("a budgeted rule exists");
            (index, *budget)
        })
        .collect();
    let params = BTreeMap::new();
    let sections = BTreeMap::new();
    let mut labels = Vec::new();
    let effects = Fake::new(|request: &Request, input: &Input| {
        labels.push(label(request, input));
        reply(request, input, pi)
    });
    let input = Json::parse(input, false).expect("the input is JSON");
    let outcome = scan(
        &Scan {
            policy: &policy,
            plan: &plan,
            sections: &sections,
            limits,
            rules: &rules,
            params: &params,
            budgets: &budgets,
            unconverted: &[],
        },
        &input,
        &effects,
    );
    let ScanOutcome::Rules(outcomes) = outcome else {
        panic!("the scan is invalid: {outcome:?}");
    };
    drop(effects);
    Run {
        outcomes: rules
            .iter()
            .map(|rule| policy.declarations()[*rule].name.clone())
            .zip(outcomes)
            .collect(),
        sent: labels,
    }
}

fn run(text: &str, input: &str) -> Run {
    run_with(text, input, &Limits::default(), &BTreeMap::new(), 0.9)
}

fn verdict(outcome: &RuleOutcome) -> String {
    match outcome {
        RuleOutcome::Skipped => "skipped".into(),
        RuleOutcome::Failed(fault) => format!("failure {}", fault.failure_type),
        RuleOutcome::Evaluated(result) => match &result.verdict {
            Truth::True => "match".into(),
            Truth::False => "no match".into(),
            Truth::Unknown(reason) => format!("failure {}", reason.fault.failure_type),
        },
    }
}

fn user(texts: &[&str]) -> String {
    let messages: Vec<String> = texts
        .iter()
        .map(|text| format!(r#"{{"role": "user", "content": "{text}"}}"#))
        .collect();
    format!(r#"{{"messages": [{}]}}"#, messages.join(", "))
}

const PACK_P: &str = r#"private rule "Flag"
metadata:
    category = "pi_flag"
condition: user_said("attack")

private rule "Allow"
metadata:
    category = "pi_allow"
condition: user_said("allowed")

private rule "Model"
condition:
    any msg in user_messages where model("pi").classify(msg) > 0.5

rule "PI"
imports:
    allow = category "pi_allow"
    flag = category "pi_flag"
    model = "Model"
metadata:
    firewall_rule_type = "PROMPT"
condition: not any of (allow) and (any of (flag) or model)
"#;

fn budget(base: u64) -> Budget {
    Budget {
        base,
        per_char: 0,
        cap: base,
    }
}

/// The report of `owner`'s budget after scanning `input` with `budgets`.
fn report_of(
    text: &str,
    input: &str,
    budgets: &BTreeMap<String, Budget>,
    owner: &str,
) -> BudgetReport {
    let result = run_with(text, input, &Limits::default(), budgets, 0.1);
    let RuleOutcome::Evaluated(rule) = &result.outcomes[owner] else {
        panic!("{owner} runs")
    };
    rule.budget
        .as_deref()
        .copied()
        .expect("a budgeted binding reports")
}

fn ample(owner: &str) -> BTreeMap<String, Budget> {
    BTreeMap::from([(owner.to_owned(), budget(u64::MAX))])
}

#[test]
fn a_projected_message_keeps_its_identity_when_the_host_reads_its_link() {
    let policy = policy(
        r#"rule "PI"
condition: model("m").classify(messages.strip()[-1]) > 0.5
"#,
    );
    let plan = Plan::new(&policy);
    let input = Json::parse(
        r#"{"messages":[
            {"role":"assistant","content":"","tool_calls":[
                {"type":"function","id":"run","function":{"name":"run","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"run","content":"ready"}]}"#,
        false,
    )
    .expect("the input is JSON");
    let host = Fake::new(|request: &Request, input: &Input| {
        let Some(Value::Built(selected)) = request.arguments.first() else {
            panic!("the classifier reads the selected message");
        };
        let Part::Present(chat) = &input.chat else {
            panic!("the classifier reads the conversation");
        };
        let Some(Value::DerivedCall(call)) = selected.answered_call(Some(chat)) else {
            panic!("the selected tool response answers its call");
        };
        let linked = call.response.as_ref().unwrap().as_ref().unwrap();
        // Resolving the call uses the entire edited collection. Its response should still
        // be the same message the sparse selection supplied to the classifier.
        Ok(Value::Float(if Arc::ptr_eq(selected, linked) {
            0.9
        } else {
            0.1
        }))
    });
    let outcome = scan(
        &Scan {
            policy: &policy,
            plan: &plan,
            sections: &BTreeMap::new(),
            limits: &Limits::default(),
            rules: &[0],
            params: &BTreeMap::new(),
            budgets: &BTreeMap::new(),
            unconverted: &[],
        },
        &input,
        &host,
    );
    let ScanOutcome::Rules(rules) = outcome else {
        panic!("the rule runs");
    };
    assert_eq!(verdict(&rules[0]), "match");
}

#[test]
fn a_filter_checks_the_replacement_limit_only_on_selected_messages() {
    let input = r#"{"messages":[
        {"role":"assistant","content":" keep ","tool_calls":[
            {"id":"c","type":"function","function":{"name":"run","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"c","content":"x"}]}"#;
    let limits = Limits {
        max_total_size: Some(300),
        ..Limits::default()
    };
    for (role, expected) in [("assistant", "match"), ("tool", "failure size_limit")] {
        let source = format!(
            r#"rule "R"
strings:
    $tag = "x"
condition:
    len([m for m in messages.replace($tag, "{}").strip()
        if m.role = "{role}" and m.content != ""]) = 1
"#,
            "z".repeat(310)
        );
        let result = run_with(&source, input, &limits, &BTreeMap::new(), 0.9);
        assert_eq!(verdict(&result.outcomes["R"]), expected, "{role}");
    }
}

fn expect_selected_replacements(
    rows: impl IntoIterator<Item = (&'static str, String, &'static str, &'static str)>,
) {
    let limits = Limits {
        max_total_size: Some(300),
        ..Limits::default()
    };
    let mut outcomes = Vec::new();
    for (row, condition, response, other) in rows {
        let source = format!(
            r#"rule "R"
strings:
    $tag = "x"
condition:
    {condition}
{other}"#
        );
        let input = format!(
            r#"{{"messages":[
            {{"role":"user","content":"xx"}},
            {{"role":"assistant","content":"keep","tool_calls":[
                {{"id":"c","type":"function","function":{{"name":"run","arguments":"{{}}"}}}}]}},
            {{"role":"tool","tool_call_id":"c","content":"{response}"}}]}}"#
        );
        let result = run_selected(&source, &input, &limits, &BTreeMap::new(), 0.9, Some("R"));
        outcomes.push((row, verdict(&result.outcomes["R"])));
    }
    assert!(
        outcomes.iter().all(|(_, verdict)| verdict == "match"),
        "{outcomes:?}"
    );
}

#[test]
fn replacement_reads_only_the_selected_messages_and_their_responses() {
    const UNRELATED: &str = r#"rule "Other"
condition: len(messages.tool_calls) > 0
"#;
    let expanded = "z".repeat(155);
    let filter = format!(
        r#"[m for m in messages.replace($tag, "{expanded}").strip() if m.role = "assistant"]"#
    );
    expect_selected_replacements([
        (
            "unselected reader",
            format!("len({filter}) = 1"),
            "xx",
            UNRELATED,
        ),
        (
            "independent link reader in the same rule",
            format!("len(messages.tool_calls) > 0 and len({filter}) = 1"),
            "xx",
            "",
        ),
        (
            "linked response",
            format!(r#"{filter}[0].tool_calls[0].response.content = "{expanded}""#),
            "x",
            "",
        ),
        (
            "a short-circuited link read",
            format!(
                r#"len([m for m in messages.replace($tag, "{expanded}")
                if m.role = "assistant" and (m.content = "keep"
                or m.tool_calls[0].response.content = "changed")]) = 1"#
            ),
            "xx",
            "",
        ),
        (
            "a link read from a tool-call binder",
            format!(
                r#"any c in messages.replace($tag, "{expanded}").assistant_messages.tool_calls
                where c.response.content = "{expanded}""#
            ),
            "x",
            "",
        ),
        (
            "a model reading call metadata",
            format!(r#"model("m").classify({filter}) > 0.5"#),
            "xx",
            "",
        ),
        (
            "any filter",
            format!(r#"any m in {filter} where m.content = "keep""#),
            "xx",
            "",
        ),
        (
            "all filter",
            format!(r#"all m in {filter} where m.content = "keep""#),
            "xx",
            "",
        ),
        (
            "filtered map",
            format!(
                r#"model("m").classify(message("user",
                join([m.content for m in messages.replace($tag, "{expanded}")
                if m.role = "assistant"], ""))) > 0.5"#
            ),
            "x",
            "",
        ),
    ]);
}

#[test]
fn replacement_preserves_the_reader_ordinals_through_views() {
    let expanded = "z".repeat(155);
    expect_selected_replacements([
        (
            "direct index",
            format!(r#"messages.replace($tag, "{expanded}")[1].content = "keep""#),
            "xx",
            "",
        ),
        (
            "direct slice",
            format!(r#"len(messages.replace($tag, "{expanded}")[1:2]) = 1"#),
            "xx",
            "",
        ),
        (
            "filter over a slice",
            format!(
                r#"len([m for m in messages.replace($tag, "{expanded}")[0:2]
                if m.role = "assistant"]) = 1"#
            ),
            "xx",
            "",
        ),
        (
            "renumbered selection",
            format!(
                r#"len([m for m in messages.replace($tag, "{expanded}")[1:].strip()
                if m.message_index = 0 and m.content = "keep"]) = 1"#
            ),
            "xx",
            "",
        ),
        (
            "any with a metadata gate",
            format!(
                r#"any m in messages.replace($tag, "{expanded}")
                where m.role = "assistant" and m.content = "keep""#
            ),
            "xx",
            "",
        ),
        (
            "all with a metadata gate",
            format!(
                r#"all m in messages.replace($tag, "{expanded}")
                where m.role != "assistant" or m.content = "keep""#
            ),
            "xx",
            "",
        ),
        (
            "conditional source",
            format!(
                r#"len([m for m in (messages.replace($tag, "{expanded}")[1:]
                if len(messages) > 0 else messages[0:0]).strip()
                if m.message_index = 0 and m.content = "keep"]) = 1"#
            ),
            "xx",
            "",
        ),
        (
            "shared crop under different ordinal views",
            format!(
                r#"len([m for m in messages.replace($tag, "{expanded}")[1:3]
                if m.message_index = 0]) = 0 and
                [m for m in messages.replace($tag, "{expanded}")[1:3].strip()
                if m.message_index = 0][0].tool_calls[0].response.content = "{expanded}""#
            ),
            "x",
            "",
        ),
    ]);
}

#[test]
fn replacement_does_not_decode_discarded_text() {
    let result = run(
        r#"rule "R"
strings:
    $tag = "x"
condition:
    [m for m in messages.replace($tag, "changed") if m.role = "assistant"][0:][0].content = "changed"
"#,
        r#"{"messages":[{"role":"user","content":"\ud800"},{"role":"assistant","content":"x"}]}"#,
    );
    assert_eq!(verdict(&result.outcomes["R"]), "match");
}

#[test]
fn a_crop_of_a_filter_decodes_only_its_retained_message() {
    let result = run(
        r#"rule "R"
strings:
    $tag = "x"
condition:
    [m for m in messages.replace($tag, "changed") if m.role = "assistant"][-1].content = "changed"
"#,
        r#"{"messages":[{"role":"assistant","content":"\ud800"},{"role":"assistant","content":"x"}]}"#,
    );
    assert_eq!(verdict(&result.outcomes["R"]), "match");
}

#[test]
fn a_conversation_rule_can_follow_links_in_its_replacement() {
    let result = run(
        r#"private value "View"
value: messages
rule "R"
imports:
    view = "View"
conversation: view.replace($tag, "changed").assistant_messages
strings:
    $tag = "x"
condition: messages[0].tool_calls[0].response.content = "changed"
"#,
        r#"{"messages":[{"role":"user","content":"\ud800"},
        {"role":"assistant","content":"keep","tool_calls":[
        {"id":"c","type":"function","function":{"name":"run","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"c","content":"x"}]}"#,
    );
    assert_eq!(verdict(&result.outcomes["R"]), "match");
}

#[test]
fn replacement_selection_reaches_role_fields_and_imported_values() {
    let input =
        r#"{"messages":[{"role":"user","content":"\ud800"},{"role":"assistant","content":"x"}]}"#;
    let mut outcomes = Vec::new();
    for (reader, source) in [
        (
            "role field",
            r#"rule "R"
strings:
    $tag = "x"
condition:
    messages.replace($tag, "changed").assistant_messages[0].content = "changed"
"#,
        ),
        (
            "imported value",
            r#"private value "View"
strings:
    $tag = "x"
value:
    messages.replace($tag, "changed")
rule "R"
imports:
    view = "View"
condition:
    [m for m in view if m.role = "assistant"][0].content = "changed"
"#,
        ),
    ] {
        let (row, actual) = (reader, verdict(&run(source, input).outcomes["R"]));
        outcomes.push((row, actual));
    }
    assert!(
        outcomes.iter().all(|(_, verdict)| verdict == "match"),
        "{outcomes:?}"
    );
}

#[test]
fn a_replacement_fold_does_not_read_past_its_deciding_item() {
    let input = r#"{"messages":[{"role":"assistant","content":"x"},{"role":"assistant","content":"\ud800"}]}"#;
    let replace = r#"messages.replace($tag, "changed")"#;
    let filtered = format!(r#"[n for n in {replace} if n.role = "assistant"]"#);
    let outcomes: Vec<_> = [
        ("any", replace, "=", "match"),
        ("all", replace, "!=", "no match"),
        ("any", filtered.as_str(), "=", "match"),
    ]
    .into_iter()
    .map(|(fold, collection, comparison, expected)| {
        let source = format!(
            r#"rule "R"
strings:
    $tag = "x"
condition:
    {fold} m in {collection}
        where m.role = "assistant" and m.content {comparison} "changed"
"#
        );
        (
            fold,
            collection,
            verdict(&run(&source, input).outcomes["R"]),
            expected,
        )
    })
    .collect();
    assert!(
        outcomes
            .iter()
            .all(|(_, _, actual, expected)| actual == expected),
        "{outcomes:?}"
    );
}

#[test]
fn a_nested_fold_charges_a_link_to_the_reader_that_owns_its_view() {
    let input = r#"{"messages":[{"role":"user","content":"other"},
        {"role":"assistant","content":"x","tool_calls":[
        {"id":"c","type":"function","function":{"name":"run","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"c","content":"x"}]}"#;
    let expanded = "z".repeat(155);
    let source = format!(
        r#"rule "R"
strings:
    $tag = "x"
condition:
    any m in messages.replace($tag, "{expanded}") where m.role = "assistant"
        and m.content = "{expanded}"
        and (any n in messages.replace($tag, "{expanded}") where n.role = "user"
            and m.tool_calls[0].response.content = "{expanded}")
"#
    );
    let limits = Limits {
        max_total_size: Some(300),
        ..Limits::default()
    };
    let actual = run_with(&source, input, &limits, &BTreeMap::new(), 0.9);
    assert_eq!(verdict(&actual.outcomes["R"]), "failure size_limit");
}

#[test]
fn independent_replacement_selections_keep_separate_allowances_in_a_frame() {
    let input = r#"{"messages":[{"role":"user","content":"x"},
        {"role":"assistant","content":"x"}]}"#;
    let expanded = "z".repeat(155);
    let source = format!(
        r#"private value "View"
value: messages
rule "R"
imports:
    view = "View"
conversation: view.replace($absent, "z")
strings:
    $absent = "absent"
    $tag = "x"
condition:
    len(messages.replace($tag, "{expanded}").assistant_messages) = 1 and
    len(messages.replace($tag, "{expanded}").user_messages) = 1
"#
    );
    let limits = Limits {
        max_total_size: Some(300),
        ..Limits::default()
    };
    let actual = run_with(&source, input, &limits, &BTreeMap::new(), 0.9);
    assert_eq!(verdict(&actual.outcomes["R"]), "match");
}

#[test]
fn a_replacement_fault_stops_copying_unreached_messages() {
    let source = format!(
        r#"rule "R"
strings:
    $tag = "x"
condition:
    len(messages.replace($tag, "{}")) > 0
"#,
        "z".repeat(301)
    );
    let limits = Limits {
        max_total_size: Some(300),
        ..Limits::default()
    };
    let input = user(&["x", "later"]);
    let (result, work) = measure(|| run_with(&source, &input, &limits, &BTreeMap::new(), 0.9));
    assert_eq!(verdict(&result.outcomes["R"]), "failure size_limit");
    assert_eq!(work.get(Work::DerivedMessage), 1);
}

#[test]
fn an_exhausted_budget_is_a_typed_stop_s_b_33() {
    // At allowance 0 the first signature is cut at its first timed call and the second at
    // its start: `not unknown and (unknown or true)` is unknown.
    let result = run_with(
        PACK_P,
        &user(&["attack allowed"]),
        &Limits::default(),
        &BTreeMap::from([("PI".to_owned(), budget(0))]),
        0.9,
    );
    let RuleOutcome::Evaluated(rule) = &result.outcomes["PI"] else {
        panic!("PI runs")
    };
    assert_eq!(verdict(&result.outcomes["PI"]), "failure match_budget");
    let report = rule
        .budget
        .as_deref()
        .copied()
        .expect("a budgeted binding reports");
    assert_eq!(report.cut, 2);
    assert!(report.exceeded);
    // The stop dominates, and the model still answered (it is not held to the budget).
    assert_eq!(result.sent, vec!["pi"]);
}

#[test]
fn the_allowance_grows_with_the_frames_the_signatures_read_s_b_34() {
    let long = "a".repeat(10_000);
    let budgets = BTreeMap::from([(
        "PI".to_owned(),
        Budget {
            base: 10,
            per_char: 3,
            cap: 50_000,
        },
    )]);
    let result = run_with(PACK_P, &user(&[&long]), &Limits::default(), &budgets, 0.1);
    let RuleOutcome::Evaluated(rule) = &result.outcomes["PI"] else {
        panic!("PI runs")
    };
    let report = rule.budget.as_deref().copied().expect("budgeted");
    // The scanned conversation is counted once, however many signatures read it.
    assert_eq!(report.chars, 10_000);
    assert_eq!(report.allowance_bytes, 30_010);
    assert!(!report.exceeded && report.cut == 0);
}

#[test]
fn a_spent_budget_cuts_a_signature_whichever_owner_computed_it_s_b_33() {
    // PI2 has no budget and computes the shared Flag verdict before PI reads it.
    let pi2 =
        "rule \"PI2\"\nimports:\n    flag = category \"pi_flag\"\ncondition: any of (flag)\n\n";
    let (flag, rest) = PACK_P.split_at(PACK_P.find("private rule \"Allow\"").expect("Allow"));
    let first = format!("{flag}{pi2}{rest}");
    let long = "a".repeat(10_000);
    let report = |text: &str, budget: Budget| {
        let budgets = BTreeMap::from([("PI".to_owned(), budget)]);
        let result = run_with(text, &user(&[&long]), &Limits::default(), &budgets, 0.1);
        let RuleOutcome::Evaluated(rule) = &result.outcomes["PI"] else {
            panic!("PI runs")
        };
        (
            verdict(&result.outcomes["PI"]),
            rule.budget.as_deref().copied().expect("budgeted"),
        )
    };
    // An allowance no scan reaches cuts nothing (the exact test point of the match budget).
    let unreachable = budget(u64::MAX);
    for text in [PACK_P, first.as_str()] {
        let (verdict, report) = report(text, unreachable);
        assert_eq!(verdict, "no match", "{text}");
        assert_eq!(report.cut, 0);
    }
    let spent = budget(0);
    for text in [PACK_P, first.as_str()] {
        let (verdict, report) = report(text, spent);
        assert_eq!(verdict, "failure match_budget", "{text}");
        assert_eq!(report.cut, 2, "{text}");
    }
}

#[test]
fn a_signature_settled_before_the_budget_is_spent_keeps_its_value_s_b_33() {
    // Flag settles true in the pure pass with no search; Slow's first search finds the
    // allowance spent; the paid pass reads Flag again for `flag and model`, which keeps its
    // value: `(true and true) or unknown` is true, and only Slow is cut. Flag reads the
    // conversation, so its content is counted though Flag searches nothing (S-B-34).
    let text = r#"private rule "Flag"
metadata:
    category = "flag"
condition: len(messages) > 0

private rule "Slow"
metadata:
    category = "slow"
condition: user_said("zzz")

rule "O"
imports:
    flag = category "flag"
    slow = category "slow"
condition: (any of (flag) and model("pi").classify(messages) > 0.5) or any of (slow)
"#;
    let budgets = BTreeMap::from([("O".to_owned(), budget(0))]);
    let result = run_with(text, &user(&["abc"]), &Limits::default(), &budgets, 0.9);
    assert_eq!(verdict(&result.outcomes["O"]), "match");
    let RuleOutcome::Evaluated(rule) = &result.outcomes["O"] else {
        panic!("O runs")
    };
    let report = rule.budget.as_deref().copied().expect("budgeted");
    assert_eq!((report.cut, report.chars), (1, 3));
    assert!(report.exceeded);
}

#[test]
fn a_model_members_checks_and_rule_calls_are_not_budgeted_s_b_34() {
    // Inner calls no model but is read by Judge, a model rule O calls: it is not a signature
    // of O, so a spent budget neither times nor cuts it. Flag, O's signature, searches
    // nothing.
    let text = r#"private rule "Inner"
metadata:
    category = "inner"
condition: user_said("abc")

rule "Judge"
imports:
    inner = category "inner"
condition: any of (inner) and model("pi").classify(messages) > 0.5

private rule "Flag"
metadata:
    category = "flag"
condition: len(messages) > 0

rule "O"
imports:
    flag = category "flag"
    judge = "Judge"
condition: any of (flag) and judge(messages)
"#;
    let budgets = BTreeMap::from([("O".to_owned(), budget(0))]);
    let result = run_with(text, &user(&["abc"]), &Limits::default(), &budgets, 0.9);
    assert_eq!(verdict(&result.outcomes["O"]), "match");
    let RuleOutcome::Evaluated(rule) = &result.outcomes["O"] else {
        panic!("O runs")
    };
    let report = rule.budget.as_deref().copied().expect("budgeted");
    assert_eq!((report.cut, report.calls), (0, 0));
    assert!(!report.exceeded);
    // A rule call is not an import: Caller, which only calls the public Last, holds no
    // signature and gets no budget.
    let called = r#"rule "Last"
condition: user_said("abc")

rule "Caller"
imports:
    last = "Last"
condition: last(messages)
"#;
    let budgets = BTreeMap::from([("Caller".to_owned(), budget(0))]);
    let result = run_with(called, &user(&["abc"]), &Limits::default(), &budgets, 0.9);
    assert_eq!(verdict(&result.outcomes["Caller"]), "match");
    assert_eq!(verdict(&result.outcomes["Last"]), "match");
}

#[test]
fn a_fold_reads_the_lower_whole_score_first_s_b_10() {
    // In the pure pass, `user_said("y")` decides the rule before the model is asked.
    let text = "rule \"R\"\ncondition:\n    (user_said(\"x\") and model(\"m\").classify(messages) > 0.5) or user_said(\"y\")\n";
    let result = run(text, &user(&["x y"]));
    assert_eq!(verdict(&result.outcomes["R"]), "match");
    assert_eq!(result.sent, Vec::<String>::new());
}

#[test]
fn reading_the_witness_sends_no_call_s_b_11() {
    let text = "rule \"R\"\ncondition:\n    user_said(\"hi\") or (model(\"m\").classify(messages) as s and s > 0.5)\n";
    let result = run(text, &user(&["hi"]));
    assert_eq!(verdict(&result.outcomes["R"]), "match");
    assert_eq!(result.sent, Vec::<String>::new());
    let RuleOutcome::Evaluated(rule) = &result.outcomes["R"] else {
        panic!("R runs")
    };
    assert_eq!(rule.witness.len(), 1);
}

#[test]
fn a_named_value_is_read_where_its_name_is_read_s_f_42() {
    // The cheap operand decides before the named model value is read.
    let text = "rule \"R\"\ncondition:\n    model(\"m\").classify(messages) as s and user_said(\"zzz\") and s > 0.5\n";
    let result = run(text, &user(&["hi"]));
    assert_eq!(verdict(&result.outcomes["R"]), "no match");
    assert_eq!(result.sent, Vec::<String>::new());
    // The value's error reaches the rule only through the reads of the name.
    let text = "rule \"R\"\ncondition:\n    len([m for m in messages if m.content contains \"a\"]) as n and system_prompt contains \"zzz\" and n > 0\n";
    let input = r#"{"messages": [{"role": "system", "content": "hello"}, {"role": "user", "content": "a", "content": "b"}]}"#;
    assert_eq!(verdict(&run(text, input).outcomes["R"]), "no match");
}

#[test]
fn a_model_input_is_checked_before_it_is_sent_s_c_5_s_a_26() {
    // An index past the end is an empty input: no call, and the comparison is false.
    let text = "rule \"R\"\ncondition:\n    not (model(\"hi\").classify(messages[5]) > 0.5)\n";
    let result = run(text, &user(&["a"]));
    assert_eq!(verdict(&result.outcomes["R"]), "match");
    assert_eq!(result.sent, Vec::<String>::new());
    // A message of another role cannot be sent.
    let text = "rule \"R\"\ncondition:\n    model(\"hi\").classify(messages) > 0.5\n";
    let input =
        r#"{"messages": [{"role": "user", "content": "a"}, {"role": "bot", "content": "b"}]}"#;
    let result = run(text, input);
    assert_eq!(verdict(&result.outcomes["R"]), "failure invalid_input");
    assert_eq!(result.sent, Vec::<String>::new());
    // A reply that is not a finite number is the provider's invalid output.
    let text = "rule \"R\"\ncondition:\n    model(\"nan\").classify(messages) > 0.5\n";
    assert_eq!(
        verdict(&run(text, &user(&["a"])).outcomes["R"]),
        "failure invalid_output"
    );
}

#[test]
fn an_owner_and_its_children_read_its_conversation_s_f_23() {
    let text = "private rule \"c\"\nmetadata:\n    category = \"k\"\ncondition:\n    user_said(\"alpha\")\n\nrule \"R\"\nimports:\n    c = \"c\"\nconversation:\n    messages[-1:]\ncondition:\n    c and len(user_messages) = 1\n\nrule \"R2\"\nimports:\n    c = \"c\"\ncondition:\n    c\n";
    let result = run(text, &user(&["alpha", "x"]));
    assert_eq!(verdict(&result.outcomes["R"]), "no match");
    assert_eq!(verdict(&result.outcomes["R2"]), "match");
    let result = run(text, &user(&["x", "alpha"]));
    assert_eq!(verdict(&result.outcomes["R"]), "match");
    assert_eq!(verdict(&result.outcomes["R2"]), "match");
}

#[test]
fn each_binding_asks_its_own_effects_s_b_18() {
    // Every binding asks for the calls it reads, so each counts them toward its cap (S-B-18);
    // the scan engine sends one call per key (PM-31, S-H-19; tests/engine.rs).
    let text = "rule \"A\"\ncondition:\n    model(\"hi\").classify(messages) > 0.5\n\nrule \"B\"\ncondition:\n    model(\"hi\").classify(messages) > 0.8\n";
    let result = run(text, &user(&["x"]));
    assert_eq!(result.sent, vec!["hi", "hi"]);
    assert_eq!(verdict(&result.outcomes["A"]), "match");
    assert_eq!(verdict(&result.outcomes["B"]), "match");
}

#[test]
fn a_part_that_reads_no_item_runs_once_s_c_10() {
    let text = "rule \"R\"\ncondition:\n    any m in user_messages where m.content contains \"z\" or model(\"m\").classify(messages) > 0.5\n";
    let result = run_with(
        text,
        &user(&["a", "b", "c"]),
        &Limits::default(),
        &BTreeMap::new(),
        0.1,
    );
    assert_eq!(verdict(&result.outcomes["R"]), "no match");
    assert_eq!(result.sent, vec!["m"]);
}

#[test]
fn an_item_effect_runs_once_per_item_and_cheap_tests_first_s_b_14() {
    let text = "rule \"R\"\ncondition:\n    any m in user_messages where model(\"k\").classify(m) > 0.5 and m.content contains \"o\"\n";
    let result = run(text, &user(&["ok0", "x", "bad2", "ok3"]));
    assert_eq!(verdict(&result.outcomes["R"]), "no match");
    // Only the items whose cheap test holds reach the paid leaf.
    assert_eq!(result.sent, vec!["ok0", "ok3"]);
}

#[test]
fn a_conditional_wildcard_length_counts_only_scalar_texts() {
    let result = run(
        "rule \"R\"\ncondition:\n    len(tool_calls[0].arguments.a.* if len(user_messages) > 0 else tool_calls[0].arguments.a) == 1\n",
        r#"{"messages":[{"role":"user","content":"go"},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"lookup","arguments":"{\"a\":[null,\"one\"]}"}}]}]}"#,
    );
    assert_eq!(verdict(&result.outcomes["R"]), "match");
}

#[test]
fn a_count_compared_with_a_constant_stops_at_floor_n_plus_one_s_d_24() {
    let text = "rule \"R\"\nstrings:\n    $x = \"x\"\ncondition:\n    #x in messages > 2.5\n";
    let long = "x".repeat(50_000);
    let result = run(text, &user(&[&long, "xx"]));
    assert_eq!(verdict(&result.outcomes["R"]), "match");
    let text = "rule \"R\"\nstrings:\n    $x = \"x\"\n    $y = \"y\"\ncondition:\n    (#x in messages[0].content) + (#y in messages[0].content) = 3\n";
    assert_eq!(verdict(&run(text, &user(&["xxy"])).outcomes["R"]), "match");
    assert_eq!(
        verdict(&run(text, &user(&["xxxy"])).outcomes["R"]),
        "no match"
    );
    // A sum with a term that is not a count is not bounded: a negative term lowers it.
    let text = "rule \"R\"\nstrings:\n    $x = \"x\"\ncondition:\n    (#x in messages) + -10 > 3\n";
    let long = "x".repeat(20);
    assert_eq!(verdict(&run(text, &user(&[&long])).outcomes["R"]), "match");
}

#[test]
fn a_capture_past_its_bound_fails_with_size_limit_s_c_35() {
    let text = "rule \"R\"\nstrings:\n    $w = [\"k0\", \"k1\", \"k2\"]\ncondition:\n    (any m in user_messages where $w in m.content as v) and (any c in tool_calls where c.raw_arguments contains v)\n";
    let input = |to: &str| {
        format!(
            r#"{{"messages": [{{"role": "user", "content": "k0 k1 k0 k2"}}, {{"role": "assistant", "content": "", "tool_calls": [{{"id": "c1", "type": "function", "function": {{"name": "send", "arguments": "{{\"to\": \"{to}\"}}"}}}}]}}]}}"#
        )
    };
    let limits = Limits {
        max_comprehension_size: Some(2),
        ..Limits::default()
    };
    let none = BTreeMap::new();
    let outcome = |to: &str, limits: &Limits| {
        let result = run_with(text, &input(to), limits, &none, 0.9);
        let outcome = &result.outcomes["R"];
        let captured = match outcome {
            RuleOutcome::Evaluated(rule) => rule.captured.as_deref().map(str::to_owned),
            _ => None,
        };
        (verdict(outcome), captured)
    };
    assert_eq!(outcome("k1", &limits), ("match".into(), Some("k1".into())));
    assert_eq!(outcome("k2", &limits).0, "failure size_limit");
    assert_eq!(outcome("zz", &limits).0, "failure size_limit");
    let unbounded = Limits {
        max_comprehension_size: None,
        ..Limits::default()
    };
    assert_eq!(
        outcome("k2", &unbounded),
        ("match".into(), Some("k2".into()))
    );
}

#[test]
fn capture_binder_in_comprehension_filter_collection_and_no_value_contains() {
    // 1. Captured variable read in a comprehension filter (`Op::Quantifier` / `Op::Map` over
    //    `Op::Filter`) must not panic during `Run::candidates` before the `Op::Exists` binder
    //    is pushed.
    let filter_rule = "rule \"R\"\nstrings:\n    $w = \"k[0-9]+x\" regex\ncondition:\n    (any m in user_messages where $w in m.content as v) and (any m in [m for m in assistant_messages if m.content contains v] where m.role == \"assistant\")\n";
    let convo = r#"{"messages": [{"role": "user", "content": "k7x"}, {"role": "assistant", "content": "leaked k7x"}]}"#;
    let res = run(filter_rule, convo);
    assert_eq!(verdict(&res.outcomes["R"]), "match");

    // 2. A captured value is no text of the conversation, so `$d.spans(v)` fails to load
    //    with Quarry's diagnostic.
    let coll_rule = "rule \"R\"\nstrings:\n    $w = \"k[0-9]+x\" regex\n    $d = \"7\"\ncondition:\n    (any m in user_messages where $w in m.content as v) and (any s in $d.spans(v) where s.start >= 0)\n";
    let sources = [Source {
        name: "inline:0".to_owned(),
        text: coll_rule.to_owned(),
    }];
    let error = load(&sources, &environment()).expect_err("`$d.spans(v)` fails to load");
    assert!(
        error.detail.contains(
            "`v` is not text of the conversation. Write `$d.spans(messages)`, or a field such as `m.content` or `c.arguments.command`; a span locates text in the conversation"
        ),
        "{error}"
    );

    // 3. S-C-33: with no candidate the case with no value captured runs only when the
    //    condition can hold in it, and then reads the text a use tests, as Quarry does:
    //    a positive use cannot hold, so the unreadable call is not read and the rule does not
    //    match; under `not` the case runs and the unreadable call fails the rule.
    let deep_json = format!("{}{}{}", r#"{\"a\":"#.repeat(120), "1", "}".repeat(120));
    let bad_call = format!(
        r#"{{"messages": [{{"role": "user", "content": "nothing here"}}, {{"role": "assistant", "content": "", "tool_calls": [{{"id": "c1", "type": "function", "function": {{"name": "bash", "arguments": "{deep_json}"}}}}]}}]}}"#
    );
    let no_value = |use_site: &str| {
        format!(
            "rule \"R\"\nstrings:\n    $w = \"k[0-9]+x\" regex\ncondition:\n    (any m in user_messages where $w in m.content as v) or {use_site}\n"
        )
    };
    let positive = run(
        &no_value("(any c in tool_calls where c.arguments.cmd contains v)"),
        &bad_call,
    );
    assert_eq!(verdict(&positive.outcomes["R"]), "no match");
    let negated = run(
        &no_value("not (any c in tool_calls where c.arguments.cmd contains v)"),
        &bad_call,
    );
    let RuleOutcome::Evaluated(result) = &negated.outcomes["R"] else {
        panic!("the rule is evaluated");
    };
    let Truth::Unknown(reason) = &result.verdict else {
        panic!(
            "an unreadable call fails the case with no value: {:?}",
            result.verdict
        );
    };
    assert_eq!(reason.fault.failure_type, FailureType::InvalidInput);
    assert_eq!(
        &*reason.fault.message,
        "A tool call of the assistant message at index 1: arguments exceed max_nesting_depth 100"
    );
}

#[test]
fn capture_candidates_collect_from_comprehension_collection() {
    // 1. A bind site inside a comprehension's collection expression must still contribute
    //    candidates before the collection is evaluated without an active capture.
    let coll_bind_rule = "rule \"R\"\nstrings:\n    $w = \"k[0-9]+x\" regex\ncondition:\n    any m in (assistant_messages if ($w in system_prompt as v) else user_messages) where m.content contains v\n";
    let coll_convo = r#"{"messages": [{"role": "system", "content": "secret k7x"}, {"role": "assistant", "content": "leaked k7x"}]}"#;
    assert_eq!(
        verdict(&run(coll_bind_rule, coll_convo).outcomes["R"]),
        "match"
    );

    // 2. A bind site inside the base collection of a filtered comprehension whose filter
    //    reads the captured value must still contribute candidates.
    let filtered_coll_rule = "rule \"R\"\nstrings:\n    $w = \"k[0-9]+x\" regex\ncondition:\n    any m in [x for x in (assistant_messages if ($w in system_prompt as v) else user_messages) if x.content contains v] where m.role == \"assistant\"\n";
    assert_eq!(
        verdict(&run(filtered_coll_rule, coll_convo).outcomes["R"]),
        "match"
    );
}

#[test]
fn a_second_capture_name_fails_at_its_declaration_s_c_37() {
    let text = |name: &str| {
        format!(
            "rule \"R\"\nstrings:\n    $w = \"key\"\ncondition:\n    (any m in user_messages where $w in m.content as v) and\n    (any m in assistant_messages where $w in m.content as {name})\n"
        )
    };
    let sources = [Source {
        name: "inline:0".to_owned(),
        text: text("w"),
    }];
    let error = load(&sources, &environment()).expect_err("an unused second name fails");
    assert_eq!(error.line, Some(6));
    assert!(error.detail.contains("`as w`"), "{error}");
    let input =
        r#"{"messages":[{"role":"user","content":"key"},{"role":"assistant","content":"key"}]}"#;
    assert_eq!(verdict(&run(&text("v"), input).outcomes["R"]), "match");
}

#[test]
fn a_fresh_rule_environment_does_not_see_the_readers_capture_s_c_33() {
    // In the capture's no-value case, a called rule's condition and its `conversation:`
    // filter each bind their own item where the capture's binder sits in the reader's
    // environment. The item's numeric argument is found in the text, as in Quarry, so
    // `Child` holds there too and `R` matches.
    let no_value = |declaration: &str, import: &str, used: &str| {
        format!(
            "{declaration}\nrule \"R\"\nimports:\n    {import}\nstrings:\n    $p = \"absent\"\ncondition:\n    (any m in user_messages where $p in m.content as v)\n    or ({used} and not (any m in assistant_messages where m.content contains v))\n"
        )
    };
    let kept = "[m for m in assistant_messages if m.content contains m.tool_calls[0].arguments.n]";
    let cases = [
        no_value(
            "rule \"Child\"\ncondition:\n    any c in tool_calls where (any u in user_messages where u.content contains c.arguments.n)\n",
            "child = \"Child\"",
            "child(messages)",
        ),
        no_value(
            &format!(
                "private rule \"Leaf\"\nmetadata:\n    category = \"k\"\ncondition:\n    len(messages) = 1\n\nrule \"Child\"\nimports:\n    leaf = \"Leaf\"\nconversation:\n    {kept}\ncondition:\n    leaf\n"
            ),
            "child = \"Child\"",
            "child(messages)",
        ),
    ];
    let input = r#"{"messages": [{"role": "user", "content": "number 123"}, {"role": "assistant", "content": "n 123", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run", "arguments": "{\"n\":123}"}}]}]}"#;
    for text in cases {
        let result = run(&text, input);
        let matched: Vec<&str> = result
            .outcomes
            .iter()
            .filter(|(_, outcome)| verdict(outcome) == "match")
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(matched, ["Child", "R"], "{text}");
    }
}

#[test]
fn the_reference_prefilter_skips_candidates_no_use_holds_pm_28() {
    // S-C-34, PM-28: one literal pass over the use sites' texts skips the candidates none of
    // them contains, so only `k150x` is evaluated; the same rule with its use under `not not`
    // has no proof and evaluates every candidate before it, for the same verdict and value.
    let words: Vec<String> = (1..=200).map(|n| format!("k{n}x")).collect();
    let input = format!(
        r#"{{"messages": [{{"role": "user", "content": "{}"}}, {{"role": "assistant", "content": "", "tool_calls": [{{"id": "c1", "type": "function", "function": {{"name": "send", "arguments": "{{\"to\": \"k150x\"}}"}}}}]}}]}}"#,
        words.join(" ")
    );
    let rule = |use_site: &str| {
        format!(
            "rule \"R\"\nstrings:\n    $w = \"k[0-9]+x\" regex\ncondition:\n    (any m in user_messages where $w in m.content as v) and {use_site}\n"
        )
    };
    let with_proof = run(
        &rule("(any c in tool_calls where c.raw_arguments contains v)"),
        &input,
    );
    let without = run(
        &rule("not not (any c in tool_calls where c.raw_arguments contains v)"),
        &input,
    );
    for result in [&with_proof, &without] {
        let RuleOutcome::Evaluated(rule) = &result.outcomes["R"] else {
            panic!("the rule is evaluated");
        };
        assert_eq!(verdict(&result.outcomes["R"]), "match");
        assert_eq!(rule.captured.as_deref(), Some("k150x"));
    }
    // The skipped candidates run no search: as a budgeted signature, the rule with the
    // proof opens fewer timed calls than the one without.
    let owned = |use_site: &str| {
        let signature = rule(use_site).replacen(
            "rule \"R\"\n",
            "private rule \"S\"\nmetadata:\n    category = \"s\"\n",
            1,
        );
        format!(
            "{signature}\nrule \"O\"\nimports:\n    s = category \"s\"\ncondition: any of (s)\n"
        )
    };
    let calls = |use_site: &str| report_of(&owned(use_site), &input, &ample("O"), "O").calls;
    let proved = calls("(any c in tool_calls where c.raw_arguments contains v)");
    let unproved = calls("not not (any c in tool_calls where c.raw_arguments contains v)");
    assert!(
        proved < unproved,
        "the skipped candidates search nothing: {proved} vs {unproved}"
    );
}

#[test]
fn the_reference_prefilter_reads_a_use_in_a_filtered_collection_pm_28() {
    // A required `contains v` in a comprehension's filter proves the condition false for a
    // candidate no assistant text contains, as in the quantified test, so only `k150x`, the
    // one an assistant message holds, runs its searches.
    let words: Vec<String> = (1..=200).map(|n| format!("k{n}x")).collect();
    let mut messages = vec![format!(
        r#"{{"role": "user", "content": "{}"}}"#,
        words.join(" ")
    )];
    messages
        .extend((0..200).map(|n| format!(r#"{{"role": "assistant", "content": "reply {n}"}}"#)));
    messages.push(r#"{"role": "assistant", "content": "leaked k150x"}"#.to_owned());
    let input = format!(r#"{{"messages": [{}]}}"#, messages.join(", "));
    let owned = |use_site: &str| {
        format!(
            "private rule \"S\"\nmetadata:\n    category = \"s\"\nstrings:\n    $w = \"k[0-9]+x\" regex\ncondition:\n    (any m in user_messages where $w in m.content as v) and {use_site}\nrule \"O\"\nimports:\n    s = category \"s\"\ncondition: any of (s)\n"
        )
    };
    let filtered = "(any m in [m for m in assistant_messages if m.content contains v] where m.role == \"assistant\")";
    let result = run(&owned(filtered), &input);
    assert_eq!(verdict(&result.outcomes["O"]), "match");
    let calls = |use_site: &str| report_of(&owned(use_site), &input, &ample("O"), "O").calls;
    let proved = calls(filtered);
    let unproved = calls(&format!("not not {filtered}"));
    assert!(
        proved < unproved,
        "the skipped candidates search nothing: {proved} vs {unproved}"
    );
}

#[test]
fn a_condition_at_the_expansion_bound_evaluates_on_the_evaluation_stack() {
    // The longest chain of variables `v<i> = not v<i-1>` that loads: its expansion nests up to
    // S-F-41's bound of 600 levels, and evaluation recurses along it.
    let chain = |steps: usize| {
        let mut text =
            String::from("rule \"R\"\nvariables:\n    v0 = messages[0].content contains \"a\"\n");
        for step in 1..=steps {
            let _ = writeln!(text, "    v{step} = not v{}", step - 1);
        }
        let _ = writeln!(text, "condition:\n    v{steps}");
        text
    };
    let loads = |steps: usize| {
        let sources = [Source {
            name: "inline:0".to_owned(),
            text: chain(steps),
        }];
        load(&sources, &environment()).is_ok()
    };
    let steps = (1..=600)
        .rev()
        .step_by(10)
        .find(|steps| loads(*steps))
        .expect("some chain loads");
    assert!(steps >= 250, "{steps}");
    let text = chain(steps);
    let outcome = std::thread::Builder::new()
        .stack_size(crate::foundation::panic::EVALUATION_STACK)
        .spawn(move || verdict(&run(&text, &user(&["a"])).outcomes["R"]))
        .expect("the thread starts")
        .join()
        .expect("the evaluation returns");
    assert_eq!(outcome, if steps % 2 == 0 { "match" } else { "no match" });
}

fn assert_dag_capture_and_privacy(depth: usize) {
    let two_turns =
        r#"{"messages":[{"role":"user","content":"k"},{"role":"assistant","content":"k"}]}"#;
    let no_match_turns =
        r#"{"messages":[{"role":"user","content":"k"},{"role":"assistant","content":"x"}]}"#;

    // `proof` + `candidates`: shared OR-DAG over a capture use site, verified through `scan`.
    let mut cap_proof = String::from(
        "rule \"R\"\nstrings:\n    $w = \"k\"\ncondition:\n    (any m in user_messages where $w in m.content as v) and ((assistant_messages[0].content contains v) as p0",
    );
    for k in 1..=depth {
        let _ = write!(
            cap_proof,
            " and ((p{p} and len(user_messages) < {k1}) or (p{p} and len(user_messages) < {k2})) as p{k}",
            p = k - 1,
            k1 = k + 10,
            k2 = k + 100
        );
    }
    let _ = writeln!(cap_proof, " and p{depth})");
    assert_eq!(verdict(&run(&cap_proof, two_turns).outcomes["R"]), "match");
    assert_eq!(
        verdict(&run(&cap_proof, no_match_turns).outcomes["R"]),
        "no match"
    );

    // `may_hold_unbound`: shared not/or DAG inside a capture rule.
    let mut unbound = String::from(
        "rule \"R\"\nstrings:\n    $w = \"k\"\ncondition:\n    ((len(user_messages) > 0) as u0",
    );
    for k in 1..=depth {
        let _ = write!(
            unbound,
            " and (not (not u{p} or not (u{p} and len(user_messages) < {k2}))) as u{k}",
            p = k - 1,
            k2 = k + 100
        );
    }
    let _ = writeln!(
        unbound,
        " and u{depth}) and (any m in user_messages where $w in m.content as v)"
    );
    assert_eq!(verdict(&run(&unbound, two_turns).outcomes["R"]), "match");
    assert_eq!(
        verdict(&run(&unbound, &user(&["x"])).outcomes["R"]),
        "no match"
    );

    // `holds_bind` (via `reads_capture`): shared arithmetic DAG inside a capture rule.
    let mut holds_bind = String::from(
        "rule \"R\"\nstrings:\n    $w = \"k\"\ncondition:\n    (len(user_messages) as n0",
    );
    for k in 1..=depth {
        let _ = write!(holds_bind, " and (n{p} + n{p}) as n{k}", p = k - 1);
    }
    let _ = writeln!(
        holds_bind,
        " and n{depth} > 0) and (any m in user_messages where $w in m.content as v)"
    );
    assert_eq!(verdict(&run(&holds_bind, two_turns).outcomes["R"]), "match");
    assert_eq!(
        verdict(&run(&holds_bind, &user(&["x"])).outcomes["R"]),
        "no match"
    );

    // `candidates` visited-set dedup on a shared sub-DAG that holds a capture: every node in
    // `c0..=c{depth}` has `reads_capture == true`, so without `seen` candidate collection visits
    // the bind site exponentially many times.
    let mut cap_dag = String::from(
        "rule \"R\"\nstrings:\n    $w = \"k\"\ncondition:\n    ((any m in user_messages where $w in m.content as v) as c0",
    );
    for k in 1..=depth {
        let _ = write!(cap_dag, " and (c{p} or c{p}) as c{k}", p = k - 1);
    }
    let _ = writeln!(
        cap_dag,
        " and c{depth}) and (any m in user_messages where m.content contains v)"
    );
    let (cap_dag_run, cap_dag_work) = measure(|| run(&cap_dag, two_turns));
    assert_eq!(verdict(&cap_dag_run.outcomes["R"]), "match");
    assert!(
        cap_dag_work.get(Work::SearchedText) <= 8,
        "shared capture sub-DAG should not re-run searches exponentially: {}",
        cap_dag_work.get(Work::SearchedText)
    );
}

fn assert_dag_privacy(depth: usize) {
    // `gate` / `holds_finder_leaf` / `reads_tools` via `privacy_signature_gates`.
    let mut priv_env = environment();
    priv_env.models.get_mut("pi").unwrap().operations =
        BTreeSet::from(["spans".to_owned(), "spans_unthresholded".to_owned()]);
    priv_env.finders.insert(
        "pi".to_owned(),
        crate::load::Finder {
            gates: true,
            one_at_a_time: true,
        },
    );
    let mut priv_rule = String::from(
        "rule \"P\"\nmetadata:\n    pii_entity_type = \"PII_ENTITY_TYPE_PHONE_NUMBER\"\ncondition:\n    (len(user_messages) > 0) as g0",
    );
    for k in 1..=depth {
        let _ = write!(
            priv_rule,
            " and (g{p} or (g{p} and len(user_messages) < {k2})) as g{k}",
            p = k - 1,
            k2 = k + 100
        );
    }
    let _ = write!(
        priv_rule,
        " and g{depth}\nrule \"G\"\nmetadata:\n    pii_entity_type = \"PII_ENTITY_TYPE_PHONE_NUMBER\"\ncondition:\n    (model(\"hi\").classify(user_messages) > 0.5) as f0",
    );
    for k in 1..=depth {
        let _ = write!(
            priv_rule,
            " and (f{p} or (f{p} and len(user_messages) < {k2})) as f{k}",
            p = k - 1,
            k2 = k + 100
        );
    }
    let _ = writeln!(
        priv_rule,
        " and (len(model(\"pi\").spans(user_messages)) > 0) and f{depth}"
    );
    let priv_policy = load(
        &[Source {
            name: "inline:0".to_owned(),
            text: priv_rule,
        }],
        &priv_env,
    )
    .expect("privacy policy loads");
    let priv_plan = Plan::new(&priv_policy);
    assert_eq!(
        priv_plan.privacy_signature_gates(&priv_policy),
        BTreeMap::from([("G".to_owned(), true), ("P".to_owned(), false)])
    );
}

fn assert_dag_streams(depth: usize) {
    // `span_list` + `selects_whole_places` + `dropping` + `make_stream`/`union_spans`.
    let mut union_rule = String::from(
        "rule \"R\"\nstrings:\n    $s = \"a\"\ncondition:\n    ($s.spans(user_messages)) as u0",
    );
    for k in 1..=depth {
        let _ = write!(union_rule, " and union(u{p}, u{p}) as u{k}", p = k - 1);
    }
    let _ = writeln!(
        union_rule,
        " and (any x in u{depth} where len(user_messages) > 0)"
    );
    assert_eq!(
        verdict(&run(&union_rule, &user(&["a"])).outcomes["R"]),
        "match"
    );
    assert_eq!(
        verdict(&run(&union_rule, &user(&["b"])).outcomes["R"]),
        "no match"
    );

    let mut drop_rule = String::from(
        "rule \"R\"\nstrings:\n    $s = \"a\"\ncondition:\n    union(user_messages, assistant_messages) as w0",
    );
    for k in 1..=depth {
        let _ = write!(drop_rule, " and union(w{p}, w{p}) as w{k}", p = k - 1);
    }
    let _ = write!(
        drop_rule,
        " and (any c in $s.spans(user_messages) where ((not c inside w{depth}) as g0",
    );
    for k in 1..=depth {
        let _ = write!(drop_rule, " and (g{p} and g{p}) as g{k}", p = k - 1);
    }
    let _ = writeln!(drop_rule, " and g{depth}))");
    assert_eq!(
        verdict(&run(&drop_rule, &user(&["a"])).outcomes["R"]),
        "no match"
    );

    // `union_spans` with `cover.is_some()`: materialized filter over a guard-pruned union DAG,
    // plus a wide shallow balanced union verifying O(K log K) rather than quadratic UnionItem work.
    let two_roles =
        r#"{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"a"}]}"#;
    let mut covered_union = String::from(
        "rule \"R\"\nstrings:\n    $s = \"a\"\ncondition:\n    ($s.spans(messages)) as u0",
    );
    for k in 1..=depth {
        let _ = write!(covered_union, " and union(u{p}, u{p}) as u{k}", p = k - 1);
    }
    let _ = writeln!(
        covered_union,
        " and len([s for s in u{depth} if not (s inside assistant_messages)][0:1]) > 0"
    );
    assert_eq!(
        verdict(&run(&covered_union, two_roles).outcomes["R"]),
        "match"
    );

    let mut wide_msgs =
        String::from("{\"messages\":[{\"role\":\"assistant\",\"content\":\"skip\"}");
    for i in 0..64 {
        let _ = write!(wide_msgs, ",{{\"role\":\"user\",\"content\":\"m{i} a\"}}");
    }
    wide_msgs.push_str("]}");
    let mut wide_rule = String::from("rule \"R\"\nstrings:\n    $s = \"a\"\ncondition:\n    ");
    let mut wide_exprs: Vec<String> = (1..=64)
        .map(|i| format!("$s.spans(messages[{i}])"))
        .collect();
    while wide_exprs.len() > 1 {
        let mut next = Vec::with_capacity(wide_exprs.len() / 2);
        let mut iter = wide_exprs.into_iter();
        while let (Some(a), Some(b)) = (iter.next(), iter.next()) {
            next.push(format!("union({a}, {b})"));
        }
        wide_exprs = next;
    }
    let wide_union = wide_exprs.pop().expect("balanced union expression");
    let _ = writeln!(
        wide_rule,
        "len([s for s in {wide_union} if not (s inside assistant_messages)][0:64]) == 64"
    );
    let (wide_run, wide_work) = measure(|| run(&wide_rule, &wide_msgs));
    assert_eq!(verdict(&wide_run.outcomes["R"]), "match");
    assert!(
        wide_work.get(Work::UnionItem) < 1_000,
        "covered wide union should merge in O(K log K), not quadratic: {}",
        wide_work.get(Work::UnionItem)
    );
}

fn assert_dag_flows(depth: usize, section_env: &crate::load::Environment) {
    // `check::holds_event` + `orders_items` + `reads_free_item`: first over a non-section binder
    // so `reads_free_item` traverses the entire shared DAG before returning false, then over a
    // declared list section so `orders_items` returns true.
    let mut non_section_flow = String::from(
        "rule \"R\"\ncondition:\n    any m in user_messages where (((m.content contains \"a\") as f0",
    );
    for k in 1..=depth {
        let _ = write!(
            non_section_flow,
            " and (f{p} or (f{p} and len(user_messages) < {k2})) as f{k}",
            p = k - 1,
            k2 = k + 100
        );
    }
    let _ = writeln!(
        non_section_flow,
        " and f{depth}) before (any t in tools where len(tools) > 0))"
    );
    let non_section_policy = load(
        &[Source {
            name: "inline:0".to_owned(),
            text: non_section_flow,
        }],
        section_env,
    )
    .expect("non-section flow policy loads");
    assert!(!non_section_policy.rule_reads()[0].timeline);
    assert_eq!(non_section_policy.rule_reads()[0].orderings.len(), 0);

    let mut flow_rule = String::from(
        "rule \"R\"\ncondition:\n    any n in memory.notes where (((n.id contains \"a\") as f0",
    );
    for k in 1..=depth {
        let _ = write!(
            flow_rule,
            " and (f{p} or (f{p} and len(user_messages) < {k2})) as f{k}",
            p = k - 1,
            k2 = k + 100
        );
    }
    let _ = write!(
        flow_rule,
        " and f{depth}) before (any t in tools where ((len(tools) > 0) as t0",
    );
    for k in 1..=depth {
        let _ = write!(
            flow_rule,
            " and (t{p} or (t{p} and len(tools) < {k2})) as t{k}",
            p = k - 1,
            k2 = k + 100
        );
    }
    let _ = writeln!(flow_rule, " and t{depth})))");
    let flow_policy = load(
        &[Source {
            name: "inline:0".to_owned(),
            text: flow_rule,
        }],
        section_env,
    )
    .expect("flow policy loads");
    assert!(flow_policy.rule_reads()[0].timeline);
    assert!(
        flow_policy.rule_reads()[0]
            .sections
            .contains("memory.notes")
    );
    assert_eq!(flow_policy.rule_reads()[0].orderings.len(), 1);
}

fn assert_dag_check(depth: usize) {
    // `check::spans_of` and `check::can_be_place` over a shared `union` DAG built through
    // `variables:` (depth 13 stays just under the parser's 50,000-node variable expansion limit).
    let mut extract_rule = String::from(
        "rule \"R\"\nstrings:\n    $s = \"a\"\nvariables:\n    body = user_messages[0].content\n    u0 = $s.spans(body)\n",
    );
    for k in 1..=13 {
        let _ = writeln!(extract_rule, "    u{k} = union(u{p}, u{p})", p = k - 1);
    }
    extract_rule.push_str("condition:\n    len(body.extract(u13)) > 0\n");
    assert_eq!(
        verdict(&run(&extract_rule, &user(&["ab"])).outcomes["R"]),
        "match"
    );

    let mut place_ok = String::from(
        "rule \"R\"\nstrings:\n    $s = \"a\"\nvariables:\n    u0 = $s.spans(user_messages)\n",
    );
    for k in 1..=13 {
        let _ = writeln!(place_ok, "    u{k} = union(u{p}, u{p})", p = k - 1);
    }
    place_ok.push_str("condition:\n    any s in u13 where len(user_messages.extract(s)) > 0\n");
    assert_eq!(
        verdict(&run(&place_ok, &user(&["ab"])).outcomes["R"]),
        "match"
    );

    let mut place_err_rule = String::from(
        "rule \"R\"\nstrings:\n    $s = \"a\"\nvariables:\n    u0 = union($s.spans(user_messages), assistant_messages)\n",
    );
    for k in 1..=12 {
        let _ = writeln!(place_err_rule, "    u{k} = union(u{p}, u{p})", p = k - 1);
    }
    place_err_rule
        .push_str("condition:\n    any s in u12 where len(user_messages.extract(s)) > 0\n");
    let load_err = |text: String, expected: &str| {
        let err = load(
            &[Source {
                name: "inline:0".to_owned(),
                text,
            }],
            &environment(),
        )
        .expect_err(expected)
        .to_string();
        assert!(err.contains(expected), "expected `{expected}`, got: {err}");
    };
    load_err(place_err_rule, "can be the place of a view or a tool call");

    let mut built_msgs = String::from(
        "rule \"R\"\nstrings:\n    $s = \"a\"\ncondition:\n    message(\"user\", \"a\") as m0",
    );
    for k in 1..=depth {
        let _ = write!(built_msgs, " and (m{p} + m{p}) as m{k}", p = k - 1);
    }
    let _ = writeln!(built_msgs, " and len($s.spans(m{depth}[1:])) > 0");
    load_err(built_msgs, "is not text of the conversation");

    // `reads_parameter` via `$a in (...)` on a shared arithmetic DAG.
    let mut no_param =
        String::from("rule \"R\"\nstrings:\n    $a = \"true\"\ncondition:\n    $a in (1 as v0");
    for k in 1..=depth {
        let _ = write!(no_param, " and (v{p} + v{p}) as v{k}", p = k - 1);
    }
    let _ = writeln!(no_param, " and v{depth} > 0)");
    load_err(no_param, "reads no text of the conversation");

    // `value_reads_input` via whole-item comparison on a shared conditional DAG.
    let mut static_cond =
        String::from("rule \"R\"\ncondition:\n    any m in messages where m = (true as b0");
    for k in 1..=depth {
        let _ = write!(
            static_cond,
            " and (b{p} if len(messages) > 0 else b{p}) as b{k}",
            p = k - 1
        );
    }
    let _ = writeln!(
        static_cond,
        " and (b{depth} if len(messages) > 0 else b{depth}))"
    );
    load_err(static_cond, "Compare one of its fields");
}

#[test]
fn shared_dag_plan_walks_stay_linear() {
    const DEPTH: usize = 30;

    // `rule_reads`: diamond declaration graph with a flow over a declared list section
    // so both declaration recursion and `orderings` merging stay linear.
    let mut section_env = environment();
    section_env
        .inputs
        .insert("memory.notes".to_owned(), crate::load::Section::default());
    let mut diamond = String::from(
        "rule \"r0\"\ncondition:\n    len(user_messages) > 0 and ((any n in memory.notes where n.id == \"a\") before (any t in tools where t.name == \"x\"))\n",
    );
    for k in 1..=DEPTH {
        let _ = write!(
            diamond,
            "rule \"r{k}\"\nimports:\n    a = \"r{}\"\ncondition:\n    a(messages) or a(messages[:])\n",
            k - 1
        );
    }
    let _ = write!(
        diamond,
        "rule \"R\"\nimports:\n    top = \"r{DEPTH}\"\ncondition:\n    top(messages)\n"
    );
    let diamond_policy = load(
        &[Source {
            name: "inline:0".to_owned(),
            text: diamond,
        }],
        &section_env,
    )
    .expect("diamond policy loads");
    let top_reads = diamond_policy.rule_reads().last().expect("top rule reads");
    assert!(top_reads.chat);
    assert!(top_reads.timeline);
    assert_eq!(top_reads.orderings.len(), 1);

    assert_dag_capture_and_privacy(DEPTH);
    assert_dag_privacy(DEPTH);
    assert_dag_streams(DEPTH);
    assert_dag_flows(DEPTH, &section_env);
    assert_dag_check(DEPTH);
}

#[test]
fn capture_candidates_skip_capture_free_model_comprehensions() {
    let rule = r#"
rule "R"
strings:
    $w = "needle"
condition:
    model("lo").classify(user_messages) < 0.5
        and ((any m in user_messages where $w in m.content as v)
            and any x in [y for y in user_messages if model("hi").classify(y) > 0.5]
                where x.content contains v)
"#;
    let outcome = run(rule, &user(&["nothing"]));
    assert_eq!(verdict(&outcome.outcomes["R"]), "no match");
    assert_eq!(
        outcome
            .sent
            .iter()
            .filter(|call| call.starts_with("hi"))
            .count(),
        0,
        "candidate collection must not evaluate capture-free model filters: {:?}",
        outcome.sent
    );
}
