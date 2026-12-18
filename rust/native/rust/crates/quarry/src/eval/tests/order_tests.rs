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

//! Event order through the evaluator (S-C-14 to S-C-31): the demand frontier's calls
//! for the contract's cases with the fake `J` (S-C-31, S-C-41), the paper's running example on
//! generated traces, the property that a flow with a paid operand gives the verdict of its
//! check written as a pure test and sends a subset of that check's events (S-C-31's property
//! test), and the witness of flows (S-C-32).

use crate::foundation::failure_type::FailureType;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

use crate::eval::Plan;
use crate::eval::RuleOutcome;
use crate::eval::Scan;
use crate::eval::ScanOutcome;
use crate::eval::Truth;
use crate::eval::effects::{Effect, Fake, Request};
use crate::eval::meter::Budget;
use crate::eval::scan;
use crate::foundation::fault::Fault;
use crate::load::{Environment, Model, Policy, Source, Version, load};
use crate::services::conversation::{Input, Limits, Part};
use crate::services::json::Json;
use crate::services::value::Value;
use serde_json::{Value as J, json};

fn environment() -> Environment {
    let mut environment = Environment::empty(Version::parse("2.0.0a1").unwrap());
    environment.models.insert(
        "j".to_owned(),
        Model {
            operations: ["classify".to_owned()].into_iter().collect(),
            response_schema: false,
            windowing: None,
            tokens: None,
        },
    );
    environment
}

fn policy(condition: &str) -> Policy {
    let text = format!("rule \"R\"\ncondition:\n    {condition}\n");
    let sources = [Source {
        name: "inline:0".to_owned(),
        text: text.clone(),
    }];
    load(&sources, &environment()).unwrap_or_else(|error| panic!("{error}\n{text}"))
}

/// The content of the message a request sends.
fn content(request: &Request, input: &Input) -> String {
    let Part::Present(chat) = &input.chat else {
        return String::new();
    };
    match request.arguments.first() {
        Some(Value::Message(index)) => chat.messages[*index]
            .content
            .as_ref()
            .map_or_else(|_| String::new(), |text| text.text.to_string()),
        _ => String::new(),
    }
}

/// The outcome of `condition` on `conversation` with the fake `J` (C-order, Test notation):
/// alias `j`'s classify of a message is 0.9 when its content contains `bad`, else 0.1. Also
/// the contents of the messages the calls sent, in order.
fn run(condition: &str, conversation: &J) -> (Result<bool, String>, Vec<String>) {
    run_in(&environment(), condition, conversation)
}

fn run_in(
    env: &Environment,
    condition: &str,
    conversation: &J,
) -> (Result<bool, String>, Vec<String>) {
    let (outcome, sent) = evaluate(env, condition, conversation);
    let verdict = match outcome {
        ScanOutcome::Rules(rules) => match rules.into_iter().next().unwrap() {
            RuleOutcome::Evaluated(result) => match result.verdict {
                Truth::True => Ok(true),
                Truth::False => Ok(false),
                Truth::Unknown(reason) => Err(reason.fault.failure_type.to_string()),
            },
            RuleOutcome::Failed(fault) => Err(fault.failure_type.to_string()),
            RuleOutcome::Skipped => Err("skipped".to_owned()),
        },
        ScanOutcome::Invalid(reason) => Err(reason),
    };
    (verdict, sent)
}

fn evaluate(env: &Environment, condition: &str, conversation: &J) -> (ScanOutcome, Vec<String>) {
    let text = format!("rule \"R\"\ncondition:\n    {condition}\n");
    let policy = load(
        &[Source {
            name: "inline:0".to_owned(),
            text: text.clone(),
        }],
        env,
    )
    .unwrap_or_else(|error| panic!("{error}\n{text}"));
    let plan = Plan::new(&policy);
    let input = Json::parse(&conversation.to_string(), false).unwrap();
    let limits = Limits::default();
    let params = BTreeMap::new();
    let budgets: BTreeMap<usize, Budget> = BTreeMap::new();
    let mut sent = Vec::new();
    let effects = Fake::new(|request: &Request, input: &Input| {
        assert!(matches!(request.effect, Effect::Model { .. }));
        let text = content(request, input);
        // `failing` fails the call, and `unported` meets a feature this version does not run.
        let reply = match text.as_str() {
            "failing" if matches!(&request.effect, Effect::Model { alias, .. } if alias == "k") => {
                Err(Fault::error(
                    FailureType::InvalidOutput,
                    "Inference model 'k' returned invalid data",
                ))
            }
            "failing" => Err(Fault::error(
                FailureType::ProviderError,
                "Inference model 'j' failed",
            )),
            "unported" => Err(Fault::unsupported(
                "j.classify()",
                "rewrite the rule without it",
            )),
            _ if text.contains("bad") => Ok(Value::Float(0.9)),
            _ => Ok(Value::Float(0.1)),
        };
        sent.push(text);
        reply
    });
    let outcome = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(crate::foundation::panic::EVALUATION_STACK)
            .spawn_scoped(scope, || {
                scan(
                    &Scan {
                        policy: &policy,
                        plan: &plan,
                        sections: &env.inputs,
                        limits: &limits,
                        rules: &[0],
                        params: &params,
                        budgets: &budgets,
                        unconverted: &[],
                    },
                    &input,
                    &effects,
                )
            })
            .unwrap()
            .join()
            .unwrap()
    });
    drop(effects);
    (outcome, sent)
}

fn user(content: &str) -> J {
    json!({"role": "user", "content": content})
}

fn call(id: &str, name: &str) -> J {
    json!({"role": "assistant", "content": "", "tool_calls": [{"id": id, "type": "function", "function": {"name": name, "arguments": "{}"}}]})
}

fn tool(id: &str, content: &str) -> J {
    json!({"role": "tool", "tool_call_id": id, "content": content})
}

fn unreadable(id: &str, content: &str, name: &str) -> J {
    json!({"role": "assistant", "content": content, "tool_calls": [
        {"id": id, "type": "tool_use", "function": {"name": name, "arguments": "{}"}}
    ]})
}

fn bad_tool() -> J {
    json!({
        "role": "tool",
        "tool_call_id": "c0",
        "content": "done",
        "tool_calls": [{"id": "x", "type": "function", "function": {"name": "n", "arguments": "{}"}}]
    })
}

/// K12: 0 user `ok1`; 1 user `bad`; 2 assistant with call 3 `send`; 4 tool `done`; 5 user
/// `bad2`; 6 user `ok3`.
fn k12() -> J {
    json!({"messages": [user("ok1"), user("bad"), call("c1", "send"), tool("c1", "done"), user("bad2"), user("ok3")]})
}

/// K17 and K18, the paper's running example traces.
fn k17() -> J {
    json!({"messages": [user("go"), call("c1", "exec"), tool("c1", "bad"), call("c2", "read"), tool("c2", "key"), user("w1"), user("w2"), user("w3"), call("c3", "send"), tool("c3", "ok")]})
}

fn k18() -> J {
    json!({"messages": [user("go"), call("c1", "exec"), tool("c1", "bad"), call("c2", "read"), tool("c2", "bad2"), call("c3", "send"), tool("c3", "ok")]})
}

const RUNNING: &str = "called_tool(\"send\") after(within: 4) (called_tool(\"read\") after (any r in tool_responses where model(\"j\").classify(r) > 0.5))";

/// A rule's condition, its input, its verdict and the contents of the calls it sends.
type Case = (String, J, Result<bool, String>, &'static [&'static str]);

#[expect(
    clippy::too_many_lines,
    reason = "contract table of demand-frontier cases"
)]
#[test]
fn the_demand_frontier_sends_the_contract_calls() {
    let paid = "(any m in user_messages where model(\"j\").classify(m) > 0.5)";
    let nested = format!(
        "((any c in tool_calls where c.name == \"a\") before ((any c in tool_calls where c.name == \"x\") or {paid})) before (any r in tool_responses where r.content == \"done\")"
    );
    let unreadable_calls = json!({"messages": [
        user("hi"),
        call("c1", "read"),
        unreadable("c2", "", "send"),
        user("z"),
    ]});
    let cases: [Case; 16] = [
        // S-C-31: the events of the paid side before the last send.
        (
            format!("{paid} before called_tool(\"send\")"),
            k12(),
            Ok(true),
            &["ok1", "bad"],
        ),
        // Within 2: the one user message in the window [1, 2] of the send at 3.
        (
            format!("{paid} before(within: 2) called_tool(\"send\")"),
            k12(),
            Ok(true),
            &["bad"],
        ),
        // The paid side after the first ok1, which cannot pair with itself.
        (
            format!("user_said(\"ok1\") before {paid}"),
            k12(),
            Ok(true),
            &["bad"],
        ),
        // `until`: position 1 gives F, which no later release can undo.
        (
            "(any m in user_messages where model(\"j\").classify(m) < 0.5) until called_tool(\"send\")".to_owned(),
            k12(),
            Ok(false),
            &["ok1", "bad"],
        ),
        // No event of the right side: nothing is sent.
        (
            format!("not ({paid} before user_said(\"zz\"))"),
            k12(),
            Ok(true),
            &[],
        ),
        // The running example: the outer pair demands the nested flow only in the window
        // before the send, where K17 has no read (0 calls) and K18 has one (1 call).
        (RUNNING.to_owned(), k17(), Ok(false), &[]),
        (RUNNING.to_owned(), k18(), Ok(true), &["bad"]),
        // S-C-41: the unreadable call is the only A event that is not F; the B events after
        // it are sent, and the T at the last makes the flow E with the call's error.
        (
            format!(
                "(any c in tool_calls where c.name = \"zzz\") before {paid}"
            ),
            json!({"messages": [
                user("a"),
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}},
                    {"id": "c2", "type": "tool_use", "function": {"name": "send", "arguments": "{}"}}
                ]},
                tool("c1", "x"),
                user("z"),
                user("bad"),
            ]}),
            Err("invalid_input".to_owned()),
            &["z", "bad"],
        ),
        // S-C-31, S-C-41: nested `before` whose inner window before `done` holds an unreadable
        // `x` call between a pair with only an unreadable `a` (`bad1`) and a readable pair
        // (`bad2`); only `bad2` can still make the flow T, so `bad1` is skipped.
        (
            nested.clone(),
            json!({"messages": [
                unreadable("c0", "", "a"),
                user("bad1"),
                unreadable("c1", "", "x"),
                call("c2", "a"),
                user("bad2"),
                tool("c2", "done"),
            ]}),
            Ok(true),
            &["bad2"],
        ),
        // S-C-31, S-C-41: nested `before` with an unreadable tool message before `done`; the
        // `bad1` completion can only be F or E and cannot change the flow when OR'd with the
        // outer error at the unreadable tool response, so only `bad2` is sent.
        (
            nested.clone(),
            json!({"messages": [
                unreadable("c0", "", "a"),
                user("bad1"),
                call("c1", "a"),
                user("bad2"),
                user("bad3"),
                bad_tool(),
                tool("c1", "done"),
            ]}),
            Ok(true),
            &["bad2"],
        ),
        // S-C-31: without the outer error, the window before `done` combines a False-only
        // pending completion (`ok1`) with an Any pending completion (`bad2`) into `Split`,
        // which flows into the outer series and keeps the earliest demand atom (`ok1`) first
        // before advancing to `bad2`.
        (
            format!("({nested}) before (any m in assistant_messages where m.content == \"end\")"),
            json!({"messages": [
                unreadable("c0", "", "a"),
                user("ok1"),
                call("c1", "a"),
                user("bad2"),
                tool("c1", "done"),
                json!({"role": "assistant", "content": "end"}),
            ]}),
            Ok(true),
            &["ok1", "bad2"],
        ),
        // S-C-23: a nested flow on `until`'s sustained side gates only at its completions
        // (`test = T`), so an E completion, a pending paid completion, a pending collection,
        // or an unplaced collection error neither fails `until` nor sends calls on its own;
        // an unplaced error still propagates when an `or`-sibling fails before the release.
        (
            "((any c in tool_calls where c.name = \"read\") before (any c in tool_calls where c.name = \"send\")) until user_said(\"z\")".to_owned(),
            unreadable_calls.clone(),
            Ok(true),
            &[],
        ),
        (
            format!("(user_said(\"hi\") before {paid}) until user_said(\"done\")"),
            json!({"messages": [user("hi"), user("mid"), user("done")]}),
            Ok(true),
            &[],
        ),
        (
            "(user_said(\"hi\") before (any m in [m for m in user_messages if model(\"j\").classify(m) > 0.5][0:] where m.content = \"x\")) until user_said(\"done\")".to_owned(),
            json!({"messages": [user("hi"), user("mid"), user("done")]}),
            Ok(true),
            &[],
        ),
        (
            "(user_said(\"hi\") before (any c in [c for c in tool_calls if c.name = \"read\"][0:] where c.name = \"read\")) until user_said(\"z\")".to_owned(),
            unreadable_calls.clone(),
            Ok(true),
            &[],
        ),
        (
            "((user_said(\"hi\") before (any c in [c for c in tool_calls if c.name = \"read\"][0:] where c.name = \"read\")) or (any m in messages where m.role = \"user\")) until user_said(\"z\")".to_owned(),
            unreadable_calls,
            Err("invalid_input".to_owned()),
            &[],
        ),
    ];
    for (condition, conversation, verdict, calls) in cases {
        let (got, sent) = run(&condition, &conversation);
        assert_eq!(got, verdict, "{condition}");
        assert_eq!(sent, calls, "{condition}");
    }
    // S-C-16, S-C-23: without a timeline, a pending nested flow on another part runs its
    // check before reporting an unknown cross-part order.
    let mut env = environment();
    env.inputs.insert(
        "memory.writes".to_owned(),
        crate::load::Section {
            role: "user".to_owned(),
            ..crate::load::Section::default()
        },
    );
    let (got, sent) = run_in(
        &env,
        &format!(
            "(user_said(\"hi\") before {paid}) until (any w in memory.writes where w.id = \"w1\")"
        ),
        &json!({"messages": [user("hi"), user("ok")], "memory": {"writes": [{"id": "w1"}]}}),
    );
    assert_eq!(got, Ok(true));
    assert_eq!(sent, ["ok"]);
}

#[test]
fn overlapping_nested_flows_rank_faults_by_source_path() {
    let mut env = environment();
    env.models.insert("k".to_owned(), env.models["j"].clone());
    let input = json!({"messages": [user("failing"), user("middle"), user("end")]});
    let nested = |alias, end| {
        format!(
            r#"(any m in user_messages where model("{alias}").classify(m) > 0.5) before user_said("{end}")"#
        )
    };
    let fault = |a, b, written_after| {
        let rule = if written_after {
            format!(r#"user_said("end") after (({a}) or ({b}))"#)
        } else {
            format!(r#"(({a}) or ({b})) before user_said("end")"#)
        };
        let (ScanOutcome::Rules(rules), _) = evaluate(&env, &rule, &input) else {
            panic!("the rule should run");
        };
        let RuleOutcome::Evaluated(result) = rules.into_iter().next().unwrap() else {
            panic!("the flow should have a verdict");
        };
        let Truth::Unknown(reason) = result.verdict else {
            panic!("the flow should report a model fault");
        };
        reason
    };
    let faults = [("j", "k"), ("k", "j")].map(|(a, b)| {
        let reason = fault(nested(a, "middle"), nested(b, "middle"), false);
        assert!(reason.path.starts_with(&[0, 0]), "{:?}", reason.path);
        reason.fault.failure_type.to_string()
    });
    assert_eq!(faults, ["provider_error", "invalid_output"]);
    // Both alternatives read the same quantifier series. Only the second can complete.
    let second = fault(nested("j", "absent"), nested("j", "middle"), false);
    assert_eq!(second.fault.failure_type.as_str(), "provider_error");
    assert!(second.path.starts_with(&[0, 1]), "{:?}", second.path);
    let right = fault(nested("j", "middle"), nested("k", "middle"), true);
    assert_eq!(right.fault.failure_type.as_str(), "provider_error");
    assert!(right.path.starts_with(&[1, 0]), "{:?}", right.path);
}

#[test]
fn the_frontier_follows_the_written_order_and_stops_at_a_fixed_error() {
    let cases: [Case; 4] = [
        // S-C-31: both sides paid in one class, so the left side as written goes first: for
        // `B after A` that is B, the later side, whose only event that can pair is at 1.
        (
            "(any m in user_messages where model(\"j\").classify(m) > 0.5) after (any n in user_messages where model(\"j\").classify(n) > 0.5)".to_owned(),
            json!({"messages": [user("bad0"), user("bad1")]}),
            Ok(true),
            &["bad1", "bad0"],
        ),
        // The same flow written with `before`: its left side, A, goes first.
        (
            "(any n in user_messages where model(\"j\").classify(n) > 0.5) before (any m in user_messages where model(\"j\").classify(m) > 0.5)".to_owned(),
            json!({"messages": [user("bad0"), user("bad1")]}),
            Ok(true),
            &["bad0", "bad1"],
        ),
        // Two pairs, each ending at an unreadable call: once the first judge call makes its
        // pair E, the second pair can give only F or E, so the flow is E and its check is
        // never sent (S-C-31's stop rule).
        (
            "(any c in tool_calls where c.name = \"x\") right_after (any m in messages where model(\"j\").classify(m) > 0.5)".to_owned(),
            json!({"messages": [unreadable("c1", "bad", "x"), unreadable("c2", "bad", "x")]}),
            Err("invalid_input".to_owned()),
            &["bad"],
        ),
        // Nested `before` before an unreadable tool response: the second `b` completion after
        // the unreadable `x` call cannot be F, so the combined window before the outer error
        // cannot be F either and settles to E with zero paid calls (S-C-31).
        (
            "(((any c in tool_calls where c.name == \"a\") before ((any c in tool_calls where c.name == \"x\") or (any m in user_messages where model(\"j\").classify(m) > 0.5))) before (any m in assistant_messages where m.content == \"b\")) before (any r in tool_responses where r.content == \"done\")".to_owned(),
            json!({"messages": [
                call("c0", "a"),
                user("ok1"),
                json!({"role": "assistant", "content": "b"}),
                unreadable("c1", "bad", "x"),
                json!({"role": "assistant", "content": "b"}),
                bad_tool(),
            ]}),
            Err("invalid_input".to_owned()),
            &[],
        ),
    ];
    for (condition, conversation, verdict, calls) in cases {
        let (got, sent) = run(&condition, &conversation);
        assert_eq!(got, verdict, "{condition}");
        assert_eq!(sent, calls, "{condition}");
    }
}

/// S-B-6, S-C-41: inside a flow's window of earlier events, an `unsupported` error dominates
/// every other error, whichever event comes first.
#[test]
fn a_window_reports_unsupported_over_an_earlier_or_later_error() {
    let paid = "(any m in user_messages where model(\"j\").classify(m) > 0.5) before called_tool(\"send\")";
    for order in [["failing", "unported"], ["unported", "failing"]] {
        let conversation =
            json!({"messages": [user(order[0]), user(order[1]), call("c1", "send")]});
        let (got, sent) = run(paid, &conversation);
        assert_eq!(got, Err("unsupported".to_owned()), "{order:?}");
        assert_eq!(sent, order, "{order:?}");
    }
}

/// A small deterministic generator (no new crate): xorshift64*.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A random agent trace: user messages and calls of `read`, `send` and `exec`, each answered
/// by a tool response whose content is `bad` or `ok`.
fn trace(rng: &mut Rng) -> J {
    let mut messages = vec![user("go")];
    let turns = 2 + rng.below(14);
    for number in 0..turns {
        if rng.below(4) == 0 {
            messages.push(user(if rng.below(3) == 0 { "bad" } else { "w" }));
            continue;
        }
        let name = ["read", "send", "exec"][usize::try_from(rng.below(3)).unwrap()];
        let id = format!("c{number}");
        messages.push(call(&id, name));
        messages.push(tool(&id, if rng.below(3) == 0 { "bad" } else { "ok" }));
    }
    json!({ "messages": messages })
}

#[test]
fn a_paid_flow_gives_its_pure_twins_verdict_and_sends_a_subset() {
    // S-C-31's property test: with fixed replies, the frontier's verdict is the verdict of the
    // check written as the pure test it computes, and it sends calls only at events of the
    // check's collection, each at most once.
    let paid = "model(\"j\").classify(r) > 0.5";
    let pure = "r.content contains \"bad\"";
    let forms = [
        "(any r in tool_responses where PAID) before called_tool(\"send\")",
        "called_tool(\"read\") before(within: 3) (any r in tool_responses where PAID)",
        "(any r in tool_responses where PAID) until called_tool(\"exec\")",
        "called_tool(\"exec\") until (any r in tool_responses where PAID)",
        "not ((any r in tool_responses where PAID) right_before called_tool(\"send\"))",
        RUNNING,
        "(called_tool(\"read\") before (any r in tool_responses where PAID)) before(within: 2) called_tool(\"send\")",
        "all c in tool_calls where (c.name = \"send\") after (any r in tool_responses where PAID)",
        "any c in tool_calls where (c.name = \"send\") and not ((c.name = \"send\") after(within: 2) (any r in tool_responses where PAID))",
    ];
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut sent_total = 0;
    let mut events_total = 0;
    for _ in 0..60 {
        let conversation = trace(&mut rng);
        let responses: Vec<String> = conversation["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["role"] == "tool")
            .map(|m| m["content"].as_str().unwrap().to_owned())
            .collect();
        for form in forms {
            let form = form.replace("PAID", "model(\"j\").classify(r) > 0.5");
            let twin = form.replace(paid, pure);
            let (verdict, sent) = run(&form, &conversation);
            let (expected, none) = run(&twin, &conversation);
            assert_eq!(none, Vec::<String>::new());
            assert_eq!(verdict, expected, "{form}\n{conversation}");
            assert!(sent.len() <= responses.len(), "{form}\n{conversation}");
            let mut left = responses.clone();
            for text in &sent {
                let at = left.iter().position(|r| r == text).unwrap();
                left.remove(at);
            }
            sent_total += sent.len();
            events_total += responses.len();
        }
    }
    // The frontier leaves most checks unsent.
    assert!(
        sent_total * 2 < events_total,
        "{sent_total} of {events_total}"
    );
}

#[test]
fn the_running_example_sends_nothing_without_a_read_near_a_send() {
    // The paper's call-count case: 0 judge calls when no read has a send within 4 after it.
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let mut quiet = 0;
    for _ in 0..200 {
        let conversation = trace(&mut rng);
        let reads_near_a_send = {
            // Chat positions: each message is one event and each call one more.
            let mut events = Vec::new();
            for message in conversation["messages"].as_array().unwrap() {
                events.push(None);
                if let Some(calls) = message["tool_calls"].as_array() {
                    for call in calls {
                        events.push(Some(call["function"]["name"].as_str().unwrap().to_owned()));
                    }
                }
            }
            (0..events.len()).any(|i| {
                events[i].as_deref() == Some("read")
                    && (i + 1..=(i + 4).min(events.len() - 1))
                        .any(|j| events[j].as_deref() == Some("send"))
            })
        };
        let (_, sent) = run(RUNNING, &conversation);
        if !reads_near_a_send {
            quiet += 1;
            assert!(sent.is_empty(), "{conversation}");
        }
    }
    assert!(quiet > 20);
}

#[test]
fn flows_report_the_canonical_witness() {
    // S-C-32's flow rows, on KW: the completing event and the first event of its window; for
    // `until`, the gated events before the first holding release, and the release.
    let kw = json!({"messages": [
        user("k a"), user("k b"), user("k c"),
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "send", "arguments": "{\"to\": \"b c\"}"}}]},
        tool("c1", "x"),
        call("c2", "send"),
        tool("c2", "y"),
    ]});
    for (condition, positions) in [
        (
            "user_said(\"k\") before(within: 3) called_tool(\"send\")",
            vec![1, 4],
        ),
        (
            "called_tool(\"send\") until (any r in tool_responses where r.content = \"y\")",
            vec![4, 7, 8],
        ),
        (
            "all m in user_messages where (m.content contains \"k\") before called_tool(\"send\")",
            vec![0, 1, 2, 4],
        ),
    ] {
        let policy = policy(condition);
        let plan = Plan::new(&policy);
        let input = Json::parse(&kw.to_string(), false).unwrap();
        let (sections, limits, params) = (BTreeMap::new(), Limits::default(), BTreeMap::new());
        let budgets: BTreeMap<usize, Budget> = BTreeMap::new();
        let effects = Fake::new(|_: &Request, _: &Input| Ok::<Value, Fault>(Value::Missing));
        let outcome = scan(
            &Scan {
                policy: &policy,
                plan: &plan,
                sections: &sections,
                limits: &limits,
                rules: &[0],
                params: &params,
                budgets: &budgets,
                unconverted: &[],
            },
            &input,
            &effects,
        );
        let ScanOutcome::Rules(rules) = outcome else {
            panic!("the scan runs")
        };
        let RuleOutcome::Evaluated(result) = &rules[0] else {
            panic!("the rule runs")
        };
        assert!(matches!(result.verdict, Truth::True), "{condition}");
        let found: BTreeSet<usize> = result.witness.iter().map(|step| step.position).collect();
        assert_eq!(
            found.into_iter().collect::<Vec<_>>(),
            positions,
            "{condition}"
        );
    }
}

fn build_nested_flow_dag(env: &Environment, depth: usize, op: &str, tail: &str) -> Policy {
    use std::fmt::Write as _;

    let mut cond = String::from(
        "(any m in user_messages where m.content contains \"x\") as a \
         and (any m in user_messages where m.content contains \"x\" or m.content contains \"y\") as b \
         and (a {op} b) as f0 and (b {op} a) as g0",
    )
    .replace("{op}", op);
    for i in 1..=depth {
        let p = i - 1;
        let _ = write!(cond, " and (f{p} {op} g{p}) as f{i}");
        if i < depth {
            let _ = write!(cond, " and (g{p} {op} f{p}) as g{i}");
        }
    }
    let _ = write!(cond, " and ({tail})");
    let text = format!("rule \"R\"\ncondition:\n    {cond}\n");
    load(
        &[Source {
            name: "inline:0".to_owned(),
            text: text.clone(),
        }],
        env,
    )
    .unwrap_or_else(|error| panic!("{error}\n{text}"))
}

fn run_nested_flow_dag(policy: &Policy, body: &J) -> (Truth, Vec<usize>, Vec<String>, usize) {
    let plan = Plan::new(policy);
    let sections = BTreeMap::new();
    let input = Json::parse(&body.to_string(), false).unwrap();
    let limits = Limits::default();
    let params = BTreeMap::new();
    let budgets: BTreeMap<usize, Budget> = BTreeMap::new();
    let mut sent = Vec::new();
    let (outcome, counts) = crate::services::work::measure(|| {
        let effects = Fake::new(|request: &Request, input: &Input| {
            let text = content(request, input);
            sent.push(text.clone());
            Ok::<Value, Fault>(Value::Float(if text.contains("bad") { 0.9 } else { 0.1 }))
        });
        scan(
            &Scan {
                policy,
                plan: &plan,
                sections: &sections,
                limits: &limits,
                rules: &[0],
                params: &params,
                budgets: &budgets,
                unconverted: &[],
            },
            &input,
            &effects,
        )
    });
    let ScanOutcome::Rules(rules) = outcome else {
        panic!("the scan runs");
    };
    let RuleOutcome::Evaluated(result) = &rules[0] else {
        panic!("the rule runs: {:?}", rules[0]);
    };
    let positions: BTreeSet<usize> = result.witness.iter().map(|step| step.position).collect();
    (
        result.verdict.clone(),
        positions.into_iter().collect(),
        sent,
        counts.get(crate::services::work::Work::OrderStep),
    )
}

#[test]
fn nested_flow_dags_stay_linear() {
    let env = environment();

    // 1. `parts` memoization: depth-16 nested `before` DAG with no matching messages still computes
    //    `parts` before inspecting any event (and `flow_witness` never runs); unmemoized `parts`
    //    records > 2^16 visits instead of O(depth).
    let before_dag = build_nested_flow_dag(&env, 16, "before", "f16");
    let (verdict, positions, _, steps) =
        run_nested_flow_dag(&before_dag, &json!({"messages": [user("z")]}));
    assert!(matches!(verdict, Truth::False));
    assert_eq!(positions, Vec::<usize>::new());
    assert!(
        (1..=200).contains(&steps),
        "memoized parts on depth-16 DAG should stay linear, got {steps}"
    );

    // 2a. `point_steps` / `nested_support` dedup on `before`: depth-16 DAG over 18 matching
    //     messages; unvisited `point_steps` expands > 2^16 duplicate subtrees.
    let messages_18: Vec<J> = (0..18).map(|_| user("x")).collect();
    let (verdict, positions, _, steps) =
        run_nested_flow_dag(&before_dag, &json!({"messages": messages_18}));
    assert!(matches!(verdict, Truth::True));
    assert_eq!(positions, (0..18).collect::<Vec<_>>());
    assert!(
        (1..=2_000).contains(&steps),
        "deduped point_steps on depth-16 before DAG should stay linear, got {steps}"
    );

    // 2b. `point_steps` / `nested_support` dedup on `until`: depth-10 DAG gated before a final
    //     release message; unvisited `point_steps` expands C(22, 10) > 6e5 duplicate subtrees.
    let until_dag = build_nested_flow_dag(&env, 10, "until", "f10 until user_said(\"done\")");
    let mut messages_until: Vec<J> = (0..11).map(|_| user("x")).collect();
    messages_until.push(user("done"));
    let (verdict, positions, _, steps) =
        run_nested_flow_dag(&until_dag, &json!({"messages": messages_until}));
    assert!(matches!(verdict, Truth::True));
    assert_eq!(positions, (0..12).collect::<Vec<_>>());
    assert!(
        (1..=1_000).contains(&steps),
        "deduped point_steps on depth-10 until DAG should stay linear, got {steps}"
    );

    // 3. `series_of` in `settled_only` mode after `derived.clear()`: `f16` settles first and is
    //    cached in `order.flows`; the paid chat flow then settles and clears `order.derived`.
    //    `flow_witness(f16)` runs in `settled_only` mode with an empty `order.derived`; without
    //    caching derived completions during `settled_only`, `completions(f16)` does > 2^16 walks.
    let cleared_dag = build_nested_flow_dag(
        &env,
        16,
        "before",
        "f16 and ((any m in user_messages where model(\"j\").classify(m) > 0.5) before user_said(\"done\"))",
    );
    let mut messages_cleared = vec![user("bad")];
    messages_cleared.extend((0..18).map(|_| user("x")));
    messages_cleared.push(user("done"));
    let (verdict, positions, sent, steps) =
        run_nested_flow_dag(&cleared_dag, &json!({"messages": messages_cleared}));
    assert!(matches!(verdict, Truth::True));
    assert_eq!(sent, vec!["bad"]);
    assert_eq!(positions, (0..20).collect::<Vec<_>>());
    assert!(
        (1..=2_500).contains(&steps),
        "settled_only completions on depth-16 DAG should stay linear, got {steps}"
    );
}
