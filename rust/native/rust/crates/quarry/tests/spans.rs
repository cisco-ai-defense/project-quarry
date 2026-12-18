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

//! Spans and `collect:` through the oracle runner (S-C-13, S-D-27, S-G-19, S-G-33): a rule's
//! collection, its empty case, the bound on a kept list, and the list operations `union`,
//! `outermost` and `inside`. The expected results were verified against the Python engine.
//! Fake providers supply model spans in the shape returned by an adapter.

#[path = "support/oracle.rs"]
mod oracle;

use quarry::foundation::failure_type::FailureType;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use quarry::config::Configuration;
use quarry::engine::api::prepare;
use quarry::engine::fake::{FakeModels, FakeProvider};
use quarry::engine::{ScanOptions, Verdict};
use quarry::eval::Truth;
use quarry::eval::evidence::Level;
use quarry::extension::builders::{CopiedRun, PlacedText, TextBuilder};
use quarry::extension::provider::ProviderError;
use quarry::load::compiled::CompiledProgram;
use quarry::load::{Environment, Source, Version, load};
use quarry::pattern::interrupt::INTERVAL;
use quarry::program::driver::scan;
use quarry::program::{Extensions, Profile, Program};
use quarry::services::effect::{Services, Transport};
use quarry::services::json::Json;
use quarry::services::work::{Counts, Work};

use serde_json::{Value as J, json};

fn run(rule: &str, conversation: &J, config: &J) -> J {
    let case = json!({"id": "t", "rules": [rule], "conversation": conversation, "config": config});
    let line = case.to_string();
    std::thread::Builder::new()
        .stack_size(quarry::foundation::panic::EVALUATION_STACK)
        .spawn(move || oracle::run_line(&line))
        .unwrap()
        .join()
        .unwrap()
}

fn spans(result: &J) -> Vec<J> {
    result["matches"][0]["output"]["items"]
        .as_array()
        .map_or_else(Vec::new, |items| {
            items.iter().map(|item| item["value"].clone()).collect()
        })
}

fn span(position: u64, field: &str, start: u64, end: u64) -> J {
    json!({"position": position, "field": field, "start": start, "end": end})
}

const F_SPANS: &str = "rule \"Sp\"\nstrings:\n    $k = \"key\"\ncondition:\n    len(user_messages) > 0\ncollect:\n    $k.spans(messages)\n";

#[test]
fn a_collection_names_its_producer_and_items() {
    // S-G-19.
    let result = run(
        F_SPANS,
        &json!({"messages": [{"role": "user", "content": "a key and key"}]}),
        &J::Null,
    );
    assert_eq!(result["verdicts"]["Sp"], "match");
    let output = &result["matches"][0]["output"];
    assert_eq!(output["type"], "span_collection");
    assert_eq!(output["category"], J::Null);
    assert_eq!(output["source"]["kind"], "pattern");
    assert_eq!(output["source"]["name"], "$k");
    assert_eq!(spans(&result), [span(0, "", 2, 5), span(0, "", 10, 13)]);
    // Item ids are unique within the result.
    let ids: Vec<&J> = output["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| &item["item_id"])
        .collect();
    assert_ne!(ids[0], ids[1]);
}

#[test]
fn an_empty_collection_does_not_match() {
    // S-G-33: the condition held, the collection is empty, so the rule did not match.
    let result = run(
        F_SPANS,
        &json!({"messages": [{"role": "user", "content": "none"}]}),
        &J::Null,
    );
    assert_eq!(result["verdicts"]["Sp"], "no_match");
    assert_eq!(result["matches"], json!([]));
}

#[test]
fn a_kept_list_is_bounded_and_a_counted_one_is_not() {
    // S-C-13: a collection one span past the bound fails with `size_limit`; `len()` reads the
    // spans one at a time and is not bounded.
    let three = json!({"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}, {"role": "user", "content": "c"}]});
    let bound = json!({"limits": {"max_comprehension_size": 2}});
    let kept = run(
        "rule \"R\"\nstrings:\n    $x = \"[a-c]\" regex\ncondition: true\ncollect:\n    $x.spans(messages)\n",
        &three,
        &bound,
    );
    assert_eq!(kept["verdicts"]["R"], "fails size_limit");
    let counted = run(
        "rule \"R\"\nstrings:\n    $x = \"[a-c]\" regex\ncondition:\n    len($x.spans(messages)) = 3\n",
        &three,
        &bound,
    );
    assert_eq!(counted["verdicts"]["R"], "match");
}

#[test]
fn spans_follow_the_conversation_and_argument_paths() {
    // S-D-27a: a message's text, then its calls' argument values at their paths.
    let result = run(
        "rule \"R\"\nstrings:\n    $p = \"x\"\ncondition: true\ncollect:\n    $p.spans(messages)\n",
        &json!({"messages": [
            {"role": "user", "content": "x and x"},
            {"role": "assistant", "content": "ok x", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run", "arguments": "{\"a\": \"x1\", \"b\": [\"yx\", \"x\"]}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "x out"}
        ]}),
        &J::Null,
    );
    assert_eq!(
        spans(&result),
        [
            span(0, "", 0, 1),
            span(0, "", 6, 7),
            span(1, "", 3, 4),
            span(2, "arguments.a", 0, 1),
            span(2, "arguments.b.0", 1, 2),
            span(2, "arguments.b.1", 0, 1),
            span(3, "", 0, 1),
        ]
    );
}

#[test]
fn declared_input_spans_keep_the_item_and_field_when_extracting_and_comparing() {
    let rule = r#"rule "Located"
strings:
    $p = "ready"
    $q = "ready now"
variables:
    body = documents.notes[-1].body
    selected = $p.spans(body)
condition:
    body.extract(selected) == "…\nready\n…"
    and (any s in selected where s inside $q.spans(body))
    and not (any s in selected where s inside $q.spans(documents.header.body))
collect:
    selected
"#;
    let sources = json!({
        "inputs": {
            "documents.notes": {"content": ["title", "body"]},
            "documents.header": {"single": true, "content": ["body"]},
        }
    });
    let conversation = json!({
        "documents": {
            "notes": [{"id": "entry-1", "title": "inventory", "body": "é stock ready now and later"}],
            "header": {"body": "é stock ready now and later"},
        }
    });
    let result = run(rule, &conversation, &sources);
    assert_eq!(result["verdicts"]["Located"], "match", "{result}");
    assert_eq!(
        spans(&result),
        [json!({
            "position": 0, "field": "body", "start": 8, "end": 13,
            "source": {"input": "documents.notes", "item": "entry-1"}
        })],
    );
}

#[test]
fn input_section_field_spans_use_the_read_field_not_pointer_identity() {
    use quarry::load::{ContentField, Section};
    use quarry::services::json::JsonString;

    let rule = r#"rule "Located"
strings:
    $p = "ready"
condition:
    len($p.spans(documents.notes[0].body)) > 0
collect:
    $p.spans(documents.notes[0].body)
"#;
    let mut env = Environment::empty(Version::parse("2.0.0a1").expect("version"));
    env.inputs.insert(
        "documents.notes".to_owned(),
        Section {
            role: "user".to_owned(),
            content: ["title", "body"]
                .into_iter()
                .map(|name| ContentField {
                    name: name.to_owned(),
                    optional: false,
                })
                .collect(),
            ..Section::default()
        },
    );
    let policy = load(
        &[Source {
            name: "shared.rule".to_owned(),
            text: rule.to_owned(),
        }],
        &env,
    )
    .expect("rule loads");
    let loaded = prepare(
        Arc::new(CompiledProgram::new(policy, env.inputs)),
        Services::default().into(),
    );
    let shared = JsonString::new("ready");
    let item = Json::Object(Arc::from([
        (JsonString::new("id"), Json::String(JsonString::new("n1"))),
        (JsonString::new("title"), Json::String(shared.clone())),
        (JsonString::new("body"), Json::String(shared)),
    ]));
    let input = Json::Object(Arc::from([(
        JsonString::new("documents"),
        Json::Object(Arc::from([(
            JsonString::new("notes"),
            Json::Array(Arc::from([item])),
        )])),
    )]));
    let report = scan(&loaded, &input, &ScanOptions::default()).expect("scan completes");
    assert_eq!(report.validation_error, None);
    let rule = report.rule("Located").expect("rule reported");
    assert_eq!(rule.verdict, Verdict::Match);
    let span = &rule.output.as_ref().expect("collected output").items[0];
    assert_eq!(&*span.field, "body");
}

#[test]
fn expanding_a_scalar_argument_yields_no_spans_s_a_20() {
    // S-A-20 / C-418: `.*` expands only a JSON object or list, so `.spans()` and `text.extract`
    // on a scalar receiver hold nothing.
    let conversation = json!({"messages": [
        {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run", "arguments": "{\"a\": \"sudo x1\"}"}}]}
    ]});
    let scalar_expand = run(
        "rule \"R\"\nstrings:\n    $p = \"x\"\ncondition:\n    len($p.spans(tool_calls[0].arguments.a.*)) == 0\n",
        &conversation,
        &J::Null,
    );
    assert_eq!(scalar_expand["verdicts"]["R"], json!("match"));
    let scalar_extract = run(
        "rule \"R\"\nstrings:\n    $p = \"x\"\ncondition:\n    tool_calls[0].arguments.a.*.extract($p.spans(tool_calls[0].arguments.a.*), left=5, right=1) contains \"sudo\"\n",
        &conversation,
        &J::Null,
    );
    assert_eq!(scalar_extract["verdicts"]["R"], json!("no_match"));
}

#[test]
fn union_outermost_and_inside_combine_lists() {
    let conversation = json!({"messages": [{"role": "user", "content": "abcd abc"}]});
    let strings = "strings:\n    $long = \"abc\"\n    $short = \"bc\"\n";
    // `union`: both lists' spans in conversation order, a span both hold once.
    let union = run(
        &format!(
            "rule \"R\"\n{strings}condition: true\ncollect:\n    union($short.spans(messages), $long.spans(messages))\n"
        ),
        &conversation,
        &J::Null,
    );
    assert_eq!(union["matches"][0]["output"]["source"]["kind"], "union");
    assert_eq!(
        spans(&union),
        [
            span(0, "", 0, 3),
            span(0, "", 1, 3),
            span(0, "", 5, 8),
            span(0, "", 6, 8)
        ]
    );
    // `outermost`: the spans no other span of the list covers.
    let outer = run(
        &format!(
            "rule \"R\"\n{strings}condition: true\ncollect:\n    outermost(union($short.spans(messages), $long.spans(messages)))\n"
        ),
        &conversation,
        &J::Null,
    );
    assert_eq!(spans(&outer), [span(0, "", 0, 3), span(0, "", 5, 8)]);
    // `inside`: a candidate list keeps the spans some span of the other list covers, equal
    // edges included; one span tests as a condition.
    let inside = run(
        &format!(
            "rule \"R\"\n{strings}condition: true\ncollect:\n    [s for s in $short.spans(messages) if s inside $long.spans(messages)]\n"
        ),
        &conversation,
        &J::Null,
    );
    assert_eq!(spans(&inside), [span(0, "", 1, 3), span(0, "", 6, 8)]);
    let none = run(
        &format!(
            "rule \"R\"\n{strings}condition:\n    any s in $long.spans(messages) where s inside $short.spans(messages)\n"
        ),
        &conversation,
        &J::Null,
    );
    assert_eq!(none["verdicts"]["R"], "no_match");
    assert_outermost_whole_place_cases();
}

fn assert_outermost_whole_place_cases() {
    // `outermost` with whole places and labeled or cross-text model spans:
    // 1) an eliminated same-range model span cannot knock out its covering whole message;
    // 2) a surviving cross-text span drops a whole place it covers;
    // 3) an eliminated cross-text span cannot knock out its covering whole stretch.
    let document = quarry::config::yaml::read(
        &json!({
            "config_version": 3,
            "models": {"p": {
                "adapter": "fake", "model": "p",
                "spans": {
                    "input": {"builder": "content_join_ideographic_full_stop"},
                    "output": {"category": "X"},
                },
            }},
        })
        .to_string(),
    )
    .unwrap()
    .unwrap();
    let config = Configuration::from_mapping(&document, Path::new("."), false).unwrap();
    let single = json!({"messages": [{"role": "user", "content": "hello"}]});
    let triple = json!({"messages": [
        {"role": "user", "content": "A"},
        {"role": "user", "content": "B"},
        {"role": "user", "content": "C"},
    ]});
    let cases = [
        (
            "same-range labeled model span under whole message",
            &single,
            json!({"p": [{"op": "spans", "reply": [[0, 0, 5, 0.9, "PII"]]}]}),
            "outermost(union(messages, model(\"p\").spans(messages)))",
            (0, 0, 0, 5, None),
        ),
        (
            "whole message covered by cross-text model span",
            &triple,
            json!({"p": [{"op": "spans", "reply": [[0, 0, 5, 0.9, "ALL"]]}]}),
            "outermost(union(messages[1:2], model(\"p\").spans(messages)))",
            (0, 2, 0, 1, Some("ALL")),
        ),
        (
            "same-range cross-text model span under whole stretch",
            &triple,
            json!({"p": [{"op": "spans", "reply": [[0, 0, 5, 0.9, "ALL"]]}]}),
            "outermost(union(messages, model(\"p\").spans(messages)))",
            (0, 2, 0, 1, None),
        ),
    ];
    for (name, input_json, replies, expr, expected) in cases {
        let fake = Arc::new(FakeProvider::new(FakeModels::new(&replies, &json!({}))));
        let program = Program::load(
            &config,
            &[Source {
                name: "inline:0".to_owned(),
                text: format!("rule \"R\"\ncondition: true\ncollect:\n    {expr}\n"),
            }],
            Version::parse("2.0.0a1").unwrap(),
            Profile::Any,
            &|_, _| Some(Transport::Provider(Arc::clone(&fake) as _)),
        )
        .unwrap();
        let input = Json::parse(&input_json.to_string(), false).unwrap();
        let report = program.scan(&input, &ScanOptions::default()).unwrap();
        assert_eq!(
            report.evaluation_errors(),
            Vec::<(&str, &str, &str)>::new(),
            "{name}"
        );
        let items = &report.rule("R").unwrap().output.as_ref().unwrap().items;
        let summary: Vec<_> = items
            .iter()
            .map(|s| {
                (
                    s.position,
                    s.end_position,
                    s.start,
                    s.end,
                    s.label.as_deref(),
                )
            })
            .collect();
        assert_eq!(summary, [expected], "{name}");
    }
}

#[test]
fn text_extract_matches_the_recorded_windows() {
    // `text.extract` and `messages.extract` (S-D-27, S-G-41): 50 generated texts whose rule
    // compares cuts to recorded window renderings, plus six hand-written cases with
    // recorded verdicts.
    let fixture: Vec<J> =
        serde_json::from_str(include_str!("fixtures/extract.json")).expect("the fixture parses");
    assert_eq!(fixture.len(), 56);
    for entry in fixture {
        let line = entry["case"].to_string();
        let result = std::thread::Builder::new()
            .stack_size(quarry::foundation::panic::EVALUATION_STACK)
            .spawn(move || oracle::run_line(&line))
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(
            result["verdicts"]["R"], entry["python"],
            "{}: {}",
            entry["case"]["id"], entry["case"]["rules"][0]
        );
    }
}

#[test]
fn messages_extract_clamps_a_bound_larger_than_i64() {
    let result = run(
        "rule \"R\"\nstrings:\n    $x = \"x\"\ncondition:\n    any s in $x.spans(messages) where messages.extract(s, right=9223372036854775808) == \"x tail\"\n",
        &json!({"messages": [{"role": "user", "content": "x tail"}]}),
        &J::Null,
    );
    assert_eq!(result["verdicts"]["R"], "match", "{result}");
}

#[test]
fn messages_extract_ignores_unread_malformed_tool_calls_and_slices_utf8() {
    let deep_json = format!("{}{}{}", "{\"a\":".repeat(120), "1", "}".repeat(120));

    // 1. Span in a user message must not decode an unread assistant tool call whose JSON
    //    exceeds max_nesting_depth.
    let result = run(
        "rule \"R\"\nstrings:\n    $x = \"needle\"\ncondition:\n    any s in $x.spans(user_messages) where messages.extract(s, left=5, right=5) == \"find needle here\"\n",
        &json!({"messages": [
            {"role": "user", "content": "find needle here"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": deep_json}}
            ]}
        ]}),
        &J::Null,
    );
    assert_eq!(result["verdicts"]["R"], "match", "{result}");

    // 2. Span in one decoded tool call argument must not decode a sibling deep-JSON call.
    let sibling = run(
        "rule \"R\"\nstrings:\n    $x = \"needle\"\ncondition:\n    any s in $x.spans(tool_calls[0].arguments.cmd) where messages.extract(s, left=4, right=4) == \"run needle now\"\n",
        &json!({"messages": [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\": \"run needle now\"}"}},
                {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": deep_json}}
            ]}
        ]}),
        &J::Null,
    );
    assert_eq!(sibling["verdicts"]["R"], "match", "{sibling}");

    // 3. Multi-byte UTF-8 and long-text extraction slice by code point across both the
    //    ASCII and stride-indexed code-point paths.
    let utf8 = run(
        "rule \"R\"\nstrings:\n    $x = \"é\"\ncondition:\n    any s in $x.spans(messages) where messages.extract(s, left=2, right=2) == \"αβéγδ\"\n",
        &json!({"messages": [{"role": "user", "content": format!("{}zαβéγδw", "α ".repeat(2200))}]}),
        &J::Null,
    );
    assert_eq!(utf8["verdicts"]["R"], "match", "{utf8}");

    let long_ascii = run(
        "rule \"R\"\nstrings:\n    $x = \"needle\"\ncondition:\n    any s in $x.spans(messages) where messages.extract(s, left=3, right=3) == \"ab needle cd\"\n",
        &json!({"messages": [{"role": "user", "content": format!("{}ab needle cd", "x ".repeat(2200))}]}),
        &J::Null,
    );
    assert_eq!(long_ascii["verdicts"]["R"], "match", "{long_ascii}");
}

#[test]
fn streamed_readers_read_the_list_built_whole() {
    // S-C-13, PM-42: `len()`, `any` and `all` read a filter, `outermost()` and `union()` of
    // spans one span at a time; each must read the list `collect:` builds whole. The texts
    // hold more matches than a first batch, two strings and two texts.
    let text = "ab ".repeat(150);
    let conversation = json!({"messages": [
        {"role": "user", "content": text},
        {"role": "assistant", "content": format!("b{text}")},
    ]});
    let strings = "strings:\n    $a = \"a\"\n    $ab = \"ab\"\n    $b = \"b\"\n";
    let lists = [
        "$a.spans(messages)",
        "any of ($a, $ab).spans(messages)",
        "[s for s in $ab.spans(messages) if s.start > 40]",
        "union($a.spans(messages), $b.spans(messages))",
        "outermost(union($a.spans(messages), $ab.spans(messages)))",
        "outermost(union($b.spans(messages), [s for s in $ab.spans(messages) if s.start > 9]))",
        "union($a.spans(messages[1:] + messages[:1]), $b.spans(messages))",
        "outermost($a.spans(messages[1:] + messages[:1]))",
    ];
    for list in lists {
        let whole = run(
            &format!("rule \"R\"\n{strings}condition: true\ncollect:\n    {list}\n"),
            &conversation,
            &J::Null,
        );
        let kept = spans(&whole);
        assert!(kept.len() > 64, "{list}: {}", kept.len());
        let n = kept.len();
        let (first, last) = (&kept[0], &kept[n - 1]);
        let at = |span: &J| {
            format!(
                "s.position = {} and s.field = {} and s.start = {} and s.end = {}",
                span["position"], span["field"], span["start"], span["end"]
            )
        };
        let condition = format!(
            "len({list}) = {n} and not (len({list}) > {n}) and len({list}) > {} and\n    \
             (any s in {list} where {}) and (any s in {list} where {}) and\n    \
             (all s in {list} where s.end > s.start)",
            n - 1,
            at(first),
            at(last),
        );
        let streamed = run(
            &format!("rule \"R\"\n{strings}condition:\n    {condition}\n"),
            &conversation,
            &J::Null,
        );
        assert_eq!(streamed["verdicts"]["R"], "match", "{list}: {streamed}");
    }
}

#[test]
fn text_extract_caps_each_patterns_matches_before_outermost() {
    // After 256 matches of one pattern in one text, the next runs to the end of the text
    // The cap is per pattern, so 256 of one and one of another cut the tail. It applies
    // before `outermost()`, so a 257th match under a covering one keeps it.
    let tail = format!(" {}", "z".repeat(60));
    let cases = [
        (
            "strings:\n    $a = \"a\"\n    $b = \"b\"\n",
            "any of ($a, $b).spans(messages[0].content)",
            format!("{}b{tail}", "a ".repeat(256)),
            "no_match",
        ),
        (
            "strings:\n    $a = \"a\"\n    $run = \"a+\" regex\n",
            "outermost(any of ($a, $run).spans(messages[0].content))",
            format!("{}{tail}", "a".repeat(257)),
            "match",
        ),
        (
            "strings:\n    $a = \"a\"\n",
            "$a.spans(messages[0].content)",
            format!("{}{tail}", "a ".repeat(300)),
            "match",
        ),
    ];
    for (strings, list, text, verdict) in cases {
        let result = run(
            &format!(
                "rule \"R\"\n{strings}condition:\n    messages[0].content.extract({list}) contains \"zzzz\"\n"
            ),
            &json!({"messages": [{"role": "user", "content": text}]}),
            &J::Null,
        );
        assert_eq!(result["verdicts"]["R"], verdict, "{list}: {result}");
    }
}

#[test]
fn a_models_range_of_its_rendered_input_is_placed_in_the_messages_it_covers() {
    use quarry::config::Configuration;
    use quarry::engine::ScanOptions;
    use quarry::engine::fake::{FakeModels, FakeProvider};
    use quarry::load::{Source, Version};
    use quarry::program::{Profile, Program};
    use quarry::services::effect::Transport;
    use quarry::services::json::Json;
    use std::path::Path;
    use std::sync::Arc;

    // "abc。def" covers two messages, but only message 0 was sent to the provider.
    let invalid = [
        (
            "wrong_message",
            [1, 0, 1],
            "span message index is outside the messages the model was sent",
        ),
        ("too_long", [0, 6, 8], "span is outside message content"),
        (
            "separator",
            [0, 3, 4],
            "Inference model 'separator' returned a span of only the text the input builder added",
        ),
    ];
    let cases = [("Two", "p"), ("Many", "many")]
        .into_iter()
        .chain(invalid.iter().map(|&(alias, _, _)| (alias, alias)));
    let mut models = serde_json::Map::new();
    let mut sources = Vec::new();
    for (rule, alias) in cases {
        models.insert(
            alias.to_owned(),
            json!({
                "adapter": "fake", "model": alias,
                "spans": {
                    "input": {"builder": "content_join_ideographic_full_stop"},
                    "output": {"category": "X"},
                },
            }),
        );
        sources.push(Source {
            name: format!("inline:{rule}"),
            text: format!(
                "rule \"{rule}\"\ncondition: true\ncollect: model(\"{alias}\").spans(messages)"
            ),
        });
    }
    sources.push(Source {
        name: "inline:cut".to_owned(),
        text: "rule \"Cut\"\ncondition: len([s for s in model(\"p\").spans(messages) if messages.extract(s) = \"cd\"]) = 1".to_owned(),
    });
    let document = quarry::config::yaml::read(
        &json!({
            "config_version": 3, "limits": {"max_comprehension_items": 2}, "models": models,
        })
        .to_string(),
    )
    .unwrap()
    .unwrap();
    let config = Configuration::from_mapping(&document, Path::new("."), false).unwrap();
    let mut replies = json!({
        "p": [{"op": "spans", "reply": [[0, 2, 5, 0.9, null]]}],
        "many": [{"op": "spans", "reply": [[0, 0, 1, 0.9, null], [0, 1, 2, 0.9, null], [0, 4, 5, 0.9, null]]}],
    });
    for (alias, [message, start, end], _) in invalid {
        replies[alias] = json!([{"op": "spans", "reply": [[message, start, end, 0.9, null]]}]);
    }
    let fake = Arc::new(FakeProvider::new(FakeModels::new(&replies, &json!({}))));
    let program = Program::load(
        &config,
        &sources,
        Version::parse("2.0.0a1").unwrap(),
        Profile::Any,
        &|_, _| Some(Transport::Provider(Arc::clone(&fake) as _)),
    )
    .unwrap();
    let input = Json::parse(
        r#"{"messages": [{"role": "user", "content": "abc"}, {"role": "user", "content": "def"}]}"#,
        false,
    )
    .unwrap();
    let report = program
        .scan(
            &input,
            &ScanOptions {
                limits: program.limits.clone(),
                ..ScanOptions::default()
            },
        )
        .unwrap();

    assert_rendered_span_projection(&report);
    let bounds = (
        "Many",
        "size_limit",
        "model().spans() spans: at least 3, exceeding max_comprehension_items=2",
    );
    assert_eq!(
        report.evaluation_errors(),
        std::iter::once(bounds)
            .chain(invalid.map(|(alias, _, reason)| (alias, "invalid_output", reason)))
            .collect::<Vec<_>>(),
    );
}

#[test]
fn a_span_across_messages_reads_the_raw_arguments_of_a_call_between() {
    use quarry::config::Configuration;
    use quarry::engine::ScanOptions;
    use quarry::engine::fake::{FakeModels, FakeProvider};
    use quarry::load::{Source, Version};
    use quarry::program::{Profile, Program};
    use quarry::services::effect::Transport;
    use quarry::services::json::Json;
    use std::path::Path;
    use std::sync::Arc;

    // The model's range of "A。B" covers both messages. The scan reads the call between
    // them at its place (`ToolCall.place_texts`): its raw arguments, since `{}` has no value
    // and the deep arguments do not decode.
    let deep = format!("{}1{}", "{\"a\":".repeat(120), "}".repeat(120));
    for arguments in ["{}", deep.as_str()] {
        let document = quarry::config::yaml::read(
            &json!({
                "config_version": 3,
                "models": {"p": {
                    "adapter": "fake", "model": "p",
                    "spans": {
                        "input": {"builder": "content_join_ideographic_full_stop"},
                        "output": {"category": "X"},
                    },
                }},
            })
            .to_string(),
        )
        .unwrap()
        .unwrap();
        let config = Configuration::from_mapping(&document, Path::new("."), false).unwrap();
        let replies = json!({"p": [{"op": "spans", "reply": [[0, 0, 3, 0.9, null]]}]});
        let fake = Arc::new(FakeProvider::new(FakeModels::new(&replies, &json!({}))));
        let program = Program::load(
            &config,
            &[Source {
                name: "inline:0".to_owned(),
                text: format!(
                    "rule \"R\"\ncondition: any s in model(\"p\").spans(messages) where messages.extract(s) = {}",
                    json!(format!("A{arguments}B"))
                ),
            }],
            Version::parse("2.0.0a1").unwrap(),
            Profile::Any,
            &|_, _| Some(Transport::Provider(Arc::clone(&fake) as _)),
        )
        .unwrap();
        let conversation = json!({"messages": [
            {"role": "assistant", "content": "A", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "run", "arguments": arguments}}
            ]},
            {"role": "user", "content": "B"},
        ]});
        let input = Json::parse(&conversation.to_string(), false).unwrap();
        let options = ScanOptions {
            limits: program.limits.clone(),
            ..ScanOptions::default()
        };
        let report = program.scan(&input, &options).unwrap();
        assert_eq!(report.evaluation_errors(), Vec::<(&str, &str, &str)>::new());
        assert_eq!(report.rule_matches(), ["R"], "{arguments}");
    }
}

struct SelectedArguments {
    wrong_offset: bool,
}

impl TextBuilder for SelectedArguments {
    fn render(&self, messages: &str) -> Result<String, ProviderError> {
        self.placed(messages).map(|placed| placed.text)
    }

    fn placed(&self, messages: &str) -> Result<PlacedText, ProviderError> {
        let messages: J = serde_json::from_str(messages).expect("builder input is JSON");
        let calls = &messages[0]["tool_calls"];
        let first: J =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        let selected = first["ops"][0]["path"].as_str().unwrap();
        let raw = calls[1]["function"]["arguments"].as_str().unwrap();
        let selected_end = selected.chars().count();
        let raw_start = selected_end + 3;
        Ok(PlacedText {
            text: format!("{selected} | {raw}"),
            runs: vec![
                CopiedRun {
                    start: 0,
                    end: selected_end,
                    message: 0,
                    source_start: usize::from(self.wrong_offset),
                    call: Some((0, Some(["ops", "0", "path"].map(str::to_owned).to_vec()))),
                },
                CopiedRun {
                    start: raw_start,
                    end: raw_start + raw.chars().count(),
                    message: 0,
                    call: Some((1, None)),
                    source_start: 0,
                },
            ],
            last: Some(0),
        })
    }

    fn identity(&self) -> &'static str {
        "selected-arguments"
    }
}

#[test]
fn spans_from_a_host_builder_follow_nested_and_raw_arguments() {
    let config = Configuration::from_mapping(
        &quarry::config::yaml::read("config_version: 3\nmodels:\n  m:\n    adapter: fake\n    model: host-builder-spans\n    spans: {input: {builder: selected_args}, output: {category: ARG}}\n").unwrap().unwrap(),
        Path::new("."), false,
    ).unwrap();
    let rule = concat!(
        "rule \"R\"\ncondition:\n    len(model(\"m\").spans(messages)) = 2\n",
        "collect:\n    model(\"m\").spans(messages)\n"
    );
    let mut args = serde_json::Map::new();
    for index in 0..17 {
        args.insert(format!("other{index}"), json!(false));
    }
    args.insert("ops".into(), json!([{"path": "permit"}]));
    let input = Json::parse(&json!({"messages": [{"role": "assistant", "content": null, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "check", "arguments": J::Object(args).to_string()}},
        {"id": "c2", "type": "function", "function": {"name": "check", "arguments": "{\"ok\":0}"}},
    ]}]}).to_string(), false).unwrap();
    let provider = Arc::new(FakeProvider::new(FakeModels::new(
        &json!({"m": [{"op": "spans", "reply": [[0, 0, 6, 0.9, null], [0, 9, 17, 0.8, null]]}]}),
        &json!({}),
    )));
    let run = |wrong_offset| {
        let mut extensions = Extensions::default();
        extensions.builders.text.insert(
            "selected_args".into(),
            Arc::new(SelectedArguments { wrong_offset }),
        );
        let program = Program::load_with(
            &config,
            &[Source {
                name: "inline:0".to_owned(),
                text: rule.to_owned(),
            }],
            Version::parse("2.0.0a1").unwrap(),
            Profile::Any,
            &|_, _| Ok(Some(Transport::Provider(Arc::clone(&provider) as _))),
            &extensions,
            &|_, _| None,
        )
        .expect("the host builder is registered");
        program.scan(&input, &ScanOptions::default()).expect("scan")
    };
    let invalid = run(true);
    assert_eq!(invalid.failure_types().get("R"), Some(&"configuration"));
    assert!(
        invalid.evaluation_errors()[0]
            .2
            .contains("invalid rendering ranges")
    );
    assert!(
        provider.received().is_empty(),
        "an inconsistent rendering cannot be sent"
    );
    let report = run(false);
    assert_eq!(
        report.rule_matches(),
        ["R"],
        "{:?}",
        report.evaluation_errors()
    );
    let output = report.rule("R").unwrap().output.as_ref().unwrap();
    let spans: Vec<_> = output.items.iter().map(|span| span.to_json()).collect();
    assert_eq!(spans[0]["field"], "arguments.ops.0.path");
    assert_eq!(spans[0]["end"], 6);
    assert_eq!(spans[1]["field"], "raw_arguments");
    assert_eq!(spans[1]["end"], 8);
}

#[test]
fn a_derived_messages_value_reads_the_messages_it_holds() {
    // Reading a message comprehension fails when it holds an unreadable assistant message.
    // The conversation and its slices read at places and match.
    let bad = json!({"messages": [
        {"role": "user", "content": "needle"},
        {"role": "assistant", "content": "oops", "tool_call_id": "bad"},
    ]});
    let read = |receiver: &str| {
        run(
            &rule(
                "    $n = \"needle\"",
                &format!(
                    "any s in $n.spans(user_messages) where {receiver}.extract(s) = \"needle\""
                ),
            ),
            &bad,
            &J::Null,
        )
    };
    let derived = read("([m for m in messages if m.message_index >= 0])");
    assert_eq!(derived["verdicts"]["R"], "fails invalid_input", "{derived}");
    assert_eq!(
        derived["evaluation_errors"]["R"],
        "Message at index 1 (role assistant) carries 'tool_call_id', which only a tool or user message carries"
    );
    for receiver in ["messages", "messages[0:]"] {
        let result = read(receiver);
        assert_eq!(result["verdicts"]["R"], "match", "{receiver}: {result}");
    }
}

#[test]
fn a_raw_argument_span_of_an_unselected_call_is_not_selected() {
    let conversation = json!({"messages": [
        {"role": "assistant", "content": "A", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "run", "arguments": "{\"cmd\":\"needle\"}"}}
        ]},
        {"role": "user", "content": "hello"},
    ]});
    let read = |receiver: &str| {
        run(
            &rule(
                "    $n = \"needle\"",
                &format!(
                    "any s in $n.spans(tool_calls[0].raw_arguments) where {receiver}.extract(s) = \"needle\""
                ),
            ),
            &conversation,
            &J::Null,
        )
    };
    let unselected = read("user_messages");
    assert_eq!(
        unselected["verdicts"]["R"], "fails invalid_input",
        "{unselected}"
    );
    assert_eq!(
        unselected["evaluation_errors"]["R"],
        "span message is not selected by this Messages value"
    );
    let selected = read("messages");
    assert_eq!(selected["verdicts"]["R"], "match", "{selected}");
}

fn assert_rendered_span_projection(report: &quarry::engine::ScanReport) {
    assert_eq!(report.rule_matches(), ["Two", "Cut"]);
    let output = report.rules[0].output.as_ref().unwrap();
    assert_eq!(output.category.as_deref(), Some("X"));
    let wire = output.to_wire_json(&mut quarry::eval::span::Ids::default());
    let [item] = wire["items"].as_array().unwrap().as_slice() else {
        panic!("one rendered span");
    };
    assert_eq!(
        item["value"],
        json!({
            "position": 0, "field": "", "start": 2, "end": 1, "end_position": 1, "end_field": "",
            "score": {"value": 0.9}, "found_in": {"message_index": 0, "start": 2, "end": 5},
            "message_index": 0, "end_message_index": 1,
            "source_ranges": [
                {"message_index": 0, "start": 2, "end": 3},
                {"message_index": 1, "start": 0, "end": 1}
            ],
            "source_unmapped": true,
        })
    );
}

fn rule(strings: &str, condition: &str) -> String {
    let strings = if strings.is_empty() {
        String::new()
    } else {
        format!("strings:\n{strings}\n")
    };
    format!("rule \"R\"\n{strings}condition:\n    {condition}\n")
}

fn message(text: &str) -> J {
    json!({"messages": [{"role": "user", "content": text}]})
}

fn arguments(value: &J) -> J {
    json!({"messages": [{
        "role": "assistant", "content": "", "tool_calls": [{
            "id": "c0", "type": "function",
            "function": {"name": "run", "arguments": value.to_string()}
        }]
    }]})
}

fn span_work(
    source: &str,
    input: &J,
    deadline: Option<(Work, usize)>,
) -> (quarry::eval::RuleResult, Counts) {
    oracle::measured(source, input, &json!({"config_version": 3}), deadline)
}

#[test]
fn the_first_long_span_read_builds_no_pattern_searches() {
    let strings = r#"    $s = "item[0-9]+" regex
    $t = "ticket[0-9]+" regex fullword"#;
    let condition = "len($s.spans(messages)) == 1 and len($t.spans(messages)) == 1";
    let mut text = "routine ".repeat(INTERVAL / "routine ".len() + 1);
    text.push_str("item42 ticket34");
    let (result, counts) = span_work(
        &rule(strings, condition),
        &message(&text),
        Some((Work::PatternCharge, usize::MAX)),
    );
    assert_eq!(result.verdict, Truth::True);
    assert!(counts.get(Work::PatternCharge) >= INTERVAL);
    assert_eq!(counts.get(Work::PatternBuild), 0);
}

#[test]
fn reading_spans_visits_work_in_step_with_the_request() {
    let strings = "    $s = \"a\"\n    $t = \"a\" nocase";
    let cases = [
        (
            "filter",
            "[c for c in $s.spans(messages) if c inside messages]",
        ),
        (
            "union",
            "union(any of ($s, $t).spans(messages), outermost(messages))",
        ),
    ];
    for (name, reader) in cases {
        let source = rule(strings, &format!("true\ncollect:\n    {reader}"));
        for list in [false, true] {
            let work = |size: usize| {
                let input = if list {
                    arguments(&json!({"items": vec!["a"; size]}))
                } else {
                    message(&"a ".repeat(size))
                };
                let (result, work) = span_work(&source, &input, None);
                assert_eq!(result.verdict, Truth::True);
                assert!(result.output.unwrap().items.len() >= size);
                work.get(Work::UnionItem) + work.get(Work::TextValue) + work.get(Work::PlacedSpan)
            };
            let small = work(32);
            let large = work(512);
            assert!(
                large <= 40 * small,
                "{name}, arguments={list}: 16 times the input visited {large}/{small} units"
            );
        }
    }
}

#[test]
fn boolean_presence_of_an_individual_regex_does_not_build_a_range() {
    let source = rule(
        r#"    $p = "[qsvyz]{10}" regex"#,
        "$p in messages[0].content",
    );
    let input = message("prefix qsvyzsvzyq suffix");
    let (result, work) = span_work(&source, &input, None);
    assert_eq!(result.verdict, Truth::True);
    assert_eq!(work.get(Work::MatchedRange), 0);
}

#[test]
fn bounded_sums_and_merged_span_counts_visit_only_a_prefix() {
    for (strings, condition, text, bound) in [
        (
            "    $a = \"a\" regex\n    $b = \"b\" regex",
            "(#a in messages[0].content) + (#b in messages[0].content) > 15",
            "a b ",
            32,
        ),
        (
            "    $p0 = \"^rm\" regex\n    $p1 = \"r[m](?:)\" regex",
            "len(any of ($p*).spans(messages[0].content)) > 2",
            "rm é ",
            12,
        ),
    ] {
        let source = rule(strings, condition);
        let (result, work) = span_work(&source, &message(&text.repeat(4096)), None);
        assert_eq!(result.verdict, Truth::True, "{condition}");
        let merged = work.get(Work::MergedRange);
        assert!((1..=bound).contains(&merged), "{condition}: {work:?}");
        assert!(
            (1..=bound).contains(&work.get(Work::MatchedRange)),
            "{condition}: {work:?}"
        );
    }
}

#[test]
fn a_count_of_many_patterns_stops_at_its_bound() {
    let words = (0..400).map(|i| format!("word{i}")).collect::<Vec<_>>();
    let text = words.join(" ").repeat(200);
    let input = message(&text);
    for (flags, condition, matches_needed) in [
        ("", "any m in messages where #l* in m.content > 0", 1),
        (
            " regex",
            "len(any of ($l*).spans(messages[0].content)) > 0",
            1,
        ),
        (
            " regex",
            "len(any of ($l*).spans(messages[0].content)) > 1",
            2,
        ),
    ] {
        let mut strings = String::new();
        for (i, word) in words.iter().enumerate() {
            writeln!(strings, "    $l{i} = \"{word} \"{flags}").unwrap();
        }
        let (result, work) = span_work(
            &rule(strings.trim_end(), condition),
            &input,
            Some((Work::PatternCharge, usize::MAX)),
        );
        assert_eq!(result.verdict, Truth::True, "{condition}");
        assert_eq!(work.get(Work::SearchedText), 1, "{condition}: {work:?}");
        assert_eq!(
            work.get(Work::MatchedRange),
            matches_needed,
            "{condition}: {work:?}"
        );
        assert_eq!(
            work.get(Work::MergedRange),
            matches_needed,
            "{condition}: {work:?}"
        );
        // The regex path can charge a pass over the text before reading its matches.
        // Neither form should rescan the text for each declared pattern.
        assert!(
            work.get(Work::PatternCharge) <= 2 * text.len() + INTERVAL,
            "{condition}: {work:?}"
        );
    }
}

#[test]
fn counting_many_regexes_merges_each_range_once() {
    let words = [
        "return", "def", "class", "self", "import", "from", "if", "else",
    ];
    let mut strings = String::new();
    for copies in 0..4 {
        for (word, term) in words.iter().enumerate() {
            let before = "(?:".repeat(copies);
            let after = ")".repeat(copies);
            let index = copies * words.len() + word;
            writeln!(
                strings,
                r#"    $s{index} = "(?-u:\b){before}{term}{after}(?-u:\b)" regex"#
            )
            .unwrap();
        }
    }
    let text = (0..256).fold(String::new(), |mut out, index| {
        writeln!(
            out,
            "entry_{index}: src/module_{index}.py {}",
            words[index % words.len()]
        )
        .unwrap();
        out
    });
    // A nonliteral right operand requests the complete count.
    let source = rule(
        strings.trim_end(),
        "#s* in messages[0].content == 256 * len(messages)",
    );
    let (result, counts) = span_work(&source, &message(&text), None);
    assert_eq!(result.verdict, Truth::True);
    assert_eq!(counts.get(Work::MergedRange), 4 * 256, "{counts:?}");
}

#[test]
fn a_count_of_many_texts_stops_searching_at_its_bound() {
    let input = arguments(&json!({"x": vec!["rm"; 128]}));
    let source = rule("    $p = \"r[m]\" regex", "#p in tool_calls > 10");
    let (result, counts) = span_work(&source, &input, None);
    assert_eq!(result.verdict, Truth::True);
    assert_eq!(counts.get(Work::SearchedText), 11);
}

#[test]
fn a_regex_test_visits_argument_texts_in_linear_work() {
    let size = 256;
    let mut items = vec!["ab"; size - 1];
    items.push("z1");
    let input = arguments(&json!({"x": items}));
    for (condition, bound) in [
        ("any c in tool_calls where $p in c.arguments.x", size + 3),
        (
            "any c in tool_calls where c.arguments.x ~ \"z[0-9]\"",
            size + 3,
        ),
        // A wildcard reads the argument leaves to place them, then collects the search texts.
        (
            "any c in tool_calls where $p in c.arguments.*",
            2 * size + 3,
        ),
    ] {
        let source = rule("    $p = \"z[0-9]\" regex", condition);
        let (result, work) = span_work(&source, &input, None);
        assert_eq!(result.verdict, Truth::True, "{condition}");
        let visited = work.get(Work::TextValue);
        assert!((size..=bound).contains(&visited), "{condition}: {work:?}");
    }
    // Multiple span readers over one call's decoded arguments rank its fields once.
    let matched = arguments(&json!({"x": vec!["z1"; size]}));
    let terms = (0..16)
        .map(|i| format!("len($p.spans(c.arguments.x[{i}])) == 1"))
        .collect::<Vec<_>>()
        .join(" and ");
    let source = rule(
        "    $p = \"z[0-9]\" regex",
        &format!("any c in tool_calls where {terms}"),
    );
    let (result, work) = span_work(&source, &matched, None);
    assert_eq!(result.verdict, Truth::True);
    assert!(
        work.get(Work::TextValue) <= size + 20,
        "repeated argument field spans: {work:?}"
    );

    let source = rule(
        "    $p = \"z[0-9]\" regex",
        "any c in tool_calls where len($p.spans(c.raw_arguments)) == 256",
    );
    let (result, work) = span_work(&source, &matched, None);
    assert_eq!(result.verdict, Truth::True);
    assert_eq!(work.get(Work::TextValue), 0, "raw_arguments: {work:?}");
}

#[test]
fn whole_place_filters_leave_the_excluded_text_unsearched() {
    let mut input = arguments(&json!({"ids": "123456789 ".repeat(1024)}));
    let messages = input["messages"].as_array_mut().unwrap();
    messages.push(json!({"role": "tool", "tool_call_id": "c0", "content": "done"}));
    messages.push(json!({"role": "user", "content": "id 123456789"}));
    let strings = "    $d = \"[0-9]{9}\" regex fullword";
    let control = rule(strings, "len($d.spans(tool_calls)) == 1024");
    let (result, searched) = span_work(&control, &input, None);
    assert_eq!(result.verdict, Truth::True);
    assert!(searched.get(Work::PatternCharge) >= 10_240, "{searched:?}");
    let outside = "[c for c in $d.spans(messages) if not c inside tool_calls]";
    for condition in [
        format!("len(outermost({outside})) > 0"),
        format!("any c in {outside} where true"),
        format!("all c in {outside} where c.start >= 0"),
        "len([c for c in $d.spans(tool_responses) if not c inside $d.spans(tool_calls)]) = 0"
            .into(),
    ] {
        let source = rule(strings, &condition);
        let (result, work) = span_work(&source, &input, None);
        assert_eq!(result.verdict, Truth::True, "{condition}");
        assert!(work.get(Work::PatternCharge) < 128, "{condition}: {work:?}");
    }
}

#[test]
fn a_closed_list_of_spans_is_found_only_as_far_as_its_furthest_reader() {
    let input = message(&"123456789 ".repeat(64));
    let strings = "    $d = \"[0-9]{9}\" regex fullword";
    for candidates in [
        "outermost(union($d.spans(user_messages), $d.spans(tool_responses)))",
        "[c for c in union(union($d.spans(messages), $d.spans(user_messages)), $d.spans(messages)) if not c inside tool_calls]",
    ] {
        let single = format!("len({candidates}) > 31");
        let successive = (0..32)
            .map(|n| format!("len({candidates}) > {n}"))
            .collect::<Vec<_>>()
            .join(" and ");
        let placed = |condition: &str| {
            let (result, work) = span_work(&rule(strings, condition), &input, None);
            assert_eq!(result.verdict, Truth::True);
            work.get(Work::PlacedSpan)
        };
        let once = placed(&single);
        assert!(once >= 32);
        assert_eq!(placed(&successive), once, "{candidates}");
    }
}

#[test]
fn tilde_passes_over_empty_matches_inside_code_points_in_one_walk() {
    // `(?-u:\B)` holds only between the two bytes of each `é`, and an empty match inside a
    // code point is no match, so `~` is false. The search walks the text once: a budget of
    // twice its bytes ends no search, where a search restarted after each `é` would charge
    // the remaining text again for every one of the 40,000.
    let text = "aé".repeat(40_000) + "a";
    let source = rule(
        r#"    $p = "(?-u:\B)|.*Z" regex"#,
        "messages[0].content ~ $p",
    );
    let (result, work) = span_work(
        &source,
        &message(&text),
        Some((Work::PatternCharge, 2 * text.len())),
    );
    assert_eq!(result.verdict, Truth::False, "{work:?}");
    assert!(
        work.get(Work::PatternCharge) <= text.len() + INTERVAL,
        "{work:?}"
    );

    // A short text takes the same answer: the empty match inside `é` does not hide the
    // match at 0 (Python 484d94b9 matches `\B|(?:x ){10}xéy`, `(?-u:\B)` here, C-158).
    let short = "x ".repeat(10) + "xéy";
    let source = rule(
        r#"    $p = "(?-u:\B)|(?:x ){10}xéy" regex"#,
        "messages[0].content ~ $p",
    );
    assert_eq!(
        span_work(&source, &message(&short), None).0.verdict,
        Truth::True
    );
}

#[test]
fn in_counts_and_spans_pass_over_empty_matches_inside_code_points_in_one_walk() {
    // The same regex for the readers of its matches. In the first text the only match is
    // `aZ` after the line break, and every empty match before it splits an `é`; a search
    // restarted after each one would walk on to the line break, where the `.*Z` from each
    // earlier start dies, again for every one of the 40,000. In the second text only the
    // empty match between the last two `é` starts at a code-point boundary, and it is no
    // match. The matches come from one walk of the text for the starts and one from each
    // start, on a long text as on a short one.
    let strings = r#"    $p = "(?-u:\B)|.*Z" regex"#;
    for (text, found) in [
        ("aé".repeat(40_000) + "\naZ", 1),
        ("aé".repeat(40_000) + "éé", 0),
        ("aé".repeat(5_000) + "\naZ", 1),
    ] {
        for (condition, holds) in [
            ("$p in messages[0].content", found == 1),
            (
                &*format!("len($p.spans(messages[0].content)) = {found}"),
                true,
            ),
            (&*format!("(#p in messages[0].content) = {found}"), true),
        ] {
            let (result, work) = span_work(
                &rule(strings, condition),
                &message(&text),
                Some((Work::PatternCharge, 4 * text.len())),
            );
            let expected = if holds { Truth::True } else { Truth::False };
            assert_eq!(
                result.verdict,
                expected,
                "{condition} on {} bytes: {work:?}",
                text.len()
            );
            assert!(
                work.get(Work::PatternCharge) <= 3 * text.len() + INTERVAL,
                "{condition} on {} bytes: {work:?}",
                text.len()
            );
        }
    }
}

#[test]
fn a_short_text_with_an_empty_match_inside_a_code_point_is_searched_in_one_walk_ki_944() {
    // Below the length at which a search checks for a stop, the crate's search of
    // `(?-u:\B)|z{10}` restarts one byte after the empty match inside the `é` and rescans the
    // text for each of its 65,534 bytes. Every reader takes the walk instead and answers as
    // `find` and `find_iter` do: no match in the first text, the ten `z` in the second.
    let strings = r#"    $m = "(?-u:\B)|z{10}" regex"#;
    for (text, found) in [
        ("a ".repeat(32_765) + "aéa", 0),
        ("a ".repeat(32_760) + "aéa zzzzzzzzzz", 1),
    ] {
        assert!(text.len() <= INTERVAL, "{} bytes", text.len());
        for (condition, holds) in [
            ("$m in messages[0].content", found == 1),
            ("messages[0].content ~ $m", found == 1),
            (&*format!("(#m in messages[0].content) = {found}"), true),
            (
                &*format!("len($m.spans(messages[0].content)) = {found}"),
                true,
            ),
        ] {
            let (result, work) = span_work(
                &rule(strings, condition),
                &message(&text),
                Some((Work::PatternCharge, 4 * text.len())),
            );
            let expected = if holds { Truth::True } else { Truth::False };
            assert_eq!(
                result.verdict,
                expected,
                "{condition} on {} bytes: {work:?}",
                text.len()
            );
            assert!(
                work.get(Work::PatternCharge) <= 3 * text.len() + INTERVAL,
                "{condition} on {} bytes: {work:?}",
                text.len()
            );
        }
    }
}

fn assert_pattern_deadline(strings: &str, condition: &str, text: &str, work: Work) {
    let source = rule(strings, condition);
    let input = message(text);
    let (finished, overall) = span_work(&source, &input, None);
    assert!(
        matches!(finished.verdict, Truth::True | Truth::False),
        "{condition}: {:?}",
        finished.verdict
    );
    let (result, stopped) = span_work(&source, &input, Some((work, 1)));
    let Truth::Unknown(reason) = result.verdict else {
        panic!(
            "{condition}: expected a stop, received {:?} after {stopped:?}",
            result.verdict
        );
    };
    assert_eq!(
        reason.fault.failure_type,
        FailureType::RuleTimeout,
        "{condition}"
    );
    let bound = match work {
        Work::OrderedRange => 64,
        Work::MergedRange => INTERVAL / std::mem::size_of::<quarry::pattern::Range>(),
        // The last short regex can finish its text before the accumulated charge is checked.
        _ => INTERVAL + text.len().min(INTERVAL),
    };
    let charged = stopped.get(work);
    assert!(
        charged > 0 && charged <= bound && charged < overall.get(work),
        "{condition}: {stopped:?} of {overall:?}"
    );
}

#[test]
fn pattern_readers_check_the_deadline_during_searches_and_merges() {
    let mut regexes = String::new();
    for n in 0..20 {
        writeln!(regexes, "    $s{n} = \"r[m]{n}?\" regex").unwrap();
    }
    let text = "rm é ".repeat(30_000);
    for condition in [
        "#s* in messages[0].content > 100000000",
        "len(any of ($s*).spans(messages)) > 100000000",
        "any s in any of ($s*).spans(messages) where s.start < 0",
    ] {
        assert_pattern_deadline(regexes.trim_end(), condition, &text, Work::PatternCharge);
    }
    assert_pattern_deadline(
        "    $s0 = \"rm\"\n    $s1 = \"M é\" nocase",
        "#s* in messages[0].content > 100000000",
        &text,
        Work::PatternCharge,
    );

    let mut duplicates = String::new();
    for n in 0..17 {
        // Distinct patterns with identical raw ranges exercise the ordered merge.
        writeln!(
            duplicates,
            "    $s{n} = \"{}r[m]{}\" regex",
            "(?:".repeat(n),
            ")".repeat(n)
        )
        .unwrap();
    }
    duplicates.push_str("    $s17 = \"RM\" nocase");
    assert_pattern_deadline(
        &duplicates,
        "len(any of ($s*).spans(messages[0].content)) = 30000",
        &text,
        Work::OrderedRange,
    );

    let same_range = "    $p0 = \"rm é rm é rm é \"\n    $p1 = \"RM É RM É RM É \" nocase\n    $p2 = \"r[m] é rm é rm é \" regex";
    assert_pattern_deadline(
        same_range,
        "len(any of ($p*).spans(messages[0].content)) > 512",
        &"rm é ".repeat(1536),
        Work::MergedRange,
    );
}

#[test]
fn materialized_span_algebra_stops_at_its_binding_deadline() {
    let strings = r#"    $a = "item"
    $b = "note""#;
    let input = json!({"messages": [
        {"role": "user", "content": "item note ".repeat(384)},
        {"role": "user", "content": "note item ".repeat(384)}
    ]});
    let selected = "messages[1:] + messages[:1]";
    for (collect, expected) in [
        (
            format!("union($a.spans({selected}), $b.spans({selected}))"),
            1536,
        ),
        (format!("outermost($a.spans({selected}))"), 768),
    ] {
        let source = rule(strings, &format!("true\ncollect:\n    {collect}"));
        let (completed, total) = span_work(&source, &input, None);
        assert_eq!(completed.output.unwrap().items.len(), expected);
        let (stopped, work) = span_work(&source, &input, Some((Work::UnionItem, 256)));
        let Truth::Unknown(reason) = stopped.verdict else {
            panic!("{collect}: collection completed at its deadline");
        };
        assert_eq!(reason.fault.failure_type, FailureType::RuleTimeout);
        assert!(stopped.output.is_none());
        assert!(work.get(Work::UnionItem) < total.get(Work::UnionItem));
    }
}

#[test]
fn literal_prefilters_and_rejected_matches_check_the_deadline() {
    let near_misses = "absent! ".repeat(32_768);
    let absent = json!((0..32).map(|n| format!("absent{n}")).collect::<Vec<_>>());
    let strings = format!("    $s0 = {absent}");
    for condition in [
        "len($s0.spans(messages[0].content)) > 0",
        "any m in user_messages where #s0 in m.content > 0",
        "len($s0.spans(messages + messages)) > 0",
    ] {
        assert_pattern_deadline(&strings, condition, &near_misses, Work::PatternCharge);
    }
    assert_pattern_deadline(
        &format!("{strings}\n    $s1 = \"ABSENT-EXTRA\" nocase"),
        "len(any of ($s*).spans(messages[0].content)) > 0",
        &near_misses,
        Work::PatternCharge,
    );
    assert_pattern_deadline(
        "",
        "any m in user_messages where count(m.content, pattern=\"absent0\") = 0",
        &near_misses,
        Work::PatternCharge,
    );
}

#[test]
fn a_string_of_many_regexes_checks_the_deadline_between_searches() {
    let patterns = (0..32)
        .map(|n| format!("\"[0-9]{{10}}x{n}\""))
        .collect::<Vec<_>>()
        .join(", ");
    // Keep every required literal present without a digit prefix. The counted repetitions
    // leave these regexes outside the bank's set, so the reader checks each one on its own.
    let mut text = String::new();
    for n in 0..32 {
        write!(text, " x{n}").unwrap();
    }
    text.push_str(&" lorem ipsum".repeat(256));
    assert_pattern_deadline(
        &format!("    $p = [{patterns}] regex"),
        "$p in messages",
        &text,
        Work::PatternCharge,
    );
}

fn slice_input() -> J {
    json!({
        "messages": [
            {
                "role": "assistant",
                "content": "prefix_SECRET",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "run",
                        "arguments": "{\"cmd\": \"prefix_SECRET\", \"args\": [\"skip\", \"prefix_SECRET\"]}"
                    }
                }]
            }
        ]
    })
}

#[test]
fn a_text_slice_does_not_keep_the_unsliced_place() {
    // S-D-27: a span on the suffix would otherwise use the offsets of the unsliced field.
    let conversation = slice_input();
    let unsliced = run(
        "rule \"R\"\nstrings:\n    $k = \"SECRET\"\ncondition: true\ncollect:\n    $k.spans(tool_calls[0].arguments.cmd)\n",
        &conversation,
        &J::Null,
    );
    assert_eq!(unsliced["verdicts"]["R"], "match");
    assert_eq!(spans(&unsliced), [span(1, "arguments.cmd", 7, 13)]);

    let indexed = run(
        "rule \"R\"\nstrings:\n    $k = \"SECRET\"\ncondition: true\ncollect:\n    $k.spans(tool_calls[0].arguments.args[1:][0])\n",
        &conversation,
        &J::Null,
    );
    assert_eq!(spans(&indexed), [span(1, "arguments.args.1", 7, 13)]);

    let bound = run(
        "rule \"R\"\nstrings:\n    $k = \"SECRET\"\ncondition:\n    tool_calls[0].arguments.args[1:] as argv and len($k.spans(argv[0])) = 1\n",
        &conversation,
        &J::Null,
    );
    assert_eq!(bound["verdicts"]["R"], "match");

    let sliced_value = run(
        "rule \"R\"\ncondition:\n    tool_calls[0].arguments.cmd[7:] == \"SECRET\"\n",
        &conversation,
        &J::Null,
    );
    assert_eq!(sliced_value["verdicts"]["R"], "match");

    for operand in [
        "tool_calls[0].arguments.cmd[7:]",
        "tool_calls[0].arguments.cmd[-6:]",
        "tool_calls[0].arguments.args[0][7:]",
        "tool_calls[0].arguments.args[1:]",
    ] {
        let result = run(
            &format!(
                "rule \"R\"\nstrings:\n    $k = \"SECRET\"\ncondition: true\ncollect:\n    $k.spans({operand})\n"
            ),
            &conversation,
            &J::Null,
        );
        assert_eq!(
            result["load"],
            json!({
                "error_type": "RuleValidationError",
                "chain": ["RuleValidationError"],
                "code": "pattern_operand",
                "message": format!(
                    "Rule 'R' (inline:0, line 6, column 14) does not compile: `{operand}` is not text of the conversation. Write `$k.spans(messages)`, or a field such as `m.content` or `c.arguments.command`; a span locates text in the conversation"
                )
            }),
            "{operand}"
        );
    }

    let capture = "$k in tool_calls[0].arguments.cmd[7:] as v";
    let used_capture = run(
        &format!(
            "rule \"R\"\nstrings:\n    $k = \"SECRET\"\ncondition:\n    ({capture}) and v = \"SECRET\"\n"
        ),
        &conversation,
        &J::Null,
    );
    assert_eq!(
        used_capture["load"],
        json!({
            "error_type": "RuleValidationError",
            "chain": ["RuleValidationError"],
            "code": "compile",
            "message": "Rule 'R' (inline:0, line 5, column 6) does not compile: `($k in tool_calls[0].arguments.cmd[7:]) as v` binds a value from text a rule builds. Bind from a field of the item, such as `$k in c.arguments.command as v`; each item of a list is searched on its own"
        })
    );
}

#[test]
fn ordered_pattern_offsets_in_a_private_joined_message() {
    let result = run(
        r#"private value "Joined"
value:
    message("user", join([x.content for x in messages if x.role == "user" or x.role == "assistant"], "\n"))
        if messages[-1].role == "user" or messages[-1].role == "developer"
        else messages[:0]
rule "Wrapper"
imports:
    joined_text = "Joined"
strings:
    $fixed_tag = "<system-reminder>"
    $fixed_marker = "marker:"
    $fixed_text = "text:"
    $path = "/example"
condition:
    any m in joined_text where
        all of ($fixed*) in m.content
        and $path in m.content
        and (@fixed_tag in m.content) < (@fixed_marker in m.content)
        and (@fixed_marker in m.content) < (@fixed_text in m.content)
        and (@fixed_text in m.content) < (@path in m.content)
        and (@fixed_text in m.content) == 29
"#,
        &json!({"messages": [
            {"role": "system", "content": "Excluded from the joined text"},
            {"role": "assistant", "content": "é🙂 <system-reminder> marker:"},
            {"role": "user", "content": "text: /example"},
        ]}),
        &J::Null,
    );
    assert_eq!(result["verdicts"]["Wrapper"], "match", "{result}");
}

#[test]
fn a_pattern_on_a_text_slice_cites_its_item_without_placing_a_span() {
    let input = Json::parse(&slice_input().to_string(), false).expect("conversation JSON");
    let environment = Environment::empty(Version::parse("2.0.0a1").expect("version"));
    let options = ScanOptions {
        explain: Some(Level::Full),
        ..ScanOptions::default()
    };
    for (condition, kind, path, position) in [
        (
            "(@k in messages[0].content[-6:]) = 0",
            "message",
            "assistant_messages[0]",
            0,
        ),
        (
            "messages[0].content[-6:] as suffix and (@k in suffix) = 0",
            "message",
            "assistant_messages[0]",
            0,
        ),
        (
            "$k in tool_calls[0].arguments.cmd[7:]",
            "tool_call",
            "tool_calls[0]",
            1,
        ),
        (
            "(@k in tool_calls[0].arguments.cmd[-6:]) = 0",
            "tool_call",
            "tool_calls[0]",
            1,
        ),
    ] {
        let source = Source {
            name: "inline:0".to_owned(),
            text: format!(
                "rule \"R\"\nstrings:\n    $k = \"SECRET\"\ncondition:\n    {condition}\n"
            ),
        };
        let policy = load(&[source], &environment).expect("the scalar slice is admitted");
        let loaded = prepare(
            Arc::new(CompiledProgram::new(policy, BTreeMap::new())),
            Services::default().into(),
        );
        let report = scan(&loaded, &input, &options).expect("the rule scans");
        let rule = report.rule("R").expect("the rule was reported");
        let [step] = rule.witness.as_slice() else {
            panic!("expected one witness for {condition}: {:?}", rule.witness);
        };
        let evidence = rule.evidence.as_ref().expect("explanation requested");
        let [atom] = evidence.atoms.as_slice() else {
            panic!("expected one check for {condition}: {:?}", evidence.atoms);
        };
        assert_eq!(
            (
                matches!(rule.verdict, Verdict::Match),
                (step.kind, step.path.as_str(), step.position),
                atom.spans.as_ref(),
            ),
            (true, (kind, path, position), None),
            "{condition}"
        );
    }
}

#[test]
fn a_dynamic_array_in_a_text_slice_is_missing() {
    for condition in [
        "len(tool_calls[0].arguments.args[1:]) = 1",
        "$k in tool_calls[0].arguments.args[1:]",
        "tool_calls[0].arguments.args[1:] as argv and len(argv) = 1",
    ] {
        let strings = if condition.starts_with('$') {
            "strings:\n    $k = \"SECRET\"\n"
        } else {
            ""
        };
        let result = run(
            &format!("rule \"R\"\n{strings}condition:\n    {condition}\n"),
            &slice_input(),
            &J::Null,
        );
        assert_eq!(
            (
                &result["load"],
                &result["completion_state"],
                &result["verdicts"],
                &result["matches"]
            ),
            (
                &J::Null,
                &json!("complete"),
                &json!({"R": "no_match"}),
                &json!([])
            ),
            "{condition}"
        );
    }
}

#[test]
fn an_unused_capture_on_a_slice_is_a_boolean_pattern_test() {
    for condition in [
        "$k in tool_calls[0].arguments.cmd[7:] as v",
        "any c in tool_calls where $k in c.arguments.cmd[7:] as v",
        "tool_calls[0].arguments.cmd[7:] as tail and $k in tail as v",
        "$k in tool_calls[0].arguments.cmd[7:] as v and not ($other in tool_calls[0].arguments.cmd)",
    ] {
        let result = run(
            &format!(
                "rule \"R\"\nstrings:\n    $k = \"SECRET\"\n    $other = \"absent\"\ncondition:\n    {condition}\n"
            ),
            &slice_input(),
            &J::Null,
        );
        assert_eq!(
            (
                &result["verdicts"]["R"],
                &result["matches"][0]["captured_value"],
                &result["matches"][0]["witness"]
            ),
            (
                &json!("match"),
                &J::Null,
                &json!([{"kind": "tool_call", "path": "tool_calls[0]", "position": 1}])
            ),
            "{condition}"
        );
    }
}

#[test]
fn derived_origin_dag_spans_and_union_stay_linear() {
    let depth = 22usize;
    let mut rule = String::from(
        "rule \"R\"\nstrings:\n    $a = \"a\"\n    $b = \"[a]\" regex\n    $aa = \"aa\"\ncondition:\n    messages as l0 and\n    messages as r0 and\n",
    );
    for i in 1..=depth {
        let p = i - 1;
        let _ = writeln!(rule, "    l{p}.replace($a, \"a\") as l{i} and");
        let _ = writeln!(rule, "    r{p}.replace($b, \"a\") as r{i} and");
    }
    let _ = writeln!(
        rule,
        "    len(union($aa.spans(l{depth}), $aa.spans(r{depth}))) == 1 and\n    any s in $aa.spans(l{depth}) where s inside $aa.spans(r{depth}) and s.start == 0 and s.end == 2"
    );

    let result = run(
        &rule,
        &json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "a"},
                    {"type": "text", "text": "a"},
                ]
            }]
        }),
        &J::Null,
    );
    assert_eq!(result["verdicts"]["R"], "match", "{result}");
}

#[test]
fn argument_scalars_keep_their_places_across_index_wildcard_join_and_message() {
    let conversation = json!({
        "messages": [{
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "connect",
                    "arguments": r#"{"ports":[8080,443],"flags":[true]}"#,
                },
            }],
        }],
    });

    for (expr, pattern, field, end) in [
        ("tool_calls[0].arguments.ports[0]", "8080", "ports.0", 4),
        ("tool_calls[0].arguments.flags[0]", "true", "flags.0", 4),
        ("tool_calls[0].arguments.ports[1:][0]", "443", "ports.1", 3),
        ("(tool_calls[0].arguments.*)[0]", "8080", "ports.0", 4),
    ] {
        let rule = format!(
            "rule \"R\"\nstrings:\n    $p = \"{pattern}\"\ncondition: true\ncollect:\n    $p.spans({expr})\n"
        );
        let result = run(&rule, &conversation, &J::Null);
        let expected = vec![span(1, &format!("arguments.{field}"), 0, end)];
        assert_eq!(
            (&result["verdicts"]["R"], spans(&result)),
            (&json!("match"), expected),
            "{expr}"
        );
    }

    // Joined and message-wrapped argument scalars keep their call place.
    let input = Json::parse(&conversation.to_string(), false).unwrap();
    let environment = Environment::empty(Version::parse("2.0.0a1").unwrap());
    let options = ScanOptions {
        explain: Some(Level::Full),
        ..ScanOptions::default()
    };
    for (name, condition) in [
        (
            "join",
            r#"$p in join(tool_calls[0].arguments.ports[1:][0], " ")"#,
        ),
        (
            "message",
            r#"$p in message("user", tool_calls[0].arguments.ports[1])"#,
        ),
    ] {
        let source = Source {
            name: format!("inline:{name}"),
            text: format!("rule \"R\"\nstrings:\n    $p = \"443\"\ncondition:\n    {condition}\n"),
        };
        let loaded = prepare(
            Arc::new(CompiledProgram::new(
                load(&[source], &environment).unwrap(),
                BTreeMap::new(),
            )),
            Services::default().into(),
        );
        let report = scan(&loaded, &input, &options).unwrap();
        let positions: Vec<_> = report
            .rule("R")
            .unwrap()
            .witness
            .iter()
            .map(|s| s.position)
            .collect();
        assert_eq!(
            (report.rule_matches(), positions),
            (vec!["R"], vec![1]),
            "{name}"
        );
    }
}
