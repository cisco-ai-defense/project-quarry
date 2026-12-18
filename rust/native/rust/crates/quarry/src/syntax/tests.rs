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

use std::time::{Duration, Instant};

use super::ast::{
    Argument, CompareOp, Declaration, Equality, Expr, ExprKind, ImportSource, LiteralKind,
    Modifier, ParameterBinding, PatternOp, PostfixKind,
};
use super::*;

fn condition(source: &str) -> Expr {
    let text = format!("rule \"r\"\ncondition:\n    {source}\n");
    parse_rule(&text).unwrap().condition
}

fn compare(expr: &Expr) -> CompareOp {
    match &expr.kind {
        ExprKind::Compare { op, .. } => *op,
        other => panic!("not a comparison: {other:?}"),
    }
}

#[test]
fn a_rule_reads_every_block() {
    let rule = parse_rule(
        r#"private rule "r"
imports:
    pi = "Prompt Injection" start early
    pii = category "pii"
metadata:
    severity = "high"
strings:
    $a = "x" nocase valid "email"
    $b = ["y", 2]
variables:
    v = $a in user_messages
parameters:
    limit: number policy
condition:
    v and #a > limit
collect:
    $a.spans(messages)
"#,
    )
    .unwrap();
    assert!(rule.private.is_some());
    assert_eq!(rule.name.raw, "\"r\"");
    assert_eq!(rule.imports.len(), 2);
    assert_eq!(rule.imports[0].start_early.len(), 1);
    assert!(
        matches!(&rule.imports[1].source, ImportSource::Category(text) if text.raw == "\"pii\"")
    );
    assert_eq!(rule.metadata[0].key.text, "severity");
    assert_eq!(rule.strings[0].name.text, "$a");
    assert!(
        matches!(&rule.strings[0].modifiers[..], [Modifier::Flag(flag), Modifier::Valid(_)] if flag.text == "nocase")
    );
    assert!(matches!(&rule.strings[1].value.kind, LiteralKind::Array(values) if values.len() == 2));
    assert_eq!(rule.variables[0].name.text, "v");
    assert!(matches!(
        rule.parameters[0].binding,
        ParameterBinding::Policy(_)
    ));
    assert!(matches!(rule.condition.kind, ExprKind::And(operands) if operands.len() == 2));
    let Some(ExprKind::Postfix { steps, .. }) = rule.collect.map(|collect| collect.kind) else {
        panic!("collect is not a postfix chain")
    };
    assert!(
        matches!(&steps[..], [step] if matches!(&step.kind, PostfixKind::Method { name, .. } if name.text == "spans"))
    );
}

#[test]
fn parameters_read_their_binding_marker() {
    // S-F-7 and S-F-10: `load` is a marker after the type, and a name before `:`.
    let rule = parse_rule(
        "rule \"r\"\nparameters:\n    keep: number load\n    load: text\n    t: number policy\n    \
         u: text\ncondition:\n    true\n",
    )
    .unwrap();
    let bindings: Vec<(&str, ParameterBinding)> = rule
        .parameters
        .iter()
        .map(|parameter| (parameter.name.text.as_str(), parameter.binding))
        .collect();
    assert!(matches!(
        &bindings[..],
        [
            ("keep", ParameterBinding::Load(_)),
            ("load", ParameterBinding::Scan),
            ("t", ParameterBinding::Policy(_)),
            ("u", ParameterBinding::Scan)
        ]
    ));
}

#[test]
fn every_rule_has_a_condition() {
    // S-F-1: the grammar parses a rule without `condition:`; the abstract syntax rejects it.
    let text = "rule \"a\"\ncondition: true\nrule \"r\"\nmetadata:\n    a = \"1\"\n";
    assert!(parse_tree(text, Start::Module).is_ok());
    let error = parse_module(text).unwrap_err();
    assert_eq!(error.kind, ErrorKind::MissingCondition);
    assert_eq!((error.position.line, error.position.column), (3, 1));
    assert!(
        error.to_string().ends_with("rule requires a condition"),
        "{error}"
    );
    let error = parse_rule("rule \"r\"\nmetadata:\n    a = \"1\"\n").unwrap_err();
    assert_eq!(error.kind, ErrorKind::MissingCondition);
}

#[test]
fn equality_keeps_its_spelling() {
    assert_eq!(
        compare(&condition("len(messages) == 1")),
        CompareOp::Eq(Equality::Canonical)
    );
    assert_eq!(
        compare(&condition("len(messages) = 1")),
        CompareOp::Eq(Equality::Deprecated)
    );
    assert_eq!(compare(&condition("len(messages) != 1")), CompareOp::Ne);
    assert_eq!(compare(&condition("len(messages) <= 1")), CompareOp::Le);

    let ExprKind::Quantified { test, .. } =
        condition(r#"any m in messages where m matches { role == "user" or content = "x" }"#).kind
    else {
        panic!("not a quantifier");
    };
    let ExprKind::Matches { tests, .. } = test.kind else {
        panic!("not a matches block")
    };
    let ops: Vec<PatternOp> = tests.iter().map(|test| test.op).collect();
    assert_eq!(
        ops,
        [
            PatternOp::Compare(CompareOp::Eq(Equality::Canonical)),
            PatternOp::Compare(CompareOp::Eq(Equality::Deprecated))
        ]
    );
}

#[test]
fn a_named_argument_is_not_a_comparison() {
    let ExprKind::Call { arguments, .. } = condition("f(a = b, (c == d))").kind else {
        panic!("not a call")
    };
    assert!(matches!(&arguments[0], Argument::Named { name, .. } if name.text == "a"));
    let Argument::Positional(Expr {
        kind: ExprKind::Group(inner),
        ..
    }) = &arguments[1]
    else {
        panic!("not a positional group")
    };
    assert_eq!(compare(inner), CompareOp::Eq(Equality::Canonical));
}

#[test]
fn spans_give_bytes_lines_and_columns() {
    let text = "rule \"é\"\ncondition:\n    a   ==  \"ü\"\n";
    let rule = parse_rule(text).unwrap();
    assert_eq!(rule.name.span.end.column, 9, "columns count characters");
    let condition = rule.condition;
    assert_eq!(
        &text[condition.span.start.offset..condition.span.end.offset],
        "a   ==  \"ü\""
    );
    assert_eq!(
        (condition.span.start.line, condition.span.start.column),
        (3, 5)
    );
    assert_eq!(
        (condition.span.end.line, condition.span.end.column),
        (3, 16)
    );
    let tree = parse_tree(text, Start::Rule).unwrap();
    assert_eq!(tree.span.start.offset, 0);
    assert_eq!(tree.span.end.offset, text.trim_end().len());
}

#[test]
fn errors_name_the_place_and_the_expected_tokens() {
    let error = parse_rule("rule \"r\"\ncondition:\n    a = = b\n").unwrap_err();
    assert_eq!(
        error.kind,
        ErrorKind::UnexpectedToken {
            terminal: "EQUAL",
            text: "=".to_owned()
        }
    );
    assert_eq!(
        (
            error.position.line,
            error.position.column,
            error.position.offset
        ),
        (3, 9, 28)
    );
    assert!(
        error.expected.contains(&"IDENTIFIER"),
        "{:?}",
        error.expected
    );
    assert!(
        error
            .to_string()
            .starts_with("Unexpected token '=' at line 3, column 9.\nExpected one of: "),
        "{error}"
    );

    let error = parse_rule("rule \"r\"\ncondition:\n    a § b\n").unwrap_err();
    assert_eq!(error.kind, ErrorKind::UnexpectedCharacter('§'));
    assert_eq!((error.position.line, error.position.column), (3, 7));

    // Python places the end after the last character that is not whitespace.
    let text = "rule \"r\"\ncondition:\n    a ==\n\n  \t";
    let error = parse_rule(text).unwrap_err();
    assert_eq!(error.kind, ErrorKind::UnexpectedEnd);
    assert_eq!(
        (
            error.position.offset,
            error.position.line,
            error.position.column
        ),
        (text.find("==\n").unwrap() + 2, 3, 9)
    );
    assert!(
        error
            .to_string()
            .starts_with("Unexpected end of the rule at line 3, column 9."),
        "{error}"
    );
}

#[test]
fn a_module_holds_rules_and_values() {
    let text = "private value \"v\"\nvalue: 1\nrule \"a\"\ncondition: true\nrule \"b\"\ncondition: false\n";
    let module = parse_module(text).unwrap();
    assert!(matches!(
        &module.declarations[..],
        [
            Declaration::Value(_),
            Declaration::Rule(_),
            Declaration::Rule(_)
        ]
    ));
    assert!(matches!(
        parse_rule(text).unwrap_err().kind,
        ErrorKind::UnexpectedToken { .. }
    ));
}

#[test]
fn literals_keep_their_source_text() {
    let ExprKind::In { needle, .. } = condition("-1.5e3 in [\"a\\\"b\", -2, true, null, []]").kind
    else {
        panic!("not in")
    };
    assert!(matches!(&needle.kind, ExprKind::Literal(literal)
        if literal.kind == LiteralKind::Number { raw: "1.5e3".to_owned(), negative: true }));
}

#[test]
fn postfixes_apply_left_to_right() {
    let expr = condition("messages[-1].content[1:].*.extract(spans)");
    let ExprKind::Postfix { base, steps } = expr.kind else {
        panic!("not a postfix chain")
    };
    assert!(matches!(&base.kind, ExprKind::Name(name) if name.text == "messages"));
    let [index, field, slice, expand, method] = &steps[..] else {
        panic!("{steps:?}")
    };
    assert!(matches!(&index.kind, PostfixKind::IntegerIndex(index) if index.raw == "-1"));
    assert!(matches!(&field.kind, PostfixKind::Field(name) if name.text == "content"));
    assert!(
        matches!(&slice.kind, PostfixKind::Slice { from: Some(from), to: None } if from.raw == "1")
    );
    assert_eq!(expand.kind, PostfixKind::Expand);
    assert!(
        matches!(&method.kind, PostfixKind::Method { name, arguments } if name.text == "extract" && arguments.len() == 1)
    );
    assert_eq!(field.span.start.column, 17);
}

/// The text of `depth` nested parentheses around one comparison.
fn nested(depth: usize) -> String {
    format!(
        "rule \"r\"\ncondition:\n    {}a == 1{}\n",
        "(".repeat(depth),
        ")".repeat(depth)
    )
}

/// The rule whose condition is `count` copies of `unit` before `end`.
fn chain(unit: &str, count: usize, end: &str) -> String {
    format!("rule \"r\"\ncondition:\n    {}{end}\n", unit.repeat(count))
}

/// Parses `text` and copies, compares, prints and drops its abstract syntax, each of which
/// recurses once per nesting level.
fn round_trip(text: &str) -> std::result::Result<(), ErrorKind> {
    let rule = parse_rule(text).map_err(|error| error.kind)?;
    let copy = rule.clone();
    assert_eq!(copy, rule);
    assert!(format!("{copy:?}").starts_with("Rule {"));
    Ok(())
}

#[test]
fn nesting_is_bounded_and_fits_a_small_stack() {
    let wrapped = |open: &str, inner: &str, close: &str, count: usize, after: &str| {
        format!(
            "rule \"r\"\ncondition:\n    {}{inner}{}{after}\n",
            open.repeat(count),
            close.repeat(count)
        )
    };
    // A spawned thread's default 2 MiB stack bounds the recursion of building, reading,
    // copying, comparing, printing and dropping both trees. The first count of each shape is
    // the deepest Python's DSLParser loads, the second the deepest the driver's bound admits.
    std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(move || {
            for text in [
                nested(81),
                nested(98),
                chain("any x in y where ", 60, "true"),
                chain("any x in y where ", 73, "true"),
                wrapped("f(", "1", ")", 60, " == 1"),
                wrapped("f(", "1", ")", 73, " == 1"),
                wrapped("x[", "1", "]", 82, " == 1"),
                wrapped("x[", "1", "]", 99, " == 1"),
                wrapped("[", "1", "]", 243, " == x"),
                wrapped("[", "1", "]", 295, " == x"),
                chain("not ", 486, "true"),
                chain("not ", 591, "true"),
                chain("1 + ", 486, "1 > 0"),
                chain("1 + ", 591, "1 > 0"),
                chain("a if b else ", 487, "c"),
                chain("a if b else ", 592, "c"),
                format!(
                    "rule \"r\"\ncondition:\n    x{} == 1\n",
                    ".a".repeat(100_000)
                ),
            ] {
                assert_eq!(round_trip(&text), Ok(()), "{}", &text[..80.min(text.len())]);
            }
            for text in [
                nested(99),
                nested(100_000),
                chain("not ", 592, "true"),
                chain("not ", 100_000, "true"),
                chain("1 + ", 100_000, "1 > 0"),
                chain("a if b else ", 100_000, "c"),
                chain("any x in y where ", 74, "true"),
                wrapped("[", "1", "]", 100_000, " == x"),
            ] {
                assert_eq!(round_trip(&text), Err(ErrorKind::NestedTooDeeply));
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

/// The time `parse` takes on a text with `count` items, the fastest of three runs.
fn fastest(count: usize, text: &dyn Fn(usize) -> String) -> Duration {
    let text = text(count);
    (0..3)
        .map(|_| {
            let started = Instant::now();
            assert!(parse_rule(&text).is_ok());
            started.elapsed()
        })
        .min()
        .unwrap_or_default()
}

#[test]
fn long_lists_parse_in_linear_time() {
    // Four times the items take about four times as long; a quadratic driver takes sixteen.
    let shapes: [&dyn Fn(usize) -> String; 3] = [
        &|n| {
            format!(
                "rule \"r\"\ncondition:\n    x in [{}\"a\"]\n",
                "\"a\", ".repeat(n)
            )
        },
        &|n| chain("a or ", n, "b"),
        &|n| format!("rule \"r\"\ncondition:\n    x{} == 1\n", ".a".repeat(n)),
    ];
    for shape in shapes {
        let small = fastest(10_000, shape);
        let large = fastest(40_000, shape);
        assert!(
            large < small * 8,
            "10,000 items: {small:?}, 40,000 items: {large:?}"
        );
    }
}

#[test]
fn errors_list_what_the_parser_accepts() {
    // As Lark's `accepts()`: the terminals that reach a shift, not the state's raw actions
    // nor the lexer's scanner set.
    let after_operand = parse_rule("rule \"r\"\ncondition: x %\n").unwrap_err();
    assert_eq!(after_operand.kind, ErrorKind::UnexpectedCharacter('%'));
    for name in ["AND", "OR", "EQUAL"] {
        assert!(
            after_operand.expected.contains(&name),
            "{:?}",
            after_operand.expected
        );
    }
    assert!(!after_operand.expected.contains(&"VAR_NAME"));
    // `collect:` (`__ANON_4`) may follow; another rule may not, in a one-rule text.
    let next_rule = parse_rule("rule \"r\"\ncondition: x y\n").unwrap_err();
    assert!(
        next_rule.expected.contains(&"__ANON_4"),
        "{:?}",
        next_rule.expected
    );
    for name in ["RULE", "PRIVATE"] {
        assert!(
            !next_rule.expected.contains(&name),
            "{:?}",
            next_rule.expected
        );
    }
    assert!(next_rule.expected.contains(&"$END"));
}
