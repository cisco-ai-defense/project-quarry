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

//! What a rule's explanations and decision tree read of its authored condition (S-G-37,
//! S-G-42): the authored condition nodes each IR node was lowered from, numbered in preorder
//! (`source_nodes`), and the label of each boolean node an authored expression lowered to.
//! They are taken from the rule text when the rule loads, so a policy loaded from an archive,
//! which holds no rule text (S-F-36), reports the same explanations and trees.

use std::collections::BTreeMap;

use crate::foundation::ir::Ir;
use crate::foundation::ir::NodeId;
use crate::syntax::ast;

/// A declaration's authored condition as its explanations and decision tree read it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Authored {
    /// The preorder indexes of the authored condition nodes each IR node was lowered from,
    /// every one of several that lowered to one node listed in preorder.
    pub source_nodes: BTreeMap<NodeId, Vec<usize>>,
    /// The label of each node a decision tree labels that an authored condition node lowered
    /// to: the shortest such expression, printed in canonical form
    /// (S-G-42).
    pub labels: BTreeMap<NodeId, String>,
    /// Occurrence information used only by matchability proofs.
    pub proof: Option<super::proof::Proof>,
}

impl Authored {
    /// The authored condition of `declaration`, written in `text`, whose expressions lowered
    /// to the nodes `sources` holds by span, with its lowered `condition`; a value has none.
    /// Only the nodes a decision tree labels get a label, so a rule's labels print each
    /// authored expression once at most.
    #[must_use]
    pub fn of(
        declaration: &ast::Declaration,
        text: &str,
        sources: &BTreeMap<(usize, usize), NodeId>,
        ir: &Ir,
        condition: NodeId,
    ) -> Authored {
        let ast::Declaration::Rule(rule) = declaration else {
            return Authored::default();
        };
        let labelled = crate::load::decision::labelled(ir, condition);
        let mut authored = Authored::default();
        let mut shortest: BTreeMap<NodeId, &ast::Expr> = BTreeMap::new();
        for (at, expr) in preorder(&rule.condition).into_iter().enumerate() {
            let Some(node) = sources.get(&(expr.span.start.offset, expr.span.end.offset)) else {
                continue;
            };
            authored.source_nodes.entry(*node).or_default().push(at);
            if labelled.contains(node) {
                let width = |expr: &ast::Expr| expr.span.end.offset - expr.span.start.offset;
                shortest
                    .entry(*node)
                    .and_modify(|kept| {
                        if width(expr) < width(kept) {
                            *kept = expr;
                        }
                    })
                    .or_insert(expr);
            }
        }
        authored.labels = shortest
            .into_iter()
            .map(|(node, expr)| (node, printed(expr, text)))
            .collect();
        authored
    }
}

/// The authored condition's nodes in preorder, a parenthesized group counted as what it
/// holds: the numbering of S-G-42's `source_nodes`.
#[must_use]
pub fn preorder(condition: &ast::Expr) -> Vec<&ast::Expr> {
    let mut nodes = Vec::new();
    super::walk(condition, &mut |expr, _| {
        if !matches!(expr.kind, ast::ExprKind::Group(_)) {
            nodes.push(expr);
        }
    });
    nodes
}

/// The canonical form of `expr`, with each binary operation in
/// parentheses, a chain of one `and` or `or` flat however it was grouped, calls, comprehensions
/// and conditionals rendered part by part, written parentheses dropped, the rest as
/// written with whitespace collapsed, variable names as written (S-G-42).
#[must_use]
pub fn printed(expr: &ast::Expr, text: &str) -> String {
    rendered(expr, text, true, false)
}

/// `expr` at a place where `last` says whether nothing follows it before a closing bracket or
/// the end of the condition, and `tight` whether the place binds tighter than `not` (an
/// operand of a binary operator other than `and` and `or`). A comprehension's `where` runs
/// to the end, so it prints bare only where it is last; a `not` binds looser than a binary
/// operator, so it is parenthesized where the place is tight, and then nothing follows its
/// own operand. A parenthesized group prints as what it holds.
fn rendered(expr: &ast::Expr, text: &str, last: bool, tight: bool) -> String {
    let mut bare = expr;
    while let ast::ExprKind::Group(grouped) = &bare.kind {
        bare = grouped;
    }
    match bare.kind {
        ast::ExprKind::Quantified { .. } if !last => format!("({})", own(bare, text, true)),
        ast::ExprKind::Not(_) if tight => format!("({})", own(bare, text, true)),
        _ => own(bare, text, last),
    }
}

/// `expr` as rule syntax, its own parentheses aside.
fn own(expr: &ast::Expr, text: &str, last: bool) -> String {
    use ast::ExprKind as E;
    let written = |from: usize, to: usize| collapsed(text.get(from..to).unwrap_or_default());
    let binary = |left: &ast::Expr, right: &ast::Expr| {
        format!(
            "({} {} {})",
            rendered(left, text, false, true),
            written(left.span.end.offset, right.span.start.offset),
            rendered(right, text, false, true)
        )
    };
    match &expr.kind {
        E::Group(inner) => rendered(inner, text, last, false),
        E::And(_) | E::Or(_) => {
            let and = matches!(expr.kind, E::And(_));
            let mut chain = Vec::new();
            chained(expr, and, &mut chain);
            let parts: Vec<String> = chain
                .iter()
                .map(|part| rendered(part, text, false, false))
                .collect();
            format!("({})", parts.join(if and { " and " } else { " or " }))
        }
        E::Conditional {
            then,
            test,
            otherwise,
        } => format!(
            "({} if {} else {})",
            rendered(then, text, false, true),
            rendered(test, text, false, true),
            rendered(otherwise, text, false, true)
        ),
        E::Not(inner) => format!("not {}", rendered(inner, text, last, false)),
        E::Flow { left, right, .. }
        | E::Compare { left, right, .. }
        | E::Arith { left, right, .. }
        | E::Contains {
            text: left,
            needle: right,
        }
        | E::Regex {
            text: left,
            pattern: right,
        }
        | E::In {
            needle: left,
            haystack: right,
            capture: None,
        }
        | E::Inside {
            inner: left,
            outer: right,
        } => binary(left, right),
        _ => composite(expr, text),
    }
}

/// `expr` as rule syntax where it is a capture, a call, a postfix chain, a comprehension, a
/// block or a leaf: its parts rendered, the rest as written.
fn composite(expr: &ast::Expr, text: &str) -> String {
    use ast::ExprKind as E;
    let written = |from: usize, to: usize| collapsed(text.get(from..to).unwrap_or_default());
    match &expr.kind {
        E::In {
            needle,
            haystack,
            capture: Some(name),
        } => format!(
            "({} {} {}) as {}",
            rendered(needle, text, false, true),
            written(needle.span.end.offset, haystack.span.start.offset),
            rendered(haystack, text, false, true),
            name.text
        ),
        E::Bind { value, name } => {
            format!("{} as {}", rendered(value, text, false, true), name.text)
        }
        E::ContainsAny { text: value, .. } => format!(
            "({} {})",
            rendered(value, text, false, true),
            written(value.span.end.offset, expr.span.end.offset)
        ),
        E::Matches { value, .. } => format!(
            "({} {})",
            rendered(value, text, false, true),
            written(value.span.end.offset, expr.span.end.offset)
                .replace("{ ", "{")
                .replace(" }", "}")
        ),
        E::Call { name, arguments } => format!("{}({})", name.text, listed(arguments, text)),
        E::Postfix { base, steps } => {
            let mut out = rendered(base, text, false, true);
            for step in steps {
                match &step.kind {
                    ast::PostfixKind::Method { name, arguments } => {
                        out.push('.');
                        out.push_str(&name.text);
                        out.push('(');
                        out.push_str(&listed(arguments, text));
                        out.push(')');
                    }
                    _ => out.push_str(&written(step.span.start.offset, step.span.end.offset)),
                }
            }
            out
        }
        E::Filter {
            item,
            binder,
            collection,
            test,
        } => format!(
            "[{} for {} in {} if {}]",
            item.text,
            binder.text,
            rendered(collection, text, false, false),
            rendered(test, text, true, false)
        ),
        E::Map {
            value,
            binder,
            collection,
            filter,
        } => {
            let kept = filter.as_ref().map_or_else(String::new, |test| {
                format!(" if {}", rendered(test, text, true, false))
            });
            format!(
                "[{} for {} in {}{kept}]",
                rendered(value, text, false, false),
                binder.text,
                rendered(collection, text, false, false)
            )
        }
        E::Quantified {
            quantifier,
            binder,
            collection,
            test,
        } => {
            let quantifier = match quantifier {
                ast::Every::Any => "any",
                ast::Every::All => "all",
            };
            format!(
                "{quantifier} {} in {} where {}",
                binder.text,
                rendered(collection, text, false, false),
                rendered(test, text, true, false)
            )
        }
        _ => written(expr.span.start.offset, expr.span.end.offset),
    }
}

/// The operands of `expr`'s chain of `and` (or of `or`), a written group of the same chain
/// read through: `render_condition` prints one chain flat however it was grouped.
fn chained<'a>(expr: &'a ast::Expr, and: bool, chain: &mut Vec<&'a ast::Expr>) {
    let mut bare = expr;
    while let ast::ExprKind::Group(grouped) = &bare.kind {
        bare = grouped;
    }
    match &bare.kind {
        ast::ExprKind::And(parts) if and => {
            for part in parts {
                chained(part, and, chain);
            }
        }
        ast::ExprKind::Or(parts) if !and => {
            for part in parts {
                chained(part, and, chain);
            }
        }
        _ => chain.push(expr),
    }
}

/// A call's arguments as `render_condition` lists them: each rendered, a named one as
/// `name=value`, and only the last one followed by the closing parenthesis.
fn listed(arguments: &[ast::Argument], text: &str) -> String {
    let count = arguments.len();
    let parts: Vec<String> = arguments
        .iter()
        .enumerate()
        .map(|(at, argument)| match argument {
            ast::Argument::Positional(value) => rendered(value, text, at + 1 == count, false),
            ast::Argument::Named { name, value } => {
                format!(
                    "{}={}",
                    name.text,
                    rendered(value, text, at + 1 == count, false)
                )
            }
        })
        .collect();
    parts.join(", ")
}

/// Authored text as a label writes it: each run of whitespace and line comments outside a
/// string literal one space, the ends trimmed, and every string literal as written.
fn collapsed(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    let mut gap = false;
    while let Some(character) = chars.next() {
        if character == '"' {
            if gap && !out.is_empty() {
                out.push(' ');
            }
            gap = false;
            out.push('"');
            // A string literal runs to its closing quote; a backslash escapes the next
            // character.
            while let Some(inner) = chars.next() {
                out.push(inner);
                if inner == '\\' {
                    if let Some(escaped) = chars.next() {
                        out.push(escaped);
                    }
                } else if inner == '"' {
                    break;
                }
            }
        } else if character == '/' && chars.peek() == Some(&'/') {
            for skipped in chars.by_ref() {
                if skipped == '\n' {
                    break;
                }
            }
            gap = true;
        } else if character.is_whitespace() {
            gap = true;
        } else {
            if gap && !out.is_empty() {
                out.push(' ');
            }
            gap = false;
            out.push(character);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_label_collapses_whitespace_and_comments_but_keeps_literals() {
        assert_eq!(
            collapsed("m.content   contains // the word\n    \"a  b // c\\\"  d\"  and\tx"),
            "m.content contains \"a  b // c\\\"  d\" and x"
        );
        assert_eq!(collapsed("  \"\"  "), "\"\"");
    }

    /// The canonical form parenthesizes the quantifier of a `not` only where
    /// something follows it, and the `not` itself only as an operand that binds tighter.
    #[test]
    fn a_not_parenthesizes_its_quantifier_only_where_something_follows() {
        let label = |condition: &str| {
            let text = format!("rule \"r\"\ncondition:\n  {condition}\n");
            let rule = crate::syntax::parse_rule(&text).expect("the rule parses");
            printed(&rule.condition, &text)
        };
        assert_eq!(
            label(r#"not any m in messages where m.content contains "x""#),
            r#"not any m in messages where (m.content contains "x")"#
        );
        assert_eq!(
            label(r#"len(messages) = 2 and not any m in messages where m.content contains "x""#),
            r#"((len(messages) = 2) and not (any m in messages where (m.content contains "x")))"#
        );
        assert_eq!(
            label(concat!(
                r#"(any m in messages where m.role = "user") after "#,
                r#"(not any m in messages where m.content contains "x")"#
            )),
            concat!(
                r#"((any m in messages where (m.role = "user")) after "#,
                r#"(not any m in messages where (m.content contains "x")))"#
            )
        );
        assert_eq!(
            label(r#"any m in messages where not any t in m.tool_calls where t.name = "a""#),
            r#"any m in messages where not any t in m.tool_calls where (t.name = "a")"#
        );
    }

    #[test]
    fn a_label_renders_calls_comprehensions_captures_and_chains_part_by_part() {
        let label = |condition: &str| {
            let text = format!("rule \"r\"\ncondition:\n  {condition}\n");
            let rule = crate::syntax::parse_rule(&text).expect("the rule parses");
            printed(&rule.condition, &text)
        };
        // Each expected label is the canonical rendering of the same rule.
        assert_eq!(
            label(r#"count([msg for msg in user_messages if msg.content contains "sudo"]) >= 2"#),
            r#"(count([msg for msg in user_messages if (msg.content contains "sudo")]) >= 2)"#
        );
        assert_eq!(
            label(concat!(
                r#"any m in messages where "#,
                r#"(m.content contains "sudo" if m.role = "user" else m.content contains "password")"#
            )),
            concat!(
                r#"any m in messages where ((m.content contains "sudo") if (m.role = "user") "#,
                r#"else (m.content contains "password"))"#
            )
        );
        assert_eq!(
            label(
                "any msg in user_messages where ($token in msg.content as found) and msg.content contains found"
            ),
            concat!(
                "any msg in user_messages where (($token in msg.content) as found and ",
                "(msg.content contains found))"
            )
        );
        assert_eq!(
            label(concat!(
                r#"(len(messages) as size and size > 0) and any msg in messages where "#,
                r#"(msg matches { role = "user" or content contains "TOKEN" })"#
            )),
            concat!(
                r#"(len(messages) as size and (size > 0) and (any msg in messages where "#,
                r#"(msg matches {role = "user" or content contains "TOKEN"})))"#
            )
        );
    }
}
