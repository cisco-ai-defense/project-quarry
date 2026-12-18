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

//! A rule's source graph represents the authored condition as a tree of nodes in preorder, a
//! parenthesized group counted as what it holds, so node `n<i>` is the authored node a
//! decision tree's `source_nodes` and a trace's `source_node_index` number `i` (S-G-42,
//! S-G-74). Each node names the atoms lowered from it, by the IDs a trace's evaluations
//! carry.

use std::collections::{BTreeSet, HashSet};

use crate::check::{children, preorder, printed, raw_text};
use crate::foundation::numbers::Int;
use crate::program::Program;
use crate::services::json::Json;
use crate::syntax::ast::{Every, Expr, ExprKind, FlowOp, LiteralKind, PostfixKind};

use super::Authored;

/// The version of the graph's shape.
const SCHEMA_VERSION: i64 = 1;

/// The source graph of the public rule with declaration index `index` of `program`, whose
/// declarations `written` writes; `compiled_sha256` names the compiled rule in the graph's
/// ID. `None` for a declaration that is no rule.
#[must_use]
pub fn source_graph(
    program: &Program,
    written: &Authored,
    index: usize,
    name: &str,
    compiled_sha256: &str,
) -> Option<Json> {
    let rule = written.rule(index)?;
    let text = written.text(index);
    let policy = program.compiled_policy();
    let shape = program.rule_shape(index);
    let atoms = shape.atom_ids(policy);
    let tool_atoms = shape.tool_atom_ids(policy);
    let nodes = preorder(&rule.condition);
    // The atoms each authored node was lowered from, by preorder index.
    let mut owned: Vec<BTreeSet<String>> = vec![BTreeSet::new(); nodes.len()];
    for (id, sources) in &atoms {
        for &source in sources {
            if let Some(set) = owned.get_mut(source) {
                set.insert(id.clone());
            }
        }
    }
    let mut graph = Graph {
        text,
        owned: &owned,
        tool_atoms: &tool_atoms,
        nodes: Vec::with_capacity(nodes.len()),
        edges: Vec::new(),
    };
    graph.visit(&rule.condition);
    Some(Json::object([
        ("schema_version", Json::Int(Int::Small(SCHEMA_VERSION))),
        ("representation", "source_ast".into()),
        ("graph_id", format!("{name}:{compiled_sha256}").into()),
        ("rule_name", name.into()),
        ("root", "n0".into()),
        ("nodes", graph.nodes.into()),
        ("edges", graph.edges.into()),
    ]))
}

struct Graph<'a> {
    text: &'a str,
    owned: &'a [BTreeSet<String>],
    tool_atoms: &'a HashSet<String>,
    nodes: Vec<Json>,
    edges: Vec<Json>,
}

impl Graph<'_> {
    /// Adds `expr` and the nodes below it, returning its ID and its subtree's atoms.
    fn visit(&mut self, expr: &Expr) -> (String, BTreeSet<String>) {
        let expr = ungrouped(expr);
        let at = self.nodes.len();
        let id = format!("n{at}");
        self.nodes.push(Json::Null);
        let mut below = BTreeSet::new();
        for (role, child) in roles(expr) {
            let (child_id, atoms) = self.visit(child);
            below.extend(atoms);
            self.edges.push(Json::object([
                ("source", id.as_str().into()),
                ("target", child_id.into()),
                ("role", role.into()),
            ]));
        }
        let own = self.owned.get(at).cloned().unwrap_or_default();
        let direct: Vec<String> = own.difference(&below).cloned().collect();
        // A node's own truth value is its one direct atom; a comprehension's direct atoms
        // only restrict its domain, so it has none.
        let state = match (&expr.kind, direct.as_slice()) {
            (ExprKind::Quantified { .. }, [one]) if self.tool_atoms.contains(one) => {
                Json::from(one.as_str())
            }
            (ExprKind::Quantified { .. } | ExprKind::Filter { .. } | ExprKind::Map { .. }, _) => {
                Json::Null
            }
            (_, [one]) => Json::from(one.as_str()),
            _ => Json::Null,
        };
        let mut subtree = own.clone();
        subtree.extend(below);
        self.nodes[at] = Json::object([
            ("id", id.as_str().into()),
            ("node_type", node_type(expr).into()),
            ("label", printed(expr, self.text).into()),
            ("attributes", attributes(expr, self.text)),
            ("atom_ids", direct.into()),
            (
                "subtree_atom_ids",
                Json::Array(subtree.iter().map(|id| Json::from(id.as_str())).collect()),
            ),
            ("state_atom_id", state),
        ]);
        (id, subtree)
    }
}

/// `expr` without the parentheses written around it.
fn ungrouped(mut expr: &Expr) -> &Expr {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}

/// The expressions directly inside `expr`, in source order, each with the role it plays.
fn roles(expr: &Expr) -> Vec<(String, &Expr)> {
    let inside = children(expr);
    let named = |names: &[&str]| -> Vec<(String, &Expr)> {
        inside
            .iter()
            .enumerate()
            .map(|(at, child)| {
                let role = names.get(at).map_or_else(
                    || format!("{}[{}]", names.last().unwrap_or(&"child"), at),
                    |name| (*name).to_owned(),
                );
                (role, *child)
            })
            .collect()
    };
    let listed = |name: &str, skip: usize| -> Vec<(String, &Expr)> {
        inside
            .iter()
            .enumerate()
            .map(|(at, child)| {
                let role = if at < skip {
                    "base".to_owned()
                } else {
                    format!("{name}[{}]", at - skip)
                };
                (role, *child)
            })
            .collect()
    };
    match &expr.kind {
        ExprKind::Conditional { .. } => named(&["then", "condition", "otherwise"]),
        ExprKind::Or(_) | ExprKind::And(_) => listed("operands", 0),
        ExprKind::Not(_) => named(&["operand"]),
        ExprKind::Bind { .. } => named(&["expression"]),
        ExprKind::ContainsAny { .. } => named(&["left"]),
        ExprKind::Matches { .. } => {
            let mut out = vec![("value".to_owned(), inside[0])];
            out.extend(listed("patterns", 1).into_iter().skip(1));
            out
        }
        ExprKind::Call { .. } => listed("args", 0),
        ExprKind::Postfix { .. } => listed("args", 1),
        ExprKind::Quantified { .. } | ExprKind::Filter { .. } => {
            named(&["collection", "condition"])
        }
        ExprKind::Map { .. } => named(&["collection", "expression", "condition"]),
        _ => named(&["left", "right"]),
    }
}

/// The name of the syntax construct represented by the node.
fn node_type(expr: &Expr) -> &'static str {
    match &expr.kind {
        ExprKind::Conditional { .. } => "Conditional",
        ExprKind::Flow { .. } => "FlowOp",
        ExprKind::Or(_)
        | ExprKind::And(_)
        | ExprKind::Compare { .. }
        | ExprKind::Arith { .. }
        | ExprKind::Contains { .. }
        | ExprKind::Regex { .. }
        | ExprKind::In { .. }
        | ExprKind::Inside { .. } => "BinaryOp",
        ExprKind::Not(_) => "UnaryOp",
        ExprKind::ContainsAny { .. } => "ContainsAnyOp",
        ExprKind::Matches { .. } => "PatternMatch",
        ExprKind::Bind { .. } => "Assignment",
        ExprKind::Call { .. } => "FunctionCall",
        ExprKind::Postfix { steps, .. } => match steps.last().map(|step| &step.kind) {
            Some(PostfixKind::Method { .. }) => "FunctionCall",
            _ => "FieldAccess",
        },
        ExprKind::StringPosition { .. } => "StringPosition",
        ExprKind::StringCount { .. } => "StringCount",
        ExprKind::StringSet { .. } => "StringSetQuantifier",
        ExprKind::StringVar(_) | ExprKind::Name(_) => "Identifier",
        ExprKind::Literal(_) => "Literal",
        ExprKind::Group(_) => "Group",
        ExprKind::Quantified {
            quantifier: Every::Any,
            ..
        } => "AnyComprehension",
        ExprKind::Quantified {
            quantifier: Every::All,
            ..
        } => "AllComprehension",
        ExprKind::Filter { .. } => "FilterComprehension",
        ExprKind::Map { .. } => "MapComprehension",
    }
}

/// The node's own settings: what it holds besides its child nodes.
fn attributes(expr: &Expr, text: &str) -> Json {
    let mut out = Vec::new();
    let written = |from: usize, to: usize| {
        text.get(from..to)
            .unwrap_or_default()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mut set = |key, value| out.push((key, value));
    match &expr.kind {
        ExprKind::Or(_) => set("operator", "or".into()),
        ExprKind::And(_) => set("operator", "and".into()),
        ExprKind::Not(_) => set("operator", "not".into()),
        ExprKind::Flow { op, within, .. } => {
            let operator = match op {
                FlowOp::Before => "before",
                FlowOp::RightBefore => "right_before",
                FlowOp::After => "after",
                FlowOp::RightAfter => "right_after",
                FlowOp::Until => "until",
            };
            set("operator", operator.into());
            if let Some(within) = within {
                set("max_distance", number(&within.raw));
            }
        }
        ExprKind::Compare { left, right, .. }
        | ExprKind::Arith { left, right, .. }
        | ExprKind::Contains {
            text: left,
            needle: right,
        }
        | ExprKind::Regex {
            text: left,
            pattern: right,
        }
        | ExprKind::In {
            needle: left,
            haystack: right,
            ..
        }
        | ExprKind::Inside {
            inner: left,
            outer: right,
        } => set(
            "operator",
            written(left.span.end.offset, right.span.start.offset).into(),
        ),
        ExprKind::Postfix { steps, .. } => match steps.last().map(|step| &step.kind) {
            Some(PostfixKind::Method { name, .. }) => set("name", name.text.as_str().into()),
            _ => set(
                "fields",
                Json::Array(
                    steps
                        .iter()
                        .map(|step| written(step.span.start.offset, step.span.end.offset).into())
                        .collect(),
                ),
            ),
        },
        ExprKind::Bind { name, .. } => set("variable", name.text.as_str().into()),
        ExprKind::Call { name, .. } | ExprKind::StringVar(name) | ExprKind::Name(name) => {
            set("name", name.text.as_str().into());
        }
        ExprKind::StringPosition { name, .. } | ExprKind::StringCount { name, .. } => {
            set("variable", name.text.as_str().into());
        }
        ExprKind::Quantified { binder, .. }
        | ExprKind::Filter { binder, .. }
        | ExprKind::Map { binder, .. } => set("variable", binder.text.as_str().into()),
        ExprKind::Literal(literal) => set("value", literal_value(&literal.kind)),
        ExprKind::ContainsAny { .. }
        | ExprKind::Matches { .. }
        | ExprKind::StringSet { .. }
        | ExprKind::Conditional { .. }
        | ExprKind::Group(_) => {}
    }
    Json::object(out)
}

fn literal_value(kind: &LiteralKind) -> Json {
    match kind {
        LiteralKind::String(raw) => raw_text(raw).into(),
        LiteralKind::Number { raw, negative } => {
            if *negative {
                number(&format!("-{raw}"))
            } else {
                number(raw)
            }
        }
        LiteralKind::True => Json::Bool(true),
        LiteralKind::False => Json::Bool(false),
        LiteralKind::Null => Json::Null,
        LiteralKind::Array(items) => {
            Json::Array(items.iter().map(|item| literal_value(&item.kind)).collect())
        }
    }
}

/// A number as written: an integer when it is one, else a float, else its text.
fn number(raw: &str) -> Json {
    if let Some(value) = Int::parse(raw) {
        return Json::Int(value);
    }
    match raw.parse::<f64>() {
        Ok(value) if value.is_finite() => Json::Float(value),
        Ok(_) => Json::Null,
        Err(_) => raw.into(),
    }
}
