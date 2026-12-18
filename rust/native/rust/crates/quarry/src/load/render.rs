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

//! Author-facing text rendered from IR for decision identities and evidence.

use super::Policy;
use crate::foundation::ir::{AtLeast, Compare, NodeId, Op, PatternRead};
use crate::pattern::redact::excerpt_checked;

/// The most patterns shown in a rendered check or evidence description.
pub(crate) const MAX_DESCRIBED_PATTERNS: usize = 8;

/// The subject and literal needles of `contains_any [...]` as the parser lowers it: an `or`
/// of two or more `contains` tests of one text, each with a written text.
pub(crate) fn contains_any(policy: &Policy, id: NodeId) -> Option<(NodeId, Vec<String>)> {
    let node = policy.ir().node(id);
    if !matches!(node.op, Op::Or) || node.children.len() < 2 {
        return None;
    }
    let mut subject = None;
    let mut needles = Vec::with_capacity(node.children.len());
    for child in &node.children {
        let contains = policy.ir().node(*child);
        let (Op::Contains, [text, needle]) = (&contains.op, &contains.children[..]) else {
            return None;
        };
        let Op::Text(needle) = &policy.ir().node(*needle).op else {
            return None;
        };
        if *subject.get_or_insert(*text) != *text {
            return None;
        }
        needles.push(needle.clone());
    }
    subject.map(|subject| (subject, needles))
}

/// Declared strings' patterns, and the note of the modifiers that are on, such as
/// ` (nocase, fullword)`: only non-defaults are named.
pub(crate) fn string_parts(
    policy: &Policy,
    strings: &[crate::foundation::ir::PatternId],
    at_least: Option<AtLeast>,
) -> (Vec<String>, String) {
    let mut patterns = Vec::new();
    let mut flags: Vec<String> = Vec::new();
    for id in strings {
        let pattern = policy.ir().pattern(*id);
        patterns.extend(pattern.patterns.iter().cloned());
        // Render base64 after the neighbours and
        // the validator.
        let mut on = |flag: String| {
            if !flags.contains(&flag) {
                flags.push(flag);
            }
        };
        for (set, flag) in [(pattern.nocase, "nocase"), (pattern.fullword, "fullword")] {
            if set {
                on(flag.to_owned());
            }
        }
        for (value, name) in [
            (&pattern.before, "before"),
            (&pattern.after, "after"),
            (&pattern.valid, "valid"),
        ] {
            if let Some(value) = value {
                on(format!("{name} \"{value}\""));
            }
        }
        if pattern.base64 {
            on("base64".to_owned());
        }
    }
    if matches!(at_least, Some(AtLeast::All)) {
        flags.push("all patterns must match".to_owned());
    }
    let semantics = if flags.is_empty() {
        String::new()
    } else {
        format!(" ({})", flags.join(", "))
    };
    (patterns, semantics)
}

const RENDER_BUDGET: usize = 4_096;

/// A value node rendered as an author reads it, each binder named by the collection it
/// ranges over (`domain`, innermost last).
pub fn render(policy: &Policy, id: NodeId, domain: &[NodeId]) -> String {
    render_value_checked(policy, id, domain, false).0
}

pub(crate) fn render_value_checked(
    policy: &Policy,
    id: NodeId,
    domain: &[NodeId],
    evidence: bool,
) -> (String, bool) {
    let budget = std::cell::Cell::new(RENDER_BUDGET);
    let truncated = std::cell::Cell::new(false);
    let text = render_value_bounded(policy, id, domain, evidence, &budget, &truncated);
    (text, truncated.get())
}

#[expect(clippy::too_many_lines, reason = "one arm per IR operation")]
fn render_value_bounded(
    policy: &Policy,
    id: NodeId,
    domain: &[NodeId],
    evidence: bool,
    budget: &std::cell::Cell<usize>,
    truncated: &std::cell::Cell<bool>,
) -> String {
    let remaining = budget.get();
    if remaining == 0 {
        truncated.set(true);
        return "...".to_owned();
    }
    budget.set(remaining - 1);
    let ir = policy.ir();
    let node = ir.node(id);
    let show = |id, domain: &[NodeId]| {
        render_value_bounded(policy, id, domain, evidence, budget, truncated)
    };
    let child = |at: usize| show(node.children[at], domain);
    let all = |from: usize| -> Vec<String> {
        let mut rendered = Vec::new();
        for &child in &node.children[from..] {
            if matches!(ir.node(child).op, Op::Null) {
                continue;
            }
            if budget.get() == 0 {
                truncated.set(true);
                rendered.push("...".to_owned());
                break;
            }
            rendered.push(show(child, domain));
        }
        rendered
    };
    match &node.op {
        Op::Bool(value) => value.to_string(),
        Op::Int(value) => value.clone(),
        Op::Float(bits) => {
            let value = f64::from_bits(*bits);
            if value.fract() == 0.0 && value.abs() < 1e15 {
                format!("{value:.0}")
            } else {
                value.to_string()
            }
        }
        Op::Text(text) => format!("\"{}\"", bounded_excerpt_checked(text, 60, truncated)),
        Op::Null => "null".to_owned(),
        Op::Array => format!("[{}]", all(0).join(", ")),
        Op::Var(index) => match domain.len().checked_sub(1 + *index as usize) {
            // A capture's binder is the value it captured (S-C-33).
            Some(at) if matches!(ir.node(domain[at]).op, Op::Exists) => {
                "the captured value".to_owned()
            }
            Some(at) => show(domain[at], &domain[..at]),
            None => "it".to_owned(),
        },
        Op::Surface(surface) => surface.name().to_owned(),
        Op::Section(name) | Op::TextRef(name) => name.clone(),
        Op::Param(name) => format!("params.{name}"),
        Op::Field(name) => format!("{}.{name}", child(0)),
        Op::Index(index) => format!("{}[{index}]", child(0)),
        Op::Slice(from, to) => format!(
            "{}[{}:{}]",
            child(0),
            from.map_or_else(String::new, |at| at.to_string()),
            to.map_or_else(String::new, |at| at.to_string())
        ),
        Op::Expand => format!("{}.*", child(0)),
        Op::Not => format!("not {}", child(0)),
        Op::And => all(0).join(" and "),
        Op::Or => match contains_any(policy, id) {
            Some((text, needles)) => format!(
                "{} contains_any {}",
                show(text, domain),
                described_patterns_checked(&needles, truncated)
            ),
            None => all(0).join(" or "),
        },
        Op::Compare(op) => format!("{} {} {}", child(0), compare_text(*op), child(1)),
        Op::Contains => format!("{} contains {}", child(0), child(1)),
        Op::Member => format!("{} in {}", child(0), child(1)),
        Op::Regex { pattern, .. } => format!("{} ~ \"{}\"", child(0), pattern),
        Op::Quantifier(every) => {
            let mut inner = domain.to_vec();
            inner.push(node.children[0]);
            format!(
                "{} of {} where {}",
                match every {
                    crate::foundation::ir::Every::Any => "any",
                    crate::foundation::ir::Every::All => "all",
                },
                child(0),
                show(node.children[1], &inner)
            )
        }
        Op::Filter => {
            let mut inner = domain.to_vec();
            inner.push(node.children[0]);
            format!("{} where {}", child(0), show(node.children[1], &inner))
        }
        Op::Map => {
            let mut inner = domain.to_vec();
            inner.push(node.children[0]);
            let value = show(node.children[1], &inner);
            match ir.node(node.children[2]).op {
                Op::Bool(true) => format!("[{value} for each {}]", child(0)),
                _ => format!(
                    "[{value} for each {} where {}]",
                    child(0),
                    show(node.children[2], &inner)
                ),
            }
        }
        Op::AtLeast(at_least) => {
            let count = match at_least {
                AtLeast::Count(count) => count.to_string(),
                AtLeast::All => "all".to_owned(),
            };
            format!("{count} of ({})", all(0).join(", "))
        }
        Op::Cond => format!("({} if {} else {})", child(1), child(0), child(2)),
        Op::Arith(arith) => format!(
            "({} {} {})",
            child(0),
            match arith {
                crate::foundation::ir::Arith::Add => "+",
                crate::foundation::ir::Arith::Sub => "-",
                crate::foundation::ir::Arith::Mul => "*",
            },
            child(1)
        ),
        Op::Pattern {
            strings,
            read,
            at_least,
        } => {
            let (patterns, semantics) = string_parts(policy, strings, *at_least);
            let operand = described_patterns_checked(&patterns, truncated);
            let text = node
                .children
                .first()
                .map_or_else(|| "it".to_owned(), |text| show(*text, domain));
            match read {
                PatternRead::Test => format!("{text} contains_any {operand}{semantics}"),
                PatternRead::Count => format!("count of {operand} in {text}{semantics}"),
                PatternRead::Position => {
                    format!("match position of {operand} in {text}{semantics}")
                }
                PatternRead::Spans => format!("spans of {operand} in {text}{semantics}"),
            }
        }
        Op::Strings(strings) => {
            described_patterns_checked(&string_parts(policy, strings, None).0, truncated)
        }
        Op::Capture(string) => format!(
            "{} in {} as captured",
            described_patterns_checked(
                &string_parts(policy, std::slice::from_ref(string), None).0,
                truncated,
            ),
            child(0)
        ),
        Op::Exists => {
            let mut inner = domain.to_vec();
            inner.push(id);
            show(node.children[0], &inner)
        }
        Op::Inside => format!("{} inside {}", child(0), child(1)),
        Op::Flow(flow) => match flow {
            crate::foundation::ir::Flow::Before {
                within,
                written_after,
            } => {
                let within = within.map_or_else(String::new, |n| format!("(within: {n})"));
                if *written_after {
                    format!("({} after{within} {})", child(1), child(0))
                } else {
                    format!("({} before{within} {})", child(0), child(1))
                }
            }
            crate::foundation::ir::Flow::Until => format!("({} until {})", child(0), child(1)),
        },
        // The evidence carries the places a join read, without the text of its filter.
        Op::Call("compiler_form:join") if evidence => "join(…)".to_owned(),
        Op::Call(id) => {
            let name = id.rsplit(':').next().unwrap_or(id);
            format!("{name}({})", all(0).join(", "))
        }
        // A trim is written as its call's messages: its own arguments, the input and size by
        // position and the rest by keyword, not its operation's name (S-E-52).
        Op::Model { operation, .. } if *operation == crate::foundation::ir::TRIM => {
            const NAMES: [Option<&str>; 5] =
                [None, None, Some("context"), Some("from"), Some("cut_keep")];
            let written: Vec<String> = node
                .children
                .iter()
                .zip(NAMES)
                .filter(|(child, _)| !matches!(ir.node(**child).op, Op::Null))
                .map(|(child, name)| {
                    let value = show(*child, domain);
                    name.map_or_else(|| value.clone(), |name| format!("{name}={value}"))
                })
                .collect();
            format!("trim({})", written.join(", "))
        }
        Op::Model { alias, operation } => {
            let name = operation.rsplit('.').next().unwrap_or(operation);
            format!("model(\"{alias}\").{name}({})", all(0).join(", "))
        }
        Op::Alias(alias) => format!("model(\"{alias}\")"),
        Op::Transform(name) => format!("{}.transform(\"{name}\")", child(0)),
        Op::Child(member) => format!("rule \"{}\"", policy.declarations()[*member].name),
        Op::CallRule(rule) => format!(
            "rule \"{}\"({})",
            policy.declarations()[*rule].name,
            all(0).join(", ")
        ),
        Op::Value(value) => policy.declarations()[*value].name.clone(),
        Op::Frame => format!("{}.{}", child(0), child(1)),
    }
}

/// A capped pattern list: `["a", "b"]`, `["a", ..., +2 more]`.
pub(crate) fn described_patterns_checked(
    patterns: &[String],
    truncated: &std::cell::Cell<bool>,
) -> String {
    described_patterns_with_total_checked(patterns, patterns.len(), truncated)
}

pub(crate) fn described_patterns_with_total_checked(
    patterns: &[String],
    total: usize,
    truncated: &std::cell::Cell<bool>,
) -> String {
    let shown: Vec<String> = patterns
        .iter()
        .take(MAX_DESCRIBED_PATTERNS)
        .map(|pattern| format!("\"{}\"", bounded_excerpt_checked(pattern, 60, truncated)))
        .collect();
    let omitted = total.saturating_sub(shown.len());
    if omitted > 0 {
        truncated.set(true);
        format!("[{}, +{omitted} more]", shown.join(", "))
    } else {
        format!("[{}]", shown.join(", "))
    }
}

pub(crate) fn bounded_excerpt_checked(
    text: &str,
    limit: usize,
    truncated: &std::cell::Cell<bool>,
) -> String {
    let (full, lossy) = excerpt_checked(text);
    if lossy {
        truncated.set(true);
    }
    if full.chars().count() <= limit {
        return full;
    }
    truncated.set(true);
    let mut cut: String = full.chars().take(limit - 1).collect();
    cut.push('…');
    cut
}

pub(crate) fn compare_text(op: Compare) -> &'static str {
    match op {
        Compare::Eq => "=",
        Compare::Ne => "!=",
        Compare::Gt => ">",
        Compare::Lt => "<",
        Compare::Ge => ">=",
        Compare::Le => "<=",
    }
}
