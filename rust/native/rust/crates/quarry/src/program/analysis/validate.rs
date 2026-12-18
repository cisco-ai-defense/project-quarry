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

//! The rule validator `check` runs (S-G-76): more than five flow operators, a flow operator
//! with no distance bound, comprehensions nested more than three deep, and a regex that
//! writes a doubled backslash. Each warning blocks.
//!
//! Quarry validates each public rule as its loader links it, so the validator walks
//! that rule here without building it:
//! - each variable and each imported value is substituted at every place it is read;
//! - a rule with `conversation:` that is no composed owner reads its condition as one check
//!   over its conversation, an `any` comprehension around both;
//! - a composed owner reads each of its children as such a check over the owner's
//!   conversation (the scanned messages without one), each child inside its own
//!   conversation's check; `N of` streams every combination of `N` children up to Python's
//!   former 4,096-case limit and reads each child once as a fold past it (S-F-20, C-72); and
//!   with `conversation:` the owner's own tests of each `and` or `or` are one check over it;
//! - a public rule call checks the callee's linked condition over the supplied messages;
//! - the strings are the rule's, its values', and each child's with its values'.

use std::collections::{HashMap, HashSet};

use crate::check::{children, raw_text};
use crate::load::{GroupKind, Policy};
use crate::syntax::ast::{self, Expr, ExprKind, FlowOp, LiteralKind, Modifier, SetMember};

use super::Authored;
use super::check::{Severity, Warning};

/// The most flow operators a rule writes without a warning.
const MAX_FLOWS: usize = 5;
/// The deepest a comprehension nests without a warning.
const MAX_NESTING: usize = 3;

/// What one place of the linked rule shows the validator.
#[derive(Clone, Debug)]
enum Event {
    /// A flow operator; whether it has no distance bound.
    Flow { unbounded: bool },
    /// A call remains a reference even when a variable containing it is substituted.
    Call(usize, usize),
    /// A comprehension, with the number of comprehensions around it.
    Comprehension(usize),
    /// A `~` pattern written as a string literal, as the engine reads it (S-D-3).
    Regex(String),
}

pub(super) type ImportLookup<'p> = HashMap<&'p str, &'p GroupKind>;

/// Index each declaration's imports once for the check report.
pub(super) fn index_imports(policy: &Policy) -> Vec<ImportLookup<'_>> {
    policy
        .declarations()
        .iter()
        .map(|declaration| {
            declaration
                .groups
                .iter()
                .map(|group| (group.name.as_str(), &group.kind))
                .collect()
        })
        .collect()
}

/// The validator's warnings for public rule `index` of `policy`, whose declarations
/// `written` writes.
pub(super) fn validate(
    policy: &Policy,
    written: &Authored,
    imports: &[ImportLookup<'_>],
    index: usize,
) -> Vec<Warning> {
    let Some(rule) = written.rule(index) else {
        return Vec::new();
    };
    let mut linker = Linker {
        policy,
        written,
        imports,
        expansions: HashMap::new(),
        checks: HashMap::new(),
        conditions: HashMap::new(),
        expanding: Vec::new(),
    };
    let mut patterns = Vec::new();
    linker.strings(index, &mut patterns);
    let mut events = Vec::new();
    for member in linker.members(index) {
        linker.strings(member, &mut patterns);
    }
    linker.condition(index, 0, &mut events);
    if let Some(collect) = &rule.collect {
        linker.expr(index, collect, 0, &mut Vec::new(), &mut events);
    }
    let mut diagnostics = Vec::new();
    let flows = linker.summarize(events, &mut diagnostics);
    patterns.extend(diagnostics.iter().filter_map(|event| match event {
        Event::Regex(pattern) => Some(("`~`".to_owned(), pattern.clone())),
        _ => None,
    }));
    let mut warnings = doubled_backslashes(patterns);
    for event in &diagnostics {
        match event {
            Event::Flow { unbounded } => {
                if *unbounded {
                    warnings.push(Warning::new(
                        Severity::Medium,
                        "Unbounded 'after' operator detected".to_owned(),
                        "Use 'after(within: N)' to limit timeline scan distance",
                        true,
                    ));
                }
            }
            Event::Comprehension(depth) => {
                warnings.push(Warning::new(
                    Severity::High,
                    format!("Nested comprehension depth {depth} exceeds recommended limit"),
                    "Flatten nested comprehensions or use intermediate variables",
                    true,
                ));
            }
            Event::Regex(_) | Event::Call(..) => {}
        }
    }
    if flows.is_none_or(|count| count > MAX_FLOWS as u128) {
        let count = flows.map_or_else(|| format!("more than {}", u128::MAX), |n| n.to_string());
        warnings.push(Warning::new(
            Severity::High,
            format!("Rule contains {count} flow operators (after/right_after)"),
            "Consider consolidating flow checks or splitting into multiple rules",
            true,
        ));
    }
    warnings
}

/// A warning for each regex that writes `\\`, which matches a literal backslash.
fn doubled_backslashes(patterns: Vec<(String, String)>) -> Vec<Warning> {
    patterns
        .into_iter()
        .filter(|(_, pattern)| pattern.contains("\\\\"))
        .map(|(place, pattern)| {
            Warning::new(
                Severity::Medium,
                format!(
                    "The regex `{pattern}` in {place} writes `\\\\`, which matches a literal backslash"
                ),
                format!(
                    "Write `{}`; Quarry passes a regex to the engine as written, so write each backslash once",
                    pattern.replace("\\\\", "\\")
                ),
                true,
            )
        })
        .collect()
}

/// Records a comprehension only when its nesting depth triggers a warning.
fn push_comprehension(events: &mut Vec<Event>, depth: usize) {
    if depth > MAX_NESTING {
        events.push(Event::Comprehension(depth));
    }
}

/// Walks declarations as Quarry links them, each expansion's events found once.
struct Linker<'p> {
    policy: &'p Policy,
    written: &'p Authored,
    imports: &'p [ImportLookup<'p>],
    /// The events of a variable or value substituted at a depth: (declaration, variable or
    /// none for a value, depth).
    expansions: HashMap<(usize, Option<String>, usize), Vec<Event>>,
    /// The events of a child's check at a depth: (owner, child, depth).
    checks: HashMap<(usize, usize, usize), Vec<Event>>,
    /// Emit diagnostics once per (rule, depth), counting flows at every call.
    conditions: HashMap<(usize, usize), Option<u128>>,
    /// The expansions in progress, which a cycle would repeat.
    expanding: Vec<(usize, Option<String>)>,
}

impl<'p> Linker<'p> {
    /// A public rule's linked predicate, entered either directly or by a rule call.
    fn condition(&mut self, index: usize, depth: usize, events: &mut Vec<Event>) {
        let Some(rule) = self.written.rule(index) else {
            return;
        };
        if self.policy.declarations()[index].is_owner() {
            self.owner(
                index,
                &rule.condition,
                rule.conversation.as_ref(),
                depth,
                events,
            );
        } else if let Some(conversation) = &rule.conversation {
            push_comprehension(events, depth);
            self.expr(index, conversation, depth + 1, &mut Vec::new(), events);
            self.expr(index, &rule.condition, depth + 1, &mut Vec::new(), events);
        } else {
            self.expr(index, &rule.condition, depth, &mut Vec::new(), events);
        }
    }

    /// Follow each public condition once per depth. A repeated call still counts all
    /// its flows. Overflow means the threshold was exceeded even without an exact total.
    fn summarize(&mut self, events: Vec<Event>, diagnostics: &mut Vec<Event>) -> Option<u128> {
        let mut total = Some(0u128);
        for event in events {
            #[cfg(test)]
            STEPS.set(STEPS.get() + 1);
            let count = if let Event::Call(index, depth) = event {
                if let Some(count) = self.conditions.get(&(index, depth)) {
                    *count
                } else {
                    let mut body = Vec::new();
                    self.condition(index, depth, &mut body);
                    let count = self.summarize(body, diagnostics);
                    self.conditions.insert((index, depth), count);
                    count
                }
            } else {
                let flow = matches!(event, Event::Flow { .. });
                if !matches!(event, Event::Flow { unbounded: false }) {
                    diagnostics.push(event);
                }
                Some(u128::from(flow))
            };
            total = total.zip(count).and_then(|(a, b)| a.checked_add(b));
        }
        total
    }

    fn group(&self, index: usize, name: &str) -> Option<&'p GroupKind> {
        self.imports[index].get(name).copied()
    }

    /// The private rules declaration `index` links as an owner, in import order.
    fn members(&self, index: usize) -> Vec<usize> {
        self.policy.declarations()[index]
            .groups
            .iter()
            .flat_map(|group| match &group.kind {
                GroupKind::Rule(member) => vec![*member],
                GroupKind::Pack(members) => members.clone(),
                _ => Vec::new(),
            })
            .collect()
    }

    /// The regex strings declaration `index` holds: its own, then each imported value's.
    fn strings(&self, index: usize, patterns: &mut Vec<(String, String)>) {
        let own = match self.written.syntax(index) {
            ast::Declaration::Rule(rule) => &rule.strings,
            ast::Declaration::Value(value) => &value.strings,
        };
        for string in own {
            let regex = string
                .modifiers
                .iter()
                .any(|modifier| matches!(modifier, Modifier::Flag(name) if name.text == "regex"));
            if !regex {
                continue;
            }
            let items = match &string.value.kind {
                LiteralKind::Array(items) => items.iter().collect(),
                _ => vec![&string.value],
            };
            for item in items {
                if let LiteralKind::String(raw) = &item.kind {
                    patterns.push((format!("`{}`", string.name.text), raw_text(raw).to_owned()));
                }
            }
        }
        for group in &self.policy.declarations()[index].groups {
            if let GroupKind::Value(value) = group.kind {
                self.strings(value, patterns);
            }
        }
    }

    /// The owner's condition (`_link_condition`): each group it reads becomes its children's
    /// checks, and with `conversation:` each run of its own tests one check over it.
    fn owner(
        &mut self,
        index: usize,
        expr: &Expr,
        conversation: Option<&Expr>,
        depth: usize,
        events: &mut Vec<Event>,
    ) {
        let expr = ungrouped(expr);
        if let Some(conversation) = conversation
            && !self.reads_group(index, expr, &mut Vec::new())
        {
            self.own_check(index, conversation, &[expr], depth, events);
            return;
        }
        match &expr.kind {
            ExprKind::And(_) | ExprKind::Or(_) => {
                let parts = operands(expr);
                match conversation {
                    None => {
                        for part in parts {
                            self.owner(index, part, None, depth, events);
                        }
                    }
                    Some(conversation) => {
                        let (verdicts, tests): (Vec<&Expr>, Vec<&Expr>) = parts
                            .into_iter()
                            .partition(|part| self.reads_group(index, part, &mut Vec::new()));
                        if !tests.is_empty() {
                            self.own_check(index, conversation, &tests, depth, events);
                        }
                        for part in verdicts {
                            self.owner(index, part, Some(conversation), depth, events);
                        }
                    }
                }
            }
            ExprKind::Not(inner) => self.owner(index, inner, conversation, depth, events),
            ExprKind::Name(name) => match self.group(index, &name.text) {
                Some(GroupKind::Rule(member)) => {
                    let member = *member;
                    self.check(index, member, depth, events);
                }
                _ => self.variable_or_copy(index, expr, conversation, depth, events),
            },
            ExprKind::StringSet {
                quantifier,
                members,
            } => {
                let Some(group_names) = set_groups(members) else {
                    self.expr(index, expr, depth, &mut Vec::new(), events);
                    return;
                };
                let mut children = Vec::new();
                let mut named =
                    HashSet::with_capacity(group_names.len().min(self.imports[index].len()));
                for name in group_names {
                    if !named.insert(name) {
                        continue;
                    }
                    match self.group(index, name) {
                        Some(GroupKind::Rule(member)) => children.push(*member),
                        Some(GroupKind::Pack(pack)) => children.extend(pack.iter().copied()),
                        _ => {}
                    }
                }
                if let ast::Quantifier::Count(count) = quantifier {
                    let count = count.raw.parse().unwrap_or(0);
                    if count == 0 || count > children.len() {
                        return;
                    }
                    if combinations_within_limit(children.len(), count, MAX_COMBINATIONS) {
                        let per_child: Vec<Vec<Event>> = children
                            .iter()
                            .map(|&child| {
                                let mut sub = Vec::new();
                                self.check(index, child, depth, &mut sub);
                                sub
                            })
                            .collect();
                        for_each_combination(children.len(), count, |chosen| {
                            for &at in chosen {
                                events.extend(per_child[at].iter().cloned());
                            }
                        });
                        return;
                    }
                }
                for child in children {
                    self.check(index, child, depth, events);
                }
            }
            _ => self.expr(index, expr, depth, &mut Vec::new(), events),
        }
    }

    /// A variable the owner's condition reads is substituted before linking, so its groups
    /// link as if written in place; anything else is copied unchanged.
    fn variable_or_copy(
        &mut self,
        index: usize,
        expr: &Expr,
        conversation: Option<&Expr>,
        depth: usize,
        events: &mut Vec<Event>,
    ) {
        if let ExprKind::Name(name) = &expr.kind
            && let Some(value) = self.variable(index, &name.text)
            && !self.expanding.contains(&(index, Some(name.text.clone())))
        {
            self.expanding.push((index, Some(name.text.clone())));
            self.owner(index, value, conversation, depth, events);
            self.expanding.pop();
            return;
        }
        self.expr(index, expr, depth, &mut Vec::new(), events);
    }

    /// One check of the owner's own `tests` over its `conversation`.
    fn own_check(
        &mut self,
        index: usize,
        conversation: &Expr,
        tests: &[&Expr],
        depth: usize,
        events: &mut Vec<Event>,
    ) {
        push_comprehension(events, depth);
        self.expr(index, conversation, depth + 1, &mut Vec::new(), events);
        for test in tests {
            self.expr(index, test, depth + 1, &mut Vec::new(), events);
        }
    }

    /// Child `member`'s check in owner `index` at comprehension `depth`: an `any` over the
    /// owner's conversation (or the messages), around the child's own check.
    fn check(&mut self, index: usize, member: usize, depth: usize, events: &mut Vec<Event>) {
        let key = (index, member, depth);
        if let Some(found) = self.checks.get(&key) {
            events.extend(found.iter().cloned());
            return;
        }
        let mut found = Vec::new();
        push_comprehension(&mut found, depth);
        if let Some(conversation) = self
            .written
            .rule(index)
            .and_then(|owner| owner.conversation.as_ref())
        {
            self.expr(index, conversation, depth + 1, &mut Vec::new(), &mut found);
        }
        if let Some(child) = self.written.rule(member) {
            match &child.conversation {
                Some(conversation) => {
                    push_comprehension(&mut found, depth + 1);
                    self.expr(member, conversation, depth + 2, &mut Vec::new(), &mut found);
                    self.expr(
                        member,
                        &child.condition,
                        depth + 2,
                        &mut Vec::new(),
                        &mut found,
                    );
                }
                None => {
                    self.expr(
                        member,
                        &child.condition,
                        depth + 1,
                        &mut Vec::new(),
                        &mut found,
                    );
                }
            }
        }
        events.extend(found.iter().cloned());
        self.checks.insert(key, found);
    }

    fn variable(&self, index: usize, name: &str) -> Option<&'p Expr> {
        self.written
            .rule(index)?
            .variables
            .iter()
            .find(|binding| binding.name.text == name)
            .map(|binding| &binding.value)
    }

    /// Whether `expr` reads one of the owner's groups of private rules.
    fn reads_group<'e>(&self, index: usize, expr: &'e Expr, bound: &mut Vec<&'e str>) -> bool {
        match &expr.kind {
            ExprKind::Name(name) if !bound.contains(&name.text.as_str()) => {
                if matches!(
                    self.group(index, &name.text),
                    Some(GroupKind::Rule(_) | GroupKind::Pack(_))
                ) {
                    return true;
                }
                // A variable is substituted where it is read (the load rejects cycles).
                return self
                    .variable(index, &name.text)
                    .is_some_and(|value| self.reads_group(index, value, &mut Vec::new()));
            }
            ExprKind::StringSet { members, .. } if set_groups(members).is_some() => return true,
            _ => {}
        }
        let binder = binder(expr);
        children(expr).into_iter().enumerate().any(|(at, child)| {
            let scoped = binder.filter(|(from, _)| at >= *from);
            if let Some((_, name)) = scoped {
                bound.push(name);
            }
            let found = self.reads_group(index, child, bound);
            if scoped.is_some() {
                bound.pop();
            }
            found
        })
    }

    /// The events of `expr` in declaration `index` at comprehension `depth`, with each
    /// variable and imported value it reads substituted.
    fn expr<'e>(
        &mut self,
        index: usize,
        expr: &'e Expr,
        depth: usize,
        bound: &mut Vec<&'e str>,
        events: &mut Vec<Event>,
    ) {
        match &expr.kind {
            ExprKind::Flow {
                op,
                within,
                left,
                right,
            } => {
                events.push(Event::Flow {
                    unbounded: within.is_none()
                        && matches!(op, FlowOp::Before | FlowOp::After | FlowOp::Until),
                });
                // Python lowers `before` and `right_before` to `after` with swapped operands.
                let (first, second) = if matches!(op, FlowOp::Before | FlowOp::RightBefore) {
                    (right, left)
                } else {
                    (left, right)
                };
                self.expr(index, first, depth, bound, events);
                self.expr(index, second, depth, bound, events);
                return;
            }
            ExprKind::Quantified { .. } | ExprKind::Filter { .. } | ExprKind::Map { .. } => {
                push_comprehension(events, depth);
            }
            ExprKind::Regex { pattern, .. } => {
                if let ExprKind::Literal(literal) = &pattern.kind
                    && let LiteralKind::String(raw) = &literal.kind
                {
                    let text = raw_text(raw);
                    if text.contains("\\\\") {
                        events.push(Event::Regex(text.to_owned()));
                    }
                }
            }
            ExprKind::Name(name) if !bound.contains(&name.text.as_str()) => {
                self.substitute(index, &name.text, depth, events);
                return;
            }
            ExprKind::StringSet { members, .. } if set_groups(members).is_some() => {
                self.owner(index, expr, None, depth, events);
                return;
            }
            ExprKind::Call { name, .. }
                if !bound.contains(&name.text.as_str())
                    && let Some(GroupKind::Call(callee)) = self.group(index, &name.text) =>
            {
                let callee = *callee;
                push_comprehension(events, depth);
                for argument in children(expr) {
                    self.expr(index, argument, depth + 1, bound, events);
                }
                events.push(Event::Call(callee, depth + 1));
                return;
            }
            _ => {}
        }
        let binder = binder(expr);
        let inner = if binder.is_some() { depth + 1 } else { depth };
        for (at, child) in children(expr).into_iter().enumerate() {
            let scoped = binder.filter(|(from, _)| at >= *from);
            if let Some((_, name)) = scoped {
                bound.push(name);
            }
            self.expr(index, child, inner, bound, events);
            if scoped.is_some() {
                bound.pop();
            }
        }
    }

    /// The events of variable or imported value `name` of declaration `index`, substituted
    /// at `depth`; nothing for any other name.
    fn substitute(&mut self, index: usize, name: &str, depth: usize, events: &mut Vec<Event>) {
        let (target, variable, value) = if let Some(value) = self.variable(index, name) {
            (index, Some(name.to_owned()), value)
        } else if let Some(GroupKind::Value(value)) = self.group(index, name) {
            let value = *value;
            match self.written.syntax(value) {
                ast::Declaration::Value(declared) => (value, None, &declared.value),
                ast::Declaration::Rule(_) => return,
            }
        } else {
            return;
        };
        let key = (target, variable.clone(), depth);
        if let Some(found) = self.expansions.get(&key) {
            events.extend(found.iter().cloned());
            return;
        }
        if self.expanding.contains(&(target, variable.clone())) {
            return;
        }
        self.expanding.push((target, variable));
        let mut found = Vec::new();
        self.expr(target, value, depth, &mut Vec::new(), &mut found);
        self.expanding.pop();
        events.extend(found.iter().cloned());
        self.expansions.insert(key, found);
    }
}

/// The child from which `expr` binds a name, and the name, for a comprehension; the
/// collection is the child before it.
fn binder(expr: &Expr) -> Option<(usize, &str)> {
    match &expr.kind {
        ExprKind::Quantified { binder, .. }
        | ExprKind::Filter { binder, .. }
        | ExprKind::Map { binder, .. } => Some((1, binder.text.as_str())),
        _ => None,
    }
}

/// `expr` without the parentheses around it, which Quarry's tree does not keep.
fn ungrouped(mut expr: &Expr) -> &Expr {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}

/// The operands of an `and` or `or`, with nested ones of the same operator flattened.
fn operands(expr: &Expr) -> Vec<&Expr> {
    let and = matches!(expr.kind, ExprKind::And(_));
    let mut found = Vec::new();
    let mut pending = vec![expr];
    while let Some(next) = pending.pop() {
        let next = ungrouped(next);
        match &next.kind {
            ExprKind::And(parts) if and => pending.extend(parts.iter().rev()),
            ExprKind::Or(parts) if !and => pending.extend(parts.iter().rev()),
            _ => found.push(next),
        }
    }
    found
}

/// Python's former 4,096-case combination limit for `N of` groups (C-72).
const MAX_COMBINATIONS: usize = 4_096;

/// Whether `C(len, count) <= limit` without allocating or overflowing.
fn combinations_within_limit(len: usize, count: usize, limit: usize) -> bool {
    if count == 0 || count > len {
        return true;
    }
    let k = count.min(len - count);
    let mut total: u128 = 1;
    let limit = limit as u128;
    for i in 1..=k {
        total = total * (len - k + i) as u128 / i as u128;
        if total > limit {
            return false;
        }
    }
    true
}

/// Streams each `count`-element combination of `0..len` in `itertools.combinations` order.
fn for_each_combination(len: usize, count: usize, mut visit: impl FnMut(&[usize])) {
    if count == 0 || count > len {
        return;
    }
    let mut chosen: Vec<usize> = (0..count).collect();
    loop {
        visit(&chosen);
        let Some(at) = (0..count).rev().find(|&at| chosen[at] != at + len - count) else {
            return;
        };
        chosen[at] += 1;
        for next in at + 1..count {
            chosen[next] = chosen[next - 1] + 1;
        }
    }
}

/// The group names of `any of (g, ...)`, when it lists groups rather than strings.
fn set_groups(members: &[SetMember]) -> Option<Vec<&str>> {
    members
        .iter()
        .map(|member| match member {
            SetMember::Group(name) => Some(name.text.as_str()),
            SetMember::String { .. } => None,
        })
        .collect()
}

#[cfg(test)]
thread_local! {
    static STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[test]
fn check_summarizes_shared_conditions() {
    use crate::config::Configuration;
    use crate::load::{Source, Version};
    use crate::program::{Profile, Program};
    use std::fmt::Write as _;

    let mut text = String::from(
        "rule \"r0\"\ncondition:\n    user_said(\"a\") after(within: 1) user_said(\"b\")\n",
    );
    for depth in 1..=14 {
        writeln!(text, "rule \"r{depth}\"\nimports:\n    prev = \"r{}\"\nvariables:\n    v = prev(messages)\ncondition:\n    v or v", depth - 1).unwrap();
    }
    let program = Program::load_with(
        &Configuration::empty(),
        crate::program::Input::Check(&[Source {
            name: "inline:0".to_owned(),
            text,
        }]),
        Version::parse("2.0.0a1").unwrap(),
        Profile::Any,
        &|_, _| Ok(None),
        &crate::program::Extensions::default(),
        &|_, _| None,
    )
    .unwrap();
    STEPS.set(0);
    let checks = program.check_rules().unwrap();
    let steps = STEPS.get();
    assert!(steps < 2_000, "{steps} validation steps");
    let top = checks.iter().find(|c| c.name == "r14").unwrap();
    let mut flows = top
        .warnings
        .iter()
        .filter(|w| w.message.contains("flow operators"));
    assert!(flows.next().unwrap().message.contains("16384"));
    assert!(flows.next().is_none());
}
