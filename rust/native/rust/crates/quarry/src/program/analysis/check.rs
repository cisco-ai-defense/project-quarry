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

//! `quarry check` (S-G-76): each public rule's complexity, from its cost class, and its
//! warnings: the rule validator's, which read the syntax, then the advisories found on the
//! IR (constant verdicts, a missing anchor, and matchability),
//! then its deprecated spellings.

use super::Authored;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant};

use crate::foundation::ir::AtLeast;
use crate::foundation::ir::Compare;
use crate::foundation::ir::Cost;
use crate::foundation::ir::Every;
use crate::foundation::ir::Ir;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::Surface;
use crate::load::Policy;
use crate::program::Program;
use crate::program::matchability::{self, Outcome};
use crate::syntax::ast;

/// A warning's severity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    /// Low.
    Low,
    /// Medium.
    Medium,
    /// High.
    High,
}

/// One warning about a rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Warning {
    /// Its severity.
    pub severity: Severity,
    /// What is wrong.
    pub message: String,
    /// What to do.
    pub suggestion: String,
    /// Whether it makes `check` exit 1.
    pub blocks: bool,
    /// For a deprecated spelling (S-F-43), its catalog id and its canonical spelling.
    pub deprecated: Option<(&'static str, String)>,
}

impl Warning {
    pub(crate) fn new(
        severity: Severity,
        message: String,
        suggestion: impl Into<String>,
        blocks: bool,
    ) -> Self {
        Warning {
            severity,
            message,
            suggestion: suggestion.into(),
            blocks,
            deprecated: None,
        }
    }
}

/// One rule's report.
#[derive(Clone, Debug)]
pub struct RuleCheck {
    /// The rule's name.
    pub name: String,
    /// Its complexity level.
    pub complexity: &'static str,
    /// The source it was loaded from.
    pub source: String,
    /// Its warnings, in report order.
    pub warnings: Vec<Warning>,
}

/// Checks every public rule of `program`, whose declarations `written` writes, in load
/// order.
#[must_use]
pub fn check(program: &Program, written: &Authored) -> Vec<RuleCheck> {
    let policy = program.compiled_policy();
    let imports = super::validate::index_imports(policy);
    let mut matchability_budget = Duration::from_secs(20);
    program
        .rules
        .iter()
        .map(|rule| {
            let lowered = &policy.lowered()[rule.index];
            let mut warnings = Vec::new();
            warnings.extend(super::validate::validate(
                policy, written, &imports, rule.index,
            ));
            let advisor = Advisor { policy, written };
            let collects = written
                .rule(rule.index)
                .is_some_and(|rule| rule.collect.is_some());
            warnings.extend(advisor.quality(
                &rule.name,
                rule.index,
                collects,
                lowered.condition,
                &mut matchability_budget,
            ));
            warnings.extend(advisor.bind_alone(&rule.name, lowered.condition));
            warnings.extend(advisor.polarity(&rule.name, rule.index, lowered.condition));
            warnings.extend(
                policy
                    .warnings()
                    .iter()
                    .filter(|warning| warning.rule == rule.name)
                    .map(|warning| Warning {
                        deprecated: Some((warning.item, warning.canonical.clone())),
                        ..Warning::new(
                            Severity::Low,
                            format!(
                                "line {}: `{}` is a deprecated {}",
                                warning.line, warning.written, warning.item
                            ),
                            format!("Write `{}`", warning.canonical),
                            false,
                        )
                    }),
            );
            let mut cost = policy.ir().facts(lowered.condition).cost;
            if let Some(collect) = lowered.collect {
                cost = cost.max(policy.ir().facts(collect).cost);
            }
            RuleCheck {
                name: rule.name.clone(),
                complexity: complexity(cost),
                source: rule.source.clone(),
                warnings,
            }
        })
        .collect()
}

impl Authored {
    /// The syntax of declaration `index`.
    #[must_use]
    pub(super) fn syntax(&self, index: usize) -> &ast::Declaration {
        &self.declarations[index].2
    }

    /// The rule declaration `index` declares, when it is one.
    #[must_use]
    pub(super) fn rule(&self, index: usize) -> Option<&ast::Rule> {
        match self.syntax(index) {
            ast::Declaration::Rule(rule) => Some(rule),
            ast::Declaration::Value(_) => None,
        }
    }

    /// The text of the source declaration `index` is written in.
    #[must_use]
    pub(super) fn text(&self, index: usize) -> &str {
        &self.declarations[index].1
    }
}

/// A cost class as a complexity level (S-G-76): a rule that searches no text is low, one
/// that searches the conversation in this process medium, and one that calls a model high.
fn complexity(cost: Cost) -> &'static str {
    match cost {
        Cost::Pure => "LOW",
        Cost::Local => "MEDIUM",
        Cost::Finder | Cost::Paid => "HIGH",
    }
}

/// The most leaves the constant-verdict and matchability checks enumerate assignments of.
const MAX_LEAVES: usize = 12;

/// The IR advisories of one policy.
struct Advisor<'p> {
    policy: &'p Policy,
    written: &'p Authored,
}

/// What a leaf test fixes about the value it reads, when it holds.
#[derive(Clone, Debug)]
enum Fact {
    /// The value is this text.
    Equals(String),
    /// The value holds this text.
    Contains(String),
    /// The integer value compares with this bound.
    Bound(Compare, i128),
}

impl Advisor<'_> {
    fn ir(&self) -> &Ir {
        self.policy.ir()
    }

    /// S-G-76's constant-verdict and anchor warnings, as Python's `quality_warnings` gives
    /// them: always false, else always true for a rule without `collect:` or a capture, else
    /// no anchor for a rule without `collect:`. Otherwise check matchability.
    fn quality(
        &self,
        name: &str,
        index: usize,
        collect: bool,
        root: NodeId,
        matchability_budget: &mut Duration,
    ) -> Vec<Warning> {
        match self.constant(root) {
            Some(false) => {
                if self.reaches_test_on_content(root)
                    && let Outcome::ContentNo(reason) =
                        self.matchability(index, matchability_budget)
                {
                    return vec![matchability_warning(reason)];
                }
                return vec![Warning::new(
                    Severity::High,
                    format!(
                        "Rule '{name}' has a condition that is always false for complete scans (vacuous condition)."
                    ),
                    "Remove contradictory conditions or correct the comparison bounds.",
                    true,
                )];
            }
            Some(true)
                if !collect
                    && !self.reaches(root, &|id| matches!(self.ir().node(id).op, Op::Exists)) =>
            {
                return vec![Warning::new(
                    Severity::High,
                    format!(
                        "Rule '{name}' has a condition that is always true for complete scans (tautology)."
                    ),
                    "Add a condition that checks a message, tool call, or other detection signal.",
                    true,
                )];
            }
            _ => {}
        }
        if !collect && !self.anchored(root) {
            return vec![Warning::new(
                Severity::Medium,
                format!("Rule '{name}' has no specific event or message-content anchor."),
                "Add a tool-call, flow, or message-content predicate to identify the behavior.",
                false,
            )];
        }
        let outcome = self.matchability(index, matchability_budget);
        if matches!(outcome, Outcome::AbstractNo | Outcome::ContentNo(_)) {
            vec![matchability_warning(
                outcome.reason().unwrap_or_default().to_owned(),
            )]
        } else {
            Vec::new()
        }
    }

    fn matchability(&self, index: usize, budget: &mut Duration) -> Outcome {
        let start = Instant::now();
        let outcome = matchability::search(self.policy, index, 4_096, 4_096, start + *budget);
        *budget = budget.saturating_sub(start.elapsed());
        outcome
    }

    /// The root a child, value or called rule node reads.
    fn linked(&self, op: &Op) -> Option<NodeId> {
        match op {
            Op::Child(index) | Op::CallRule(index) | Op::Value(index) => self
                .policy
                .lowered()
                .get(*index)
                .map(|lowered| lowered.condition),
            _ => None,
        }
    }

    /// Whether a node `test` accepts is reachable from `root`, through linked rules too.
    fn reaches(&self, root: NodeId, test: &dyn Fn(NodeId) -> bool) -> bool {
        let mut stack = vec![root];
        let mut seen = HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            let node = self.ir().node(id);
            if test(id) {
                return true;
            }
            stack.extend(node.children.iter().copied());
            stack.extend(self.linked(&node.op));
        }
        false
    }

    /// The verdict `root` has on every complete scan, when it has one: the boolean skeleton
    /// over its leaf tests, with each leaf free except where the tests on one value
    /// contradict each other. A leaf that is an `any` over a body that never holds never
    /// holds, and an `all` over a body that always holds always holds.
    fn constant(&self, root: NodeId) -> Option<bool> {
        let mut leaves = Vec::new();
        let mut fixed = HashMap::new();
        self.leaves(root, &mut leaves, &mut fixed, &mut HashSet::new())?;
        let facts: Vec<Option<(NodeId, Fact)>> =
            leaves.iter().map(|leaf| self.fact(*leaf)).collect();
        let mut seen = [false, false];
        for assignment in 0u32..(1 << leaves.len()) {
            let value = |at: usize| assignment & (1 << at) != 0;
            if !feasible(&facts, &value) {
                continue;
            }
            let index: HashMap<NodeId, bool> = leaves
                .iter()
                .enumerate()
                .map(|(at, leaf)| (*leaf, value(at)))
                .collect();
            let verdict = self.evaluate(root, &index, &fixed, &mut HashMap::new());
            seen[usize::from(verdict)] = true;
            if seen[0] && seen[1] {
                return None;
            }
        }
        match seen {
            [false, true] => Some(true),
            [true, false] => Some(false),
            _ => None,
        }
    }

    /// Collects the leaves of `id`'s boolean skeleton, and the leaves whose value is fixed;
    /// none when there are too many to enumerate.
    fn leaves(
        &self,
        id: NodeId,
        leaves: &mut Vec<NodeId>,
        fixed: &mut HashMap<NodeId, bool>,
        visited: &mut HashSet<NodeId>,
    ) -> Option<()> {
        // The IR shares a repeated subexpression, so each node is expanded once.
        if !visited.insert(id) {
            return Some(());
        }
        let node = self.ir().node(id);
        match &node.op {
            Op::Not | Op::And | Op::Or | Op::AtLeast(_) => {
                for child in &node.children {
                    self.leaves(*child, leaves, fixed, visited)?;
                }
            }
            Op::Quantifier(every) if !fixed.contains_key(&id) => {
                let body = node.children.get(1).copied()?;
                match (every, self.constant(body)) {
                    (Every::Any, Some(false)) => {
                        fixed.insert(id, false);
                    }
                    (Every::All, Some(true)) => {
                        fixed.insert(id, true);
                    }
                    _ => push_leaf(id, leaves)?,
                }
            }
            Op::Exists if !fixed.contains_key(&id) => {
                let body = node.children.first().copied()?;
                if self.constant(body) == Some(false) {
                    fixed.insert(id, false);
                } else {
                    push_leaf(id, leaves)?;
                }
            }
            Op::Bool(_) | Op::Quantifier(_) | Op::Exists => {}
            _ => push_leaf(id, leaves)?,
        }
        Some(())
    }

    fn evaluate(
        &self,
        id: NodeId,
        leaves: &HashMap<NodeId, bool>,
        fixed: &HashMap<NodeId, bool>,
        known: &mut HashMap<NodeId, bool>,
    ) -> bool {
        if let Some(value) = fixed
            .get(&id)
            .or_else(|| leaves.get(&id))
            .or_else(|| known.get(&id))
        {
            return *value;
        }
        let node = self.ir().node(id);
        let values: Vec<bool> = node
            .children
            .iter()
            .map(|child| self.evaluate(*child, leaves, fixed, known))
            .collect();
        let mut children = values.into_iter();
        let value = match &node.op {
            Op::Bool(value) => *value,
            Op::Not => !children.next().unwrap_or(false),
            Op::And => children.all(|value| value),
            Op::Or => children.any(|value| value),
            Op::AtLeast(AtLeast::All) => children.all(|value| value),
            Op::AtLeast(AtLeast::Count(count)) => {
                u64::try_from(children.filter(|value| *value).count()).unwrap_or(u64::MAX) >= *count
            }
            _ => false,
        };
        known.insert(id, value);
        value
    }

    /// What leaf `id` fixes about the value it tests, when it holds: equality with a text,
    /// containing a text, or an integer bound.
    fn fact(&self, id: NodeId) -> Option<(NodeId, Fact)> {
        let node = self.ir().node(id);
        let literal = |child: NodeId| match &self.ir().node(child).op {
            Op::Text(text) => Some(Literal::Text(text.clone())),
            Op::Int(int) => int.parse().ok().map(Literal::Int),
            Op::Float(bits) => Some(Literal::Float(f64::from_bits(*bits))),
            _ => None,
        };
        match (&node.op, node.children.as_ref()) {
            (Op::Compare(compare), [left, right]) => {
                let (subject, value, compare) = match (literal(*left), literal(*right)) {
                    (None, Some(value)) => (*left, value, *compare),
                    (Some(value), None) => (*right, value, flipped(*compare)),
                    _ => return None,
                };
                match (value, compare) {
                    (Literal::Text(text), Compare::Eq) => Some((subject, Fact::Equals(text))),
                    (Literal::Int(int), compare) if is_count(self.ir(), subject) => {
                        Some((subject, Fact::Bound(compare, int)))
                    }
                    // A count is an integer, so a fractional bound is the integer bound on
                    // the same side: `n < 2.5` is `n <= 2`, `n >= 2.5` is `n >= 3`, and
                    // `n = 2.5` never holds.
                    (Literal::Float(bound), compare)
                        if is_count(self.ir(), subject) && bound.is_finite() =>
                    {
                        integer_bound(compare, bound)
                            .map(|(compare, int)| (subject, Fact::Bound(compare, int)))
                    }
                    _ => None,
                }
            }
            (Op::Contains, [text, needle]) => match literal(*needle) {
                Some(Literal::Text(needle)) => Some((*text, Fact::Contains(needle))),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether `root` names an event or message content (S-G-76, as Quarry's
    /// `_has_event_anchor`): an event-order operator, a paid check, a function of a bound event
    /// or a named call or response, or a test of a value read from the conversation other than
    /// a bare count of a surface. A test of the offered tools by name is no anchor; a child or
    /// called rule is anchored where its own tests are.
    fn anchored(&self, root: NodeId) -> bool {
        let ir = self.ir();
        self.reaches(root, &|id| match &ir.node(id).op {
            Op::Flow(_) | Op::Model { .. } | Op::Inside | Op::Capture(_) | Op::Pattern { .. } => {
                true
            }
            Op::Call(name) => {
                ANCHOR_FUNCTIONS.contains(name)
                    || ir.facts(id).cost >= Cost::Finder
                    || (name.starts_with("function:") && !ir.facts(id).free.is_empty())
            }
            _ => false,
        }) || self.reaches_test_on_content(root)
    }

    fn reaches_test_on_content(&self, root: NodeId) -> bool {
        let ir = self.ir();
        let reads_content = |child: NodeId| {
            let facts = ir.facts(child);
            let node = ir.node(child);
            let bare_count = matches!(
                node.op,
                Op::Call("compiler_form:len" | "compiler_form:count")
            ) && node
                .children
                .first()
                .is_some_and(|inner| matches!(ir.node(*inner).op, Op::Surface(_)));
            !bare_count
                && !matches!(node.op, Op::Surface(surface) if surface != Surface::SystemPrompt)
                && (!facts.surfaces.is_empty() || !facts.free.is_empty())
        };
        let mut stack = vec![root];
        let mut seen = HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            let node = ir.node(id);
            let test = matches!(
                node.op,
                Op::Compare(_) | Op::Contains | Op::Member | Op::Regex { .. }
            );
            if test && node.children.iter().any(|child| reads_content(*child)) {
                return true;
            }
            stack.extend(node.children.iter().copied());
            stack.extend(self.linked(&node.op));
        }
        false
    }

    /// An `or` that holds a capture's bind site beside a read of the
    /// captured value, so the read never decides: the condition holds exactly when the bind
    /// matches.
    fn bind_alone(&self, name: &str, root: NodeId) -> Vec<Warning> {
        let ir = self.ir();
        let mut found = false;
        let mut stack: Vec<(NodeId, Option<u32>)> = vec![(root, None)];
        let mut seen = HashSet::new();
        while let Some((id, captured)) = stack.pop() {
            if !seen.insert((id, captured)) {
                continue;
            }
            let node = ir.node(id);
            match &node.op {
                Op::Exists => {
                    stack.extend(node.children.iter().map(|child| (*child, Some(0))));
                    continue;
                }
                Op::Or => {
                    if let Some(depth) = captured {
                        let binds = node
                            .children
                            .iter()
                            .any(|child| matches!(ir.node(*child).op, Op::Capture(_)));
                        // The `or` equals its bind only when every other operand reads
                        // the captured value, which never holds without the bind.
                        let others: Vec<NodeId> = node
                            .children
                            .iter()
                            .copied()
                            .filter(|child| !matches!(ir.node(*child).op, Op::Capture(_)))
                            .collect();
                        let reads = !others.is_empty()
                            && others
                                .iter()
                                .all(|child| ir.facts(*child).free.contains(&depth));
                        found |= binds && reads;
                    }
                }
                _ => {}
            }
            let opens = binds_from(&node.op);
            for (at, child) in node.children.iter().enumerate() {
                let deeper = opens.is_some_and(|from| at >= from);
                stack.push((*child, captured.map(|depth| depth + u32::from(deeper))));
            }
        }
        if !found {
            return Vec::new();
        }
        vec![Warning::new(
            Severity::Medium,
            format!(
                "Rule '{name}' reads its captured value only under `or` beside the capture's bind, so that `or` holds exactly when the bind matches."
            ),
            "Test the captured value under `and` with its bind, or remove the read.",
            false,
        )]
    }

    /// Each paid check the rule tests both rising and falling with its
    /// value, counting each enclosing `not` as a reversal, named with the two reads.
    fn polarity(&self, name: &str, index: usize, root: NodeId) -> Vec<Warning> {
        let ir = self.ir();
        let mut reads: BTreeMap<NodeId, (Vec<NodeId>, Vec<NodeId>)> = BTreeMap::new();
        let mut stack = vec![(root, true)];
        let mut seen = HashSet::new();
        while let Some((id, positive)) = stack.pop() {
            if !seen.insert((id, positive)) {
                continue;
            }
            let node = ir.node(id);
            if let (Op::Compare(compare), [left, right]) = (&node.op, node.children.as_ref()) {
                for (check, rising) in [(*left, *compare), (*right, flipped(*compare))] {
                    if !is_paid_check(ir, check) {
                        continue;
                    }
                    let entry = reads.entry(check).or_default();
                    let (up, down) = match rising {
                        Compare::Gt | Compare::Ge => (positive, !positive),
                        Compare::Lt | Compare::Le => (!positive, positive),
                        Compare::Eq | Compare::Ne => (true, true),
                    };
                    if up {
                        entry.0.push(id);
                    }
                    if down {
                        entry.1.push(id);
                    }
                }
            }
            match &node.op {
                Op::Not => stack.extend(node.children.iter().map(|child| (*child, !positive))),
                Op::Cond => {
                    if let Some(test) = node.children.first() {
                        stack.push((*test, positive));
                        stack.push((*test, !positive));
                    }
                    stack.extend(node.children.iter().skip(1).map(|child| (*child, positive)));
                }
                _ => stack.extend(node.children.iter().map(|child| (*child, positive))),
            }
            if let Some(linked) = self.linked(&node.op) {
                stack.push((linked, positive));
            }
        }
        let text = |id: NodeId| self.text(index, id);
        reads
            .into_iter()
            .filter_map(|(check, (up, down))| {
                let first = *up.first()?;
                let second = down.iter().copied().find(|read| *read != first).or_else(|| down.first().copied())?;
                Some(Warning::new(
                    Severity::Medium,
                    format!(
                        "Rule '{name}' reads the paid check `{}` in both polarities: `{}` and `{}`.",
                        text(check),
                        text(first),
                        text(second)
                    ),
                    "Test the check's value in one direction only; a failed check in a rule that reads it both ways can leave the verdict unknown when every value of the check gives one verdict.",
                    false,
                ))
            })
            .collect()
    }

    /// The source text of the authored condition node `id` was lowered from in declaration
    /// `index`, the shortest one. A node a child or called rule owns is looked up in that
    /// declaration.
    fn text(&self, index: usize, id: NodeId) -> String {
        let shortest = |at: usize| {
            let rule = self.written.rule(at)?;
            let nodes = self.policy.lowered()[at].authored.source_nodes.get(&id)?;
            let authored = crate::check::preorder(&rule.condition);
            nodes
                .iter()
                .filter_map(|node| authored.get(*node))
                .map(|expr| (expr.span.start.offset, expr.span.end.offset))
                .min_by_key(|(start, end)| end - start)
                .and_then(|(start, end)| self.written.text(at).get(start..end))
                .map(str::to_owned)
        };
        shortest(index)
            .or_else(|| {
                (0..self.policy.lowered().len())
                    .filter(|at| *at != index)
                    .find_map(shortest)
            })
            .unwrap_or_else(|| "?".to_owned())
    }
}

fn matchability_warning(reason: String) -> Warning {
    Warning::new(
        Severity::High,
        reason,
        "Review the rule's conditions for unintended contradictions",
        true,
    )
}

/// The catalog functions that name a particular event: a tool call or response by name, or
/// a role's message content.
const ANCHOR_FUNCTIONS: [&str; 7] = [
    "function:user_said",
    "function:assistant_said",
    "function:called_tool",
    "function:has_sequence",
    "function:call_sequence",
    "function:get_tool_calls",
    "function:get_tool_responses",
];

fn push_leaf(id: NodeId, leaves: &mut Vec<NodeId>) -> Option<()> {
    if !leaves.contains(&id) {
        if leaves.len() == MAX_LEAVES {
            return None;
        }
        leaves.push(id);
    }
    Some(())
}

enum Literal {
    Text(String),
    Int(i128),
    Float(f64),
}

/// The bound a count (an integer from 0) meets exactly when it meets `compare` with the
/// finite `bound`: a fractional bound is the integer bound on the same side, and an equality
/// with one, which no integer meets, is `< 0`, its inequality `>= 0`; `None` for a bound past
/// `i128`.
fn integer_bound(compare: Compare, bound: f64) -> Option<(Compare, i128)> {
    // A whole number as its digits; one past `i128` is no count's bound.
    let whole = |value: f64| -> Option<i128> { format!("{value:.0}").parse().ok() };
    if bound.fract() == 0.0 {
        return Some((compare, whole(bound)?));
    }
    match compare {
        Compare::Lt | Compare::Le => Some((Compare::Le, whole(bound.floor())?)),
        Compare::Gt | Compare::Ge => Some((Compare::Ge, whole(bound.ceil())?)),
        Compare::Eq => Some((Compare::Lt, 0)),
        Compare::Ne => Some((Compare::Ge, 0)),
    }
}

/// `compare` with its operands swapped.
fn flipped(compare: Compare) -> Compare {
    match compare {
        Compare::Gt => Compare::Lt,
        Compare::Lt => Compare::Gt,
        Compare::Ge => Compare::Le,
        Compare::Le => Compare::Ge,
        other => other,
    }
}

/// Whether `id` is a paid model operation's value.
fn is_paid_check(ir: &Ir, id: NodeId) -> bool {
    matches!(ir.node(id).op, Op::Model { .. } | Op::Call(_)) && ir.facts(id).cost >= Cost::Finder
}

/// Whether an assignment of truth values to the leaves can hold together: the tests that
/// hold or fail on one value agree with some value.
fn feasible(facts: &[Option<(NodeId, Fact)>], value: &dyn Fn(usize) -> bool) -> bool {
    let mut subjects: HashMap<NodeId, Vec<(&Fact, bool)>> = HashMap::new();
    for (at, fact) in facts.iter().enumerate() {
        if let Some((subject, fact)) = fact {
            subjects
                .entry(*subject)
                .or_default()
                .push((fact, value(at)));
        }
    }
    subjects.values().all(|tests| consistent(tests))
}

fn consistent(tests: &[(&Fact, bool)]) -> bool {
    let equal = tests.iter().find_map(|(fact, holds)| match fact {
        Fact::Equals(text) if *holds => Some(text.as_str()),
        _ => None,
    });
    // An empty needle makes `contains` false on every text (S-D-4).
    let contains = |text: &str, needle: &str| !needle.is_empty() && text.contains(needle);
    if tests
        .iter()
        .any(|(fact, holds)| *holds && matches!(fact, Fact::Contains(needle) if needle.is_empty()))
    {
        return false;
    }
    if let Some(value) = equal {
        return tests.iter().all(|(fact, holds)| match fact {
            Fact::Equals(text) => (text == value) == *holds,
            Fact::Contains(needle) => contains(value, needle) == *holds,
            Fact::Bound(..) => true,
        });
    }
    // Counts: the values the holding and failing bounds allow, from 0, overlap.
    let mut low = 0;
    let mut high = i128::MAX;
    let mut excluded = Vec::new();
    for (fact, holds) in tests {
        let Fact::Bound(compare, bound) = fact else {
            continue;
        };
        let compare = if *holds { *compare } else { negated(*compare) };
        match compare {
            Compare::Gt => low = low.max(bound.saturating_add(1)),
            Compare::Ge => low = low.max(*bound),
            Compare::Lt => high = high.min(bound.saturating_sub(1)),
            Compare::Le => high = high.min(*bound),
            Compare::Eq => {
                low = low.max(*bound);
                high = high.min(*bound);
            }
            Compare::Ne => excluded.push(*bound),
        }
    }
    if low > high {
        return false;
    }
    if high.saturating_sub(low) < 64 {
        return (low..=high).any(|candidate| !excluded.contains(&candidate));
    }
    true
}

/// Whether `id` is a count, which is an integer from 0 on every scan.
fn is_count(ir: &Ir, id: NodeId) -> bool {
    matches!(
        ir.node(id).op,
        Op::Call("compiler_form:len" | "compiler_form:count" | "function:count_tool_calls")
    )
}

/// The children from which `op` opens a binder, as the IR's evaluation does.
fn binds_from(op: &Op) -> Option<usize> {
    match op {
        Op::Quantifier(_) | Op::Filter | Op::Map => Some(1),
        Op::Exists => Some(0),
        _ => None,
    }
}

/// The comparison that holds exactly when `compare` fails on an integer.
fn negated(compare: Compare) -> Compare {
    match compare {
        Compare::Eq => Compare::Ne,
        Compare::Ne => Compare::Eq,
        Compare::Gt => Compare::Le,
        Compare::Le => Compare::Gt,
        Compare::Lt => Compare::Ge,
        Compare::Ge => Compare::Lt,
    }
}
