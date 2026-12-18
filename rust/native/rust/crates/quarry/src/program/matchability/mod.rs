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

//! Offline reachability of one typed rule over the supported message model.

mod abstract_search;
mod compiler;
mod content;
mod guard;

use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

use serde::Serialize;

use crate::foundation::ir::NodeId;
use crate::foundation::ir::Surface;
use crate::load::Policy;

type Valuation = u128;

#[derive(Clone, Copy, Debug)]
enum Stop {
    Checks,
    Time,
    Unsupported(&'static str),
}

impl Stop {
    fn reason(self) -> String {
        match self {
            Self::Checks => "feasibility check limit reached".to_owned(),
            Self::Time => "max verification time exceeded".to_owned(),
            Self::Unsupported(what) => format!("unsupported {what}"),
        }
    }
}

struct Budget {
    end: Instant,
    checks: usize,
    states: usize,
}

impl Budget {
    fn time(&self) -> Result<(), Stop> {
        if Instant::now() >= self.end {
            Err(Stop::Time)
        } else {
            Ok(())
        }
    }

    fn check(&mut self) -> Result<(), Stop> {
        self.time()?;
        self.checks = self.checks.checked_sub(1).ok_or(Stop::Checks)?;
        Ok(())
    }
}

/// A message constructed by the finite content model, suitable for native replay.
#[derive(Clone, Debug, Serialize)]
pub struct Message {
    /// Its role.
    pub role: &'static str,
    /// The original, case-sensitive text.
    pub content: String,
}

/// The proof or the candidate yielded by the verifier. A candidate requires native replay
/// before the public API can call it a match.
pub enum Outcome {
    /// No matching state has a path even with unconstrained predicates.
    AbstractNo,
    /// No nonempty conversation can match within the content model.
    ContentNo(String),
    /// A conversation for the evaluator to replay.
    Candidate(Vec<Message>),
    /// The reason the verifier could not decide.
    Unknown(String),
}

impl Outcome {
    /// The leading line of a negative proof.
    #[must_use]
    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::AbstractNo => {
                Some("no matching verdict is reachable even with unconstrained atom valuations")
            }
            Self::ContentNo(reason) | Self::Unknown(reason) => Some(reason),
            Self::Candidate(_) => None,
        }
    }
}

/// Searches the abstract product and then the content product for one declaration.
#[must_use]
pub(super) fn search(
    policy: &Policy,
    rule: usize,
    checks: usize,
    states: usize,
    end: Instant,
) -> Outcome {
    let mut budget = Budget {
        end,
        checks,
        states,
    };
    let result = (|| {
        budget.time()?;
        let abstract_model = compiler::compile(policy, rule, true, &budget)?;
        match abstract_model.abstract_path(false, &budget) {
            Ok(None) => return Ok(Outcome::AbstractNo),
            Ok(Some(_)) | Err(Stop::Checks) => {}
            Err(error) => return Err(error),
        }
        let model = compiler::compile(policy, rule, false, &budget)?;
        let events = model.feasible(&mut budget)?;
        Ok(match model.reachable(&events, &budget)? {
            Some(path) => Outcome::Candidate(
                path.into_iter()
                    .map(|index| Message {
                        role: events[index].role,
                        content: events[index].content.clone(),
                    })
                    .collect(),
            ),
            None => Outcome::ContentNo(model.conflict(&events, policy, rule, &budget)),
        })
    })();
    result.unwrap_or_else(|stop| Outcome::Unknown(stop.reason()))
}

#[derive(Clone, Debug)]
enum Expr {
    Bool(bool),
    Atom(usize),
    Closed(usize),
    Verdict(usize),
    Completion(usize),
    Not(Arc<Expr>),
    Count(usize, Arc<[Expr]>),
    If(Arc<[Expr; 3]>),
}

impl Expr {
    fn any(items: Vec<Self>) -> Self {
        if Self::complementary(&items) {
            Self::Bool(true)
        } else {
            Self::Count(1, items.into())
        }
    }

    fn all(items: Vec<Self>) -> Self {
        if Self::complementary(&items) {
            Self::Bool(false)
        } else {
            Self::Count(items.len(), items.into())
        }
    }

    fn complementary(items: &[Self]) -> bool {
        let mut terms = HashSet::new();
        for item in items {
            let (term, negated) = match item {
                Self::Not(inner) => (inner.as_ref(), true),
                other => (other, false),
            };
            let (kind, index) = match term {
                Self::Atom(index) => (0, *index),
                Self::Closed(index) => (1, *index),
                Self::Verdict(index) => (2, *index),
                Self::Completion(index) => (3, *index),
                _ => continue,
            };
            if terms.contains(&(kind, index, !negated)) {
                return true;
            }
            terms.insert((kind, index, negated));
        }
        false
    }

    fn not(self) -> Self {
        Self::Not(Arc::new(self))
    }

    fn checks(&self, found: &mut BTreeSet<usize>, visited: &mut HashSet<*const ()>) {
        let mut nested = |key, items: &[Expr]| {
            if visited.insert(key) {
                for item in items {
                    item.checks(found, visited);
                }
            }
        };
        match self {
            Self::Verdict(index) => {
                found.insert(*index);
            }
            Self::Not(item) => nested(
                Arc::as_ptr(item).cast(),
                std::slice::from_ref(item.as_ref()),
            ),
            Self::Count(_, items) => nested(Arc::as_ptr(items).cast(), items),
            Self::If(items) => nested(Arc::as_ptr(items).cast(), items.as_slice()),
            _ => {}
        }
    }

    fn grounded_on(&self, surface: Surface, atoms: &[Atom]) -> bool {
        self.grounded_parts(surface, atoms, &mut HashSet::new())
    }

    fn grounded_parts(
        &self,
        surface: Surface,
        atoms: &[Atom],
        visited: &mut HashSet<*const ()>,
    ) -> bool {
        let mut nested = |key, items: &[Expr]| {
            !visited.insert(key)
                || items
                    .iter()
                    .all(|item| item.grounded_parts(surface, atoms, visited))
        };
        match self {
            Self::Bool(_) => true,
            Self::Atom(index) => {
                matches!(atoms[*index], Atom::Content(owner, _) if owner == surface)
            }
            Self::Not(item) => nested(
                Arc::as_ptr(item).cast(),
                std::slice::from_ref(item.as_ref()),
            ),
            Self::Count(_, items) => nested(Arc::as_ptr(items).cast(), items),
            Self::If(items) => nested(Arc::as_ptr(items).cast(), items.as_slice()),
            _ => false,
        }
    }

    fn false_without_atoms(&self) -> bool {
        !self.eval(&Frame::new(&[], 0, 0))
    }

    fn eval(&self, frame: &Frame<'_>) -> bool {
        match self {
            Self::Bool(value) => *value,
            Self::Atom(index) => frame.read_bit(frame.event, *index),
            Self::Closed(index) => frame.read_bit(frame.closed, *index),
            Self::Verdict(index) => frame.states[*index].matched,
            Self::Completion(index) => bit(frame.completed, *index),
            Self::Not(item) => frame.computed(Arc::as_ptr(item).cast(), || !item.eval(frame)),
            Self::Count(0, _) => true,
            Self::Count(count, items) => frame.computed(Arc::as_ptr(items).cast(), || {
                if *count == 1 {
                    return items.iter().any(|item| item.eval(frame));
                }
                if *count == items.len() {
                    return items.iter().all(|item| item.eval(frame));
                }
                let mut remaining = *count;
                for (index, item) in items.iter().enumerate() {
                    if remaining > items.len() - index {
                        break;
                    }
                    if item.eval(frame) {
                        remaining -= 1;
                        if remaining == 0 {
                            return true;
                        }
                    }
                }
                false
            }),
            Self::If(parts) => frame.computed(Arc::as_ptr(parts).cast(), || {
                parts[if parts[0].eval(frame) { 1 } else { 2 }].eval(frame)
            }),
        }
    }
}

fn bit(mask: Valuation, index: usize) -> bool {
    mask & (1 << index) != 0
}

struct Frame<'a> {
    event: Valuation,
    closed: Valuation,
    states: &'a [State],
    completed: Valuation,
    memo: RefCell<HashMap<*const (), bool>>,
    read: Cell<Valuation>,
}

impl<'a> Frame<'a> {
    fn new(states: &'a [State], closed: Valuation, event: Valuation) -> Self {
        Self {
            event,
            closed,
            states,
            completed: 0,
            memo: RefCell::default(),
            read: Cell::new(0),
        }
    }

    fn read_bit(&self, mask: Valuation, index: usize) -> bool {
        self.read.set(self.read.get() | (1 << index));
        bit(mask, index)
    }

    fn computed(&self, identity: *const (), eval: impl FnOnce() -> bool) -> bool {
        let prior = self.memo.borrow().get(&identity).copied();
        if let Some(value) = prior {
            return value;
        }
        let value = eval();
        self.memo.borrow_mut().insert(identity, value);
        value
    }
}

#[derive(Clone, Debug)]
struct Selection {
    member: Expr,
    test: Expr,
    implies_membership: bool,
}

impl Selection {
    fn holds(self) -> Expr {
        if self.implies_membership {
            self.test
        } else {
            Expr::all(vec![self.member, self.test])
        }
    }
}

enum Monitor {
    Any(Expr),
    All(Selection),
    Before {
        left: Expr,
        right: Expr,
        within: Option<u64>,
    },
    Until {
        gates: Vec<Selection>,
        release: Expr,
    },
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct State {
    matched: bool,
    memory: u64,
}

impl Monitor {
    fn initial(&self) -> State {
        State {
            matched: matches!(self, Self::All(_)),
            memory: u64::from(matches!(self, Self::Until { .. })),
        }
    }

    fn advance(&self, previous: State, frame: &Frame<'_>) -> (State, bool) {
        let State { matched, memory } = previous;
        match self {
            Self::Any(test) => (
                State {
                    matched: matched || test.eval(frame),
                    memory,
                },
                false,
            ),
            Self::All(selected) => (
                State {
                    matched: matched && (!selected.member.eval(frame) || selected.test.eval(frame)),
                    memory,
                },
                false,
            ),
            Self::Before {
                left,
                right,
                within,
            } => {
                let seen = memory != 0 && within.is_none_or(|width| memory <= width);
                let complete = seen && right.eval(frame);
                let memory = if left.eval(frame) {
                    1
                } else if !seen {
                    0
                } else if let Some(width) = within {
                    if memory == *width { 0 } else { memory + 1 }
                } else {
                    1
                };
                (
                    State {
                        matched: matched || complete,
                        memory,
                    },
                    complete,
                )
            }
            Self::Until { gates, release } => {
                let complete = memory != 0 && release.eval(frame);
                let held = memory != 0
                    && (gates
                        .iter()
                        .any(|gate| gate.member.eval(frame) && gate.test.eval(frame))
                        || !gates.iter().any(|gate| gate.member.eval(frame)));
                (
                    State {
                        matched: matched || complete,
                        memory: u64::from(held),
                    },
                    complete,
                )
            }
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum Atom {
    Membership(Surface),
    Content(Surface, content::Test),
    Opaque(Surface, NodeId),
}

impl Atom {
    fn describe(&self) -> String {
        match self {
            Self::Membership(surface) => format!("event in {}", surface.name()),
            Self::Content(surface, content::Test::Equals(text)) => {
                format!("{}.content = {}", surface.name(), serde_json::json!(text))
            }
            Self::Content(surface, content::Test::Contains { needles, nocase }) => {
                let mode = if *nocase { " nocase" } else { "" };
                format!(
                    "{}.content contains_any {}{mode}",
                    surface.name(),
                    serde_json::json!(needles)
                )
            }
            Self::Opaque(..) => unreachable!("the content model has no opaque atoms"),
        }
    }
}

struct Event {
    values: Valuation,
    role: &'static str,
    content: String,
}

struct Model {
    root: Expr,
    monitors: Vec<Monitor>,
    monitor_sources: Vec<(usize, NodeId)>,
    atoms: Vec<Atom>,
    closed: usize,
    sources: HashMap<usize, Vec<(usize, NodeId)>>,
}

fn format_source_node(policy: &Policy, root: usize, decl: usize, node: usize) -> String {
    if decl == root {
        node.to_string()
    } else {
        format!("{}:{node}", policy.declarations()[decl].name)
    }
}

impl Model {
    fn conflict(&self, events: &[Event], policy: &Policy, rule: usize, budget: &Budget) -> String {
        let mut reason = "no nonempty user, assistant, or system conversation message matches in the supported content model".to_owned();
        if let Some(tree) = self.tree_conflict(events, policy, rule, budget) {
            let _ = write!(reason, "{tree}");
            return reason;
        }
        let Ok(Some(path)) = self.abstract_path(true, budget) else {
            return reason;
        };
        let mut state = self.initial();
        for step in path {
            let next_state = self.advance(&state, step.values).0;
            let mask = self
                .reduced_transition_mask(&state, &next_state, step.values, budget)
                .ok()
                .flatten()
                .unwrap_or(step.used);
            state = next_state;
            let expected = step.values;
            let feasible = |mask: Valuation| {
                events
                    .iter()
                    .any(|event| (event.values ^ expected) & mask == 0)
            };
            let mut mask = mask;
            if feasible(mask) {
                continue;
            }
            for index in 0..self.atoms.len() {
                if !bit(mask, index) {
                    continue;
                }
                if budget.time().is_err() {
                    return reason;
                }
                let without = mask & !(1 << index);
                if !feasible(without) {
                    mask = without;
                }
            }
            if mask == 0 {
                return reason;
            }
            reason.push_str(
                "\n    a matching path requires incompatible predicate values on the same message:",
            );
            for (index, atom) in self.atoms.iter().enumerate() {
                if !bit(mask, index) {
                    continue;
                }
                let label = atom.describe();
                let label = if bit(expected, index) {
                    label
                } else {
                    format!("not ({label})")
                };
                let _ = write!(reason, "\n      {label}");
                let nodes = self
                    .sources
                    .get(&index)
                    .into_iter()
                    .flatten()
                    .filter_map(|(decl, source)| {
                        policy.lowered()[*decl]
                            .authored
                            .source_nodes
                            .get(source)
                            .map(|nodes| nodes.iter().map(move |node| (*decl, *node)))
                    })
                    .flatten()
                    .collect::<BTreeSet<_>>();
                if nodes.len() == 1 {
                    if let Some(&(decl, node)) = nodes.first() {
                        let reference = format_source_node(policy, rule, decl, node);
                        let _ = write!(reason, " (source node {reference})");
                    }
                } else if !nodes.is_empty() {
                    let nodes = nodes
                        .into_iter()
                        .map(|(decl, node)| format_source_node(policy, rule, decl, node))
                        .collect::<Vec<_>>();
                    let _ = write!(reason, " (source nodes {})", nodes.join(", "));
                }
            }
            break;
        }
        reason
    }

    fn tree_conflict(
        &self,
        events: &[Event],
        policy: &Policy,
        rule: usize,
        budget: &Budget,
    ) -> Option<String> {
        let mut checks = BTreeSet::new();
        self.root.checks(&mut checks, &mut HashSet::new());
        if checks.len() < 2 {
            return None;
        }
        let required = self.reduced_root_requirements(budget).ok()??;
        if required.is_empty() {
            return None;
        }
        let probe = |checks: &[(usize, bool)]| -> Result<bool, Stop> {
            Ok(self
                .reachable_for(events, budget, |frame| {
                    checks
                        .iter()
                        .all(|(index, wanted)| frame.states[*index].matched == *wanted)
                })?
                .is_some())
        };
        let mut conflict = required.clone();
        for &(index, _) in &required {
            let remaining: Vec<_> = conflict
                .iter()
                .copied()
                .filter(|(item, _)| *item != index)
                .collect();
            if !probe(&remaining).ok()? {
                conflict = remaining;
            }
        }
        if conflict.is_empty() {
            return None;
        }
        let mut reason = if conflict.len() == 1 {
            "\n    a matching tree path requires an impossible check outcome:".to_owned()
        } else {
            "\n    a matching tree path requires incompatible check outcomes:".to_owned()
        };
        for (index, wanted) in conflict {
            let (decl, source) = self.monitor_sources[index];
            let authored = &policy.lowered()[decl].authored;
            let label = authored.labels.get(&source)?;
            let outcome = if wanted { "match" } else { "not match" };
            let _ = write!(reason, "\n      {label} must {outcome}");
            if let Some(node) = authored
                .source_nodes
                .get(&source)
                .and_then(|nodes| nodes.first())
            {
                let reference = format_source_node(policy, rule, decl, *node);
                let _ = write!(reason, " (source node {reference})");
            }
        }
        Some(reason)
    }

    fn feasible(&self, budget: &mut Budget) -> Result<Vec<Event>, Stop> {
        let tests = self
            .atoms
            .iter()
            .filter_map(|atom| match atom {
                Atom::Content(_, test) => Some(test.clone()),
                _ => None,
            })
            .collect::<Vec<_>>();
        let messages = content::feasible(&tests, budget)?;
        let mut events = Vec::new();
        for (mask, content) in messages {
            for role in ["user", "assistant", "system"] {
                let mut next_test = 0;
                let mut values = 0;
                for (index, atom) in self.atoms.iter().enumerate() {
                    let value = match atom {
                        Atom::Membership(surface) => on_surface(*surface, role),
                        Atom::Content(surface, _) => {
                            let holds = bit(mask, next_test) && on_surface(*surface, role);
                            next_test += 1;
                            holds
                        }
                        Atom::Opaque(..) => {
                            unreachable!("the content compiler rejects opaque tests")
                        }
                    };
                    values |= Valuation::from(value) << index;
                }
                events.push(Event {
                    values,
                    role,
                    content: content.clone(),
                });
            }
        }
        Ok(events)
    }

    fn initial(&self) -> Vec<State> {
        self.monitors.iter().map(Monitor::initial).collect()
    }

    fn advance(&self, state: &[State], event: Valuation) -> (Vec<State>, Valuation) {
        let mut frame = Frame::new(state, 0, event);
        let next = self
            .monitors
            .iter()
            .zip(state)
            .enumerate()
            .map(|(index, (monitor, old))| {
                let (next, complete) = monitor.advance(*old, &frame);
                frame.completed |= Valuation::from(complete) << index;
                next
            })
            .collect();
        (next, frame.read.get())
    }

    fn reachable(&self, events: &[Event], budget: &Budget) -> Result<Option<Vec<usize>>, Stop> {
        self.reachable_for(events, budget, |frame| self.root.eval(frame))
    }

    fn reachable_for(
        &self,
        events: &[Event],
        budget: &Budget,
        accepts: impl Fn(&Frame<'_>) -> bool,
    ) -> Result<Option<Vec<usize>>, Stop> {
        let mut seen = HashSet::new();
        let mut states = vec![(self.initial(), None)];
        let mut at = 0;
        while at < states.len() {
            budget.time()?;
            let (state, prior) = &states[at];
            if prior.is_some() && accepts(&Frame::new(state, 0, 0)) {
                let mut path = Vec::new();
                let mut last = at;
                while let Some((previous, event)) = states[last].1 {
                    path.push(event);
                    last = previous;
                }
                path.reverse();
                return Ok(Some(path));
            }
            let mut next_states = Vec::new();
            for (index, event) in events.iter().enumerate() {
                if index % 64 == 0 {
                    budget.time()?;
                }
                let (next, _) = self.advance(state, event.values);
                if seen.insert(next.clone()) {
                    if seen.len() > budget.states {
                        return Err(Stop::Checks);
                    }
                    next_states.push((next, Some((at, index))));
                }
            }
            states.extend(next_states);
            at += 1;
        }
        Ok(None)
    }
}

fn on_surface(surface: Surface, role: &str) -> bool {
    match surface {
        Surface::UserMessages => role == "user",
        Surface::AssistantMessages => role == "assistant",
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use crate::load::{Environment, Source, Version, load};

    use super::{Outcome, search};

    fn search_rule(source: &str, name: &str) -> Outcome {
        let env = Environment::empty(Version::parse("2.0.0a1").expect("version"));
        let policy = load(
            &[Source {
                name: "inline:0".to_owned(),
                text: source.to_owned(),
            }],
            &env,
        )
        .expect("policy loads");
        let index = policy
            .declarations()
            .iter()
            .position(|decl| decl.name == name)
            .expect("rule exists");
        search(
            &policy,
            index,
            4_096,
            4_096,
            Instant::now() + Duration::from_secs(5),
        )
    }

    #[test]
    fn content_conflict_reports_minimal_incompatible_predicates() {
        let source = r#"rule "Minimal"
condition:
    any m in messages where m.content == "a" and m.content contains "a" and m.content contains "Z"

rule "Surface"
condition:
    any m in user_messages where m.content == "ΟΣ" and m.content contains "Z"
"#;
        let Outcome::ContentNo(minimal) = search_rule(source, "Minimal") else {
            panic!("expected ContentNo for Minimal");
        };
        assert!(
            minimal.contains("incompatible predicate values on the same message:"),
            "missing conflict heading: {minimal}"
        );
        assert!(
            minimal.contains("messages.content = \"a\""),
            "missing equality predicate: {minimal}"
        );
        assert!(
            minimal.contains("messages.content contains_any [\"Z\"]"),
            "missing conflicting contains predicate: {minimal}"
        );
        assert!(
            !minimal.contains("messages.content contains_any [\"a\"]"),
            "redundant predicate should be dropped: {minimal}"
        );
        assert!(
            !minimal.contains("event in messages"),
            "unread membership atom should not be blamed: {minimal}"
        );

        let Outcome::ContentNo(surface) = search_rule(source, "Surface") else {
            panic!("expected ContentNo for Surface");
        };
        assert!(
            surface.contains("user_messages.content = \"ΟΣ\""),
            "missing equality predicate: {surface}"
        );
        assert!(
            surface.contains("user_messages.content contains_any [\"Z\"]"),
            "missing contains predicate: {surface}"
        );
        assert!(
            !surface.contains("event in user_messages"),
            "unread membership atom should not be blamed: {surface}"
        );
    }

    #[test]
    fn tree_conflict_resolves_labels_from_imported_declarations() {
        let source = r#"private rule "A"
condition:
    any m in user_messages where m.content == "a"

private rule "B"
condition:
    all m in user_messages where m.content == "b"

rule "Imported"
imports:
    a = "A"
    b = "B"
condition:
    a and b
"#;
        let Outcome::ContentNo(reason) = search_rule(source, "Imported") else {
            panic!("expected ContentNo for Imported");
        };
        assert!(
            reason.contains("a matching tree path requires incompatible check outcomes:"),
            "missing tree conflict explanation: {reason}"
        );
        assert!(
            reason.contains(
                "any m in user_messages where (m.content == \"a\") must match (source node A:0)"
            ),
            "missing A label and declaration-scoped source node: {reason}"
        );
        assert!(
            reason.contains(
                "all m in user_messages where (m.content == \"b\") must match (source node B:0)"
            ),
            "missing B label and declaration-scoped source node: {reason}"
        );
    }

    #[test]
    fn conflict_explanations_match_reduced_guards_and_true_first_order() {
        // 1. Reduced transition guard drops `contains "Z"`, keeping `== "a"` and `== "ZZ"`.
        let reduced = r#"rule "Reduced"
condition:
    any m in messages where m.content == "a" and (m.content contains "Z" or m.content == "ZZ") and (not (m.content contains "Z") or m.content == "ZZ")
"#;
        let Outcome::ContentNo(reason) = search_rule(reduced, "Reduced") else {
            panic!("expected ContentNo for Reduced");
        };
        assert!(reason.contains("messages.content = \"a\""), "{reason}");
        assert!(reason.contains("messages.content = \"ZZ\""), "{reason}");
        assert!(
            !reason.contains("contains_any [\"Z\"]"),
            "tautological predicate must be eliminated by reduced guard: {reason}"
        );

        // 2. True-first abstract traversal reports `== "a"` and `== "b"` (not `== "c"`).
        let ordered = r#"rule "Ordered"
condition:
    any m in messages where m.content == "a" and (m.content == "b" or m.content == "c")
"#;
        let Outcome::ContentNo(reason) = search_rule(ordered, "Ordered") else {
            panic!("expected ContentNo for Ordered");
        };
        assert!(reason.contains("messages.content = \"a\""), "{reason}");
        assert!(reason.contains("messages.content = \"b\""), "{reason}");
        assert!(
            !reason.contains("messages.content = \"c\""),
            "true-first path should pick b before c: {reason}"
        );

        // 3. Reduced root guard for `(A or B) and (A or not B)` requires only `A`, not `B`.
        let root_reduced = r#"private rule "A"
condition:
    any m in messages where m.content == "a" and m.content == "b" and m.content == "c"

private rule "B"
condition:
    any m in messages where m.content == "a" and m.content == "b"

rule "RootReduced"
imports:
    a = "A"
    b = "B"
condition:
    (a or b) and (a or not b)
"#;
        let Outcome::ContentNo(reason) = search_rule(root_reduced, "RootReduced") else {
            panic!("expected ContentNo for RootReduced");
        };
        assert!(
            reason.contains("a matching tree path requires an impossible check outcome:"),
            "{reason}"
        );
        assert!(
            reason.contains(
                "any m in messages where ((m.content == \"a\") and (m.content == \"b\") and (m.content == \"c\")) must match (source node A:0)"
            ),
            "expected A to be blamed: {reason}"
        );
        assert!(
            !reason.contains("source node B:0"),
            "irrelevant check B must not be blamed: {reason}"
        );
    }
}
