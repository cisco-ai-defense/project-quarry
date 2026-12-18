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

//! What the evaluator derives from a loaded policy once, before any scan: per node, whether
//! it reads a capture or a parameter (which its memo key must hold), how many readers it has
//! and whether a quantifier hoists it (the memo's criteria, PM-9, PM-31 to PM-33); per
//! capture, the proof its reference prefilter reads (PM-28). Input read facts belong to
//! the compiled policy.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::Arc;

use crate::config::costs::{Costs, Overrides};

mod schedule;
use crate::foundation::ir;
use crate::foundation::ir::Compare;
use crate::foundation::ir::Cost;
use crate::foundation::ir::Every;
use crate::foundation::ir::Ir;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::Surface;
use crate::foundation::ir::Ty;
use crate::foundation::numbers::Int;
use crate::foundation::scheduling::{Level, Score};
use crate::load::Policy;
use crate::load::reads::{RuleReads, orders_items};
use crate::services::conversation::Role;
use crate::services::value::{Text, Value};
use crate::tokens::split::Read;
pub(crate) use schedule::{OperationPrices, Price, Schedule};
use smallvec::SmallVec;

/// The per-policy facts the evaluator reads.
#[derive(Debug)]
pub struct Plan {
    pub(crate) reads_capture: Vec<bool>,
    pub(crate) reads_param: Vec<bool>,
    /// Per node, whether it is or holds a child or a call of a rule, whose members the
    /// canonical evaluation may accept (S-F-26).
    pub(crate) reads_member: Vec<bool>,
    /// Per node, whether its subgraph contains any field-to-field join (`a.x contains b.y`).
    pub(crate) has_join: Vec<bool>,
    /// Per node, whether its subgraph contains a join beneath an internally opened binder.
    pub(crate) has_internal_join: Vec<bool>,
    /// Per node, whether a flow it can read orders input-section items.
    pub(crate) reads_timeline: Vec<bool>,
    pub(crate) readers: Vec<u32>,
    pub(crate) hoisted: Vec<bool>,
    /// Nodes whose values or boolean folds are kept independently of the witness.
    pub(crate) memo_value: Vec<bool>,
    pub(crate) memo_fold: Vec<bool>,
    /// A node that needs only its identity outside any frame and selection context.
    pub(crate) node_only_key: Vec<bool>,
    /// A policy's immutable literals, shared by its bindings.
    pub(crate) literals: Vec<Option<Box<Value>>>,
    /// Per declaration, whether it or a member it reads calls a model, which
    /// keeps it out of a budgeted group (S-B-34).
    pub(crate) calls_model: Vec<bool>,
    /// Per declaration, whether its own condition imports a member that calls no model: a
    /// signature a match budget holds (S-B-34). A rule call is not an import.
    pub(crate) has_signature: Vec<bool>,
    /// Per capture existential, the proof its reference prefilter reads (PM-28).
    pub(crate) capture_proofs: HashMap<NodeId, Arc<Proof>>,
    /// The capture existentials whose condition can hold with no value captured (S-C-33),
    /// so the evaluation runs that case after the candidates ([`may_hold_unbound`]).
    pub(crate) unbound_may_hold: BTreeSet<NodeId>,
    /// Per node, the cheapest class of the work that its value, once settled, can let an
    /// evaluation read that it could not read while the node waited ([`opens`]); `None` when
    /// there is none. A rule that calls a PII finder walks its classes again from the
    /// cheapest only after an answer that opens work cheaper than its call (S-B-10).
    pub(crate) opens: Vec<Option<Score>>,
    /// Whether a settled value can expose a new finder, including during the finder walk.
    pub(crate) opens_finder: Vec<bool>,
    /// Whether discovery can reach a finder under this node, including through prerequisites.
    finder_leaf: Vec<bool>,
    finder_floors: Vec<Option<Level>>,
    /// Indexed by node, with an entry for an index or slice that limits a split's work.
    pub(crate) bounded_splits: Vec<Option<Box<BoundedSplit>>>,
    /// Levels reachable from each rule's condition, frame and collection.
    pub(crate) rule_levels: Vec<RuleLevels>,
    pub(crate) schedule: Schedule,
    /// Fold positions in static score and source order.
    pub(crate) fold_order: Vec<Box<[usize]>>,
    /// Parts that can take precedence in a fold or at a filtered item.
    pub(crate) priority_parts: Vec<bool>,
    /// Plain quantifiers whose only effects are scalar classifier reads.
    pub(crate) incremental_fold: Vec<bool>,
    /// Whether the memoized value depends on a message selection in this binding.
    pub(crate) has_replacement: Vec<bool>,
    /// Predicates that can decide from a readable candidate role alone.
    pub(crate) role_tests: Vec<Option<RoleTest>>,
    pub(crate) estimates_speculation: bool,
    #[cfg(feature = "fakes")]
    pub(crate) costs: Costs,
}

#[derive(Debug)]
pub(crate) struct RuleLevels {
    pub(crate) levels: SmallVec<[Level; 4]>,
    /// Local is only an intermediate probe for shared model reads.
    pub(crate) optional_initial_local: bool,
    pub(crate) admission: Option<Level>,
    pub(crate) discovery: Option<Level>,
    pub(crate) finder_floor: Option<Level>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct ReachableLevels {
    mask: u32,
    needs_local_walk: bool,
    admission: Option<Level>,
    discovery: Option<Level>,
    finder_floor: Option<Level>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RoleTest(u8);

impl RoleTest {
    const OTHER: u8 = 1 << 5;

    pub(crate) fn holds(self, role: &str) -> bool {
        let bit = Role::named(role).map_or(Self::OTHER, |role| 1 << role as u8);
        self.0 & bit != 0
    }
}

fn role_tests(ir: &Ir) -> Vec<Option<RoleTest>> {
    let mut tests = Vec::<Option<RoleTest>>::with_capacity(ir.len());
    let reads_role = |id| {
        let field = ir.node(id);
        matches!(&field.op, Op::Field(name) if name == "role")
            && ir.node(field.children[0]).op == Op::Var(0)
    };
    let compare_roles = |compare, left, right| {
        let literal = if reads_role(left) {
            right
        } else if reads_role(right) {
            left
        } else {
            return None;
        };
        let Op::Text(text) = &ir.node(literal).op else {
            return None;
        };
        let bit = 1 << Role::named(text)? as u8;
        Some(RoleTest(if compare == Compare::Eq { bit } else { !bit }))
    };
    for (_, node) in ir.nodes() {
        let test = match node.op {
            Op::Compare(compare @ (Compare::Eq | Compare::Ne)) => {
                compare_roles(compare, node.children[0], node.children[1])
            }
            Op::And => node
                .children
                .iter()
                .try_fold(RoleTest(u8::MAX), |acc, child| {
                    Some(RoleTest(acc.0 & tests[child.index()]?.0))
                }),
            Op::Or => node.children.iter().try_fold(RoleTest(0), |acc, child| {
                Some(RoleTest(acc.0 | tests[child.index()]?.0))
            }),
            _ => None,
        };
        tests.push(test);
    }
    tests
}

fn node_only_keys(ir: &Ir, reads_capture: &[bool], reads_param: &[bool]) -> Vec<bool> {
    ir.nodes()
        .map(|(id, _)| {
            let at = id.index();
            ir.facts(id).free.is_empty() && !reads_capture[at] && !reads_param[at]
        })
        .collect()
}

// Scope positions are stable here: the collections and classifier arguments depend only
// on immutable values. Anything that changes the frame, opens a builder dependency in the
// evaluator, or records decisions through another reader uses the ordinary walk.
fn incremental_folds(ir: &Ir) -> Vec<bool> {
    let mut immutable = vec![false; ir.len()];
    let mut predicate = vec![false; ir.len()];
    let mut folds = vec![false; ir.len()];
    for (id, node) in ir.nodes() {
        let index = id.index();
        let pure_children = node.children.iter().all(|id| immutable[id.index()]);
        immutable[index] = pure_children
            && matches!(
                node.op,
                Op::Bool(_)
                    | Op::Int(_)
                    | Op::Float(_)
                    | Op::Text(_)
                    | Op::Null
                    | Op::Array
                    | Op::Var(_)
                    | Op::Surface(_)
                    | Op::Section(_)
                    | Op::Param(_)
                    | Op::Field(_)
                    | Op::Index(_)
                    | Op::Slice(..)
                    | Op::Arith(_)
                    | Op::Cond
                    | Op::Map
                    | Op::Filter
                    | Op::Compare(_)
                    | Op::And
                    | Op::Or
                    | Op::Not
                    | Op::Call("compiler_form:message" | "compiler_form:join")
            );
        predicate[index] = match node.op {
            Op::Model {
                operation: "compiler_form:model.classify",
                ..
            } => pure_children,
            Op::Compare(_) | Op::Not | Op::And | Op::Or => node
                .children
                .iter()
                .all(|id| immutable[id.index()] || predicate[id.index()]),
            Op::Quantifier(_) => {
                let [collection, test] = &*node.children else {
                    continue;
                };
                folds[index] = immutable[collection.index()]
                    && !matches!(ir.node(*collection).op, Op::Filter)
                    && predicate[test.index()]
                    && ir.facts(*test).effect;
                folds[index]
            }
            _ => false,
        };
    }
    folds
}

fn nodes_with_replacement(ir: &Ir, reads: &[RuleReads], sources: &[bool]) -> Vec<bool> {
    let mut has_replacement = vec![false; ir.len()];
    for (id, node) in ir.nodes() {
        has_replacement[id.index()] = sources[id.index()]
            || match node.op {
                Op::Child(member) | Op::CallRule(member) | Op::Value(member) => {
                    reads[member].has_replacement
                }
                _ => false,
            }
            || node
                .children
                .iter()
                .any(|child| has_replacement[child.index()]);
    }
    has_replacement
}

/// The split and chunk bound of a directly applied index or slice (S-E-51).
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoundedSplit {
    pub(crate) split: NodeId,
    pub(crate) read: Read,
    pub(crate) indexed: bool,
    pub(crate) class: Cost,
    pub(crate) restarts: bool,
}

impl BoundedSplit {
    fn of(ir: &Ir, schedule: &Schedule, node: &ir::Node, opens: Option<Score>) -> Option<Self> {
        let back = |n: i64| usize::try_from(n.unsigned_abs()).ok();
        let read = match node.op {
            Op::Index(index) if index < 0 => Read::Newest(back(index)?),
            Op::Index(index) => Read::Oldest(back(index)?.checked_add(1)?),
            Op::Slice(Some(from), None) if from < 0 => Read::Newest(back(from)?),
            Op::Slice(None | Some(0), Some(to)) if to > 0 => Read::Oldest(back(to)?),
            _ => return None,
        };
        let split = node.children[0];
        if !matches!(
            ir.node(split).op,
            Op::Model {
                operation: ir::SPLIT,
                ..
            }
        ) {
            return None;
        }
        let class = ir.own_cost(split);
        Some(Self {
            split,
            read,
            indexed: matches!(node.op, Op::Index(_)),
            class,
            restarts: class == Cost::Paid
                && opens.is_some_and(|opened| opened < schedule.own[split.index()].estimate),
        })
    }
}

/// Why a capture's condition is false under a candidate that no use site's text contains
/// (PM-28, S-C-34): the condition cannot hold while every use `t contains v` it names is
/// false. A use site is false for a candidate when none of its texts contains it.
#[derive(Clone, Debug)]
pub(crate) enum Proof {
    /// A use `t contains v`: the node, whose first child is the text read.
    Use(NodeId),
    /// An `or` whose every operand is false so.
    Every(Vec<Arc<Proof>>),
    /// An `any` whose body is false so for every item: its collection, which reads neither
    /// the captured value nor anything paid, and the body's proof under the item.
    Over(NodeId, Arc<Proof>),
}

/// The proof that `id`, `depth` binders inside a capture's body, is false while its uses of
/// the captured value are; `None` when no such proof is found.
fn proof(ir: &Ir, id: NodeId, depth: u32) -> Option<Arc<Proof>> {
    let mut memo = HashMap::new();
    proof_with(ir, id, depth, &mut memo)
}

fn proof_with(
    ir: &Ir,
    id: NodeId,
    depth: u32,
    memo: &mut HashMap<(NodeId, u32), Option<Arc<Proof>>>,
) -> Option<Arc<Proof>> {
    if let Some(known) = memo.get(&(id, depth)) {
        return known.clone();
    }
    let node = ir.node(id);
    let reads_value = |node: NodeId, depth: u32| ir.facts(node).free.contains(&depth);
    let result = match &node.op {
        Op::Contains => {
            let needle = ir.node(node.children[1]);
            (needle.op == Op::Var(depth) && !reads_value(node.children[0], depth))
                .then(|| Arc::new(Proof::Use(id)))
        }
        // `and` is false when one operand is.
        Op::And => node
            .children
            .iter()
            .find_map(|child| proof_with(ir, *child, depth, memo)),
        Op::Or => {
            let mut stack: Vec<NodeId> = node.children.iter().rev().copied().collect();
            let mut seen = HashSet::new();
            let mut parts: Vec<Arc<Proof>> = Vec::new();
            let mut unique: HashSet<*const Proof> = HashSet::new();
            let mut ok = true;
            while let Some(child) = stack.pop() {
                if !seen.insert(child) {
                    continue;
                }
                let child_node = ir.node(child);
                if child_node.op == Op::Or {
                    stack.extend(child_node.children.iter().rev().copied());
                    continue;
                }
                let Some(proved) = proof_with(ir, child, depth, memo) else {
                    ok = false;
                    break;
                };
                match proved.as_ref() {
                    Proof::Every(inner) => {
                        for item in inner {
                            if unique.insert(Arc::as_ptr(item)) {
                                parts.push(Arc::clone(item));
                            }
                        }
                    }
                    _ => {
                        if unique.insert(Arc::as_ptr(&proved)) {
                            parts.push(proved);
                        }
                    }
                }
            }
            if !ok {
                None
            } else if parts.len() == 1 {
                parts.into_iter().next()
            } else {
                Some(Arc::new(Proof::Every(parts)))
            }
        }
        // A flow is false when an operand holds at no event (S-C-20), and `until` when its
        // release does (S-C-23): `capture before reference` skips a candidate no reference
        // text contains.
        Op::Flow(ir::Flow::Before { .. }) => node
            .children
            .iter()
            .find_map(|child| proof_with(ir, *child, depth, memo)),
        Op::Flow(ir::Flow::Until) => proof_with(ir, node.children[1], depth, memo),
        Op::Quantifier(Every::Any) => {
            let collection = node.children[0];
            let independent = |collection: NodeId| {
                !reads_value(collection, depth) && ir.facts(collection).cost == Cost::Pure
            };
            if independent(collection) {
                proof_with(ir, node.children[1], depth + 1, memo)
                    .map(|body| Arc::new(Proof::Over(collection, body)))
            } else {
                // `any x in [y for y in c if test] where ...` is false when `test` is for every
                // item of `c`, as Quarry's quantified predicate folds the filter in.
                let filtered = ir.node(collection);
                if filtered.op != Op::Filter || !independent(filtered.children[0]) {
                    None
                } else {
                    proof_with(ir, filtered.children[1], depth + 1, memo)
                        .map(|test| Arc::new(Proof::Over(filtered.children[0], test)))
                }
            }
        }
        _ => None,
    };
    memo.insert((id, depth), result.clone());
    result
}

/// Whether `id`, `depth` binders inside a capture's condition, can be `want` while every
/// check of the captured value is false: a bind site, and a check that reads the value, such
/// as `t contains v` (S-C-33). This is Quarry's `_unbound_run_may_match`, which runs the
/// case with no value captured only when the rule can match in it, so a check that case would
/// read, such as an unreadable field, fails the rule only then. `and`, `or`, `not` and the
/// quantifiers combine their operands; any other operation that holds a check is read as
/// able to be either.
fn may_hold_unbound(
    ir: &Ir,
    reads_capture: &[bool],
    id: NodeId,
    depth: u32,
    want: bool,
    memo: &mut HashMap<(NodeId, u32, bool), bool>,
) -> bool {
    if let Some(&known) = memo.get(&(id, depth, want)) {
        return known;
    }
    let node = ir.node(id);
    let result = match &node.op {
        Op::Not => may_hold_unbound(ir, reads_capture, node.children[0], depth, !want, memo),
        // `and` is true when every operand is, and `or` when one is.
        Op::And | Op::Or if (node.op == Op::And) == want => node
            .children
            .iter()
            .all(|child| may_hold_unbound(ir, reads_capture, *child, depth, want, memo)),
        Op::And | Op::Or => node
            .children
            .iter()
            .any(|child| may_hold_unbound(ir, reads_capture, *child, depth, want, memo)),
        // An empty collection makes `any` false and `all` true; the collection, outside the
        // binder, is read as able to be empty or not.
        Op::Quantifier(every) if (*every == Every::Any) != want => true,
        Op::Quantifier(_) => {
            may_hold_unbound(ir, reads_capture, node.children[1], depth + 1, want, memo)
        }
        Op::Capture(_) => !want,
        Op::AtLeast(_) | Op::Cond | Op::Flow(_) | Op::Exists => true,
        _ if ir.facts(id).free.contains(&depth) || reads_capture[id.index()] => !want,
        _ => true,
    };
    memo.insert((id, depth, want), result);
    result
}

/// Per node, the cheapest class of the work that its value, once settled, can let an
/// evaluation read that it could not read while the node waited ([`Plan::opens`]). An
/// evaluation reads past a waiting operand of a fold or of an operation that needs every
/// operand (S-B-10), and each item of a quantifier or a comprehension past another's, so
/// settling one opens nothing there. Any other operation may leave its other operands, its
/// body or its own work unread while one waits: a conditional's branches, a collection's
/// items, a frame's body, a call's own call, a `conversation:`'s condition, and the parts of
/// a flow, a capture or a rule call. A node read at two places opens what its other place
/// decides: one with two readers, and a part of a quantifier's or a comprehension's body
/// that reads no item (`Facts::hoisted`), which every item reads. The result is
/// conservative: work is never missed, though some is counted that no value can open.
fn opens(
    policy: &Policy,
    readers: &[u32],
    finder_floors: &[Option<Level>],
    schedule: &Schedule,
) -> (Vec<Option<Score>>, Vec<bool>) {
    let ir = policy.ir();
    let nodes: Vec<(NodeId, &ir::Node)> = ir.nodes().collect();
    let literal = |id: NodeId| {
        matches!(
            ir.node(id).op,
            Op::Bool(_)
                | Op::Int(_)
                | Op::Float(_)
                | Op::Text(_)
                | Op::Null
                | Op::Alias(_)
                | Op::TextRef(_)
        )
    };
    let cheaper = |known: Option<Score>, class: Option<Score>| match (known, class) {
        (Some(known), Some(class)) => Some(known.min(class)),
        (known, class) => known.or(class),
    };
    let mut opens: Vec<Option<Score>> = nodes
        .iter()
        .map(|(id, _)| (readers[id.index()] > 1 && !literal(*id)).then_some(Score::ZERO))
        .collect();
    let mut opens_finder = vec![false; nodes.len()];
    for (id, _) in &nodes {
        for part in &ir.facts(*id).hoisted {
            opens[part.index()] = Some(Score::ZERO);
        }
    }
    for lowered in policy.lowered() {
        opens_finder[lowered.condition.index()] |= lowered
            .collect
            .is_some_and(|collect| finder_floors[collect.index()].is_some());
        if let Some(conversation) = lowered.conversation {
            opens[conversation.index()] = Some(Score::ZERO);
            opens_finder[conversation.index()] |= finder_floors[lowered.condition.index()]
                .is_some()
                || lowered
                    .collect
                    .is_some_and(|collect| finder_floors[collect.index()].is_some());
        }
    }
    // What a node leaves unread while its operand `at` waits; `read` counts its operands that
    // are not literals.
    let hides = |id: NodeId, node: &ir::Node, at: usize, read: usize| -> Option<Score> {
        let own = schedule.own[id.index()].estimate;
        let own = (own > Score::ZERO || matches!(node.op, Op::Model { .. } | Op::Transform(_)))
            .then_some(own);
        let others = read > usize::from(!literal(node.children[at]));
        if crate::eval::engine::reads_past_waiting(&node.op, at) {
            return None;
        }
        match node.op {
            Op::Model { .. } => own,
            Op::Cond if at == 0 => node.children[1..]
                .iter()
                .filter_map(|child| schedule.floors[child.index()])
                .min(),
            Op::CallRule(_) | Op::Exists | Op::Flow(_) => Some(Score::ZERO),
            _ if others => Some(Score::ZERO),
            _ => own,
        }
    };
    // A member's condition is read where the child, value or call names it, which may come
    // after it in the arena, so the pass repeats until nothing changes.
    loop {
        let mut changed = false;
        for (id, node) in nodes.iter().rev() {
            let up = opens[id.index()];
            let undo_gate = opens_finder[id.index()];
            let mut lower = |target: NodeId, class: Option<Score>, finder: bool| {
                let merged = cheaper(opens[target.index()], class);
                if merged != opens[target.index()] || (finder && !opens_finder[target.index()]) {
                    opens[target.index()] = merged;
                    opens_finder[target.index()] |= finder;
                    changed = true;
                }
            };
            if let Op::Child(member) | Op::Value(member) | Op::CallRule(member) = node.op {
                lower(policy.lowered()[member].condition, up, undo_gate);
            }
            let read = node
                .children
                .iter()
                .filter(|child| !literal(**child))
                .count();
            for (at, child) in node.children.iter().enumerate() {
                let finder = opens_gated_finder(policy, *id, node, at, finder_floors);
                lower(
                    *child,
                    cheaper(up, hides(*id, node, at, read)),
                    undo_gate || finder,
                );
            }
        }
        if !changed {
            return (opens, opens_finder);
        }
    }
}

fn opens_gated_finder(
    policy: &Policy,
    id: NodeId,
    node: &ir::Node,
    at: usize,
    finder_floors: &[Option<Level>],
) -> bool {
    if crate::eval::engine::reads_past_waiting(&node.op, at) {
        return false;
    }
    let discovers = |part: NodeId| finder_floors[part.index()].is_some();
    policy.ir().own_cost(id) == Cost::Finder
        || bodies(policy, &node.op).any(discovers)
        || (matches!(
            node.op,
            Op::Cond
                | Op::Quantifier(_)
                | Op::Filter
                | Op::Map
                | Op::Frame
                | Op::Flow(_)
                | Op::Exists
        ) && node
            .children
            .iter()
            .enumerate()
            .any(|(other, part)| other != at && discovers(*part)))
}

impl Plan {
    /// Derives the plan of `policy`.
    #[must_use]
    pub fn new(policy: &Policy) -> Plan {
        let costs = Costs::resolve(
            &Overrides::default(),
            std::iter::empty(),
            policy.transforms().values().map(AsRef::as_ref),
        );
        Self::with_costs(policy, &costs, None)
    }

    /// The resolved operation cost for integration tests.
    #[cfg(feature = "fakes")]
    #[doc(hidden)]
    #[must_use]
    pub fn operation_cost(&self, name: &str) -> f64 {
        self.costs.operation(name)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "assembles the independent facts for one immutable plan"
    )]
    pub(crate) fn with_costs(
        policy: &Policy,
        costs: &Costs,
        prices: Option<OperationPrices<'_>>,
    ) -> Plan {
        let reads = policy.rule_reads();
        let ir = policy.ir();
        let count = ir.len();
        let mut reads_capture = vec![false; count];
        let mut reads_param = vec![false; count];
        let mut reads_member = vec![false; count];
        let mut readers = vec![0u32; count];
        let mut hoisted = vec![false; count];
        // Children are interned before their parents, so one pass in id order sees every
        // child's flags before its parent's.
        for (id, node) in ir.nodes() {
            let index = id.index();
            reads_capture[index] = matches!(node.op, Op::Capture(_));
            reads_param[index] = match node.op {
                Op::Param(_) => true,
                Op::Child(member) | Op::Value(member) | Op::CallRule(member) => {
                    !policy.lowered()[member].parameters.is_empty()
                }
                _ => false,
            };
            reads_member[index] = matches!(node.op, Op::Child(_) | Op::CallRule(_));
            for child in &node.children {
                reads_capture[index] |= reads_capture[child.index()];
                reads_param[index] |= reads_param[child.index()];
                reads_member[index] |= reads_member[child.index()];
                readers[child.index()] += 1;
            }
            for part in &ir.facts(id).hoisted {
                hoisted[part.index()] = true;
            }
        }
        for lowered in policy.lowered() {
            readers[lowered.condition.index()] += 1;
        }
        let calls_model: Vec<bool> = (0..policy.declarations().len())
            .map(|index| calls_model(policy, index))
            .collect();
        let has_signature = (0..policy.declarations().len())
            .map(|index| has_signature(policy, &calls_model, index))
            .collect();
        let capture_proofs = ir
            .nodes()
            .filter(|(_, node)| node.op == Op::Exists)
            .filter_map(|(id, node)| proof(ir, node.children[0], 0).map(|proof| (id, proof)))
            .collect();
        let unbound_may_hold = ir
            .nodes()
            .filter(|(_, node)| node.op == Op::Exists)
            .filter(|(_, node)| {
                let mut memo = HashMap::new();
                may_hold_unbound(ir, &reads_capture, node.children[0], 0, true, &mut memo)
            })
            .map(|(id, _)| id)
            .collect();
        let prices = prices.unwrap_or_else(|| OperationPrices::new(policy, costs, None));
        let schedule = Schedule::new(policy, costs, prices);
        let finder_leaf = finder_leaves(policy);
        let reachable = reachable_levels(policy, &schedule);
        let finder_floors: Vec<_> = reachable.iter().map(|node| node.finder_floor).collect();
        let (opens, opens_finder) = opens(policy, &readers, &finder_floors, &schedule);
        let bounded_splits = ir
            .nodes()
            .map(|(id, node)| {
                BoundedSplit::of(ir, &schedule, node, opens[id.index()]).map(Box::new)
            })
            .collect();
        let (has_join, has_internal_join) = crate::eval::engine::join_flags(ir);
        let has_replacement = nodes_with_replacement(ir, reads, policy.replacement_sources());
        let fold_order = fold_orders(ir, &schedule);
        let (memo_value, memo_fold) = memoized_nodes(ir, &reads_capture, &readers, &hoisted);
        let estimates_speculation = schedule.predicates.iter().any(Option::is_some);
        Plan {
            node_only_key: node_only_keys(ir, &reads_capture, &reads_param),
            reads_capture,
            reads_param,
            reads_member,
            has_join,
            has_internal_join,
            reads_timeline: timeline_reads(ir, reads),
            readers,
            hoisted,
            memo_value,
            memo_fold,
            literals: literals(policy),
            calls_model,
            has_signature,
            capture_proofs,
            unbound_may_hold,
            opens,
            opens_finder,
            finder_leaf,
            finder_floors,
            bounded_splits,
            rule_levels: rule_levels(policy, &reachable),
            schedule,
            fold_order,
            priority_parts: priority_parts(ir),
            has_replacement,
            incremental_fold: incremental_folds(ir),
            role_tests: role_tests(ir),
            estimates_speculation,
            #[cfg(feature = "fakes")]
            costs: costs.clone(),
        }
    }

    pub(crate) fn finder_floor(&self, nodes: impl IntoIterator<Item = NodeId>) -> Option<Level> {
        nodes
            .into_iter()
            .filter_map(|id| self.finder_floors[id.index()])
            .min()
    }

    /// Each privacy signature (a public rule whose metadata names a `pii_entity_type`) by
    /// name, and whether it has Quarry's privacy gate (PM-5,
    /// `DSLScanner.privacy_signature_gates()`): its first check in canonical order (S-B-10) is
    /// false whenever its PII finders find nothing, so it then has no match and no call of it
    /// is sent after the finder's.
    #[must_use]
    pub fn privacy_signature_gates(&self, policy: &Policy) -> BTreeMap<String, bool> {
        self.privacy_gates(policy, false)
    }

    pub(crate) fn privacy_gates(
        &self,
        policy: &Policy,
        single_place: bool,
    ) -> BTreeMap<String, bool> {
        policy
            .declarations()
            .iter()
            .enumerate()
            .filter(|(_, declared)| is_privacy_signature(declared))
            .map(|(index, declared)| {
                (
                    declared.name.clone(),
                    gate(
                        policy,
                        &self.finder_leaf,
                        &self.fold_order,
                        index,
                        single_place,
                    ),
                )
            })
            .collect()
    }
}

fn literals(policy: &Policy) -> Vec<Option<Box<Value>>> {
    policy
        .ir()
        .nodes()
        .map(|(_, node)| {
            let value = match &node.op {
                Op::Bool(value) => Value::Bool(*value),
                Op::Int(text) => {
                    Value::Int(Int::parse(text).expect("the IR holds canonical decimal integers"))
                }
                Op::Float(bits) => Value::Float(f64::from_bits(*bits)),
                Op::Null => Value::Null,
                Op::Text(text) => Value::Text(Text::built(text.as_str())),
                Op::TextRef(name) => Value::Text(Text::built(
                    policy
                        .texts()
                        .get(name)
                        .expect("the loader resolved every text")
                        .as_str(),
                )),
                _ => return None,
            };
            if let Value::Text(text) = &value {
                // A child process can inherit this plan while another thread is scanning.
                // Finish the literal's digest before sharing the plan.
                let _ = text.text.digest();
            }
            Some(Box::new(value))
        })
        .collect()
}

fn timeline_reads(ir: &Ir, reads: &[RuleReads]) -> Vec<bool> {
    let mut reads_timeline = vec![false; ir.len()];
    for (id, node) in ir.nodes() {
        reads_timeline[id.index()] = match node.op {
            Op::Flow(_) => orders_items(ir, id),
            Op::Child(member) | Op::CallRule(member) | Op::Value(member) => reads[member].timeline,
            _ => false,
        } || node
            .children
            .iter()
            .any(|child| reads_timeline[child.index()]);
    }
    reads_timeline
}

fn min_level(a: Option<Level>, b: Option<Level>) -> Option<Level> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        _ => a.or(b),
    }
}

fn rule_levels(policy: &Policy, node_levels: &[ReachableLevels]) -> Vec<RuleLevels> {
    policy
        .lowered()
        .iter()
        .map(|lowered| {
            let levels = std::iter::once(lowered.condition)
                .chain(lowered.conversation)
                .chain(lowered.collect)
                .fold(
                    ReachableLevels {
                        mask: Level::Pure.mask(),
                        ..ReachableLevels::default()
                    },
                    |mut levels, id| {
                        levels.mask |= node_levels[id.index()].mask;
                        levels.needs_local_walk |= node_levels[id.index()].needs_local_walk;
                        levels.admission =
                            min_level(levels.admission, node_levels[id.index()].admission);
                        levels.discovery = levels.discovery.max(node_levels[id.index()].discovery);
                        levels.finder_floor =
                            min_level(levels.finder_floor, node_levels[id.index()].finder_floor);
                        levels
                    },
                );
            RuleLevels {
                levels: Level::in_mask(levels.mask).collect(),
                optional_initial_local: !levels.needs_local_walk,
                admission: levels.admission,
                discovery: levels.discovery,
                finder_floor: levels.finder_floor,
            }
        })
        .collect()
}

fn memoized_nodes(
    ir: &Ir,
    reads_capture: &[bool],
    readers: &[u32],
    hoisted: &[bool],
) -> (Vec<bool>, Vec<bool>) {
    ir.nodes()
        .map(|(id, node)| {
            let index = id.index();
            let facts = ir.facts(id);
            let shared = readers[index] > 1;
            let fold = (hoisted[index] || shared)
                && matches!(
                    node.op,
                    Op::And | Op::Or | Op::AtLeast(_) | Op::Not | Op::Quantifier(_) | Op::Cond
                );
            let value = match node.op {
                Op::Model { .. } | Op::Transform(_) | Op::Call(_) if facts.effect => true,
                // Literals and bare reads cost less than a lookup. Children have their own memo.
                Op::Bool(_)
                | Op::Int(_)
                | Op::Float(_)
                | Op::Text(_)
                | Op::Null
                | Op::Var(_)
                | Op::Surface(_)
                | Op::Section(_)
                | Op::TextRef(_)
                | Op::Child(_)
                | Op::Param(_) => false,
                _ => {
                    facts.free.is_empty()
                        && !reads_capture[index]
                        && (facts.cost > Cost::Pure
                            || shared
                            || matches!(node.ty, Ty::Text)
                            || matches!(&node.ty, Ty::List(item) if matches!(**item, Ty::Message(_) | Ty::ToolResponse)))
                }
            };
            (value, fold)
        })
        .unzip()
}

fn fold_orders(ir: &Ir, schedule: &Schedule) -> Vec<Box<[usize]>> {
    ir.nodes()
        .map(|(_, node)| {
            if !matches!(node.op, Op::And | Op::Or | Op::AtLeast(_)) {
                return Box::default();
            }
            let mut positions: Vec<_> = (0..node.children.len()).collect();
            positions.sort_unstable_by_key(|&at| {
                let child = node.children[at];
                let score = schedule.score(&node.op, child);
                (score, at)
            });
            positions.into_boxed_slice()
        })
        .collect()
}

fn priority_parts(ir: &Ir) -> Vec<bool> {
    let mut parts = vec![false; ir.len()];
    for (_, node) in ir.nodes() {
        match node.op {
            Op::And | Op::Or | Op::AtLeast(_) => {
                for child in &node.children {
                    parts[child.index()] = true;
                }
            }
            Op::Quantifier(_) => {
                // Only a filtered quantifier compares a membership read with its test.
                // A plain quantifier or a comprehension has no such order to overlay.
                let collection = ir.node(node.children[0]);
                if collection.op == Op::Filter {
                    parts[collection.children[1].index()] = true;
                    parts[node.children[1].index()] = true;
                }
            }
            _ => {}
        }
    }
    parts
}

fn reachable_levels(policy: &Policy, schedule: &Schedule) -> Vec<ReachableLevels> {
    let ir = policy.ir();
    let mut levels = vec![ReachableLevels::default(); ir.len()];
    // Child nodes precede their parents. Declaration bodies may be in either order.
    loop {
        let mut changed = false;
        for (id, node) in ir.nodes() {
            let at = id.index();
            let own_kind = ir.own_cost(id);
            let cost = ir.facts(id).cost;
            let own = schedule.own[at].level;
            let mask = own.mask();
            let remote = match &node.op {
                Op::Model {
                    operation: ir::TRIM,
                    ..
                } => true,
                Op::Model { alias, .. } => policy.tokens().get(alias).is_some_and(|tokens| {
                    tokens.counts_by_call() && !tokens.input_limits.is_empty()
                }),
                _ => false,
            };
            let flow = matches!(node.op, Op::Flow(_));
            let transform = matches!(node.op, Op::Transform(_));
            let mut reachable = ReachableLevels {
                mask,
                needs_local_walk: own == Level::Local
                    || own_kind == Cost::Finder
                    || transform
                    || flow,
                admission: (own_kind >= Cost::Finder).then_some(own),
                discovery: (own_kind == Cost::Finder).then_some(own),
                finder_floor: (own_kind == Cost::Finder).then_some(own),
            };
            if remote {
                let token_level = schedule.remote_tokens.level;
                reachable.mask |= token_level.mask();
                reachable.admission = min_level(reachable.admission, Some(token_level));
            }
            // Shared model reads may suspend on Local work. A paid flow also probes
            // its events there, even without a Local operation in its expression.
            if own_kind >= Cost::Finder || transform || (flow && cost >= Cost::Finder) {
                reachable.mask |= Level::Local.mask();
            }
            for child in node
                .children
                .iter()
                .copied()
                .chain(bodies(policy, &node.op))
            {
                reachable.mask |= levels[child.index()].mask;
                reachable.needs_local_walk |= levels[child.index()].needs_local_walk;
                reachable.admission =
                    min_level(reachable.admission, levels[child.index()].admission);
                reachable.discovery = reachable.discovery.max(levels[child.index()].discovery);
                reachable.finder_floor =
                    min_level(reachable.finder_floor, levels[child.index()].finder_floor);
            }
            changed |= levels[at] != reachable;
            levels[at] = reachable;
        }
        if !changed {
            return levels;
        }
    }
}

/// The metadata key that makes a rule a privacy signature.
const PII_ENTITY_TYPE: &str = "pii_entity_type";

fn is_privacy_signature(declared: &crate::load::Declared) -> bool {
    declared.is_public_rule()
        && declared
            .metadata
            .iter()
            .any(|(key, value)| key == PII_ENTITY_TYPE && !value.is_empty())
}

/// Whether privacy signature `index` has Quarry's privacy gate (PM-5,
/// `DSLScanner._privacy_gate`), which [`Plan::privacy_signature_gates`] reports: it imports
/// no rule, calls and captures nothing, splits nothing, orders no events and quantifies over
/// no tools, the values it reads included, and its condition is a gate check or an `and` of
/// finder or paid operands whose first operand that holds a finder leaf is one. Every finder
/// leaf is read before unrelated paid calls, in discovery order (S-B-10), so the gate
/// check then holds the rule's first finder leaf in canonical order, whatever the class of
/// the operands around it, including when its finder needs a paid argument. An earlier
/// competing finder can make the gate unprovable. A gate check is false whenever each of its finders finds
/// nothing: `len(S)` compared with a number that a count of 0 fails, or
/// `any s in S where ...`, with `S` the spans of one finder alias that gates, read with no
/// threshold, through `outermost()` and filters that call no model.
fn gate(
    policy: &Policy,
    finder_leaf: &[bool],
    fold_order: &[Box<[usize]>],
    index: usize,
    single_place: bool,
) -> bool {
    let declared = &policy.declarations()[index];
    if declared
        .groups
        .iter()
        .any(|group| !matches!(group.kind, crate::load::GroupKind::Value(_)))
    {
        return false;
    }
    let ir = policy.ir();
    let root = policy.lowered()[index].condition;
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = ir.node(id);
        let walks = match &node.op {
            Op::Child(_)
            | Op::CallRule(_)
            | Op::Exists
            | Op::Capture(_)
            | Op::Flow(_)
            | Op::Frame => true,
            // A quantifier over the tools, which Quarry decides once at the scan's
            // start (its `tool_quantifiers`).
            Op::Quantifier(_) => reads_tools(ir, node.children[0]),
            Op::Model { operation, .. } => !matches!(
                *operation,
                "compiler_form:model.score"
                    | "compiler_form:model.classify"
                    | "compiler_form:model.complete"
                    | "compiler_form:model.spans"
                    | "compiler_form:model.input_tokens"
                    | ir::TOKEN_WINDOWS
                    | "compiler_form:model.char_windows"
            ),
            _ => false,
        };
        if walks {
            return false;
        }
        stack.extend(node.children.iter().copied());
        stack.extend(bodies(policy, &node.op));
    }
    if gate_check(policy, root) {
        return true;
    }
    let node = ir.node(root);
    if node.op != Op::And
        || node
            .children
            .iter()
            .any(|child| ir.facts(*child).cost < Cost::Finder)
    {
        return false;
    }
    let mut finders = fold_order[root.index()]
        .iter()
        .map(|&position| node.children[position])
        .filter(|child| finder_leaf[child.index()]);
    finders
        .next()
        .is_some_and(|first| gate_check(policy, first))
        && (single_place || finders.next().is_none())
}

/// Propagates finder discovery through prerequisites, value expressions and called
/// frames. A paid argument, conditional test or collection can be evaluated as part
/// of finder discovery while retaining its canonical kind.
fn finder_leaves(policy: &Policy) -> Vec<bool> {
    let ir = policy.ir();
    let mut known = vec![false; ir.len()];
    loop {
        let mut changed = false;
        for (id, node) in ir.nodes() {
            if !known[id.index()] && holds_finder_leaf(policy, id, node, &known) {
                known[id.index()] = true;
                changed = true;
            }
        }
        if !changed {
            return known;
        }
    }
}

fn holds_finder_leaf(policy: &Policy, id: NodeId, node: &ir::Node, known: &[bool]) -> bool {
    let ir = policy.ir();
    // A finder inside a flow is selected at its committed temporal frontier.
    // An enclosing gate does not make that finder reachable by itself.
    !matches!(node.op, Op::Flow(_))
        && (ir.own_cost(id) == Cost::Finder
            || node
                .children
                .iter()
                .copied()
                .chain(bodies(policy, &node.op))
                .any(|part| known[part.index()]))
}

/// Whether the collection `id` reads the `tools` surface.
fn reads_tools(ir: &Ir, id: NodeId) -> bool {
    let mut stack = vec![id];
    let mut seen = HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = ir.node(id);
        if node.op == Op::Surface(Surface::Tools) {
            return true;
        }
        stack.extend(node.children.iter().copied());
    }
    false
}

/// Whether `id` is false whenever the finders it reads find nothing ([`gate`]).
fn gate_check(policy: &Policy, id: NodeId) -> bool {
    let ir = policy.ir();
    let node = ir.node(id);
    let number = |id: NodeId| match &ir.node(id).op {
        Op::Int(text) => text.parse::<f64>().ok(),
        Op::Float(bits) => Some(f64::from_bits(*bits)),
        _ => None,
    };
    let count = |id: NodeId| {
        let node = ir.node(id);
        (node.op == Op::Call("compiler_form:len")).then(|| node.children[0])
    };
    match &node.op {
        Op::Quantifier(Every::Any) => gated_spans(policy, node.children[0]),
        Op::Compare(compare) => {
            let (left, right) = (node.children[0], node.children[1]);
            let holds_at_zero = |a: f64, b: f64| {
                use std::cmp::Ordering::Equal;
                use std::cmp::Ordering::Greater;
                use std::cmp::Ordering::Less;
                let order = a.partial_cmp(&b);
                match compare {
                    ir::Compare::Eq => order == Some(Equal),
                    ir::Compare::Ne => order != Some(Equal),
                    ir::Compare::Gt => order == Some(Greater),
                    ir::Compare::Lt => order == Some(Less),
                    ir::Compare::Ge => matches!(order, Some(Greater | Equal)),
                    ir::Compare::Le => matches!(order, Some(Less | Equal)),
                }
            };
            match (count(left), number(right), number(left), count(right)) {
                (Some(spans), Some(n), _, _) => {
                    !holds_at_zero(0.0, n) && gated_spans(policy, spans)
                }
                (_, _, Some(n), Some(spans)) => {
                    !holds_at_zero(n, 0.0) && gated_spans(policy, spans)
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// Whether the list of spans `id` is empty whenever one finder alias that gates finds
/// nothing ([`gate`]).
fn gated_spans(policy: &Policy, mut id: NodeId) -> bool {
    let ir = policy.ir();
    loop {
        let node = ir.node(id);
        match &node.op {
            Op::Call("compiler_form:outermost") => id = node.children[0],
            Op::Filter if ir.facts(node.children[1]).cost < Cost::Finder => id = node.children[0],
            Op::Model { alias, operation } if *operation == "compiler_form:model.spans" => {
                let mut arguments = node
                    .children
                    .iter()
                    .filter(|child| !matches!(ir.node(**child).op, Op::Alias(_)));
                let read = arguments.next().is_some();
                let threshold = arguments
                    .next()
                    .is_some_and(|child| ir.node(*child).op != Op::Null);
                return read
                    && !threshold
                    && policy
                        .finders()
                        .get(alias)
                        .is_some_and(|finder| finder.gates);
            }
            _ => return false,
        }
    }
}

/// The body a node that reads a declaration evaluates in its place: a value's, a child's or
/// a called rule's condition, and a child's or a called rule's `conversation:` (S-F-23).
fn bodies(policy: &Policy, op: &Op) -> impl Iterator<Item = NodeId> {
    let member = match op {
        Op::Value(member) | Op::Child(member) | Op::CallRule(member) => Some(*member),
        _ => None,
    };
    member.into_iter().flat_map(|member| {
        let lowered = &policy.lowered()[member];
        std::iter::once(lowered.condition).chain(lowered.conversation)
    })
}

/// Whether declaration `index`'s condition imports a member that calls no model (S-B-34).
fn has_signature(policy: &Policy, calls_model: &[bool], index: usize) -> bool {
    let ir = policy.ir();
    let mut seen = BTreeSet::new();
    let mut stack = vec![policy.lowered()[index].condition];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = ir.node(id);
        if let Op::Child(member) = node.op
            && !calls_model[member]
        {
            return true;
        }
        stack.extend(node.children.iter().copied());
    }
    false
}

/// Whether declaration `index`, or a member or value it reads, calls a model.
fn calls_model(policy: &Policy, index: usize) -> bool {
    let ir = policy.ir();
    let mut seen = BTreeSet::new();
    let mut stack = vec![policy.lowered()[index].condition];
    stack.extend(policy.lowered()[index].conversation);
    stack.extend(policy.lowered()[index].collect);
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = ir.node(id);
        match &node.op {
            Op::Model { .. } => return true,
            Op::Child(member) | Op::Value(member) | Op::CallRule(member) => {
                stack.push(policy.lowered()[*member].condition);
                stack.extend(policy.lowered()[*member].conversation);
            }
            _ => {}
        }
        stack.extend(node.children.iter().copied());
    }
    false
}
