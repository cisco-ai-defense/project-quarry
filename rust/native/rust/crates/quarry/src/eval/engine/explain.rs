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

//! The explanation pass (S-G-36 to S-G-41): each atom of a rule read at each candidate of the
//! surface it ranges over, from the binding's record first and computed only when the verdict
//! did not need it.
//!
//! An atom is a boolean part of the condition that is not an `and`, `or`, `not`, `N of`,
//! conditional, event-order operator or capture, nor the outermost quantifier over a
//! collection: the outermost quantifier is the atom's surface, and its candidates are that
//! collection's items. A quantifier inside another is one atom of the outer one.

use crate::foundation::failure_type::FailureType;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexSet;
use serde_json::Value as J;
use sha2::{Digest, Sha256};
use smallvec::SmallVec;

use super::{FrameKey, K, MemoKey, Run, contains, is_messages, is_refused, items};
use crate::eval::evidence::{
    AtomEvidence, ChunkRecord, ChunkSummary, Evidence, MAX_ATOMS, MAX_EXCERPTS, MAX_MODEL_RESULTS,
    MAX_POSITIONS, MAX_SPAN_FIELD, MAX_SPANS, ModelEvidence, Refused, Trace, TraceRead, TraceTool,
    atom_id,
};
use crate::eval::plan::Plan;
use crate::foundation::digests::sha256_hex;
use crate::foundation::fault::Fault;
use crate::foundation::ir::AtLeast;
use crate::foundation::ir::Compare;
use crate::foundation::ir::Cost;
use crate::foundation::ir::Every;
use crate::foundation::ir::Flow;
use crate::foundation::ir::Ir;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::PatternRead;
use crate::foundation::ir::Surface;
use crate::foundation::ir::Ty;
use crate::foundation::quoting::py_repr_str;
use crate::foundation::scheduling::Level;
use crate::load::Policy;
use crate::load::decision::{Check, ChunkCheck, chunk_check, counted_windows};
use crate::load::render::{
    MAX_DESCRIBED_PATTERNS, bounded_excerpt_checked, compare_text, contains_any,
    described_patterns_checked, described_patterns_with_total_checked, render,
    render_value_checked, string_parts,
};
use crate::pattern::redact::excerpt;
use crate::pattern::{interrupt, literal};
use crate::services::value::Text;
use crate::services::value::Value;

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RecoveryPanic {
    Atom,
    Series,
}

/// One atom of a rule: its node, the quantifier whose items are its candidates, the nodes
/// above it, and its authored order.
#[derive(Clone, Debug)]
pub(crate) struct Site {
    atom: NodeId,
    /// The collection the candidates are read from, and the binders outside it (one per
    /// capture around it), or `None` for an atom read once.
    scope: Option<NodeId>,
    outer: usize,
    /// The binders outside the scope when it opened: a capture above every scope is the
    /// first binder.
    outer_at_scope: usize,
    /// The nodes above it, outermost first.
    ancestors: Vec<NodeId>,
    /// Whether an odd number of `not` lie above it, so that the rule's match rests on its
    /// being false (S-G-74's proof).
    negated: bool,
}

/// A rule's atoms and the authored condition nodes each node was lowered from: what its
/// explanations and traces read, which depends only on the loaded policy, so it is built once
/// per loaded policy and rule (PM-115).
#[derive(Debug)]
struct ToolSites {
    sites: Vec<Site>,
    counts: HashMap<(NodeId, bool), usize>,
    dedup: bool,
}

#[derive(Debug)]
/// Precomputed explanation shape for a compiled rule.
pub struct Shape {
    sites: Vec<Site>,
    sources: BTreeMap<NodeId, Vec<usize>>,
    tool_quantifiers: Vec<(NodeId, ToolSites)>,
    pub(super) join_element: Option<NodeId>,
}

impl Shape {
    /// The atoms of declaration `rule` of `policy`, in authored order (module docs), each met
    /// once, and its `source_nodes` numbering (S-G-42).
    #[must_use]
    pub fn of(policy: &Policy, rule: usize) -> Shape {
        let (has_join, has_internal_join) = join_flags(policy.ir());
        Shape::build(policy, rule, &has_join, &has_internal_join)
    }

    pub(crate) fn of_with_plan(policy: &Policy, plan: &Plan, rule: usize) -> Shape {
        Shape::build(policy, rule, &plan.has_join, &plan.has_internal_join)
    }

    fn build(policy: &Policy, rule: usize, has_join: &[bool], has_internal_join: &[bool]) -> Shape {
        let root = policy.lowered()[rule].condition;
        let sources = &policy.lowered()[rule].authored.source_nodes;
        let walk = Walk { policy, sources };
        let mut sites = collect_sites(&walk, root, true);
        let mut seen = HashSet::new();
        sites.retain(|site: &Site| seen.insert((site.atom, site.scope)));
        let mut seen = HashSet::new();
        let mut stack = vec![root];
        let mut tool_quantifiers = Vec::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if tool_quantifier(policy, id) {
                let mut tool_sites = collect_tool_sites(&walk, id);
                tool_sites.sites.retain(|site| {
                    site.ancestors
                        .iter()
                        .rev()
                        .find(|&&owner| tool_quantifier(policy, owner))
                        == Some(&id)
                });
                tool_quantifiers.push((id, tool_sites));
            }
            stack.extend(policy.ir().node(id).children.iter().rev().copied());
        }
        Shape {
            sites,
            sources: sources.clone(),
            tool_quantifiers,
            join_element: join_element_with_flags(policy.ir(), has_join, has_internal_join, root),
        }
    }

    /// Each atom of the rule, in authored order, as its explanations and trace name it (an
    /// atom read under several scopes once per scope), with the authored condition nodes it
    /// was lowered from; `policy` is the policy the shape was found in.
    #[must_use]
    pub fn atoms(&self, policy: &Policy) -> Vec<(String, Vec<usize>)> {
        self.sites
            .iter()
            .map(|site| (describe(policy, site, true), self.source_nodes(site)))
            .collect()
    }

    /// The trace's IDs of each atom, with the authored condition nodes it was lowered from.
    #[must_use]
    pub fn atom_ids(&self, policy: &Policy) -> Vec<(String, Vec<usize>)> {
        self.sites
            .iter()
            .filter(|site| !tool_quantifier(policy, site.atom))
            .map(|site| (site_id(policy, site), self.source_nodes(site)))
            .chain(self.tool_quantifiers.iter().flat_map(|(id, body)| {
                std::iter::once((
                    tool_atom_id(policy, *id),
                    self.sources.get(id).cloned().unwrap_or_default(),
                ))
                .chain(
                    body.sites
                        .iter()
                        .map(|site| (site_id(policy, site), self.source_nodes(site))),
                )
            }))
            .collect()
    }

    /// State atoms for the quantifiers the verdict journals explicitly.
    #[must_use]
    pub fn tool_atom_ids(&self, policy: &Policy) -> HashSet<String> {
        self.tool_quantifiers
            .iter()
            .map(|(node, _)| tool_atom_id(policy, *node))
            .collect()
    }

    /// Last resort when even reading the settled record panics.
    pub(super) fn unexplained(&self, run: &mut Run<'_>, checks: &[Check], why: &str) -> Evidence {
        let ids = check_ids(checks);
        let root = (run.frame, run.timeline_view, run.declaration);
        let atoms = self
            .sites
            .iter()
            .enumerate()
            .map(|(order, site)| {
                (run.frame, run.timeline_view, run.declaration) = root;
                run.committed_atom(self, site, order, &ids, why)
            })
            .collect();
        reported_atoms(atoms)
    }

    /// The authored condition nodes an atom was lowered from: those of the atom's own node,
    /// else of the nearest node above it that one lowered to.
    fn source_nodes(&self, site: &Site) -> Vec<usize> {
        std::iter::once(site.atom)
            .chain(site.ancestors.iter().rev().copied())
            .find_map(|id| self.sources.get(&id))
            .cloned()
            .unwrap_or_default()
    }
}

fn tool_quantifier(policy: &Policy, id: NodeId) -> bool {
    let node = policy.ir().node(id);
    matches!(node.op, Op::Quantifier(_))
        && policy.ir().node(node.children[0]).ty.item() == Some(&Ty::ToolDefinition)
}

fn tool_atom_id(policy: &Policy, id: NodeId) -> String {
    let (rendered, truncated) = render_value_checked(policy, id, &[], false);
    if truncated {
        let digest = dag_digest(policy, id, &[]);
        atom_id(&format!("{rendered}\0dag:{}", hex_digest(&digest)))
    } else {
        atom_id(&rendered)
    }
}

#[derive(Default)]
pub(super) struct ToolJournal {
    indices: HashMap<FrameKey, usize>,
    pub(super) folds: Vec<ToolFold>,
    active_fold: Option<usize>,
    pub(super) active_item: Option<(usize, usize)>,
}

#[derive(Clone, Copy)]
pub(super) struct ReadingTool(Option<(usize, usize)>);

pub(super) struct ToolFold {
    node: NodeId,
    outcome: Option<bool>,
    witness: bool,
    pub(super) tools: BTreeMap<usize, ToolRead>,
}

#[derive(Default)]
pub(super) struct ToolRead {
    ordinal: usize,
    member: Option<bool>,
    body: Option<bool>,
    outcome: Option<bool>,
    pub(super) reads: HashMap<NodeId, bool>,
    pub(super) fold_evals: HashMap<NodeId, Vec<usize>>,
    pub(super) fold_paths: HashMap<NodeId, Vec<usize>>,
    pub(super) replayed_unknown: HashSet<NodeId>,
}

pub(super) fn known_bool(value: Option<&K>) -> Option<bool> {
    match value {
        Some(K::T) => Some(true),
        Some(K::F) => Some(false),
        _ => None,
    }
}

#[derive(Clone)]
pub(super) enum JoinCapture {
    One(Text),
    Several,
    Element(String),
}

impl JoinCapture {
    pub(super) fn text(self) -> Option<Arc<str>> {
        match self {
            Self::One(text) => Some(Arc::clone(text.text.as_arc())),
            Self::Several => None,
            Self::Element(path) => Some(Arc::from(path)),
        }
    }

    pub(super) fn merge(target: &mut Option<Self>, effect: Option<Self>) {
        let Some(effect) = effect else {
            return;
        };
        *target = match (target.take(), effect) {
            (_, Self::Element(path)) | (Some(Self::Element(path)), _) => Some(Self::Element(path)),
            (None, other) => Some(other),
            (Some(Self::One(known)), Self::One(text))
                if known.place == text.place && known.text == text.text =>
            {
                Some(Self::One(known))
            }
            (Some(Self::Several), _) | (_, Self::Several) | (Some(Self::One(_)), Self::One(_)) => {
                Some(Self::Several)
            }
        };
    }
}

/// The projection and de Bruijn depth of a bound field.
fn join_field(ir: &Ir, mut id: NodeId) -> Option<(usize, Vec<&Op>)> {
    if !matches!(ir.node(id).op, Op::Field(_)) {
        return None;
    }
    let mut projection = Vec::new();
    loop {
        let node = ir.node(id);
        match node.op {
            Op::Field(_) | Op::Index(_) => projection.push(&node.op),
            Op::Var(depth) => return Some((depth as usize, projection)),
            _ => return None,
        }
        id = node.children[0];
    }
}

#[derive(Default)]
struct JoinReads<'a> {
    first: Option<(NodeId, Vec<&'a Op>)>,
    needs_element: bool,
    candidates: Vec<(usize, NodeId)>,
}

#[derive(Clone)]
struct JoinReferences<'a> {
    first: (NodeId, Vec<&'a Op>),
    several: bool,
}

#[derive(Clone, Eq, Hash, PartialEq)]
struct JoinKey {
    id: NodeId,
    positive: bool,
    free_binders: Box<[(usize, NodeId, bool)]>,
    internal_depth: Option<usize>,
}

struct JoinWalk<'a> {
    reads: JoinReads<'a>,
    has_join: &'a [bool],
    has_internal_join: &'a [bool],
    memo: HashMap<JoinKey, Option<JoinReferences<'a>>>,
}

fn is_join_contains(ir: &Ir, id: NodeId) -> bool {
    let node = ir.node(id);
    matches!(node.op, Op::Contains)
        && matches!(
            (join_field(ir, node.children[0]), join_field(ir, node.children[1])),
            (Some((a, _)), Some((b, _))) if a != b
        )
}

pub(crate) fn join_flags(ir: &Ir) -> (Vec<bool>, Vec<bool>) {
    let count = ir.len();
    let mut has_join = vec![false; count];
    let mut has_internal_join = vec![false; count];
    for (id, node) in ir.nodes() {
        let index = id.index();
        let mut join = is_join_contains(ir, id);
        let mut internal = false;
        let binds_from = node.op.binds_from();
        for (at, &child) in node.children.iter().enumerate() {
            let child_join = has_join[child.index()];
            join |= child_join;
            internal |= has_internal_join[child.index()];
            if binds_from.is_some_and(|from| at >= from) && child_join {
                internal = true;
            }
        }
        has_join[index] = join;
        has_internal_join[index] = internal;
    }
    (has_join, has_internal_join)
}

fn join_key(
    ir: &Ir,
    id: NodeId,
    positive: bool,
    binders: &[(NodeId, bool)],
    has_internal_join: bool,
) -> JoinKey {
    let free_binders: Box<[(usize, NodeId, bool)]> = ir
        .facts(id)
        .free
        .iter()
        .filter_map(|&depth| {
            let at = binders.len().checked_sub(depth as usize + 1)?;
            let (binder, candidate) = binders[at];
            Some((at, binder, candidate))
        })
        .collect();
    JoinKey {
        id,
        positive,
        free_binders,
        internal_depth: has_internal_join.then_some(binders.len()),
    }
}

fn join_references<'a>(
    ir: &'a Ir,
    id: NodeId,
    positive: bool,
    binders: &mut Vec<(NodeId, bool)>,
    walk: &mut JoinWalk<'a>,
) -> Option<JoinReferences<'a>> {
    if !walk.has_join[id.index()] {
        return None;
    }
    let key = join_key(
        ir,
        id,
        positive,
        binders,
        walk.has_internal_join[id.index()],
    );
    if let Some(cached) = walk.memo.get(&key) {
        return cached.clone();
    }
    let node = ir.node(id);
    if matches!(node.op, Op::Contains)
        && let (Some((a, _)), Some((b, field))) = (
            join_field(ir, node.children[0]),
            join_field(ir, node.children[1]),
        )
        && a != b
        && let (Some(left), Some(right)) = (
            binders.len().checked_sub(a + 1),
            binders.len().checked_sub(b + 1),
        )
    {
        let right_binder = ir.node(binders[right].0);
        let mut collection = right_binder.children[0];
        if matches!(right_binder.op, Op::Quantifier(_))
            && matches!(ir.node(collection).op, Op::Filter)
        {
            collection = ir.node(collection).children[0];
        }
        let domain = (collection, field.clone());
        walk.reads.needs_element |= !positive;
        if let Some(first) = &walk.reads.first {
            walk.reads.needs_element |= *first != domain;
            walk.reads.candidates.retain(|candidate| {
                [left, right]
                    .into_iter()
                    .any(|at| binders[at].1 && *candidate == (at, binders[at].0))
            });
        } else {
            walk.reads.first = Some(domain);
            walk.reads
                .candidates
                .extend([left, right].into_iter().filter_map(|at| {
                    let (binder, candidate) = binders[at];
                    candidate.then_some((at, binder))
                }));
        }
        let result = Some(JoinReferences {
            first: (binders[right].0, field),
            several: false,
        });
        walk.memo.insert(key, result.clone());
        return result;
    }
    let branch_positive =
        positive && matches!(node.op, Op::And | Op::Or | Op::Quantifier(Every::Any));
    // The filter and body of an existential test the same item, just as in `witness`.
    let filtered = if matches!(node.op, Op::Quantifier(Every::Any)) {
        let collection = ir.node(node.children[0]);
        matches!(collection.op, Op::Filter).then(|| {
            [
                collection.children[0],
                collection.children[1],
                node.children[1],
            ]
        })
    } else {
        None
    };
    let children = filtered
        .as_ref()
        .map_or(node.children.as_ref(), |ids| &ids[..]);
    let mut found: Option<JoinReferences<'a>> = None;
    for (at, &child) in children.iter().enumerate() {
        let opens = node.op.binds_from().is_some_and(|from| at >= from);
        if opens {
            binders.push((
                id,
                positive && matches!(node.op, Op::Quantifier(Every::Any)),
            ));
        }
        if let Some(next) = join_references(ir, child, branch_positive, binders, walk) {
            if let Some(previous) = &mut found {
                previous.several |= next.several || previous.first != next.first;
                let conjunctive = matches!(node.op, Op::And) || (filtered.is_some() && at == 2);
                walk.reads.needs_element |= conjunctive && previous.several;
            } else {
                found = Some(next);
            }
        }
        if opens {
            binders.pop();
        }
    }
    walk.memo.insert(key, found.clone());
    found
}

/// The outermost existential that can represent every authored join when their references
/// cannot be represented by one field. This is a property of the rule, even when a verdict
/// short-circuits one of the joins.
pub(super) fn join_element_with_plan(ir: &Ir, plan: &Plan, root: NodeId) -> Option<NodeId> {
    join_element_with_flags(ir, &plan.has_join, &plan.has_internal_join, root)
}

fn join_element_with_flags(
    ir: &Ir,
    has_join: &[bool],
    has_internal_join: &[bool],
    root: NodeId,
) -> Option<NodeId> {
    if !has_join[root.index()] {
        return None;
    }
    let mut walk = JoinWalk {
        reads: JoinReads::default(),
        has_join,
        has_internal_join,
        memo: HashMap::new(),
    };
    let _ = join_references(ir, root, true, &mut Vec::new(), &mut walk);
    if walk.reads.needs_element {
        walk.reads
            .candidates
            .into_iter()
            .min()
            .map(|(_, binder)| binder)
    } else {
        None
    }
}

/// The walk that finds a rule's atoms: the loaded policy and the authored condition nodes
/// each IR node was lowered from.
struct Walk<'p> {
    policy: &'p Policy,
    sources: &'p BTreeMap<NodeId, Vec<usize>>,
}

impl Walk<'_> {
    /// Whether the `or` `id` is one `contains_any [...]` as written: each of its `contains`
    /// tests lowers from the authored nodes the `or` lowers from, where an authored `or` of
    /// `contains` tests lowers each test from its own node, and is one atom per operand as
    /// Quarry reads it (C-170).
    fn written_contains_any(&self, id: NodeId) -> bool {
        if contains_any(self.policy, id).is_none() {
            return false;
        }
        let own = self.sources.get(&id);
        self.policy.ir().node(id).children.iter().all(|child| {
            self.sources
                .get(child)
                .is_none_or(|sources| Some(sources) == own)
        })
    }
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct SiteKey {
    id: NodeId,
    scope: Option<NodeId>,
    outer: usize,
    outer_at_scope: usize,
    owner: Option<NodeId>,
    negated: bool,
}

const TOOL_SITE_EXPANSION_LIMIT: usize = 4_096;

struct SiteCollector<'a> {
    walk: &'a Walk<'a>,
    ancestors: Vec<NodeId>,
    seen: Option<HashSet<SiteKey>>,
    sites: Vec<Site>,
}

impl SiteCollector<'_> {
    fn visit(
        &mut self,
        id: NodeId,
        scope: Option<NodeId>,
        outer: usize,
        outer_at_scope: usize,
        owner: Option<NodeId>,
        negated: bool,
    ) {
        let key = SiteKey {
            id,
            scope,
            outer,
            outer_at_scope,
            owner,
            negated,
        };
        if let Some(seen) = &mut self.seen
            && !seen.insert(key)
        {
            return;
        }
        let policy = self.walk.policy;
        let node = policy.ir().node(id);
        let fold = match &node.op {
            // `contains_any [...]` lowers to an `or` of `contains` tests of one text, and is one
            // question, as Quarry's explanations ask it.
            Op::Or => !self.walk.written_contains_any(id),
            Op::And | Op::AtLeast(_) | Op::Not | Op::Flow(_) => true,
            Op::Cond => node.ty == Ty::Bool,
            _ => false,
        };
        let next_owner = if tool_quantifier(policy, id) {
            Some(id)
        } else {
            owner
        };
        if fold {
            self.visit_fold(key, next_owner);
        } else if matches!(node.op, Op::Exists) {
            let at_scope = if scope.is_none() {
                outer + 1
            } else {
                outer_at_scope
            };
            self.ancestors.push(id);
            self.visit(
                node.children[0],
                scope,
                outer + 1,
                at_scope,
                next_owner,
                negated,
            );
            self.ancestors.pop();
        } else if matches!(node.op, Op::Quantifier(_))
            && (scope.is_none()
                // Under a capture, this check's candidates depend only on the deciding capture,
                // so the enclosing event's binder can be left empty.
                || (self
                    .ancestors
                    .first()
                    .is_some_and(|first| matches!(policy.ir().node(*first).op, Op::Exists))
                    && policy.ir().facts(id).free.as_ref()
                        == [u32::try_from(outer).expect("binders fit u32")]))
        {
            self.visit_quantifier(key, next_owner);
        } else {
            self.sites.push(Site {
                atom: id,
                scope,
                outer,
                outer_at_scope: if scope.is_none() {
                    outer
                } else {
                    outer_at_scope
                },
                ancestors: self.ancestors.clone(),
                negated,
            });
        }
    }

    fn visit_fold(&mut self, key: SiteKey, next_owner: Option<NodeId>) {
        let policy = self.walk.policy;
        let node = policy.ir().node(key.id);
        let next_negated = key.negated ^ matches!(node.op, Op::Not);
        self.ancestors.push(key.id);
        let mut children = node
            .children
            .iter()
            .copied()
            .filter(|child| policy.ir().node(*child).ty == Ty::Bool);
        if matches!(
            node.op,
            Op::Flow(Flow::Before {
                written_after: true,
                ..
            })
        ) {
            for child in children.rev() {
                self.visit(
                    child,
                    key.scope,
                    key.outer,
                    key.outer_at_scope,
                    next_owner,
                    next_negated,
                );
            }
        } else {
            for child in &mut children {
                self.visit(
                    child,
                    key.scope,
                    key.outer,
                    key.outer_at_scope,
                    next_owner,
                    next_negated,
                );
            }
        }
        self.ancestors.pop();
    }

    fn visit_quantifier(&mut self, key: SiteKey, next_owner: Option<NodeId>) {
        let policy = self.walk.policy;
        let node = policy.ir().node(key.id);
        self.ancestors.push(key.id);
        let outer = key.outer + usize::from(key.scope.is_some());
        let mut collection = node.children[0];
        let collection_node = policy.ir().node(collection);
        if matches!(collection_node.op, Op::Filter) {
            let test = collection_node.children[1];
            collection = collection_node.children[0];
            self.visit(
                test,
                Some(collection),
                outer,
                outer,
                next_owner,
                key.negated,
            );
        }
        self.visit(
            node.children[1],
            Some(collection),
            outer,
            outer,
            next_owner,
            key.negated,
        );
        self.ancestors.pop();
    }
}

fn collect_sites(walk: &Walk<'_>, id: NodeId, dedup: bool) -> Vec<Site> {
    let mut collector = SiteCollector {
        walk,
        ancestors: Vec::new(),
        seen: dedup.then(HashSet::new),
        sites: Vec::new(),
    };
    collector.visit(id, None, 0, 0, None, false);
    collector.sites
}

fn is_tool_fold(walk: &Walk<'_>, id: NodeId) -> bool {
    let node = walk.policy.ir().node(id);
    match &node.op {
        Op::Or => !walk.written_contains_any(id),
        Op::And | Op::AtLeast(_) | Op::Not | Op::Flow(_) => true,
        Op::Cond => node.ty == Ty::Bool,
        _ => false,
    }
}

fn tool_site_count(
    walk: &Walk<'_>,
    id: NodeId,
    scope_none: bool,
    memo: &mut HashMap<(NodeId, bool), usize>,
) -> usize {
    if let Some(&count) = memo.get(&(id, scope_none)) {
        return count;
    }
    let policy = walk.policy;
    let node = policy.ir().node(id);
    let count = if is_tool_fold(walk, id) {
        node.children
            .iter()
            .copied()
            .filter(|child| policy.ir().node(*child).ty == Ty::Bool)
            .fold(0usize, |acc, child| {
                acc.saturating_add(tool_site_count(walk, child, scope_none, memo))
            })
    } else if matches!(node.op, Op::Exists) {
        tool_site_count(walk, node.children[0], scope_none, memo)
    } else if matches!(node.op, Op::Quantifier(_)) && scope_none {
        let collection = policy.ir().node(node.children[0]);
        let filter = if matches!(collection.op, Op::Filter) {
            tool_site_count(walk, collection.children[1], false, memo)
        } else {
            0
        };
        filter.saturating_add(tool_site_count(walk, node.children[1], false, memo))
    } else {
        1
    };
    memo.insert((id, scope_none), count);
    count
}

fn collect_tool_sites(walk: &Walk<'_>, id: NodeId) -> ToolSites {
    let mut counts = HashMap::new();
    let count = tool_site_count(walk, id, true, &mut counts);
    let dedup = count > TOOL_SITE_EXPANSION_LIMIT;
    let sites = collect_sites(walk, id, dedup);
    ToolSites {
        sites,
        counts,
        dedup,
    }
}

fn tool_eval_occurrences(
    walk: &Walk<'_>,
    id: NodeId,
    read: &ToolRead,
    counts: &HashMap<(NodeId, bool), usize>,
    cursor: &mut usize,
    outcomes: &mut [Option<bool>],
) {
    let policy = walk.policy;
    let node = policy.ir().node(id);
    if is_tool_fold(walk, id) {
        match &node.op {
            Op::Not => {
                tool_eval_occurrences(walk, node.children[0], read, counts, cursor, outcomes);
            }
            Op::Cond => {
                let test = node.children[0];
                let then_branch = node.children[1];
                let else_branch = node.children[2];
                tool_eval_occurrences(walk, test, read, counts, cursor, outcomes);
                match read.reads.get(&test) {
                    Some(&true) => {
                        tool_eval_occurrences(walk, then_branch, read, counts, cursor, outcomes);
                        *cursor += counts.get(&(else_branch, false)).copied().unwrap_or(0);
                    }
                    Some(&false) => {
                        *cursor += counts.get(&(then_branch, false)).copied().unwrap_or(0);
                        tool_eval_occurrences(walk, else_branch, read, counts, cursor, outcomes);
                    }
                    None => {
                        *cursor += counts.get(&(then_branch, false)).copied().unwrap_or(0);
                        *cursor += counts.get(&(else_branch, false)).copied().unwrap_or(0);
                    }
                }
            }
            Op::And | Op::Or | Op::AtLeast(_) => {
                let evals = read.fold_evals.get(&id);
                for (position, &child) in node.children.iter().enumerate() {
                    if evals.is_some_and(|positions| positions.contains(&position)) {
                        tool_eval_occurrences(walk, child, read, counts, cursor, outcomes);
                    } else {
                        *cursor += counts.get(&(child, false)).copied().unwrap_or(0);
                    }
                }
            }
            Op::Flow(Flow::Before {
                written_after: true,
                ..
            }) => {
                for &child in node
                    .children
                    .iter()
                    .rev()
                    .filter(|child| policy.ir().node(**child).ty == Ty::Bool)
                {
                    tool_eval_occurrences(walk, child, read, counts, cursor, outcomes);
                }
            }
            Op::Flow(_) => {
                for &child in node
                    .children
                    .iter()
                    .filter(|child| policy.ir().node(**child).ty == Ty::Bool)
                {
                    tool_eval_occurrences(walk, child, read, counts, cursor, outcomes);
                }
            }
            _ => unreachable!(),
        }
    } else if matches!(node.op, Op::Exists) {
        tool_eval_occurrences(walk, node.children[0], read, counts, cursor, outcomes);
    } else {
        outcomes[*cursor] = read.reads.get(&id).copied();
        *cursor += 1;
    }
}

fn tool_proof_occurrences(
    walk: &Walk<'_>,
    id: NodeId,
    held: bool,
    read: &ToolRead,
    counts: &HashMap<(NodeId, bool), usize>,
    cursor: &mut usize,
    proofs: &mut [bool],
) {
    let policy = walk.policy;
    let node = policy.ir().node(id);
    if is_tool_fold(walk, id) {
        match &node.op {
            Op::Not => {
                tool_proof_occurrences(walk, node.children[0], !held, read, counts, cursor, proofs);
            }
            Op::Cond => {
                let test = node.children[0];
                let then_branch = node.children[1];
                let else_branch = node.children[2];
                if let Some(&value) = read.reads.get(&test) {
                    tool_proof_occurrences(walk, test, value, read, counts, cursor, proofs);
                    if value {
                        tool_proof_occurrences(
                            walk,
                            then_branch,
                            held,
                            read,
                            counts,
                            cursor,
                            proofs,
                        );
                        *cursor += counts.get(&(else_branch, false)).copied().unwrap_or(0);
                    } else {
                        *cursor += counts.get(&(then_branch, false)).copied().unwrap_or(0);
                        tool_proof_occurrences(
                            walk,
                            else_branch,
                            held,
                            read,
                            counts,
                            cursor,
                            proofs,
                        );
                    }
                } else {
                    *cursor += counts.get(&(id, false)).copied().unwrap_or(0);
                }
            }
            Op::And | Op::Or | Op::AtLeast(_) => {
                let need = match node.op {
                    Op::And | Op::AtLeast(AtLeast::All) => {
                        if held {
                            node.children.len()
                        } else {
                            1
                        }
                    }
                    Op::Or => {
                        if held {
                            1
                        } else {
                            node.children.len()
                        }
                    }
                    Op::AtLeast(AtLeast::Count(need)) => {
                        let need = usize::try_from(need).unwrap_or(usize::MAX);
                        if held {
                            need
                        } else {
                            node.children.len().saturating_add(1).saturating_sub(need)
                        }
                    }
                    _ => unreachable!(),
                };
                let proof_positions: SmallVec<[usize; 8]> = read
                    .fold_paths
                    .get(&id)
                    .or_else(|| read.fold_evals.get(&id))
                    .into_iter()
                    .flatten()
                    .copied()
                    .filter(|&position| read.reads.get(&node.children[position]) == Some(&held))
                    .take(need)
                    .collect();
                for (position, &child) in node.children.iter().enumerate() {
                    if proof_positions.contains(&position) {
                        tool_proof_occurrences(walk, child, held, read, counts, cursor, proofs);
                    } else {
                        *cursor += counts.get(&(child, false)).copied().unwrap_or(0);
                    }
                }
            }
            Op::Flow(_) => {
                *cursor += counts.get(&(id, false)).copied().unwrap_or(0);
            }
            _ => unreachable!(),
        }
    } else if matches!(node.op, Op::Exists) {
        tool_proof_occurrences(walk, node.children[0], held, read, counts, cursor, proofs);
    } else {
        if read.reads.get(&id) == Some(&held) {
            proofs[*cursor] = true;
        }
        *cursor += 1;
    }
}

/// The surface a conversation function asks its question of, item by item, and the item
/// field it tests (`Run::conversation_test`); the verdict's own test answers it at each item
/// (`Run::fact_at`).
struct ConversationTest {
    surface: Surface,
    /// The item field it tests.
    field: &'static str,
}

/// What an atom came to at one candidate.
struct Candidate {
    position: Option<usize>,
    item: Option<Value>,
    value: Option<K>,
    /// Whether the verdict pass had settled it.
    settled: bool,
}

#[derive(Default)]
pub(super) struct CaptureReads {
    // Only verdict reads contribute, including when paths were not requested.
    pub(super) outcomes: HashMap<NodeId, Option<bool>>,
    pub(super) atoms: HashSet<NodeId>,
    pub(super) positions: HashMap<NodeId, BTreeMap<usize, bool>>,
}

/// What reading a rule's atoms gives: its evidence, or `None` while a call is pending.
pub(crate) type Explained = Option<Evidence>;

/// Whether `k` is the stop a part reads while only settled values are read and it has not
/// settled: a value the verdict did not compute, never one it computed (S-G-40).
pub(super) fn unsettled(k: &K) -> bool {
    matches!(k, K::U(reason) if reason.fault.stop_kind == Some(crate::foundation::fault::StopKind::Unsettled))
}

fn unique_source(sources: &[usize]) -> Option<usize> {
    match sources {
        [source] => Some(*source),
        _ => None,
    }
}

fn trace_outcome(value: &K) -> &'static str {
    match value {
        K::T => "evaluated_true",
        K::F => "evaluated_false",
        _ => "skipped",
    }
}

impl Run<'_> {
    pub(super) fn reports_witness_details(&self) -> bool {
        self.scan.witness_details || self.capture_reads.is_some() || self.fact_support.is_some()
    }

    // Skip rendering, model summaries and series projection. An unscoped atom
    // has one committed answer. A scoped false requires every candidate.
    fn committed_atom(
        &mut self,
        shape: &Shape,
        site: &Site,
        order: usize,
        ids: &HashMap<NodeId, &str>,
        why: &str,
    ) -> AtomEvidence {
        self.reset_projection();
        let mut atom = blank(self.policy, shape, site, order, ids);
        if site.scope.is_none() {
            if let Some(&Some(held)) = self
                .capture_reads
                .as_ref()
                .and_then(|reads| reads.outcomes.get(&site.atom))
            {
                atom.status = if held { "satisfied" } else { "false" };
            }
        } else if let Ok(Some(candidates)) =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.candidates_of(site, false)
            }))
        {
            atom.candidate_events = candidates.len();
            if candidates.is_empty() {
                atom.status = "no_candidates";
            } else if candidates.iter().any(|c| matches!(c.value, Some(K::T))) {
                atom.status = "satisfied";
            } else if candidates.iter().all(|c| matches!(c.value, Some(K::F))) {
                atom.status = "false";
            }
            for c in candidates {
                if let (Some(position), Some(K::T | K::F)) = (c.position, &c.value) {
                    let positions = if matches!(c.value, Some(K::T)) {
                        &mut atom.true_positions
                    } else {
                        &mut atom.false_positions
                    };
                    if positions.len() < MAX_POSITIONS {
                        positions.push(position);
                    } else {
                        atom.omitted_positions += 1;
                    }
                }
            }
        }
        if atom.status == "unknown" {
            atom.reason = Some("not_computed");
            atom.note = Some(format!("the explanation pass failed: {why}"));
        }
        atom
    }

    pub(super) fn record_explanation(&mut self, shape: &Shape) {
        let atoms = shape
            .sites
            .iter()
            .filter(|site| site.scope.is_some() && self.reads_captured(site))
            .map(|site| site.atom)
            .collect();
        self.capture_reads = Some(Box::new(CaptureReads {
            outcomes: shape
                .sites
                .iter()
                .filter(|site| site.scope.is_none())
                .map(|site| (site.atom, None))
                .collect(),
            atoms,
            positions: HashMap::new(),
        }));
    }

    pub(super) fn record_capture_read(&mut self, atom: NodeId, env: &[Value], held: bool) {
        if let Some(position) = env.last().and_then(|item| self.step_position(item)) {
            self.record_capture_read_at(atom, position, held);
        }
    }

    pub(super) fn record_capture_read_at(&mut self, atom: NodeId, position: usize, held: bool) {
        if self
            .capture_reads
            .as_ref()
            .is_some_and(|reads| reads.atoms.contains(&atom))
            && let Some(reads) = &mut self.capture_reads
        {
            let known = reads
                .positions
                .entry(atom)
                .or_default()
                .entry(position)
                .or_insert(false);
            *known |= held;
        }
    }
    /// The needle of a witnessed field-to-field join.
    pub(super) fn note_join_capture(&mut self, id: NodeId, env: &mut Vec<Value>) {
        let ir = self.policy.ir();
        let [left, right] = [ir.node(id).children[0], ir.node(id).children[1]];
        let (Some((a, _)), Some((b, _))) = (join_field(ir, left), join_field(ir, right)) else {
            return;
        };
        if a == b || matches!(self.join_capture, Some(JoinCapture::Several)) {
            return;
        }
        let Ok(Value::Text(text)) = self.value(right, env) else {
            return;
        };
        self.join_capture = match self.join_capture.take() {
            None => Some(JoinCapture::One(text)),
            Some(JoinCapture::One(known))
                if known.place == text.place && known.text == text.text =>
            {
                Some(JoinCapture::One(known))
            }
            Some(_) => Some(JoinCapture::Several),
        };
    }
    pub(super) fn record_trace(&mut self, shape: &Shape) {
        self.traced_indexes = shape
            .sites
            .iter()
            .filter(|site| site.scope.is_none())
            .flat_map(|site| self.indexed_nodes(site.atom).into_iter().flatten())
            .collect();
        self.fact_support = Some(HashSet::new());
        if !shape.tool_quantifiers.is_empty() {
            self.tool_trace = Some(Box::default());
        }
    }

    pub(super) fn traced_tool_fold(
        &mut self,
        id: NodeId,
        items: &[Value],
        filter: Option<NodeId>,
        body: NodeId,
        every: Every,
        env: &mut Vec<Value>,
    ) -> K {
        let key = (self.key(id, env), self.frame);
        let journal = self.tool_trace.as_mut().expect("tracing tools");
        let fold = *journal.indices.entry(key).or_insert_with(|| {
            let fold = journal.folds.len();
            journal.folds.push(ToolFold {
                node: id,
                outcome: None,
                witness: false,
                tools: BTreeMap::new(),
            });
            fold
        });
        let previous = journal.active_fold.replace(fold);
        let value = self.item_fold(id, items, filter, body, every, env);
        let journal = self.tool_trace.as_mut().expect("tracing tools");
        journal.active_fold = previous;
        if let Some(outcome) = known_bool(Some(&value)) {
            journal.folds[fold].outcome = Some(outcome);
        }
        value
    }

    pub(super) fn begin_tool_item(&mut self, item: &Value, ordinal: usize) -> Option<ReadingTool> {
        let Value::Tool(tool) = item else {
            return None;
        };
        let journal = self.tool_trace.as_mut()?;
        let fold = journal.active_fold?;
        journal.folds[fold]
            .tools
            .entry(*tool)
            .or_insert_with(|| ToolRead {
                ordinal,
                ..ToolRead::default()
            });
        Some(ReadingTool(journal.active_item.replace((fold, *tool))))
    }

    pub(super) fn end_tool_item(
        &mut self,
        previous: ReadingTool,
        member: Option<bool>,
        body: Option<bool>,
        outcome: &K,
    ) {
        let journal = self.tool_trace.as_mut().expect("tracing tools");
        let (fold, tool) = journal.active_item.expect("reading a tool");
        let read = journal.folds[fold].tools.entry(tool).or_default();
        if let Some(held) = member {
            read.member = Some(held);
        }
        if let Some(held) = body {
            read.body = Some(held);
        }
        if let Some(held) = known_bool(Some(outcome)) {
            read.outcome = Some(held);
        }
        journal.active_item = previous.0;
    }

    pub(super) fn mark_tool_witness(&mut self, id: NodeId, env: &[Value]) {
        if self.fact_support.is_none()
            || self.tool_trace.is_none()
            || !tool_quantifier(self.policy, id)
        {
            return;
        }
        let key = (self.key(id, env), self.frame);
        let journal = self.tool_trace.as_mut().expect("tracing tools");
        if let Some(&index) = journal.indices.get(&key) {
            journal.folds[index].witness = true;
        }
    }

    /// Re-enter the verdict scope after a panic bypassed normal cleanup.
    pub(super) fn reset_projection(&mut self) {
        self.chunk_replies = false;
        self.capture = self.decided.clone();
        self.capture_fault = None;
        self.capture_slot = None;
        self.clear_pass_memo();
        self.settled_only = true;
        self.unsettled = false;
        self.finder_pending = false;
        self.finder_discovery = None;
        self.pass = Level::MAX;
        self.path.clear();
        self.admission_scopes.clear();
        self.occupied_reads.clear();
        self.finder_prerequisite = None;
        self.ceiling = Level::MAX;
        self.split_peers = None;
        self.spare = false;
    }

    /// A rule's explanation (S-G-37, S-G-38): each atom of `shape` read at
    /// each of its candidates, from the record when the verdict settled it and computed
    /// otherwise, under the pass's deadline and call allowance (S-G-40); `None` while a call
    /// it asked for is pending. `witness` is the match's witness, at whose positions string
    /// tests are placed; `checks` are the rule's decision tree checks, which name each atom's
    /// node. With exploration, the checks the verdict skipped are computed after the atoms
    /// (S-G-43).
    pub(crate) fn explain(
        &mut self,
        matched: bool,
        witness: &[usize],
        shape: &Shape,
        checks: &[Check],
        failure: Option<&str>,
    ) -> Explained {
        // Each round of the pass starts settled, as a verdict round does: a finder call an
        // earlier round left in flight has answered or is asked again (S-B-10).
        self.unsettled = false;
        self.finder_pending = false;
        self.finder_discovery = None;
        self.pass = Level::MAX;
        let root = (self.frame, self.timeline_view, self.declaration);
        #[cfg(test)]
        assert!(
            failure.is_none() || self.recovery_panic != Some(RecoveryPanic::Series),
            "series projection failed"
        );
        // The series the verdict kept, before this pass computes any (S-G-38's `explored`).
        let series = Arc::clone(
            self.verdict_series
                .get_or_insert_with(|| Arc::new(self.order.read_nodes(self.order.kept_len()))),
        );
        let ids = check_ids(checks);
        if let Some(why) = failure {
            let note = format!("the explanation pass failed: {why}");
            let mut atoms = Vec::new();
            for (order, site) in shape.sites.iter().enumerate() {
                // A panic can bypass the normal exit from a nested conversation.
                (self.frame, self.timeline_view, self.declaration) = root;
                self.reset_projection();
                let mut atom = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    #[cfg(test)]
                    if order == 0 && self.recovery_panic == Some(RecoveryPanic::Atom) {
                        self.frame = Some(usize::MAX);
                        self.timeline_view = Some(usize::MAX);
                        panic!("atom projection failed in a nested frame");
                    }
                    self.atom(site, order, matched, witness, shape, &ids, &series)
                }))
                .ok()
                .flatten()
                .unwrap_or_else(|| {
                    (self.frame, self.timeline_view, self.declaration) = root;
                    self.committed_atom(shape, site, order, &ids, why)
                });
                if atom.status == "unknown" && matches!(atom.reason, None | Some("not_computed")) {
                    atom.reason = Some("not_computed");
                    atom.note = Some(note.clone());
                }
                atoms.push(atom);
            }
            return Some(reported_atoms(atoms));
        }
        let (atoms, pending) = self.with_admission_scope("explanation", |run| {
            let mut pending = false;
            let mut atoms = Vec::new();
            for (order, site) in shape.sites.iter().enumerate() {
                run.admission_member(order);
                match run.atom(site, order, matched, witness, shape, &ids, &series) {
                    Some(atom) => {
                        run.settle_admission_member(true);
                        atoms.push(atom);
                    }
                    None => pending = true,
                }
            }
            (atoms, pending)
        });
        // Exploring, the checks the walk did not reach are grounded once the atoms are read,
        // so an atom the verdict did not need reads as computed for the explanation (S-G-43).
        if pending || !self.explore_checks() {
            return None;
        }
        Some(reported_atoms(atoms))
    }

    pub(crate) fn explain_verdict(
        &mut self,
        root: NodeId,
        matched: bool,
        shape: &Shape,
    ) -> Evidence {
        let saved = (self.pass, self.unsettled, self.finder_pending);
        self.pass = Level::MAX;
        let model_results = self.with_settled_only(true, |this| {
            let capture = this.capture.clone();
            if matched && let Some(decided) = this.decided.clone() {
                this.capture = Some(decided);
            }
            let previous = this.proof_sites.replace(HashSet::new());
            let support = this.fact_support.take();
            let join = this.join_capture.take();
            this.with_fresh_witness(|this| {
                let _ = this.witness(root, &mut Vec::new(), matched);
            });
            this.fact_support = support;
            this.join_capture = join;
            let proof =
                std::mem::replace(&mut this.proof_sites, previous).expect("collecting proof");
            let mut model_results = Vec::new();
            for site in &shape.sites {
                if !proof.contains(&site.atom)
                    && this
                        .chunk_check_of(site)
                        .is_none_or(|check| !proof.contains(&check.node))
                {
                    continue;
                }
                if first_model(this.policy, site.atom).is_none()
                    && !matches!(this.policy.ir().node(site.atom).op, Op::CallRule(_))
                    && this.chunk_check_of(site).is_none()
                {
                    continue;
                }
                if let Some(candidates) = this.candidates_of(site, false) {
                    let held = candidates
                        .iter()
                        .any(|candidate| matches!(candidate.value, Some(K::T)));
                    for result in this
                        .model_results(site, &candidates, held)
                        .into_iter()
                        .flatten()
                    {
                        if !model_results.contains(&result) {
                            model_results.push(result);
                        }
                    }
                }
            }
            this.capture = capture;
            model_results
        });
        let mut model_results = model_results;
        (self.pass, self.unsettled, self.finder_pending) = saved;
        self.clear_pass_memo();
        let omitted_model_results = model_results.len().saturating_sub(MAX_MODEL_RESULTS);
        model_results.truncate(MAX_MODEL_RESULTS);
        Evidence {
            model_results,
            omitted_model_results,
            ..Evidence::default()
        }
    }

    /// The rule's trace (S-G-74): each atom of `shape` at each of its candidates as the
    /// verdict settled it, read from the record alone, so it starts no call and computes
    /// nothing the verdict did not; a position the verdict did not settle is `skipped`.
    /// An atom over a captured value is read under the match's deciding binding alone
    /// (KI-189).
    pub(crate) fn trace(&mut self, shape: &Shape, matched: bool) -> Trace {
        let saved = (self.pass, self.unsettled);
        self.pass = Level::MAX;
        let trace = self.with_settled_only(true, |this| {
            let capture = this.capture.clone();
            if matched && let Some(decided) = this.decided.clone() {
                this.capture = Some(decided);
            }
            let mut trace = Trace::default();
            this.project_tools(shape, &mut trace);
            for site in &shape.sites {
                if tool_quantifier(this.policy, site.atom)
                    || site
                        .ancestors
                        .iter()
                        .any(|&id| tool_quantifier(this.policy, id))
                {
                    continue;
                }
                let Some(mut env) = this.site_env(site) else {
                    continue;
                };
                let description = this.describe(site);
                let atom_id = site_id(this.policy, site);
                let sources = shape.source_nodes(site);
                let source = unique_source(&sources);
                if let Some(points) = this.flow_fact_reads(site.atom, &env) {
                    trace
                        .reads
                        .extend(points.into_iter().map(|(position, outcome, supports)| {
                            TraceRead {
                                atom: description.clone(),
                                atom_id: atom_id.clone(),
                                source,
                                position,
                                outcome,
                                negated: site.negated,
                                flow_support: Some(supports),
                            }
                        }));
                    continue;
                }
                match site.scope {
                    None => {
                        let value = this.truth(site.atom, &mut env);
                        let position = if matches!(value, K::T | K::F) {
                            this.recorded_index_position(site.atom, &env)
                        } else {
                            None
                        };
                        trace.reads.push(TraceRead {
                            atom: description,
                            atom_id,
                            source,
                            position,
                            outcome: trace_outcome(&value),
                            negated: site.negated,
                            flow_support: None,
                        });
                    }
                    Some(scope) => {
                        let Ok(collection) = this.value(scope, &mut env).and_then(|v| items(&v))
                        else {
                            continue;
                        };
                        for item in collection.iter() {
                            let position = this.step_position(item);
                            env.push(item.clone());
                            let value = trace_outcome(&this.truth(site.atom, &mut env));
                            env.pop();
                            trace.reads.push(TraceRead {
                                atom: description.clone(),
                                atom_id: atom_id.clone(),
                                source,
                                position,
                                outcome: value,
                                negated: site.negated,
                                flow_support: None,
                            });
                        }
                    }
                }
            }
            this.capture = capture;
            trace
        });
        (self.pass, self.unsettled) = saved;
        self.clear_pass_memo();
        trace
    }

    fn project_tools(&self, shape: &Shape, trace: &mut Trace) {
        let Some(journal) = &self.tool_trace else {
            return;
        };
        for (node, sites) in &shape.tool_quantifiers {
            let node = *node;
            let source = shape
                .sources
                .get(&node)
                .and_then(|nodes| unique_source(nodes));
            let atom = render(self.policy, node, &[]);
            let atom_id = tool_atom_id(self.policy, node);
            let mut ran = false;
            for (index, fold) in journal
                .folds
                .iter()
                .enumerate()
                .filter(|(_, fold)| fold.node == node)
            {
                ran = true;
                trace.reads.push(TraceRead {
                    atom: atom.clone(),
                    atom_id: atom_id.clone(),
                    source,
                    position: None,
                    outcome: tool_outcome(fold.outcome),
                    negated: fold.outcome == Some(false),
                    flow_support: Some(fold.witness),
                });
                self.project_tool_fold(index, fold, shape, sites, trace);
            }
            if !ran {
                trace.reads.push(TraceRead {
                    atom,
                    atom_id,
                    source,
                    position: None,
                    outcome: "skipped",
                    negated: false,
                    flow_support: Some(false),
                });
            }
        }
    }

    fn project_tool_fold(
        &self,
        index: usize,
        fold: &ToolFold,
        shape: &Shape,
        tool_sites: &ToolSites,
        trace: &mut Trace,
    ) {
        let sites = &tool_sites.sites;
        let walk = Walk {
            policy: self.policy,
            sources: &shape.sources,
        };
        let quantifier = self.policy.ir().node(fold.node);
        let Op::Quantifier(every) = quantifier.op else {
            unreachable!()
        };
        let collection = self.policy.ir().node(quantifier.children[0]);
        let filter = matches!(collection.op, Op::Filter).then(|| collection.children[1]);
        let decides = every == Every::Any;
        let decisive = fold
            .outcome
            .filter(|value| *value == decides)
            .and_then(|_| {
                fold.tools
                    .iter()
                    .filter(|(_, read)| read.member != Some(false) && read.outcome == Some(decides))
                    .min_by_key(|(_, read)| read.ordinal)
                    .map(|(&tool, _)| tool)
            });
        for (&tool, read) in &fold.tools {
            let excluded = read.member == Some(false);
            let Some(matched) = read.body.or(excluded.then_some(false)) else {
                continue;
            };
            let selected = !excluded
                && fold.outcome.is_some_and(|held| {
                    read.outcome == Some(held) && (held != decides || decisive == Some(tool))
                });
            let reads = if tool_sites.dedup {
                self.project_tool_reads_dedup(
                    shape,
                    sites,
                    filter,
                    quantifier.children[1],
                    read,
                    matched,
                    selected && fold.witness,
                )
            } else {
                self.project_tool_reads_expanded(
                    &walk,
                    shape,
                    tool_sites,
                    filter,
                    quantifier.children[1],
                    read,
                    excluded,
                    matched,
                    selected && fold.witness,
                )
            };
            trace.tools.push(TraceTool {
                fold: index,
                tool,
                matched,
                selected,
                witness: selected && fold.witness,
                reads,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn project_tool_reads_expanded(
        &self,
        walk: &Walk<'_>,
        shape: &Shape,
        tool_sites: &ToolSites,
        filter: Option<NodeId>,
        body: NodeId,
        read: &ToolRead,
        excluded: bool,
        matched: bool,
        witness: bool,
    ) -> Vec<TraceRead> {
        let sites = &tool_sites.sites;
        let mut outcomes = vec![None; sites.len()];
        let mut cursor = 0usize;
        if let Some(filter) = filter {
            tool_eval_occurrences(
                walk,
                filter,
                read,
                &tool_sites.counts,
                &mut cursor,
                &mut outcomes,
            );
        }
        if excluded {
            cursor += tool_sites.counts.get(&(body, false)).copied().unwrap_or(0);
        } else {
            tool_eval_occurrences(
                walk,
                body,
                read,
                &tool_sites.counts,
                &mut cursor,
                &mut outcomes,
            );
        }
        debug_assert_eq!(cursor, sites.len());

        let mut proofs = vec![false; sites.len()];
        if witness {
            let mut pcursor = 0usize;
            if let Some(filter) = filter {
                if let Some(held) = read.member {
                    tool_proof_occurrences(
                        walk,
                        filter,
                        held,
                        read,
                        &tool_sites.counts,
                        &mut pcursor,
                        &mut proofs,
                    );
                } else {
                    pcursor += tool_sites
                        .counts
                        .get(&(filter, false))
                        .copied()
                        .unwrap_or(0);
                }
            }
            tool_proof_occurrences(
                walk,
                body,
                matched,
                read,
                &tool_sites.counts,
                &mut pcursor,
                &mut proofs,
            );
            debug_assert_eq!(pcursor, sites.len());
        }
        sites
            .iter()
            .enumerate()
            .map(|(i, site)| {
                let value = outcomes[i];
                TraceRead {
                    atom: self.describe(site),
                    atom_id: site_id(self.policy, site),
                    source: unique_source(&shape.source_nodes(site)),
                    position: None,
                    outcome: tool_outcome(value),
                    negated: value == Some(false),
                    flow_support: Some(proofs[i]),
                }
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn project_tool_reads_dedup(
        &self,
        shape: &Shape,
        sites: &[Site],
        filter: Option<NodeId>,
        body: NodeId,
        read: &ToolRead,
        matched: bool,
        witness: bool,
    ) -> Vec<TraceRead> {
        let mut proof = HashSet::new();
        if witness {
            if let (Some(filter), Some(held)) = (filter, read.member) {
                tool_proof(self.policy, filter, held, false, &read.reads, &mut proof);
            }
            tool_proof(self.policy, body, matched, false, &read.reads, &mut proof);
        }
        sites
            .iter()
            .map(|site| {
                let value = read.reads.get(&site.atom).copied();
                TraceRead {
                    atom: self.describe(site),
                    atom_id: site_id(self.policy, site),
                    source: unique_source(&shape.source_nodes(site)),
                    position: None,
                    outcome: tool_outcome(value),
                    negated: value == Some(false),
                    flow_support: Some(proof.contains(&(site.atom, site.negated))),
                }
            })
            .collect()
    }

    /// Whether an atom reads a captured value: through the capture itself, or as a use of the
    /// binder a capture around it opens (S-C-33), which its scope's item does not shadow.
    fn reads_captured(&self, site: &Site) -> bool {
        if self.plan.reads_capture[site.atom.index()] {
            return true;
        }
        site.ancestors
            .iter()
            .any(|&ancestor| matches!(self.policy.ir().node(ancestor).op, Op::Exists))
            && site.outer > 0
            && self.policy.ir().facts(site.atom).free.contains(
                &u32::try_from(site.outer - usize::from(site.scope.is_none()))
                    .expect("binders fit u32"),
            )
    }

    /// The binders an atom's candidates are read under: the match's deciding capture binding
    /// when the atom reads the captured value, else none bound. `None` for an atom over a
    /// captured value without one, which has a value only under a binding (S-G-38).
    fn site_env(&self, site: &Site) -> Option<Vec<Value>> {
        let mut env = vec![Value::Missing; site.outer];
        if !self.reads_captured(site) {
            return Some(env);
        }
        // The deciding binding is the first binder only for one capture above every scope.
        if site.outer_at_scope == 0 {
            return None;
        }
        let Some(Some(text)) = &self.capture else {
            return None;
        };
        env[0] = Value::Text(text.clone());
        Some(env)
    }

    /// One atom's evidence, or `None` while a call it asked for is pending. An atom over a
    /// captured value is read under the match's deciding binding and is `satisfied` only
    /// when it held there; otherwise it is `unknown` with reason `captured_value` (S-G-38).
    #[expect(
        clippy::too_many_arguments,
        reason = "the atom, its place, the verdict and the pass's shared reads"
    )]
    fn atom(
        &mut self,
        site: &Site,
        order: usize,
        matched: bool,
        witness: &[usize],
        shape: &Shape,
        ids: &HashMap<NodeId, &str>,
        series: &HashSet<NodeId>,
    ) -> Option<AtomEvidence> {
        let captured = self.reads_captured(site);
        let bound = (captured && matched)
            .then(|| self.decided.clone())
            .flatten();
        let saved = match bound {
            Some(candidate) => Some(self.capture.replace(candidate)),
            None => None,
        };
        let evidence = if captured && saved.is_none() {
            let mut evidence = blank(self.policy, shape, site, order, ids);
            if let Some(positions) = self
                .capture_reads
                .as_ref()
                .and_then(|reads| reads.positions.get(&site.atom))
            {
                for (&position, &held) in positions {
                    let out = if held {
                        &mut evidence.true_positions
                    } else {
                        &mut evidence.false_positions
                    };
                    if out.len() < MAX_POSITIONS {
                        out.push(position);
                    } else {
                        evidence.omitted_positions += 1;
                    }
                }
            }
            if !evidence.true_positions.is_empty() {
                evidence.status = "satisfied";
            }
            Some(evidence)
        } else {
            self.read_site(site, order, matched, witness, shape, ids, series)
        };
        if let Some(saved) = saved {
            self.capture = saved;
        }
        evidence.map(|mut evidence| {
            if captured && evidence.status != "satisfied" && evidence.status != "no_candidates" {
                evidence.status = "unknown";
                evidence.reason = Some("captured_value");
            }
            evidence
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one atom's evidence field after field, S-G-37's bounds applied in place"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the atom, its place, the verdict and the pass's shared reads"
    )]
    fn read_site(
        &mut self,
        site: &Site,
        order: usize,
        matched: bool,
        witness: &[usize],
        shape: &Shape,
        ids: &HashMap<NodeId, &str>,
        series: &HashSet<NodeId>,
    ) -> Option<AtomEvidence> {
        let facts = self.policy.ir().facts(site.atom);
        let mut evidence = blank(self.policy, shape, site, order, ids);
        // An atom a kept event-order series of the verdict read at its events, as the series'
        // own operand or inside its quantifier's test: the verdict needed it (S-G-38), though
        // a series reads past the binding's memo.
        let journaled = std::iter::once(&site.atom)
            .chain(&site.ancestors)
            .any(|id| series.contains(id));
        let candidates = self.candidates_of(site, journaled)?;
        evidence.candidate_events = candidates.len();
        let mut pending = false;
        let mut true_positions = Vec::new();
        let mut false_positions = Vec::new();
        let mut held = false;
        let mut missing: Option<&'static str> = None;
        let mut settled_any = false;
        let mut computed_any = false;
        for candidate in &candidates {
            match &candidate.value {
                None | Some(K::Pending(_)) if self.settled_only => {
                    missing.get_or_insert("not_computed");
                }
                None | Some(K::Pending(_)) => pending = true,
                Some(K::T) => {
                    held = true;
                    true_positions.extend(candidate.position);
                }
                Some(K::F) => false_positions.extend(candidate.position),
                // The candidate of a collection that did not read is unknown for the
                // collection's own reason, at the collection's cost.
                Some(K::U(reason)) if site.scope.is_some() && candidate.item.is_none() => {
                    missing.get_or_insert(unknown_reason(&reason.fault, reason.class));
                }
                Some(K::U(reason)) => {
                    missing.get_or_insert(unknown_reason(&reason.fault, facts.cost));
                }
            }
            if matches!(candidate.value, Some(K::T | K::F)) {
                if candidate.settled {
                    settled_any = true;
                } else {
                    computed_any = true;
                }
            }
        }
        if pending {
            return None;
        }
        // An atom read once holds at the positions its own witness cites; a conversation
        // function read at its surface's items holds at each item that answers it.
        let positional = candidates.iter().any(|c| c.position.is_some());
        if site.scope.is_none()
            && !positional
            && held
            && let Some(mut env) = self.site_env(site)
        {
            true_positions = self
                .witness_of(site.atom, &mut env)
                .into_iter()
                .map(|step| step.position)
                .collect();
        }
        true_positions.sort_unstable();
        true_positions.dedup();
        false_positions.sort_unstable();
        false_positions.dedup();
        evidence.explored = computed_any && !settled_any && !journaled;
        (evidence.status, evidence.reason) = if held {
            ("satisfied", None)
        } else if candidates.is_empty() {
            ("no_candidates", None)
        } else if let Some(reason) = missing {
            ("unknown", Some(reason))
        } else {
            ("false", None)
        };
        let shown = if held {
            &true_positions
        } else {
            &false_positions
        };
        // Each shown position's candidate, found by its position once rather than by a walk
        // per position: an atom read once is one candidate, whatever positions its witness
        // cites, unless it is a conversation function read at its surface's items.
        let by_position: HashMap<usize, &Candidate> = if positional {
            candidates
                .iter()
                .filter_map(|candidate| candidate.position.map(|at| (at, candidate)))
                .rev()
                .collect()
        } else {
            HashMap::new()
        };
        let mut texts: BTreeMap<usize, Arc<str>> = BTreeMap::new();
        for position in shown {
            let candidate = if positional {
                by_position.get(position).copied()
            } else {
                candidates.first()
            };
            if let Some(candidate) = candidate
                && let Some(text) = self.tested_text(site, candidate)
            {
                texts.insert(*position, text);
            }
        }
        evidence.excerpts = shown
            .iter()
            .take(MAX_EXCERPTS)
            .filter_map(|position| texts.get(position).map(|text| (*position, excerpt(text))))
            .collect();
        let mut notes = Vec::new();
        if matches!(evidence.status, "false" | "unknown")
            && let Some(hint) = self.case_hint(site.atom, texts.values())
        {
            notes.push(hint);
        }
        if evidence.status == "no_candidates" {
            // A conversation function's candidates are its own surface's items, wherever it
            // is written.
            let surface = match (self.conversation_test(site.atom), site.scope) {
                (Some(test), _) => test.surface.name().to_owned(),
                (None, Some(scope)) => render(self.policy, scope, &[]),
                (None, None) => String::new(),
            };
            notes.push(format!(
                "the source collection is empty -- no events on {surface}, so the predicate never ran against anything"
            ));
        }
        if evidence.explored {
            notes.push("computed for explanation; the verdict did not need it".to_owned());
        }
        evidence.note = (!notes.is_empty()).then(|| notes.join("; "));
        if matched && held {
            let cited: Vec<&Candidate> = candidates
                .iter()
                .filter(|c| {
                    matches!(c.value, Some(K::T))
                        && (!positional || c.position.is_some_and(|at| witness.contains(&at)))
                })
                .collect();
            // A message the atom holds at that the rule's witness cites (S-G-37).
            let at: Vec<usize> = true_positions
                .iter()
                .copied()
                .filter(|position| witness.contains(position))
                .collect();
            evidence.spans = self.placed_spans(site, &cited, &at);
        }
        evidence.model_results = if self.settled_only {
            // An unfinished model summary cannot erase settled candidate truth.
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.model_results(site, &candidates, held)
            }))
            .ok()
            .flatten()
            .unwrap_or_default()
        } else {
            self.model_results(site, &candidates, held)?
        };
        let omitted = true_positions.len().saturating_sub(MAX_POSITIONS)
            + false_positions.len().saturating_sub(MAX_POSITIONS);
        true_positions.truncate(MAX_POSITIONS);
        false_positions.truncate(MAX_POSITIONS);
        evidence.true_positions = true_positions;
        evidence.false_positions = false_positions;
        evidence.omitted_positions = omitted;
        Some(evidence)
    }

    /// The atom's candidates with its value at each: the record's value when the verdict
    /// settled it, else the value computed now. `None` when the collection is pending.
    fn candidates_of(&mut self, site: &Site, journaled: bool) -> Option<Vec<Candidate>> {
        let mut env = self.site_env(site)?;
        if !self.settled_only {
            self.start_explored_split(&site.ancestors);
        }
        // A conversation function reads no binder: it asks its question of each item of its
        // own surface wherever it is written, inside a quantifier over another surface too,
        // as its desugared quantifier does in Quarry's explanations (C-170, S-G-41).
        if let Some(test) = self.conversation_test(site.atom) {
            let (value, settled) = self.read_atom(site.atom, &mut env);
            if let Some(K::T | K::F) = &value {
                let held = matches!(value, Some(K::T));
                match self.conversation_candidates(site.atom, &test, held, settled, journaled) {
                    Err(()) if !self.settled_only => return None,
                    // Kept only when the items give the call's own value.
                    Ok(Some(candidates))
                        if candidates
                            .iter()
                            .any(|candidate| matches!(candidate.value, Some(K::T)))
                            == held =>
                    {
                        return Some(candidates);
                    }
                    Err(()) | Ok(_) => {}
                }
            }
            return Some(vec![Candidate {
                position: None,
                item: None,
                value,
                settled,
            }]);
        }
        let Some(scope) = site.scope else {
            let (value, settled) = self.read_atom(site.atom, &mut env);
            return Some(vec![Candidate {
                position: if matches!(value, Some(K::F)) {
                    self.indexed_position(site.atom, &mut env)
                } else {
                    None
                },
                item: None,
                value,
                settled,
            }]);
        };
        let collection = match self.value(scope, &mut env).and_then(|value| items(&value)) {
            Ok(items) => items,
            Err(fault) if fault.is_pending() => return None,
            // A collection the pass could not read, or ran out of budget reading, is one
            // unknown candidate with the collection's own reason, never an empty surface.
            Err(fault) => {
                let cost = self.policy.ir().facts(scope).cost;
                return Some(vec![Candidate {
                    position: None,
                    item: None,
                    value: Some(K::U(self.reason(fault, cost))),
                    settled: false,
                }]);
            }
        };
        let peers = collection.len() > 1
            && self
                .chunk_check_of(site)
                .is_some_and(|check| check.is_split(self.policy.ir()));
        Some(self.with_split_peers(peers, |run| {
            let mut candidates = Vec::with_capacity(collection.len());
            for (ordinal, item) in collection.iter().enumerate() {
                if peers {
                    run.admission_member(ordinal);
                }
                env.push(item.clone());
                let (value, settled) =
                    run.read_split_peer(|run| run.read_atom(site.atom, &mut env));
                env.pop();
                candidates.push(Candidate {
                    position: run.step_position(item),
                    item: Some(item.clone()),
                    value,
                    settled,
                });
            }
            candidates
        }))
    }

    /// Indexed reads in the subject and, for a comparison, in either operand.
    fn indexed_nodes(&self, atom: NodeId) -> [Option<NodeId>; 3] {
        let ir = self.policy.ir();
        let node = ir.node(atom);
        let mut subjects = [self.subject(atom), None, None];
        if matches!(node.op, Op::Compare(_)) {
            for (slot, &operand) in subjects[1..].iter_mut().zip(&node.children) {
                *slot = Some(quantity_text(self.policy, operand).unwrap_or(operand));
            }
        }
        subjects.map(|subject| self.index_of_subject(subject?))
    }

    fn index_of_subject(&self, mut subject: NodeId) -> Option<NodeId> {
        loop {
            let node = self.policy.ir().node(subject);
            match node.op {
                Op::Field(_) | Op::Expand => subject = node.children[0],
                Op::Index(_) => return Some(subject),
                _ => return None,
            }
        }
    }

    /// The event an indexed check read. A full explanation can read its pure values.
    fn indexed_position(&mut self, atom: NodeId, env: &mut Vec<Value>) -> Option<usize> {
        self.with_settled_only(true, |this| {
            this.indexed_nodes(atom)
                .into_iter()
                .flatten()
                .find_map(|index| {
                    let item = this.value(index, env).ok()?;
                    this.step_position(&item)
                })
        })
    }

    /// Trace placement projects memoized values without running an index or its collection.
    fn recorded_index_position(&self, atom: NodeId, env: &[Value]) -> Option<usize> {
        self.indexed_nodes(atom)
            .into_iter()
            .flatten()
            .find_map(|index| {
                let key = self.key(index, env);
                if let Some(entry) = self.cache.get(&key) {
                    return self.step_position(entry.value.as_ref().ok()?);
                }
                let item = self.scan.memo_get(self.fault_order, &key)?.value.ok()?;
                self.step_position(&item)
            })
    }

    /// The question a conversation function with literal arguments asks of each item of its
    /// surface: `user_said` and `assistant_said` test each message's content, `called_tool`
    /// each call's name and `has_tool` each tool's name.
    fn conversation_test(&self, atom: NodeId) -> Option<ConversationTest> {
        let ir = self.policy.ir();
        let node = ir.node(atom);
        let Op::Call(function) = &node.op else {
            return None;
        };
        let Op::Text(_) = &ir.node(*node.children.first()?).op else {
            return None;
        };
        let (surface, field) = match *function {
            "function:user_said" => (Surface::UserMessages, "content"),
            "function:assistant_said" => (Surface::AssistantMessages, "content"),
            "function:called_tool" => (Surface::ToolCalls, "name"),
            "function:has_tool" => (Surface::Tools, "name"),
            _ => return None,
        };
        Some(ConversationTest { surface, field })
    }

    /// The candidates of conversation function `atom`: each item of its surface with the
    /// verdict's own answer there ([`Run::fact_at`]: the pattern bank's literal, the kept
    /// lowercase copy). When the verdict `settled` the call, it read every item for a false
    /// call and the items up to the first that answers for a true one, and every item when a
    /// kept event-order series of the verdict read the call at its events (`journaled`);
    /// those are read as settled, and the others are computed under the pass's deadline
    /// (S-G-40). `Err` while the surface is pending, and `None` for a surface that does not
    /// read, whose call is its own one candidate.
    fn conversation_candidates(
        &mut self,
        atom: NodeId,
        test: &ConversationTest,
        held: bool,
        settled: bool,
        journaled: bool,
    ) -> Result<Option<Vec<Candidate>>, ()> {
        let items = match self.view(test.surface) {
            Ok(items) => items,
            Err(fault) if fault.is_pending() => return Err(()),
            Err(_) => return Ok(None),
        };
        let saved = self.settled_only;
        let mut answered = false;
        let mut candidates = Vec::with_capacity(items.len());
        for item in items.iter() {
            let read = journaled || (settled && !(held && answered));
            let value = self.with_settled_only(saved || read, |this| this.fact_at(atom, item));
            answered |= matches!(value, K::T);
            candidates.push(Candidate {
                position: self.step_position(item),
                item: Some(item.clone()),
                value: Some(value),
                settled: read,
            });
        }
        Ok(Some(candidates))
    }

    /// The atom's value under `env`: the verdict pass's when it settled it, kept as first
    /// seen, else computed now (S-G-40). The second value says whether the verdict had it. A
    /// part the verdict did not compute reads as the stop `unsettled`, which is no value: it
    /// is computed like a pending one.
    fn read_atom(&mut self, atom: NodeId, env: &mut Vec<Value>) -> (Option<K>, bool) {
        if self.settled_only {
            return (Some(self.truth(atom, env)), true);
        }
        let key: MemoKey = self.key(atom, env);
        let first = !self.explained.contains_key(&key);
        if first {
            let read = self.with_settled_only(true, |this| this.truth(atom, env));
            let settled = !matches!(read, K::Pending(_)) && !unsettled(&read);
            self.explained.insert(key.clone(), settled);
            if settled {
                return (Some(read), true);
            }
        } else if self.explained[&key] {
            let read = self.with_settled_only(true, |this| this.truth(atom, env));
            return (Some(read), true);
        }
        let saved = self.pass;
        self.pass = Level::MAX;
        let k = self.truth(atom, env);
        self.pass = saved;
        (Some(k), false)
    }

    /// The text an atom tests at a candidate: the field its subject reads, else the item's
    /// own text.
    fn tested_text(&mut self, site: &Site, candidate: &Candidate) -> Option<Arc<str>> {
        // A conversation function tests one field of each item: a call's name, a message's
        // content (C-174).
        if let (Some(test), Some(item)) = (self.conversation_test(site.atom), &candidate.item)
            && let Ok(value) = self.field(item, test.field)
            && let Ok(texts) = self.texts_of(&value)
            && let Some(first) = texts.into_iter().next()
        {
            return Some(Arc::clone(first.text.as_arc()));
        }
        if let Some(subject) = self.subject(site.atom)
            && self.policy.ir().facts(subject).cost == Cost::Pure
            && let Some(mut env) = self.site_env(site)
        {
            env.extend(candidate.item.clone());
            let texts = self.with_settled_only(true, |this| {
                this.value(subject, &mut env)
                    .and_then(|value| this.texts_of(&value))
            });
            if let Ok(texts) = texts
                && let Some(first) = texts.into_iter().next()
            {
                return Some(Arc::clone(first.text.as_arc()));
            }
        }
        candidate
            .item
            .as_ref()
            .and_then(|item| self.step(item))
            .and_then(|step| step.quoted)
    }

    /// The value an atom tests: the text of a string test, the read side of a comparison.
    pub(super) fn subject(&self, atom: NodeId) -> Option<NodeId> {
        let node = self.policy.ir().node(atom);
        match &node.op {
            Op::Contains | Op::Member | Op::Regex { .. } | Op::Pattern { .. } => {
                node.children.first().copied()
            }
            Op::Compare(_) => node
                .children
                .iter()
                .find_map(|side| quantity_text(self.policy, *side))
                .or_else(|| {
                    node.children
                        .iter()
                        .copied()
                        .find(|child| !self.policy.ir().facts(*child).free.is_empty())
                })
                .or_else(|| {
                    node.children
                        .iter()
                        .copied()
                        .find(|side| self.index_of_subject(*side).is_some())
                })
                .or_else(|| node.children.first().copied()),
            Op::Or => contains_any(self.policy, atom).map(|(text, _)| text),
            _ => None,
        }
    }

    /// The case hint (S-G-38): a plain case-sensitive `contains`, or `contains_any` list (one
    /// atom, C-170), whose needle is in a tested text up to case.
    fn case_hint<'t>(
        &self,
        atom: NodeId,
        texts: impl Iterator<Item = &'t Arc<str>>,
    ) -> Option<String> {
        let node = self.policy.ir().node(atom);
        let needles: Vec<String> = match &node.op {
            Op::Contains => match &self.policy.ir().node(node.children[1]).op {
                Op::Text(needle) => vec![needle.clone()],
                _ => return None,
            },
            Op::Or => contains_any(self.policy, atom)?.1,
            Op::Pattern {
                strings,
                read: PatternRead::Test,
                ..
            } => {
                let mut needles = Vec::new();
                for id in strings {
                    let pattern = self.policy.ir().pattern(*id);
                    if pattern.nocase
                        || pattern.regex
                        || pattern.fullword
                        || pattern.base64
                        || pattern.valid.is_some()
                        || pattern.before.is_some()
                        || pattern.after.is_some()
                    {
                        return None;
                    }
                    needles.extend(pattern.patterns.iter().cloned());
                }
                needles
            }
            _ => return None,
        };
        let lowered: Vec<String> = texts.map(|text| text.to_lowercase()).collect();
        let hits: Vec<&String> = needles
            .iter()
            .filter(|needle| {
                !needle.is_empty()
                    && lowered
                        .iter()
                        .any(|text| contains(text, &needle.to_lowercase()))
            })
            .take(MAX_DESCRIBED_PATTERNS)
            .collect();
        if hits.is_empty() {
            return None;
        }
        let quoted: Vec<String> = hits
            .iter()
            .map(|needle| format!("\"{}\"", bounded_excerpt(needle, 60)))
            .collect();
        Some(format!(
            "would match if case-insensitive: {} is present but differs in case. Quarry string matching is case-sensitive by default -- add nocase",
            quoted.join(", ")
        ))
    }

    /// Where a matched string test's patterns matched at the cited candidates it held at:
    /// the first [`MAX_SPANS`] spans at `at`, the positions it holds at that the witness
    /// cites (S-G-37), placed through a made text's origin as the span reader places them, a
    /// field whose path is longer than [`MAX_SPAN_FIELD`] skipped; `None` for an atom whose
    /// matches are not placed. A span of an input section's text, which is no event, is
    /// kept. A conversation function such as `user_said` places its matches in the messages
    /// of its surface at `at`, as the verdict matches them.
    fn placed_spans(&mut self, site: &Site, cited: &[&Candidate], at: &[usize]) -> Option<Vec<J>> {
        let (needle, subject) = self.needle(site.atom)?;
        let mut spans = Vec::new();
        for candidate in cited {
            let mut texts = Vec::new();
            match (subject, &needle) {
                (Some(subject), _) => {
                    let mut env = self.site_env(site)?;
                    env.extend(candidate.item.clone());
                    let value =
                        self.with_settled_only(true, |this| this.expanded_value(subject, &mut env));
                    self.span_texts(&value.ok()?, &mut texts).ok()?;
                }
                (None, Needle::Said { surface, .. }) => {
                    for item in self.view(*surface).ok()?.iter() {
                        if !self.step_position(item).is_some_and(|p| at.contains(&p)) {
                            continue;
                        }
                        if let Ok(Value::Text(text)) = self.field(item, "content") {
                            self.span_texts(&Value::Text(text), &mut texts).ok()?;
                        }
                    }
                }
                (None, _) => return None,
            }
            for text in texts {
                let Ok(text) = text else {
                    continue;
                };
                // A text of an event the atom does not hold at, or the witness does not
                // cite, places no span; a directly placed field over MAX_SPAN_FIELD cannot
                // emit a span either, so skip it before searching (S-G-37).
                if (text.source.is_none() && !at.contains(&text.position))
                    || (text.made.is_none() && text.field.chars().count() > MAX_SPAN_FIELD)
                {
                    continue;
                }
                // Each search stops at the ranges the bound can keep.
                let room = MAX_SPANS - spans.len();
                let mut ranges: Vec<(usize, usize)> = match &needle {
                    Needle::Literals(needles) => needles
                        .iter()
                        .flat_map(|needle| literal_ranges(&text.text, needle, room))
                        .collect(),
                    Needle::Said {
                        needle,
                        case_sensitive: true,
                        ..
                    } => literal_ranges(&text.text, needle, room),
                    Needle::Said { needle, .. } => folded_ranges(&text.text, needle, room),
                    Needle::Strings(names) => {
                        let job = self.job(&text.text);
                        names
                            .iter()
                            .flat_map(|name| {
                                self.policy.bank().sequence(&job, *name, &text.text, None)
                            })
                            .collect()
                    }
                    Needle::Regex(pattern, nocase) => {
                        let job = self.job(&text.text);
                        self.policy
                            .bank()
                            .tilde_ranges(&job, pattern, *nocase, &text.text)
                    }
                };
                // A search the pass's stop ended places no spans; the mark stays, so the
                // pass's next computed value takes the stop (S-H-33).
                if interrupt::interrupted() {
                    return None;
                }
                ranges.sort_unstable();
                ranges.dedup();
                ranges.retain(|(start, end)| start != end);
                // Only the ranges the bound can keep are placed.
                ranges.truncate(MAX_SPANS - spans.len());
                let Some(placed) = self.placed(&text, ranges) else {
                    continue;
                };
                for span in placed {
                    if span.field.chars().count() > MAX_SPAN_FIELD
                        || span.end_field.chars().count() > MAX_SPAN_FIELD
                    {
                        continue;
                    }
                    spans.push(span.to_json());
                    if spans.len() == MAX_SPANS {
                        return Some(spans);
                    }
                }
            }
            if subject.is_none() {
                // A conversation function reads the conversation, not the candidate.
                break;
            }
        }
        // An atom whose matches no span can name has none (S-G-37).
        (!spans.is_empty()).then_some(spans)
    }

    /// What a matched atom's spans are matches of, and the text it searches (`None` for a
    /// conversation function, which searches its surface): a `contains` literal or a
    /// `contains_any` list, declared strings tested or counted in a comparison, a `~` regex,
    /// or the text of `user_said` and `assistant_said`.
    fn needle(&self, atom: NodeId) -> Option<(Needle, Option<NodeId>)> {
        let ir = self.policy.ir();
        let node = ir.node(atom);
        match &node.op {
            Op::Contains => match &ir.node(node.children[1]).op {
                Op::Text(needle) if !needle.is_empty() => Some((
                    Needle::Literals(vec![needle.clone()]),
                    Some(node.children[0]),
                )),
                _ => None,
            },
            Op::Or => {
                let (subject, needles) = contains_any(self.policy, atom)?;
                let needles = needles.into_iter().filter(|n| !n.is_empty()).collect();
                Some((Needle::Literals(needles), Some(subject)))
            }
            Op::Pattern {
                strings,
                read: PatternRead::Test,
                ..
            } => Some((
                Needle::Strings(strings.clone()),
                node.children.first().copied(),
            )),
            Op::Regex { pattern, nocase } => Some((
                Needle::Regex(pattern.clone(), *nocase),
                Some(node.children[0]),
            )),
            Op::Compare(_) => {
                node.children
                    .iter()
                    .find_map(|side| match quantity(self.policy, *side)? {
                        Quantity::Count { text, strings } => {
                            Some((Needle::Strings(strings.distinct.into()), Some(text)))
                        }
                        Quantity::Position { .. } | Quantity::Length(_) => None,
                    })
            }
            Op::Call(function @ ("function:user_said" | "function:assistant_said")) => {
                let Op::Text(needle) = &ir.node(node.children[0]).op else {
                    return None;
                };
                let case_sensitive = matches!(ir.node(node.children[1]).op, Op::Bool(true));
                let surface = if *function == "function:user_said" {
                    Surface::UserMessages
                } else {
                    Surface::AssistantMessages
                };
                (!needle.is_empty()).then(|| {
                    (
                        Needle::Said {
                            needle: needle.clone(),
                            case_sensitive,
                            surface,
                        },
                        None,
                    )
                })
            }
            _ => None,
        }
    }

    /// A model atom's results: the model operation the atom reads, its value and, for a
    /// comparison, the compared side's value, operator and bound, read at the first
    /// candidates it has a value at, from the record alone (S-G-37, S-E-23). A refusal the
    /// atom handles (`refused`, `if_refused`) is listed with its reason and check.
    fn model_results(
        &mut self,
        site: &Site,
        candidates: &[Candidate],
        held: bool,
    ) -> Option<Vec<ModelEvidence>> {
        let ir = self.policy.ir();
        let model = first_model(self.policy, site.atom);
        let chunk = self.chunk_check_of(site);
        if let Some(check) = &chunk
            && (model.is_some() || !check.is_split(ir))
        {
            return self.chunk_result(site, check);
        }
        let local = model.is_none() && has_sliced_pattern(ir, site.atom);
        if model.is_none() && !local {
            return Some(match ir.node(site.atom).op {
                Op::CallRule(member) => self.called_results(site, candidates, member),
                _ => self
                    .collection_results(site, candidates, held)
                    .into_iter()
                    .collect(),
            });
        }
        let results = self.with_settled_only(true, |this| {
            let mut results = Vec::new();
            let supporting = site.scope.is_some()
                && candidates
                    .iter()
                    .any(|candidate| candidate.settled && matches!(candidate.value, Some(K::T)));
            for candidate in candidates {
                if results.len() == MAX_EXCERPTS {
                    break;
                }
                if (supporting && !candidate.settled)
                    || !matches!(candidate.value, Some(K::T | K::F | K::U(_)))
                {
                    continue;
                }
                let Some(mut env) = this.site_env(site) else {
                    break;
                };
                env.extend(candidate.item.clone());
                let result = if let Some(model) = model {
                    this.model_candidate(site, candidate, model, chunk.as_ref(), &mut env)
                } else {
                    this.sliced_pattern_candidate(site, candidate, &mut env)
                };
                let Some(result) = result else {
                    continue;
                };
                if !results.contains(&result) {
                    results.push(result);
                }
            }
            results
        });
        Some(results)
    }

    /// A local membership test or comparison of a sliced-text position. The slice has no
    /// input span, but the enclosing event and the operands still explain the assertion.
    fn sliced_pattern_candidate(
        &mut self,
        site: &Site,
        candidate: &Candidate,
        env: &mut Vec<Value>,
    ) -> Option<ModelEvidence> {
        let node = self.policy.ir().node(site.atom);
        let matched = match candidate.value {
            Some(K::T) => true,
            Some(K::F) => false,
            _ => return None,
        };
        let ir = self.policy.ir();
        let operand = |run: &mut Self, child, env: &mut Vec<Value>| {
            run.value(child, env)
                .map_or(J::Null, |value| scalar(&value))
        };
        let (expression_value, operator, threshold) = match &node.op {
            Op::Compare(op) => (
                operand(self, node.children[0], env),
                compare_text(*op),
                operand(self, node.children[1], env),
            ),
            Op::Pattern { strings, .. } => {
                let [string] = strings.as_ref() else {
                    return None;
                };
                (
                    J::String(pattern_operand(ir.pattern(*string))),
                    "in",
                    operand(self, node.children[0], env),
                )
            }
            _ => return None,
        };
        let source_path = candidate
            .item
            .as_ref()
            .and_then(|item| self.step(item))
            .or_else(|| {
                let event = unique_indexed_event(ir, site.atom)?;
                self.value(event, env)
                    .ok()
                    .and_then(|item| self.step(&item))
            })
            .map(|step| step.path);
        Some(ModelEvidence {
            operation: "model_expression".to_owned(),
            models: Vec::new(),
            arguments: self.parameter_arguments(site.atom, env),
            chars_dropped: 0,
            expression_value,
            operator: Some(operator),
            threshold,
            matched,
            refusals: Vec::new(),
            score_summary: None,
            input_span: None,
            source_path,
            note: None,
        })
    }

    /// The settled result of an atom at one candidate.
    fn model_candidate(
        &mut self,
        site: &Site,
        candidate: &Candidate,
        model: NodeId,
        chunk: Option<&ChunkCheck>,
        env: &mut Vec<Value>,
    ) -> Option<ModelEvidence> {
        let ir = self.policy.ir();
        let score = self.score_source([site.atom], env);
        let model = score.unwrap_or(model);
        let Op::Model { alias, operation } = &ir.node(model).op else {
            unreachable!("a model operation was selected");
        };
        let operation = operation.rsplit('.').next().unwrap_or(operation).to_owned();
        let node = ir.node(site.atom);
        // A comparison's side that reads the model, its other side, and its operator written
        // with the model side on the left.
        let compared = match &node.op {
            Op::Compare(op) => node
                .children
                .iter()
                .position(|child| contains_node(self.policy, *child, model))
                .map(|side| {
                    (
                        node.children[side],
                        node.children[1 - side],
                        oriented_text(*op, side == 0),
                    )
                }),
            _ => None,
        };
        let read = self.value(model, env);
        let mut refusals = Vec::new();
        if let Ok(Value::Refused(refusal)) = &read {
            refusals.push(Refused {
                model: excerpt(alias),
                operation: operation.clone(),
                reason: refusal.reason(),
                check: refusal.check(),
            });
        }
        let (expression, threshold, operator) = match compared {
            Some((operand, other, operator)) => (
                self.value(operand, env),
                self.value(other, env)
                    .map_or(J::Null, |value| scalar(&value)),
                Some(operator),
            ),
            None => (read.clone(), J::Null, None),
        };
        let expression_value = match &expression {
            Ok(Value::Refused(_)) => J::Null,
            Ok(value) => scalar(value),
            // A model value the verdict did not compute is no result.
            Err(_) if read.is_err() => return None,
            Err(_) => J::Null,
        };
        let input_span = chunk
            .and_then(|check| self.bound_window_span(check, model, env))
            .or_else(|| self.model_input(model, env));
        let score_summary = compared
            .and_then(|(operand, _, _)| counted_windows(ir, operand))
            .and_then(|check| self.read_chunks(&check, env))
            .map(|read| {
                let mut summary = read.summary;
                summary.deciding = None;
                Arc::new(summary)
            });
        let (arguments, chars_dropped) = self.model_arguments(model, env);
        Some(ModelEvidence {
            operation,
            models: vec![excerpt(alias)],
            arguments,
            chars_dropped,
            expression_value,
            operator,
            threshold,
            matched: matches!(candidate.value, Some(K::T)),
            refusals,
            score_summary,
            input_span,
            source_path: candidate
                .item
                .as_ref()
                .and_then(|item| self.step(item))
                .map(|step| step.path),
            note: score.filter(|_| self.score_notes.is_some()).map(|score| {
                self.score_note(score, env)
                    .as_deref()
                    .cloned()
                    .unwrap_or_default()
            }),
        })
    }

    /// A called rule reads its own frame. Project its settled atoms inside that frame,
    /// then attach the results to the caller's atom.
    fn called_results(
        &mut self,
        site: &Site,
        candidates: &[Candidate],
        member: usize,
    ) -> Vec<ModelEvidence> {
        let shape = Shape::of_with_plan(self.policy, self.plan, member);
        let sites: Vec<_> = shape
            .sites
            .iter()
            .filter(|site| {
                matches!(self.policy.ir().node(site.atom).op, Op::CallRule(_))
                    || first_model(self.policy, site.atom).is_some()
                    || has_sliced_pattern(self.policy.ir(), site.atom)
                    || self.observed_collection(site).is_some()
            })
            .collect();
        if sites.is_empty() {
            return Vec::new();
        }
        let argument = self.policy.ir().node(site.atom).children[0];
        let mut results = self.with_settled_only(true, |this| {
            let outer = this.frame;
            let mut results = Vec::new();
            let mut checked = HashSet::new();
            for candidate in candidates {
                if !matches!(candidate.value, Some(K::T | K::F)) {
                    continue;
                }
                let Some(mut env) = this.site_env(site) else {
                    break;
                };
                env.extend(candidate.item.clone());
                let Ok(frame) = this
                    .value(argument, &mut env)
                    .and_then(|v| this.call_frame(&v))
                else {
                    continue;
                };
                let frame = this.scan.frame_index(frame);
                if !checked.insert(frame) {
                    continue;
                }
                let timeline = this.timeline_view.take();
                this.outside_capture(|run| {
                    if run.enter_call_frame(member, frame).is_ok() {
                        for child in &sites {
                            if let Some(reads) = run.candidates_of(child, false) {
                                let held =
                                    reads.iter().any(|read| matches!(read.value, Some(K::T)));
                                results.extend(
                                    run.model_results(child, &reads, held).unwrap_or_default(),
                                );
                            }
                            if results.len() >= MAX_EXCERPTS {
                                break;
                            }
                        }
                    }
                });
                this.timeline_view = timeline;
                this.frame = outer;
                if results.len() >= MAX_EXCERPTS {
                    break;
                }
            }
            results
        });
        results.truncate(MAX_EXCERPTS);
        results
    }

    /// A pure check can observe a derived message collection or the input of a span search.
    fn collection_results(
        &mut self,
        site: &Site,
        candidates: &[Candidate],
        mut held: bool,
    ) -> Option<ModelEvidence> {
        let ir = self.policy.ir();
        let mut env = self.site_env(site)?;
        if !candidates
            .iter()
            .any(|read| matches!(read.value, Some(K::T | K::F)))
        {
            return None;
        }
        let (input, operation) = self.observed_collection(site)?;
        let (value, matched_override) = self.with_settled_only(true, |this| {
            let value = this.value(input, &mut env);
            let matched = if operation == "messages"
                && let Some(&quantifier) = site
                    .ancestors
                    .iter()
                    .rev()
                    .find(|&&id| matches!(ir.node(id).op, Op::Quantifier(_)))
            {
                known_bool(Some(&this.truth(quantifier, &mut env)))
            } else {
                None
            };
            (value, matched)
        });
        if let Some(matched) = matched_override {
            held = matched;
        }
        let value = value.ok()?;
        if !is_messages(&value) {
            return None;
        }
        let items = items(&value).ok()?;
        if operation == "messages"
            && !items
                .iter()
                .any(|item| matches!(item, Value::Built(built) if !built.is_cut()))
        {
            return None;
        }
        let span = self.input_span(&items).ok()?;
        Some(ModelEvidence {
            operation: operation.to_owned(),
            models: Vec::new(),
            arguments: Vec::new(),
            chars_dropped: 0,
            expression_value: J::Null,
            operator: None,
            threshold: J::Null,
            matched: held,
            refusals: Vec::new(),
            input_span: None,
            source_path: None,
            note: None,
            score_summary: Some(Arc::new(ChunkSummary {
                chunks: vec![ChunkRecord {
                    context: None,
                    pieces: span.pieces,
                    constructed: span.constructed,
                    outcome: Some(held),
                    value: None,
                    refused: false,
                    window: None,
                    note: None,
                }],
                deciding: None,
                windows: None,
                tokens_dropped: None,
                reasons: false,
            })),
        })
    }

    fn observed_collection(&self, site: &Site) -> Option<(NodeId, &'static str)> {
        let ir = self.policy.ir();
        if let Some(scope) = site.scope
            && matches!(ir.node(scope).ty.item(), Some(Ty::Message(_)))
            && !matches!(ir.node(scope).op, Op::Surface(_))
        {
            return Some((scope, "messages"));
        }
        let mut stack = vec![site.atom];
        let mut seen = HashSet::new();
        while let Some(at) = stack.pop() {
            if !seen.insert(at) {
                continue;
            }
            let node = ir.node(at);
            if matches!(
                node.op,
                Op::Pattern {
                    read: PatternRead::Spans,
                    ..
                }
            ) {
                return Some((node.children[0], "spans"));
            }
            if !matches!(node.op, Op::Quantifier(_) | Op::Filter | Op::Map) {
                stack.extend(node.children.iter().rev().copied());
            }
        }
        None
    }

    /// Project model arguments and the trim's recorded measurements. A score policy that
    /// reads the conversation has no argument in the explanation.
    pub(super) fn model_arguments(
        &mut self,
        model: NodeId,
        env: &mut Vec<Value>,
    ) -> (Vec<(Cow<'static, str>, J)>, usize) {
        let call = self.policy.ir().node(model);
        let Op::Model { operation, .. } = call.op else {
            return (Vec::new(), 0);
        };
        let mut arguments = self.parameter_arguments(model, env);
        let mut chars_dropped = 0;
        if let Ok(Some((trimmed_for, details))) = self.model_trim_details(model, env) {
            arguments.extend([
                ("trimmed_for".into(), J::from(trimmed_for)),
                ("max_input_tokens".into(), J::from(details.limit)),
                ("messages_dropped".into(), J::from(details.messages_dropped)),
            ]);
            chars_dropped = details.chars_dropped;
        } else if operation == crate::foundation::ir::SPLIT {
            let mut argument = |run: &mut Self, at: usize| {
                call.children
                    .get(at)
                    .and_then(|&id| run.value(id, env).ok())
            };
            if let Some(size) = argument(self, 1) {
                arguments.push(("max_input_tokens".into(), scalar(&size)));
            }
            let overlap = argument(self, 2).filter(|value| !value.is_null());
            arguments.push((
                "overlap".into(),
                overlap.as_ref().map_or(J::from(0), scalar),
            ));
            let context = argument(self, 3).is_some_and(|value| !value.is_null());
            arguments.push(("context_supplied".into(), J::Bool(context)));
            for (at, name) in [(4, "from"), (5, "cut_keep")] {
                if let Some(value) = argument(self, at).filter(|value| !value.is_null()) {
                    arguments.push((name.into(), scalar(&value)));
                }
            }
        }
        if operation == "compiler_form:model.spans"
            && let Op::Model { alias, .. } = &call.op
            && self.renders_spans(alias)
            && let Some(tokens) = self.policy.tokens().get(alias)
            && let Some(builder) = &tokens.spans_builder
            && let Some(keep) = call.span_suffix(self.policy.ir())
            && let Some(&input) = call.children.first()
            && let Ok(input) = self.value(input, env)
            && let Ok(Some(rendering)) =
                self.span_rendering(alias, builder, tokens, &input, Some(keep))
        {
            chars_dropped += rendering.dropped;
        }
        if operation == "compiler_form:model.score" {
            let constitution = match &self.policy.ir().node(call.children[1]).op {
                Op::Text(text) => Some(excerpt(text)),
                Op::TextRef(name) => Some(format!("text_ref:{}", excerpt(name))),
                Op::Param(name) => match self.params.get(name) {
                    Some(Value::Text(text)) => {
                        Some(format!("sha256:{}", sha256_hex(text.text.as_bytes())))
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some(constitution) = constitution {
                arguments.push(("constitution".into(), J::String(constitution)));
            }
        }
        let operation = operation.rsplit('.').next().unwrap_or(operation);
        if !matches!(operation, "split" | "char_windows" | "token_windows")
            && let Some(at) = crate::providers::request::tools_position(operation)
        {
            let supplied = call
                .children
                .get(at + 1)
                .is_some_and(|&id| !matches!(self.policy.ir().node(id).op, Op::Null));
            arguments.push(("tools_supplied".into(), J::Bool(supplied)));
        }
        (arguments, chars_dropped)
    }

    fn parameter_arguments(
        &mut self,
        node: NodeId,
        env: &mut Vec<Value>,
    ) -> Vec<(Cow<'static, str>, J)> {
        let mut parameters = Vec::new();
        self.read_model_parameters(node, env, &mut HashSet::new(), &mut parameters);
        parameters
            .into_iter()
            .filter_map(|id| {
                let Op::Param(name) = &self.policy.ir().node(id).op else {
                    return None;
                };
                let value = match self.params.get(name)? {
                    Value::Text(text) => {
                        J::String(format!("sha256:{}", sha256_hex(text.text.as_bytes())))
                    }
                    value => scalar(value),
                };
                Some((format!("parameter:{name}").into(), value))
            })
            .collect()
    }

    /// Follow the settled input's branches and bindings to find the parameters it read.
    /// Reading an existing collection shares its items and never sends a model call.
    #[allow(
        clippy::mutable_key_type,
        reason = "MemoKey hashes immutable Value content; SharedText's OnceLock is a lazy digest cache"
    )]
    fn read_model_parameters(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
        seen: &mut HashSet<MemoKey>,
        found: &mut Vec<NodeId>,
    ) {
        if !self.plan.reads_param[id.index()] || !seen.insert(self.key(id, env)) {
            return;
        }
        let node = self.policy.ir().node(id);
        match node.op {
            Op::Param(_) => {
                if !found.contains(&id) {
                    found.push(id);
                }
            }
            Op::Cond => {
                let test = node.children[0];
                self.read_model_parameters(test, env, seen, found);
                match self.truth(test, env) {
                    K::T => self.read_model_parameters(node.children[1], env, seen, found),
                    K::F => self.read_model_parameters(node.children[2], env, seen, found),
                    _ => {}
                }
            }
            Op::Call("compiler_form:if_refused") => {
                let call = node.children[0];
                self.read_model_parameters(call, env, seen, found);
                let fallback = node.children[1];
                if self.plan.reads_param[fallback.index()] && is_refused(&self.value(call, env)) {
                    self.read_model_parameters(fallback, env, seen, found);
                }
            }
            Op::And | Op::Or => {
                let decides = matches!(node.op, Op::Or);
                let order = self.reported_fold_order(id, env);
                for child in order.iter().map(|&at| node.children[at]) {
                    self.read_model_parameters(child, env, seen, found);
                    if known_bool(Some(&self.truth(child, env))) == Some(decides) {
                        break;
                    }
                }
            }
            Op::Filter | Op::Map | Op::Quantifier(_) => {
                let collection = node.children[0];
                self.read_model_parameters(collection, env, seen, found);
                let body = node.children[1];
                let test = node.children.get(2).copied();
                if (self.plan.reads_param[body.index()]
                    || test.is_some_and(|test| self.plan.reads_param[test.index()]))
                    && let Ok(items) = self.value(collection, env).and_then(|value| items(&value))
                {
                    for item in &*items {
                        env.push(item.clone());
                        let kept = test.is_none_or(|test| {
                            self.read_model_parameters(test, env, seen, found);
                            matches!(self.truth(test, env), K::T)
                        });
                        if kept {
                            self.read_model_parameters(body, env, seen, found);
                        }
                        let decided = match node.op {
                            Op::Quantifier(Every::Any) => matches!(self.truth(body, env), K::T),
                            Op::Quantifier(Every::All) => matches!(self.truth(body, env), K::F),
                            _ => false,
                        };
                        env.pop();
                        if decided {
                            break;
                        }
                    }
                }
            }
            _ => {
                for &child in &node.children {
                    self.read_model_parameters(child, env, seen, found);
                }
            }
        }
    }

    /// The check of chunks whose test atom `site` is part of: the quantifier over the
    /// site's collection, when it reads a split's chunks.
    fn chunk_check_of(&self, site: &Site) -> Option<ChunkCheck> {
        let scope = site.scope?;
        site.ancestors
            .iter()
            .rev()
            .find_map(|&id| chunk_check(self.policy.ir(), id).filter(|check| check.chunks == scope))
    }

    /// The one result of check of chunks `check` (S-G-37), if any: its split, each chunk's
    /// outcome, score and place, and the deciding chunk's score as its value. `None` while a
    /// chunk the verdict left unread waits on a call: the evidence lists every chunk.
    fn chunk_result(&mut self, site: &Site, check: &ChunkCheck) -> Option<Vec<ModelEvidence>> {
        let Some(mut env) = self.site_env(site) else {
            return Some(Vec::new());
        };
        let matched = matches!(self.truth(check.node, &mut env), K::T);
        let Some(read) = self.read_chunks(check, &mut env) else {
            return Some(Vec::new());
        };
        if read.pending {
            return None;
        }
        let Op::Model { operation, .. } = &self.policy.ir().node(check.cut).op else {
            unreachable!("a check of chunks cuts with a model");
        };
        let input_span = read
            .summary
            .deciding
            .filter(|_| read.summary.windows.is_some())
            .map(|at| {
                let chunk = &read.summary.chunks[at];
                crate::eval::evidence::InputSpan {
                    pieces: chunk.pieces.clone(),
                    constructed: chunk.constructed,
                }
            });
        let expression_value = read.value();
        Some(vec![ModelEvidence {
            operation: operation.rsplit('.').next().unwrap_or(operation).to_owned(),
            models: read.models,
            arguments: read.arguments,
            chars_dropped: 0,
            expression_value,
            operator: read.operator,
            threshold: read.threshold,
            matched,
            refusals: read.refusals,
            score_summary: Some(Arc::new(read.summary)),
            input_span,
            source_path: None,
            note: None,
        }])
    }

    /// The question an atom asks, such as `user_messages.content contains_any ["a"]`: its
    /// surface in place of its binder, in the vocabulary Quarry's explanations use.
    pub(crate) fn describe(&self, site: &Site) -> String {
        describe(self.policy, site, true)
    }
}

fn tool_outcome(value: Option<bool>) -> &'static str {
    match value {
        Some(true) => "evaluated_true",
        Some(false) => "evaluated_false",
        None => "skipped",
    }
}

/// Select the tool body's determining branches from the values the verdict recorded.
fn tool_proof(
    policy: &Policy,
    id: NodeId,
    held: bool,
    negated: bool,
    reads: &HashMap<NodeId, bool>,
    proof: &mut HashSet<(NodeId, bool)>,
) {
    if reads.get(&id) != Some(&held) || !proof.insert((id, negated)) {
        return;
    }
    let node = policy.ir().node(id);
    match node.op {
        Op::Not => tool_proof(policy, node.children[0], !held, !negated, reads, proof),
        Op::Cond => {
            let test = node.children[0];
            if let Some(&value) = reads.get(&test) {
                tool_proof(policy, test, value, negated, reads, proof);
                tool_proof(
                    policy,
                    node.children[if value { 1 } else { 2 }],
                    held,
                    negated,
                    reads,
                    proof,
                );
            }
        }
        Op::And | Op::Or | Op::AtLeast(_) => {
            let need = match node.op {
                Op::And | Op::AtLeast(AtLeast::All) => {
                    if held {
                        node.children.len()
                    } else {
                        1
                    }
                }
                Op::Or => {
                    if held {
                        1
                    } else {
                        node.children.len()
                    }
                }
                Op::AtLeast(AtLeast::Count(need)) => {
                    let need = usize::try_from(need).unwrap_or(usize::MAX);
                    if held {
                        need
                    } else {
                        node.children.len().saturating_add(1).saturating_sub(need)
                    }
                }
                _ => unreachable!(),
            };
            for &child in node
                .children
                .iter()
                .filter(|child| reads.get(child) == Some(&held))
                .take(need)
            {
                tool_proof(policy, child, held, negated, reads, proof);
            }
        }
        _ => {}
    }
}

/// A trace and its source graph hash the full question. Evidence renders it separately,
/// hiding the text and predicates inside a join. When a shared DAG exceeds the render budget,
/// incorporate the full untruncated Merkle digest of the IR subgraph so distinct checks never
/// collide on the truncated rendering.
fn site_id(policy: &Policy, site: &Site) -> String {
    let (question, truncated) = describe_checked(policy, site, false);
    if truncated {
        let domain: Vec<NodeId> = site.scope.into_iter().collect();
        let digest = dag_digest(policy, site.atom, &domain);
        atom_id(&format!("{question}\0dag:{}", hex_digest(&digest)))
    } else {
        atom_id(&question)
    }
}

/// Each decision tree check's node ID by the node it is.
fn check_ids(checks: &[Check]) -> HashMap<NodeId, &str> {
    checks
        .iter()
        .map(|check| (check.node, check.id.as_str()))
        .collect()
}

/// Apply the same ordering and reporting bounds after normal and interrupted projections.
fn reported_atoms(mut atoms: Vec<AtomEvidence>) -> Evidence {
    let rank = |status: &str| match status {
        "false" => 0,
        "unknown" => 1,
        "no_candidates" => 2,
        _ => 3,
    };
    atoms.sort_by_key(|atom: &AtomEvidence| (rank(atom.status), atom.order));
    let omitted_atoms = atoms.len().saturating_sub(MAX_ATOMS);
    atoms.truncate(MAX_ATOMS);
    let mut model_results: Vec<ModelEvidence> = Vec::new();
    for atom in &atoms {
        for result in &atom.model_results {
            if !model_results.contains(result) {
                model_results.push(result.clone());
            }
        }
    }
    let omitted_model_results = model_results.len().saturating_sub(MAX_MODEL_RESULTS);
    model_results.truncate(MAX_MODEL_RESULTS);
    Evidence {
        atoms,
        omitted_atoms,
        model_results,
        omitted_model_results,
    }
}

/// An atom's evidence before it is read: `unknown`, nothing found.
fn blank(
    policy: &Policy,
    shape: &Shape,
    site: &Site,
    order: usize,
    ids: &HashMap<NodeId, &str>,
) -> AtomEvidence {
    let facts = policy.ir().facts(site.atom);
    let cost = match facts.cost {
        Cost::Pure => "pure",
        Cost::Local if facts.effect => "model",
        Cost::Local => "decode",
        Cost::Finder | Cost::Paid => "llm",
    };
    // The atom's check: the tree check it is, or the nearest one above it (S-G-37).
    let check = std::iter::once(site.atom)
        .chain(site.ancestors.iter().rev().copied())
        .find_map(|id| ids.get(&id).map(|id| (*id).to_owned()));
    AtomEvidence {
        description: describe(policy, site, true),
        status: "unknown",
        reason: None,
        cost,
        true_positions: Vec::new(),
        false_positions: Vec::new(),
        omitted_positions: 0,
        excerpts: Vec::new(),
        candidate_events: 0,
        explored: false,
        note: None,
        source_nodes: shape.source_nodes(site),
        check,
        model_results: Vec::new(),
        spans: None,
        order,
    }
}

/// The question an atom asks, such as `user_messages.content contains_any ["a"]`: its
/// surface in place of its binder, in the vocabulary Quarry's explanations use.
fn describe(policy: &Policy, site: &Site, evidence: bool) -> String {
    describe_checked(policy, site, evidence).0
}

fn describe_checked(policy: &Policy, site: &Site, evidence: bool) -> (String, bool) {
    let ir = policy.ir();
    let node = ir.node(site.atom);
    let domain: Vec<NodeId> = site.scope.into_iter().collect();
    let truncated = std::cell::Cell::new(false);
    let subject = |child: NodeId| {
        let (rendered, cut) = render_value_checked(policy, child, &domain, evidence);
        if cut {
            truncated.set(true);
        }
        rendered
    };
    let text = match &node.op {
        Op::Contains => {
            let needle = ir.node(node.children[1]);
            match &needle.op {
                Op::Text(text) => format!(
                    "{} contains_any [\"{}\"]",
                    subject(node.children[0]),
                    bounded_excerpt_checked(text, 60, &truncated)
                ),
                _ => format!(
                    "{} contains {}",
                    subject(node.children[0]),
                    subject(node.children[1])
                ),
            }
        }
        Op::Or => match contains_any(policy, site.atom) {
            Some((text, needles)) => {
                format!(
                    "{} contains_any {}",
                    subject(text),
                    described_patterns_checked(&needles, &truncated)
                )
            }
            None => subject(site.atom),
        },
        Op::Pattern {
            strings,
            read,
            at_least,
        } => {
            let (patterns, semantics) = string_parts(policy, strings, *at_least);
            let operand = described_patterns_checked(&patterns, &truncated);
            let text = node
                .children
                .first()
                .map_or_else(|| "it".to_owned(), |text| subject(*text));
            match read {
                PatternRead::Test => format!("{text} contains_any {operand}{semantics}"),
                PatternRead::Count => format!("count of {operand} in {text}{semantics}"),
                PatternRead::Position => {
                    format!("match position in {text}: {operand}{semantics}")
                }
                PatternRead::Spans => format!("spans of {operand} in {text}{semantics}"),
            }
        }
        Op::Regex { pattern, nocase } => format!(
            "{} ~ {}{}",
            subject(node.children[0]),
            described_patterns_checked(std::slice::from_ref(pattern), &truncated),
            if *nocase { " (nocase)" } else { "" }
        ),
        Op::Compare(op) => describe_comparison(
            policy,
            *op,
            node.children[0],
            node.children[1],
            &subject,
            &truncated,
        ),
        Op::Member => format!(
            "{} in {}",
            subject(node.children[0]),
            subject(node.children[1])
        ),
        Op::Capture(pattern) => format!(
            "{} captures from {}",
            subject(node.children[0]),
            described_patterns_checked(
                &string_parts(policy, std::slice::from_ref(pattern), None).0,
                &truncated,
            ),
        ),
        Op::Child(member) => format!("rule \"{}\"", policy.declarations()[*member].name),
        Op::Call(function) => conversation_question(ir, function, &node.children, &truncated)
            .unwrap_or_else(|| subject(site.atom)),
        _ => subject(site.atom),
    };
    (text, truncated.get())
}

/// The number `id` a comparison's question writes: an integer literal as Quarry's
/// compiler holds it, the float it rounds to, written whole (`_describe_number`), so the
/// question names the bound the check compares with; any other value as `subject` writes it.
fn compiled_bound(policy: &Policy, id: NodeId, subject: &impl Fn(NodeId) -> String) -> String {
    if let Op::Int(digits) = &policy.ir().node(id).op
        && let Ok(value) = digits.parse::<f64>()
        && value.is_finite()
    {
        // `+ 0.0` writes a negative zero as Python's `int()` does, `0`.
        return format!("{:.0}", value + 0.0);
    }
    subject(id)
}

/// A comparison as Quarry's explanations ask it: a count of declared strings (a
/// sum of counts of one text included) as `count of [...] in T`, match positions (and
/// their difference) as `match position in T: "a" vs "b"`, the length of a text as
/// `length(T)` and of a collection as `count(C)`, written with the counted side first.
fn describe_comparison(
    policy: &Policy,
    op: Compare,
    left: NodeId,
    right: NodeId,
    subject: &impl Fn(NodeId) -> String,
    truncated: &std::cell::Cell<bool>,
) -> String {
    let (counted, other, op) = match (quantity(policy, left), quantity(policy, right)) {
        (
            Some(Quantity::Position { text, strings }),
            Some(Quantity::Position {
                text: other,
                strings: after,
            }),
        ) => {
            let distinct: Vec<_> = strings
                .distinct
                .iter()
                .chain(after.distinct.iter())
                .copied()
                .collect();
            let semantics = string_parts(policy, &distinct, None).1;
            if text == other {
                if strings.total_patterns.saturating_add(after.total_patterns)
                    > MAX_DESCRIBED_PATTERNS
                {
                    truncated.set(true);
                }
                let operands = position_operands_checked(
                    policy,
                    strings.prefix.iter().chain(after.prefix.iter()),
                    truncated,
                );
                return format!(
                    "match position in {}: {operands} {}{semantics}",
                    subject(text),
                    compare_text(op)
                );
            }
            if strings.total_patterns > MAX_DESCRIBED_PATTERNS
                || after.total_patterns > MAX_DESCRIBED_PATTERNS
            {
                truncated.set(true);
            }
            // Matches in two texts: each operand names the text it is searched in.
            return format!(
                "match position: {} in {} vs {} in {} {}{semantics}",
                position_operands_checked(policy, strings.prefix.iter(), truncated),
                subject(text),
                position_operands_checked(policy, after.prefix.iter(), truncated),
                subject(other),
                compare_text(op)
            );
        }
        (Some(quantity), _) => (quantity, right, compare_text(op)),
        (None, Some(quantity)) => (quantity, left, oriented_text(op, false)),
        (None, None) => {
            let left_text = match (
                &policy.ir().node(left).op,
                policy.ir().node(left).children.first(),
            ) {
                (Op::Call("compiler_form:len"), Some(inner)) => {
                    format!("count({})", subject(*inner))
                }
                _ => subject(left),
            };
            return format!(
                "{left_text} {} {}",
                compare_text(op),
                compiled_bound(policy, right, subject)
            );
        }
    };
    let bound = compiled_bound(policy, other, subject);
    match counted {
        Quantity::Count { text, strings } => {
            let (patterns, _) = string_parts(policy, &strings.prefix, None);
            let (_, semantics) = string_parts(policy, &strings.distinct, None);
            format!(
                "count of {} in {} {op} {bound}{semantics}",
                described_patterns_with_total_checked(&patterns, strings.total_patterns, truncated),
                subject(text)
            )
        }
        Quantity::Position { text, strings } => {
            if strings.total_patterns > MAX_DESCRIBED_PATTERNS {
                truncated.set(true);
            }
            format!(
                "match position in {}: {} {op} {bound}{}",
                subject(text),
                position_operands_checked(policy, strings.prefix.iter(), truncated),
                string_parts(policy, &strings.distinct, None).1
            )
        }
        Quantity::Length(text) => format!("length({}) {op} {bound}", subject(text)),
    }
}

/// A conversation function's question in the words of the test it stands for, as
/// Quarry's explanations ask it: `user_said("x")` is
/// `user_messages.content contains_any ["x"] (nocase)`, `called_tool("x")` is
/// `tool_calls.name = "x"` and `has_tool("x")` is `tools.name = "x"`.
fn conversation_question(
    ir: &crate::foundation::ir::Ir,
    function: &str,
    arguments: &[NodeId],
    truncated: &std::cell::Cell<bool>,
) -> Option<String> {
    let Op::Text(text) = &ir.node(*arguments.first()?).op else {
        return None;
    };
    let text = bounded_excerpt_checked(text, 60, truncated);
    let said = |surface: &str| {
        let case_sensitive = arguments
            .get(1)
            .is_some_and(|flag| matches!(ir.node(*flag).op, Op::Bool(true)));
        let nocase = if case_sensitive { "" } else { " (nocase)" };
        format!("{surface}.content contains_any [\"{text}\"]{nocase}")
    };
    match function {
        "function:user_said" => Some(said("user_messages")),
        "function:assistant_said" => Some(said("assistant_messages")),
        "function:called_tool" => Some(format!("tool_calls.name = \"{text}\"")),
        "function:has_tool" => Some(format!("tools.name = \"{text}\"")),
        _ => None,
    }
}

/// Compact representation of pattern operands in a [`Quantity`] arithmetic expression:
/// retains exact left-to-right operand order and multiplicity for the displayed prefix (up to
/// `MAX_DESCRIBED_PATTERNS` items) and saturating total pattern count, while keeping distinct
/// `PatternId`s for evidence highlighting and modifier flags.
struct QuantityStrings {
    prefix: Vec<crate::foundation::ir::PatternId>,
    total_patterns: usize,
    distinct: Vec<crate::foundation::ir::PatternId>,
}

/// Fixed-size per-node summary computed in post-order without cloning growing pattern sets:
/// `prefix` holds at most `MAX_DESCRIBED_PATTERNS` items so every node combine is O(1).
#[derive(Clone)]
struct QuantityPrefix {
    prefix: Vec<crate::foundation::ir::PatternId>,
    prefix_items: usize,
    total_patterns: usize,
}

impl QuantityPrefix {
    fn from_count(policy: &Policy, strings: &[crate::foundation::ir::PatternId]) -> Self {
        let mut out = Self {
            prefix: Vec::new(),
            prefix_items: 0,
            total_patterns: 0,
        };
        for &id in strings {
            let count = policy.ir().pattern(id).patterns.len();
            if out.prefix_items < MAX_DESCRIBED_PATTERNS {
                out.prefix.push(id);
                out.prefix_items = out.prefix_items.saturating_add(count);
            }
            out.total_patterns = out.total_patterns.saturating_add(count);
        }
        out
    }

    fn from_position(strings: &[crate::foundation::ir::PatternId]) -> Self {
        let mut out = Self {
            prefix: Vec::new(),
            prefix_items: 0,
            total_patterns: 0,
        };
        for &id in strings {
            if out.prefix_items < MAX_DESCRIBED_PATTERNS {
                out.prefix.push(id);
                out.prefix_items += 1;
            }
            out.total_patterns = out.total_patterns.saturating_add(1);
        }
        out
    }

    fn extend_count(&mut self, policy: &Policy, more: &Self) {
        for &id in &more.prefix {
            if self.prefix_items >= MAX_DESCRIBED_PATTERNS {
                break;
            }
            let count = policy.ir().pattern(id).patterns.len();
            self.prefix.push(id);
            self.prefix_items = self.prefix_items.saturating_add(count);
        }
        self.total_patterns = self.total_patterns.saturating_add(more.total_patterns);
    }

    fn extend_position(&mut self, more: &Self) {
        for &id in &more.prefix {
            if self.prefix_items >= MAX_DESCRIBED_PATTERNS {
                break;
            }
            self.prefix.push(id);
            self.prefix_items += 1;
        }
        self.total_patterns = self.total_patterns.saturating_add(more.total_patterns);
    }
}

#[derive(Clone)]
enum QuantitySummary {
    Count {
        text: NodeId,
        prefix: QuantityPrefix,
    },
    Position {
        text: NodeId,
        prefix: QuantityPrefix,
    },
    Length(NodeId),
}

/// What a compared number counts, when it is one of the forms an explanation names: the
/// matches of declared strings in a text (a sum of counts of one text included), their
/// first match's position (or the difference of two positions in one text), or a text's
/// length.
enum Quantity {
    Count {
        text: NodeId,
        strings: QuantityStrings,
    },
    Position {
        text: NodeId,
        strings: QuantityStrings,
    },
    Length(NodeId),
}

fn quantity_text(policy: &Policy, id: NodeId) -> Option<NodeId> {
    match quantity_summary(policy, id)? {
        QuantitySummary::Count { text, .. }
        | QuantitySummary::Position { text, .. }
        | QuantitySummary::Length(text) => Some(text),
    }
}

fn quantity_summary(policy: &Policy, root: NodeId) -> Option<QuantitySummary> {
    let mut memo: HashMap<NodeId, Option<QuantitySummary>> = HashMap::new();
    let mut stack: Vec<(NodeId, bool)> = vec![(root, false)];
    while let Some((id, expanded)) = stack.pop() {
        if memo.contains_key(&id) {
            continue;
        }
        let node = policy.ir().node(id);
        if !expanded
            && let (
                Op::Arith(crate::foundation::ir::Arith::Add | crate::foundation::ir::Arith::Sub),
                [a, b],
            ) = (&node.op, &node.children[..])
        {
            stack.push((id, true));
            if !memo.contains_key(b) {
                stack.push((*b, false));
            }
            if !memo.contains_key(a) {
                stack.push((*a, false));
            }
            continue;
        }
        let result = match (&node.op, &node.children[..]) {
            (Op::Pattern { strings, read, .. }, [text]) => match read {
                PatternRead::Count => Some(QuantitySummary::Count {
                    text: *text,
                    prefix: QuantityPrefix::from_count(policy, strings),
                }),
                PatternRead::Position => Some(QuantitySummary::Position {
                    text: *text,
                    prefix: QuantityPrefix::from_position(strings),
                }),
                PatternRead::Test | PatternRead::Spans => None,
            },
            (Op::Arith(arith), [a, b]) => match (
                *arith,
                memo.get(a).and_then(Option::as_ref),
                memo.get(b).and_then(Option::as_ref),
            ) {
                (
                    crate::foundation::ir::Arith::Add,
                    Some(QuantitySummary::Count { text, prefix }),
                    Some(QuantitySummary::Count {
                        text: other,
                        prefix: more,
                    }),
                ) if text == other => {
                    let mut combined = prefix.clone();
                    combined.extend_count(policy, more);
                    Some(QuantitySummary::Count {
                        text: *text,
                        prefix: combined,
                    })
                }
                (
                    crate::foundation::ir::Arith::Sub,
                    Some(QuantitySummary::Position { text, prefix }),
                    Some(QuantitySummary::Position {
                        text: other,
                        prefix: more,
                    }),
                ) if text == other => {
                    let mut combined = prefix.clone();
                    combined.extend_position(more);
                    Some(QuantitySummary::Position {
                        text: *text,
                        prefix: combined,
                    })
                }
                _ => None,
            },
            (Op::Call("compiler_form:len"), [text]) if policy.ir().node(*text).ty == Ty::Text => {
                Some(QuantitySummary::Length(*text))
            }
            _ => None,
        };
        memo.insert(id, result);
    }
    memo.remove(&root).flatten()
}

fn collect_distinct_quantity_patterns(
    policy: &Policy,
    root: NodeId,
) -> Vec<crate::foundation::ir::PatternId> {
    let mut distinct: IndexSet<crate::foundation::ir::PatternId> = IndexSet::new();
    let mut visited: HashSet<NodeId> = HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let node = policy.ir().node(id);
        match (&node.op, &node.children[..]) {
            (Op::Pattern { strings, .. }, [_]) => {
                distinct.extend(strings.iter().copied());
            }
            (
                Op::Arith(crate::foundation::ir::Arith::Add | crate::foundation::ir::Arith::Sub),
                [a, b],
            ) => {
                stack.push(*b);
                stack.push(*a);
            }
            _ => {}
        }
    }
    distinct.into_iter().collect()
}

fn quantity(policy: &Policy, id: NodeId) -> Option<Quantity> {
    match quantity_summary(policy, id)? {
        QuantitySummary::Count { text, prefix } => Some(Quantity::Count {
            text,
            strings: QuantityStrings {
                prefix: prefix.prefix,
                total_patterns: prefix.total_patterns,
                distinct: collect_distinct_quantity_patterns(policy, id),
            },
        }),
        QuantitySummary::Position { text, prefix } => Some(Quantity::Position {
            text,
            strings: QuantityStrings {
                prefix: prefix.prefix,
                total_patterns: prefix.total_patterns,
                distinct: collect_distinct_quantity_patterns(policy, id),
            },
        }),
        QuantitySummary::Length(text) => Some(Quantity::Length(text)),
    }
}

/// Match-position operands as Quarry writes them: each string's first pattern,
/// quoted and cut at 40 characters, joined by ` vs `.
fn position_operands_checked<'s>(
    policy: &Policy,
    strings: impl Iterator<Item = &'s crate::foundation::ir::PatternId>,
    truncated: &std::cell::Cell<bool>,
) -> String {
    let mut iter = strings;
    let shown: Vec<String> = iter
        .by_ref()
        .take(MAX_DESCRIBED_PATTERNS)
        .filter_map(|id| policy.ir().pattern(*id).patterns.first())
        .map(|pattern| format!("\"{}\"", bounded_excerpt_checked(pattern, 40, truncated)))
        .collect();
    if iter.next().is_some() {
        truncated.set(true);
    }
    shown.join(" vs ")
}

/// Full untruncated Merkle digest of `(id, domain)` in iterative post-order, visiting each
/// `(NodeId, domain_len)` once so shared DAGs stay linear and distinct checks never collide
/// when `render_value_checked` hits `RENDER_BUDGET`.
fn dag_digest(policy: &Policy, root: NodeId, domain: &[NodeId]) -> [u8; 32] {
    let ir = policy.ir();
    let mut digests: HashMap<(NodeId, usize), [u8; 32]> = HashMap::new();
    let mut stack: Vec<(NodeId, usize, bool)> = vec![(root, domain.len(), false)];
    while let Some((id, dom_len, expanded)) = stack.pop() {
        if digests.contains_key(&(id, dom_len)) {
            continue;
        }
        let node = ir.node(id);
        if !expanded {
            stack.push((id, dom_len, true));
            if let Op::Var(index) = node.op
                && let Some(at) = dom_len.checked_sub(1 + index as usize)
                && !matches!(ir.node(domain[at]).op, Op::Exists)
            {
                let target = domain[at];
                if !digests.contains_key(&(target, at)) {
                    stack.push((target, at, false));
                }
            }
            for &child in node.children.iter().rev() {
                if !digests.contains_key(&(child, dom_len)) {
                    stack.push((child, dom_len, false));
                }
            }
            continue;
        }
        let mut hasher = Sha256::new();
        let flip_compare = matches!(node.op, Op::Compare(_))
            && node.children.len() == 2
            && quantity(policy, node.children[0]).is_none()
            && quantity(policy, node.children[1]).is_some();
        let op = match &node.op {
            Op::Compare(op) if flip_compare => {
                let flipped = match op {
                    Compare::Eq => Compare::Eq,
                    Compare::Ne => Compare::Ne,
                    Compare::Gt => Compare::Lt,
                    Compare::Lt => Compare::Gt,
                    Compare::Ge => Compare::Le,
                    Compare::Le => Compare::Ge,
                };
                format!("{:?}", Op::Compare(flipped))
            }
            Op::Pattern {
                strings,
                read,
                at_least,
            } => {
                let listed: Vec<_> = strings.iter().map(|at| ir.pattern(*at)).collect();
                format!("Pattern({listed:?},{read:?},{at_least:?})")
            }
            Op::Strings(strings) => {
                let listed: Vec<_> = strings.iter().map(|at| ir.pattern(*at)).collect();
                format!("Strings({listed:?})")
            }
            Op::Capture(string) => format!("Capture({:?})", ir.pattern(*string)),
            Op::Child(at) | Op::CallRule(at) | Op::Value(at) => {
                format!("{:?}({:?})", node.op, policy.declarations()[*at].name)
            }
            other => format!("{other:?}"),
        };
        hasher.update((op.len() as u64).to_le_bytes());
        hasher.update(op.as_bytes());
        hasher.update(format!("{:?}", node.ty).as_bytes());
        if let Op::Var(index) = node.op {
            if let Some(at) = dom_len.checked_sub(1 + index as usize) {
                if matches!(ir.node(domain[at]).op, Op::Exists) {
                    hasher.update(b"capture");
                } else {
                    hasher.update(b"bound");
                    hasher.update(digests[&(domain[at], at)]);
                }
            } else {
                hasher.update(b"free");
            }
        }
        if flip_compare {
            hasher.update(digests[&(node.children[1], dom_len)]);
            hasher.update(digests[&(node.children[0], dom_len)]);
        } else {
            for &child in &node.children {
                hasher.update(digests[&(child, dom_len)]);
            }
        }
        let digest: [u8; 32] = hasher.finalize().into();
        digests.insert((id, dom_len), digest);
    }
    digests[&(root, domain.len())]
}

fn hex_digest(bytes: &[u8; 32]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(64);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// The first model operation `id` reads, outside a linked rule.
fn first_model(policy: &Policy, id: NodeId) -> Option<NodeId> {
    let mut stack = vec![id];
    let mut seen = HashSet::new();
    while let Some(at) = stack.pop() {
        if !seen.insert(at) {
            continue;
        }
        let node = policy.ir().node(at);
        if matches!(node.op, Op::Model { .. }) {
            return Some(at);
        }
        stack.extend(node.children.iter().rev().copied());
    }
    None
}

/// Whether `target` is `id` or below it.
fn contains_node(policy: &Policy, id: NodeId, target: NodeId) -> bool {
    let mut stack = vec![id];
    let mut seen = HashSet::new();
    while let Some(at) = stack.pop() {
        if !seen.insert(at) {
            continue;
        }
        if at == target {
            return true;
        }
        stack.extend(policy.ir().node(at).children.iter().copied());
    }
    false
}

/// `op` written with the model side on the left: as authored when `left`, else flipped.
fn oriented_text(op: Compare, left: bool) -> &'static str {
    match (op, left) {
        (Compare::Eq, _) => "=",
        (Compare::Ne, _) => "!=",
        (Compare::Gt, true) | (Compare::Lt, false) => ">",
        (Compare::Lt, true) | (Compare::Gt, false) => "<",
        (Compare::Ge, true) | (Compare::Le, false) => ">=",
        (Compare::Le, true) | (Compare::Ge, false) => "<=",
    }
}

/// A string test's needle: the literals of `contains` or `contains_any`, declared strings, a
/// `~` regex, or the text a conversation function looks for.
enum Needle {
    Literals(Vec<String>),
    Strings(Box<[crate::foundation::ir::PatternId]>),
    Regex(String, bool),
    /// `user_said` or `assistant_said`: the text in the messages of its surface.
    Said {
        needle: String,
        case_sensitive: bool,
        surface: Surface,
    },
}

/// Why an atom is unknown at a candidate (S-G-38): a stop is the pass's budget, a model
/// operation's error its failure, anything else a value the pass did not compute.
fn unknown_reason(fault: &Fault, cost: Cost) -> &'static str {
    if fault.failure_type == FailureType::Unsettled {
        "not_computed"
    } else if fault.is_stop() || fault.failure_type == FailureType::ModelCallLimit {
        "budget_exhausted"
    } else if cost >= Cost::Finder || fault.failure_type == FailureType::ModelRefused {
        "model_failed"
    } else {
        "not_computed"
    }
}

/// An excerpt of a pattern or literal shown in a description: redacted, escaped, cut at
/// `limit` characters.
/// Where `needle` occurs in `text` up to case, as `user_said` matches it (S-D-33): the
/// lowercase needle found in the lowercase text, each match given as the byte range of
/// `text` from the start of the character its first byte lowercases from to the end of the
/// character its last byte does; the first `limit` matches, none for an empty needle.
fn folded_ranges(text: &str, needle: &str, limit: usize) -> Vec<(usize, usize)> {
    let needle = needle.to_lowercase();
    if needle.is_empty() || limit == 0 {
        return Vec::new();
    }
    let lower = text.to_lowercase();
    // The character of `text` each byte of `lower` comes from. A character lowercases to as
    // many bytes alone as in the whole text: the one context rule, a final sigma, swaps two
    // letters of one length.
    let mut origin = Vec::with_capacity(lower.len());
    for (start, character) in text.char_indices() {
        let end = start + character.len_utf8();
        let bytes: usize = character.to_lowercase().map(char::len_utf8).sum();
        origin.extend(std::iter::repeat_n((start, end), bytes));
    }
    if origin.len() != lower.len() {
        return Vec::new();
    }
    literal_ranges(&lower, &needle, limit)
        .into_iter()
        .map(|(start, end)| (origin[start].0, origin[end - 1].1))
        .collect()
}

/// The byte ranges of the first `limit` non-overlapping occurrences of `needle` in `text`,
/// found by the metered literal search: a stop ends the search and marks the thread, which
/// the caller's check reads (S-H-33).
fn literal_ranges(text: &str, needle: &str, limit: usize) -> Vec<(usize, usize)> {
    let mut found = Vec::new();
    if limit == 0 {
        return found;
    }
    let _ = literal::occurrences(text.as_bytes(), needle.as_bytes(), |at| {
        found.push((at, at + needle.len()));
        found.len() < limit
    });
    found
}

fn bounded_excerpt(text: &str, limit: usize) -> String {
    bounded_excerpt_checked(text, limit, &std::cell::Cell::new(false))
}

fn has_sliced_pattern(ir: &Ir, atom: NodeId) -> bool {
    matches!(
        ir.node(atom).op,
        Op::Compare(_)
            | Op::Pattern {
                read: PatternRead::Test,
                at_least: None,
                ..
            }
    ) && reads_sliced_pattern(ir, atom)
}

fn reads_sliced_pattern(ir: &Ir, operand: NodeId) -> bool {
    let mut stack = vec![operand];
    let mut seen = HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = ir.node(id);
        match node.op {
            Op::Arith(_) | Op::Compare(_) => stack.extend(node.children.iter().copied()),
            Op::Cond => stack.extend(node.children[1..].iter().copied()),
            Op::Pattern {
                read: PatternRead::Position | PatternRead::Test,
                ..
            } if matches!(ir.node(node.children[0]).op, Op::Slice(..)) => return true,
            _ => {}
        }
    }
    false
}

/// An unbound atom has an event path when its authored indexes name one event. Only
/// that event is read for the path, even if the comparison selected a different branch.
fn unique_indexed_event(ir: &Ir, atom: NodeId) -> Option<NodeId> {
    let mut pending = vec![atom];
    let mut seen = HashSet::new();
    let mut event = None;
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = ir.node(id);
        if !matches!(node.op, Op::Index(_)) {
            pending.extend(&node.children);
            continue;
        }
        if !matches!(
            node.ty,
            Ty::Message(_) | Ty::ToolCall | Ty::ToolResponse | Ty::SectionItem(_)
        ) || event.is_some_and(|previous| previous != id)
        {
            return None;
        }
        event = Some(id);
    }
    event
}

/// Python projects the declared patterns and encoded modifiers as the left operand of `in`.
fn pattern_operand(pattern: &crate::foundation::ir::Pattern) -> String {
    let mut patterns = pattern.patterns.iter().map(|text| py_repr_str(text));
    let mut tuple = patterns.next().unwrap_or_default();
    if pattern.patterns.len() == 1 {
        tuple.push(',');
    }
    for pattern in patterns {
        tuple.push_str(", ");
        tuple.push_str(&pattern);
    }
    let mut flags: String = [
        pattern.nocase,
        pattern.fullword,
        pattern.base64,
        pattern.regex,
    ]
    .map(|flag| if flag { '1' } else { '0' })
    .into_iter()
    .collect();
    let values = [&pattern.valid, &pattern.before, &pattern.after];
    if values.iter().any(|value| value.is_some()) {
        let values = values.map(|value| {
            let value = J::String(value.clone().unwrap_or_default());
            crate::load::canonical::python_json(&value)
        });
        flags.push('\x1f');
        flags.push('[');
        flags.push_str(&values.join(", "));
        flags.push(']');
    }
    let flags = py_repr_str(&flags);
    excerpt(&format!("(({tuple}), {flags})"))
}

/// A value as a JSON scalar of a model result: a number, a boolean, a redacted text, or
/// null for anything else.
pub(super) fn scalar(value: &Value) -> J {
    match value {
        Value::Bool(value) => J::Bool(*value),
        Value::Int(crate::foundation::numbers::Int::Small(value)) => J::from(*value),
        Value::Int(value) => {
            let text = value.text();
            text.parse::<u64>()
                .map_or_else(|_| J::String(excerpt(&text)), J::from)
        }
        Value::Float(value) => serde_json::Number::from_f64(*value).map_or(J::Null, J::Number),
        Value::PlacedScalar(value, _) => scalar(&value.value()),
        Value::Text(text) => J::String(excerpt(&text.text)),
        _ => J::Null,
    }
}
