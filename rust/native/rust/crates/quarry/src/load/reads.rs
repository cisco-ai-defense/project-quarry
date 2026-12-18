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

//! Compiler facts about which parts of the input a declaration can read.

use std::collections::{BTreeSet, HashSet};

use crate::check::Lowered;
use crate::foundation::ir::{self, Cost, Ir, Node, NodeId, Op, Surface, Ty};
use crate::foundation::span_stream::prunable_span_source;
use crate::transform::messages::MessageEdit;

/// What one declaration reads of the input.
#[derive(Clone, Debug, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent input projections"
)]
pub struct RuleReads {
    /// Model aliases this declaration or a member can ask through.
    pub(crate) model_aliases: BTreeSet<String>,
    /// `messages` or a surface derived from it.
    pub chat: bool,
    /// A message can be consumed as a value or through a field other than its role.
    pub(crate) message_content: bool,
    /// The declaration or a member reads a replacement.
    pub(crate) has_replacement: bool,
    /// `tools`, or a model, which sends them.
    pub tools: bool,
    /// The declared sections, by `namespace.section`.
    pub sections: BTreeSet<String>,
    /// Whether a flow orders a section's items, which reads `timeline` (S-A-34, S-A-35).
    pub timeline: bool,
    /// The flows that order items, each with what can settle it from the static environment
    /// alone, so that the order of its events cannot change the verdict.
    pub orderings: Vec<Ordering>,
    /// The closed reads that name one place from the root, such as `messages[1].content` or
    /// `sandbox.state.mode`, which fail the rule before its condition runs when the place is
    /// unreadable (S-A-40), each with the declaration whose frame it reads: the rule's own, or
    /// that of a child that declares its own `conversation:` (S-F-23).
    pub(crate) explicit: Vec<ExplicitRead>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct ExplicitRead {
    pub frame: usize,
    pub field: NodeId,
    pub exclusion: Option<ArgumentExclusion>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct ArgumentExclusion {
    pub guard: SpanGuard,
    pub owner: NodeId,
}

/// A span predicate whose neutral result leaves a whole call unread.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct SpanGuard {
    pub test: NodeId,
    pub when: bool,
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum SpanRead {
    Source(SpanGuard),
    Argument(ArgumentExclusion),
}

impl RuleReads {
    /// Whether a flow that orders items counts every event of the timeline clock: a bounded
    /// one, whose distances count them (S-C-16, S-C-21), or an `until` with a static
    /// sustained alternative, gated at each of them (S-C-24). Such a rule reads every
    /// declared list section as its clock, as Quarry's `clock_surfaces` do.
    #[must_use]
    pub fn clocked(&self) -> bool {
        self.orderings.iter().any(|ordering| ordering.clocked)
    }
}

/// A flow that orders a section's items (S-A-35).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Ordering {
    /// Whether it counts every event of the timeline clock ([`RuleReads::clocked`]).
    pub clocked: bool,
    /// What settles it from the static environment, when something can.
    pub settle: Option<Settle>,
}

/// The static alternatives that settle a flow, so that no order of its events can change its
/// value: `S after A` (bounded or not) when every static `S` is false (S-C-19), `S until B`
/// when some static sustained `S` holds (S-C-23). A static alternative that reads a binding or
/// a parameter settles nothing.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Settle {
    /// Every node is false.
    AllFalse(Vec<NodeId>),
    /// Some node is true.
    AnyTrue(Vec<NodeId>),
}

const CHAT: [Surface; 8] = [
    Surface::Messages,
    Surface::UserMessages,
    Surface::AssistantMessages,
    Surface::SystemMessages,
    Surface::DeveloperMessages,
    Surface::ToolCalls,
    Surface::ToolResponses,
    Surface::SystemPrompt,
];

fn replacement_sources(ir: &Ir) -> Vec<bool> {
    let mut sources = vec![false; ir.len()];
    let mut readers = vec![Vec::new(); ir.len()];
    let mut edits = Vec::new();
    for (id, node) in ir.nodes() {
        let mut follows = |source: NodeId| readers[source.index()].push(id);
        match &node.op {
            Op::Call(form) if matches!(MessageEdit::builtin(form), Some(MessageEdit::Replace)) => {
                edits.push(id);
            }
            Op::Call(form) if matches!(MessageEdit::builtin(form), Some(MessageEdit::Strip)) => {
                follows(node.children[0]);
            }
            Op::Index(_) | Op::Slice(..) | Op::Filter | Op::Transform(_) => {
                follows(node.children[0]);
            }
            Op::Field(name) if crate::services::conversation::Role::from_view(name).is_some() => {
                follows(node.children[0]);
            }
            Op::Value(member) => {
                if let Some(root) = ir.declaration_root(*member) {
                    follows(root);
                }
            }
            Op::Cond => node.children[1..].iter().copied().for_each(follows),
            _ => {}
        }
    }
    while let Some(edit) = edits.pop() {
        if !std::mem::replace(&mut sources[edit.index()], true) {
            edits.extend_from_slice(&readers[edit.index()]);
        }
    }
    sources
}

/// What declaration `index` of `ir` with the lowered parts `lowered` reads of the input, its
/// members' reads included; an archive's load reads it from the IR at S-F-38 step 3.
pub(crate) fn rule_reads(ir: &Ir, lowered: &[Lowered], index: usize) -> RuleReads {
    let mut memo = vec![None; lowered.len()];
    rule_reads_memo(ir, lowered, index, &mut memo, &replacement_sources(ir)).clone()
}

#[derive(Debug)]
pub(super) struct ReadFacts {
    pub(super) rules: Box<[RuleReads]>,
    pub(super) replacement_sources: Box<[bool]>,
}

impl ReadFacts {
    pub(super) fn new(ir: &Ir, lowered: &[Lowered]) -> Self {
        let sources = replacement_sources(ir);
        Self {
            rules: all_rule_reads(ir, lowered, &sources).into(),
            replacement_sources: sources.into(),
        }
    }
}

fn all_rule_reads(ir: &Ir, lowered: &[Lowered], sources: &[bool]) -> Vec<RuleReads> {
    let mut memo = vec![None; lowered.len()];
    for index in 0..lowered.len() {
        rule_reads_memo(ir, lowered, index, &mut memo, sources);
    }
    memo.into_iter().flatten().collect()
}

fn merge_linked_reads(
    reads: &mut RuleReads,
    linked: &RuleReads,
    all: &[Lowered],
    index: usize,
    member: usize,
    kind: u8,
) {
    // A called rule reads its argument as its conversation (S-F-25): the caller
    // reads the chat only through the argument, walked below.
    reads.chat |= linked.chat && kind != 2;
    reads.message_content |= linked.message_content;
    reads.has_replacement |= linked.has_replacement;
    reads.tools |= linked.tools;
    reads
        .model_aliases
        .extend(linked.model_aliases.iter().cloned());
    reads.sections.extend(linked.sections.iter().cloned());
    reads.timeline |= linked.timeline;
    reads.orderings.extend(linked.orderings.iter().cloned());
    // A child reads its owner's frame (S-F-23, S-F-24), so its explicit root reads
    // fail the owner before its condition runs (S-A-26, S-A-40); a child with its
    // own `conversation:` reads them in that frame.
    if kind == 0 {
        let own = all[member].conversation.is_none();
        reads
            .explicit
            .extend(linked.explicit.iter().copied().map(|mut read| {
                if own && read.frame == member {
                    read.frame = index;
                }
                read
            }));
    }
}

fn rule_reads_memo<'a>(
    ir: &Ir,
    all: &[Lowered],
    index: usize,
    memo: &'a mut [Option<RuleReads>],
    sources: &[bool],
) -> &'a RuleReads {
    if memo[index].is_some() {
        return memo[index].as_ref().expect("checked is_some");
    }
    let mut reads = RuleReads::default();
    let mut seen = BTreeSet::new();
    let mut merged = HashSet::new();
    // Each node with whether a closed read under it is explicit: a read of the condition or of
    // `collect:` is (S-A-40); one of `conversation:`, which builds the frame, is read there.
    let lowered = &all[index];
    reads.message_content = lowered.conversation.is_some()
        || lowered
            .collect
            .is_some_and(|id| carries_message(&ir.node(id).ty));
    let mut stack = vec![(lowered.condition, true, None)];
    stack.extend(lowered.collect.map(|id| (id, true, None)));
    stack.extend(lowered.conversation.map(|id| (id, false, None)));
    while let Some((id, explicit, span)) = stack.pop() {
        if !seen.insert((id, explicit, span)) {
            continue;
        }
        let node = ir.node(id);
        // An operand of `true or x` or `false and x` is never read: the literal decides the
        // fold (S-B-2), as Quarry's compiler folds it away.
        if decided_by_literal(ir, id) {
            continue;
        }
        reads.message_content |= reads_message_content(ir, node);
        reads.has_replacement |= sources[id.index()];
        match &node.op {
            Op::Surface(Surface::Tools) => reads.tools = true,
            Op::Model { alias, .. } => {
                reads.model_aliases.insert(alias.clone());
            }
            Op::Surface(surface) if CHAT.contains(surface) => reads.chat = true,
            Op::Section(name) => {
                reads.sections.insert(name.clone());
            }
            Op::Flow(flow) => flow_reads(ir, id, *flow, &mut reads),
            Op::Call(id) => match *id {
                "function:has_tool" | "function:has_tools" => reads.tools = true,
                "function:user_said"
                | "function:assistant_said"
                | "function:called_tool"
                | "function:count_tool_calls"
                | "function:get_tool_calls"
                | "function:get_tool_responses"
                | "function:has_sequence"
                | "function:call_sequence" => {
                    reads.chat = true;
                    reads.message_content = true;
                }
                _ => {}
            },
            Op::Child(member) | Op::Value(member) | Op::CallRule(member) => {
                let kind = match node.op {
                    Op::Child(_) => 0u8,
                    Op::Value(_) => 1u8,
                    Op::CallRule(_) => 2u8,
                    _ => unreachable!(),
                };
                if merged.insert((*member, kind)) {
                    let linked = rule_reads_memo(ir, all, *member, memo, sources);
                    merge_linked_reads(&mut reads, linked, all, index, *member, kind);
                }
            }
            Op::Field(_) if explicit && ir.facts(id).free.is_empty() && is_rooted(ir, id) => {
                let exclusion = match span {
                    Some(SpanRead::Argument(exclusion)) if exclusion.owner != id => Some(exclusion),
                    _ => None,
                };
                reads.explicit.push(ExplicitRead {
                    frame: index,
                    field: id,
                    exclusion,
                });
            }
            _ => {}
        }
        stack.extend(node.children.iter().enumerate().map(|(position, child)| {
            let next = if explicit {
                span_read(ir, id, position, *child, span)
            } else {
                None
            };
            (*child, explicit, next)
        }));
    }
    reads.explicit.sort();
    reads.explicit.dedup();
    reads.orderings.sort();
    reads.orderings.dedup();
    memo[index].insert(reads)
}

fn carries_message(mut ty: &Ty) -> bool {
    while let Some(item) = ty.item() {
        ty = item;
    }
    matches!(ty, Ty::Message(_) | Ty::ToolResponse)
}

fn reads_message_content(ir: &Ir, node: &Node) -> bool {
    // system_prompt exposes message content as text without a field node.
    matches!(node.op, Op::Surface(Surface::SystemPrompt))
        || node.children.iter().any(|&child| {
            let ty = &ir.node(child).ty;
            carries_message(ty)
                && !match (&node.op, ty) {
                    (Op::Index(_) | Op::Slice(..), Ty::List(_)) => true,
                    (Op::Field(field), Ty::Message(_)) => field == "role",
                    _ => false,
                }
        })
}

fn flow_reads(ir: &Ir, id: NodeId, flow: ir::Flow, reads: &mut RuleReads) {
    // A flow that orders a section's items reads the timeline (S-A-34). A bounded one
    // also reads the chat and every declared list section, whose entries count in its
    // distances (S-C-16); an unbounded one reads them only through its operands.
    if orders_items(ir, id) {
        reads.timeline = true;
        let ordering = ordering(ir, id, flow);
        reads.chat |= ordering.clocked;
        reads.orderings.push(ordering);
    }
    // A static sustained alternative is gated at every event of the clock, including
    // the chat's events (S-C-23, S-C-24).
    reads.chat |= flow == ir::Flow::Until
        && alternatives(ir, ir.node(id).children[0]).any(|alt| is_static(ir, alt));
}

/// Propagates the stream's span exclusion to the argument reads it can skip.
fn span_read(
    ir: &Ir,
    id: NodeId,
    position: usize,
    child: NodeId,
    span: Option<SpanRead>,
) -> Option<SpanRead> {
    let node = ir.node(id);
    match (&node.op, span) {
        (Op::Filter | Op::Quantifier(_), _) if position == 0 => {
            let test = node.children[1];
            prunable_span_source(ir, child).then_some(SpanRead::Source(SpanGuard {
                test,
                when: matches!(node.op, Op::Quantifier(ir::Every::All)),
            }))
        }
        (Op::Call("compiler_form:union"), Some(SpanRead::Source(_))) => span,
        (
            Op::Pattern {
                read: ir::PatternRead::Spans,
                ..
            },
            Some(SpanRead::Source(guard)),
        ) => tool_argument_owner(ir, child)
            .map(|owner| SpanRead::Argument(ArgumentExclusion { guard, owner })),
        (_, Some(SpanRead::Argument(exclusion))) if id != exclusion.owner && position == 0 => span,
        _ => None,
    }
}

/// The call whose arguments provide every text of a field path.
pub(crate) fn tool_argument_owner(ir: &Ir, mut id: NodeId) -> Option<NodeId> {
    loop {
        let node = ir.node(id);
        match &node.op {
            Op::Field(name) => {
                let parent = node.children[0];
                if ir.node(parent).ty == Ty::ToolCall {
                    return matches!(name.as_str(), "arguments" | "raw_arguments")
                        .then_some(parent);
                }
            }
            Op::Index(_) | Op::Slice(..) | Op::Expand => {}
            _ => return None,
        }
        id = node.children[0];
    }
}

/// Whether `id` is an `or` with a `true` operand or an `and` with a `false` one, whose value
/// the literal decides.
pub(crate) fn decided_by_literal(ir: &Ir, id: NodeId) -> bool {
    let node = ir.node(id);
    let decisive = match node.op {
        Op::Or => true,
        Op::And => false,
        _ => return false,
    };
    node.children
        .iter()
        .any(|child| ir.node(*child).op == Op::Bool(decisive))
}

/// The ordering facts of flow `id`, which orders a section's items: whether it counts every
/// event of the clock, and what settles it (Quarry's flow probes: `clock_surfaces`,
/// `static_formula`, `static_sustained`).
fn ordering(ir: &Ir, id: NodeId, flow: ir::Flow) -> Ordering {
    let node = ir.node(id);
    let (left, right): (Vec<NodeId>, Vec<NodeId>) = (
        alternatives(ir, node.children[0]).collect(),
        alternatives(ir, node.children[1]).collect(),
    );
    // A static alternative settles only when the static environment alone gives its value.
    let readable = |alt: &NodeId| {
        let facts = ir.facts(*alt);
        facts.free.is_empty() && facts.cost == Cost::Pure && !reads_param_or_capture(ir, *alt)
    };
    match flow {
        ir::Flow::Before { within, .. } => {
            let clocked = within.is_some() && left.iter().any(|alt| !is_static(ir, *alt));
            // Static later alternatives that all fail settle the flow, whatever its earlier
            // side: a pair with a static earlier side orders no items (Quarry adds no
            // probe for it), and every other pair needs its later side to hold.
            let settle = right
                .iter()
                .all(|alt| is_static(ir, *alt) && readable(alt))
                .then(|| Settle::AllFalse(right.clone()));
            Ordering { clocked, settle }
        }
        ir::Flow::Until => {
            let statics: Vec<NodeId> = left
                .iter()
                .copied()
                .filter(|alt| is_static(ir, *alt))
                .collect();
            let clocked = !statics.is_empty() && right.iter().any(|alt| !is_static(ir, *alt));
            let readable_statics: Vec<NodeId> = statics.into_iter().filter(readable).collect();
            let settle =
                (!readable_statics.is_empty()).then_some(Settle::AnyTrue(readable_statics));
            Ordering { clocked, settle }
        }
    }
}

/// Whether a flow under `roots` counts every event of the timeline clock, and so reads every
/// declared list section as its clock (S-C-16, [`RuleReads::clocked`]): what an archive records
/// of the input sections such a rule reads (S-F-39). Every flow under the roots counts, an
/// operand a literal decides included.
pub(crate) fn archive_clocked(ir: &Ir, roots: impl IntoIterator<Item = NodeId>) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack: Vec<NodeId> = roots.into_iter().collect();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = ir.node(id);
        if let Op::Flow(flow) = &node.op
            && orders_items(ir, id)
            && ordering(ir, id, *flow).clocked
        {
            return true;
        }
        stack.extend(node.children.iter().copied());
    }
    false
}

/// Whether `id` reads a parameter or a capture anywhere below it.
fn reads_param_or_capture(ir: &Ir, id: NodeId) -> bool {
    let mut stack = vec![id];
    let mut seen = HashSet::new();
    while let Some(at) = stack.pop() {
        if !seen.insert(at) {
            continue;
        }
        let node = ir.node(at);
        if matches!(node.op, Op::Param(_) | Op::Capture(_)) {
            return true;
        }
        stack.extend(node.children.iter().copied());
    }
    false
}

/// The alternatives of flow operand `id` (S-C-18): an `or` of them, or one.
fn alternatives(ir: &Ir, id: NodeId) -> impl Iterator<Item = NodeId> + '_ {
    let node = ir.node(id);
    let children: Vec<NodeId> = if node.op == Op::Or {
        node.children.to_vec()
    } else {
        Vec::from([id])
    };
    children.into_iter()
}

/// Whether flow operand alternative `id` is static: a quantifier over `tools` alone, whose
/// value belongs to no event (S-C-11, S-C-19).
pub(crate) fn is_static(ir: &Ir, id: NodeId) -> bool {
    let node = ir.node(id);
    if !matches!(node.op, Op::Quantifier(_)) {
        return false;
    }
    let mut collection = node.children[0];
    if ir.node(collection).op == Op::Filter {
        collection = ir.node(collection).children[0];
    }
    let surfaces = ir.facts(collection).surfaces;
    surfaces.contains(Surface::Tools)
        && surfaces.surfaces().count() == 1
        && !surfaces.reads_sections()
}

/// Whether flow `id` has an operand alternative that orders a section's items: a quantifier
/// over a list section, a condition on an enclosing section item, or a nested flow that does.
/// A section read inside an alternative's test, such as a single section's field, orders
/// nothing.
pub(crate) fn orders_items(ir: &Ir, id: NodeId) -> bool {
    let mut stack = vec![id];
    let mut seen_flows = HashSet::new();
    let mut seen_alts = HashSet::new();
    let mut seen_free = HashSet::new();
    while let Some(flow_id) = stack.pop() {
        if !seen_flows.insert(flow_id) {
            continue;
        }
        for &operand in &ir.node(flow_id).children {
            for alt in alternatives(ir, operand) {
                if !seen_alts.insert(alt) {
                    continue;
                }
                let node = ir.node(alt);
                match &node.op {
                    Op::Quantifier(_) => {
                        let mut collection = node.children[0];
                        if ir.node(collection).op == Op::Filter {
                            collection = ir.node(collection).children[0];
                        }
                        if matches!(ir.node(collection).ty.item(), Some(Ty::SectionItem(_))) {
                            return true;
                        }
                    }
                    Op::Flow(_) => stack.push(alt),
                    _ => {
                        if reads_free_item(ir, alt, 0, &mut seen_free) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

/// Whether `id` reads a section item bound outside it, `depth` binders in.
fn reads_free_item(ir: &Ir, id: NodeId, depth: u32, seen: &mut HashSet<(NodeId, u32)>) -> bool {
    let mut stack = vec![(id, depth)];
    while let Some((id, depth)) = stack.pop() {
        if ir.facts(id).free.iter().all(|&var| var < depth) || !seen.insert((id, depth)) {
            continue;
        }
        let node = ir.node(id);
        if let Op::Var(index) = node.op
            && index >= depth
            && matches!(node.ty, Ty::SectionItem(_))
        {
            return true;
        }
        let bound_from = node.op.binds_from();
        for (position, &child) in node.children.iter().enumerate() {
            let shift = u32::from(bound_from.is_some_and(|from| position >= from));
            stack.push((child, depth + shift));
        }
    }
    false
}

/// Whether `id`, a field read, names one place from the root: its chain of field reads,
/// indexes and slices ends at a surface and holds an index.
/// Whether field read `id` names one place: a chain of fields, indexes and slices down to a
/// surface or a list section through an index, or to a single section.
fn is_rooted(ir: &Ir, id: NodeId) -> bool {
    let mut current = ir.node(id).children[0];
    let mut indexed = false;
    loop {
        let node = ir.node(current);
        match &node.op {
            Op::Index(_) => indexed = true,
            Op::Field(_) | Op::Slice(..) => {}
            Op::Surface(_) => return indexed,
            // A single section is one item.
            Op::Section(_) => return indexed || matches!(node.ty, Ty::SectionItem(_)),
            _ => return false,
        }
        current = node.children[0];
    }
}
