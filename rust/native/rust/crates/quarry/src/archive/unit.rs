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

//! One rule's compiled form as an archive records it (S-F-36): the declarations it runs,
//! dependencies first and the rule last, with the IR nodes they lowered to, numbered on their
//! own so that the encoding, and so `compiled_sha256`, depends on nothing else the load held.
//! Each declaration's nodes follow, children before parents, from its condition, its
//! `conversation:` and its `collect:`; strings are numbered in first use. Decoding interns the
//! nodes into a fresh arena in that order, linking each declaration's root before a node that
//! reads it, as the checker does, so every node's facts are those the checker derived.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::check::{Authored, Lowered};
use crate::foundation::ir::Ir;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::Pattern;
use crate::foundation::ir::PatternId;
use crate::foundation::ir::Ty;
use crate::load::{GroupKind, Kind, ParameterSpec};
use crate::pattern::compiled::{StringFormError, modifiers};

use super::Parts;

/// The `ir` field: the format version 1 encoding of [`super::COMPILER`].
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct UnitIr {
    /// The declarations, dependencies first and the archived rule last.
    pub declarations: Vec<DeclarationIr>,
    /// Every node, each as `[operation, children, type]`, children before parents.
    pub nodes: Vec<(Op, Vec<usize>, TyIr)>,
    /// Aliases whose token operations in this unit are paid, in name order.
    pub paid_token_aliases: Vec<String>,
    /// The declared strings, in first use.
    pub strings: Vec<Pattern>,
}

/// A declaration of [`UnitIr`].
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct DeclarationIr {
    pub name: String,
    pub kind: KindIr,
    /// Its import groups, each naming declarations by their place in the unit.
    pub groups: Vec<GroupIr>,
    /// Its parameter schema (S-F-18).
    pub parameters: Vec<SlotIr>,
    pub condition: usize,
    pub conversation: Option<usize>,
    pub collect: Option<usize>,
    /// Each `.spans()` producer node with its receiver as written (S-G-19).
    pub producers: Vec<(usize, String)>,
    pub texts: Vec<String>,
    pub transforms: Vec<String>,
}

/// The deepest list type an archive records: deeper than any rule the parser reads nests.
const MAX_LIST_DEPTH: usize = 1024;

/// A node's type as an archive records it, `[list depth, item type]`, so that a list of lists
/// nests no deeper in the document than any other type (`Ty::List` is the one recursive type).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct TyIr(pub Ty);

impl Serialize for TyIr {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut depth = 0_usize;
        let mut base = &self.0;
        while let Ty::List(item) = base {
            depth += 1;
            base = item;
        }
        (depth, base).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for TyIr {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<TyIr, D::Error> {
        let (depth, base): (usize, Ty) = Deserialize::deserialize(deserializer)?;
        if matches!(base, Ty::List(_)) {
            return Err(serde::de::Error::custom("a type's item type is a list"));
        }
        if depth > MAX_LIST_DEPTH {
            return Err(serde::de::Error::custom("a list type nests too deeply"));
        }
        Ok(TyIr(
            (0..depth).fold(base, |item, _| Ty::List(Box::new(item))),
        ))
    }
}

/// What a declaration declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum KindIr {
    Rule,
    PrivateRule,
    Value,
}

/// An import group.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GroupIr {
    pub name: String,
    pub imports: GroupKindIr,
}

/// What a group imports, by place in the unit.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum GroupKindIr {
    Rule(usize),
    Pack(Vec<usize>),
    Value(usize),
    Call(usize),
}

/// A parameter slot.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SlotIr {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub binding: String,
}

/// The `authored` field: what each declaration's explanations and decision tree read of its
/// authored condition, outside `ir` because two spellings of one meaning print differently
/// and compile alike (S-F-34).
#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AuthoredIr {
    pub labels: Vec<(usize, String)>,
    pub source_nodes: Vec<(usize, Vec<usize>)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proof: Option<crate::check::proof::Proof>,
}

/// A rule's unit as encoded, with the policy's indexes of its declarations in unit order.
pub(super) struct Encoded {
    pub declarations: Vec<usize>,
    pub ir: UnitIr,
    pub authored: Vec<AuthoredIr>,
}

/// The unit of public rule `rule` of `policy`.
pub(super) fn encode<const AUTHORED: bool>(policy: Parts<'_>, rule: usize) -> Encoded {
    let order = unit_order(policy, rule);
    let place: HashMap<usize, usize> = order
        .iter()
        .enumerate()
        .map(|(at, index)| (*index, at))
        .collect();
    let mut encoder = Encoder {
        ir: policy.ir,
        place: &place,
        nodes: HashMap::new(),
        out: Vec::new(),
        strings: HashMap::new(),
        patterns: Vec::new(),
    };
    let mut declarations = Vec::with_capacity(order.len());
    let mut authored = Vec::with_capacity(if AUTHORED { order.len() } else { 0 });
    for index in &order {
        let lowered = &policy.lowered[*index];
        let declared = &policy.declarations[*index];
        let condition = encoder.node(lowered.condition);
        let conversation = lowered.conversation.map(|node| encoder.node(node));
        let collect = lowered.collect.map(|node| encoder.node(node));
        let producers = placed(&encoder.nodes, &lowered.producers);
        if AUTHORED {
            authored.push(AuthoredIr {
                labels: placed(&encoder.nodes, &lowered.authored.labels),
                source_nodes: placed(&encoder.nodes, &lowered.authored.source_nodes),
                proof: lowered.authored.proof.clone(),
            });
        }
        declarations.push(DeclarationIr {
            name: declared.name.clone(),
            kind: match declared.kind {
                Kind::Rule => KindIr::Rule,
                Kind::PrivateRule => KindIr::PrivateRule,
                Kind::Value => KindIr::Value,
            },
            groups: declared
                .groups
                .iter()
                .map(|group| GroupIr {
                    name: group.name.clone(),
                    imports: match &group.kind {
                        GroupKind::Rule(index) => GroupKindIr::Rule(place[index]),
                        GroupKind::Pack(indices) => {
                            GroupKindIr::Pack(indices.iter().map(|index| place[index]).collect())
                        }
                        GroupKind::Value(index) => GroupKindIr::Value(place[index]),
                        GroupKind::Call(index) => GroupKindIr::Call(place[index]),
                        GroupKind::Undefined => {
                            unreachable!("a group with no target fails to link")
                        }
                    },
                })
                .collect(),
            parameters: lowered
                .parameters
                .iter()
                .map(|slot| SlotIr {
                    name: slot.name.clone(),
                    kind: slot.kind.clone(),
                    binding: slot.binding.to_owned(),
                })
                .collect(),
            condition,
            conversation,
            collect,
            producers,
            texts: lowered.texts.iter().cloned().collect(),
            transforms: lowered.transforms.iter().cloned().collect(),
        });
    }
    let paid_token_aliases = encoder
        .out
        .iter()
        .filter_map(|(op, _, _)| op.token_alias())
        .filter(|alias| policy.ir.has_paid_token_counter(alias))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(str::to_owned)
        .collect();
    Encoded {
        declarations: order,
        ir: UnitIr {
            declarations,
            nodes: encoder.out,
            paid_token_aliases,
            strings: encoder.patterns,
        },
        authored,
    }
}

/// The declarations `rule` runs, each after those its groups name (children, values and
/// called rules, and theirs), `rule` last.
fn unit_order(policy: Parts<'_>, rule: usize) -> Vec<usize> {
    let mut order = Vec::new();
    let mut placed = BTreeSet::new();
    let mut stack = vec![(rule, false)];
    while let Some((index, expanded)) = stack.pop() {
        if placed.contains(&index) {
            continue;
        }
        if expanded {
            placed.insert(index);
            order.push(index);
            continue;
        }
        stack.push((index, true));
        for group in policy.declarations[index].groups.iter().rev() {
            let targets: Vec<usize> = match &group.kind {
                GroupKind::Rule(target) | GroupKind::Value(target) | GroupKind::Call(target) => {
                    vec![*target]
                }
                GroupKind::Pack(targets) => targets.clone(),
                GroupKind::Undefined => Vec::new(),
            };
            for target in targets.into_iter().rev() {
                if !placed.contains(&target) {
                    stack.push((target, false));
                }
            }
        }
    }
    order
}

struct Encoder<'a> {
    ir: &'a Ir,
    place: &'a HashMap<usize, usize>,
    nodes: HashMap<NodeId, usize>,
    out: Vec<(Op, Vec<usize>, TyIr)>,
    strings: HashMap<PatternId, PatternId>,
    patterns: Vec<Pattern>,
}

impl Encoder<'_> {
    /// The unit number of `root`, numbering it and the nodes under it first.
    fn node(&mut self, root: NodeId) -> usize {
        let mut stack = vec![(root, false)];
        while let Some((id, expanded)) = stack.pop() {
            if self.nodes.contains_key(&id) {
                continue;
            }
            let node = self.ir.node(id);
            if !expanded {
                stack.push((id, true));
                for child in node.children.iter().rev() {
                    if !self.nodes.contains_key(child) {
                        stack.push((*child, false));
                    }
                }
                continue;
            }
            let children = node
                .children
                .iter()
                .map(|child| self.nodes[child])
                .collect();
            let place = self.place;
            let (ir, strings, patterns) = (self.ir, &mut self.strings, &mut self.patterns);
            let op = node
                .op
                .renumbered(&mut |index| place.get(&index).copied(), &mut |id| {
                    Some(*strings.entry(id).or_insert_with(|| {
                        patterns.push(ir.pattern(id).clone());
                        PatternId::at(patterns.len() - 1).expect("u32 string ids")
                    }))
                })
                .expect("a unit holds every declaration its nodes read");
            self.out.push((op, children, TyIr(node.ty.clone())));
            self.nodes.insert(id, self.out.len() - 1);
        }
        self.nodes[&root]
    }
}

/// The entries of `by_node` whose node the unit numbers, by unit number.
fn placed<T: Clone + Ord>(
    nodes: &HashMap<NodeId, usize>,
    by_node: &BTreeMap<NodeId, T>,
) -> Vec<(usize, T)> {
    let mut placed: Vec<(usize, T)> = by_node
        .iter()
        .filter_map(|(node, value)| nodes.get(node).map(|at| (*at, value.clone())))
        .collect();
    placed.sort();
    placed
}

/// A decoded declaration: its kind, name and groups (by unit place).
pub(super) type DecodedDeclaration = (KindIr, String, Vec<(String, GroupKind)>);

/// A unit decoded into `ir`: each declaration's kind, name, groups (by unit place) and lowered
/// parts, in unit order.
pub(super) struct Decoded {
    pub declarations: Vec<DecodedDeclaration>,
    pub lowered: Vec<Lowered>,
}

/// Interns `unit` into `ir` with `authored`, checking every reference it holds and the
/// form of each string.
///
/// # Errors
///
/// What is out of place: a node read before it is defined, a declaration read out of order,
/// a declaration or string that does not exist, a binding or catalog id that is not one, or
/// a malformed string.
pub(super) fn decode(
    unit: UnitIr,
    authored: Vec<AuthoredIr>,
    ir: &mut Ir,
) -> Result<Decoded, String> {
    ir.set_paid_token_aliases(unit.paid_token_aliases);
    let count = unit.declarations.len();
    if authored.len() != count {
        return Err("authored does not list each declaration".to_owned());
    }
    if count == 0 {
        return Err("the unit holds no declaration".to_owned());
    }
    let mut strings: Vec<PatternId> = Vec::with_capacity(unit.strings.len());
    for (at, pattern) in unit.strings.into_iter().enumerate() {
        // The archive numbers patterns in first-use order and has no declared string name.
        let label = format!("string {at}");
        modifiers(&pattern, &label).map_err(|error| match error {
            StringFormError::Modifier(message) => format!("{label}'s modifiers: {message}"),
            StringFormError::EmptyPatterns(message) => message,
        })?;
        strings.push(ir.intern_pattern(pattern));
    }
    let roots: Vec<(usize, Option<usize>)> = unit
        .declarations
        .iter()
        .map(|item| (item.condition, item.conversation))
        .collect();
    let (nodes, mut linked, max_link) = decode_nodes(unit.nodes, &roots, &strings, ir)?;
    let node = |at: usize| {
        nodes
            .get(at)
            .copied()
            .ok_or_else(|| format!("node {at} is not defined"))
    };
    let mut declarations = Vec::with_capacity(count);
    let mut lowered = Vec::with_capacity(count);
    for (index, (item, authored)) in unit.declarations.into_iter().zip(authored).enumerate() {
        let groups = decode_groups(item.groups, index)?;
        let parameters = decode_parameters(item.parameters)?;
        let condition = node(item.condition)?;
        let conversation = item.conversation.map(node).transpose()?;
        let collect = item.collect.map(node).transpose()?;
        check_declaration_links(
            index,
            [Some(item.condition), item.conversation, item.collect],
            &max_link,
        )?;
        if authored
            .proof
            .as_ref()
            .is_some_and(|proof| !proof.valid(ir, condition))
        {
            return Err("authored proof differs from the evaluator condition".to_owned());
        }
        if !linked[index] {
            ir.link(index, condition, conversation);
            linked[index] = true;
        }
        lowered.push(Lowered {
            conversation,
            condition,
            collect,
            producers: item
                .producers
                .into_iter()
                .map(|(at, receiver)| Ok((node(at)?, receiver)))
                .collect::<Result<BTreeMap<_, _>, String>>()?,
            parameters,
            models: BTreeSet::new(),
            model_calls: BTreeSet::new(),
            window_reads: crate::ir::usage::WindowReads::default(),
            authored_model_ops: BTreeSet::new(),
            texts: item.texts.into_iter().collect(),
            transforms: item.transforms.into_iter().collect(),
            authored: Authored {
                proof: authored.proof,
                labels: authored
                    .labels
                    .into_iter()
                    .map(|(at, label)| Ok((node(at)?, label)))
                    .collect::<Result<_, String>>()?,
                source_nodes: authored
                    .source_nodes
                    .into_iter()
                    .map(|(at, sources)| Ok((node(at)?, sources)))
                    .collect::<Result<_, String>>()?,
            },
        });
        declarations.push((item.kind, item.name, groups));
    }
    binders_bound(ir, &lowered)?;
    crate::ir::usage::collect_unit(ir, &nodes, &mut lowered);
    resources_named(ir, &nodes, &lowered)?;
    Ok(Decoded {
        declarations,
        lowered,
    })
}

type DecodedNodes = (Vec<NodeId>, Vec<bool>, Vec<Option<usize>>);

/// The nodes `unit_nodes` interned into `ir`, each checked for its place, which declarations
/// (`roots` are their conditions and `conversation:` values) a call-rule node linked, and for
/// each node the highest declaration index referenced in its subtree.
fn decode_nodes(
    unit_nodes: Vec<(Op, Vec<usize>, TyIr)>,
    roots: &[(usize, Option<usize>)],
    strings: &[PatternId],
    ir: &mut Ir,
) -> Result<DecodedNodes, String> {
    let mut nodes: Vec<NodeId> = Vec::with_capacity(unit_nodes.len());
    let mut linked = vec![false; roots.len()];
    // Per node, whether it is or holds a capture: the checker builds one per rule, at its
    // condition, so a capture inside another, which would share its candidates, is forged.
    let mut holds_capture: Vec<bool> = Vec::with_capacity(unit_nodes.len());
    // Per node, the highest declaration index reached by `Op::Child`/`Value`/`CallRule` in its
    // subtree: every declaration in unit order may read only earlier declarations (`target < index`).
    let mut max_link: Vec<Option<usize>> = Vec::with_capacity(unit_nodes.len());
    for (at, (op, children, TyIr(ty))) in unit_nodes.into_iter().enumerate() {
        let inner = children
            .iter()
            .any(|child| holds_capture.get(*child).copied().unwrap_or(false));
        if op == Op::Exists && inner {
            return Err(format!(
                "node {at} is a capture inside another capture, and a rule captures one value"
            ));
        }
        holds_capture.push(op == Op::Exists || inner);
        let own_link = match op {
            Op::Child(target) | Op::Value(target) | Op::CallRule(target) => Some(target),
            _ => None,
        };
        let highest_link = children
            .iter()
            .filter_map(|child| max_link.get(*child).copied().flatten())
            .chain(own_link)
            .max();
        max_link.push(highest_link);
        let children = children
            .iter()
            .map(|child| {
                nodes
                    .get(*child)
                    .copied()
                    .ok_or_else(|| format!("node {at} reads node {child} before it is defined"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if !well_formed(ir, &op, &children, &ty) {
            return Err(format!(
                "node {at} has {} children or a type or literal its operation does not take",
                children.len()
            ));
        }
        let op = op
            .renumbered(
                &mut |index| {
                    let (root, conversation) = *roots.get(index)?;
                    let node = *nodes.get(root)?;
                    let conversation = match conversation {
                        Some(at) => Some(*nodes.get(at)?),
                        None => None,
                    };
                    if !linked[index] {
                        ir.link(index, node, conversation);
                        linked[index] = true;
                    }
                    Some(index)
                },
                &mut |id| strings.get(id.index()).copied(),
            )
            .ok_or_else(|| format!("node {at} reads a declaration or string out of place"))?;
        nodes.push(ir.intern(op, children, ty));
    }
    Ok((nodes, linked, max_link))
}

/// Checks that declaration `index`'s roots only reference earlier declarations (`target < index`),
/// preventing self-references and declaration cycles.
fn check_declaration_links(
    index: usize,
    roots: [Option<usize>; 3],
    max_link: &[Option<usize>],
) -> Result<(), String> {
    for root in roots.into_iter().flatten() {
        if let Some(target) = max_link[root]
            && target >= index
        {
            return Err(format!(
                "declaration {index} reads declaration {target} out of order"
            ));
        }
    }
    Ok(())
}

/// The groups of declaration `index`, each import of a declaration before it.
fn decode_groups(groups: Vec<GroupIr>, index: usize) -> Result<Vec<(String, GroupKind)>, String> {
    let place = |target: usize| {
        (target < index)
            .then_some(target)
            .ok_or_else(|| format!("declaration {index} imports declaration {target} out of order"))
    };
    groups
        .into_iter()
        .map(|group| {
            let kind = match group.imports {
                GroupKindIr::Rule(target) => GroupKind::Rule(place(target)?),
                GroupKindIr::Pack(targets) => GroupKind::Pack(
                    targets
                        .into_iter()
                        .map(place)
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                GroupKindIr::Value(target) => GroupKind::Value(place(target)?),
                GroupKindIr::Call(target) => GroupKind::Call(place(target)?),
            };
            Ok((group.name, kind))
        })
        .collect()
}

fn decode_parameters(slots: Vec<SlotIr>) -> Result<Vec<ParameterSpec>, String> {
    slots
        .into_iter()
        .map(|slot| {
            let binding = match slot.binding.as_str() {
                "scan" => "scan",
                "policy" => "policy",
                "load" => "load",
                other => return Err(format!("unknown parameter binding {other:?}")),
            };
            Ok(ParameterSpec {
                name: slot.name,
                kind: slot.kind,
                binding,
            })
        })
        .collect()
}

/// Checks that no root of `lowered` reads a binder no operation opens.
fn binders_bound(ir: &Ir, lowered: &[Lowered]) -> Result<(), String> {
    for (index, item) in lowered.iter().enumerate() {
        let roots = [Some(item.condition), item.conversation, item.collect];
        if roots
            .into_iter()
            .flatten()
            .any(|root| !ir.facts(root).free.is_empty())
        {
            return Err(format!(
                "declaration {index} reads a binder no operation opens"
            ));
        }
    }
    Ok(())
}

/// Checks that every text, transform and model alias a node of `nodes` names is one its
/// declarations list, which the archive fingerprints and the policy holds (S-F-39).
fn resources_named(ir: &Ir, nodes: &[NodeId], lowered: &[Lowered]) -> Result<(), String> {
    let listed = |of: fn(&Lowered) -> &BTreeSet<String>| -> BTreeSet<&str> {
        lowered
            .iter()
            .flat_map(|item| of(item).iter().map(String::as_str))
            .collect()
    };
    let texts = listed(|item| &item.texts);
    let transforms = listed(|item| &item.transforms);
    let models = listed(|item| &item.models);
    for id in nodes {
        let unlisted = match &ir.node(*id).op {
            Op::TextRef(name) => (!texts.contains(name.as_str())).then_some(("text", name)),
            Op::Transform(name) => {
                (!transforms.contains(name.as_str())).then_some(("transform", name))
            }
            Op::Model { alias, .. } | Op::Alias(alias) => {
                (!models.contains(alias.as_str())).then_some(("model", alias))
            }
            _ => None,
        };
        if let Some((kind, name)) = unlisted {
            return Err(format!(
                "a node names the {kind} {name:?}, which no declaration lists"
            ));
        }
    }
    Ok(())
}

/// Whether a node of `op` over `children` typed `ty` is one the checker builds, for the
/// operations whose children or literals the engine reads directly: a decoded archive is not
/// trusted to hold only what the checker writes.
fn well_formed(ir: &Ir, op: &Op, children: &[NodeId], ty: &Ty) -> bool {
    let boolean = *ty == Ty::Bool;
    match op {
        Op::Int(text) => {
            children.is_empty() && crate::foundation::numbers::Int::parse(text).is_some()
        }
        Op::Float(bits) => children.is_empty() && f64::from_bits(*bits).is_finite(),
        Op::Bool(_)
        | Op::Text(_)
        | Op::Null
        | Op::Var(_)
        | Op::Surface(_)
        | Op::Section(_)
        | Op::Param(_)
        | Op::TextRef(_)
        | Op::Strings(_)
        | Op::Value(_) => children.is_empty(),
        // `check/expr.rs` drops `Op::Alias` when building `Op::Model`; no valid archive keeps
        // a reachable alias node, and evaluating one panics.
        Op::Alias(_) => false,
        Op::Child(_) => children.is_empty() && boolean,
        Op::Not | Op::Exists | Op::CallRule(_) => children.len() == 1 && boolean,
        Op::Regex { .. } | Op::Capture(_) => {
            boolean && matches!(children, [text] if !ir.is_tool_function_object(*text))
        }
        Op::Pattern { .. } => {
            matches!(children, [text] if !ir.is_tool_function_object(*text))
        }
        Op::Field(_) | Op::Index(_) | Op::Slice(..) | Op::Expand => children.len() == 1,
        Op::Member => {
            children.len() == 2 && boolean && matches!(ir.node(children[1]).op, Op::Array)
        }
        Op::Contains => {
            boolean && matches!(children, [text, _] if !ir.is_tool_function_object(*text))
        }
        Op::Compare(_) | Op::Quantifier(_) | Op::Flow(_) => children.len() == 2 && boolean,
        Op::Arith(_) | Op::Inside | Op::Filter | Op::Frame => children.len() == 2,
        Op::Map | Op::Cond => children.len() == 3,
        // Reject same-operation children before `Ir::intern` so a forged linear chain
        // `And(And(..., leaf_k), leaf_{k+1})` cannot flatten quadratically before `consistent()`
        // rejects it; duplicate-operand canonicality is left to `consistent()`.
        Op::And | Op::Or => {
            !children.is_empty()
                && boolean
                && children.iter().all(|child| ir.node(*child).op != *op)
        }
        Op::AtLeast(_) => !children.is_empty() && boolean,
        Op::Transform(_) => {
            callable_well_formed(ir, "compiler_form:messages.transform", children, false)
        }
        Op::Model { operation, .. } if *operation == crate::foundation::ir::TRIM => {
            trim_well_formed(ir, children)
        }
        Op::Model { operation, .. } => callable_well_formed(ir, operation, children, true),
        Op::Call(function) => callable_well_formed(ir, function, children, false),
        Op::Array => true,
    }
}

/// Whether `children` are a [`crate::foundation::ir::TRIM`] node's: `x, N, context, from, cut_keep` and
/// the catalog id of the model operation the trim is the messages of, then for a trim without
/// a size that call's `tools` and `policy` ([`Op::Model`]). A registered score or classify
/// builder can carry those arguments for a written size.
fn trim_well_formed(ir: &Ir, children: &[NodeId]) -> bool {
    let sized = children
        .get(1)
        .is_some_and(|size| ir.node(*size).op != Op::Null);
    let Some(operation) = children.get(5).and_then(|&child| match &ir.node(child).op {
        Op::Text(operation) => Some(operation.as_str()),
        _ => None,
    }) else {
        return false;
    };
    let valid_arguments = match children.len() {
        6 => sized,
        8 => match operation {
            "compiler_form:model.score" => true,
            "compiler_form:model.classify" => matches!(ir.node(children[7]).op, Op::Null),
            _ => !sized,
        },
        _ => false,
    };
    valid_arguments
        && crate::foundation::catalog::catalog()
            .callable(operation)
            .is_some_and(|callable| callable.receiver() == Some("model"))
}

/// Validates an `Op::Model` or `Op::Call` node against its catalog callable entry.
fn callable_well_formed(ir: &Ir, id: &str, children: &[NodeId], is_model: bool) -> bool {
    let Some(callable) = crate::foundation::catalog::catalog().callable(id) else {
        return false;
    };
    if (callable.receiver() == Some("model")) != is_model {
        return false;
    }
    let receivers = if is_model {
        0
    } else {
        callable.implicit_receiver_count as usize
    };
    let params = &callable.parameters;
    let variadic = params.last().is_some_and(|parameter| parameter.variadic);
    let expected = receivers + params.len();
    if variadic {
        if children.len() < expected {
            return false;
        }
    } else if children.len() != expected
        && !(id == "compiler_form:model.spans" && children.len() == 2)
    {
        return false;
    }
    for (index, child) in children[receivers..].iter().enumerate() {
        let parameter = &params[index.min(params.len() - 1)];
        let op = &ir.node(*child).op;
        if parameter
            .accepted_types
            .iter()
            .any(|ty| ty == "string_variable")
            && !matches!(op, Op::Strings(_))
        {
            return false;
        }
        if parameter.literal_only
            && parameter.required
            && parameter.accepted_types.iter().all(|ty| ty == "string")
            && !matches!(op, Op::Text(_))
        {
            return false;
        }
    }
    if is_model
        && id == "compiler_form:model.spans"
        && let Some(&input) = children.first()
        && matches!(&ir.node(input).ty, Ty::List(item) if **item == Ty::TokenWindow)
        && !matches!(
            ir.node(input).op,
            Op::Model {
                operation: crate::foundation::ir::TOKEN_WINDOWS,
                ..
            }
        )
    {
        return false;
    }
    true
}

/// Whether the declarations of `parts` are in the order the encoder writes `rule`'s unit:
/// each after those its groups name, `rule` last, and none that `rule` does not reach.
pub(super) fn in_unit_order(parts: Parts<'_>, rule: usize) -> bool {
    unit_order(parts, rule)
        .into_iter()
        .eq(0..parts.declarations.len())
}
