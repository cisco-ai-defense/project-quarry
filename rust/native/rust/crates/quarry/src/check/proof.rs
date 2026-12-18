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

//! Predicate boundaries lost when evaluation flattens or deduplicates Boolean folds.

use crate::foundation::ir::Ir;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// An authored operand indexed into the canonical evaluator fold.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) enum Operand {
    Child(usize, Option<usize>),
    Group(Vec<usize>),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) enum Node {
    Fixed(Vec<(usize, usize)>),
    Fold(Vec<Operand>),
    Binding,
}

impl Node {
    fn children(&self) -> impl Iterator<Item = usize> + '_ {
        let edges = match self {
            Self::Fixed(edges) => edges.as_slice(),
            _ => &[],
        };
        let operands = match self {
            Self::Fold(operands) => operands.as_slice(),
            _ => &[],
        };
        edges
            .iter()
            .map(|&(_, child)| child)
            .chain(operands.iter().filter_map(|operand| match operand {
                Operand::Child(_, child) => *child,
                Operand::Group(_) => None,
            }))
    }

    fn remap(&self, places: &[usize]) -> Self {
        match self {
            Self::Fixed(edges) => {
                Self::Fixed(edges.iter().map(|&(edge, at)| (edge, places[at])).collect())
            }
            Self::Fold(operands) => Self::Fold(
                operands
                    .iter()
                    .map(|operand| match operand {
                        Operand::Child(edge, proof) => {
                            Operand::Child(*edge, proof.map(|at| places[at]))
                        }
                        Operand::Group(edges) => Operand::Group(edges.clone()),
                    })
                    .collect(),
            ),
            Self::Binding => Self::Binding,
        }
    }
}

/// The sparse proof input beside a rule's evaluator IR, in postorder with the root last.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Proof(Vec<Node>);

impl Proof {
    pub(super) fn of(nodes: &[Node], root: usize) -> Self {
        let mut reachable = vec![false; root + 1];
        reachable[root] = true;
        for at in (0..=root).rev() {
            if reachable[at] {
                for child in nodes[at].children() {
                    reachable[child] = true;
                }
            }
        }
        let mut places = vec![0; root + 1];
        let mut kept = Vec::new();
        for (at, node) in nodes[..=root].iter().enumerate() {
            if reachable[at] {
                places[at] = kept.len();
                kept.push(node.remap(&places));
            }
        }
        Self(kept)
    }

    pub(crate) fn root(&self) -> Option<usize> {
        self.0.len().checked_sub(1)
    }

    pub(crate) fn fold(&self, at: usize) -> Option<&[Operand]> {
        match &self.0[at] {
            Node::Fold(operands) => Some(operands),
            _ => None,
        }
    }

    pub(crate) fn child(&self, at: usize, edge: usize) -> Option<usize> {
        let Node::Fixed(edges) = &self.0[at] else {
            return None;
        };
        edges
            .binary_search_by_key(&edge, |&(edge, _)| edge)
            .ok()
            .map(|offset| edges[offset].1)
    }

    pub(crate) fn binding(&self, at: usize) -> bool {
        matches!(self.0[at], Node::Binding)
    }

    pub(crate) fn valid(&self, ir: &Ir, condition: NodeId) -> bool {
        let Some(root) = self.root() else {
            return false;
        };
        let mut visited = vec![None; self.0.len()];
        let mut pending = vec![(root, condition)];
        while let Some((at, id)) = pending.pop() {
            if let Some(known) = visited[at].replace(id) {
                if known != id {
                    return false;
                }
                continue;
            }
            let node = ir.node(id);
            let mut push = |edge: usize, child: usize| {
                if child < at
                    && let Some(&part) = node.children.get(edge)
                {
                    pending.push((child, part));
                    true
                } else {
                    false
                }
            };
            match &self.0[at] {
                Node::Binding => {}
                Node::Fixed(edges) => {
                    if edges.is_empty()
                        || !edges.windows(2).all(|pair| pair[0].0 < pair[1].0)
                        || !edges.iter().all(|&(edge, child)| push(edge, child))
                    {
                        return false;
                    }
                }
                Node::Fold(operands) => {
                    if !matches!(node.op, Op::And | Op::Or) {
                        return false;
                    }
                    let mut canonical = HashSet::new();
                    let mut saw =
                        |edge: usize| !canonical.insert(edge) || edge == canonical.len() - 1;
                    for operand in operands {
                        match operand {
                            Operand::Child(edge, child) => {
                                if child.is_some_and(|child| !push(*edge, child)) || !saw(*edge) {
                                    return false;
                                }
                            }
                            Operand::Group(edges) => {
                                if node.op != Op::Or
                                    || edges.len() < 2
                                    || literal_group(ir, id, edges).is_none()
                                    || !edges.iter().all(|&edge| saw(edge))
                                {
                                    return false;
                                }
                            }
                        }
                    }
                    if canonical.len() != node.children.len() {
                        return false;
                    }
                }
            }
        }
        visited.iter().all(Option::is_some)
    }
}

pub(crate) fn literal_group(ir: &Ir, id: NodeId, edges: &[usize]) -> Option<(NodeId, Vec<String>)> {
    let node = ir.node(id);
    let needle = |edge: usize| {
        let &child = node.children.get(edge)?;
        let term = ir.node(child);
        if term.op != Op::Contains {
            return None;
        }
        let &[left, right] = term.children.as_ref() else {
            return None;
        };
        let Op::Text(text) = &ir.node(right).op else {
            return None;
        };
        Some((left, text))
    };
    let (input, _) = needle(*edges.first()?)?;
    let needles = edges
        .iter()
        .map(|&edge| {
            let (source, text) = needle(edge)?;
            (source == input).then(|| text.clone())
        })
        .collect::<Option<_>>()?;
    Some((input, needles))
}
