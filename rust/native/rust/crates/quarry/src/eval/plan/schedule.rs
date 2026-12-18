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

//! Cost and eligibility facts computed once for a prepared policy.

use std::collections::HashMap;

use crate::config::costs::Costs;
use crate::foundation::ir::{Compare, Cost, Ir, NodeId, Op, PAID_OPERATIONS};
use crate::foundation::scheduling::{Level, Score};
use crate::load::Policy;
use crate::services::effect::Services;

use super::bodies;

/// The prepared table is consumed after both request windows and IR prices are built.
pub(crate) struct OperationPrices<'a> {
    pub(crate) aliases: HashMap<&'a str, AliasPrices>,
    pub(crate) remote_tokens: f64,
}

impl<'a> OperationPrices<'a> {
    pub(crate) fn new(policy: &Policy, costs: &Costs, services: Option<&'a Services>) -> Self {
        let aliases = services
            .into_iter()
            .flat_map(|services| &services.aliases)
            .map(|(name, _)| (name.as_str(), AliasPrices::new(policy, costs, name)))
            .collect();
        Self {
            aliases,
            remote_tokens: costs.operation("tokens.remote"),
        }
    }
}

/// A recognized detector predicate's pass probability and reference latency in ms.
type Predicate = (f64, f64);

/// One price per bound operation. IR nodes and physical request windows share
/// these rows, including finder transport and per-alias probability overrides.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AliasPrices {
    pub(crate) classify: (f64, Option<f64>),
    pub(crate) score: (f64, Option<f64>),
    pub(crate) spans: (f64, Option<f64>),
    pub(crate) complete: (f64, Option<f64>),
    pub(crate) other: (f64, Option<f64>),
    pub(crate) finder: bool,
}

impl AliasPrices {
    fn new(policy: &Policy, costs: &Costs, name: &str) -> Self {
        let finder = policy.finders().contains_key(name);
        let spans = costs.inference(
            name,
            if finder {
                "finder.native"
            } else {
                "model.spans"
            },
        );
        let model = |operation| {
            if finder {
                spans
            } else {
                costs.inference(name, operation)
            }
        };
        Self {
            classify: model("model.classify"),
            score: model("model.score"),
            complete: model("model.complete"),
            other: model(""),
            spans,
            finder,
        }
    }

    fn model(self, operation: &str) -> (f64, Option<f64>) {
        match operation {
            "compiler_form:model.classify" => self.classify,
            "compiler_form:model.score" => self.score,
            "compiler_form:model.spans" => self.spans,
            "compiler_form:model.complete" => self.complete,
            _ => self.other,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Price {
    pub(crate) estimate: Score,
    pub(crate) level: Level,
}

impl Price {
    pub(super) fn new(estimate: Score) -> Self {
        Self {
            estimate,
            level: estimate.level(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct Schedule {
    pub(crate) own: Vec<Price>,
    pub(crate) levels: Vec<Level>,
    pub(crate) estimates: Vec<Score>,
    pub(crate) estimate_order: Vec<u32>,
    pub(crate) following_work: Vec<Score>,
    pub(super) floors: Vec<Option<Score>>,
    pub(crate) remote_tokens: Price,
    pub(crate) predicates: Vec<Option<Predicate>>,
}

impl Schedule {
    pub(super) fn new<'a>(policy: &'a Policy, costs: &Costs, prices: OperationPrices<'a>) -> Self {
        let ir = policy.ir();
        let local_tokens = Price::new(Score::new(costs.operation("tokens.local")));
        let remote_tokens = Price::new(Score::new(prices.remote_tokens));
        let (own, predicates) =
            own_prices(policy, costs, prices.aliases, local_tokens, remote_tokens);
        let mut estimates = vec![Score::ZERO; ir.len()];
        let mut floors = vec![None; ir.len()];
        loop {
            let mut changed = false;
            for (id, node) in ir.nodes() {
                let at = id.index();
                let price = own[at].estimate;
                let mut estimate = price;
                let mut floor = (price > Score::ZERO
                    || matches!(node.op, Op::Model { .. } | Op::Transform(_)))
                .then_some(price);
                for child in node
                    .children
                    .iter()
                    .copied()
                    .chain(bodies(policy, &node.op))
                {
                    estimate = estimate.max(estimates[child.index()]);
                    if let Some(candidate) = floors[child.index()] {
                        floor = Some(floor.map_or(candidate, |known| candidate.min(known)));
                    }
                }
                changed |= estimates[at] != estimate || floors[at] != floor;
                estimates[at] = estimate;
                floors[at] = floor;
            }
            if !changed {
                break;
            }
        }
        let levels = estimates.iter().map(|estimate| estimate.level()).collect();
        let mut unique = estimates.clone();
        unique.sort_unstable();
        unique.dedup();
        let estimate_order = estimates
            .iter()
            .map(|estimate| {
                u32::try_from(
                    unique
                        .binary_search(estimate)
                        .expect("an estimate has a rank"),
                )
                .expect("the policy fits in u32 node indices")
            })
            .collect();
        let following_work = following_work(policy, &own);
        Self {
            own,
            levels,
            estimates,
            estimate_order,
            following_work,
            floors,
            remote_tokens,
            predicates,
        }
    }

    pub(super) fn score(&self, parent: &Op, id: NodeId) -> Score {
        let estimate = self.estimates[id.index()];
        let pass = self.predicates[id.index()].map_or(0.5, |(probability, _)| probability);
        let chance = match parent {
            Op::And => 1.0 - pass,
            Op::Or => pass,
            _ => return estimate,
        };
        estimate.divided_by(chance.clamp(1e-6, 1.0 - 1e-6))
    }
}

fn comparison_estimate(
    ir: &Ir,
    prices: &HashMap<&str, AliasPrices>,
    children: &[NodeId],
    compare: Compare,
) -> Option<Predicate> {
    let &[left, right] = children else {
        return None;
    };
    let threshold = |id| matches!(ir.node(id).op, Op::Int(_) | Op::Float(_) | Op::Param(_));
    let (read, threshold, compare) = if threshold(right) {
        (left, right, compare)
    } else if threshold(left) {
        let reversed = match compare {
            Compare::Lt => Compare::Gt,
            Compare::Le => Compare::Ge,
            Compare::Gt => Compare::Lt,
            Compare::Ge => Compare::Le,
            other => other,
        };
        (right, left, reversed)
    } else {
        return None;
    };
    let node = ir.node(read);
    let (model, positive) = match node.op {
        Op::Call("compiler_form:len")
            if matches!(&ir.node(threshold).op, Op::Int(n) if n.parse::<u64>() == Ok(0))
                && matches!(
                    ir.node(node.children[0]).op,
                    Op::Model {
                        operation: "compiler_form:model.spans",
                        ..
                    }
                ) =>
        {
            (
                node.children[0],
                match compare {
                    Compare::Gt | Compare::Ne => true,
                    Compare::Eq | Compare::Le => false,
                    _ => return None,
                },
            )
        }
        Op::Model {
            operation: "compiler_form:model.classify" | "compiler_form:model.score",
            ..
        } => (
            read,
            match compare {
                Compare::Gt | Compare::Ge => true,
                Compare::Lt | Compare::Le => false,
                _ => return None,
            },
        ),
        _ => return None,
    };
    // The argument may itself require calls. The outer detector still determines
    // the probability of needing a sibling once those arguments have settled.
    let Op::Model { alias, operation } = &ir.node(model).op else {
        unreachable!()
    };
    let (ms, rate) = prices[alias.as_str()].model(operation);
    let rate = rate?;
    Some((if positive { rate } else { 1.0 - rate }, ms))
}

/// The longest weighted path from a node's dependent work to a rule result.
fn following_work(policy: &Policy, own: &[Price]) -> Vec<Score> {
    let ir = policy.ir();
    let mut parents = vec![0usize; ir.len()];
    let dependencies = |id| {
        let node = ir.node(id);
        node.children
            .iter()
            .copied()
            .chain(bodies(policy, &node.op))
    };
    for (parent, _) in ir.nodes() {
        for child in dependencies(parent) {
            parents[child.index()] += 1;
        }
    }
    let mut ready: Vec<_> = ir
        .nodes()
        .filter_map(|(id, _)| (parents[id.index()] == 0).then_some(id))
        .collect();
    let mut tails = vec![Score::ZERO; ir.len()];
    while let Some(parent) = ready.pop() {
        let next = tails[parent.index()].plus(own[parent.index()].estimate);
        for child in dependencies(parent) {
            let child_at = child.index();
            tails[child_at] = tails[child_at].max(next);
            parents[child_at] -= 1;
            if parents[child_at] == 0 {
                ready.push(child);
            }
        }
    }
    tails
}

fn own_prices<'a>(
    policy: &'a Policy,
    costs: &Costs,
    mut prices: HashMap<&'a str, AliasPrices>,
    local_tokens: Price,
    remote_tokens: Price,
) -> (Vec<Price>, Vec<Option<Predicate>>) {
    let ir = policy.ir();
    let cpu = Score::new(costs.operation(""));
    let mut own = Vec::with_capacity(ir.len());
    let mut predicates: Vec<Option<Predicate>> = Vec::with_capacity(ir.len());
    for (id, node) in ir.nodes() {
        let (estimate, predicate) = match &node.op {
            Op::Model { alias, operation } if PAID_OPERATIONS.contains(operation) => {
                // Standalone plans have no bound services.
                let (ms, _) = prices
                    .entry(alias.as_str())
                    .or_insert_with(|| AliasPrices::new(policy, costs, alias))
                    .model(operation);
                (Score::new(ms), None)
            }
            Op::Not => (
                Score::ZERO,
                predicates[node.children[0].index()].map(|(p, ms)| (1.0 - p, ms)),
            ),
            Op::Compare(compare) if ir.facts(id).cost != Cost::Pure => (
                Score::ZERO,
                comparison_estimate(ir, &prices, &node.children, *compare),
            ),
            Op::Call("compiler_form:len" | "compiler_form:count")
                if ir.facts(id).cost != Cost::Pure =>
            {
                (Score::ZERO, None)
            }
            Op::Model {
                operation: "compiler_form:model.char_windows",
                ..
            }
            | Op::Call(_)
            | Op::Contains
            | Op::Regex { .. }
            | Op::Pattern { .. }
            | Op::Capture(_)
            | Op::Inside
            | Op::Member => (cpu, None),
            Op::Model { .. } => (
                if ir.own_cost(id) == Cost::Paid {
                    remote_tokens
                } else {
                    local_tokens
                }
                .estimate,
                None,
            ),
            Op::Compare(_) | Op::Arith(_) if ir.facts(id).cost == Cost::Pure => (cpu, None),
            Op::Transform(name) => (Score::new(costs.operation(name)), None),
            // Structural operations, literal operands and scope reads carry the price of
            // the work they reach. A comparison does not raise a model alias's estimate.
            _ => (Score::ZERO, None),
        };
        own.push(Price::new(estimate));
        predicates.push(predicate);
    }
    (own, predicates)
}
