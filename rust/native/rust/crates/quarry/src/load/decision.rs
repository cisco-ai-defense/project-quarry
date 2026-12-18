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

//! Stable decision shapes, check identifiers and the addresses of authored checks.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;

use serde_json::{Map, Value as J, json};
use sha2::{Digest, Sha256};

use super::Policy;
use super::canonical::{exact_json, python_json};
use crate::foundation::ir::{Compare, Every, NodeId, Op, Ty};
use crate::services::json::Json as Exact;

/// The tree format's version (S-G-42): 3, node IDs from the Rust IR.
pub const SCHEMA_VERSION: u64 = 3;
/// The most checks a decomposed tree has; a condition with more is one whole-rule node.
pub const MAX_CHECKS: usize = 16;
/// The leaf a match ends at.
pub const MATCH: &str = "match";
/// The leaf a non-match ends at.
pub const NO_MATCH: &str = "no_match";
/// The step a rule with `collect:` passes through when its condition held.
pub const COLLECT: &str = "collect";

/// What the configuration makes of the models, texts and transforms a rule reads.
#[derive(Clone, Debug, Default)]
pub struct Resources {
    /// Each alias's identity (its settings without where it is served) and served
    /// configuration hash, both lowercase hex SHA-256.
    pub models: BTreeMap<String, (String, String)>,
    /// Each configured text's content hash.
    pub texts: BTreeMap<String, String>,
    /// Each transform's identity.
    pub transforms: BTreeMap<String, String>,
}

impl Resources {
    /// The identity and served hash of a model alias configured as `config` (the alias's
    /// `InferenceModelConfig` fields as JSON): its settings, every unset field and every
    /// `endpoint`, `aws_profile` and `region` left out at each level of the configuration,
    /// and the whole configuration.
    #[must_use]
    pub fn model(config: &Exact) -> (String, String) {
        (
            hex(&exact_json(&settings(config, true), true)),
            hex(&exact_json(config, true)),
        )
    }
}

/// The location fields a model identity leaves out (S-G-42).
const LOCATION_FIELDS: [&str; 3] = ["endpoint", "aws_profile", "region"];

fn settings(value: &Exact, configuration: bool) -> Exact {
    match value {
        Exact::Object(fields) if configuration => Exact::object(
            fields
                .iter()
                .filter(|(name, value)| !value.is_null() && !LOCATION_FIELDS.contains(&&*name.text))
                .map(|(name, value)| {
                    let nested = !matches!(&*name.text, "request" | "provider" | "response_schema");
                    (name.clone(), settings(value, nested))
                }),
        ),
        other => other.clone(),
    }
}

/// How a step's check decides its outcome.
#[derive(Clone, Debug, PartialEq)]
pub enum Form {
    /// Any other check.
    Check,
    /// One model score compared with a bound, the score on the left; or `any`/`all` of a
    /// split's chunks or a cut's windows whose check of each is one ordered comparison of a
    /// score with a fixed bound, which the highest or lowest chunk score decides.
    Score {
        /// `none`, `any` or `all`.
        quantifier: &'static str,
        /// For `any` and `all`, the chunks: the split, as the quantifier reads it.
        chunks: Option<NodeId>,
        /// The model node, under the quantifier's binder for `any` and `all`.
        model: NodeId,
        /// The bound node.
        bound: NodeId,
        /// Its alias.
        alias: String,
        /// The operator, oriented with the score on the left.
        operator: &'static str,
        /// The threshold: a number, or `{"parameter": name}`.
        threshold: J,
    },
    /// A surface size compared with a number, the size on the left: `len` or `count` of a
    /// collection of the conversation's items (`counts_events`), as Quarry's
    /// `surface_count` atom (S-G-42). The size of any other collection is a plain check.
    Number {
        /// The size node.
        size: NodeId,
        /// The operator, oriented with the size on the left.
        operator: &'static str,
        /// The number.
        threshold: f64,
    },
}

/// One check of a decomposed tree.
#[derive(Clone, Debug)]
pub struct Check {
    /// Its node.
    pub node: NodeId,
    /// Its node ID.
    pub id: String,
    /// How it decides.
    pub form: Form,
}

/// One step: a check at one place of the diagram, and where each outcome leads.
#[derive(Clone, Debug)]
pub(crate) struct Step {
    pub(crate) key: String,
    /// The check, or `None` for the whole-rule node and the collect step.
    pub(crate) check: Option<usize>,
    pub(crate) on_true: String,
    pub(crate) on_false: String,
}

/// A rule's decision tree under one configuration.
#[derive(Clone, Debug)]
pub struct DecisionShape {
    /// The root step's key.
    pub root: String,
    pub(crate) steps: Vec<Step>,
    /// The checks, in tree order; empty for a whole-rule tree.
    pub checks: Vec<Check>,
    /// The condition grounded by a whole-rule step for call attribution.
    pub(crate) whole_condition: Option<NodeId>,
    /// The tree as `decision_tree()` reports it, `tree_sha256` included.
    pub report: J,
    /// Its `tree_sha256`.
    pub tree_sha256: String,
    /// The hash of the served configuration of what it reads, which its paths carry.
    pub config_sha256: String,
}

impl DecisionShape {
    /// The tree of declaration `rule` of `policy` under `resources`.
    #[must_use]
    pub(crate) fn build(policy: &Policy, rule: usize, resources: &Resources) -> Self {
        let mut builder = Builder {
            policy,
            resources,
            identities: HashMap::new(),
        };
        builder.tree(rule)
    }
}

/// A diagram edge: a leaf or a node of the unique table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Edge {
    Leaf(bool),
    Node(usize),
}

struct Diagram {
    /// Each node's check, then its true and false edges.
    nodes: Vec<(usize, Edge, Edge)>,
    unique: HashMap<(usize, Edge, Edge), usize>,
    not_memo: HashMap<Edge, Edge>,
    apply_memo: HashMap<(bool, Edge, Edge), Edge>,
}

impl Diagram {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            unique: HashMap::new(),
            not_memo: HashMap::new(),
            apply_memo: HashMap::new(),
        }
    }

    fn mk(&mut self, var: usize, high: Edge, low: Edge) -> Edge {
        if high == low {
            return high;
        }
        let next = self.nodes.len();
        let at = *self.unique.entry((var, high, low)).or_insert(next);
        if at == next {
            self.nodes.push((var, high, low));
        }
        Edge::Node(at)
    }

    fn var(&mut self, var: usize) -> Edge {
        self.mk(var, Edge::Leaf(true), Edge::Leaf(false))
    }

    fn not(&mut self, edge: Edge) -> Edge {
        match edge {
            Edge::Leaf(held) => Edge::Leaf(!held),
            Edge::Node(at) => {
                if let Some(&cached) = self.not_memo.get(&edge) {
                    return cached;
                }
                let (var, high, low) = self.nodes[at];
                let hi = self.not(high);
                let lo = self.not(low);
                let result = self.mk(var, hi, lo);
                self.not_memo.insert(edge, result);
                result
            }
        }
    }

    /// Combines two reduced ordered decision diagrams (`and == true` for `&&`, `false` for `||`).
    /// Recursion depth is strictly bounded by the variable count (`<= MAX_CHECKS`).
    fn apply(&mut self, and: bool, left: Edge, right: Edge) -> Edge {
        if left == right {
            return left;
        }
        match (left, right) {
            (Edge::Leaf(held), other) | (other, Edge::Leaf(held)) => {
                if held == and {
                    other
                } else {
                    Edge::Leaf(held)
                }
            }
            (Edge::Node(a), Edge::Node(b)) => {
                let key = if a <= b {
                    (and, left, right)
                } else {
                    (and, right, left)
                };
                if let Some(&cached) = self.apply_memo.get(&key) {
                    return cached;
                }
                let (va, ha, la) = self.nodes[a];
                let (vb, hb, lb) = self.nodes[b];
                let (var, hi, lo) = match va.cmp(&vb) {
                    std::cmp::Ordering::Equal => {
                        (va, self.apply(and, ha, hb), self.apply(and, la, lb))
                    }
                    std::cmp::Ordering::Less => {
                        (va, self.apply(and, ha, right), self.apply(and, la, right))
                    }
                    std::cmp::Ordering::Greater => {
                        (vb, self.apply(and, left, hb), self.apply(and, left, lb))
                    }
                };
                let result = self.mk(var, hi, lo);
                self.apply_memo.insert(key, result);
                result
            }
        }
    }
}

struct Builder<'p> {
    policy: &'p Policy,
    resources: &'p Resources,
    identities: HashMap<NodeId, [u8; 32]>,
}

impl Builder<'_> {
    #[expect(
        clippy::too_many_lines,
        reason = "one tree: its checks, its diagram, its steps in breadth-first order, its report"
    )]
    fn tree(&mut self, rule: usize) -> DecisionShape {
        let lowered = &self.policy.lowered()[rule];
        let root = lowered.condition;
        let collect = lowered.collect.is_some();
        let sources = &self.policy.lowered()[rule].authored.source_nodes;
        let mut diagram = Diagram::new();
        let (leaves, top) = match self.collect_leaves(root) {
            Some(leaves) if !leaves.is_empty() => {
                // Checks in (cost, authored) order; evaluate the boolean IR DAG directly into
                // its unique reduced ordered decision diagram without unfolding shared nodes.
                let mut order: Vec<usize> = (0..leaves.len()).collect();
                order.sort_by_key(|at| (self.policy.ir().facts(leaves[*at]).cost, *at));
                let ordered: Vec<NodeId> = order.iter().map(|at| leaves[*at]).collect();
                let leaf_rank: HashMap<NodeId, usize> = ordered
                    .iter()
                    .enumerate()
                    .map(|(rank, &node)| (node, rank))
                    .collect();
                let top = self.build_diagram(root, &leaf_rank, &mut diagram);
                (ordered, top)
            }
            _ => (Vec::new(), Edge::Leaf(true)),
        };
        let mut nodes = Map::new();
        let mut steps = Vec::new();
        let mut checks = Vec::new();
        let mut read = Reads::default();
        let root_key;
        if let Edge::Node(top) = top {
            for &node in &leaves {
                let reads = self.reads(node);
                let id = node_id(&hex_of(&self.identity(node)), &reads, self.resources);
                read.extend(&reads);
                checks.push(Check {
                    node,
                    id,
                    form: self.form(node),
                });
            }
            let matched = if collect { COLLECT } else { MATCH };
            let mut keys: HashMap<usize, String> = HashMap::new();
            let mut uses: HashMap<usize, usize> = HashMap::new();
            let mut key = |edge: Edge, keys: &mut HashMap<usize, String>| -> String {
                match edge {
                    Edge::Leaf(true) => matched.to_owned(),
                    Edge::Leaf(false) => NO_MATCH.to_owned(),
                    Edge::Node(at) => keys
                        .entry(at)
                        .or_insert_with(|| {
                            let var = diagram.nodes[at].0;
                            let count = uses.entry(var).and_modify(|n| *n += 1).or_insert(0);
                            let base = &checks[var].id;
                            if *count == 0 {
                                base.clone()
                            } else {
                                format!("{base}~{count}")
                            }
                        })
                        .clone(),
                }
            };
            let mut queue = VecDeque::from([top]);
            let mut done = BTreeSet::new();
            root_key = key(Edge::Node(top), &mut keys);
            while let Some(at) = queue.pop_front() {
                let step_key = key(Edge::Node(at), &mut keys);
                if !done.insert(step_key.clone()) {
                    continue;
                }
                let (var, high, low) = diagram.nodes[at];
                let on_true = key(high, &mut keys);
                let on_false = key(low, &mut keys);
                steps.push(Step {
                    key: step_key,
                    check: Some(var),
                    on_true,
                    on_false,
                });
                queue.extend([high, low].into_iter().filter_map(|edge| match edge {
                    Edge::Node(at) => Some(at),
                    Edge::Leaf(_) => None,
                }));
            }
            for step in &steps {
                let check = &checks[step.check.expect("a check step")];
                let mut entry = self.entry(check.node, &check.id, sources, rule);
                match &check.form {
                    Form::Score {
                        quantifier,
                        chunks,
                        model,
                        operator,
                        threshold,
                        ..
                    } => {
                        entry.insert(
                            "score_form".into(),
                            json!({"quantifier": quantifier, "operator": operator, "threshold": threshold}),
                        );
                        let direction = match *operator {
                            ">" | ">=" => "up",
                            "<" | "<=" => "down",
                            _ => "equal",
                        };
                        let reads = self.reads(check.node);
                        // The score, and for a check of chunks the split or cut it scores
                        // the chunks of; never the threshold, which a stored score is
                        // compared with again.
                        let mut parts: Vec<String> = chunks
                            .iter()
                            .map(|chunks| hex_of(&self.identity(*chunks)))
                            .collect();
                        parts.extend([
                            hex_of(&self.identity(*model)),
                            (*quantifier).to_owned(),
                            direction.to_owned(),
                        ]);
                        parts.extend(resource_parts(&reads, self.resources));
                        entry.insert(
                            "score_key".into(),
                            J::from(format!("s:{}", hex(&parts.join("\0")))),
                        );
                        entry.insert("kind".into(), J::from("score"));
                    }
                    Form::Number {
                        operator,
                        threshold,
                        ..
                    } => {
                        entry.insert(
                            "number_form".into(),
                            json!({"operator": operator, "threshold": threshold}),
                        );
                        entry.insert("kind".into(), J::from("number"));
                    }
                    Form::Check => {}
                }
                entry.insert("true".into(), J::from(step.on_true.clone()));
                entry.insert("false".into(), J::from(step.on_false.clone()));
                nodes.insert(step.key.clone(), J::Object(entry));
            }
        } else {
            let reads = self.reads(root);
            read.extend(&reads);
            let whole = format!("rule:{}", hex_of(&self.identity(root)));
            root_key = node_id(&whole, &reads, self.resources);
            let mut entry = self.entry(root, &root_key, sources, rule);
            entry.insert("true".into(), J::from(MATCH));
            entry.insert("false".into(), J::from(NO_MATCH));
            nodes.insert(root_key.clone(), J::Object(entry));
            steps.push(Step {
                key: root_key.clone(),
                check: None,
                on_true: MATCH.to_owned(),
                on_false: NO_MATCH.to_owned(),
            });
        }
        let decomposed = matches!(top, Edge::Node(_));
        if collect && decomposed {
            nodes.insert(
                COLLECT.to_owned(),
                json!({"id": COLLECT, "kind": "collect", "label": "collect:", "source_nodes": [],
                       "true": MATCH, "false": NO_MATCH}),
            );
            steps.push(Step {
                key: COLLECT.to_owned(),
                check: None,
                on_true: MATCH.to_owned(),
                on_false: NO_MATCH.to_owned(),
            });
        }
        let mut report =
            json!({"schema_version": SCHEMA_VERSION, "root": root_key, "nodes": nodes});
        let tree_sha256 = hex(&python_json(&report));
        report["tree_sha256"] = J::from(tree_sha256.clone());
        let served: BTreeSet<String> = read
            .models
            .iter()
            .map(|alias| {
                let served = self
                    .resources
                    .models
                    .get(alias)
                    .map_or("", |(_, served)| served.as_str());
                format!("model:{alias}={served}")
            })
            .chain(read.texts.iter().map(|name| {
                format!(
                    "text:{name}={}",
                    self.resources.texts.get(name).map_or("", String::as_str)
                )
            }))
            .collect();
        DecisionShape {
            root: root_key,
            steps,
            checks,
            whole_condition: (!decomposed).then_some(root),
            report,
            tree_sha256,
            config_sha256: hex(&served.into_iter().collect::<Vec<_>>().join("\0")),
        }
    }

    /// A node's entry without its edges: `id`, `kind`, `label`, `source_nodes`.
    fn entry(
        &self,
        node: NodeId,
        id: &str,
        sources: &BTreeMap<NodeId, Vec<usize>>,
        rule: usize,
    ) -> Map<String, J> {
        let mut entry = Map::new();
        entry.insert("id".into(), J::from(id));
        entry.insert("kind".into(), J::from("check"));
        entry.insert("label".into(), J::from(self.label(node, rule)));
        entry.insert(
            "source_nodes".into(),
            J::Array(
                sources
                    .get(&node)
                    .into_iter()
                    .flatten()
                    .map(|at| J::from(format!("n{at}")))
                    .collect(),
            ),
        );
        entry
    }

    /// The authored check as its label prints it (S-G-42), or the rendered IR for a check no
    /// authored expression lowered to on its own.
    fn label(&self, node: NodeId, rule: usize) -> String {
        self.policy.lowered()[rule]
            .authored
            .labels
            .get(&node)
            .cloned()
            .unwrap_or_else(|| super::render::render(self.policy, node, &[]))
    }

    /// Collects the condition's distinct check leaves in authored left-to-right order via
    /// iterative DAG traversal, returning `None` as soon as the count exceeds [`MAX_CHECKS`].
    fn collect_leaves(&self, root: NodeId) -> Option<Vec<NodeId>> {
        let mut leaves = Vec::new();
        let mut visited: HashSet<NodeId> = HashSet::new();
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            let node = self.policy.ir().node(id);
            match node.op {
                Op::And | Op::Or => {
                    for &child in node.children.iter().rev() {
                        if self.policy.ir().node(child).ty == Ty::Bool {
                            stack.push(child);
                        }
                    }
                }
                Op::Not => stack.push(node.children[0]),
                Op::Bool(_) => {}
                _ => {
                    if leaves.len() == MAX_CHECKS {
                        return None;
                    }
                    leaves.push(id);
                }
            }
        }
        Some(leaves)
    }

    /// Evaluates the boolean IR DAG below `root` in iterative post-order into its reduced
    /// ordered decision diagram, visiting each shared IR node once.
    fn build_diagram(
        &self,
        root: NodeId,
        leaf_rank: &HashMap<NodeId, usize>,
        diagram: &mut Diagram,
    ) -> Edge {
        let mut edges: HashMap<NodeId, Edge> = HashMap::new();
        let mut stack: Vec<(NodeId, bool)> = vec![(root, false)];
        while let Some((id, expanded)) = stack.pop() {
            if edges.contains_key(&id) {
                continue;
            }
            if let Some(&rank) = leaf_rank.get(&id) {
                edges.insert(id, diagram.var(rank));
                continue;
            }
            let node = self.policy.ir().node(id);
            match node.op {
                Op::Bool(value) => {
                    edges.insert(id, Edge::Leaf(value));
                }
                Op::Not => {
                    let child = node.children[0];
                    if expanded {
                        let edge = diagram.not(edges[&child]);
                        edges.insert(id, edge);
                    } else {
                        stack.push((id, true));
                        if !edges.contains_key(&child) {
                            stack.push((child, false));
                        }
                    }
                }
                Op::And | Op::Or => {
                    let and = matches!(node.op, Op::And);
                    if expanded {
                        let mut acc = Edge::Leaf(and);
                        for &child in &node.children {
                            if self.policy.ir().node(child).ty != Ty::Bool {
                                continue;
                            }
                            acc = diagram.apply(and, acc, edges[&child]);
                            if acc == Edge::Leaf(!and) {
                                break;
                            }
                        }
                        edges.insert(id, acc);
                    } else {
                        stack.push((id, true));
                        for &child in node.children.iter().rev() {
                            if self.policy.ir().node(child).ty == Ty::Bool
                                && !edges.contains_key(&child)
                            {
                                stack.push((child, false));
                            }
                        }
                    }
                }
                _ => unreachable!("non-boolean leaf must be in leaf_rank"),
            }
        }
        edges[&root]
    }

    fn form(&self, id: NodeId) -> Form {
        let ir = self.policy.ir();
        let node = ir.node(id);
        if let Some(check) = chunk_check(ir, id) {
            // `any` or `all` of chunks or windows whose check of each is one ordered
            // comparison of a score with a fixed bound: the highest or lowest chunk score
            // decides it. An
            // equality, a bound that reads the chunk, and a count of chunks are checks.
            return match (check.filter, self.form(check.body)) {
                (
                    None,
                    Form::Score {
                        quantifier: "none",
                        model,
                        bound,
                        alias,
                        operator: operator @ (">" | ">=" | "<" | "<="),
                        threshold,
                        ..
                    },
                ) => Form::Score {
                    quantifier: match check.every {
                        Every::Any => "any",
                        Every::All => "all",
                    },
                    chunks: Some(check.chunks),
                    model,
                    bound,
                    alias,
                    operator,
                    threshold,
                },
                _ => Form::Check,
            };
        }
        let Op::Compare(op) = node.op else {
            return Form::Check;
        };
        for (side, &child) in node.children.iter().enumerate() {
            let bound = node.children[1 - side];
            let operator = oriented(op, side == 0);
            match &ir.node(child).op {
                Op::Model { alias, operation } if is_score_operation(operation) => {
                    let threshold = match &ir.node(bound).op {
                        Op::Param(name) => json!({"parameter": name}),
                        other => match number(other) {
                            Some(value) => json!(value),
                            None => continue,
                        },
                    };
                    return Form::Score {
                        quantifier: "none",
                        chunks: None,
                        model: child,
                        bound,
                        alias: alias.clone(),
                        operator,
                        threshold,
                    };
                }
                Op::Call("compiler_form:len") if counts_events(ir, ir.node(child).children[0]) => {
                    if let Some(threshold) = number(&ir.node(bound).op) {
                        return Form::Number {
                            size: child,
                            operator,
                            threshold,
                        };
                    }
                }
                _ => {}
            }
        }
        Form::Check
    }

    /// The semantic identity of `id`: its operation with declared strings by their
    /// patterns and linked declarations by name and identity, and its children's identities.
    fn identity(&mut self, root: NodeId) -> [u8; 32] {
        if let Some(&identity) = self.identities.get(&root) {
            return identity;
        }
        let policy = self.policy;
        let patterns = |ids: &[crate::foundation::ir::PatternId]| -> String {
            let listed: Vec<_> = ids.iter().map(|at| policy.ir().pattern(*at)).collect();
            format!("{listed:?}")
        };
        let mut stack: Vec<(NodeId, bool)> = vec![(root, false)];
        while let Some((id, expanded)) = stack.pop() {
            if self.identities.contains_key(&id) {
                continue;
            }
            let node = policy.ir().node(id);
            if !expanded {
                stack.push((id, true));
                for &child in node.children.iter().rev() {
                    if !self.identities.contains_key(&child) {
                        stack.push((child, false));
                    }
                }
                if let Op::Child(at) | Op::CallRule(at) | Op::Value(at) = node.op {
                    let linked = policy.lowered()[at].condition;
                    if !self.identities.contains_key(&linked) {
                        stack.push((linked, false));
                    }
                }
                continue;
            }
            let mut digest = Sha256::new();
            let op = match &node.op {
                Op::Pattern {
                    strings,
                    read,
                    at_least,
                } => format!("Pattern({},{read:?},{at_least:?})", patterns(strings)),
                Op::Strings(strings) => format!("Strings({})", patterns(strings)),
                Op::Capture(string) => format!("Capture({})", patterns(&[*string])),
                Op::Child(at) | Op::CallRule(at) | Op::Value(at) => {
                    let kind = match node.op {
                        Op::Child(_) => "Child",
                        Op::CallRule(_) => "CallRule",
                        _ => "Value",
                    };
                    let linked = self.identities[&policy.lowered()[*at].condition];
                    format!(
                        "{kind}({:?},{})",
                        policy.declarations()[*at].name,
                        hex_of(&linked)
                    )
                }
                other => format!("{other:?}"),
            };
            digest.update((op.len() as u64).to_le_bytes());
            digest.update(op.as_bytes());
            digest.update(format!("{:?}", node.ty).as_bytes());
            for child in &node.children {
                digest.update(self.identities[child]);
            }
            let identity: [u8; 32] = digest.finalize().into();
            self.identities.insert(id, identity);
        }
        self.identities[&root]
    }

    /// The models, texts and transforms below `id`, linked declarations included.
    fn reads(&self, id: NodeId) -> Reads {
        let mut reads = Reads::default();
        let mut stack = vec![id];
        let mut seen = BTreeSet::new();
        while let Some(at) = stack.pop() {
            if !seen.insert(at) {
                continue;
            }
            let node = self.policy.ir().node(at);
            match &node.op {
                Op::Model { alias, .. } => {
                    reads.models.insert(alias.clone());
                }
                Op::TextRef(name) => {
                    reads.texts.insert(name.clone());
                }
                Op::Transform(name) => {
                    reads.transforms.insert(name.clone());
                }
                Op::Child(linked) | Op::CallRule(linked) | Op::Value(linked) => {
                    stack.push(self.policy.lowered()[*linked].condition);
                }
                _ => {}
            }
            stack.extend(node.children.iter().copied());
        }
        reads
    }
}

#[derive(Default)]
struct Reads {
    models: BTreeSet<String>,
    texts: BTreeSet<String>,
    transforms: BTreeSet<String>,
}

impl Reads {
    fn extend(&mut self, other: &Reads) {
        self.models.extend(other.models.iter().cloned());
        self.texts.extend(other.texts.iter().cloned());
        self.transforms.extend(other.transforms.iter().cloned());
    }
}

fn resource_parts(reads: &Reads, resources: &Resources) -> Vec<String> {
    let model = |alias: &String| {
        resources
            .models
            .get(alias)
            .map_or("", |(identity, _)| identity.as_str())
    };
    reads
        .models
        .iter()
        .map(|alias| format!("model:{alias}={}", model(alias)))
        .chain(reads.texts.iter().map(|name| {
            format!(
                "text:{name}={}",
                resources.texts.get(name).map_or("", String::as_str)
            )
        }))
        .chain(reads.transforms.iter().map(|name| {
            format!(
                "transform:{name}={}",
                resources.transforms.get(name).map_or("", String::as_str)
            )
        }))
        .collect()
}

fn node_id(identity: &str, reads: &Reads, resources: &Resources) -> String {
    let mut parts = vec![identity.to_owned()];
    parts.extend(resource_parts(reads, resources));
    format!("t:{}", hex(&parts.join("\0")))
}

/// The nodes a decision tree of the condition `root` labels (S-G-42): the root, which a
/// whole-rule tree labels, and the checks below the `and`, `or` and `not` the condition is
/// built from, as the tree's formula finds them.
#[must_use]
pub fn labelled(
    ir: &crate::foundation::ir::Ir,
    root: NodeId,
) -> std::collections::BTreeSet<NodeId> {
    let mut found = std::collections::BTreeSet::from([root]);
    let mut stack = vec![root];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = ir.node(id);
        match node.op {
            Op::And | Op::Or => stack.extend(
                node.children
                    .iter()
                    .filter(|child| ir.node(**child).ty == Ty::Bool),
            ),
            Op::Not => stack.push(node.children[0]),
            Op::Bool(_) => {}
            _ => {
                found.insert(id);
            }
        }
    }
    found
}

/// A check of chunks: `any` or `all` of a split's chunks, sliced or not (S-E-51), which reads
/// each chunk as the messages its test is evaluated over, or of a cut's token or character
/// windows (S-E-55), each a chunk of the cut's rendering. Evidence also uses this shape
/// to read all predicates of a counted window collection.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChunkCheck {
    /// The quantifier or count's node.
    pub node: NodeId,
    /// The quantifier.
    pub every: Every,
    /// The chunks as the quantifier reads them: the split or cut, or a slice of it.
    pub chunks: NodeId,
    /// The split or cut.
    pub cut: NodeId,
    /// The test of a filtered collection (`[c for c in split(...) if p]`), under the binder.
    pub filter: Option<NodeId>,
    /// The test of each chunk, under the binder.
    pub body: NodeId,
}

impl ChunkCheck {
    /// Whether this collection came from a split rather than a window cut.
    pub(crate) fn is_split(&self, ir: &crate::foundation::ir::Ir) -> bool {
        is_split_collection(ir, self.cut)
    }
}

/// The check of chunks `id` is, if it is one.
pub(crate) fn chunk_check(ir: &crate::foundation::ir::Ir, id: NodeId) -> Option<ChunkCheck> {
    let node = ir.node(id);
    let Op::Quantifier(every) = node.op else {
        return None;
    };
    let mut chunks = node.children[0];
    let mut filter = None;
    if matches!(ir.node(chunks).op, Op::Filter) {
        let inner = ir.node(chunks);
        filter = Some(inner.children[1]);
        chunks = inner.children[0];
    }
    let cut = split_cut(ir, chunks).unwrap_or_else(|| unsliced(ir, chunks));
    let Op::Model { operation, .. } = &ir.node(cut).op else {
        return None;
    };
    let short = operation.rsplit('.').next().unwrap_or(operation);
    matches!(short, "split" | "token_windows" | "char_windows").then_some(ChunkCheck {
        node: id,
        every,
        chunks,
        cut,
        filter,
        body: node.children[1],
    })
}

/// A count of windows kept by a predicate. Every window contributes to the count.
pub(crate) fn counted_windows(ir: &crate::foundation::ir::Ir, id: NodeId) -> Option<ChunkCheck> {
    let count = ir.node(id);
    if !matches!(
        count.op,
        Op::Call("compiler_form:len" | "compiler_form:count")
    ) {
        return None;
    }
    let filter = ir.node(count.children[0]);
    if !matches!(filter.op, Op::Filter) {
        return None;
    }
    let chunks = filter.children[0];
    let cut = unsliced(ir, chunks);
    let Op::Model { operation, .. } = &ir.node(cut).op else {
        return None;
    };
    let short = operation.rsplit('.').next().unwrap_or(operation);
    matches!(short, "token_windows" | "char_windows").then_some(ChunkCheck {
        node: id,
        every: Every::Any,
        chunks,
        cut,
        filter: None,
        body: filter.children[1],
    })
}

/// Whether a comparison counts a split's chunks, optionally filtered by a check.
pub(crate) fn counts_split(ir: &crate::foundation::ir::Ir, id: NodeId) -> bool {
    let node = ir.node(id);
    matches!(node.op, Op::Compare(_))
        && node.children.iter().any(|&side| {
            let count = ir.node(side);
            if !matches!(
                count.op,
                Op::Call("compiler_form:len" | "compiler_form:count")
            ) {
                return false;
            }
            is_split_collection(ir, count.children[0])
        })
}

/// Whether a collection retains the chunks of one split.
pub(crate) fn is_split_collection(ir: &crate::foundation::ir::Ir, id: NodeId) -> bool {
    split_cut(ir, id).is_some()
}

/// Finds the originating cut without changing which items a filter or slice reads.
fn split_cut(ir: &crate::foundation::ir::Ir, mut id: NodeId) -> Option<NodeId> {
    loop {
        let node = ir.node(id);
        match &node.op {
            Op::Slice(..) | Op::Filter => id = node.children[0],
            Op::Model { operation, .. } if operation.rsplit('.').next() == Some("split") => {
                return Some(id);
            }
            _ => return None,
        }
    }
}

fn unsliced(ir: &crate::foundation::ir::Ir, mut id: NodeId) -> NodeId {
    while matches!(ir.node(id).op, Op::Slice(..)) {
        id = ir.node(id).children[0];
    }
    id
}

/// Whether the model operation directly produces a score.
pub(crate) fn is_score_operation(operation: &str) -> bool {
    operation.ends_with("score") || operation.ends_with("classify")
}

/// `op` written with the operand of interest on the left: as authored when `left`, else
/// flipped (`0.5 < score` is `score > 0.5`).
pub(crate) fn oriented(op: Compare, left: bool) -> &'static str {
    match (op, left) {
        (Compare::Eq, _) => "=",
        (Compare::Ne, _) => "!=",
        (Compare::Gt, true) | (Compare::Lt, false) => ">",
        (Compare::Lt, true) | (Compare::Gt, false) => "<",
        (Compare::Ge, true) | (Compare::Le, false) => ">=",
        (Compare::Le, true) | (Compare::Ge, false) => "<=",
    }
}

/// Whether `id`, the operand of a `len`, is a collection of the conversation's items whose
/// size Quarry's `surface_count` atom compares (`counted_events`): a surface, a list
/// section, an accessor of a surface's items such as `get_tool_calls("x")`, the calls of one
/// message such as `messages[-1].tool_calls`, or one slice of any of these; a slice of a
/// slice is no window of one surface.
fn counts_events(ir: &crate::foundation::ir::Ir, id: NodeId) -> bool {
    let node = ir.node(id);
    match &node.op {
        Op::Slice(..) => {
            let sliced = node.children[0];
            !matches!(ir.node(sliced).op, Op::Slice(..)) && events(ir, sliced)
        }
        _ => events(ir, id),
    }
}

/// Whether `id` is a collection of the conversation's items, unsliced ([`counts_events`]).
fn events(ir: &crate::foundation::ir::Ir, id: NodeId) -> bool {
    let node = ir.node(id);
    match &node.op {
        Op::Surface(_) | Op::Call("function:call_sequence") => true,
        Op::Section(_) => node.ty.item().is_some(),
        // The calls of one message of the conversation or a view: `messages[-1].tool_calls`.
        Op::Field(field) if field == "tool_calls" => {
            let message = ir.node(node.children[0]);
            matches!(message.op, Op::Index(_))
                && matches!(ir.node(message.children[0]).op, Op::Surface(_))
        }
        Op::Call(function) => crate::foundation::catalog::catalog()
            .callable(function)
            .and_then(|callable| callable.accessor_surface.as_ref())
            .is_some_and(|surface| !surface.is_null()),
        _ => false,
    }
}

fn number(op: &Op) -> Option<f64> {
    match op {
        Op::Float(bits) => Some(f64::from_bits(*bits)).filter(|value| value.is_finite()),
        Op::Int(digits) => digits.parse::<f64>().ok().filter(|value| value.is_finite()),
        _ => None,
    }
}

fn hex(text: &str) -> String {
    hex_of(&Sha256::digest(text.as_bytes()).into())
}

fn hex_of(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_diagram_shares_a_check_reached_twice_only_when_its_continuations_agree() {
        // (a and b) or (not a and c): a, then b or c.
        let mut diagram = Diagram::new();
        let a = diagram.var(0);
        let b = diagram.var(1);
        let c = diagram.var(2);
        let ab = diagram.apply(true, a, b);
        let not_a = diagram.not(a);
        let not_a_c = diagram.apply(true, not_a, c);
        let Edge::Node(top) = diagram.apply(false, ab, not_a_c) else {
            panic!("a decomposed diagram");
        };
        let (var, high, low) = diagram.nodes[top];
        assert_eq!(var, 0);
        let check = |edge: Edge| match edge {
            Edge::Node(at) => diagram.nodes[at].0,
            Edge::Leaf(_) => usize::MAX,
        };
        assert_eq!((check(high), check(low)), (1, 2));
    }
}
