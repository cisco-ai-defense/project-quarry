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

//! The Boolean and temporal circuit of a typed rule.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use crate::check::proof::{Operand, Proof, literal_group};
use crate::foundation::ir::AtLeast;
use crate::foundation::ir::Compare;
use crate::foundation::ir::Every;
use crate::foundation::ir::Flow;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::PatternId;
use crate::foundation::ir::PatternRead;
use crate::foundation::ir::Surface;
use crate::load::Policy;

use super::{Atom, Budget, Expr, Model, Monitor, Selection, Stop, Valuation, content};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Closed {
    Predicate(NodeId),
    Rule(usize),
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Read {
    eval: NodeId,
    proof: Option<usize>,
}

struct Compiler<'a> {
    policy: &'a Policy,
    abstract_only: bool,
    monitors: Vec<Monitor>,
    monitor_sources: Vec<(usize, NodeId)>,
    atoms: Vec<Atom>,
    closed: HashMap<Closed, usize>,
    memo: HashMap<(usize, Read, Option<Surface>), Expr>,
    declaration: usize,
    sources: HashMap<usize, Vec<(usize, NodeId)>>,
    end: Instant,
}

pub(super) fn compile(
    policy: &Policy,
    rule: usize,
    abstract_only: bool,
    budget: &Budget,
) -> Result<Model, Stop> {
    let mut compiler = Compiler {
        policy,
        abstract_only,
        monitors: Vec::new(),
        monitor_sources: Vec::new(),
        atoms: Vec::new(),
        closed: HashMap::new(),
        memo: HashMap::new(),
        declaration: rule,
        sources: HashMap::new(),
        end: budget.end,
    };
    let root = compiler.rule(rule, 0)?;
    Ok(Model {
        root,
        monitors: compiler.monitors,
        monitor_sources: compiler.monitor_sources,
        atoms: compiler.atoms,
        closed: compiler.closed.len(),
        sources: compiler.sources,
    })
}

impl<'a> Compiler<'a> {
    fn guard(&self, depth: usize) -> Result<(), Stop> {
        if depth > 128 {
            return Err(Stop::Checks);
        }
        if Instant::now() >= self.end {
            return Err(Stop::Time);
        }
        Ok(())
    }

    fn rule(&mut self, index: usize, depth: usize) -> Result<Expr, Stop> {
        self.guard(depth)?;
        let rule = &self.policy.lowered()[index];
        if !self.abstract_only {
            if rule.collect.is_some() {
                return Err(Stop::Unsupported("collections"));
            }
            if !rule.parameters.is_empty() {
                return Err(Stop::Unsupported("rule parameters"));
            }
        }
        if rule.conversation.is_some() || (depth > 0 && !rule.parameters.is_empty()) {
            if self.abstract_only {
                return Ok(self.closed(Closed::Rule(index)));
            }
            return Err(Stop::Unsupported("rule conversation"));
        }
        let outer = std::mem::replace(&mut self.declaration, index);
        let read = Read {
            eval: rule.condition,
            proof: rule.authored.proof.as_ref().and_then(Proof::root),
        };
        let result = self.expression(read, None, depth + 1);
        self.declaration = outer;
        result
    }

    fn expression(
        &mut self,
        read: Read,
        event: Option<Surface>,
        depth: usize,
    ) -> Result<Expr, Stop> {
        self.guard(depth)?;
        let id = read.eval;
        if read.proof.is_some_and(|at| self.proof().binding(at)) {
            return self.opaque(id, event, "value bindings");
        }
        if let Some(known) = self.memo.get(&(self.declaration, read, event)) {
            return Ok(known.clone());
        }
        let ir = self.policy.ir();
        let node = ir.node(id);
        let expr = match &node.op {
            Op::Bool(value) => Expr::Bool(*value),
            Op::Not => self
                .expression(self.child(read, 0), event, depth + 1)?
                .not(),
            Op::And | Op::Or | Op::AtLeast(_) | Op::Cond => {
                let kids = self.boolean_children(read, event, depth + 1)?;
                match node.op {
                    Op::And | Op::AtLeast(AtLeast::All) => Expr::all(kids),
                    Op::Or => Expr::any(kids),
                    Op::AtLeast(AtLeast::Count(n)) => {
                        Expr::Count(usize::try_from(n).unwrap_or(usize::MAX), kids.into())
                    }
                    Op::Cond => Expr::If(Arc::new(kids.try_into().expect("ternary condition"))),
                    _ => unreachable!(),
                }
            }
            Op::Quantifier(every) if event.is_none() => {
                let Some(selection) = self.selection(read, depth + 1)? else {
                    return self.opaque(id, event, "message surface");
                };
                let monitor = match every {
                    Every::Any => Monitor::Any(selection.holds()),
                    Every::All => Monitor::All(selection),
                };
                Expr::Verdict(self.add(monitor, id)?)
            }
            Op::Flow(_) if event.is_none() => {
                if let Some(index) = self.flow(read, depth + 1)? {
                    Expr::Verdict(index)
                } else {
                    return self.opaque(id, event, "flow operand");
                }
            }
            Op::Child(index) | Op::Value(index) if event.is_none() => {
                self.rule(*index, depth + 1)?
            }
            Op::CallRule(index)
                if event.is_none()
                    && node.children.first().is_some_and(|child| {
                        ir.node(*child).op == Op::Surface(Surface::Messages)
                    }) =>
            {
                self.rule(*index, depth + 1)?
            }
            Op::Call("function:user_said" | "function:assistant_said") if event.is_none() => {
                let Some(selection) = self.selection(read, depth + 1)? else {
                    return self.opaque(id, event, "message helper arguments");
                };
                Expr::Verdict(self.add(Monitor::Any(selection.holds()), id)?)
            }
            _ => self.predicate(id, event)?,
        };
        self.memo
            .insert((self.declaration, read, event), expr.clone());
        Ok(expr)
    }

    fn proof(&self) -> &'a Proof {
        self.policy.lowered()[self.declaration]
            .authored
            .proof
            .as_ref()
            .expect("a proof index has a declaration")
    }

    fn child(&self, read: Read, edge: usize) -> Read {
        Read {
            eval: self.policy.ir().node(read.eval).children[edge],
            proof: read.proof.and_then(|at| self.proof().child(at, edge)),
        }
    }

    fn boolean_children(
        &mut self,
        read: Read,
        event: Option<Surface>,
        depth: usize,
    ) -> Result<Vec<Expr>, Stop> {
        let ir = self.policy.ir();
        let node = ir.node(read.eval);
        if let Some(operands) = read.proof.and_then(|at| self.proof().fold(at)) {
            return operands
                .iter()
                .cloned()
                .map(|operand| match operand {
                    Operand::Child(edge, proof) => self.expression(
                        Read {
                            eval: node.children[edge],
                            proof,
                        },
                        event,
                        depth,
                    ),
                    Operand::Group(edges) => {
                        if let Some(surface) = event
                            && let Some((field, needles)) = literal_group(ir, read.eval, &edges)
                            && self.is_content(field)
                        {
                            self.content_atom(
                                read.eval,
                                Atom::Content(
                                    surface,
                                    content::Test::Contains {
                                        needles,
                                        nocase: false,
                                    },
                                ),
                            )
                        } else {
                            self.opaque(read.eval, event, "substring argument")
                        }
                    }
                })
                .collect();
        }
        (0..node.children.len())
            .map(|edge| self.expression(self.child(read, edge), event, depth))
            .collect()
    }

    fn predicate(&mut self, id: NodeId, event: Option<Surface>) -> Result<Expr, Stop> {
        let ir = self.policy.ir();
        let node = ir.node(id);
        let predicate = match &node.op {
            Op::Compare(compare @ (Compare::Eq | Compare::Ne)) if let Some(surface) = event => {
                let left = node.children[0];
                let right = node.children[1];
                let value = if self.is_content(left) {
                    self.literal(right)
                } else if self.is_content(right) {
                    self.literal(left)
                } else {
                    None
                };
                let Some(value) = value else {
                    let name = if [left, right].iter().any(|operand| {
                        matches!(&ir.node(*operand).op, Op::Field(field) if field == "role")
                    }) {
                        "field 'field:role'"
                    } else {
                        "equality predicate"
                    };
                    return self.opaque(id, event, name);
                };
                let test = self.content_atom(
                    id,
                    Atom::Content(surface, content::Test::Equals(value.to_owned())),
                )?;
                if *compare == Compare::Eq {
                    test
                } else {
                    test.not()
                }
            }
            Op::Contains
                if let Some(surface) = event
                    && self.is_content(node.children[0]) =>
            {
                let Some(needle) = self.literal(node.children[1]) else {
                    return self.opaque(id, event, "substring argument");
                };
                self.content_atom(
                    id,
                    Atom::Content(
                        surface,
                        content::Test::Contains {
                            needles: vec![needle.to_owned()],
                            nocase: false,
                        },
                    ),
                )?
            }
            Op::Member
                if let Some(surface) = event
                    && self.is_content(node.children[0]) =>
            {
                let values = ir.node(node.children[1]);
                if values.op != Op::Array {
                    return self.opaque(id, event, "membership predicate");
                }
                let Some(values) = values
                    .children
                    .iter()
                    .map(|item| self.literal(*item).map(str::to_owned))
                    .collect::<Option<Vec<_>>>()
                else {
                    return self.opaque(id, event, "membership predicate");
                };
                Expr::any(
                    values
                        .into_iter()
                        .map(|value| {
                            self.content_atom(
                                id,
                                Atom::Content(surface, content::Test::Equals(value)),
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                )
            }
            Op::Pattern {
                strings,
                read: PatternRead::Test,
                at_least,
            } if let Some(surface) = event
                && node
                    .children
                    .first()
                    .is_some_and(|node| self.is_content(*node)) =>
            {
                self.patterns(id, surface, strings, *at_least)?
            }
            Op::Regex { .. } => return self.opaque(id, event, "predicate 'regex'"),
            Op::Exists | Op::Capture(_) => return self.opaque(id, event, "value captures"),
            _ => return self.opaque(id, event, "predicate"),
        };
        Ok(predicate)
    }

    fn patterns(
        &mut self,
        id: NodeId,
        surface: Surface,
        strings: &[PatternId],
        at_least: Option<AtLeast>,
    ) -> Result<Expr, Stop> {
        let mut groups = Vec::new();
        for string in strings {
            let pattern = self.policy.ir().pattern(*string);
            if pattern.regex
                || pattern.base64
                || pattern.fullword
                || pattern.valid.is_some()
                || pattern.before.is_some()
                || pattern.after.is_some()
            {
                return self.opaque(
                    id,
                    Some(surface),
                    if pattern.regex {
                        "predicate 'regex'"
                    } else {
                        "string modifier"
                    },
                );
            }
            groups.push(self.content_atom(
                id,
                Atom::Content(
                    surface,
                    content::Test::Contains {
                        needles: pattern.patterns.clone(),
                        nocase: pattern.nocase,
                    },
                ),
            )?);
        }
        Ok(match at_least {
            Some(AtLeast::All) => Expr::all(groups),
            Some(AtLeast::Count(n)) => {
                Expr::Count(usize::try_from(n).unwrap_or(usize::MAX), groups.into())
            }
            None => Expr::any(groups),
        })
    }

    fn selection(&mut self, read: Read, depth: usize) -> Result<Option<Selection>, Stop> {
        self.guard(depth)?;
        let ir = self.policy.ir();
        let id = read.eval;
        let node = ir.node(id);
        match node.op {
            Op::Quantifier(_) => {
                let collection_read = self.child(read, 0);
                let collection = ir.node(collection_read.eval);
                let (collection, filter) = match collection.op {
                    Op::Filter => (
                        ir.node(collection.children[0]),
                        Some(self.child(collection_read, 1)),
                    ),
                    _ => (collection, None),
                };
                let Op::Surface(
                    surface @ (Surface::Messages
                    | Surface::UserMessages
                    | Surface::AssistantMessages),
                ) = collection.op
                else {
                    return Ok(None);
                };
                let mut member = self.atom(Atom::Membership(surface))?;
                if let Some(filter) = filter {
                    member = Expr::all(vec![
                        member,
                        self.expression(filter, Some(surface), depth + 1)?,
                    ]);
                }
                let test = self.expression(self.child(read, 1), Some(surface), depth + 1)?;
                let implies_membership = filter.is_none()
                    && test.grounded_on(surface, &self.atoms)
                    && test.false_without_atoms();
                Ok(Some(Selection {
                    member,
                    test,
                    implies_membership,
                }))
            }
            Op::Call(kind @ ("function:user_said" | "function:assistant_said")) => {
                let surface = if kind == "function:user_said" {
                    Surface::UserMessages
                } else {
                    Surface::AssistantMessages
                };
                let Some(needle) = self.literal(node.children[0]).map(str::to_owned) else {
                    return Ok(None);
                };
                let nocase = match ir.node(node.children[1]).op {
                    Op::Null => true,
                    Op::Bool(sensitive) => !sensitive,
                    _ => return Ok(None),
                };
                Ok(Some(Selection {
                    member: self.atom(Atom::Membership(surface))?,
                    implies_membership: true,
                    test: self.content_atom(
                        id,
                        Atom::Content(
                            surface,
                            content::Test::Contains {
                                needles: vec![needle],
                                nocase,
                            },
                        ),
                    )?,
                }))
            }
            Op::Flow(_) => Ok(self.flow(read, depth + 1)?.map(|index| Selection {
                member: Expr::Completion(index),
                test: Expr::Bool(true),
                implies_membership: false,
            })),
            _ => Ok(None),
        }
    }

    fn alternatives(&mut self, read: Read, depth: usize) -> Result<Option<Vec<Selection>>, Stop> {
        self.guard(depth)?;
        let node = self.policy.ir().node(read.eval);
        if node.op != Op::Or {
            return Ok(self
                .selection(read, depth + 1)?
                .map(|selection| vec![selection]));
        }
        let mut selections = Vec::new();
        let children = if let Some(operands) = read.proof.and_then(|at| self.proof().fold(at)) {
            let mut children = Vec::with_capacity(operands.len());
            for operand in operands {
                let Operand::Child(edge, proof) = *operand else {
                    return Ok(None);
                };
                children.push(Read {
                    eval: node.children[edge],
                    proof,
                });
            }
            children
        } else {
            (0..node.children.len())
                .map(|edge| self.child(read, edge))
                .collect()
        };
        for child in children {
            let Some(items) = self.alternatives(child, depth + 1)? else {
                return Ok(None);
            };
            selections.extend(items);
        }
        Ok(Some(selections))
    }

    fn flow(&mut self, read: Read, depth: usize) -> Result<Option<usize>, Stop> {
        if let Some(Expr::Verdict(index)) = self.memo.get(&(self.declaration, read, None)) {
            return Ok(Some(*index));
        }
        let node = self.policy.ir().node(read.eval);
        let Op::Flow(flow) = node.op else {
            unreachable!("only called for flows")
        };
        let Some(left) = self.alternatives(self.child(read, 0), depth + 1)? else {
            return Ok(None);
        };
        let Some(right) = self.alternatives(self.child(read, 1), depth + 1)? else {
            return Ok(None);
        };
        let right = Expr::any(right.into_iter().map(Selection::holds).collect());
        let monitor = match flow {
            Flow::Before { within, .. } => Monitor::Before {
                left: Expr::any(left.into_iter().map(Selection::holds).collect()),
                right,
                within,
            },
            Flow::Until => Monitor::Until {
                gates: left,
                release: right,
            },
        };
        let index = self.add(monitor, read.eval)?;
        self.memo
            .insert((self.declaration, read, None), Expr::Verdict(index));
        Ok(Some(index))
    }

    fn content_atom(&mut self, source: NodeId, atom: Atom) -> Result<Expr, Stop> {
        let Expr::Atom(index) = self.atom(atom)? else {
            unreachable!("interned an atom");
        };
        self.sources
            .entry(index)
            .or_default()
            .push((self.declaration, source));
        Ok(Expr::Atom(index))
    }

    fn atom(&mut self, atom: Atom) -> Result<Expr, Stop> {
        if let Some(index) = self.atoms.iter().position(|known| *known == atom) {
            return Ok(Expr::Atom(index));
        }
        let index = self.atoms.len();
        if index >= Valuation::BITS as usize {
            return Err(Stop::Checks);
        }
        self.atoms.push(atom);
        Ok(Expr::Atom(index))
    }

    fn add(&mut self, monitor: Monitor, source: NodeId) -> Result<usize, Stop> {
        let index = self.monitors.len();
        if index >= Valuation::BITS as usize {
            return Err(Stop::Checks);
        }
        self.monitors.push(monitor);
        self.monitor_sources.push((self.declaration, source));
        Ok(index)
    }

    fn opaque(
        &mut self,
        id: NodeId,
        event: Option<Surface>,
        what: &'static str,
    ) -> Result<Expr, Stop> {
        if !self.abstract_only {
            return Err(Stop::Unsupported(what));
        }
        if let Some(surface) = event {
            return self.atom(Atom::Opaque(surface, id));
        }
        Ok(self.closed(Closed::Predicate(id)))
    }

    fn closed(&mut self, key: Closed) -> Expr {
        let next = self.closed.len();
        Expr::Closed(*self.closed.entry(key).or_insert(next))
    }

    fn literal(&self, id: NodeId) -> Option<&str> {
        match &self.policy.ir().node(id).op {
            Op::Text(text) => Some(text),
            _ => None,
        }
    }

    fn is_content(&self, id: NodeId) -> bool {
        let node = self.policy.ir().node(id);
        matches!(&node.op, Op::Field(field) if field == "content")
            && node
                .children
                .first()
                .is_some_and(|child| self.policy.ir().node(*child).op == Op::Var(0))
    }
}
