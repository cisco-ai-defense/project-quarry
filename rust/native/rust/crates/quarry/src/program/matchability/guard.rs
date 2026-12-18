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

//! Reduced ordered decision diagrams for matchability conflict explanations.

use std::collections::HashMap;
use std::sync::Arc;

use super::{Budget, Expr, Model, Monitor, State, Stop, Valuation, bit};

pub(super) const FALSE: usize = 0;
pub(super) const TRUE: usize = 1;

#[derive(Clone, Copy)]
struct Node {
    var: usize,
    hi: usize,
    lo: usize,
}

/// Canonical reduced ordered Boolean decision diagram over ascending `usize` variables.
pub(super) struct Bdd {
    nodes: Vec<Node>,
    unique: HashMap<(usize, usize, usize), usize>,
    not_memo: HashMap<usize, usize>,
    ite_memo: HashMap<(usize, usize, usize), usize>,
    work: usize,
}

impl Bdd {
    pub(super) fn new(work: usize) -> Self {
        Self {
            nodes: vec![
                Node {
                    var: usize::MAX,
                    hi: FALSE,
                    lo: FALSE,
                },
                Node {
                    var: usize::MAX,
                    hi: TRUE,
                    lo: TRUE,
                },
            ],
            unique: HashMap::new(),
            not_memo: HashMap::new(),
            ite_memo: HashMap::new(),
            work,
        }
    }

    fn step(&mut self, budget: &Budget) -> Result<(), Stop> {
        budget.time()?;
        self.work = self.work.checked_sub(1).ok_or(Stop::Checks)?;
        Ok(())
    }

    fn mk(&mut self, var: usize, hi: usize, lo: usize) -> usize {
        if hi == lo {
            return hi;
        }
        if let Some(&id) = self.unique.get(&(var, hi, lo)) {
            return id;
        }
        let id = self.nodes.len();
        self.nodes.push(Node { var, hi, lo });
        self.unique.insert((var, hi, lo), id);
        id
    }

    pub(super) fn var(&mut self, var: usize) -> usize {
        self.mk(var, TRUE, FALSE)
    }

    pub(super) fn not(&mut self, node: usize, budget: &Budget) -> Result<usize, Stop> {
        match node {
            FALSE => return Ok(TRUE),
            TRUE => return Ok(FALSE),
            _ => {}
        }
        if let Some(&cached) = self.not_memo.get(&node) {
            return Ok(cached);
        }
        self.step(budget)?;
        let branch = self.nodes[node];
        let hi = self.not(branch.hi, budget)?;
        let lo = self.not(branch.lo, budget)?;
        let id = self.mk(branch.var, hi, lo);
        self.not_memo.insert(node, id);
        Ok(id)
    }

    pub(super) fn ite(
        &mut self,
        cond: usize,
        then_branch: usize,
        else_branch: usize,
        budget: &Budget,
    ) -> Result<usize, Stop> {
        if cond == TRUE {
            return Ok(then_branch);
        }
        if cond == FALSE {
            return Ok(else_branch);
        }
        if then_branch == else_branch {
            return Ok(then_branch);
        }
        if then_branch == TRUE && else_branch == FALSE {
            return Ok(cond);
        }
        if then_branch == FALSE && else_branch == TRUE {
            return self.not(cond, budget);
        }
        let key = (cond, then_branch, else_branch);
        if let Some(&cached) = self.ite_memo.get(&key) {
            return Ok(cached);
        }
        self.step(budget)?;
        let top = self.nodes[cond]
            .var
            .min(self.nodes[then_branch].var)
            .min(self.nodes[else_branch].var);
        let (c_hi, c_lo) = self.cofactor(cond, top);
        let (t_hi, t_lo) = self.cofactor(then_branch, top);
        let (e_hi, e_lo) = self.cofactor(else_branch, top);
        let hi = self.ite(c_hi, t_hi, e_hi, budget)?;
        let lo = self.ite(c_lo, t_lo, e_lo, budget)?;
        let id = self.mk(top, hi, lo);
        self.ite_memo.insert(key, id);
        Ok(id)
    }

    fn cofactor(&self, node: usize, var: usize) -> (usize, usize) {
        let branch = self.nodes[node];
        if branch.var == var {
            (branch.hi, branch.lo)
        } else {
            (node, node)
        }
    }

    pub(super) fn and(
        &mut self,
        left: usize,
        right: usize,
        budget: &Budget,
    ) -> Result<usize, Stop> {
        self.ite(left, right, FALSE, budget)
    }

    pub(super) fn or(&mut self, left: usize, right: usize, budget: &Budget) -> Result<usize, Stop> {
        self.ite(left, TRUE, right, budget)
    }

    fn equals_bool(&mut self, node: usize, wanted: bool, budget: &Budget) -> Result<usize, Stop> {
        if wanted {
            Ok(node)
        } else {
            self.not(node, budget)
        }
    }

    fn count_at_least(
        &mut self,
        count: usize,
        items: &[usize],
        budget: &Budget,
    ) -> Result<usize, Stop> {
        if count == 0 {
            return Ok(TRUE);
        }
        if count > items.len() {
            return Ok(FALSE);
        }
        if count == 1 {
            let mut acc = FALSE;
            for &item in items {
                acc = self.or(acc, item, budget)?;
            }
            return Ok(acc);
        }
        if count == items.len() {
            let mut acc = TRUE;
            for &item in items {
                acc = self.and(acc, item, budget)?;
            }
            return Ok(acc);
        }
        let mut dp = vec![FALSE; count + 1];
        dp[0] = TRUE;
        for &item in items {
            for j in (1..=count).rev() {
                let with_item = self.and(item, dp[j - 1], budget)?;
                dp[j] = self.or(dp[j], with_item, budget)?;
            }
        }
        Ok(dp[count])
    }

    /// Compiles an `Expr` DAG into a canonical BDD using `leaf` for terminal expressions.
    pub(super) fn compile_expr(
        &mut self,
        expr: &Expr,
        leaf: &impl Fn(&mut Self, &Expr) -> Result<usize, Stop>,
        memo: &mut HashMap<*const (), usize>,
        budget: &Budget,
    ) -> Result<usize, Stop> {
        match expr {
            Expr::Bool(value) => Ok(if *value { TRUE } else { FALSE }),
            Expr::Atom(_) | Expr::Closed(_) | Expr::Verdict(_) | Expr::Completion(_) => {
                leaf(self, expr)
            }
            Expr::Not(item) => {
                let key = Arc::as_ptr(item).cast();
                if let Some(&cached) = memo.get(&key) {
                    return Ok(cached);
                }
                let inner = self.compile_expr(item, leaf, memo, budget)?;
                let value = self.not(inner, budget)?;
                memo.insert(key, value);
                Ok(value)
            }
            Expr::Count(count, items) => {
                let key = Arc::as_ptr(items).cast();
                if let Some(&cached) = memo.get(&key) {
                    return Ok(cached);
                }
                let compiled = items
                    .iter()
                    .map(|item| self.compile_expr(item, leaf, memo, budget))
                    .collect::<Result<Vec<_>, _>>()?;
                let value = self.count_at_least(*count, &compiled, budget)?;
                memo.insert(key, value);
                Ok(value)
            }
            Expr::If(parts) => {
                let key = Arc::as_ptr(parts).cast();
                if let Some(&cached) = memo.get(&key) {
                    return Ok(cached);
                }
                let cond = self.compile_expr(&parts[0], leaf, memo, budget)?;
                let then_branch = self.compile_expr(&parts[1], leaf, memo, budget)?;
                let else_branch = self.compile_expr(&parts[2], leaf, memo, budget)?;
                let value = self.ite(cond, then_branch, else_branch, budget)?;
                memo.insert(key, value);
                Ok(value)
            }
        }
    }

    /// Returns the variable assignments along the first path to `TRUE`, visiting `hi` (true)
    /// edges before `lo` (false) edges, matching Python's `_get_abstract_transitions`.
    pub(super) fn first_true_path(
        &self,
        root: usize,
        budget: &Budget,
    ) -> Result<Option<Vec<(usize, bool)>>, Stop> {
        let mut stack = vec![(root, Vec::new())];
        while let Some((node, path)) = stack.pop() {
            budget.time()?;
            if node == TRUE {
                return Ok(Some(path));
            }
            if node == FALSE {
                continue;
            }
            let branch = self.nodes[node];
            let mut lo_path = path.clone();
            lo_path.push((branch.var, false));
            stack.push((branch.lo, lo_path));
            let mut hi_path = path;
            hi_path.push((branch.var, true));
            stack.push((branch.hi, hi_path));
        }
        Ok(None)
    }

    /// Follows `values` from `root` to a terminal, returning the bitmask of variables tested
    /// in the reduced guard when `values` reaches `TRUE`.
    pub(super) fn path_mask(&self, mut node: usize, values: Valuation) -> Option<Valuation> {
        let mut mask = 0;
        while node >= 2 {
            let branch = self.nodes[node];
            mask |= 1 << branch.var;
            node = if bit(values, branch.var) {
                branch.hi
            } else {
                branch.lo
            };
        }
        (node == TRUE).then_some(mask)
    }
}

impl Model {
    /// Builds the reduced root guard over monitor verdicts and returns the first matching path's
    /// required `(check_index, wanted_match)` outcomes (true edges visited before false edges).
    pub(super) fn reduced_root_requirements(
        &self,
        budget: &Budget,
    ) -> Result<Option<Vec<(usize, bool)>>, Stop> {
        let mut bdd = Bdd::new(65_536);
        let mut memo = HashMap::new();
        let root = bdd.compile_expr(
            &self.root,
            &|bdd, expr| match expr {
                Expr::Verdict(index) => Ok(bdd.var(*index)),
                _ => Err(Stop::Checks),
            },
            &mut memo,
            budget,
        )?;
        bdd.first_true_path(root, budget)
    }

    /// Returns the bitmask of atoms tested by the reduced transition guard for
    /// `state -> target` along `values`, eliminating atoms that cannot change the transition.
    pub(super) fn reduced_transition_mask(
        &self,
        state: &[State],
        target: &[State],
        values: Valuation,
        budget: &Budget,
    ) -> Result<Option<Valuation>, Stop> {
        let mut bdd = Bdd::new(65_536);
        let mut completed: Vec<usize> = Vec::with_capacity(self.monitors.len());
        let mut guard = TRUE;
        for (index, ((monitor, &previous), &wanted)) in
            self.monitors.iter().zip(state).zip(target).enumerate()
        {
            let (next_matched, complete, memory_match) = monitor_transition_guard(
                &mut bdd, monitor, previous, wanted, state, &completed, budget,
            )?;
            completed.push(complete);
            debug_assert_eq!(completed.len(), index + 1);
            let matched_ok = bdd.equals_bool(next_matched, wanted.matched, budget)?;
            guard = bdd.and(guard, matched_ok, budget)?;
            guard = bdd.and(guard, memory_match, budget)?;
        }
        Ok(bdd.path_mask(guard, values))
    }
}

fn monitor_transition_guard(
    bdd: &mut Bdd,
    monitor: &Monitor,
    previous: State,
    wanted: State,
    state: &[State],
    completed: &[usize],
    budget: &Budget,
) -> Result<(usize, usize, usize), Stop> {
    let mut memo = HashMap::new();
    let leaf = |bdd: &mut Bdd, expr: &Expr| match expr {
        Expr::Atom(atom) => Ok(bdd.var(*atom)),
        Expr::Verdict(other) => Ok(if state[*other].matched { TRUE } else { FALSE }),
        Expr::Completion(other) => Ok(completed[*other]),
        _ => Err(Stop::Checks),
    };
    let same_memory = if previous.memory == wanted.memory {
        TRUE
    } else {
        FALSE
    };
    match monitor {
        Monitor::Any(test) => {
            let matched = if previous.matched {
                TRUE
            } else {
                bdd.compile_expr(test, &leaf, &mut memo, budget)?
            };
            Ok((matched, FALSE, same_memory))
        }
        Monitor::All(selected) => {
            let matched = if previous.matched {
                let member = bdd.compile_expr(&selected.member, &leaf, &mut memo, budget)?;
                let not_member = bdd.not(member, budget)?;
                let test = bdd.compile_expr(&selected.test, &leaf, &mut memo, budget)?;
                bdd.or(not_member, test, budget)?
            } else {
                FALSE
            };
            Ok((matched, FALSE, same_memory))
        }
        Monitor::Before {
            left,
            right,
            within,
        } => {
            let seen = previous.memory != 0 && within.is_none_or(|width| previous.memory <= width);
            let complete = if seen {
                bdd.compile_expr(right, &leaf, &mut memo, budget)?
            } else {
                FALSE
            };
            let matched = if previous.matched { TRUE } else { complete };
            let left_bdd = bdd.compile_expr(left, &leaf, &mut memo, budget)?;
            let mem_if_false = if !seen {
                0
            } else if let Some(width) = within {
                if previous.memory == *width {
                    0
                } else {
                    previous.memory + 1
                }
            } else {
                1
            };
            let mem_ok = match (1 == wanted.memory, mem_if_false == wanted.memory) {
                (true, true) => TRUE,
                (true, false) => left_bdd,
                (false, true) => bdd.not(left_bdd, budget)?,
                (false, false) => FALSE,
            };
            Ok((matched, complete, mem_ok))
        }
        Monitor::Until { gates, release } => {
            let complete = if previous.memory != 0 {
                bdd.compile_expr(release, &leaf, &mut memo, budget)?
            } else {
                FALSE
            };
            let matched = if previous.matched { TRUE } else { complete };
            let held = if previous.memory == 0 {
                FALSE
            } else {
                let mut any_member = FALSE;
                let mut any_held = FALSE;
                for gate in gates {
                    let member = bdd.compile_expr(&gate.member, &leaf, &mut memo, budget)?;
                    let test = bdd.compile_expr(&gate.test, &leaf, &mut memo, budget)?;
                    let both = bdd.and(member, test, budget)?;
                    any_member = bdd.or(any_member, member, budget)?;
                    any_held = bdd.or(any_held, both, budget)?;
                }
                let no_member = bdd.not(any_member, budget)?;
                bdd.or(any_held, no_member, budget)?
            };
            let mem_ok = match wanted.memory {
                0 => bdd.not(held, budget)?,
                1 => held,
                _ => FALSE,
            };
            Ok((matched, complete, mem_ok))
        }
    }
}
