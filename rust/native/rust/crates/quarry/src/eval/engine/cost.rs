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

//! Level and fault precedence for the evaluator. The plan orders folds by whole score,
//! and each strict read offers source positions through its scoped window. A rule's
//! fault precedence does not change its eligibility.

use std::sync::Arc;

use smallvec::{SmallVec, smallvec};

use super::{Evaluation, K, Reopen, Run};
use crate::eval::outcome::Reason;
use crate::eval::span::Collection;
use crate::foundation::failure_type::FailureType;
use crate::foundation::fault::Fault;
use crate::foundation::ir::Cost;
use crate::foundation::ir::Every;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::scheduling::{Level, Wait};
use crate::load::Policy;
use crate::services::value::Value;

/// The fault-precedence contract of a binding, independent of which work it can read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FaultOrder {
    ByPosition,
    ByOrigin,
}

impl FaultOrder {
    pub(super) fn for_rule(policy: &Policy, rule: usize) -> Self {
        if policy.calls_finder(rule) {
            Self::ByOrigin
        } else {
            Self::ByPosition
        }
    }
}

/// Whether an evaluation of `op` leaves nothing unread while its operand `at` waits, so
/// settling that operand opens no work ([`crate::eval::plan::Plan::opens`]): a fold reads its
/// operands past a waiting one, an operation that needs every operand reads them past one
/// ([`Run::strict`]), and the body of a quantifier and a filter, a conditional's branches and
/// a map's mapped value are the operation's last read, item by item. An operation of one
/// operand, such as `not`, has nothing else to read, and a written array's items and a
/// frame's body call no model, so none of them needs an entry. The test
/// `the_table_of_reads_past_a_waiting_operand_is_the_evaluators` below holds every entry, and
/// a construct outside the table, to the evaluator.
pub(crate) fn reads_past_waiting(op: &Op, at: usize) -> bool {
    match op {
        Op::And | Op::Or | Op::AtLeast(_) | Op::Compare(_) | Op::Arith(_) | Op::Member => true,
        Op::Quantifier(_) | Op::Filter | Op::Cond => at > 0,
        Op::Map => at == 1,
        _ => false,
    }
}

/// What [`Run::strict`] has read of an operation's operands.
pub(super) struct Strict<T> {
    /// The values read, in order.
    out: SmallVec<[T; 2]>,
    /// The cheapest class an operand passed over waits for, above the ceiling.
    skipped: Option<Wait>,
    /// The cheapest skip encountered before the currently selected fault.
    skipped_before_fault: Option<Wait>,
    /// The cheapest class of a call in flight, at most the ceiling.
    waiting: Option<Wait>,
    waiting_before_fault: Option<Wait>,
    /// The first fault by class, then source position.
    pub first: Option<(Fault, Cost)>,
    order: FaultOrder,
}

impl<T> Strict<T> {
    pub(super) fn new(count: usize, order: FaultOrder) -> Strict<T> {
        Strict {
            out: SmallVec::with_capacity(count),
            skipped: None,
            skipped_before_fault: None,
            waiting: None,
            waiting_before_fault: None,
            first: None,
            order,
        }
    }

    /// Records operands passed over that wait for `class`, above the ceiling.
    pub(super) fn skip(&mut self, wait: Wait) {
        self.skipped = Some(self.skipped.map_or(wait, |known| self.earlier(known, wait)));
    }

    fn earlier(&self, first: Wait, other: Wait) -> Wait {
        if self.order == FaultOrder::ByOrigin {
            match (first.kind(), other.kind()) {
                (Some(a), Some(b)) if a < b => return first,
                (Some(a), Some(b)) if b < a => return other,
                _ => {}
            }
        }
        first.earlier(other)
    }
}

impl Run<'_> {
    /// The class a fold reads as settled below (S-B-10): operands of a cheaper class come
    /// first. It is the root's pass, or a flow's local read of its outcomes.
    pub(super) fn level(&self) -> Level {
        self.pass.min(self.ceiling)
    }

    /// Runs `read` under a ceiling of at most `class`.
    pub(super) fn under<T>(&mut self, level: Level, read: impl FnOnce(&mut Self) -> T) -> T {
        let ceiling = self.ceiling;
        self.ceiling = ceiling.min(level);
        let out = read(self);
        self.ceiling = ceiling;
        out
    }

    pub(super) fn admitting(&self) -> bool {
        self.level() >= self.admission_level
    }

    /// During discovery, a finder can read the work needed to supply its input.
    pub(super) fn with_finder_prerequisite<T>(
        &mut self,
        level: Option<Level>,
        read: impl FnOnce(&mut Self) -> T,
    ) -> T {
        match level {
            Some(level) => self.with_finder_prerequisite_at(true, level, read),
            None => read(self),
        }
    }

    pub(super) fn with_finder_prerequisite_at<T>(
        &mut self,
        needed: bool,
        level: Level,
        read: impl FnOnce(&mut Self) -> T,
    ) -> T {
        if !needed || self.settled_only || self.ceiling < level && !self.temporal_probe {
            return read(self);
        }
        let level = self
            .finder_prerequisite
            .map_or(level, |outer| outer.min(level));
        let saved = self.finder_prerequisite.replace(level);
        let saved_ceiling = self.ceiling;
        if !self.temporal_probe {
            self.ceiling = Level::MAX;
        }
        let result = read(self);
        self.ceiling = saved_ceiling;
        self.finder_prerequisite = saved;
        result
    }

    pub(super) fn scheduled_level(&self, kind: Cost, level: Level) -> Level {
        if kind == Cost::Paid {
            self.finder_prerequisite.unwrap_or(level)
        } else {
            level
        }
    }

    pub(super) fn require_site(&mut self, id: NodeId, kind: Cost) -> Result<(), Fault> {
        self.require_level(kind, self.plan.schedule.own[id.index()].level)
    }

    /// Check precedence before the dispatcher observes a request or reserves its place.
    pub(super) fn require_level(&mut self, kind: Cost, original: Level) -> Result<(), Fault> {
        let level = self.scheduled_level(kind, original);
        if kind == Cost::Paid && self.finder_prerequisite.is_none() {
            if self.finder_discovery.is_some() || self.finder_pending {
                self.finder_deferred =
                    Some(self.finder_deferred.map_or(level, |min| min.min(level)));
                return Err(Fault::suspended(Wait::finder_barrier(level)));
            }
            if self.temporal_probe && self.fault_order == FaultOrder::ByOrigin {
                return Err(Fault::suspended(Wait::finder_barrier(level)));
            }
            if let Some(wait) = self.future_prefix {
                return Err(Fault::suspended(wait));
            }
        }
        if level > self.ceiling
            || self.temporal_probe && kind >= Cost::Finder
            || self
                .kind_limit
                .is_some_and(|limit| kind >= limit && self.finder_prerequisite.is_none())
        {
            return Err(Fault::suspended(Wait::future(level).with_kind(kind)));
        }
        Ok(())
    }

    /// A call waiting for an argument holds the dispatch prefix only when both the call
    /// and the argument's pending work can run under this ceiling (S-B-10, S-B-15).
    pub(super) fn pending_argument(
        &mut self,
        id: NodeId,
        class: Cost,
        fault: Fault,
        model_input: bool,
    ) -> Fault {
        if self.answers_only()
            || fault.wait().level > self.ceiling
            || fault.wait().is_finder_barrier()
        {
            return fault;
        }
        if let Err(waiting) = self.require_site(id, class) {
            return waiting;
        }
        if !self.no_effects {
            self.note_admission_hold();
            let effects = self.admission_effects();
            if model_input {
                effects.defer_input();
            } else {
                effects.defer();
            }
        }
        fault
    }

    /// Reads the `count` operands of an operation that needs every one unless one fails, each
    /// with `read` (S-B-10). Operands are visited in source order. A pending operand lets the
    /// others offer their calls to the same dispatch window (S-B-15). A stop ends the read.
    /// In finder rules, later operands can still supply a cheaper fault (S-B-6). Other rules
    /// stop visiting operands at the first fault and wait for any earlier pending operand.
    pub(super) fn strict<T>(
        &mut self,
        count: usize,
        mut read: impl FnMut(&mut Self, usize) -> Result<T, Fault>,
    ) -> Result<SmallVec<[T; 2]>, Fault> {
        match count {
            0 => Ok(SmallVec::new()),
            1 => read(self, 0).map(|value| smallvec![value]),
            _ => self.with_admission_scope("strict", |run| run.strict_operands(count, read)),
        }
    }

    pub(super) fn strict_operands<T>(
        &mut self,
        count: usize,
        mut read: impl FnMut(&mut Self, usize) -> Result<T, Fault>,
    ) -> Result<SmallVec<[T; 2]>, Fault> {
        let mut strict = Strict::new(count, self.fault_order);
        for at in 0..count {
            self.admission_member(at);
            let Some(ceiling) = self.strict_ceiling(&strict) else {
                break;
            };
            let value =
                self.with_strict_limit(&strict, |run| run.under(ceiling, |this| read(this, at)));
            self.settle_admission_member(!value.as_ref().is_err_and(Fault::is_pending));
            Self::strict_add(&mut strict, ceiling, self.rank, value)?;
        }
        let outcome = Self::strict_end(strict);
        self.settle_admission_scope(!outcome.as_ref().is_err_and(Fault::is_pending));
        outcome
    }

    /// The ceiling for the next operand. Fault precedence is tracked separately by kind.
    pub(super) fn strict_ceiling<T>(&self, strict: &Strict<T>) -> Option<Level> {
        let decided = strict
            .first
            .as_ref()
            .is_some_and(|(_, kind)| *kind == Cost::Pure || strict.order == FaultOrder::ByPosition);
        (!decided).then_some(self.ceiling)
    }

    pub(super) fn with_strict_limit<T, R>(
        &mut self,
        strict: &Strict<T>,
        read: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let saved = self.kind_limit;
        let predecessor = self.strict_predecessor;
        if let Some((_, kind)) = &strict.first {
            self.kind_limit = Some(saved.map_or(*kind, |outer| outer.min(*kind)));
        }
        if let Some(wait) = strict.waiting.or(strict.skipped) {
            self.strict_predecessor =
                Some(predecessor.map_or(wait, |outer| strict.earlier(outer, wait)));
        }
        let result = read(self);
        self.kind_limit = saved;
        self.strict_predecessor = predecessor;
        result
    }

    /// Adds the operand's value, wait, or fault to the strict read. A stop ends it immediately.
    pub(super) fn strict_add<T>(
        strict: &mut Strict<T>,
        ceiling: Level,
        read_kind: Cost,
        value: Result<T, Fault>,
    ) -> Result<(), Fault> {
        match value {
            Ok(value) => strict.out.push(value),
            Err(fault) if fault.is_pending() => {
                let wait = fault.wait();
                if wait.level > ceiling {
                    strict.skip(wait);
                } else {
                    strict.waiting = Some(
                        strict
                            .waiting
                            .map_or(wait, |known| strict.earlier(known, wait)),
                    );
                }
            }
            Err(fault) if fault.is_stop() => {
                // A submitted later operand can also hit the cap when it tries to retry.
                if fault.failure_type == FailureType::ModelCallLimit
                    && let Some(wait) = strict.waiting.or(strict.skipped)
                {
                    return Err(Fault::suspended(wait));
                }
                return Err(fault);
            }
            Err(fault) => {
                let kind = fault.origin.unwrap_or(read_kind);
                if strict.first.as_ref().is_none_or(|(_, known)| kind < *known) {
                    strict.skipped_before_fault = strict.skipped;
                    strict.waiting_before_fault = strict.waiting;
                    strict.first = Some((fault, kind));
                }
            }
        }
        Ok(())
    }

    /// Returns the values or the winning fault. An earlier pending operand can supply a
    /// source-ordered fault. For origin order, a pending operand can supply a cheaper fault
    /// or tie a later finder prerequisite fault met ahead of that kind's walk.
    pub(super) fn strict_end<T>(strict: Strict<T>) -> Result<SmallVec<[T; 2]>, Fault> {
        let wait = match (strict.first, strict.waiting, strict.skipped) {
            (Some(_), Some(wait), _) | (Some(_), None, Some(wait))
                if strict.order == FaultOrder::ByPosition =>
            {
                wait
            }
            (Some((_, kind)), _, _)
                if let Some(wait) = strict.waiting_before_fault
                    && wait.kind().is_none_or(|pending| pending <= kind) =>
            {
                wait
            }
            (Some((_, kind)), _, _)
                if let Some(wait) = strict.skipped_before_fault
                    && wait.kind().is_none_or(|pending| pending <= kind) =>
            {
                wait
            }
            (Some((_, kind)), Some(wait), _)
                if wait.kind().is_none_or(|pending| pending < kind) =>
            {
                wait
            }
            (Some((_, kind)), _, Some(wait))
                if wait.kind().is_some_and(|pending| pending < kind) =>
            {
                wait
            }
            (Some((fault, _)), _, _) => return Err(fault),
            (None, Some(wait), _) | (None, None, Some(wait)) => wait,
            (None, None, None) => return Ok(strict.out),
        };
        Err(Fault::suspended(wait))
    }

    /// Whether the walk reads only replies already resolved: past an answer that opens work
    /// cheaper than its call, until the walks start again ([`Run::walk`]). A read that waits
    /// for a reply there is unsettled without asking, and no reply past it is read until the
    /// walks start again from the cheapest class (S-B-10, S-B-12).
    pub(super) fn answers_only(&self) -> bool {
        self.fresh
            .is_some_and(|reopen| reopen.finder || reopen.min.is_some())
    }

    /// Whether a comprehension's or a quantifier's read ends at an item that, read under
    /// `ceiling`, waits for a call of `class`. While the walk reads only resolved replies
    /// ([`Run::answers_only`]), an item that waits for a call at or below the ceiling waits
    /// for a reply that has not arrived; past it no answer is read before the walks start
    /// again, as past an unsettled read (S-B-12), and the walks that start again read the
    /// later items. So a walk past an answer reads the items whose answers arrived, up to the
    /// first that did not, and each answer costs the items it settles, not the collection's
    /// length.
    pub(super) fn ends_read(&self, wait: Wait, ceiling: Level) -> bool {
        self.answers_only() && wait.level <= ceiling
    }

    /// Whether a later source position precedes an earlier one by prefix and score.
    pub(super) fn reads_first(&self, later: NodeId, earlier: NodeId, env: &[Value]) -> bool {
        let priority = |id: NodeId| {
            (
                !self.settled_before(id, env),
                self.plan.schedule.estimates[id.index()],
            )
        };
        priority(later) < priority(earlier)
    }

    /// The class an unknown or an unsent check ranks at (S-B-6, S-B-10): `own`, the class of
    /// the read that met it, in a rule that calls a PII finder, so the first is the first by
    /// class whatever order the reads ran in; in any other rule `position`, the class of the
    /// place it is at, as before the finder class (KI-369).
    pub(super) fn rank_class(&self, own: Cost, position: Cost) -> Cost {
        if self.fault_order == FaultOrder::ByOrigin {
            own
        } else {
            position
        }
    }

    /// The reason of `fault`, met at the position being read (S-B-6). In a rule that calls a
    /// PII finder it ranks at the fault's own class, the class of the read that created it,
    /// at the path that read is at, so the first unknown is the first by class, then source
    /// path, whatever order the reads ran in; `class` is the rank of a fault that carries
    /// none. Any other rule ranks it at `class`, the position's class or its pass, at the
    /// position (KI-369).
    pub(super) fn reason(&self, fault: Fault, class: Cost) -> Arc<Reason> {
        if self.fault_order == FaultOrder::ByPosition {
            return Arc::new(Reason {
                fault,
                class,
                path: Arc::from(self.path.as_slice()),
            });
        }
        let class = fault.origin.unwrap_or(class);
        let path: Arc<[u32]> = self.path.iter().chain(fault.at.iter()).copied().collect();
        Arc::new(Reason { fault, class, path })
    }

    /// The fault of `reason`, read as a value at a position whose path is `base` long: it
    /// keeps its class and its path below the position, so a read of it elsewhere ranks it
    /// where it was met (S-B-6).
    pub(super) fn fault_of(reason: &Reason, base: usize) -> Fault {
        let mut fault = reason.fault.clone();
        if !fault.is_pending() {
            fault.origin = Some(reason.class);
            fault.at = Arc::from(reason.path.get(base..).unwrap_or_default());
        }
        fault
    }

    /// A memoized boolean part's entry: its value, with an unknown's path kept below the part
    /// so later reads at other occurrences rank it at the occurrence's path, and the dearest
    /// own class among the reads that gave it (S-B-6).
    pub(super) fn memo_entry(&self, k: &K, rank: Cost) -> (K, Cost) {
        let k = match k {
            K::U(reason) if self.fault_order == FaultOrder::ByOrigin => K::U(Arc::new(Reason {
                fault: Self::fault_of(reason, self.path.len()),
                class: reason.class,
                path: Arc::from([]),
            })),
            K::U(reason) => K::U(Arc::new(Reason {
                fault: reason.fault.clone(),
                class: reason.class,
                path: Arc::from(reason.path.get(self.path.len()..).unwrap_or_default()),
            })),
            other => other.clone(),
        };
        (k, rank)
    }

    /// Whether memoized unknown `k` takes the place of `known` in a fold that reads both, in
    /// a rule that calls a PII finder: each ranks where it was met below the position that
    /// keeps them ([`Run::memo_entry`]), as their reads there would.
    pub(super) fn entry_replaces(k: &K, known: &K) -> bool {
        let at = |reason: &Reason| Reason {
            fault: reason.fault.clone(),
            class: reason.class,
            path: Arc::clone(&reason.fault.at),
        };
        match (k, known) {
            (K::U(k), K::U(known)) => at(k).dominates(&at(known)),
            _ => false,
        }
    }

    /// The value of a memoized part's `entry` read at the position being read: an unknown
    /// ranks at this occurrence's path, and the reads that gave it rank the computation in
    /// progress, as a fresh read's would (S-B-6).
    pub(super) fn memo_read(&mut self, entry: &(K, Cost)) -> K {
        let (k, rank) = entry;
        self.rank = self.rank.max(*rank);
        match k {
            K::U(reason) if self.fault_order == FaultOrder::ByOrigin => {
                K::U(self.reason(reason.fault.clone(), reason.class))
            }
            K::U(reason) => {
                let path: Arc<[u32]> = self
                    .path
                    .iter()
                    .chain(reason.path.iter())
                    .copied()
                    .collect();
                K::U(Arc::new(Reason {
                    fault: reason.fault.clone(),
                    class: reason.class,
                    path,
                }))
            }
            other => other.clone(),
        }
    }

    /// Whether this binding consumed the resolved value within its settled prefix.
    pub(super) fn settled_before(&self, id: NodeId, env: &[Value]) -> bool {
        let index = id.index();
        let node_settled = self
            .prefix_nodes
            .get(index / 64)
            .is_some_and(|word| word & (1 << (index % 64)) != 0);
        if !node_settled && self.prefix_settled.is_empty() {
            return false;
        }
        let key = self.key(id, env);
        if key.node_only() {
            node_settled
        } else {
            self.prefix_settled.contains(&key)
        }
    }

    /// Records settled values for the overlay after their reads reached the binding's prefix.
    pub(super) fn note_prefix_settled(&mut self, id: NodeId, env: &[Value], k: &K) {
        let settled = match k {
            K::Pending(_) => false,
            K::U(reason) => !reason.fault.is_stop(),
            K::T | K::F => true,
        };
        if settled
            && self.plan.priority_parts[id.index()]
            && !self.unsettled
            && !self.spare
            && !self.no_effects
            && !self.settled_only
        {
            let key = self.key(id, env);
            if key.node_only() {
                let index = id.index();
                let word = index / 64;
                if self.prefix_nodes.len() <= word {
                    self.prefix_nodes.resize(word + 1, 0);
                }
                self.prefix_nodes[word] |= 1 << (index % 64);
            } else {
                self.prefix_settled.insert(key);
            }
        }
    }

    pub(super) fn held(&self, level: Level) -> Wait {
        if self.unsettled {
            Wait::held_by(level, self.unsettled_wait)
        } else {
            Wait::held(level)
        }
    }

    /// Carries a wait out of this read after marking its unsettled prefix.
    pub(super) fn suspend(&mut self, wait: Wait) -> Fault {
        self.unsettle(wait);
        Fault::suspended(wait)
    }

    /// Marks the round unsettled from a read of class `class` on, unless it already is
    /// (S-B-12).
    pub(super) fn unsettle(&mut self, wait: Wait) {
        if !self.unsettled {
            self.unsettled = true;
            self.unsettled_wait = wait;
        }
    }
}

impl Run<'_> {
    /// Reads a comprehension's filter and mapped value in its scoped window.
    pub(super) fn comprehension(
        &mut self,
        id: NodeId,
        items: super::derive::ComprehensionInput<'_>,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let ir = self.policy.ir();
        let peers = items.len() > 1
            && crate::load::decision::is_split_collection(ir, ir.node(id).children[0]);
        self.with_chunk_scope("comprehension", peers, |run| {
            let outcome = run.kept_comprehension(id, items, env);
            run.settle_admission_scope(!outcome.as_ref().is_err_and(Fault::is_pending));
            outcome
        })
    }

    /// `read`'s value and the latest binding-cache entry it read.
    pub(super) fn latest_of<T>(&mut self, read: impl FnOnce(&mut Self) -> T) -> (T, u32) {
        let Some(outer) = self.latest else {
            return (read(self), 0);
        };
        self.latest = Some(0);
        let value = read(self);
        let latest = self.latest.expect("a composed rule tracks its latest read");
        self.latest = Some(outer.max(latest));
        (value, latest)
    }

    pub(super) fn note_latest(&mut self, seq: u32) {
        if let Some(latest) = &mut self.latest {
            *latest = (*latest).max(seq);
        }
    }

    /// Whether, in a rule that calls a PII finder, an item's body settled before its
    /// membership and decided the item, so the evaluation did not need the membership.
    pub(super) fn body_settled_first(
        &mut self,
        test: NodeId,
        body: NodeId,
        every: Every,
        env: &mut Vec<Value>,
    ) -> bool {
        let (k, body_at) = self.latest_of(|this| this.truth(body, env));
        if !matches!((every, &k), (Every::Any, K::F) | (Every::All, K::T)) {
            return false;
        }
        let (member, member_at) = self.latest_of(|this| this.truth(test, env));
        matches!(member, K::Pending(_)) || body_at < member_at
    }

    /// Reads membership and the test in evaluator order, preserving both for an `until` gate.
    pub(super) fn member_and_test(
        &mut self,
        filter: NodeId,
        test: NodeId,
        env: &mut Vec<Value>,
    ) -> (Option<K>, Option<K>, K) {
        let (member, k) = match self.item_parts(filter, test, false, env) {
            (member, Some(k)) => (
                member.unwrap_or(K::Pending(
                    Wait::held(self.plan.schedule.levels[filter.index()])
                        .with_kind(self.policy.ir().facts(filter).cost),
                )),
                k,
            ),
            (Some(member), None) => (member, K::F),
            (None, None) => unreachable!("an item reads one of its parts"),
        };
        let value = match (&member, &k) {
            (_, K::F) | (K::F, _) => K::F,
            (K::T, k) => k.clone(),
            (K::Pending(a), K::Pending(b)) => K::Pending(a.earlier(*b)),
            (K::Pending(class), _) | (_, K::Pending(class)) => K::Pending(*class),
            (K::U(a), K::U(b)) if self.fault_order == FaultOrder::ByOrigin && b.dominates(a) => {
                K::U(Arc::clone(b))
            }
            (K::U(reason), _) => K::U(Arc::clone(reason)),
        };
        (Some(member), Some(k), value)
    }
}

impl Evaluation<'_> {
    /// Walks the rule's reachable levels, evaluating its conversation before its condition.
    /// A reply can reopen the lowest newly reachable level.
    pub(super) fn condition(
        &mut self,
        env: &mut Vec<Value>,
        collection: &mut Option<Result<Collection, Fault>>,
    ) -> Option<K> {
        let rule = self.rule;
        self.walk_levels(|run| run.walk(rule, env, collection))
    }

    /// Verdicts and split evidence share the same level and finder restart policy.
    pub(super) fn walk_levels(
        &mut self,
        mut walk: impl FnMut(&mut Run<'_>) -> Option<K>,
    ) -> Option<K> {
        let run = &mut self.run;
        let rule = self.rule;
        let mut from = self.reached;
        loop {
            run.fresh = Some(Reopen::default());
            run.finder_deferred = None;
            let mut result = Some(K::Pending(Wait::future(Level::Pure)));
            let planned = &run.plan.rule_levels[rule];
            let levels = &planned.levels;
            let mut next = from;
            for &pass in &levels[levels.partition_point(|level| *level < from)..] {
                if pass < next {
                    if pass == Level::Local {
                        // Resumed rounds still start at the normal Local floor.
                        self.reached = self.reached.max(Level::Local);
                    }
                    continue;
                }
                #[cfg(test)]
                self.visited_levels.push(pass);
                run.pass = pass;
                result = run.under(pass, &mut walk);
                let settled = !matches!(result, Some(K::Pending(_)));
                if settled || run.answers_only() {
                    break;
                }
                if pass < run.admission_level && !run.unsettled {
                    self.reached = pass.max(self.reached);
                }
                // While a finder call is unsettled no paid call is asked or read (S-B-10), so
                // the paid walk would read nothing the finder walk did not.
                if run.finder_pending {
                    self.reached = self.reached.max(pass);
                    break;
                }
                if run
                    .finder_discovery
                    .is_some_and(|discovery| pass >= discovery)
                {
                    run.finder_discovery = None;
                    if let Some(deferred) = run.finder_deferred.take() {
                        run.fresh = Some(Reopen {
                            min: Some(deferred.min(pass)),
                            finder: false,
                        });
                        break;
                    }
                }
                // A future wait in a finder-free walk reports the first level with work.
                // Preserve a required Local probe and any observation or shared-read walks.
                if let Some(K::Pending(wait)) = result.as_ref()
                    && wait.is_future_of(pass)
                    && run.fault_order == FaultOrder::ByPosition
                    && !run.unsettled
                    && run.meter.is_none()
                    && !run.tracking_fold_reads()
                    && !crate::services::shared_reads::binding_waits()
                {
                    next = if pass < Level::Local && !planned.optional_initial_local {
                        wait.level.min(Level::Local)
                    } else {
                        wait.level
                    };
                }
            }
            let reopen = run.fresh.take().unwrap_or_default();
            let reopened = reopen.level(planned.finder_floor);
            let Some(reopened) =
                reopened.filter(|_| !matches!(result, Some(K::T | K::F | K::U(_))))
            else {
                return result;
            };
            // The answer was read while no read was unsettled, so every read left unsettled
            // came after it; the walk that starts again reads each of them again in canonical
            // order.
            run.unsettled = false;
            run.finder_pending = false;
            if reopen.finder {
                run.finder_discovery = planned.discovery;
            }
            run.pass_memo.restart();
            from = reopened;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::collections::BTreeSet;
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::Mutex;

    use super::super::{Evaluation, Reopen, ScanState};
    use super::{Level, reads_past_waiting};
    use crate::config::{Configuration, yaml::read_bytes};
    use crate::eval::effects::{
        Answered, Asked, Effect, Effects, ReadSite, Request, ScheduledRead,
    };
    use crate::eval::input::{Admission, admit};
    use crate::eval::plan::Plan;
    use crate::foundation::ir::Cost;
    use crate::foundation::ir::NodeId;
    use crate::foundation::ir::Op;
    use crate::foundation::numbers::Int;
    use crate::load::Environment;
    use crate::load::Finder;
    use crate::load::Model;
    use crate::load::Policy;
    use crate::load::Source;
    use crate::load::Version;
    use crate::load::load;
    use crate::services::conversation::Input;
    use crate::services::conversation::Limits;
    use crate::services::conversation::Reads;
    use crate::services::json::Json;
    use crate::services::value::Value;
    use crate::tokens::LocalTokenizer;
    use crate::tokens::alias::AliasTokens;
    use crate::tokens::alias::Counter;

    /// Effects that answer every call of `f1` with no spans, when `answer` holds, and leave
    /// every other call pending, recording the calls read.
    struct Recording {
        answer: bool,
        read: Mutex<BTreeSet<String>>,
    }

    impl Recording {
        fn reply(&self, request: &Request) -> Asked {
            let Effect::Model { alias, .. } = &request.effect;
            self.read.lock().unwrap().insert(alias.clone());
            if self.answer && alias == "f1" {
                let empty = Value::List(Arc::from([
                    Value::Int(Int::Small(0)),
                    Value::List(Arc::from([])),
                ]));
                return Asked::Ready(Ok(empty));
            }
            Asked::Pending
        }
    }

    impl Effects for Recording {
        fn ask(&self, request: &Request, _input: &Input) -> Asked {
            self.reply(request)
        }

        fn scheduled_read(
            &self,
            request: &Request,
            _input: &Input,
            site: ReadSite<'_>,
            attribution: Option<&mut Answered>,
        ) -> ScheduledRead {
            match self.reply(request) {
                Asked::Ready(reply) => {
                    if let Some(committed) = site.committed {
                        *committed = Some(0);
                    }
                    if let Some(attribution) = attribution {
                        *attribution = Answered::Own;
                    }
                    ScheduledRead::Ready(reply)
                }
                Asked::Pending => ScheduledRead::Held,
            }
        }

        fn admits_more(&self, _: &[crate::eval::effects::ScopeCursor]) -> bool {
            true
        }
    }

    fn policy(source: &str) -> Policy {
        let mut environment = Environment::empty(Version::parse("2.0.0a1").unwrap());
        for alias in ["f1", "f2"] {
            let model = Model {
                operations: BTreeSet::from(["spans".to_owned(), "spans_unthresholded".to_owned()]),
                ..Model::default()
            };
            environment.models.insert(alias.to_owned(), model);
            let finder = Finder {
                one_at_a_time: false,
                gates: false,
            };
            environment.finders.insert(alias.to_owned(), finder);
        }
        let paid = Model {
            operations: BTreeSet::from(["classify".to_owned()]),
            ..Model::default()
        };
        environment.models.insert("p".to_owned(), paid);
        let sources = [Source {
            name: "inline:0".to_owned(),
            text: source.to_owned(),
        }];
        let config = read_bytes(b"config_version: 3\nmodels:\n  finder:\n    adapter: pii_finders\n    model: iban_code\n    spans:\n      input: {builder: content_join_ideographic_full_stop}\n      output: {category: PII}\n").unwrap().unwrap();
        let config = Configuration::from_mapping(&config, Path::new("."), false).unwrap();
        let tokens = Arc::new(AliasTokens::of(&config.models["finder"]).unwrap());
        for alias in ["f1", "f2"] {
            environment.models.get_mut(alias).unwrap().tokens = Some(Arc::clone(&tokens));
        }
        let mut split = (*tokens).clone();
        split.counter = Some(Counter::Local(Arc::new(LocalTokenizer::from_file_bytes(
            br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#,
        ).unwrap())));
        environment.models.insert(
            "t".to_owned(),
            Model {
                tokens: Some(Arc::new(split)),
                operations: BTreeSet::from(["input_tokens".to_owned()]),
                ..Model::default()
            },
        );
        load(&sources, &environment).unwrap()
    }

    fn fixture<T>(
        policy: &Policy,
        answer: bool,
        run: impl FnOnce(&mut Evaluation<'_>) -> T,
    ) -> (BTreeSet<String>, T) {
        let plan = Plan::new(policy);
        fixture_with_plan(policy, &plan, answer, run)
    }

    fn fixture_with_plan<T>(
        policy: &Policy,
        plan: &Plan,
        answer: bool,
        run: impl FnOnce(&mut Evaluation<'_>) -> T,
    ) -> (BTreeSet<String>, T) {
        let rule = policy
            .declarations()
            .iter()
            .position(|declared| declared.name == "R")
            .unwrap();
        let json = Json::parse(
            r#"{"messages": [{"role": "user", "content": "one"}, {"role": "user", "content": "two"}]}"#,
            false,
        )
        .unwrap();
        let read = &policy.rule_reads()[rule];
        let reads = Reads {
            chat: read.chat,
            tools: read.tools,
            sections: read.sections.clone(),
            timeline: read.timeline,
        };
        let limits = Limits::default();
        let Admission::Admitted(input) = admit(
            &json,
            &reads,
            &BTreeMap::new(),
            &limits,
            &[],
            &crate::extension::input::Adapted::default(),
        ) else {
            panic!("admitted")
        };
        let effects = Recording {
            answer,
            read: Mutex::default(),
        };
        let scan = ScanState::new(policy, plan, &input, &limits);
        let params = BTreeMap::new();
        let mut evaluation = Evaluation::new(
            &scan,
            rule,
            &params,
            None,
            &effects,
            crate::services::stop::StopView::default(),
        );
        let result = run(&mut evaluation);
        (effects.read.into_inner().unwrap(), result)
    }

    /// The aliases one finder walk of rule `R` reads, with `f1` answered or not.
    fn walk(policy: &Policy, answer: bool) -> BTreeSet<String> {
        fixture(policy, answer, |evaluation| {
            let run = &mut evaluation.run;
            let rule = evaluation.rule;
            assert_eq!(run.fault_order, super::FaultOrder::ByOrigin);
            run.pass = Level::Finder;
            run.fresh = Some(Reopen::default());
            let _ = run.under(Level::Finder, |run| {
                run.walk(rule, &mut Vec::new(), &mut None)
            });
        })
        .0
    }

    #[test]
    fn a_finder_free_rule_skips_unneeded_levels_before_its_call() {
        let policy = policy(
            r#"rule "R"
condition:
    model("p").classify(messages) > 0.5 if user_said("one")
        else model("t").input_tokens("unused") > 0
"#,
        );
        let (seen, (initial, resumed)) = fixture(&policy, false, |evaluation| {
            assert_eq!(evaluation.run.fault_order, super::FaultOrder::ByPosition);
            let plan = evaluation.run.plan;
            let unused = Level::of_millis(plan.operation_cost("tokens.local"));
            assert!(plan.rule_levels[evaluation.rule].levels.contains(&unused));
            assert!(
                evaluation.round().is_none(),
                "the classifier is still waiting"
            );
            let initial = std::mem::take(&mut evaluation.visited_levels);
            assert!(evaluation.round().is_none());
            (initial, evaluation.visited_levels.clone())
        });
        assert_eq!(seen, BTreeSet::from(["p".into()]));
        let paid = Level::of_millis(300.0);
        assert_eq!(initial, [Level::Pure, paid]);
        assert_eq!(resumed, [Level::Local, paid]);
    }

    #[test]
    fn a_pass_memo_read_uses_the_current_hold_scope() {
        let policy = policy(
            r#"rule "R"
condition:
    model("p").classify(messages) > 0.5
"#,
        );
        fixture(&policy, false, |evaluation| {
            let root = policy.lowered()[evaluation.rule].condition;
            let run = &mut evaluation.run;
            run.pass = run.admission_level;
            let key = run.key(root, &[]);
            let root_epoch = run.pass_epoch();
            run.pass_memo_put_value(
                key.clone(),
                Ok(Value::Bool(true)),
                Cost::Pure,
                0,
                false,
                None,
            );
            run.with_admission_scope("test", |run| {
                let nested_epoch = run.pass_epoch();
                assert!(root_epoch.context == nested_epoch.context);
                assert_ne!(root_epoch.hold_depth, nested_epoch.hold_depth);
                assert!(run.pass_memo_get_value(&key, run.pass_epoch()).is_none());
                run.pass_memo_put_value(
                    key.clone(),
                    Ok(Value::Bool(false)),
                    Cost::Pure,
                    0,
                    false,
                    None,
                );
                assert!(matches!(
                    run.pass_memo_get_value(&key, run.pass_epoch()),
                    Some(Ok(Value::Bool(false)))
                ));
            });
            assert!(matches!(
                run.pass_memo_get_value(&key, run.pass_epoch()),
                Some(Ok(Value::Bool(true)))
            ));
        });
    }

    #[test]
    fn a_finder_round_reuses_its_window_scratch() {
        let policy = policy(
            "rule \"R\"\ncondition: len(model(\"f1\").spans(messages)) > 0 or len(model(\"f2\").spans(messages)) > 0",
        );
        fixture(&policy, true, |evaluation| {
            assert!(evaluation.round().is_none());
            assert!(!evaluation.run.occupied_reads.is_empty());
            assert!(evaluation.round().is_none());
            let resumed = evaluation.run.occupied_reads.len();
            assert!(resumed > 0);
            assert!(evaluation.round().is_none());
            assert_eq!(evaluation.run.occupied_reads.len(), resumed);
        });
    }

    #[test]
    fn a_finder_reply_restarts_at_the_finder_level() {
        let policy = policy(
            r#"rule "R"
condition:
    len(model("f2").spans(messages, threshold=0.1 * len(model("f1").spans(messages)))) > 0
"#,
        );
        let (seen, levels) = fixture(&policy, true, |evaluation| {
            assert!(evaluation.round().is_none(), "f2 is still waiting");
            evaluation.visited_levels.clone()
        });
        assert_eq!(seen, BTreeSet::from(["f1".into(), "f2".into()]));
        // f1 opens f2 at the same level. The second walk must start there without
        // revisiting either cheap level, and only then may it start f2.
        assert_eq!(
            levels,
            [Level::Pure, Level::Local, Level::Finder, Level::Finder]
        );
    }

    #[test]
    fn a_finder_reply_restarts_at_the_minimum_newly_reachable_level() {
        let policy = policy(
            r#"rule "R"
condition:
    model("t").input_tokens("one" if len(model("f1").spans(messages)) > 0 else "two") > 0
    and model("p").classify(messages) > 0.5
"#,
        );
        let config =
            read_bytes(b"config_version: 3\nschedule: {costs: {operations: {tokens.local: 1}}}\n")
                .unwrap()
                .unwrap();
        let config = Configuration::from_mapping(&config, Path::new("."), false).unwrap();
        let costs = crate::config::costs::Costs::resolve(
            &config.operation_costs,
            std::iter::empty(),
            std::iter::empty(),
        );
        let plan = Plan::with_costs(&policy, &costs, None);
        let (seen, levels) = fixture_with_plan(&policy, &plan, true, |evaluation| {
            assert!(evaluation.round().is_none(), "p is still waiting");
            evaluation.visited_levels.clone()
        });
        assert_eq!(seen, BTreeSet::from(["f1".into(), "p".into()]));
        let finder = levels
            .iter()
            .position(|level| *level == Level::Finder)
            .unwrap();
        assert_eq!(levels.get(finder + 1), Some(&Level::Local), "{levels:?}");
    }

    /// Whether node `id` reads a call of `alias`, through the members it names.
    fn calls(policy: &Policy, id: NodeId, alias: &str) -> bool {
        let node = policy.ir().node(id);
        match &node.op {
            Op::Model { alias: called, .. } if called == alias => return true,
            Op::Child(member) | Op::Value(member) | Op::CallRule(member)
                if calls(policy, policy.lowered()[*member].condition, alias) =>
            {
                return true;
            }
            _ => {}
        }
        node.children
            .iter()
            .any(|child| calls(policy, *child, alias))
    }

    /// A condition, and which construct of it reads `f1` under one of its operands.
    type Case = (String, fn(&Op) -> bool);

    /// The table's entries, then constructs outside it, which leave work unread while `f1`
    /// waits.
    #[expect(clippy::too_many_lines, reason = "one case per construct")]
    fn cases() -> Vec<Case> {
        let f = |alias: &str, of: &str| format!("len(model(\"{alias}\").spans({of}))");
        let on = |body: String| format!("any m in user_messages[0:1] where {body}");
        let filtered = |test: String| format!("[y for y in user_messages if {test}][0:1]");
        // A map's text for item `x`, chosen by a call of `alias`; a map is read only as a
        // model input's content.
        let picks = |alias: &str| format!("(\"a\" if {} == 0 else \"b\")", f(alias, "x"));
        let input = |map: String| {
            format!("model(\"p\").classify(message(\"user\", join({map}, \" \"))) > 0.5")
        };
        let kids = "private rule \"A\"\ncondition:\n    len(model(\"f1\").spans(messages)) > 0\n\
                    private rule \"B\"\ncondition:\n    len(model(\"f2\").spans(messages)) > 0\n\
                    private rule \"C\"\ncondition:\n    len(model(\"f2\").spans(user_messages)) > 0\n";
        let at_least = |op: &Op| matches!(op, Op::AtLeast(_));
        vec![
            (
                on(format!("{} > 0 or {} > 0", f("f1", "m"), f("f2", "m"))),
                |op| matches!(op, Op::Or),
            ),
            (
                on(format!("{} == 0 and {} == 0", f("f1", "m"), f("f2", "m"))),
                |op| matches!(op, Op::And),
            ),
            (on(format!("{} > {}", f("f1", "m"), f("f2", "m"))), |op| {
                matches!(op, Op::Compare(_))
            }),
            (
                on(format!("{} + {} > 0", f("f1", "m"), f("f2", "m"))),
                |op| matches!(op, Op::Arith(_)),
            ),
            (on(format!("{} in [0, 3]", f("f1", "m"))), |op| {
                matches!(op, Op::Member)
            }),
            (
                format!("any m in user_messages where {} > 0", f("f1", "m")),
                |op| matches!(op, Op::Quantifier(_)),
            ),
            (
                format!(
                    "count([x for x in user_messages if {} > 0]) > 1",
                    f("f1", "x")
                ),
                |op| matches!(op, Op::Filter),
            ),
            (
                on(format!(
                    "({} > 0 if m.content contains \"o\" else {} > 0)",
                    f("f1", "m"),
                    f("f2", "m")
                )),
                |op| matches!(op, Op::Cond),
            ),
            (
                on(format!(
                    "({} > 0 if m.content contains \"z\" else {} > 0)",
                    f("f2", "m"),
                    f("f1", "m")
                )),
                |op| matches!(op, Op::Cond),
            ),
            (
                input(format!("[{} for x in user_messages]", picks("f1"))),
                |op| matches!(op, Op::Map),
            ),
            (
                format!(
                    "{kids}rule \"R\"\nimports:\n    a = \"A\"\n    b = \"B\"\n    c = \"C\"\ncondition:\n    2 of (a, b, c)\n"
                ),
                at_least,
            ),
            // Outside the table: a collection, a conditional's test, a map's test and a call's
            // input leave the rest unread while they wait.
            (
                format!(
                    "any m in {} where {} > 0",
                    filtered(format!("{} == 0", f("f1", "y"))),
                    f("f2", "m")
                ),
                |op| matches!(op, Op::Quantifier(_)),
            ),
            (
                format!(
                    "count([x for x in {} if {} > 0]) > 5",
                    filtered(format!("{} == 0", f("f1", "y"))),
                    f("f2", "x")
                ),
                |op| matches!(op, Op::Filter),
            ),
            (
                input(format!(
                    "[{} for x in {}]",
                    picks("f2"),
                    filtered(format!("{} == 0", f("f1", "y")))
                )),
                |op| matches!(op, Op::Map),
            ),
            (
                input(format!(
                    "[{} for x in user_messages if {} == 0]",
                    picks("f2"),
                    f("f1", "x")
                )),
                |op| matches!(op, Op::Map),
            ),
            (
                on(format!(
                    "({} > 0 if {} == 0 else false)",
                    f("f2", "m"),
                    f("f1", "m")
                )),
                |op| matches!(op, Op::Cond),
            ),
            (
                format!(
                    "{} > 0",
                    f("f2", &filtered(format!("{} == 0", f("f1", "y"))))
                ),
                |op| matches!(op, Op::Model { .. }),
            ),
        ]
    }

    #[test]
    fn the_table_of_reads_past_a_waiting_operand_is_the_evaluators() {
        // `Plan::opens` reads the table: an answer under an operand the table lists opens
        // nothing. The evaluator agrees when settling `f1` under that operand, the other calls
        // pending, reads no call under the construct that the walk with `f1` waiting did not
        // read. Each case's construct is the one whose operand reads `f1`.
        let mut agreed = [0usize; 2];
        for (condition, construct) in cases() {
            let source = if condition.contains("rule \"R\"") {
                condition.clone()
            } else {
                format!("rule \"R\"\ncondition:\n    {condition}\n")
            };
            let policy = policy(&source);
            let found: Vec<(NodeId, usize)> = policy
                .ir()
                .nodes()
                .filter(|(_, node)| construct(&node.op))
                .filter_map(|(id, node)| {
                    let at = node
                        .children
                        .iter()
                        .position(|child| calls(&policy, *child, "f1"))?;
                    Some((id, at))
                })
                .collect();
            // Of nested constructs, the one that also holds the other call.
            let found = if found.len() > 1 {
                found
                    .into_iter()
                    .filter(|(id, _)| calls(&policy, *id, "f2"))
                    .collect()
            } else {
                found
            };
            let [(id, at)] = found[..] else {
                panic!("{condition}: one construct reads f1, found {found:?}");
            };
            let waiting = walk(&policy, false);
            let settled = walk(&policy, true);
            assert!(waiting.contains("f1"), "{condition}: f1 is read");
            // The calls under the construct that settling `f1` lets the walk read.
            let opened: Vec<&String> = settled
                .difference(&waiting)
                .filter(|alias| calls(&policy, id, alias))
                .collect();
            let table = reads_past_waiting(&policy.ir().node(id).op, at);
            assert_eq!(
                opened.is_empty(),
                table,
                "{condition}: operand {at} settling reads {opened:?} more"
            );
            agreed[usize::from(table)] += 1;
        }
        assert_eq!(agreed, [6, 11], "cases outside the table and in it");
    }
}
