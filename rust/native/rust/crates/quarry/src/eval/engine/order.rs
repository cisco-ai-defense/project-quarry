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

//! Event order (S-C-14 to S-C-31).
//!
//! A flow pair relates the values of two operand alternatives at the events of one clock
//! (S-C-16, S-C-18). Each alternative's values are its *outcomes*: one point per event of its
//! collection, in clock order, each the value of its test at that event's item, read by the
//! evaluator with the item bound and kept for the binding, so a part that reads no item is
//! computed once (S-C-10). A nested flow's outcomes are its completion events (S-C-26), kept
//! too until a paid check changes what they read. The flow is then one forward pass over the
//! outcomes with running values per pair (S-C-28): for `before` and `within`, the window of
//! earlier events the pass has seen; for `until`, whether every gated event so far held. A
//! window is read from the outcomes' suffix index, and an `until` reads the releases between
//! two gated events as one window, so a flow over a bound element (S-C-27, S-C-29) reads only
//! its own events and its work grows with the events and the items, not with their product.
//!
//! A collection that fails, or a pair whose order the input does not state, holds at no known
//! event: its series carries the value as its *failure*, which every pair that reads the
//! series combines with the other side's value, so an error is never lost (S-C-16, S-C-20).
//!
//! Values are {T, F, E} with a fourth value, P, for a paid check not sent yet, carrying the
//! values the unsent checks can still give it. A flow whose value is P names the first unsent
//! check that can still change it (the demand frontier, S-C-31). Checks are ordered by a rank
//! path from the outermost pair inward: each level's phase (the cheaper side, else the left
//! one) and position, so an outer pair settles its earliest demanded position first and a
//! nested flow keeps its own order below it (demand propagation). The engine sends that
//! check, updates its outcome and runs the pass again, until the value is the same for every
//! assignment of the unsent checks.

#[cfg(kani)]
mod kani_proofs;

use ahash::AHashMap;
use smallvec::{SmallVec, smallvec};

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use super::K;
use super::MemoKey;
use super::Run;
use super::Step;
use super::call_index;
use super::chat_of;
use super::contains;
use super::items;
use crate::eval::outcome::Reason;
use crate::foundation::fault::Fault;
use crate::foundation::ir::Cost;
use crate::foundation::ir::Flow;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::Surface;
use crate::foundation::ir::Ty;
use crate::foundation::scheduling::{Level, Score, Wait};
use crate::load::reads::is_static;
use crate::services::conversation::Chat;
use crate::services::conversation::Part;
use crate::services::conversation::Timeline;
use crate::services::value::Key;
use crate::services::value::Place;
use crate::services::value::Value;

/// A clock (S-C-16): the chat, the timeline, or one section's list order when no timeline
/// orders it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Clock {
    Chat,
    Timeline(Option<usize>),
    List(Arc<str>),
}

/// A flow operand alternative (S-C-18).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Alt {
    /// `any x in C where p` (and `all` on the sustained side of `until`): the items of C, a
    /// filter of C read item by item.
    Over {
        node: NodeId,
        collection: NodeId,
        filter: Option<NodeId>,
        test: NodeId,
    },
    /// `called_tool`, `user_said`, `assistant_said`: a test of each item of its surface.
    Fact { node: NodeId, surface: Surface },
    /// A condition on an enclosing element: its value at the element's event.
    Element { node: NodeId, binder: u32 },
    /// A `tools` quantifier: one value at the boot step and every event (S-C-19).
    Static { node: NodeId },
    /// A flow: its completion events (S-C-26).
    Nested { node: NodeId },
}

impl Alt {
    fn node(self) -> NodeId {
        match self {
            Alt::Over { node, .. }
            | Alt::Fact { node, .. }
            | Alt::Element { node, .. }
            | Alt::Static { node }
            | Alt::Nested { node } => node,
        }
    }

    /// Whether this sustained alternative only adds completions (`test = T`), so it can
    /// rescue a failing sibling gate in `until` but never break a gate on its own (S-C-23).
    fn rescues_only(self) -> bool {
        matches!(self, Alt::Nested { .. })
    }
}

/// The parts an alternative reads (S-A-36): the chat, and sections by name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Parts {
    chat: bool,
    sections: BTreeSet<Arc<str>>,
}

impl Parts {
    fn union(mut self, other: &Parts) -> Parts {
        self.chat |= other.chat;
        self.sections.extend(other.sections.iter().cloned());
        self
    }

    fn is_chat(&self) -> bool {
        self.sections.is_empty()
    }

    /// The clock the alternative's own events are on when no timeline orders the parts.
    fn native(&self) -> Clock {
        self.sections
            .iter()
            .next()
            .map_or(Clock::Chat, |section| Clock::List(Arc::clone(section)))
    }
}

/// Orders checks that are capable at the same frontier. Finder discovery can bypass ordinary
/// paid work. Eligibility uses the current wait's level, and the prepared estimate breaks
/// ties within the same level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CheckOrder {
    discovery_blocked: bool,
    level: Level,
    estimate: u32,
}

/// An unsent check of a kept series. Equal-cost checks use a path of (phase, position) from
/// the outermost pair to the check itself. A nested flow's check ranks under the outer
/// position it settles. On a phase tie, the written left side goes first (S-C-31).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Atom {
    discovery_blocked: bool,
    level: Level,
    estimate: u32,
    rank: Arc<[(u8, usize)]>,
    series: usize,
    point: usize,
    check: Check,
    kind: Option<Cost>,
}

/// What sending an unsent check reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Check {
    /// The point's test, with its membership.
    Value,
    /// The point's membership alone (S-C-23).
    Membership,
    /// The series' collection, whose items are not known yet (S-C-23).
    Collection,
}

impl Atom {
    fn new(wait: Wait, estimate: u32, position: usize, series: usize, check: Check) -> Atom {
        Atom {
            discovery_blocked: wait.is_finder_barrier(),
            level: wait.level,
            estimate,
            rank: Arc::from([(0, position)]),
            series,
            point: 0,
            check,
            kind: wait.kind(),
        }
    }

    fn order(&self) -> CheckOrder {
        CheckOrder {
            discovery_blocked: self.discovery_blocked,
            level: self.level,
            estimate: self.estimate,
        }
    }
}

fn combined_rank(
    result: &K,
    member: Option<&K>,
    test: Option<&K>,
    member_rank: u32,
    test_rank: u32,
) -> u32 {
    if let (K::Pending(result), Some(K::Pending(member))) = (result, member)
        && member == result
    {
        if let Some(K::Pending(test)) = test
            && test == result
        {
            return member_rank.min(test_rank);
        }
        return member_rank;
    }
    test_rank
}

/// What sending a check did: its value settled, or it waits for a call of this class, one in
/// flight or, for a collection, one above the ceiling.
enum Sent {
    Answered,
    Waits(Wait),
}

fn phased_atom(mut atom: Atom, phase: u8) -> Atom {
    if atom.rank[0].0 != phase {
        let mut rank = atom.rank.to_vec();
        rank[0].0 = phase;
        atom.rank = rank.into();
    }
    atom
}

fn nested_atom(mut atom: Atom, position: usize) -> Atom {
    let mut rank = Vec::with_capacity(atom.rank.len() + 1);
    rank.push((0, position));
    rank.extend_from_slice(&atom.rank);
    atom.rank = rank.into();
    atom
}

/// Ordered alternatives that can contribute to the same outcome. A leaf keeps its
/// single atom inline. A frontier retains only what can fit the widest alias window.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Demand {
    One(Atom),
    Many(Arc<[Atom]>),
}

impl Demand {
    fn atoms(&self) -> &[Atom] {
        match self {
            Self::One(atom) => std::slice::from_ref(atom),
            Self::Many(atoms) => atoms,
        }
    }

    fn first(&self) -> &Atom {
        &self.atoms()[0]
    }

    fn same_checks(&self, other: &Self) -> bool {
        let (a, b) = (self.atoms(), other.atoms());
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(a, b)| a.same_check(b) && a.order() == b.order() && a.kind == b.kind)
    }

    fn union(self, other: Self, limit: usize) -> Self {
        let (first, second) = if self.first() <= other.first() {
            (self, other)
        } else {
            (other, self)
        };
        let (left, right) = (first.atoms(), second.atoms());
        if limit == 1 || left == right || left.len() == limit && left[left.len() - 1] <= right[0] {
            return first;
        }
        let mut out = SmallVec::<[Atom; 5]>::new();
        let mut a = left.iter().peekable();
        let mut b = right.iter().peekable();
        while out.len() < limit {
            let next = match (a.peek(), b.peek()) {
                (Some(x), Some(y)) if x <= y => a.next(),
                (_, Some(_)) => b.next(),
                (Some(_), None) => a.next(),
                (None, None) => break,
            };
            let atom = next.expect("one demand still has an atom");
            if !out.iter().any(|seen| seen.same_check(atom)) {
                out.push(atom.clone());
            }
        }
        Self::from_sorted(out)
    }

    fn from_sorted(mut atoms: SmallVec<[Atom; 5]>) -> Self {
        if atoms.len() == 1 {
            Self::One(atoms.pop().expect("a demand has an atom"))
        } else {
            debug_assert!(!atoms.is_empty());
            Self::Many(Arc::from(atoms.into_vec()))
        }
    }

    fn map(self, f: &mut impl FnMut(Atom) -> Atom) -> Self {
        match self {
            Self::One(atom) => Self::One(f(atom)),
            Self::Many(mut atoms) => {
                let entries = Arc::make_mut(&mut atoms);
                for atom in &mut *entries {
                    *atom = f(atom.clone());
                }
                entries.sort_unstable();
                Self::Many(atoms)
            }
        }
    }
}

impl Atom {
    fn same_check(&self, other: &Self) -> bool {
        (self.series, self.point, self.check) == (other.series, other.point, other.check)
    }
}

fn union_opt(a: Option<Demand>, b: Option<Demand>, width: usize) -> Option<Demand> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.union(b, width)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

fn both_union(a: Option<Demand>, b: Option<Demand>, width: usize) -> Option<Demand> {
    Some(a?.union(b?, width))
}

/// Separate T-capable and F-capable alternatives for a pending value.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SplitPending {
    can_true: Demand,
    can_false: Demand,
}

/// Every pending value keeps E possible. The demand records which checks can
/// contribute to T or F so an error eliminates any capability that cannot decide.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Pending {
    Any(Demand),
    True(Demand),
    False(Demand),
    Split(Box<SplitPending>),
}

impl Pending {
    fn from_parts(can_true: Option<Demand>, can_false: Option<Demand>) -> Option<Pending> {
        match (can_true, can_false) {
            (None, None) => None,
            (Some(a), None) => Some(Pending::True(a)),
            (None, Some(b)) => Some(Pending::False(b)),
            (Some(a), Some(b)) if a == b => Some(Pending::Any(a)),
            (Some(can_true), Some(can_false)) => Some(Pending::Split(Box::new(SplitPending {
                can_true,
                can_false,
            }))),
        }
    }

    fn into_parts(self) -> (Option<Demand>, Option<Demand>) {
        match self {
            Pending::Any(atoms) => (Some(atoms.clone()), Some(atoms)),
            Pending::True(atoms) => (Some(atoms), None),
            Pending::False(atoms) => (None, Some(atoms)),
            Pending::Split(split) => (Some(split.can_true), Some(split.can_false)),
        }
    }

    fn atom(&self) -> &Atom {
        match self {
            Pending::Any(atoms) | Pending::True(atoms) | Pending::False(atoms) => atoms.first(),
            Pending::Split(split) => std::cmp::min(split.can_true.first(), split.can_false.first()),
        }
    }

    fn can_true(&self) -> Option<&Atom> {
        self.demand(true).map(Demand::first)
    }

    fn can_false(&self) -> Option<&Atom> {
        self.demand(false).map(Demand::first)
    }

    fn demand(&self, yes: bool) -> Option<&Demand> {
        match self {
            Pending::Any(atoms) => Some(atoms),
            Pending::True(atoms) if yes => Some(atoms),
            Pending::False(atoms) if !yes => Some(atoms),
            Pending::Split(split) if yes => Some(&split.can_true),
            Pending::Split(split) => Some(&split.can_false),
            Pending::True(_) | Pending::False(_) => None,
        }
    }

    fn frontier(self, width: usize) -> Demand {
        match self {
            Pending::Any(atoms) | Pending::True(atoms) | Pending::False(atoms) => atoms,
            Pending::Split(split) => split.can_true.union(split.can_false, width),
        }
    }

    fn set_point(&mut self, point: usize) {
        let Pending::Any(Demand::One(atom)) = self else {
            unreachable!("base series outcomes hold one pending atom");
        };
        atom.point = point;
    }

    fn map_atoms(self, mut f: impl FnMut(Atom) -> Atom) -> Pending {
        match self {
            Pending::Any(atom) => Pending::Any(atom.map(&mut f)),
            Pending::True(atom) => Pending::True(atom.map(&mut f)),
            Pending::False(atom) => Pending::False(atom.map(&mut f)),
            Pending::Split(mut split) => {
                split.can_true = split.can_true.map(&mut f);
                split.can_false = split.can_false.map(&mut f);
                Pending::Split(split)
            }
        }
    }
}

/// A value at an event: T, F, E with its reason and where it ranks ([`At`]), or P, a paid
/// check not sent yet, tracking the earliest relevant T-capable and F-capable checks.
#[derive(Clone, Debug)]
enum V {
    T,
    F,
    E(At, Arc<Reason>),
    P(Pending),
}

/// Where an E ranks among a flow's reasons (S-C-41): its event's position, after, in a rule
/// that calls a PII finder, its reason's class, so the first unknown is the first by class
/// whatever event it is at (S-B-6, S-B-10).
type At = (Cost, usize);

/// Whether reason `a` at `p` dominates `b` at `q` inside a flow (S-C-41): a stop dominates,
/// then a feature not ported (S-B-6), then the first by [`At`], then canonical order.
fn dominates(p: At, a: &Reason, q: At, b: &Reason) -> bool {
    if a.fault.is_stop() != b.fault.is_stop() {
        return a.fault.is_stop();
    }
    if a.fault.is_unsupported() != b.fault.is_unsupported() {
        return a.fault.is_unsupported();
    }
    if p != q {
        return p < q;
    }
    a.dominates(b)
}

impl V {
    fn pending(atom: Atom) -> V {
        V::P(Pending::Any(Demand::One(atom)))
    }

    fn and(self, other: V, width: usize) -> V {
        match (self, other) {
            (V::F, _) | (_, V::F) => V::F,
            (V::T, other) | (other, V::T) => other,
            (V::E(p, a), V::E(q, b)) => {
                if dominates(p, &a, q, &b) {
                    V::E(p, a)
                } else {
                    V::E(q, b)
                }
            }
            (V::P(Pending::Any(a)), V::P(Pending::Any(b))) => V::P(Pending::Any(a.union(b, width))),
            (V::P(a), V::P(b)) => {
                let (at, af) = a.into_parts();
                let (bt, bf) = b.into_parts();
                V::P(
                    Pending::from_parts(both_union(at, bt, width), union_opt(af, bf, width))
                        .expect("and of two pending values keeps T or F"),
                )
            }
            (V::P(pending), error @ V::E(..)) | (error @ V::E(..), V::P(pending)) => {
                match pending.into_parts().1 {
                    Some(can_false) => V::P(Pending::False(can_false)),
                    None => error,
                }
            }
        }
    }

    fn or(self, other: V, width: usize) -> V {
        match (self, other) {
            (V::T, _) | (_, V::T) => V::T,
            (V::F, other) | (other, V::F) => other,
            (V::E(p, a), V::E(q, b)) => {
                if dominates(p, &a, q, &b) {
                    V::E(p, a)
                } else {
                    V::E(q, b)
                }
            }
            (V::P(Pending::Any(a)), V::P(Pending::Any(b))) => V::P(Pending::Any(a.union(b, width))),
            (V::P(a), V::P(b)) => {
                let (at, af) = a.into_parts();
                let (bt, bf) = b.into_parts();
                V::P(
                    Pending::from_parts(union_opt(at, bt, width), both_union(af, bf, width))
                        .expect("or of two pending values keeps T or F"),
                )
            }
            (V::P(pending), error @ V::E(..)) | (error @ V::E(..), V::P(pending)) => {
                match pending.into_parts().0 {
                    Some(can_true) => V::P(Pending::True(can_true)),
                    None => error,
                }
            }
        }
    }

    fn not(self) -> V {
        match self {
            V::T => V::F,
            V::F => V::T,
            V::P(Pending::Any(atom)) => V::P(Pending::Any(atom)),
            V::P(Pending::True(atom)) => V::P(Pending::False(atom)),
            V::P(Pending::False(atom)) => V::P(Pending::True(atom)),
            V::P(Pending::Split(mut split)) => {
                std::mem::swap(&mut split.can_true, &mut split.can_false);
                V::P(Pending::Split(split))
            }
            error @ V::E(..) => error,
        }
    }

    fn is_false(&self) -> bool {
        matches!(self, V::F)
    }

    /// The value with the outermost level of its unsent checks' ranks in `phase`.
    fn phased(self, phase: u8) -> V {
        match self {
            V::P(pending) => V::P(pending.map_atoms(|atom| phased_atom(atom, phase))),
            other => other,
        }
    }

    /// The value of a nested flow's completion at outer position `position`: its unsent
    /// checks rank under that position (demand propagation, S-C-31).
    fn nested(self, position: usize) -> V {
        match self {
            V::P(pending) => V::P(pending.map_atoms(|atom| nested_atom(atom, position))),
            other => other,
        }
    }
}

/// One outcome: an event's item, its position on the series' clock, its value, and, for an
/// alternative over a filter, whether the item is in the filtered collection (`None`: it is).
#[derive(Clone, Debug)]
struct Point {
    position: usize,
    item: Value,
    /// The alternative's value at the point: its test, and over a filter its membership too.
    value: V,
    filter: Option<Box<FilterOutcome>>,
}

#[derive(Clone, Debug)]
struct FilterOutcome {
    member: V,
    /// `until` reads the test beside membership. A true test makes the gate hold at the
    /// event even when membership is still undecided (S-C-23).
    test: V,
}

impl Point {
    fn new(position: usize, item: Value, value: V) -> Point {
        Point {
            position,
            item,
            value,
            filter: None,
        }
    }

    fn demand(&self, yes: bool) -> &Demand {
        let V::P(pending) = &self.value else {
            unreachable!("a pending index points to a pending value");
        };
        pending
            .demand(yes)
            .expect("the point has the requested capability")
    }
}

/// A pending point, with suffix positions for its two capabilities in its priority group.
#[derive(Debug)]
struct PendingPoint {
    at: u32,
    group: u32,
    can_true: u32,
    can_false: u32,
}

/// One entry per pending point and distinct priority represented by its atoms. Windows seek
/// to their start in each priority group's slice and then read the two capability suffixes.
#[derive(Debug, Default)]
struct PendingIndex {
    points: Vec<PendingPoint>,
    group_ends: SmallVec<[usize; 4]>,
    without_false: Vec<u32>,
    /// For derived completions only, skip adjacent positions demanding the same checks.
    after_equivalent: Vec<[u32; 2]>,
    mixed: bool,
}

impl PendingIndex {
    fn push(&mut self, at: u32, pending: &Pending, orders: &mut SmallVec<[CheckOrder; 4]>) {
        let mut group = |order| {
            let index = orders
                .iter()
                .rposition(|known| *known == order)
                .unwrap_or_else(|| {
                    let index = orders.len();
                    orders.push(order);
                    index
                });
            u32::try_from(index).expect("a series fits u32 priority groups")
        };
        let (can_true, can_false) = if let Pending::Any(demand) = pending {
            let group = Some(group(demand.first().order()));
            (group, group)
        } else {
            self.mixed = true;
            (
                pending.can_true().map(|atom| group(atom.order())),
                pending.can_false().map(|atom| group(atom.order())),
            )
        };
        if can_false.is_none() {
            self.without_false.push(at);
        }
        if let Some(group) = can_true {
            self.points.push(PendingPoint {
                at,
                group,
                can_true: at,
                can_false: if can_false == Some(group) {
                    at
                } else {
                    u32::MAX
                },
            });
        }
        if let Some(group) = can_false.filter(|_| can_false != can_true) {
            self.points.push(PendingPoint {
                at,
                group,
                can_true: u32::MAX,
                can_false: at,
            });
        }
    }

    fn index(&mut self, outcomes: &[Point], derived: bool, orders: &[CheckOrder]) {
        if orders.len() <= 1 {
            self.points.reverse();
        } else {
            self.points
                .sort_unstable_by_key(|point| (orders[point.group as usize], point.at));
        }
        self.without_false.reverse();
        if derived {
            self.after_equivalent
                .resize(self.points.len(), [u32::MAX; 2]);
        }
        let mut end = 0;
        for group in self.points.chunk_by_mut(|a, b| a.group == b.group) {
            let (mut can_true, mut can_false) = (u32::MAX, u32::MAX);
            let mut after = [u32::MAX; 2];
            for (index, point) in group.iter_mut().enumerate().rev() {
                if derived {
                    for (capability, (current, next)) in
                        [(point.can_true, can_true), (point.can_false, can_false)]
                            .into_iter()
                            .enumerate()
                    {
                        if current != u32::MAX
                            && (next == u32::MAX
                                || !outcomes[current as usize]
                                    .demand(capability == 0)
                                    .same_checks(outcomes[next as usize].demand(capability == 0)))
                        {
                            after[capability] = next;
                        }
                    }
                    self.after_equivalent[end + index] = after;
                }
                can_true = can_true.min(point.can_true);
                can_false = can_false.min(point.can_false);
                point.can_true = can_true;
                point.can_false = can_false;
            }
            end += group.len();
            self.group_ends.push(end);
        }
    }

    fn window(&self, start: usize, end: usize, with_false: bool) -> (Option<usize>, Option<usize>) {
        let mut can_true = None;
        let mut can_false = None;
        let with_false = with_false && first_in_window(&self.without_false, start, end).is_none();
        let mut from = 0;
        for &to in &self.group_ends {
            let group = &self.points[from..to];
            from = to;
            let Some(point) = group.get(group.partition_point(|point| (point.at as usize) < start))
            else {
                continue;
            };
            let yes = point.can_true as usize;
            let no = point.can_false as usize;
            if can_true.is_none() && yes < end {
                can_true = Some(yes);
            }
            if with_false && can_false.is_none() && no < end {
                can_false = Some(no);
            }
            if can_true.is_some() && (!with_false || can_false.is_some()) {
                break;
            }
        }
        (can_true, can_false)
    }
}

fn first_in_window(points: &[u32], start: usize, end: usize) -> Option<usize> {
    let at = *points.get(points.partition_point(|at| (*at as usize) < start))? as usize;
    (at < end).then_some(at)
}

/// An alternative's outcomes on one clock, in position order. The index keeps the first
/// true and open point at each suffix, plus pending atoms and errors at the points that
/// hold them. A failure outside the clock belongs to the whole series.
#[derive(Debug, Default)]
struct Series {
    derived: bool,
    points: Vec<Point>,
    failure: Option<V>,
    next: SmallVec<[NextPoint; 4]>,
    pending_index: PendingIndex,
    /// Per fault kind, points with a stop, an unsupported error, or another error.
    stops: [Vec<u32>; Cost::ALL.len()],
    unsupported: [Vec<u32>; Cost::ALL.len()],
    errors: [Vec<u32>; Cost::ALL.len()],
    index_allocation: Option<IndexAllocation>,
}

#[derive(Clone, Copy, Debug)]
struct NextPoint {
    holds: u32,
    open: u32,
}

#[derive(Debug)]
struct IndexAllocation {
    scan: Arc<super::ScanMetrics>,
    bytes: usize,
}

impl Drop for IndexAllocation {
    fn drop(&mut self) {
        self.scan.index_bytes.replace(self.bytes, 0);
    }
}

impl Series {
    fn new(mut points: Vec<Point>, failure: Option<V>, derived: bool) -> Series {
        if !points.is_sorted_by_key(|point| point.position) {
            points.sort_by_key(|point| point.position);
        }
        let mut series = Series {
            derived,
            points,
            failure: failure.filter(|value| !value.is_false()),
            ..Series::default()
        };
        series.index();
        series
    }

    fn index(&mut self) {
        let n = self.points.len();
        let none = u32::try_from(n).expect("a series fits u32 points");
        self.next.resize(
            n,
            NextPoint {
                holds: none,
                open: none,
            },
        );
        self.pending_index.points.clear();
        self.pending_index.group_ends.clear();
        self.pending_index.without_false.clear();
        self.pending_index.mixed = false;
        for column in self
            .stops
            .iter_mut()
            .chain(&mut self.unsupported)
            .chain(&mut self.errors)
        {
            column.clear();
        }
        let (mut next_true, mut next_open) = (none, none);
        let mut orders = SmallVec::new();
        for (at, point) in self.points.iter().enumerate().rev() {
            let index = u32::try_from(at).expect("a series fits u32 points");
            match &point.value {
                V::T => {
                    next_true = index;
                    next_open = index;
                }
                V::F => {}
                V::P(pending) => {
                    next_open = index;
                    self.pending_index.push(index, pending, &mut orders);
                }
                V::E((kind, _), reason) => {
                    next_open = index;
                    let columns = if reason.fault.is_stop() {
                        &mut self.stops
                    } else if reason.fault.is_unsupported() {
                        &mut self.unsupported
                    } else {
                        &mut self.errors
                    };
                    columns[*kind as usize].push(index);
                }
            }
            self.next[at] = NextPoint {
                holds: next_true,
                open: next_open,
            };
        }
        for column in self
            .stops
            .iter_mut()
            .chain(&mut self.unsupported)
            .chain(&mut self.errors)
        {
            column.reverse();
        }
        self.pending_index
            .index(&self.points, self.derived, &orders);
        self.account_index();
    }

    fn account_index(&mut self) {
        if let Some(allocation) = &mut self.index_allocation {
            let pending = &self.pending_index;
            let column_entries = self
                .stops
                .iter()
                .chain(&self.unsupported)
                .chain(&self.errors)
                .map(Vec::capacity)
                .sum::<usize>();
            let bytes = self.next.capacity() * std::mem::size_of::<NextPoint>()
                + (column_entries + pending.without_false.capacity()) * std::mem::size_of::<u32>()
                + pending.points.capacity() * std::mem::size_of::<PendingPoint>()
                + pending.after_equivalent.capacity() * std::mem::size_of::<[u32; 2]>()
                + pending.group_ends.capacity() * std::mem::size_of::<usize>();
            allocation.scan.index_bytes.replace(allocation.bytes, bytes);
            allocation.bytes = bytes;
        }
    }

    /// The indexes of the points at positions `low..=high`.
    fn range(&self, low: usize, high: usize) -> (usize, usize) {
        let start = if low == 0 {
            0
        } else {
            self.points.partition_point(|point| point.position < low)
        };
        let end = if high == usize::MAX {
            self.points.len()
        } else {
            self.points.partition_point(|point| point.position <= high)
        };
        (start, end.max(start))
    }

    /// The `or` of the points in `start..end`: T if one is; else, if an error is present,
    /// the cheapest-class earliest pending point that can still be T (with F excluded) or the
    /// dominant error when none can (S-B-10, S-C-31, S-C-41); else, if pending points are
    /// present, their combined [`Pending`] carrying the cheapest-class earliest T-capable atom
    /// and, when every pending point can still be F, the cheapest-class earliest F-capable
    /// atom; else F.
    fn window(&self, start: usize, end: usize, width: usize) -> V {
        if start >= end {
            return V::F;
        }
        if (self.next[start].holds as usize) < end {
            return V::T;
        }
        if self.next[start].open as usize >= end {
            return V::F;
        }
        let error = self
            .stops
            .iter()
            .chain(&self.unsupported)
            .chain(&self.errors)
            .find_map(|column| first_in_window(column, start, end))
            .map(|at| self.points[at].value.clone());
        let mixed = self.pending_index.mixed;
        let (can_true, can_false) = self
            .pending_index
            .window(start, end, mixed && error.is_none());
        if let Some(error) = error {
            return match can_true {
                Some(at) => {
                    let demand = self.window_demand(start, end, at, true, width);
                    V::P(Pending::True(demand))
                }
                None => error,
            };
        }
        if !mixed {
            let at = can_true.expect("an open point that is neither T nor E is P");
            return V::P(Pending::Any(
                self.window_demand(start, end, at, true, width),
            ));
        }
        let can_true = can_true.map(|at| self.window_demand(start, end, at, true, width));
        let can_false = can_false.map(|at| self.window_demand(start, end, at, false, width));
        V::P(
            Pending::from_parts(can_true, can_false)
                .expect("a window of pending values keeps T or F"),
        )
    }

    /// Select only the pending points needed to fill this window's frontier.
    /// Each successor seeks past the point that supplied the preceding capability.
    fn window_demand(
        &self,
        start: usize,
        end: usize,
        first: usize,
        yes: bool,
        width: usize,
    ) -> Demand {
        if width == 1 {
            return self.points[first].demand(yes).clone();
        }
        if !self.derived && !self.pending_index.mixed {
            // A base point has one atom, ordered by check priority and source position.
            let mut atoms = SmallVec::new();
            let mut from = 0;
            for &to in &self.pending_index.group_ends {
                let level = &self.pending_index.points[from..to];
                from = to;
                let start = level.partition_point(|point| (point.at as usize) < start);
                let open = level[start..]
                    .iter()
                    .take_while(|point| (point.at as usize) < end)
                    .take(width - atoms.len());
                atoms.extend(
                    open.map(|point| self.points[point.at as usize].demand(yes).first().clone()),
                );
                if atoms.len() == width {
                    break;
                }
            }
            return Demand::from_sorted(atoms);
        }
        let mut demand = self.points[first].demand(yes).clone();
        let mut from = 0;
        for &to in &self.pending_index.group_ends {
            let offset = from;
            let level = &self.pending_index.points[from..to];
            from = to;
            let mut next = level.partition_point(|point| (point.at as usize) < start);
            while let Some(point) = level.get(next) {
                let at = if yes { point.can_true } else { point.can_false } as usize;
                if at >= end {
                    break;
                }
                let candidate = self.points[at].demand(yes);
                let atoms = demand.atoms();
                if atoms.len() >= width && atoms[atoms.len() - 1] < *candidate.first() {
                    break;
                }
                if at != first {
                    demand = demand.union(candidate.clone(), width);
                }
                let after = self
                    .pending_index
                    .after_equivalent
                    .get(offset + next)
                    .map_or(at + 1, |groups| groups[usize::from(!yes)] as usize);
                if after >= end {
                    break;
                }
                next += level[next..].partition_point(|point| (point.at as usize) < after);
            }
        }
        demand
    }

    /// The `or` of the points in `start..end` and the failure.
    fn window_or_failure(&self, start: usize, end: usize, width: usize) -> V {
        self.or_failure(self.window(start, end, width), width)
    }

    fn or_failure(&self, value: V, width: usize) -> V {
        match &self.failure {
            Some(failure) => value.or(failure.clone(), width),
            None => value,
        }
    }

    /// The first T point in `start..end`.
    fn first_true(&self, start: usize, end: usize) -> Option<usize> {
        if start >= end {
            return None;
        }
        let at = self.next[start].holds as usize;
        (at < end).then_some(at)
    }

    fn has_open_point(&self) -> bool {
        self.next
            .first()
            .is_some_and(|next| (next.open as usize) < self.points.len())
    }

    fn open_points(&self) -> impl Iterator<Item = &Point> {
        let mut from = 0;
        std::iter::from_fn(move || {
            let at = self.next.get(from)?.open as usize;
            let point = self.points.get(at)?;
            from = at + 1;
            Some(point)
        })
    }

    /// Whether some event of the series holds.
    fn holds(&self, width: usize) -> V {
        self.window_or_failure(0, self.points.len(), width)
    }

    /// Whether the alternative has any gated event, including a collection whose membership
    /// is still unknown (S-C-16, S-C-23).
    fn has_member(&self, width: usize) -> V {
        let mut member = self.failure.clone().unwrap_or(V::F);
        for point in &self.points {
            let at_point = if self.derived {
                point.value.clone()
            } else {
                point
                    .filter
                    .as_ref()
                    .map_or(V::T, |filter| filter.member.clone())
            };
            member = member.or(at_point, width);
            if matches!(member, V::T) {
                break;
            }
        }
        member
    }

    fn has_stop(&self) -> bool {
        let is_stop = |value: &V| matches!(value, V::E(_, reason) if reason.fault.is_stop());
        self.failure.as_ref().is_some_and(is_stop)
            || self.points.iter().any(|point| {
                is_stop(&point.value)
                    || point
                        .filter
                        .as_ref()
                        .is_some_and(|filter| is_stop(&filter.member) || is_stop(&filter.test))
            })
    }
}

/// A kept base series: an alternative's outcomes, with what sending one of its checks reads.
#[derive(Debug)]
struct Kept {
    alt: Alt,
    env: Vec<Value>,
    path: SmallVec<[u32; 8]>,
    series: Series,
}

#[derive(Debug)]
struct Derived {
    path: SmallVec<[u32; 8]>,
    series: Series,
}

/// A series key: the alternative's node under the binding, the clock and the frame (positions
/// depend on the frame, S-C-16).
type SeriesKey = (MemoKey, Clock, Option<usize>);

/// A flow's key: its node under the binding, and the frame.
type FlowKey = (MemoKey, Option<usize>);

/// The event-order state of one binding: the kept outcomes, the nested flows' completions
/// derived from them, and each flow's settled value.
#[derive(Debug, Default)]
pub(super) struct Order {
    /// Zero until the first effectful flow reads its scan's dispatcher settings.
    width: usize,
    wave_width: usize,
    kept: Vec<Kept>,
    admission_members: HashMap<(usize, usize, Check), usize>,
    by_key: AHashMap<SeriesKey, usize>,
    /// Nested flows' completions, dropped whenever a sent check changes a kept series.
    derived: HashMap<SeriesKey, Arc<Derived>>,
    /// Nested flows' completions derived during a `settled_only` witness pass, scoped to the
    /// pass so it never mutates [`Self::derived`] or recomputes a shared flow DAG exponentially.
    settled_derived: HashMap<SeriesKey, Arc<Derived>>,
    /// The parts each nested flow reads under its binding (immutable for the binding).
    parts: HashMap<MemoKey, Parts>,
    /// Each flow's settled value, as [`Run::memo_entry`] keeps it.
    flows: AHashMap<FlowKey, (K, Cost)>,
    waves: HashMap<FlowKey, VecDeque<Atom>>,
    /// In a rule that calls a PII finder, each collection a sent check settled, which the
    /// outcomes read under the local ceiling then find (S-B-10, S-C-23).
    collections: HashMap<FlowKey, Result<Value, Fault>>,
    frames: HashMap<usize, Arc<FramePositions>>,
    /// Derived message views, projected only when a mixed flow asks for their clock.
    timelines: HashMap<usize, TimelineView>,
    timeline_frames: HashMap<usize, (Arc<[Value]>, usize)>,
    /// Each clock's events in position order, built when a completion or a witness reads an
    /// event no outcome holds (a static operand's events).
    events: HashMap<(Clock, Option<usize>), Arc<[Value]>>,
}

#[derive(Debug)]
enum TimelineView {
    Whole,
    Projected {
        positions: HashMap<usize, usize>,
        events: Arc<[Value]>,
    },
    Ambiguous,
}

/// The call events this message carries, with any projected arguments and links.
fn message_calls<'a>(
    chat: Option<&'a Chat>,
    message: &'a Value,
) -> impl Iterator<Item = Value> + 'a {
    let (original, built) = match message {
        Value::Message(index) => (
            chat.map_or(0..0, |chat| chat.messages[*index].calls.clone()),
            None,
        ),
        Value::Built(built) => (0..0, Some(built)),
        _ => (0..0, None),
    };
    original.map(Value::Call).chain(
        built
            .into_iter()
            .flat_map(move |built| built.call_values(chat)),
    )
}

/// Remove the host chat events outside this view while retaining every section event.
/// A view can use that order only when its chat origins are strictly increasing.
fn project_timeline(host: &Timeline, chat: Option<&Chat>, items: &[Value]) -> TimelineView {
    let mut previous = None;
    let mut has_cut = false;
    let mut selected = Vec::with_capacity(items.len());
    let mut keep = |position: Option<&usize>, item: Value| {
        let Some(&position) = position else {
            return false;
        };
        if previous.is_some_and(|previous| previous >= position) {
            return false;
        }
        previous = Some(position);
        selected.push((position, item));
        true
    };
    for item in items {
        let index = match item {
            Value::Message(index) => *index,
            Value::Built(built) if !built.constructed => match built.home {
                Some(Place::Message(index)) => {
                    has_cut |= built.is_cut();
                    index
                }
                _ => return TimelineView::Ambiguous,
            },
            _ => return TimelineView::Ambiguous,
        };
        if !keep(host.messages.get(index), item.clone())
            || !message_calls(chat, item).all(|call| {
                keep(
                    call_index(&call).and_then(|index| host.calls.get(index)),
                    call,
                )
            })
        {
            return TimelineView::Ambiguous;
        }
    }
    if !has_cut && selected.len() == host.messages.len() + host.calls.len() {
        return TimelineView::Whole;
    }
    for (section, events) in &host.items {
        let section: Arc<str> = Arc::from(section.as_str());
        selected.extend(
            events
                .iter()
                .enumerate()
                .map(|(index, &at)| (at, Value::Item(section.clone(), index))),
        );
    }
    selected.sort_unstable_by_key(|(at, _)| *at);
    let positions = selected
        .iter()
        .enumerate()
        .map(|(index, (at, _))| (*at, index))
        .collect();
    let events = selected.into_iter().map(|(_, event)| event).collect();
    TimelineView::Projected { positions, events }
}

impl Order {
    fn frontier_width(&self) -> usize {
        self.wave_width.max(self.width).max(1)
    }

    /// The nodes whose outcomes the first `kept` kept series read at their events: each
    /// alternative's own node, and for a quantifier its test, filter and collection.
    pub(super) fn read_nodes(&self, kept: usize) -> HashSet<NodeId> {
        let mut nodes = HashSet::new();
        for entry in self.kept.iter().take(kept) {
            nodes.insert(entry.alt.node());
            if let Alt::Over { test, filter, .. } = entry.alt {
                nodes.insert(test);
                nodes.extend(filter);
            }
        }
        nodes
    }

    /// How many series are kept: the explanation pass reads the verdict's as those kept
    /// before it starts ([`Order::read_nodes`]).
    pub(super) fn kept_len(&self) -> usize {
        self.kept.len()
    }

    /// Drops cached outcomes containing stop faults (such as `rule_timeout` or
    /// `model_call_limit`) when starting the explanation pass with a fresh deadline and call
    /// allowance, while keeping `self.kept` entries so [`Self::read_nodes`] still sees verdict
    /// reads.
    pub(super) fn clear_stops(&mut self) {
        self.collections
            .retain(|_, value| !matches!(value, Err(fault) if fault.is_stop()));
        self.by_key
            .retain(|_, index| !self.kept[*index].series.has_stop());
        self.derived.clear();
        self.settled_derived.clear();
    }
}

/// The chat positions of a `conversation:` frame (S-C-16): its messages' events and their
/// calls', counted from 0; a derived message is named by its address, which the frame holds.
#[derive(Debug, Default)]
struct FramePositions {
    messages: HashMap<usize, usize>,
    built: HashMap<usize, usize>,
    calls: HashMap<usize, usize>,
    len: usize,
}

enum SeriesSource {
    Kept(usize),
    Derived(Arc<Derived>),
}

/// A series and the source position that reads it in this pair.
struct SeriesRef {
    source: SeriesSource,
    path: SmallVec<[u32; 8]>,
}

/// Reads a memoized series at one occurrence, translating only its failed outcomes.
#[derive(Clone, Copy)]
struct SeriesRead<'a> {
    series: &'a Series,
    from: &'a [u32],
    to: &'a [u32],
}

impl std::ops::Deref for SeriesRead<'_> {
    type Target = Series;

    fn deref(&self) -> &Self::Target {
        self.series
    }
}

impl SeriesRead<'_> {
    fn at_source(self, mut value: V) -> V {
        if let V::E(_, reason) = &mut value
            && self.from != self.to
        {
            let reason = Arc::make_mut(reason);
            let tail = reason
                .path
                .strip_prefix(self.from)
                .expect("a series fault starts at its saved source path");
            reason.path = self.to.iter().chain(tail).copied().collect();
        }
        value
    }

    fn holds(self, width: usize) -> V {
        self.at_source(self.series.holds(width))
    }

    fn window(self, start: usize, end: usize, width: usize) -> V {
        self.at_source(self.series.window(start, end, width))
    }

    fn window_or_failure(self, start: usize, end: usize, width: usize) -> V {
        self.at_source(self.series.window_or_failure(start, end, width))
    }

    fn has_member(self, width: usize) -> V {
        self.at_source(self.series.has_member(width))
    }

    fn failure(self) -> Option<V> {
        self.series
            .failure
            .clone()
            .map(|value| self.at_source(value))
    }
}

/// The outcomes a pair reads and its clock; `None` while a witness is read and one of them
/// was never computed.
type Pair = Option<(SeriesRef, SeriesRef, Clock)>;

/// The outcomes an `until` pair reads: each sustained alternative's, the release's, and the
/// clock.
type UntilSeries = Option<(Vec<(Alt, SeriesRef)>, SeriesRef, Clock)>;

impl Run<'_> {
    /// Keep the facts and positions chosen by the witness, including facts shared with a flow.
    pub(super) fn record_fact_steps(&mut self, node: NodeId, steps: &[Step]) {
        if let Some(support) = &mut self.fact_support {
            support.extend(steps.iter().map(|step| (self.frame, node, step.position)));
        }
    }

    /// Outcomes of a conversation fact the verdict read at each event in a flow.
    pub(super) fn flow_fact_reads(
        &self,
        node: NodeId,
        env: &[Value],
    ) -> Option<Vec<(Option<usize>, &'static str, bool)>> {
        if !matches!(
            self.policy.ir().node(node).op,
            Op::Call("function:called_tool" | "function:user_said" | "function:assistant_said")
        ) {
            return None;
        }
        let key = self.key(node, env);
        let series = self
            .order
            .by_key
            .iter()
            .filter_map(|((binding, _, frame), &index)| {
                (binding == &key
                    && *frame == self.frame
                    && matches!(self.order.kept[index].alt, Alt::Fact { .. }))
                .then_some(index)
            })
            .min()?;
        Some(
            self.order.kept[series]
                .series
                .points
                .iter()
                .map(|point| {
                    let outcome = match point.value {
                        V::T => "evaluated_true",
                        V::F => "evaluated_false",
                        _ => "skipped",
                    };
                    let position = self.step_position(&point.item);
                    let supports = position.is_some_and(|at| {
                        self.fact_support
                            .as_ref()
                            .is_some_and(|support| support.contains(&(self.frame, node, at)))
                    });
                    (position, outcome, supports)
                })
                .collect(),
        )
    }

    // ----- Flow values --------------------------------------------------------------------

    /// A flow (S-C-20 to S-C-31), evaluated when its work is eligible and kept for the
    /// binding: the pass over its operands' outcomes, then the demand frontier, sending the
    /// first relevant unsent check until the value is settled.
    pub(super) fn flow(&mut self, id: NodeId, env: &mut Vec<Value>) -> K {
        let cost = self.policy.ir().facts(id).cost;
        let key = (self.key(id, env), self.frame);
        if let Some(entry) = self.order.flows.get(&key) {
            let entry = entry.clone();
            return self.memo_read(&entry);
        }
        if self.settled_only {
            return K::Pending(Wait::held(self.plan.schedule.levels[id.index()]));
        }
        // Probe local outcomes with remote calls held, then offer checks from the temporal
        // frontier while their scheduling levels are eligible (S-B-10, S-C-31).
        let calls = cost >= Cost::Finder;
        if calls && self.order.width == 0 {
            self.order.width = self.effects.temporal_width() as usize;
        }
        let mut wave = (calls && self.effects.caps_temporal_waves())
            .then(|| self.order.waves.remove(&key).unwrap_or_default());
        let outer = std::mem::replace(&mut self.rank, Cost::Pure);
        let k = self.with_demand_scope("series", |run| {
            loop {
                let value = run.probe_flow(id, env, calls);
                match value {
                    V::P(pending) if pending.atom().level > run.ceiling => {
                        break K::Pending(run.wait_for_atom(pending.atom()));
                    }
                    V::P(pending) => {
                        if let Some(wave) = &mut wave
                            && let Some(atom) = wave.front()
                        {
                            if atom.level > run.ceiling {
                                break K::Pending(run.wait_for_atom(atom));
                            }
                            run.temporal_admission_member(atom);
                            match run.send(atom) {
                                Sent::Answered => {
                                    wave.pop_front();
                                }
                                Sent::Waits(wait) => break K::Pending(wait),
                            }
                        } else if let Some(wait) =
                            run.send_frontier(id, env, calls, pending, wave.as_mut())
                        {
                            break K::Pending(wait);
                        }
                        run.settle_admission_member(true);
                    }
                    V::T => break K::T,
                    V::F => break K::F,
                    V::E(_, reason) => break K::U(reason),
                }
            }
        });
        let rank = self.rank;
        self.rank = outer.max(rank);
        if matches!(&k, K::Pending(_))
            && let Some(wave) = wave.filter(|wave| !wave.is_empty())
        {
            self.order.waves.insert(key.clone(), wave);
        }
        if !matches!(&k, K::Pending(_)) && !matches!(&k, K::U(reason) if reason.fault.is_stop()) {
            let entry = self.memo_entry(&k, rank);
            self.order.flows.insert(key, entry);
        }
        k
    }

    fn probe_flow(&mut self, id: NodeId, env: &mut Vec<Value>, calls: bool) -> V {
        if calls {
            let saved = std::mem::replace(&mut self.temporal_probe, true);
            let value = self.flow_value(id, env);
            self.temporal_probe = saved;
            value
        } else {
            self.flow_value(id, env)
        }
    }

    fn wait_for_atom(&mut self, atom: &Atom) -> Wait {
        let level = atom.level;
        let wait = if atom.discovery_blocked && self.finder_discovery.is_some() {
            self.finder_deferred = Some(self.finder_deferred.map_or(level, |min| min.min(level)));
            Wait::finder_barrier(level)
        } else {
            Wait::future(level)
        };
        atom.kind.map_or(wait, |kind| wait.with_kind(kind))
    }

    fn temporal_admission_member(&mut self, atom: &Atom) {
        let next = self.order.admission_members.len();
        let member = *self
            .order
            .admission_members
            .entry((atom.series, atom.point, atom.check))
            .or_insert(next);
        self.admission_member(member);
    }

    /// Offers a wave from this committed frontier. A settled prefix may change the
    /// frontier immediately; answers beyond an in-flight prefix do so next round.
    #[expect(
        clippy::mutable_key_type,
        reason = "MemoKey hashes immutable item identity and content"
    )]
    fn send_frontier(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
        calls: bool,
        pending: Pending,
        mut wave: Option<&mut VecDeque<Atom>>,
    ) -> Option<Wait> {
        let mut frontier = pending.frontier(self.order.frontier_width());
        let mut waiting = None;
        let mut offered = HashSet::new();
        let mut collections = HashSet::new();
        let mut remember = |run: &Self, atom: &Atom| {
            if atom.check == Check::Collection {
                let kept = &run.order.kept[atom.series];
                let Alt::Over { collection, .. } = kept.alt else {
                    unreachable!("only a pending collection is re-probed");
                };
                collections.insert((run.key(collection, &kept.env), run.frame))
            } else {
                offered.insert((atom.series, atom.point, atom.check))
            }
        };
        let mut widened = false;
        let saved_width = self.order.wave_width;
        let wait = 'wave: loop {
            for atom in frontier.atoms() {
                if widened && !remember(self, atom) {
                    continue;
                }
                if atom.level > self.ceiling {
                    break 'wave waiting.or_else(|| Some(self.wait_for_atom(atom)));
                }
                self.temporal_admission_member(atom);
                if waiting.is_some() && !self.admits_more() {
                    break 'wave waiting;
                }
                match self.send(atom) {
                    Sent::Answered if waiting.is_none() => break 'wave None,
                    Sent::Answered => {}
                    Sent::Waits(wait) if wait.is_in_flight() => {
                        if let Some(wave) = &mut wave {
                            wave.push_back(atom.clone());
                        }
                        waiting.get_or_insert(wait);
                    }
                    Sent::Waits(wait) => break 'wave waiting.or(Some(wait)),
                }
            }
            let width = self.order.frontier_width();
            if width == 1
                || frontier.atoms().len() < width
                || !self
                    .effects
                    .temporal_room(&self.admission_scopes, self.order.width)
            {
                break waiting;
            }
            // A cached check committed before the prefix can take no place. If
            // the bounded frontier ran out before the window filled, seek farther.
            if !widened {
                for atom in frontier.atoms() {
                    remember(self, atom);
                }
                widened = true;
            }
            self.order.wave_width = width.saturating_mul(2);
            self.order.derived.clear();
            let V::P(pending) = self.probe_flow(id, env, calls) else {
                break waiting;
            };
            frontier = pending.frontier(self.order.frontier_width());
        };
        self.order.wave_width = saved_width;
        wait
    }

    /// Sends the unsent check `atom`, read under the ceiling. A check whose call is in flight
    /// stays unsent; in a rule that calls a PII finder, a check that now waits for a dearer
    /// class stays unsent at that class.
    fn send(&mut self, atom: &Atom) -> Sent {
        let kept = &self.order.kept[atom.series];
        let (alt, mut env, path) = (kept.alt, kept.env.clone(), kept.path.clone());
        let saved_path = std::mem::replace(&mut self.path, path);
        if atom.check == Check::Collection {
            let Alt::Over { collection, .. } = alt else {
                unreachable!("only a collection waits as a whole")
            };
            let read = self.value(collection, &mut env);
            self.path = saved_path;
            return self.keep_flow_collection(collection, &env, read);
        }
        let point = &kept.series.points[atom.point];
        let (item, position) = (point.item.clone(), point.position);
        let (member, test, k) = match (alt, atom.check) {
            (
                Alt::Over {
                    filter: Some(filter),
                    ..
                },
                Check::Membership,
            ) => {
                env.push(item);
                let member = self.truth(filter, &mut env);
                env.pop();
                (Some(member), None, None)
            }
            (Alt::Over { filter, test, .. }, _) => {
                env.push(item);
                let (member, test, k) = self.member(filter, test, &mut env);
                env.pop();
                (member, test, Some(k))
            }
            (Alt::Element { node, .. } | Alt::Static { node }, _) => {
                (None, None, Some(self.truth(node, &mut env)))
            }
            (Alt::Fact { .. } | Alt::Nested { .. }, _) => {
                unreachable!("only a test's outcome is sent")
            }
        };
        self.path = saved_path;
        let ceiling = self.ceiling;
        let waits_at_ceiling = |k: &K| match k {
            K::Pending(wait) if wait.level <= ceiling => Some(*wait),
            _ => None,
        };
        let wait = k.as_ref().and_then(waits_at_ceiling).or_else(|| {
            member
                .as_ref()
                .filter(|_| atom.check == Check::Membership)
                .and_then(waits_at_ceiling)
        });
        if let Some(wait) = wait {
            return Sent::Waits(wait);
        }
        // A new wait remains at the original series point. The offered atom carries
        // the enclosing flow's rank, which belongs only to this frontier.
        let (member_rank, test_rank) = self.point_ranks(alt);
        let base = [&k, &test, &member]
            .into_iter()
            .any(|value| matches!(value, Some(K::Pending(_))))
            .then(|| Atom {
                rank: Arc::from([(0, position)]),
                ..atom.clone()
            });
        let value = k.map(|k| {
            let estimate =
                combined_rank(&k, member.as_ref(), test.as_ref(), member_rank, test_rank);
            self.outcome(k, position, base.as_ref(), Check::Value, estimate)
        });
        let test =
            test.map(|test| self.outcome(test, position, base.as_ref(), Check::Value, test_rank));
        // A membership whose call is in flight beside a settled value stays a check of its
        // own, sent when the flow reads it (S-C-23).
        let member = member.map(|member| {
            self.outcome(
                member,
                position,
                base.as_ref(),
                Check::Membership,
                member_rank,
            )
        });
        let kept = &mut self.order.kept[atom.series];
        let point = &mut kept.series.points[atom.point];
        if let Some(value) = value {
            point.value = value;
        }
        if let Some(filter) = &mut point.filter {
            if let Some(test) = test {
                filter.test = test;
            }
            if let Some(member) = member {
                filter.member = member;
            }
        }
        kept.series.index();
        *self.metrics.visits.rebuilds.get_mut() += 1;
        // Completions read the kept series, so they are derived again.
        self.order.derived.clear();
        self.order.settled_derived.clear();
        Sent::Answered
    }

    fn keep_flow_collection(
        &mut self,
        collection: NodeId,
        env: &[Value],
        read: Result<Value, Fault>,
    ) -> Sent {
        match read {
            Err(fault) if fault.is_pending() => Sent::Waits(fault.wait()),
            read => {
                let key = (self.key(collection, env), self.frame);
                self.order.collections.insert(key, read);
                self.order.derived.clear();
                self.order.settled_derived.clear();
                Sent::Answered
            }
        }
    }

    /// A quantifier alternative's test at an item (S-C-7): whether the item is in the
    /// filtered collection and the test alone (`None` without a filter), and `p and q` over a
    /// filter's item ([`Run::member_and_test`]). A sent test is read through every class.
    fn member(
        &mut self,
        filter: Option<NodeId>,
        test: NodeId,
        env: &mut Vec<Value>,
    ) -> (Option<K>, Option<K>, K) {
        match filter {
            None => (None, None, self.truth(test, env)),
            Some(filter) => self.member_and_test(filter, test, env),
        }
    }

    /// The flow's value over its operands' outcomes on each pair's clock: for a P, the first
    /// relevant unsent check.
    fn flow_value(&mut self, id: NodeId, env: &mut Vec<Value>) -> V {
        let width = self.order.frontier_width();
        let node = self.policy.ir().node(id);
        let (earlier, later) = (node.children[0], node.children[1]);
        let left = self.alternatives(earlier, env);
        let right = self.alternatives(later, env);
        let mut value = V::F;
        match node.op {
            Op::Flow(Flow::Before {
                within,
                written_after,
            }) => {
                for (a_index, a) in left.iter().enumerate() {
                    for (b_index, b) in right.iter().enumerate() {
                        let pair = self.before_pair(
                            *a,
                            *b,
                            (within, written_after),
                            env,
                            [a_index, b_index],
                        );
                        value = value.or(pair, width);
                        if matches!(value, V::T) {
                            return value;
                        }
                    }
                }
            }
            Op::Flow(Flow::Until) => {
                for (b_index, b) in right.iter().enumerate() {
                    let pair = self.until_pair(&left, *b, env, b_index);
                    value = value.or(pair, width);
                    if matches!(value, V::T) {
                        return value;
                    }
                }
            }
            _ => unreachable!("a flow node"),
        }
        value
    }

    /// The alternatives of operand `id` (S-C-18): an `or` of them, or one.
    fn alternatives(&self, id: NodeId, env: &[Value]) -> SmallVec<[Alt; 2]> {
        let ir = self.policy.ir();
        let node = ir.node(id);
        match &node.op {
            Op::Or => node
                .children
                .iter()
                .flat_map(|child| self.alternatives(*child, env))
                .collect(),
            Op::Quantifier(_) => {
                let mut collection = node.children[0];
                let mut filter = None;
                if matches!(ir.node(collection).op, Op::Filter) {
                    let inner = ir.node(collection);
                    filter = Some(inner.children[1]);
                    collection = inner.children[0];
                }
                if is_static(ir, id) {
                    smallvec![Alt::Static { node: id }]
                } else {
                    smallvec![Alt::Over {
                        node: id,
                        collection,
                        filter,
                        test: node.children[1],
                    }]
                }
            }
            Op::Call("function:called_tool") => smallvec![Alt::Fact {
                node: id,
                surface: Surface::ToolCalls,
            }],
            Op::Call("function:user_said") => smallvec![Alt::Fact {
                node: id,
                surface: Surface::UserMessages,
            }],
            Op::Call("function:assistant_said") => smallvec![Alt::Fact {
                node: id,
                surface: Surface::AssistantMessages,
            }],
            Op::Flow(_) => smallvec![Alt::Nested { node: id }],
            _ => {
                // A condition on the innermost enclosing element it reads whose item is an
                // event (S-C-18).
                let binder = ir
                    .facts(id)
                    .free
                    .iter()
                    .copied()
                    .find(|binder| {
                        matches!(
                            env.get(env.len().wrapping_sub(1 + *binder as usize)),
                            Some(
                                Value::Message(_)
                                    | Value::Built(_)
                                    | Value::Call(_)
                                    | Value::DerivedCall(_)
                                    | Value::Item(..)
                            )
                        )
                    })
                    .unwrap_or(u32::MAX);
                smallvec![Alt::Element { node: id, binder }]
            }
        }
    }

    /// An alternative's exact unweighted estimate.
    fn alt_score(&self, alt: Alt) -> Score {
        self.plan.schedule.estimates[alt.node().index()]
    }

    fn point_ranks(&self, alt: Alt) -> (u32, u32) {
        let ranks = &self.plan.schedule.estimate_order;
        let (filter, test) = match alt {
            Alt::Over { filter, test, .. } => (filter, test),
            _ => (None, alt.node()),
        };
        let test = ranks[test.index()];
        (filter.map_or(test, |id| ranks[id.index()]), test)
    }

    // ----- Parts and clocks ----------------------------------------------------------------

    fn parts(&mut self, alt: Alt, env: &mut Vec<Value>) -> Parts {
        let of_item = |item: &Value| {
            let mut parts = Parts::default();
            match item {
                Value::Item(section, _) => {
                    parts.sections.insert(Arc::clone(section));
                }
                _ => parts.chat = true,
            }
            parts
        };
        match alt {
            Alt::Over { collection, .. } => {
                let ty = &self.policy.ir().node(collection).ty;
                if let Some(crate::foundation::ir::Ty::SectionItem(section)) = ty.item() {
                    let mut parts = Parts::default();
                    parts.sections.insert(Arc::from(section.as_str()));
                    return parts;
                }
                Parts {
                    chat: true,
                    sections: BTreeSet::new(),
                }
            }
            Alt::Fact { .. } => Parts {
                chat: true,
                sections: BTreeSet::new(),
            },
            Alt::Element { binder, .. } => env
                .get(env.len().wrapping_sub(1 + binder as usize))
                .map_or_else(Parts::default, of_item),
            Alt::Static { .. } => Parts::default(),
            Alt::Nested { node } => {
                let key = self.key(node, env);
                if let Some(parts) = self.order.parts.get(&key) {
                    return parts.clone();
                }
                #[cfg(feature = "fakes")]
                crate::services::work::record(crate::services::work::Work::OrderStep, 1);
                let children = self.policy.ir().node(node).children.clone();
                let mut parts = Parts::default();
                for child in &*children {
                    for inner in self.alternatives(*child, env) {
                        let inner = self.parts(inner, env);
                        parts = parts.union(&inner);
                    }
                }
                self.order.parts.insert(key, parts.clone());
                parts
            }
        }
    }

    /// The clock a pair of parts is read on, or the pair's value when the order it needs is
    /// unknown (S-C-16, S-A-35): `Err(None)` when the parts need the order of input that has
    /// none, which the caller decides by whether both sides hold.
    fn clock(&mut self, parts: &Parts, list: bool) -> Result<Clock, Option<Fault>> {
        if parts.is_chat() {
            return Ok(Clock::Chat);
        }
        if let Some(clock) = self.timeline_clock().map_err(Some)? {
            return Ok(clock);
        }
        // An unbounded flow on one section can use its list order without a timeline.
        match parts.sections.first() {
            Some(section)
                if !parts.chat
                    && parts.sections.len() == 1
                    && (list || !self.other_events(section)) =>
            {
                Ok(Clock::List(Arc::clone(section)))
            }
            _ => Err(None),
        }
    }

    fn timeline_clock(&mut self) -> Result<Option<Clock>, Fault> {
        match self.input.timeline() {
            Part::Present(host) => {
                let frame = self.timeline_view.or(self.frame);
                if let Some(frame) = frame {
                    if !self.order.timelines.contains_key(&frame) {
                        let items = self.scan.frame(frame);
                        let projected = project_timeline(host, self.chat_or_none(), &items);
                        self.order.timelines.insert(frame, projected);
                    }
                    if matches!(self.order.timelines[&frame], TimelineView::Ambiguous) {
                        return Ok(None);
                    }
                }
                Ok(Some(Clock::Timeline(frame)))
            }
            // A rule that orders input items fails on a faulty timeline before it runs
            // (S-A-35); a member read through another rule's frame still meets it here.
            Part::Invalid(reason) => Err(Fault::invalid_input(reason.as_str())),
            Part::Failed(fault) => Err(fault.clone()),
            Part::Absent => Ok(None),
        }
    }

    /// Whether a part the scan reads other than list section `section` has an event: a chat
    /// event or another list section's item.
    fn other_events(&self, section: &str) -> bool {
        self.chat_or_none().is_some_and(|chat| chat.events > 0)
            || self.input.sections.iter().any(|(name, part)| {
                &**name != section
                    && matches!(part, Part::Present(data) if !data.single && !data.items.is_empty())
            })
    }

    fn timeline(&self) -> Option<&Timeline> {
        match self.input.timeline() {
            Part::Present(timeline) => Some(timeline),
            _ => None,
        }
    }

    /// Slices and filters select items on their source's clock (S-C-6, S-C-16).
    /// A derived messages value owns a new clock, even when only some of it is selected.
    pub(super) fn enter_timeline_view(
        &mut self,
        collection: NodeId,
        reader: NodeId,
        selected: &Arc<[Value]>,
        env: &mut Vec<Value>,
    ) -> Result<(), Fault> {
        let ir = self.policy.ir();
        if !self.plan.reads_timeline[reader.index()]
            || !matches!(ir.node(collection).ty.item(), Some(Ty::Message(_)))
            || selected.is_empty()
        {
            return Ok(());
        }
        let mut owner = collection;
        loop {
            let node = ir.node(owner);
            owner = match node.op {
                Op::Surface(_) => return Ok(()),
                Op::Filter | Op::Slice(..) => node.children[0],
                Op::Value(member) => self.policy.lowered()[member].condition,
                Op::Cond => match self.bool_of(node.children[0], env)? {
                    Value::Bool(true) => node.children[1],
                    _ => node.children[2],
                },
                _ => break,
            };
        }
        if !matches!(self.input.timeline(), Part::Present(_)) {
            return Ok(());
        }
        let source;
        let items = if owner == collection {
            selected
        } else {
            let value = if self.replacement_sources[owner.index()] {
                let value = self.fold_message_source(owner, env)?;
                self.materialized(value)
            } else {
                self.value(owner, env)?
            };
            source = items(&value)?;
            &source
        };
        let (_, frame) = self
            .order
            .timeline_frames
            .entry(items.as_ptr() as usize)
            .or_insert_with(|| (Arc::clone(items), self.scan.frame_index(Arc::clone(items))));
        self.timeline_view = Some(*frame);
        Ok(())
    }

    fn chat_or_none(&self) -> Option<&Chat> {
        match &self.input.chat {
            Part::Present(chat) => Some(chat),
            _ => None,
        }
    }

    /// The chat positions of the frame being read, counted over its messages and calls.
    fn frame_positions(&mut self, frame: usize) -> Arc<FramePositions> {
        if let Some(positions) = self.order.frames.get(&frame) {
            return Arc::clone(positions);
        }
        let mut positions = FramePositions::default();
        let chat = self.chat_or_none();
        for item in self.scan.frame(frame).iter() {
            match item {
                Value::Message(index) => {
                    positions.messages.insert(*index, positions.len);
                }
                Value::Built(built) => {
                    positions
                        .built
                        .insert(Arc::as_ptr(built) as usize, positions.len);
                }
                _ => continue,
            }
            positions.len += 1;
            for call in message_calls(chat, item).filter_map(|call| call_index(&call)) {
                positions.calls.insert(call, positions.len);
                positions.len += 1;
            }
        }
        let positions = Arc::new(positions);
        self.order.frames.insert(frame, Arc::clone(&positions));
        positions
    }

    /// The position of `item` on `clock`, when it is an event of it.
    fn position(&mut self, item: &Value, clock: &Clock) -> Option<usize> {
        // A text rests on the item it was read from, and a message of a derived value on the
        // item its text reads first.
        let at = |place: &Place| match place {
            Place::Message(index) => Some(Value::Message(*index)),
            Place::Call(index)
            | Place::CallField(index, _)
            | Place::CallArraySlice(index, ..)
            | Place::CallItems(index, _) => Some(Value::Call(*index)),
            Place::CutArgument(cut, ..) | Place::CutArgumentItems(cut, _) => {
                Some(Value::Call(cut.call))
            }
            Place::Item(section, index) | Place::ItemField(section, index, _) => {
                Some(Value::Item(Arc::clone(section), *index))
            }
            Place::Made(made) => match made.derived.home()? {
                Place::Message(index) => Some(Value::Message(*index)),
                Place::Call(index) | Place::CallField(index, _) => Some(Value::Call(*index)),
                Place::Item(section, index) | Place::ItemField(section, index, _) => {
                    Some(Value::Item(Arc::clone(section), *index))
                }
                _ => None,
            },
            Place::Built | Place::Slice(_) | Place::Tool(_) => None,
        };
        // A frame of derived messages orders them as its own events (S-F-23).
        if let (Clock::Chat, Some(frame), Value::Built(built)) = (clock, self.frame, item) {
            let positions = self.frame_positions(frame);
            if let Some(position) = positions.built.get(&(Arc::as_ptr(built) as usize)) {
                return Some(*position);
            }
        }
        let item = match item {
            Value::Text(text) => at(&text.place)?,
            Value::Built(built) => at(built.home.as_ref()?)?,
            Value::DerivedCall(derived) => Value::Call(derived.call),
            other => other.clone(),
        };
        match clock {
            Clock::Chat => {
                if let Some(frame) = self.frame {
                    let positions = self.frame_positions(frame);
                    return match item {
                        Value::Message(index) => positions.messages.get(&index).copied(),
                        Value::Call(index) => positions.calls.get(&index).copied(),
                        _ => None,
                    };
                }
                let chat = self.chat_or_none()?;
                match item {
                    Value::Message(index) => Some(chat.messages[index].event),
                    Value::Call(index) => Some(chat.calls[index].event),
                    _ => None,
                }
            }
            Clock::Timeline(frame) => {
                let timeline = self.timeline()?;
                let at = match item {
                    Value::Message(index) => timeline.messages.get(index).copied(),
                    Value::Call(index) => timeline.calls.get(index).copied(),
                    Value::Item(section, index) => timeline
                        .items
                        .get(&*section)
                        .and_then(|positions| positions.get(index))
                        .copied(),
                    _ => None,
                }?;
                match frame.and_then(|frame| self.order.timelines.get(&frame)) {
                    Some(TimelineView::Projected { positions, .. }) => positions.get(&at).copied(),
                    _ => Some(at),
                }
            }
            Clock::List(section) => match item {
                Value::Item(name, index) if name == *section => Some(index),
                _ => None,
            },
        }
    }

    /// The events of `clock` in position order, as items.
    fn clock_events(&mut self, clock: &Clock) -> Arc<[Value]> {
        let key = (clock.clone(), self.frame);
        if let Some(events) = self.order.events.get(&key) {
            return Arc::clone(events);
        }
        let mut events: Vec<Value> = Vec::new();
        match clock {
            Clock::Chat => {
                let chat = self.chat_or_none();
                let messages: Arc<[Value]> = match self.frame {
                    Some(frame) => self.scan.frame(frame),
                    None => chat.map_or_else(
                        || Arc::from([]),
                        |chat| (0..chat.messages.len()).map(Value::Message).collect(),
                    ),
                };
                for item in messages.iter() {
                    if matches!(item, Value::Message(_) | Value::Built(_)) {
                        events.push(item.clone());
                        events.extend(message_calls(chat, item));
                    }
                }
            }
            Clock::Timeline(frame) => {
                if let Some(TimelineView::Projected { events, .. }) =
                    frame.and_then(|frame| self.order.timelines.get(&frame))
                {
                    return Arc::clone(events);
                }
                if let Some(timeline) = self.timeline() {
                    events = vec![Value::Missing; timeline.len];
                    for (index, position) in timeline.messages.iter().enumerate() {
                        if let Some(event) = events.get_mut(*position) {
                            *event = Value::Message(index);
                        }
                    }
                    for (index, position) in timeline.calls.iter().enumerate() {
                        if let Some(event) = events.get_mut(*position) {
                            *event = Value::Call(index);
                        }
                    }
                    for (section, positions) in &timeline.items {
                        let section: Arc<str> = Arc::from(section.as_str());
                        for (index, position) in positions.iter().enumerate() {
                            events[*position] = Value::Item(Arc::clone(&section), index);
                        }
                    }
                }
            }
            Clock::List(section) => {
                let len = self.clock_len(clock);
                events.extend((0..len).map(|index| Value::Item(Arc::clone(section), index)));
            }
        }
        let events: Arc<[Value]> = events.into();
        self.order.events.insert(key, Arc::clone(&events));
        events
    }

    /// Read a single event without building the base chat's full event list.
    fn clock_event(&mut self, clock: &Clock, at: usize) -> Option<Value> {
        if matches!(clock, Clock::Chat) && self.frame.is_none() {
            let chat = self.chat_or_none()?;
            return match chat
                .messages
                .binary_search_by_key(&at, |message| message.event)
            {
                Ok(index) => Some(Value::Message(index)),
                Err(_) => chat
                    .calls
                    .binary_search_by_key(&at, |call| call.event)
                    .ok()
                    .map(Value::Call),
            };
        }
        self.clock_events(clock).get(at).cloned()
    }

    /// The number of events of `clock`.
    fn clock_len(&mut self, clock: &Clock) -> usize {
        match clock {
            Clock::Chat => match self.frame {
                Some(frame) => self.frame_positions(frame).len,
                None => self.chat_or_none().map_or(0, |chat| chat.events),
            },
            Clock::Timeline(frame) => {
                match frame.and_then(|frame| self.order.timelines.get(&frame)) {
                    Some(TimelineView::Projected { events, .. }) => events.len(),
                    _ => self.timeline().map_or(0, |timeline| timeline.len),
                }
            }
            Clock::List(section) => match self.input.sections.get(&**section) {
                Some(Part::Present(data)) => data.items.len(),
                _ => 0,
            },
        }
    }

    // ----- Outcomes ------------------------------------------------------------------------

    /// The outcomes of a base alternative on `clock`, kept for the binding; `None` while a
    /// witness is read and they were never computed.
    fn kept(
        &mut self,
        alt: Alt,
        env: &mut Vec<Value>,
        clock: &Clock,
        path: &[u32],
    ) -> Option<usize> {
        let key = (self.key(alt.node(), env), clock.clone(), self.frame);
        if let Some(index) = self.order.by_key.get(&key) {
            return Some(*index);
        }
        if self.settled_only {
            return None;
        }
        // The slot is taken before the outcomes are read, since a test that holds a flow keeps
        // that flow's outcomes first.
        let index = self.order.kept.len();
        self.order.kept.push(Kept {
            alt,
            env: env.clone(),
            path: SmallVec::from_slice(path),
            series: Series::default(),
        });
        let saved_path = std::mem::replace(&mut self.path, SmallVec::from_slice(path));
        let (points, failure) = self.outcomes(alt, env, clock, index);
        self.path = saved_path;
        // A collection that waits for a call holds no outcome yet: it is read again, in a new
        // slot, once the call answers (S-C-23).
        let waits =
            matches!(&failure, Some(V::P(pending)) if pending.atom().check == Check::Collection);
        let mut series = self.indexed_series(points, failure, false);
        // Each unsent check names its point after the points are in position order.
        for (at, point) in series.points.iter_mut().enumerate() {
            let filter = point
                .filter
                .as_mut()
                .into_iter()
                .flat_map(|filter| [&mut filter.member, &mut filter.test]);
            for value in std::iter::once(&mut point.value).chain(filter) {
                if let V::P(pending) = value {
                    pending.set_point(at);
                }
            }
        }
        self.order.kept[index].series = series;
        if !waits {
            self.order.by_key.insert(key, index);
        }
        Some(index)
    }

    /// A series' collection: the value a sent check settled, or else read now (S-C-23).
    fn flow_collection(
        &mut self,
        collection: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let key = (self.key(collection, env), self.frame);
        match self.order.collections.get(&key) {
            Some(settled) => settled.clone(),
            None => self.value(collection, env),
        }
    }

    fn outcomes(
        &mut self,
        alt: Alt,
        env: &mut Vec<Value>,
        clock: &Clock,
        series: usize,
    ) -> (Vec<Point>, Option<V>) {
        let mut points = Vec::new();
        match alt {
            Alt::Over {
                collection,
                filter,
                test,
                ..
            } => {
                let listed = match self
                    .flow_collection(collection, env)
                    .and_then(|value| items(&value))
                {
                    Ok(listed) => listed,
                    // A pending collection is a check of its own. Its call is sent only
                    // if the pair still needs the collection (S-C-23, S-C-31).
                    Err(fault) if fault.is_pending() => {
                        let rank = self.plan.schedule.estimate_order[collection.index()];
                        let atom = Atom::new(fault.wait(), rank, 0, series, Check::Collection);
                        return (Vec::new(), Some(V::pending(atom)));
                    }
                    Err(fault) => return self.failed_series(collection, fault),
                };
                let ranks = self.point_ranks(alt);
                for (index, item) in listed.iter().enumerate() {
                    *self.metrics.visits.items.get_mut() += 1;
                    let Some(position) = self.position(item, clock) else {
                        continue;
                    };
                    self.path
                        .push(u32::try_from(index).expect("a collection fits u32 items"));
                    env.push(item.clone());
                    let reads = self.member(filter, test, env);
                    env.pop();
                    self.path.pop();
                    points.push(self.quantified_point(item, position, series, reads, ranks));
                }
            }
            Alt::Fact { node, surface } => {
                let listed = match self.view(surface) {
                    Ok(listed) => listed,
                    Err(fault) => return self.failed_series(node, fault),
                };
                for (index, item) in listed.iter().enumerate() {
                    *self.metrics.visits.items.get_mut() += 1;
                    let Some(position) = self.position(item, clock) else {
                        continue;
                    };
                    self.path
                        .push(u32::try_from(index).expect("a collection fits u32 items"));
                    let k = self.fact_at(node, item);
                    self.path.pop();
                    points.push(Point::new(
                        position,
                        item.clone(),
                        self.outcome(k, position, None, Check::Value, 0),
                    ));
                }
            }
            Alt::Element { node, binder } => {
                let Some(item) = env
                    .get(env.len().wrapping_sub(1 + binder as usize))
                    .cloned()
                else {
                    return self.failed_series(
                        node,
                        Fault::unsupported(
                            "A flow operand that reads no conversation element",
                            "give each flow operand a conversation element",
                        ),
                    );
                };
                if let Some(position) = self.position(&item, clock) {
                    let value = self.point_outcome(node, env, position, series);
                    points.push(Point::new(position, item, value));
                }
            }
            Alt::Static { node } => {
                let value = self.point_outcome(node, env, 0, series);
                points.push(Point::new(0, Value::Missing, value));
            }
            Alt::Nested { .. } => unreachable!("derived"),
        }
        (points, None)
    }

    fn point_outcome(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
        position: usize,
        series: usize,
    ) -> V {
        let result = self.truth(id, env);
        let rank = self.plan.schedule.estimate_order[id.index()];
        match result {
            K::Pending(wait) => V::pending(Atom::new(wait, rank, position, series, Check::Value)),
            result => self.outcome(result, position, None, Check::Value, rank),
        }
    }

    fn quantified_point(
        &self,
        item: &Value,
        position: usize,
        series: usize,
        (member, test, value): (Option<K>, Option<K>, K),
        (member_rank, test_rank): (u32, u32),
    ) -> Point {
        let pending = [&member, &test]
            .into_iter()
            .flatten()
            .chain(std::iter::once(&value))
            .any(|value| matches!(value, K::Pending(_)));
        let atom = pending.then(|| {
            Atom::new(
                Wait::future(Level::Pure),
                test_rank,
                position,
                series,
                Check::Value,
            )
        });
        let at = |k, check, estimate| self.outcome(k, position, atom.as_ref(), check, estimate);
        let estimate = combined_rank(
            &value,
            member.as_ref(),
            test.as_ref(),
            member_rank,
            test_rank,
        );
        Point {
            position,
            item: item.clone(),
            value: at(value, Check::Value, estimate),
            filter: member.zip(test).map(|(member, test)| {
                Box::new(FilterOutcome {
                    member: at(member, Check::Membership, member_rank),
                    test: at(test, Check::Value, test_rank),
                })
            }),
        }
    }

    /// A fault of the whole series has no event position.
    fn failed_series(&self, node: NodeId, fault: Fault) -> (Vec<Point>, Option<V>) {
        let reason = self.reason(fault, self.policy.ir().facts(node).cost);
        (Vec::new(), Some(V::E(self.at(0, &reason), reason)))
    }

    /// `called_tool`, `has_tool`, `user_said` or `assistant_said` at one item of its surface
    /// (S-C-18, S-D-33), one timed search per item; an explanation reads each item's answer
    /// here too, so it asks the verdict's question (S-G-37).
    pub(super) fn fact_at(&mut self, node: NodeId, item: &Value) -> K {
        let policy = self.policy;
        let ir = policy.ir();
        let call = ir.node(node);
        let Op::Text(wanted) = &ir.node(call.children[0]).op else {
            unreachable!("the checker requires a literal")
        };
        let cost = ir.facts(node).cost;
        let held = if matches!(
            call.op,
            Op::Call("function:called_tool" | "function:has_tool")
        ) {
            match self.field(item, "name") {
                Ok(Value::Text(name)) => Ok(*name.text == **wanted),
                Ok(_) => Ok(false),
                Err(fault) => Err(fault),
            }
        } else {
            let case_sensitive = matches!(ir.node(call.children[1]).op, Op::Bool(true));
            self.said_at(item, wanted, case_sensitive)
        };
        match held {
            Ok(true) => K::T,
            Ok(false) => K::F,
            Err(fault) => K::U(self.reason(fault, cost)),
        }
    }

    /// Whether message `item` contains `needle`, as `user_said` reads one message.
    fn said_at(&mut self, item: &Value, needle: &str, case_sensitive: bool) -> Result<bool, Fault> {
        if !matches!(item, Value::Message(_) | Value::Built(_)) {
            return Ok(false);
        }
        let Value::Text(text) = self.field(item, "content")? else {
            return Ok(false);
        };
        if needle.is_empty() {
            return Ok(false);
        }
        self.check_stop()?;
        let policy = self.policy;
        if let Some(literal) = policy.bank().said(needle, case_sensitive) {
            let job = self.job(text.text.as_arc());
            return self.search(text.text.len(), || {
                policy.bank().said_in(&job, literal, &text.text)
            });
        }
        if case_sensitive {
            return self.search(text.text.len(), || contains(&text.text, needle));
        }
        let needle = needle.to_lowercase();
        let message = match item {
            Value::Message(index) => Some(&chat_of(self.input)?.messages[*index]),
            _ => None,
        };
        self.search(text.text.len(), || match message {
            Some(message) => message
                .lowercase()
                .is_some_and(|lower| contains(lower, &needle)),
            None => contains(&text.text.to_lowercase(), &needle),
        })
    }

    /// The outcomes of alternative `alt` on `clock`: a base alternative's kept series, or a
    /// nested flow's completion events, kept until a sent check changes what they read.
    fn series_of(
        &mut self,
        alt: Alt,
        env: &mut Vec<Value>,
        clock: &Clock,
        path: SmallVec<[u32; 8]>,
    ) -> Option<SeriesRef> {
        let Alt::Nested { node } = alt else {
            let index = self.kept(alt, env, clock, &path)?;
            return Some(SeriesRef {
                source: SeriesSource::Kept(index),
                path,
            });
        };
        let key = (self.key(node, env), clock.clone(), self.frame);
        let cached = self.order.derived.get(&key).or_else(|| {
            self.settled_only
                .then(|| self.order.settled_derived.get(&key))
                .flatten()
        });
        let derived = if let Some(cached) = cached {
            Arc::clone(cached)
        } else {
            let saved = std::mem::replace(&mut self.path, path.clone());
            let series = self.completions(node, env, clock);
            let computed_at = std::mem::replace(&mut self.path, saved);
            let derived = Arc::new(Derived {
                path: computed_at,
                series: series?,
            });
            // Sending a check that settles clears the derived series (S-C-23, S-C-26).
            if self.settled_only {
                self.order.settled_derived.insert(key, Arc::clone(&derived));
            } else {
                self.order.derived.insert(key, Arc::clone(&derived));
            }
            derived
        };
        Some(SeriesRef {
            source: SeriesSource::Derived(derived),
            path,
        })
    }

    /// A nested flow's completion events on `clock` (S-C-26): at each event of its later
    /// side, that event's value and the window before it; for `until`, the release term.
    fn completions(&mut self, id: NodeId, env: &mut Vec<Value>, clock: &Clock) -> Option<Series> {
        let width = self.order.frontier_width();
        #[cfg(feature = "fakes")]
        crate::services::work::record(crate::services::work::Work::OrderStep, 1);
        let node = self.policy.ir().node(id);
        let (earlier, later) = (node.children[0], node.children[1]);
        let left = self.alternatives(earlier, env);
        let right = self.alternatives(later, env);
        let mut points: Vec<Point> = Vec::new();
        let mut failure = V::F;
        match node.op {
            Op::Flow(Flow::Before {
                within,
                written_after,
            }) => {
                for (a_index, a) in left.iter().enumerate() {
                    for (b_index, b) in right.iter().enumerate() {
                        let (found, failed) = self.before_completions(
                            *a,
                            *b,
                            within,
                            written_after,
                            env,
                            [a_index, b_index],
                        )?;
                        points.extend(found);
                        failure = failure.or(failed, width);
                    }
                }
            }
            Op::Flow(Flow::Until) => {
                for (b_index, b) in right.iter().enumerate() {
                    let (found, failed) = self.until_completions(&left, *b, env, b_index)?;
                    points.extend(found);
                    failure = failure.or(failed, width);
                }
            }
            _ => unreachable!("a flow node"),
        }
        // On the outer pair's clock, each completion at its item's position; completions of
        // one event by several pairs are one `or`.
        points.retain_mut(|point| {
            let Some(position) = self.position(&point.item, clock) else {
                return false;
            };
            point.position = position;
            true
        });
        if !points.is_sorted_by_key(|point| point.position) {
            points.sort_by_key(|point| point.position);
        }
        points.dedup_by(|later, earlier| {
            if later.position != earlier.position {
                return false;
            }
            earlier.value = std::mem::replace(&mut earlier.value, V::F)
                .or(std::mem::replace(&mut later.value, V::F), width);
            true
        });
        for point in &mut points {
            point.value = std::mem::replace(&mut point.value, V::F).nested(point.position);
        }
        Some(self.indexed_series(points, Some(failure.nested(0)), true))
    }

    fn indexed_series(&mut self, points: Vec<Point>, failure: Option<V>, derived: bool) -> Series {
        let mut series = Series::new(points, failure, derived);
        series.index_allocation = Some(IndexAllocation {
            scan: Arc::clone(&self.scan.metrics),
            bytes: 0,
        });
        series.account_index();
        *self.metrics.visits.rebuilds.get_mut() += 1;
        series
    }

    fn series<'s>(&'s self, read: &'s SeriesRef) -> SeriesRead<'s> {
        let (series, from) = match &read.source {
            SeriesSource::Kept(index) => {
                let kept = &self.order.kept[*index];
                (&kept.series, kept.path.as_slice())
            }
            SeriesSource::Derived(derived) => (&derived.series, derived.path.as_slice()),
        };
        SeriesRead {
            series,
            from,
            to: &read.path,
        }
    }

    // ----- `before`, `after`, `within` (S-C-20 to S-C-22) ---------------------------------

    /// The two sides' outcomes on the pair's clock, or the pair's value when the order it
    /// needs is unknown (S-C-16).
    fn pair_series(
        &mut self,
        a: Alt,
        b: Alt,
        (list, written_after): (bool, bool),
        env: &mut Vec<Value>,
        path: [usize; 2],
    ) -> Result<Pair, V> {
        let width = self.order.frontier_width();
        let parts_a = self.parts(a, env);
        let parts_b = self.parts(b, env);
        let parts = parts_a.clone().union(&parts_b);
        let prefix = SmallVec::<[u32; 8]>::from_slice(&self.path);
        let side = |side: usize, alt: usize| {
            let mut path = prefix.clone();
            path.push(u32::try_from(side).expect("two sides"));
            path.push(u32::try_from(alt).expect("an operand fits u32 alternatives"));
            path
        };
        let (path_a, path_b) = (
            side(usize::from(written_after), path[0]),
            side(usize::from(!written_after), path[1]),
        );
        match self.clock(&parts, list) {
            Ok(clock) => {
                let Some(sa) = self.series_of(a, env, &clock, path_a) else {
                    return Ok(None);
                };
                let Some(sb) = self.series_of(b, env, &clock, path_b) else {
                    return Ok(None);
                };
                Ok(Some((sa, sb, clock)))
            }
            // `A before S` with every static `S` false is false in any order (S-C-19): the flow
            // is settled, and a faulty timeline does not reach it.
            Err(Some(_))
                if matches!(b, Alt::Static { .. }) && !matches!(a, Alt::Static { .. }) && {
                    let Some(sb) = self.series_of(b, env, &parts_b.native(), path_b.clone()) else {
                        return Ok(None);
                    };
                    self.series(&sb).holds(width).is_false()
                } =>
            {
                Err(V::F)
            }
            Err(Some(fault)) => {
                let reason = self.reason(fault, Cost::Local);
                Err(V::E(self.at(0, &reason), reason))
            }
            Err(None) => {
                // No timeline: the pair fails when both sides hold for some item, since its
                // value depends on an order the input does not state (S-C-16, S-A-35).
                let Some(sa) = self.series_of(a, env, &parts_a.native(), path_a) else {
                    return Ok(None);
                };
                let Some(sb) = self.series_of(b, env, &parts_b.native(), path_b) else {
                    return Ok(None);
                };
                let (series_a, series_b) = (self.series(&sa), self.series(&sb));
                let holds = series_a.holds(width).and(series_b.holds(width), width);
                match (a, b) {
                    // `S before B` is S's value and some event of B, in any order (S-C-19).
                    (Alt::Static { .. }, _) => Err(holds),
                    // `A before S` holds when an A item has a later item in its own list: an
                    // event follows it whatever the order, and S holds at each (S-C-19).
                    (_, Alt::Static { .. }) if !parts_a.chat && parts_a.sections.len() == 1 => {
                        let len = self.clock_len(&parts_a.native());
                        let (series_a, series_b) = (self.series(&sa), self.series(&sb));
                        let end = match len.checked_sub(1) {
                            Some(final_item) if final_item > 0 => {
                                series_a.range(0, final_item - 1).1
                            }
                            _ => 0,
                        };
                        if matches!(series_a.window(0, end, width), V::T) {
                            Err(series_b.holds(width))
                        } else {
                            Err(self.unordered(holds))
                        }
                    }
                    _ => Err(self.unordered(holds)),
                }
            }
        }
    }

    /// The value of a pair whose order is unknown, from whether both sides hold.
    fn unordered(&self, holds: V) -> V {
        match holds {
            V::T => {
                let reason = self.reason(
                    Fault::invalid_input(
                        "A timeline is required for before/after across the conversation and input items",
                    ),
                    Cost::Local,
                );
                V::E(self.at(0, &reason), reason)
            }
            other => other,
        }
    }

    fn before_pair(
        &mut self,
        a: Alt,
        b: Alt,
        (within, written_after): (Option<u64>, bool),
        env: &mut Vec<Value>,
        path: [usize; 2],
    ) -> V {
        let width = self.order.frontier_width();
        let (sa, sb, clock) =
            match self.pair_series(a, b, (within.is_none(), written_after), env, path) {
                Ok(found) => found.expect("evaluation computes every series"),
                Err(value) => return value,
            };
        let static_a = matches!(a, Alt::Static { .. });
        let static_b = matches!(b, Alt::Static { .. });
        let last = if static_b && !static_a {
            self.clock_len(&clock).checked_sub(1)
        } else {
            None
        };
        let (series_a, series_b) = (self.series(&sa), self.series(&sb));
        match (static_a, static_b) {
            // `S before B`: the value of S and some event of B (S-C-19).
            (true, _) => series_a.holds(width).and(series_b.holds(width), width),
            // `A before S`: the value of S and some event of A with an event of the clock
            // after it.
            (false, true) => {
                let end = match last {
                    Some(last) if last > 0 => series_a.range(0, last - 1).1,
                    _ => 0,
                };
                series_b
                    .holds(width)
                    .and(series_a.window_or_failure(0, end, width), width)
            }
            (false, false) => {
                let phase = phases(self.alt_score(a), self.alt_score(b), written_after);
                before_value(series_a, series_b, within, phase, width)
            }
        }
    }

    /// The completion events of `a before b` on the pair's own clock, each placed by its
    /// item (S-C-26), and the value of completions at no known event; `None` while a witness
    /// is read and a side was never computed.
    fn before_completions(
        &mut self,
        a: Alt,
        b: Alt,
        within: Option<u64>,
        written_after: bool,
        env: &mut Vec<Value>,
        path: [usize; 2],
    ) -> Option<(Vec<Point>, V)> {
        let width = self.order.frontier_width();
        let (sa, sb, clock) =
            match self.pair_series(a, b, (within.is_none(), written_after), env, path) {
                Ok(found) => found?,
                // The order is unknown: the pair completes, if at all, at an unknown event.
                Err(value) => return Some((Vec::new(), value)),
            };
        let static_a = matches!(a, Alt::Static { .. });
        let static_b = matches!(b, Alt::Static { .. });
        let phase = phases(self.alt_score(a), self.alt_score(b), written_after);
        if static_b {
            // `A before S` completes at every event after an A event, with S's value (S-C-19,
            // S-C-26): the static operand holds at each event of the clock.
            let events = self.clock_events(&clock);
            let (series_a, series_b) = (self.series(&sa), self.series(&sb));
            let value_b = series_b.holds(width).phased(phase[1]);
            let failure = series_a.failure().unwrap_or(V::F).phased(phase[0]);
            // A static earlier side holds at the boot step, so `S before S` completes at every
            // event, the first included.
            let first = if static_a {
                0
            } else {
                series_a
                    .open_points()
                    .next()
                    .map_or(usize::MAX, |point| point.position.saturating_add(1))
            };
            let mut points = Vec::new();
            for (position, item) in events.iter().enumerate().skip(first.min(events.len())) {
                let window = if static_a {
                    series_a.holds(width)
                } else {
                    let (start, end) = window_before(&series_a, position, within);
                    series_a.window(start, end, width)
                }
                .phased(phase[0]);
                let value = value_b.clone().and(window, width);
                if !value.is_false() {
                    points.push(Point::new(position, item.clone(), value));
                }
            }
            let unknown = value_b.and(failure, width);
            return Some((points, unknown));
        }
        let (series_a, series_b) = (self.series(&sa), self.series(&sb));
        let points = series_b
            .open_points()
            .filter_map(|point| {
                let window = if static_a {
                    series_a.holds(width)
                } else {
                    let (start, end) = window_before(&series_a, point.position, within);
                    series_a.window_or_failure(start, end, width)
                };
                let value = series_b
                    .at_source(point.value.clone())
                    .phased(phase[1])
                    .and(window.phased(phase[0]), width);
                (!value.is_false()).then(|| Point::new(point.position, point.item.clone(), value))
            })
            .collect();
        // B's events the input does not place complete wherever A holds before them.
        let unknown = series_b
            .failure()
            .unwrap_or(V::F)
            .and(series_a.holds(width), width);
        Some((points, unknown))
    }

    // ----- `until` (S-C-23, S-C-24) --------------------------------------------------------

    /// The sustained side's outcomes and the release's on one clock, or the pair's value when
    /// the order it needs is unknown.
    fn until_series(
        &mut self,
        sustained: &[Alt],
        release: Alt,
        env: &mut Vec<Value>,
        b_index: usize,
    ) -> Result<UntilSeries, V> {
        let width = self.order.frontier_width();
        let mut parts = self.parts(release, env);
        let release_parts = parts.clone();
        let mut sustained_parts = Vec::with_capacity(sustained.len());
        for alt in sustained {
            let alt_parts = self.parts(*alt, env);
            parts = parts.union(&alt_parts);
            sustained_parts.push(alt_parts);
        }
        let prefix = SmallVec::<[u32; 8]>::from_slice(&self.path);
        let side = |side: usize, alt: usize| {
            let mut path = prefix.clone();
            path.push(u32::try_from(side).expect("two sides"));
            path.push(u32::try_from(alt).expect("an operand fits u32 alternatives"));
            path
        };
        // Without a timeline's order, a static sustained alternative that holds holds at every
        // event, so the pair is the release's value whatever the order (S-C-23, S-A-35): the
        // flow is settled, and a missing or faulty timeline does not reach it.
        if !parts.is_chat() && self.timeline_clock().ok().flatten().is_none() {
            let native = release_parts.native();
            for (index, alt) in sustained.iter().enumerate() {
                if matches!(alt, Alt::Static { .. }) {
                    let Some(series) = self.series_of(*alt, env, &native, side(0, index)) else {
                        return Ok(None);
                    };
                    if matches!(self.series(&series).holds(width), V::T) {
                        let Some(release) = self.series_of(release, env, &native, side(1, b_index))
                        else {
                            return Ok(None);
                        };
                        return Err(self.series(&release).holds(width));
                    }
                }
            }
        }
        let clock = match self.clock(&parts, false) {
            Ok(clock) => clock,
            Err(Some(fault)) => {
                let reason = self.reason(fault, Cost::Local);
                return Err(V::E(self.at(0, &reason), reason));
            }
            Err(None) => {
                // No timeline: the pair is read on the release's part when the sustained side
                // is gated only there; otherwise it fails when the release holds (S-C-16).
                let native = release_parts.native();
                let mut cross = if release_parts.chat && !release_parts.sections.is_empty() {
                    V::T
                } else {
                    V::F
                };
                for (index, (alt, alt_parts)) in sustained.iter().zip(&sustained_parts).enumerate()
                {
                    if matches!(alt, Alt::Static { .. }) {
                        // Gated at every event, the chat's and other sections' too.
                        if release_parts
                            .sections
                            .first()
                            .is_some_and(|section| self.other_events(section))
                        {
                            cross = V::T;
                        }
                        continue;
                    }
                    if *alt_parts == release_parts {
                        continue;
                    }
                    let Some(series) =
                        self.series_of(*alt, env, &alt_parts.native(), side(0, index))
                    else {
                        return Ok(None);
                    };
                    cross = cross.or(self.series(&series).has_member(width), width);
                }
                if !cross.is_false() {
                    let Some(release) = self.series_of(release, env, &native, side(1, b_index))
                    else {
                        return Ok(None);
                    };
                    let holds = self.series(&release).holds(width).and(cross, width);
                    return Err(self.unordered(holds));
                }
                native
            }
        };
        let mut gates = Vec::with_capacity(sustained.len());
        for (index, alt) in sustained.iter().enumerate() {
            let Some(series) = self.series_of(*alt, env, &clock, side(0, index)) else {
                return Ok(None);
            };
            gates.push((*alt, series));
        }
        let Some(release) = self.series_of(release, env, &clock, side(1, b_index)) else {
            return Ok(None);
        };
        Ok(Some((gates, release, clock)))
    }

    /// Where an E of `reason` at the event of `position` ranks among a flow's reasons
    /// ([`At`], [`Run::rank_class`]).
    fn at(&self, position: usize, reason: &Reason) -> At {
        (self.rank_class(reason.class, Cost::Pure), position)
    }

    /// A test's value at the event of `position`. Pending checks retain their dependency's
    /// eligibility level and the estimate of the part that waits (S-B-10).
    fn outcome(
        &self,
        k: K,
        position: usize,
        atom: Option<&Atom>,
        check: Check,
        estimate: u32,
    ) -> V {
        match k {
            K::T => V::T,
            K::F => V::F,
            K::U(reason) => V::E(self.at(position, &reason), reason),
            K::Pending(wait) => {
                let mut atom = atom.expect("a pending outcome is an unsent check").clone();
                atom.discovery_blocked = wait.is_finder_barrier();
                atom.level = wait.level;
                atom.estimate = estimate;
                atom.kind = wait.kind();
                atom.check = check;
                V::pending(atom)
            }
        }
    }

    /// The pending value of a sustained alternative whose collection waits for a call: its
    /// gates are not known until the call answers, so the pair waits with it rather than read
    /// the side as gated nowhere (S-C-23). Among eligible checks, use the prepared estimate
    /// and then written order (S-B-10).
    /// A nested flow only adds completions (`test = T`), so its waiting collection cannot fail
    /// a gate on its own and is folded into `holds` during [`Self::until_walk`] instead.
    fn waiting_gate(&self, gates: &[(Alt, SeriesRef)]) -> Option<V> {
        gates
            .iter()
            .filter(|(alt, _)| !alt.rescues_only())
            .filter_map(|(_, series)| match &self.series(series).failure {
                Some(failure @ V::P(pending)) if pending.atom().check == Check::Collection => {
                    Some((pending.atom().order(), failure.clone()))
                }
                _ => None,
            })
            .min_by_key(|(order, _)| *order)
            .map(|(_, failure)| failure)
    }

    /// An `until` pair's value while a sustained collection waits (S-C-23): the collection's
    /// check beside the release's value, so a release that holds at no event settles the pair
    /// false without it (S-B-11).
    fn waiting_pair(&self, waits: V, release: &SeriesRef) -> V {
        let width = self.order.frontier_width();
        self.series(release).holds(width).and(waits, width)
    }

    /// The phases of an `until` pair's sides.
    fn until_phases(&self, sustained: &[Alt], release: Alt) -> [u8; 2] {
        let sustained_cost = sustained
            .iter()
            .map(|alt| self.alt_score(*alt))
            .max()
            .unwrap_or(Score::ZERO);
        phases(sustained_cost, self.alt_score(release), false)
    }

    /// A static release's value: a release at the boot step, with no gated event before it
    /// (S-C-23), so it needs no clock.
    fn static_release(&mut self, release: Alt, env: &mut Vec<Value>, b_index: usize) -> Option<V> {
        let width = self.order.frontier_width();
        let mut path = SmallVec::<[u32; 8]>::from_slice(&self.path);
        path.extend([
            1,
            u32::try_from(b_index).expect("an operand fits u32 alternatives"),
        ]);
        let series = self.series_of(release, env, &Clock::Chat, path)?;
        Some(self.series(&series).holds(width))
    }

    fn until_pair(
        &mut self,
        sustained: &[Alt],
        release: Alt,
        env: &mut Vec<Value>,
        b_index: usize,
    ) -> V {
        let width = self.order.frontier_width();
        if matches!(release, Alt::Static { .. }) {
            return self
                .static_release(release, env, b_index)
                .expect("evaluation computes every series");
        }
        let (gates, release_series, clock) =
            match self.until_series(sustained, release, env, b_index) {
                Ok(found) => found.expect("evaluation computes every series"),
                Err(value) => return value,
            };
        if let Some(waits) = self.waiting_gate(&gates) {
            return self.waiting_pair(waits, &release_series);
        }
        let len = self.clock_len(&clock);
        let releases = self.series(&release_series);
        let mut value = until_failure(self, &gates, releases);
        if matches!(value, V::T) || !releases.has_open_point() {
            return value;
        }
        let phase = self.until_phases(sustained, release);
        let _ = self.until_walk(&gates, &releases, len, phase, |release, lo, hi, held| {
            let term = release
                .window(lo, hi, width)
                .phased(phase[1])
                .and(held.clone(), width);
            value = value.clone().or(term, width);
            !matches!(value, V::T)
        });
        value
    }

    /// The release terms of `a until b` on the pair's own clock, each placed by its item
    /// (S-C-26), and the value of terms at no known event.
    fn until_completions(
        &mut self,
        sustained: &[Alt],
        release: Alt,
        env: &mut Vec<Value>,
        b_index: usize,
    ) -> Option<(Vec<Point>, V)> {
        let width = self.order.frontier_width();
        if matches!(release, Alt::Static { .. }) {
            // A release at the boot step completes at no event.
            return Some((Vec::new(), V::F));
        }
        let (gates, release_series, clock) =
            match self.until_series(sustained, release, env, b_index) {
                Ok(found) => found?,
                Err(value) => return Some((Vec::new(), value)),
            };
        if let Some(waits) = self.waiting_gate(&gates) {
            return Some((Vec::new(), self.waiting_pair(waits, &release_series)));
        }
        let len = self.clock_len(&clock);
        let phase = self.until_phases(sustained, release);
        let release = self.series(&release_series);
        let unknown = until_failure(self, &gates, release);
        let mut out = Vec::new();
        if !release.has_open_point() {
            return Some((out, unknown));
        }
        let _ = self.until_walk(&gates, &release, len, phase, |release, lo, hi, held| {
            for point in &release.points[lo..hi] {
                let value = release
                    .at_source(point.value.clone())
                    .phased(phase[1])
                    .and(held.clone(), width);
                if !value.is_false() {
                    out.push(Point::new(point.position, point.item.clone(), value));
                }
            }
            true
        });
        Some((out, unknown))
    }

    /// One forward pass of `until` (S-C-23, S-C-28) over the gated events: before each gated
    /// event, the releases since the previous one are read with "held", the `and` of the
    /// sustained side at every earlier gated event; then the event's gate updates "held". A
    /// static sustained alternative is gated at every event of the clock. An event's gate is
    /// read over the alternatives whose collection holds it: an item a filter may exclude
    /// gates only as far as it is in the collection (S-C-7, S-C-23). `visit` sees each run of
    /// release points `lo..hi` with its "held" and returns whether to go on. The walk returns
    /// the position of the first failed gate, if it reached one.
    fn until_walk(
        &self,
        gates: &[(Alt, SeriesRef)],
        release: &SeriesRead<'_>,
        len: usize,
        phase: [u8; 2],
        mut visit: impl FnMut(&SeriesRead<'_>, usize, usize, &V) -> bool,
    ) -> Option<usize> {
        let width = self.order.frontier_width();
        let mut held = V::T;
        let mut statics = V::F;
        let mut has_static = false;
        let mut nested_failure = V::F;
        let mut cursors: Vec<(SeriesRead<'_>, usize)> = Vec::new();
        for (alt, series) in gates {
            let series = self.series(series);
            if matches!(alt, Alt::Static { .. }) {
                has_static = true;
                statics = statics.or(series.holds(width), width);
            } else {
                if alt.rescues_only()
                    && let Some(failure) = series.failure()
                {
                    nested_failure = nested_failure.or(failure, width);
                }
                cursors.push((series, 0));
            }
        }
        let mut lo = 0usize;
        let mut position = 0usize;
        loop {
            // The next gated event.
            let mut next: Option<usize> = None;
            for (series, at) in &cursors {
                if let Some(point) = series.points.get(*at) {
                    next = Some(next.map_or(point.position, |n| n.min(point.position)));
                }
            }
            if has_static && position < len {
                next = Some(next.map_or(position, |n| n.min(position)));
            }
            let Some(at) = next else {
                // No gated event remains: every later release reads the final "held".
                visit(release, lo, release.points.len(), &held);
                return None;
            };
            // Releases up to and at `at`, read with the gates of earlier events.
            let hi = lo + release.points[lo..].partition_point(|point| point.position <= at);
            if hi > lo {
                if !visit(release, lo, hi, &held) {
                    return None;
                }
                lo = hi;
            }
            // The gate at `at`: "some alternative holds the event and its test holds, or none
            // holds it and its test fails", from each alternative's membership and test alone,
            // so a test that holds gates nothing whatever its membership is, and one that fails
            // waits for it (S-B-11, S-C-23).
            let mut holds = nested_failure.clone();
            let mut fails = V::F;
            for (series, cursor) in &mut cursors {
                while let Some(point) = series.points.get(*cursor)
                    && point.position == at
                {
                    let (member, test) = if series.derived {
                        // A nested flow gates only at its completion events, where it holds.
                        (series.at_source(point.value.clone()), V::T)
                    } else if let Some(filter) = &point.filter {
                        (
                            series.at_source(filter.member.clone()),
                            series.at_source(filter.test.clone()),
                        )
                    } else {
                        (V::T, series.at_source(point.value.clone()))
                    };
                    holds = holds.or(member.clone().and(test.clone(), width), width);
                    fails = fails.or(member.and(test.not(), width), width);
                    *cursor += 1;
                }
            }
            if has_static && at < len {
                holds = holds.or(statics.clone(), width);
                fails = fails.or(statics.clone().not(), width);
            }
            let gate = holds.or(fails.not(), width);
            held = held.and(gate.phased(phase[0]), width);
            // Once a gated event fails, no later release can hold.
            if held.is_false() {
                return Some(at);
            }
            position = at + 1;
        }
    }

    // ----- Witness (S-C-32) ----------------------------------------------------------------

    /// The steps a holding flow rests on: for `before`, the completing event, the first with
    /// a T contribution, and the first T event in its window; for `until`, the first release
    /// with a T term and every gated event before it. Each step brings its test's own steps.
    /// Only outcomes the verdict computed are read (S-B-11): a pair the verdict did not reach
    /// is not evaluated for the witness.
    #[expect(
        clippy::mutable_key_type,
        reason = "Key hashes immutable item identity and content, not SharedText's lazy cache"
    )]
    pub(super) fn flow_witness(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
        holds: bool,
    ) -> Vec<Step> {
        if !holds && !self.reports_witness_details() {
            return Vec::new();
        }
        self.with_settled_only(true, |this| {
            let saved = std::mem::take(&mut this.order.settled_derived);
            let steps = if holds {
                let mut seen = HashSet::new();
                this.flow_support(id, env)
                    .into_iter()
                    .flat_map(|(alt, item)| this.point_steps(alt, &item, env, &mut seen))
                    .collect()
            } else {
                this.false_flow_support(id, env)
            };
            this.order.settled_derived = saved;
            steps
        })
    }

    /// A failed order check cites the domains it inspected. `until` needs only the
    /// checked prefix through the first failed gate, inclusive.
    fn false_flow_support(&mut self, id: NodeId, env: &mut Vec<Value>) -> Vec<Step> {
        let node = self.policy.ir().node(id);
        let left = self.alternatives(node.children[0], env);
        let right = self.alternatives(node.children[1], env);
        let mut steps = Vec::new();
        for (j, &b) in right.iter().enumerate() {
            match node.op {
                Op::Flow(Flow::Before {
                    within,
                    written_after,
                }) => {
                    for (i, &a) in left.iter().enumerate() {
                        if let Ok(Some((sa, sb, _))) =
                            self.pair_series(a, b, (within.is_none(), written_after), env, [i, j])
                        {
                            self.cite_inspected(a, &sa, usize::MAX, &mut steps);
                            self.cite_inspected(b, &sb, usize::MAX, &mut steps);
                        }
                    }
                }
                Op::Flow(Flow::Until) if !matches!(b, Alt::Static { .. }) => {
                    if let Ok(Some((gates, release, clock))) = self.until_series(&left, b, env, j) {
                        let len = self.clock_len(&clock);
                        let broken = self.until_walk(
                            &gates,
                            &self.series(&release),
                            len,
                            [0, 1],
                            |_, _, _, _| true,
                        );
                        let end = broken.map_or(len, |at| at + 1);
                        for (alt, series) in &gates {
                            self.cite_inspected(*alt, series, end, &mut steps);
                        }
                        self.cite_inspected(b, &release, end, &mut steps);
                        // Keep a tested field's quote when the break is also an observed point.
                        if let Some(at) = broken
                            && gates.iter().any(|(alt, series)| {
                                matches!(alt, Alt::Static { .. })
                                    && self.series(series).holds(1).is_false()
                            })
                        {
                            steps.extend(
                                self.clock_event(&clock, at)
                                    .and_then(|item| self.step(&item)),
                            );
                        }
                    }
                }
                _ => {}
            }
        }
        steps
    }

    fn cite_inspected(&mut self, alt: Alt, series: &SeriesRef, end: usize, steps: &mut Vec<Step>) {
        let start = steps.len();
        steps.extend(
            self.series(series)
                .points
                .iter()
                .take_while(|point| point.position < end)
                .filter(|point| matches!(point.value, V::T | V::F))
                .filter_map(|point| match alt {
                    Alt::Fact { node, .. } => self.fact_step(node, &point.item),
                    _ => self.step(&point.item),
                }),
        );
        if let Alt::Fact { node, .. } = alt {
            self.record_fact_steps(node, &steps[start..]);
        }
    }

    /// The points a holding flow rests on, each with its alternative.
    #[expect(
        clippy::too_many_lines,
        reason = "the support of both flow forms, each read as its value is"
    )]
    fn flow_support(&mut self, id: NodeId, env: &mut Vec<Value>) -> Vec<(Alt, Value)> {
        let node = self.policy.ir().node(id);
        let (earlier, later) = (node.children[0], node.children[1]);
        let left = self.alternatives(earlier, env);
        let right = self.alternatives(later, env);
        match node.op {
            Op::Flow(Flow::Before {
                within,
                written_after,
            }) => {
                // The smallest completing position over every pair, then the smallest earlier
                // event in its window.
                let mut best: Option<(usize, usize, Alt, Value, Alt, Value)> = None;
                for (a_index, a) in left.iter().enumerate() {
                    for (b_index, b) in right.iter().enumerate() {
                        let Ok(Some((sa, sb, clock))) = self.pair_series(
                            *a,
                            *b,
                            (within.is_none(), written_after),
                            env,
                            [a_index, b_index],
                        ) else {
                            continue;
                        };
                        let static_a = matches!(a, Alt::Static { .. });
                        let static_b = matches!(b, Alt::Static { .. });
                        let events = self.clock_events(&clock);
                        let (series_a, series_b) = (self.series(&sa), self.series(&sb));
                        let found =
                            if static_a && static_b {
                                matches!(series_a.holds(1).and(series_b.holds(1), 1), V::T)
                                    .then_some((0, 0, Value::Missing, Value::Missing))
                            } else if static_b {
                                // `A before S`: the first T event of A with an event after it,
                                // which completes the pair, when S holds.
                                let end = match events.len() {
                                    0 | 1 => 0,
                                    len => series_a.range(0, len - 2).1,
                                };
                                if matches!(series_b.holds(1), V::T) {
                                    series_a.first_true(0, end).map(|i| {
                                        let position = series_a.points[i].position;
                                        (
                                            position + 1,
                                            position,
                                            series_a.points[i].item.clone(),
                                            events[position + 1].clone(),
                                        )
                                    })
                                } else {
                                    None
                                }
                            } else {
                                series_b.points.iter().find_map(|point| {
                                    if !matches!(point.value, V::T) {
                                        return None;
                                    }
                                    if static_a {
                                        return matches!(series_a.holds(1), V::T).then(|| {
                                            (point.position, 0, Value::Missing, point.item.clone())
                                        });
                                    }
                                    let (start, end) =
                                        window_before(&series_a, point.position, within);
                                    series_a.first_true(start, end).map(|i| {
                                        (
                                            point.position,
                                            series_a.points[i].position,
                                            series_a.points[i].item.clone(),
                                            point.item.clone(),
                                        )
                                    })
                                })
                            };
                        if let Some((j, i, a_item, b_item)) = found
                            && best.as_ref().is_none_or(|best| (j, i) < (best.0, best.1))
                        {
                            best = Some((j, i, *a, a_item, *b, b_item));
                        }
                    }
                }
                best.map_or_else(Vec::new, |(_, _, a, a_item, b, b_item)| {
                    Vec::from([(a, a_item), (b, b_item)])
                })
            }
            Op::Flow(Flow::Until) => {
                let mut best: Option<(usize, Vec<(Alt, Value)>)> = None;
                for (b_index, b) in right.iter().enumerate() {
                    if matches!(b, Alt::Static { .. }) {
                        if let Some(V::T) = self.static_release(*b, env, b_index) {
                            best = Some((0, Vec::from([(*b, Value::Missing)])));
                        }
                        continue;
                    }
                    let Ok(Some((gates, release, clock))) =
                        self.until_series(&left, *b, env, b_index)
                    else {
                        continue;
                    };
                    let len = self.clock_len(&clock);
                    let Some((j, release_item)) = self.first_release(&gates, &release, len) else {
                        continue;
                    };
                    if best.as_ref().is_some_and(|best| best.0 <= j) {
                        continue;
                    }
                    let mut support = self.gated_before(&gates, &clock, j);
                    support.push((*b, release_item));
                    best = Some((j, support));
                }
                best.map_or_else(Vec::new, |(_, support)| support)
            }
            _ => unreachable!("a flow node"),
        }
    }

    /// The first release with a T term: its position and item.
    fn first_release(
        &self,
        gates: &[(Alt, SeriesRef)],
        release: &SeriesRef,
        len: usize,
    ) -> Option<(usize, Value)> {
        let release = self.series(release);
        let mut first: Option<(usize, Value)> = None;
        let _ = self.until_walk(gates, &release, len, [0, 1], |release, lo, hi, held| {
            if matches!(held, V::T)
                && let Some(at) = release.first_true(lo, hi)
            {
                let point = &release.points[at];
                first = Some((point.position, point.item.clone()));
                return false;
            }
            true
        });
        first
    }

    /// Every gated event before position `j` on `clock`: a static gate's every event, the
    /// other gates' T events.
    fn gated_before(
        &mut self,
        gates: &[(Alt, SeriesRef)],
        clock: &Clock,
        j: usize,
    ) -> Vec<(Alt, Value)> {
        let events = self.clock_events(clock);
        let mut support = Vec::new();
        for (alt, series) in gates {
            if matches!(alt, Alt::Static { .. }) {
                support.extend(events.iter().take(j).map(|item| (*alt, item.clone())));
                continue;
            }
            let series = self.series(series);
            for point in &series.points {
                if point.position < j && matches!(point.value, V::T) {
                    support.push((*alt, point.item.clone()));
                }
            }
        }
        support
    }

    /// A supporting point's steps: its item's step and its test's steps there.
    #[expect(
        clippy::mutable_key_type,
        reason = "Key hashes immutable item identity and content, not SharedText's lazy cache"
    )]
    fn point_steps(
        &mut self,
        alt: Alt,
        item: &Value,
        env: &mut Vec<Value>,
        seen: &mut HashSet<(Alt, Key)>,
    ) -> Vec<Step> {
        if !seen.insert((alt, Key(item.clone()))) {
            return Vec::new();
        }
        #[cfg(feature = "fakes")]
        crate::services::work::record(crate::services::work::Work::OrderStep, 1);
        let mut steps = Vec::new();
        match alt {
            Alt::Over { filter, test, .. } => {
                steps.extend(self.step(item));
                env.push(item.clone());
                if let Some(filter) = filter {
                    steps.extend(self.witness(filter, env, true));
                }
                steps.extend(self.witness(test, env, true));
                env.pop();
            }
            Alt::Fact { node, .. } => {
                steps.extend(self.fact_step(node, item));
                self.record_fact_steps(node, &steps);
            }
            Alt::Element { node, .. } | Alt::Static { node } => {
                // A static operand's step is the event it is read at, when one completes the
                // pair.
                steps.extend(self.step(item));
                steps.extend(self.witness(node, env, true));
            }
            Alt::Nested { node } => {
                // The nested flow's support at this completion event.
                for (alt, item) in self.nested_support(node, item, env) {
                    steps.extend(self.point_steps(alt, &item, env, seen));
                }
            }
        }
        steps
    }

    /// The support of nested flow `id` at the completion event of `item`: that event and,
    /// over every pair completing there, the first T event of a window (or, for `until`, the
    /// gated events before it).
    fn nested_support(
        &mut self,
        id: NodeId,
        item: &Value,
        env: &mut Vec<Value>,
    ) -> Vec<(Alt, Value)> {
        let node = self.policy.ir().node(id);
        let (earlier, later) = (node.children[0], node.children[1]);
        let left = self.alternatives(earlier, env);
        let right = self.alternatives(later, env);
        match node.op {
            Op::Flow(Flow::Before {
                within,
                written_after,
            }) => {
                let mut best: Option<(usize, Vec<(Alt, Value)>)> = None;
                for (a_index, a) in left.iter().enumerate() {
                    for (b_index, b) in right.iter().enumerate() {
                        let Ok(Some((sa, sb, clock))) = self.pair_series(
                            *a,
                            *b,
                            (within.is_none(), written_after),
                            env,
                            [a_index, b_index],
                        ) else {
                            continue;
                        };
                        let Some(j) = self.position(item, &clock) else {
                            continue;
                        };
                        let (series_a, series_b) = (self.series(&sa), self.series(&sb));
                        let completes = if matches!(b, Alt::Static { .. }) {
                            matches!(series_b.holds(1), V::T)
                        } else {
                            let (start, end) = series_b.range(j, j);
                            series_b.first_true(start, end).is_some()
                        };
                        if !completes {
                            continue;
                        }
                        let found = if matches!(a, Alt::Static { .. }) {
                            matches!(series_a.holds(1), V::T)
                                .then(|| (0, Vec::from([(*a, Value::Missing), (*b, item.clone())])))
                        } else {
                            let (start, end) = window_before(&series_a, j, within);
                            series_a.first_true(start, end).map(|i| {
                                let point = &series_a.points[i];
                                (
                                    point.position,
                                    Vec::from([(*a, point.item.clone()), (*b, item.clone())]),
                                )
                            })
                        };
                        if let Some((i, support)) = found
                            && best.as_ref().is_none_or(|best| i < best.0)
                        {
                            best = Some((i, support));
                        }
                    }
                }
                best.map_or_else(Vec::new, |(_, support)| support)
            }
            Op::Flow(Flow::Until) => {
                for (b_index, b) in right.iter().enumerate() {
                    if matches!(b, Alt::Static { .. }) {
                        continue;
                    }
                    let Ok(Some((gates, release, clock))) =
                        self.until_series(&left, *b, env, b_index)
                    else {
                        continue;
                    };
                    let Some(j) = self.position(item, &clock) else {
                        continue;
                    };
                    let len = self.clock_len(&clock);
                    // This pair's release term at j must hold.
                    let mut holds = false;
                    let release_series = self.series(&release);
                    let _ = self.until_walk(
                        &gates,
                        &release_series,
                        len,
                        [0, 1],
                        |release, lo, hi, held| {
                            let (start, end) = release.range(j, j);
                            let (start, end) = (start.max(lo), end.min(hi));
                            if start < end {
                                holds = matches!(held, V::T)
                                    && release.first_true(start, end).is_some();
                                return false;
                            }
                            true
                        },
                    );
                    if !holds {
                        continue;
                    }
                    let mut support = self.gated_before(&gates, &clock, j);
                    support.push((*b, item.clone()));
                    return support;
                }
                Vec::new()
            }
            _ => unreachable!("a flow node"),
        }
    }
}

/// The value an `until` pair takes at events the input does not place: a release that failed
/// may hold at the first event, and a sustained side that failed is unknown wherever the
/// release holds (S-C-16, S-C-23). A nested flow only adds completions (`test = T`), so its
/// unplaced failure cannot fail a gate on its own and is folded into `holds` in `until_walk`.
fn until_failure(run: &Run<'_>, gates: &[(Alt, SeriesRef)], release: SeriesRead<'_>) -> V {
    let width = run.order.frontier_width();
    let mut value = release.failure().unwrap_or(V::F);
    for (alt, series) in gates {
        if alt.rescues_only() {
            continue;
        }
        if let Some(failure) = run.series(series).failure() {
            value = value.or(failure.and(release.holds(width), width), width);
        }
    }
    value
}

/// The indexes of `series`' points in the window before position `j`: `j − N ..= j − 1`, or
/// every earlier point without a bound.
fn window_before(series: &Series, j: usize, within: Option<u64>) -> (usize, usize) {
    let Some((low, high)) = earlier_bounds(j, within) else {
        return (0, 0);
    };
    series.range(low, high)
}

fn earlier_bounds(j: usize, within: Option<u64>) -> Option<(usize, usize)> {
    if j == 0 {
        return None;
    }
    let low = match within {
        Some(n) => j.saturating_sub(usize::try_from(n).unwrap_or(usize::MAX)),
        None => 0,
    };
    Some((low, j - 1))
}

/// The indexes of `series`' points in the window after position `i`: `i + 1 ..= i + N`.
fn window_after(series: &Series, i: usize, within: Option<u64>) -> (usize, usize) {
    let (low, high) = later_bounds(i, within);
    series.range(low, high)
}

fn later_bounds(i: usize, within: Option<u64>) -> (usize, usize) {
    let high = match within {
        Some(n) => i.saturating_add(usize::try_from(n).unwrap_or(usize::MAX)),
        None => usize::MAX,
    };
    (i.saturating_add(1), high)
}

/// `A before(within: N) B` over two sides' outcomes (S-C-20, S-C-21): the `or` over pairs
/// `i < j` (within N) of `a(i) and b(j)`, read from the shorter side, each of its points
/// against its window on the other side; events a side's input does not place pair with any
/// event of the other side.
fn before_value(
    a: SeriesRead<'_>,
    b: SeriesRead<'_>,
    within: Option<u64>,
    phases: [u8; 2],
    width: usize,
) -> V {
    let mut value = V::F;
    for (series, other, phase) in [(a, b, phases[0]), (b, a, phases[1])] {
        if let Some(failure) = series.failure() {
            value = value.or(failure.phased(phase).and(other.holds(width), width), width);
        }
    }
    if matches!(value, V::T) || !a.has_open_point() || !b.has_open_point() {
        return value;
    }
    if within.is_none()
        && let Some(first) = a.first_true(0, a.points.len())
        && {
            let (lo, hi) = window_after(&b, a.points[first].position, None);
            b.first_true(lo, hi).is_some()
        }
    {
        return V::T;
    }
    let forward = a.points.len() <= b.points.len();
    let (points, other, own, theirs) = if forward {
        (a, b, phases[0], phases[1])
    } else {
        (b, a, phases[1], phases[0])
    };
    for point in points.open_points() {
        let (low, high) = if forward {
            window_after(&other, point.position, within)
        } else {
            window_before(&other, point.position, within)
        };
        let term = points
            .at_source(point.value.clone())
            .phased(own)
            .and(other.window(low, high, width).phased(theirs), width);
        value = value.or(term, width);
        if matches!(value, V::T) {
            return value;
        }
    }
    value
}

/// The phases of a pair's two sides, earlier side first (S-C-31): the side of the cheaper
/// class is sent first, and on a tie the left side as written, which for `B after A` is the
/// later side.
fn phases(cost_a: Score, cost_b: Score, written_after: bool) -> [u8; 2] {
    if cost_b < cost_a || (cost_b == cost_a && written_after) {
        [1, 0]
    } else {
        [0, 1]
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::super::ScanState;
    use super::*;
    use crate::eval::effects::Fake;
    use crate::eval::input::Admission;
    use crate::eval::input::admit;
    use crate::eval::plan::Plan;
    use crate::load::Environment;
    use crate::load::Source;
    use crate::load::Version;
    use crate::load::load;
    use crate::services::conversation::Limits;
    use crate::services::conversation::Reads;
    use crate::services::json::Json;

    /// The state a binding keeps after evaluating `condition` over a conversation of `turns`
    /// turns: the events, the outcome points kept and the flow values kept.
    fn state(condition: &str, turns: usize) -> (usize, usize, usize) {
        let text = format!("rule \"R\"\ncondition:\n    {condition}\n");
        let sources = [Source {
            name: "inline:0".to_owned(),
            text,
        }];
        let environment = Environment::empty(Version::parse("2.0.0a1").unwrap());
        let policy = load(&sources, &environment).unwrap();
        let plan = Plan::new(&policy);
        let mut messages = Vec::new();
        for turn in 0..turns {
            messages.push(format!(
                r#"{{"role": "user", "content": "{}"}}"#,
                if turn % 3 == 0 { "a" } else { "b" }
            ));
            let name = if turn % 4 == 0 { "read" } else { "exec" };
            messages.push(format!(
                r#"{{"role": "assistant", "content": "", "tool_calls": [{{"id": "c{turn}", "type": "function", "function": {{"name": "{name}", "arguments": "{{}}"}}}}]}}"#
            ));
            messages.push(format!(
                r#"{{"role": "tool", "tool_call_id": "c{turn}", "content": "x"}}"#
            ));
        }
        let json = Json::parse(
            &format!(r#"{{"messages": [{}]}}"#, messages.join(",")),
            false,
        )
        .unwrap();
        let rule = &policy.rule_reads()[0];
        let reads = Reads {
            chat: rule.chat,
            tools: rule.tools,
            sections: rule.sections.clone(),
            timeline: rule.timeline,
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
        let effects = Fake::new(|_: &_, _: &_| Ok(Value::Missing));
        let scan = ScanState::new(&policy, &plan, &input, &limits);
        let params = BTreeMap::new();
        let mut run = Run::new(
            &scan,
            &params,
            None,
            &effects,
            crate::services::stop::StopView::default(),
        );
        let root = policy.lowered()[0].condition;
        let _ = run.truth(root, &mut Vec::new());
        let events = turns * 4;
        let kept = run
            .order
            .kept
            .iter()
            .map(|kept| kept.series.points.len())
            .sum::<usize>()
            + run
                .order
                .derived
                .values()
                .map(|derived| derived.series.points.len())
                .sum::<usize>();
        (events, kept, run.order.flows.len())
    }

    #[test]
    fn kept_outcomes_grow_linearly_with_the_conversation() {
        // The pass keeps one outcome per event of each alternative's collection, and one
        // value per flow and binding of the elements it reads; its running values are a
        // constant per pair. So doubling the conversation at most doubles what is kept.
        for condition in [
            "user_said(\"a\") before called_tool(\"read\")",
            "all m in user_messages where (m.content contains \"a\") before called_tool(\"read\")",
            "any m in user_messages where (m.content contains \"b\") and not ((m.content contains \"b\") before(within: 3) called_tool(\"read\")) and ((m.content contains \"b\") before(within: 8) called_tool(\"exec\"))",
            "(called_tool(\"exec\") before called_tool(\"read\")) before(within: 2) user_said(\"a\")",
            "called_tool(\"exec\") until called_tool(\"never\")",
        ] {
            let mut previous: Option<(usize, usize, usize)> = None;
            for turns in [100, 200, 400] {
                let (events, kept, flows) = state(condition, turns);
                assert!(
                    kept <= 4 * events,
                    "{condition}: {kept} points for {events} events"
                );
                if let Some((before_events, before_kept, before_flows)) = previous {
                    assert_eq!(events, 2 * before_events);
                    assert!(kept <= 2 * before_kept + 4, "{condition}");
                    assert!(flows <= 2 * before_flows + 4, "{condition}");
                }
                previous = Some((events, kept, flows));
            }
        }
    }

    fn atom(position: usize) -> Atom {
        Atom::new(Wait::future(Level::Paid), 0, position, 0, Check::Value)
    }

    #[test]
    fn kleene_with_pending() {
        let p = |position| V::pending(atom(position));
        assert!(matches!(p(3).or(p(1), 1), V::P(p) if p.atom().rank[0].1 == 1));
        assert!(matches!(p(3).and(V::F, 1), V::F));
        assert!(matches!(p(3).or(V::T, 1), V::T));
    }

    #[test]
    fn a_pending_value_that_cannot_change_the_result_settles() {
        let error = || {
            V::E(
                (Cost::Pure, 0),
                Arc::new(Reason {
                    fault: Fault::invalid_input("x"),
                    class: Cost::Pure,
                    path: Arc::from([]),
                }),
            )
        };
        let p = || V::pending(atom(1));
        // `P and E` can only be F or E, so `E or (P and E)` is E whatever P gives.
        assert!(matches!(error().or(p().and(error(), 1), 1), V::E(..)));
        // `P and E` can still be F, so it stays pending on its own.
        assert!(
            matches!(p().and(error(), 1), V::P(p) if p.can_true().is_none() && p.can_false().is_some())
        );
        // `not` swaps T and F.
        assert!(
            matches!(p().and(error(), 1).not(), V::P(p) if p.can_true().is_some() && p.can_false().is_none())
        );
    }

    #[test]
    fn nested_checks_rank_under_their_outer_position() {
        // A nested completion at outer position 2 whose check is at inner position 0 ranks
        // after a base check at outer position 1.
        let inner = V::pending(atom(0)).nested(2);
        let base = V::pending(atom(1));
        assert!(
            matches!(inner.or(base, 1), V::P(p) if p.atom().rank.len() == 1 && p.atom().rank[0].1 == 1)
        );
    }

    #[test]
    fn windows_seek_sparse_capabilities_in_exact_cost_order() {
        // Adjacent priorities share a bucket. A range chooses the cheaper check even when
        // it is at the later source position.
        let levels: Vec<_> = Level::in_mask((1 << 31) - 1)
            .flat_map(|level| [level; 2])
            .collect();
        let points = levels
            .iter()
            .rev()
            .enumerate()
            .map(|(at, &level)| {
                let yes_rank = u32::try_from(levels.len() - 1 - at).unwrap();
                let no_rank = u32::try_from(at).unwrap();
                let yes = Atom::new(Wait::future(level), yes_rank, at, 0, Check::Value);
                let no = Atom::new(Wait::future(levels[at]), no_rank, at, 1, Check::Membership);
                let pending =
                    Pending::from_parts(Some(Demand::One(yes)), Some(Demand::One(no))).unwrap();
                Point::new(at, Value::Missing, V::P(pending))
            })
            .collect();
        let series = Series::new(points, None, false);
        for end in 2..=levels.len() {
            let start = end - 2;
            let V::P(pending) = series.window(start, end, 1) else {
                panic!("the window is pending");
            };
            assert_eq!(
                pending.can_true().unwrap().estimate as usize,
                levels.len() - end
            );
            assert_eq!(pending.can_false().unwrap().estimate as usize, start);
        }
    }

    #[test]
    fn windows_are_strict_and_inclusive() {
        let point = |position, value| Point::new(position, Value::Missing, value);
        let a = Series::new(vec![point(1, V::T)], None, false);
        let b = Series::new(vec![point(1, V::T), point(3, V::T)], None, false);
        let a = SeriesRead {
            series: &a,
            from: &[],
            to: &[],
        };
        let b = SeriesRead {
            series: &b,
            from: &[],
            to: &[],
        };
        assert!(matches!(before_value(a, b, Some(2), [0, 1], 1), V::T));
        assert!(matches!(before_value(a, b, Some(1), [0, 1], 1), V::F));
        assert!(matches!(before_value(b, a, None, [0, 1], 1), V::F));
    }
}
