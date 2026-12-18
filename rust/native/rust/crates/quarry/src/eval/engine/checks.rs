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

//! The binding's record of its decision tree's checks (S-G-43), and the path steps read
//! from it. Only a binding asked for decision paths keeps a [`Recording`]; without one the
//! evaluator reads no clock and keeps nothing here.
//!
//! The record keeps, for each check, what it first settled to, the time the scan spent
//! grounding it and whether a model call it read was its own. A check is grounded from its
//! first read that computes, outside every other check, to its first settled read, its
//! calls' waits between rounds included. A split check the walk reaches is read at every
//! chunk once the verdict and its collection have settled (C-462). Completion's interval is
//! part of its time. Exploration computes off-path checks after the atoms, and starts a
//! skipped split's clock when the explanation first reads one of its sites (S-G-40). A
//! step's details are a view of the record and the binding's memo, read without a new call.

use crate::eval::decision::ChunkWork;
use crate::foundation::failure_type::FailureType;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use serde_json::Value as J;
use serde_json::json;

use super::K;
use super::Run;
use super::explain::unsettled;
use super::items;
use crate::eval::decision::CheckRead;
use crate::eval::decision::DecisionTree;
use crate::eval::decision::millis;
use crate::eval::effects::Answered;
use crate::eval::effects::Request;
use crate::eval::effects::ScheduledRead;
use crate::eval::outcome::Reason;
use crate::foundation::fault::Fault;
use crate::foundation::ir::NodeId;
use crate::foundation::numbers::Int;
use crate::foundation::scheduling::Level;
use crate::load::decision::Check;
use crate::load::decision::ChunkCheck;
use crate::load::decision::Form;
use crate::load::decision::chunk_check;
use crate::load::decision::counts_split;
use crate::services::value::Value;
use crate::services::value::Window;

/// A binding's record of its tree's checks.
pub(super) struct Recording {
    tree: Arc<DecisionTree>,
    /// Each check's record, or one for the condition of a whole-rule step.
    clocks: smallvec::SmallVec<[Clock; 1]>,
    /// The check being grounded: the calls read meanwhile are its.
    active: Option<usize>,
    /// Whether a reached split lists each chunk (full explanation or selected exploration).
    listing: bool,
    /// Whether the explanation pass grounds the checks the walk did not reach (S-G-40).
    explore: bool,
    /// The checks the verdict's walk reached, once the verdict settled.
    reached: Option<smallvec::SmallVec<[usize; 4]>>,
}

/// What the record keeps of one check.
#[derive(Default)]
struct Clock {
    cutoff: bool,
    /// When the interval being grounded started.
    since: Option<Instant>,
    /// The time of its finished intervals; `None` before one finishes.
    spent: Option<Duration>,
    /// What it first settled to.
    settled: Option<Settled>,
    /// Whether every model call it read was answered by the cache or another request.
    cache_hit: Option<bool>,
    /// Characters trimmed by the reads that settled the check.
    chars_dropped: usize,
    /// The settled prefix of a split check's chunks.
    chunks: Vec<Settled>,
    /// Whether every chunk of the split is read.
    complete: bool,
}

impl Clock {
    /// Starts an interval at `at`, unless one runs.
    fn start(&mut self, at: Instant) {
        self.since.get_or_insert(at);
    }

    /// Ends the running interval.
    fn stop(&mut self) {
        if let Some(since) = self.since.take() {
            *self.spent.get_or_insert(Duration::ZERO) += since.elapsed();
        }
    }

    /// A model call it read, answered by `answered`.
    fn read(&mut self, answered: Answered) {
        match answered {
            Answered::Uncalled => {}
            Answered::Own => self.cache_hit = Some(false),
            Answered::Shared => self.cache_hit = Some(self.cache_hit.unwrap_or(true)),
        }
    }
}

impl Recording {
    /// The record of `tree`'s checks; `listing` and `explore` as [`Recording`] holds them.
    pub(super) fn new(tree: Arc<DecisionTree>, listing: bool, explore: bool) -> Recording {
        let clocks = (0..tree.shape().checks.len().max(1))
            .map(|_| Clock::default())
            .collect();
        Recording {
            tree,
            clocks,
            active: None,
            listing,
            explore,
            reached: None,
        }
    }

    /// The check of `node`, while it has not settled.
    fn open(&self, node: NodeId) -> Option<usize> {
        if let Some(whole) = self.tree.shape().whole_condition {
            return (node == whole && self.clocks[0].settled.is_none()).then_some(0);
        }
        let at = self
            .tree
            .shape()
            .checks
            .iter()
            .position(|check| check.node == node)?;
        self.clocks[at].settled.is_none().then_some(at)
    }

    /// Clears stop faults recorded on checks the verdict walk did not reach so the
    /// explanation pass can re-evaluate them under its fresh deadline and call allowance
    /// (S-G-40, S-G-43).
    pub(super) fn clear_stopped_unreached(&mut self) {
        if !self.explore {
            return;
        }
        let Some(reached) = &self.reached else {
            return;
        };
        for (at, clock) in self.clocks.iter_mut().enumerate() {
            if !reached.contains(&at) && matches!(clock.settled, Some(Settled::Stopped)) {
                *clock = Clock::default();
            }
        }
    }
}

/// What a check or a chunk settled to.
#[derive(Clone, Copy)]
enum Settled {
    /// Its outcome.
    To(bool),
    /// It failed with a non-stop fault.
    Failed,
    /// It stopped on a scan or rule limit (`rule_timeout`, `model_call_limit`, etc.).
    Stopped,
}

impl Settled {
    fn outcome(self) -> Option<bool> {
        match self {
            Settled::To(outcome) => Some(outcome),
            Settled::Failed | Settled::Stopped => None,
        }
    }
}

/// What `k` settles a check or a chunk to; nothing while it is pending.
fn settled(k: &K) -> Option<Settled> {
    match k {
        K::T => Some(Settled::To(true)),
        K::F => Some(Settled::To(false)),
        K::U(reason) if reason.fault.is_stop() => Some(Settled::Stopped),
        K::U(_) => Some(Settled::Failed),
        K::Pending(_) => None,
    }
}

impl Run<'_> {
    /// `truth` of `id` under a [`Recording`]: a check of the tree read outside every other
    /// check is grounded meanwhile. A read that waits for the check's cost class computes
    /// nothing, so it does not start the check; one cheaper than the class does when it
    /// settles there, as over an empty collection. The evaluation is the same as without
    /// the record.
    pub(super) fn recorded_truth(&mut self, id: NodeId, env: &mut Vec<Value>) -> K {
        let check = match self.decision.as_deref() {
            Some(recording) if recording.active.is_none() && !self.settled_only => {
                recording.open(id)
            }
            _ => None,
        };
        let Some(at) = check else {
            return self.truth_node(id, env);
        };
        if self.recording().tree.shape().whole_condition.is_some() {
            // The report uses the binding's duration for a whole-condition step.
            // Keep its call attribution without a second timer or drop counter.
            self.recording().active = Some(at);
            let k = self.truth_node(id, env);
            let recording = self.recording();
            recording.active = None;
            recording.clocks[at].settled = settled(&k);
            return k;
        }
        let now = Instant::now();
        self.recording().active = Some(at);
        let (k, ledger) = self.measured(|run| run.truth_node(id, env));
        let outcome = settled(&k);
        let computes = outcome.is_some() || self.plan.schedule.levels[id.index()] <= self.pass;
        let recording = self.recording();
        recording.active = None;
        let clock = &mut recording.clocks[at];
        if computes {
            clock.start(now);
        }
        if outcome.is_some() {
            clock.settled = outcome;
            clock.chars_dropped = ledger.chars_dropped;
            // An outstanding chunk call belongs to this same check (S-G-43).
            if clock.complete || clock.chunks.is_empty() {
                clock.stop();
            }
        }
        k
    }

    /// The active decision check when its own quantifier reads a split or window.
    pub(super) fn recorded_chunk_check(&mut self, node: NodeId, count: usize) -> Option<usize> {
        let recording = self.decision.as_deref().filter(|_| !self.settled_only)?;
        let at = recording.active?;
        if recording.tree.shape().checks.get(at)?.node != node
            || chunk_check(self.policy.ir(), node).is_none()
        {
            return None;
        }
        if count == 0 {
            self.recording().clocks[at].complete = true;
        }
        Some(at)
    }

    pub(super) fn recorded_chunks(&mut self, at: usize) -> usize {
        self.recording().clocks[at].chunks.len()
    }

    /// Keeps the settled prefix the verdict actually read, including its deciding chunk.
    pub(super) fn record_chunk(&mut self, at: usize, index: usize, count: usize, value: &K) {
        let clock = &mut self.recording().clocks[at];
        let chunks = &mut clock.chunks;
        if index == chunks.len()
            && let Some(outcome @ (Settled::To(_) | Settled::Failed)) = settled(value)
        {
            chunks.push(outcome);
            clock.complete = chunks.len() == count;
        }
    }

    /// Reads `request`, admitting it when allowed. Under a [`Recording`], a model call the
    /// check reads counts toward its `cache_hit`: a hit unless the binding sent it.
    pub(super) fn effect_read(
        &mut self,
        request: &Request,
        site: Option<NodeId>,
        admit: bool,
    ) -> ScheduledRead {
        let mut answered = Answered::Uncalled;
        let attribution = self.decision.is_some().then_some(&mut answered);
        let mut committed = None;
        let provenance = (!self.settled_only).then_some(&mut committed);
        let read = self.scheduled_effect_read(request, site, admit, attribution, provenance);
        if committed.is_some() && matches!(read, ScheduledRead::Ready(_)) {
            self.note_committed(committed);
        }
        self.read_call(answered);
        read
    }

    /// Attributes replies read directly or through a memo to the enclosing computations.
    pub(super) fn read_call(&mut self, answered: Answered) {
        if let Some(recording) = self.decision.as_deref_mut()
            && let Some(at) = recording.active
        {
            recording.clocks[at].read(answered);
        }
        if answered != Answered::Uncalled {
            for ledger in &mut self.ledgers {
                ledger.answered.merge(answered);
            }
        }
    }

    /// Attributes a settled read to the open check and to each memo entry it computes.
    pub(super) fn record_drops(&mut self, chars: usize) {
        if chars != 0 {
            for ledger in &mut self.ledgers {
                if !self.unsettled || ledger.speculative {
                    ledger.chars_dropped += chars;
                }
            }
        }
    }

    /// Grounds reached split and window checks under the current evidence deadline.
    pub(super) fn ground_chunks(&mut self, matched: bool, work: ChunkWork) -> bool {
        let Some(recording) = self.decision.as_deref() else {
            return true;
        };
        let tree = Arc::clone(&recording.tree);
        let reached = recording.reached.clone().unwrap_or_default();
        let place = matched && self.scan.places_matched_windows();
        let mut ready = true;
        let mut placements = Vec::new();
        for at in reached {
            if let Some(check) = chunk_check(self.policy.ir(), tree.shape().checks[at].node) {
                if check.is_split(self.policy.ir()) != (work == ChunkWork::Split) {
                    continue;
                }
                match self.complete_chunks(at, &check) {
                    Ok(false) => ready = false,
                    Ok(true) if place && !check.is_split(self.policy.ir()) => {
                        match self.window_to_place(at, &check) {
                            Ok(Some(window)) => placements.push(window),
                            Err(fault) if fault.is_pending() => ready = false,
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }
        if ready {
            placements.sort_unstable_by_key(|window| (Arc::as_ptr(&window.cut), window.index));
            placements.dedup_by(|left, right| Arc::ptr_eq(&left.cut, &right.cut));
            for window in placements {
                let result =
                    self.paid(false, |run| run.place_window_cut(&window.cut, window.index));
                ready &= !matches!(result, Err(fault) if fault.is_pending());
            }
        }
        ready
    }

    fn window_to_place(
        &mut self,
        at: usize,
        check: &ChunkCheck,
    ) -> Result<Option<Arc<Window>>, Fault> {
        let windows = self
            .value(check.chunks, &mut Vec::new())
            .and_then(|value| items(&value))?;
        let Some(Value::Window(window)) = windows.first() else {
            return Ok(None);
        };
        if window.cut.pending_placement(window.index).is_none() {
            return Ok(None);
        }
        let known: Vec<_> = self.recording().clocks[at]
            .chunks
            .iter()
            .map(|chunk| chunk.outcome())
            .collect();
        let deciding = self
            .reading(|run| run.path_chunks(check, &known, false))?
            .summary
            .deciding;
        if let Some(Value::Window(window)) = deciding.and_then(|at| windows.get(at))
            && window.cut.pending_placement(window.index).is_some()
        {
            return Ok(Some(Arc::clone(window)));
        }
        Ok(None)
    }

    /// Updates the reached chunk details without changing the recorded answers or walking
    /// the tree with newly read checks.
    pub(super) fn refresh_chunks(&mut self, reads: &mut [CheckRead], work: ChunkWork) {
        let recording = self.recording();
        let (tree, listing) = (Arc::clone(&recording.tree), recording.listing);
        let reached = recording.reached.clone().unwrap_or_default();
        for at in reached {
            if reads[at].needs_chunks == Some(work) {
                let read = &mut reads[at];
                let clock = &mut self.recording().clocks[at];
                clock.stop();
                read.duration_ms = clock.spent.map(|spent| millis(spent.as_secs_f64()));
                read.cache_hit = clock.cache_hit;
                read.cutoff = work == ChunkWork::Split && (clock.cutoff || !clock.complete);
                self.fill(&tree, at, read, listing);
                read.needs_chunks = None;
            }
        }
    }

    /// Starts an off-path split's clock when the explanation first reads one of its sites.
    pub(super) fn start_explored_split(&mut self, ancestors: &[NodeId]) {
        let Some(recording) = self
            .decision
            .as_deref_mut()
            .filter(|recording| recording.explore)
        else {
            return;
        };
        let Some(reached) = &recording.reached else {
            return;
        };
        for (at, check) in recording.tree.shape().checks.iter().enumerate() {
            let clock = &mut recording.clocks[at];
            if clock.since.is_none()
                && !clock.complete
                && !matches!(clock.settled, Some(Settled::Failed | Settled::Stopped))
                && chunk_check(self.policy.ir(), check.node).is_some()
                && ancestors.contains(&check.node)
                && !reached.contains(&at)
            {
                clock.start(Instant::now());
            }
        }
    }

    /// The explanation pass's exploration, once it has read the atoms: each check the steps
    /// name and the walk did not reach is computed and grounded, a split read at every
    /// chunk (S-G-40, S-G-43). True at once without exploration; false while a call it
    /// asked for is pending.
    pub(super) fn explore_checks(&mut self) -> bool {
        let Some(recording) = self
            .decision
            .as_deref()
            .filter(|recording| recording.explore)
        else {
            return true;
        };
        let tree = Arc::clone(&recording.tree);
        let reached = recording.reached.clone().unwrap_or_default();
        let mut ready = true;
        for at in tree.stepped().filter(|at| !reached.contains(at)) {
            if self.recording().clocks[at].settled.is_none() {
                let node = tree.shape().checks[at].node;
                let k = self.paid(false, |run| run.truth(node, &mut Vec::new()));
                if matches!(k, K::Pending(_)) {
                    ready = false;
                    continue;
                }
            }
            if let Some(chunks) = chunk_check(self.policy.ir(), tree.shape().checks[at].node) {
                match self.complete_chunks(at, &chunks) {
                    Ok(complete) => ready &= complete,
                    Err(_) => self.recording().clocks[at].settled = Some(Settled::Failed),
                }
            }
        }
        ready
    }

    /// The verdict's read of each check (S-G-43): whether the scan settled it and its
    /// outcome, and, for the checks the walk reaches, their grounding and details. `None`
    /// without decision paths.
    pub(super) fn read_checks(&mut self, decided: bool, matched: bool) -> Option<Vec<CheckRead>> {
        let recording = self.decision.as_deref()?;
        if recording.tree.shape().whole_condition.is_some() {
            let clock = &recording.clocks[0];
            return Some(vec![CheckRead {
                settled: clock.settled.is_some(),
                outcome: clock.settled.and_then(Settled::outcome),
                cache_hit: clock.cache_hit,
                ..CheckRead::unsettled()
            }]);
        }
        let (tree, listing) = (Arc::clone(&recording.tree), recording.listing);
        let explore = recording.explore;
        let mut reads = self.reads(&tree);
        if !explore && !tree.has_check_details() && reads.iter().all(|read| read.chars_dropped == 0)
        {
            return Some(reads);
        }
        let reached = tree.reached(&reads, decided);
        for &at in &reached {
            let clock = &mut self.recording().clocks[at];
            if clock.settled.is_none() {
                // A nested read can settle a reached check without opening its own clock.
                clock.settled = reads[at].outcome.map(Settled::To);
                clock.chars_dropped = reads[at].chars_dropped;
            }
            let complete = clock.complete;
            // Project each split once, after its last read. A matched host window
            // can still need placement even when every outcome is known.
            if decided
                && reads[at].outcome.is_some()
                && let Some(check) = chunk_check(self.policy.ir(), tree.shape().checks[at].node)
                && (!complete
                    || (matched
                        && self.scan.places_matched_windows()
                        && !check.is_split(self.policy.ir())))
            {
                reads[at].needs_chunks = Some(if check.is_split(self.policy.ir()) {
                    ChunkWork::Split
                } else {
                    ChunkWork::Window
                });
            } else {
                self.fill(&tree, at, &mut reads[at], listing);
            }
        }
        self.recording().reached = Some(reached);
        Some(reads)
    }

    /// After an explored verdict's explanation pass: the read of each check the steps name
    /// and the walk did not reach, every chunk of a split listed; any other check reads as
    /// not settled. `None` without decision paths.
    pub(super) fn explored_checks(&mut self) -> Option<Vec<CheckRead>> {
        let recording = self.decision.as_deref()?;
        let tree = Arc::clone(&recording.tree);
        let reached = recording.reached.clone().unwrap_or_default();
        let mut reads: Vec<CheckRead> = tree
            .shape()
            .checks
            .iter()
            .map(|_| CheckRead::unsettled())
            .collect();
        for at in tree.stepped().filter(|at| !reached.contains(at)) {
            reads[at] = self.read(&tree, at);
            self.fill(&tree, at, &mut reads[at], true);
        }
        Some(reads)
    }

    fn recording(&mut self) -> &mut Recording {
        self.decision
            .as_deref_mut()
            .expect("a recorded binding keeps its recording")
    }

    /// Grounds check `at` while reading its remaining chunks, once it settled with an
    /// outcome. True once no chunk still needs a read.
    fn complete_chunks(&mut self, at: usize, split: &ChunkCheck) -> Result<bool, Arc<Reason>> {
        let recording = self.recording();
        let clock = &mut recording.clocks[at];
        if clock.complete || !matches!(clock.settled, Some(Settled::To(_))) {
            return Ok(true);
        }
        clock.start(Instant::now());
        // Keep the prefix in the record even if an optional predicate unwinds.
        let mut known = clock.chunks.len();
        recording.active = Some(at);
        let ready = self.paid(false, |run| {
            if let Err(fault) = run.check_stop() {
                return Err(run.reason(fault, run.policy.ir().facts(split.chunks).cost));
            }
            let mut env = Vec::new();
            // The check read its chunks, so they settled; a value that fails here is its
            // step's to report ([`Run::path_chunks`]).
            let chunks = match run
                .value(split.chunks, &mut env)
                .and_then(|value| items(&value))
            {
                Ok(chunks) => chunks,
                Err(fault) if evidence_cutoff(&fault) => {
                    return Err(run.reason(fault, run.policy.ir().facts(split.chunks).cost));
                }
                Err(fault) if fault.is_pending() => return Ok(false),
                Err(_) => return Ok(true),
            };
            let peers = chunks.len() > 1 && split.is_split(run.policy.ir());
            run.with_chunk_scope("windows", peers, |run| {
                for (ordinal, chunk) in chunks.iter().enumerate().skip(known) {
                    run.admission_member(ordinal);
                    if ordinal > known && !run.admits_more() {
                        break;
                    }
                    let k = run.item_truth(
                        split.filter,
                        split.body,
                        split.every,
                        ordinal,
                        chunk,
                        &mut env,
                    );
                    // A later peer can hit the call cap while an earlier one
                    // is still pending. Keep waiting for the prefix in that case.
                    if let K::U(reason) = &k
                        && (evidence_cutoff(&reason.fault)
                            || (ordinal == known
                                && split.is_split(run.policy.ir())
                                && reason.fault.failure_type == FailureType::ModelCallLimit))
                    {
                        return Err(Arc::clone(reason));
                    }
                    // A compound predicate can settle even when one operand hit the deadline.
                    if let Err(fault) = run.check_stop()
                        && evidence_cutoff(&fault)
                    {
                        return Err(run.reason(fault, run.policy.ir().facts(split.body).cost));
                    }
                    if ordinal == known
                        && let Some(outcome) = settled(&k)
                    {
                        run.recording().clocks[at].chunks.push(outcome);
                        known += 1;
                    }
                }
                Ok(known == chunks.len())
            })
        });
        let recording = self.recording();
        recording.active = None;
        let clock = &mut recording.clocks[at];
        if !matches!(ready, Ok(false)) {
            clock.cutoff = ready.is_err();
            clock.complete = true;
            clock.stop();
        }
        ready
    }

    /// What the scan has settled each of `tree`'s checks to.
    fn reads(&mut self, tree: &DecisionTree) -> Vec<CheckRead> {
        (0..tree.shape().checks.len())
            .map(|at| self.read(tree, at))
            .collect()
    }

    /// What the scan has settled check `at` to, with its grounding: what it first settled
    /// to when the record grounded it, else its value over only settled values, as for a
    /// check settled inside another one.
    fn read(&mut self, tree: &DecisionTree, at: usize) -> CheckRead {
        let clock = &self.recording().clocks[at];
        let (recorded, duration_ms, cache_hit, mut chars_dropped) = (
            clock.settled,
            clock
                .spent
                .or_else(|| {
                    clock
                        .since
                        .filter(|_| clock.settled.is_some())
                        .map(|start| start.elapsed())
                })
                .map(|spent| millis(spent.as_secs_f64())),
            clock.cache_hit,
            clock.chars_dropped,
        );
        let outcome = recorded.or_else(|| {
            let node = tree.shape().checks[at].node;
            let (value, ledger) =
                self.reading(|run| run.measured(|run| run.truth(node, &mut Vec::new())));
            chars_dropped = ledger.chars_dropped;
            match value {
                k if unsettled(&k) => None,
                k => settled(&k),
            }
        });
        CheckRead {
            settled: outcome.is_some(),
            outcome: outcome.and_then(Settled::outcome),
            duration_ms,
            cache_hit,
            chars_dropped,
            explored: self.recording().explore,
            ..CheckRead::unsettled()
        }
    }

    /// Reads a settled check's details without a new model call.
    fn fill(&mut self, tree: &DecisionTree, at: usize, read: &mut CheckRead, listing: bool) {
        if read.outcome.is_none() {
            return;
        }
        let check = &tree.shape().checks[at];
        let chunks = chunk_check(self.policy.ir(), check.node);
        if chunks.is_none() {
            if read.chars_dropped != 0 && counts_split(self.policy.ir(), check.node) {
                read.chars_dropped = 0;
            }
            if matches!(check.form, Form::Check) {
                return;
            }
        }
        if let Err(fault) = self.reading(|run| run.detail(check, chunks, at, read, listing)) {
            read.error = Some(fault);
        }
    }

    fn detail(
        &mut self,
        check: &Check,
        chunks: Option<ChunkCheck>,
        at: usize,
        read: &mut CheckRead,
        listing: bool,
    ) -> Result<(), Fault> {
        if let Some(chunks) = chunks {
            // The model split summary has no aggregate character-drop field.
            if chunks.is_split(self.policy.ir()) {
                read.chars_dropped = 0;
            }
            let known: Vec<_> = self.recording().clocks[at]
                .chunks
                .iter()
                .map(|chunk| chunk.outcome())
                .collect();
            let read_chunks = self.path_chunks(&chunks, &known, listing)?;
            if let Form::Score { threshold, .. } = &check.form {
                let value = read_chunks.value();
                let bound = if read_chunks.summary.windows == Some(0) {
                    threshold.clone()
                } else {
                    read_chunks.threshold
                };
                read.value = Some((value, bound));
            }
            read.split = Some(Arc::new(read_chunks.summary));
            return Ok(());
        }
        let mut env = Vec::new();
        match &check.form {
            Form::Check => {}
            Form::Score { model, bound, .. } => {
                let value = self.number(*model, &mut env)?;
                let threshold = self.number(*bound, &mut env)?;
                if self.score_notes.is_some() {
                    read.note = Some(
                        self.score_note(*model, &env)
                            .as_deref()
                            .cloned()
                            .unwrap_or_default(),
                    );
                }
                if value.is_some() {
                    read.input = self.model_input_places(*model, &mut env)?;
                }
                read.value = Some((json!(value), json!(threshold)));
            }
            Form::Number { size, .. } => {
                let raw = self.value(*size, &mut env)?;
                let value = if let Some(Int::Small(size)) = raw.as_int() {
                    J::from(*size)
                } else if let Some(size) = raw.as_float() {
                    json!(size)
                } else {
                    return Err(defect("a surface size that is not a number"));
                };
                read.value = Some((value, J::Null));
            }
        }
        Ok(())
    }

    /// `read` over only settled values: it starts no call and keeps nothing (S-B-11).
    pub(super) fn reading<T>(&mut self, read: impl FnOnce(&mut Self) -> T) -> T {
        self.paid(true, read)
    }

    /// `read` at the paid pass, every cost class open; over only settled values when
    /// `settled_only`.
    fn paid<T>(&mut self, settled_only: bool, read: impl FnOnce(&mut Self) -> T) -> T {
        let saved = (self.pass, self.unsettled);
        (self.pass, self.unsettled) = (Level::MAX, false);
        let value = self.with_settled_only(settled_only, read);
        (self.pass, self.unsettled) = saved;
        self.clear_pass_memo();
        value
    }

    /// The number node `id` settled to; `None` for a missing or null value, such as the
    /// score of an input that holds no message.
    fn number(&mut self, id: NodeId, env: &mut Vec<Value>) -> Result<Option<f64>, Fault> {
        let value = self.value(id, env)?;
        if let Some(number) = value.as_float() {
            Ok(number.is_finite().then_some(number))
        } else if let Some(number) = value.as_int() {
            let number = number.to_f64();
            Ok(number.is_finite().then_some(number))
        } else if matches!(value, Value::Null | Value::Missing) {
            Ok(None)
        } else {
            Err(defect("a compared value that is not a number"))
        }
    }
}

fn evidence_cutoff(fault: &Fault) -> bool {
    fault.is_stop()
        && matches!(
            fault.failure_type,
            FailureType::RuleTimeout | FailureType::BudgetExhausted | FailureType::Cancelled
        )
}

/// The fault of a step whose record does not hold what its check compared: a defect of the
/// engine, which the step reports in place of its details.
fn defect(what: &str) -> Fault {
    Fault::error(
        FailureType::Internal,
        format!("The decision path could not read {what}"),
    )
}
