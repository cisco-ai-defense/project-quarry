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

//! The evaluator over the IR. Each node's meaning is
//! written once, in [`Run::value`] for values and [`Run::truth`] for the boolean folds.
//!
//! Boolean order (S-B-9 to S-B-12): `and`, `or`, `not`, quantifiers and `N of` fold over
//! {true, false, unknown} by strong Kleene. Folds read operands in their prepared score order,
//! with prefix-settled operands first. A leaf above the current level reads as pending. Resolved
//! leaves keep their values across level walks in the binding's cache.
//!
//! Memo: one per scan, keyed by node identity, the frame, the values of
//! the node's free bindings and the parameters it reads, holding effect nodes, child verdicts
//! and every closed node above pure cost, valued as messages or text, or with more than one
//! reader; the binding's cache holds the leaves and the parts a quantifier hoists (S-C-10), so
//! each is evaluated once per binding of the variables it reads. A stop is never stored
//! (S-B-25).
//!
//! Frames (S-F-23, S-F-24): a rule with `conversation:` reads its condition, and every child
//! it reads, over that messages value instead of the scanned conversation; `tools` and the
//! sections stay the input's.
//!
//! Match budget (S-B-31 to S-B-36): a budgeted binding's signatures, the members its own
//! condition imports that call no model, run under its [`MatchMeter`], which reserves the input
//! bytes of each matching search, members they read included. A signature
//! starts only while the meter is not exhausted, unless the binding settled it before; and
//! every search and every memo or cache hit checks the binding's deadline and the scan's
//! cancellation (S-B-24).

use ahash::{AHashMap, AHashSet, RandomState};
use smallvec::{SmallVec, smallvec};

use crate::eval::decision::ChunkWork;
use crate::foundation::failure_type::FailureType;
use crate::foundation::fault::FaultReason;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{Hash as _, Hasher as _};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, RwLock};

use super::effects::Answered;
use super::effects::Asked;
use super::effects::Effect;
use super::effects::Effects;
use super::effects::PendingAdmission;
use super::effects::ReadSite;
use super::effects::Request;
use super::effects::ScheduledRead;
use super::effects::ScopeCursor;
use super::meter::Budget;
use super::meter::BudgetReport;
use super::meter::MatchMeter;
use super::outcome::Reason;
use super::outcome::Truth;
use super::plan::Plan;
use super::plan::Proof;
use super::span::Collection;
use crate::engine::call::empty_input_item;
use crate::eval::plan::Price;
use crate::foundation::digests::sha256_hex;
use crate::foundation::fault::Fault;
use crate::foundation::ir::AtLeast;
use crate::foundation::ir::Compare;
use crate::foundation::ir::Cost;
use crate::foundation::ir::Every;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::PatternRead;
use crate::foundation::ir::Surface;
use crate::foundation::ir::Ty;
use crate::foundation::numbers::Int;
use crate::foundation::scheduling::Speculation;
use crate::foundation::scheduling::{Level, Wait};
use crate::load::GroupKind;
use crate::load::Policy;
use crate::load::compiled::Member;
use crate::load::compiled::members_of;
use crate::load::reads::Settle;
use crate::load::reads::SpanGuard;
use crate::pattern::Job;
use crate::pattern::interrupt;
use crate::pattern::literal;
use crate::pattern::redact::excerpt;
use crate::pattern::redact::redact;
use crate::services::conversation::Chat;
use crate::services::conversation::Input;
use crate::services::conversation::Limits;
use crate::services::conversation::Part;
use crate::services::conversation::Role;
use crate::services::flight::Flights;
use crate::services::flight::Joined;
use crate::services::flight::Read;
use crate::services::flight::Starter;
use crate::services::json::Json;
use crate::services::json::JsonString;
use crate::services::stop::StopView;
use crate::services::value::Key;
use crate::services::value::Place;
use crate::services::value::Text;
use crate::services::value::Value;
use crate::services::value::arithmetic;
use crate::services::value::child_place;
use crate::services::value::equal;
use crate::services::value::json_scalars;
use crate::services::value::json_texts;
use crate::services::value::ordered;
use crate::transform::messages::check_message_count;
use crate::transform::messages::item_message;
use crate::transform::messages::origin_of;
use crate::transform::origin::joined;
use indexmap::{Equivalent, IndexSet};

mod checks;
mod chunks;
mod cost;
pub(crate) use cost::reads_past_waiting;
use cost::{FaultOrder, Strict};
mod items;
use items::Item;
use items::Items;
mod derive;
pub(crate) mod direct;
mod explain;
mod finder;
mod order;
mod quantifier;
mod spans;
mod stream;
mod tokens;

pub use explain::Shape;
pub(crate) use explain::join_flags;

#[cfg(test)]
thread_local! {
    static ASSISTANT_VIEW_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The inputs a memoized binding can observe at this node.
#[derive(Clone, Debug, PartialEq, Eq)]
struct MemoKey {
    node: NodeId,
    replacement_reader: usize,
    values: SmallVec<[Key; 1]>,
    fault: Option<CaptureFault>,
    selected_shape: bool,
}

impl MemoKey {
    fn node_only(&self) -> bool {
        self.values.is_empty()
            && self.fault.is_none()
            && self.replacement_reader == 0
            && !self.selected_shape
    }
}

impl std::hash::Hash for MemoKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.node.hash(state);
        self.values.hash(state);
        self.fault.hash(state);
        // Most reads use the ordinary node and its environment. Only add selection
        // state for reads whose result depends on a mask or a reader's link scope.
        if self.replacement_reader != 0 || self.selected_shape {
            self.replacement_reader.hash(state);
            self.selected_shape.hash(state);
        }
    }
}

/// A part's memo key and the frame it is read in.
type FrameKey = (MemoKey, Option<usize>);

/// A comprehension item's test value and, for a map whose test passed, its mapped value.
type Mapped = (Value, Option<Value>);

/// A map can increase the number of messages in its source. A filter can only remove items.
fn mapped_message_limit(node: &crate::foundation::ir::Node, limit: Option<u64>) -> Option<u64> {
    limit.filter(|_| {
        node.op == Op::Map && matches!(node.ty.item(), Some(Ty::Message(_) | Ty::ToolResponse))
    })
}

/// Kept comprehension values and, for a bounded message map, their actual message count.
#[derive(Default)]
struct Gathered {
    values: Vec<Value>,
    messages: usize,
}

impl Gathered {
    /// Keep a passing item, flattening a mapped list of messages (S-C-7, S-C-8).
    fn keep(
        &mut self,
        flat: bool,
        passes: &Value,
        mapped: Option<Value>,
        item: &Value,
        max_messages: Option<u64>,
    ) -> Result<(), Fault> {
        if let Value::Bool(true) = passes {
            let is_message = |value: &Value| matches!(value, Value::Message(_) | Value::Built(_));
            match mapped {
                Some(Value::List(held)) if flat => {
                    self.count(max_messages, || {
                        held.iter().filter(|v| is_message(v)).count()
                    })?;
                    self.values.extend(held.iter().cloned());
                }
                Some(value) => {
                    self.count(max_messages, || usize::from(is_message(&value)))?;
                    self.values.push(value);
                }
                None => self.values.push(item.clone()),
            }
        }
        Ok(())
    }

    fn count(&mut self, limit: Option<u64>, added: impl FnOnce() -> usize) -> Result<(), Fault> {
        if limit.is_some() {
            let count = self.messages.saturating_add(added());
            check_message_count(limit, count)?;
            self.messages = count;
        }
        Ok(())
    }
}

/// A capture candidate's order key (S-C-34): event position, the bind site (in source order,
/// which orders the fields two binds read of one item), the field value's order in what the
/// bind reads, match start and match end.
type Order = (usize, usize, usize, usize, usize);

#[derive(Default)]
struct CandidateWalk {
    found: HashMap<Arc<str>, (Order, Text)>,
    fault: Option<Arc<Reason>>,
}

/// A failed capture operand has its own memo entries, distinct from the no-value case.
/// Fault identity keeps two bindings' diagnostics and application exceptions separate.
#[derive(Clone, Debug)]
struct CaptureFault(Arc<Reason>);

impl PartialEq for CaptureFault {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for CaptureFault {}

impl std::hash::Hash for CaptureFault {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.0).hash(state);
    }
}

fn candidate_stop(fault: &Fault) -> bool {
    fault.is_stop() && fault.stop_kind != Some(crate::foundation::fault::StopKind::Unsettled)
}

/// A step of a match's witness (S-C-32): an item the match rests on.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Step {
    /// The item's event position.
    pub position: usize,
    /// `message`, `tool_call` or `extension`.
    pub kind: &'static str,
    /// The item's path, such as `user_messages[0]`.
    pub path: String,
    /// The text the step's excerpt quotes, rendered only when it is read ([`Step::excerpt`]).
    pub quoted: Option<Arc<str>>,
    /// A message's role (S-G-37).
    pub role: Option<Arc<str>>,
    /// A call's name, or the name of the call a tool response answers.
    pub tool_name: Option<Arc<str>>,
}

impl Step {
    /// The step's excerpt: its text redacted, escaped and cut (S-G-41), rendered on this
    /// read, so a result whose explanation is never read pays no redaction.
    #[must_use]
    pub fn excerpt(&self) -> Option<String> {
        self.quoted.as_deref().map(excerpt)
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct WitnessBaseKey {
    eval: MemoKey,
    frame: Option<usize>,
    timeline_view: Option<usize>,
    flags: u8,
}

/// Work item for iterative fold-read replay: `(read, parent_tool, parent_pos)`.
type ReplayEntry = (FoldChildRead, Option<(usize, usize)>, Option<usize>);
/// Visited key for iterative fold-read replay: `(node, effective_tool, effective_pos)`.
type ReplayVisitKey = (NodeId, Option<(usize, usize)>, Option<usize>);

#[derive(Clone)]
struct WitnessMemoEntry {
    steps: Vec<Step>,
    join_capture: Option<explain::JoinCapture>,
}

/// Scoped witness-pass state: active cited positions with O(1) membership and canonical set
/// IDs, O(1) citation-independent (`memo_any`) and citation-keyed (`memo_cited`) witness
/// memos, and a bottom-up `used_cited` stack for enclosing shared nodes.
#[derive(Default)]
struct WitnessState {
    memo_any: HashMap<WitnessBaseKey, WitnessMemoEntry>,
    memo_cited: HashMap<(WitnessBaseKey, u32), WitnessMemoEntry>,
    deciders: HashMap<WitnessBaseKey, Arc<[usize]>>,
    cited_stack: Vec<usize>,
    cited_counts: HashMap<usize, u32>,
    cited_ids: HashMap<Box<[usize]>, u32>,
    used_cited_stack: Vec<bool>,
}

impl WitnessState {
    fn cited_len(&self) -> usize {
        self.cited_stack.len()
    }

    fn cited_is_empty(&self) -> bool {
        self.cited_stack.is_empty()
    }

    fn contains_cited(&self, pos: usize) -> bool {
        self.cited_counts.contains_key(&pos)
    }

    fn push_cited(&mut self, pos: usize) {
        self.cited_stack.push(pos);
        *self.cited_counts.entry(pos).or_insert(0) += 1;
    }

    fn truncate_cited(&mut self, len: usize) {
        while self.cited_stack.len() > len {
            if let Some(pos) = self.cited_stack.pop()
                && let std::collections::hash_map::Entry::Occupied(mut entry) =
                    self.cited_counts.entry(pos)
            {
                let count = entry.get_mut();
                *count -= 1;
                if *count == 0 {
                    entry.remove();
                }
            }
        }
    }

    /// Canonical ID for `cited ∩ deciders` (`0` when empty). `deciders` must be sorted and
    /// deduplicated.
    fn intersect_cited_id(&mut self, deciders: &[usize]) -> u32 {
        if self.cited_counts.is_empty() || deciders.is_empty() {
            return 0;
        }
        let keys: Vec<usize> = if deciders.len() <= self.cited_counts.len() {
            deciders
                .iter()
                .copied()
                .filter(|pos| self.cited_counts.contains_key(pos))
                .collect()
        } else {
            let mut hit: Vec<usize> = self
                .cited_counts
                .keys()
                .copied()
                .filter(|pos| deciders.binary_search(pos).is_ok())
                .collect();
            hit.sort_unstable();
            hit
        };
        if keys.is_empty() {
            return 0;
        }
        let boxed = keys.into_boxed_slice();
        if let Some(&id) = self.cited_ids.get(&boxed) {
            return id;
        }
        let next = u32::try_from(self.cited_ids.len() + 1).expect("cited set ids fit u32");
        self.cited_ids.insert(boxed, next);
        next
    }

    fn mark_used_cited(&mut self) {
        if let Some(flag) = self.used_cited_stack.last_mut() {
            *flag = true;
        }
    }
}

/// Pass entries share an execution context, and are keyed within it by hold depth.
#[derive(Clone, Copy, PartialEq, Eq)]
struct PassEpoch {
    context: PassContext,
    hold_depth: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[expect(clippy::struct_excessive_bools, reason = "independent evaluator state")]
struct PassContext {
    settled_only: bool,
    chunk_replies: bool,
    pass: Level,
    ceiling: Level,
    unsettled: bool,
    unsettled_wait: Wait,
    spare: bool,
    finder_pending: bool,
    finder_prerequisite: Option<Level>,
    finder_discovery: Option<Level>,
    future_prefix: Option<Wait>,
    temporal_probe: bool,
    kind_limit: Option<Cost>,
    strict_predecessor: Option<Wait>,
    answers_only: bool,
    no_effects: bool,
    budget_cuts: bool,
    seq: u32,
    restart: u32,
    admission_head: Option<crate::services::call::CallKey>,
}

/// A memo read within a pass, including the scope in which it can occupy a window slot.
type PassKey = (MemoKey, u8, usize, u64, Option<([u64; 2], bool)>);

/// Tool journal owner of a descendant boolean read relative to the enclosing memoized fold.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum ToolOwner {
    /// Recorded under the fold's own entry `active_item`: replay writes to the caller's
    /// active tool item.
    Caller,
    /// Recorded inside a nested tool quantifier opened by the fold: replay never leaks into
    /// an enclosing outer tool journal.
    Inner(Option<(usize, usize)>),
}

/// Capture position owner of a descendant boolean read relative to the enclosing memoized fold.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum CapturePos {
    /// Recorded at the fold's own binder depth: replay attributes to the caller's binder.
    Caller,
    /// Recorded inside a nested quantifier opened by the fold: replay keeps the inner binder's
    /// event position.
    Inner(Option<usize>),
}

/// Direct child read recorded during a fold evaluation when trace or capture journaling is
/// active, so subsequent memo hits replay descendant boolean reads without re-walking shared
/// DAGs (including through memoized folds that returned unknown).
#[derive(Clone)]
struct FoldChildRead {
    id: NodeId,
    held: Option<bool>,
    tool_owner: ToolOwner,
    capture_pos: CapturePos,
    child_key: Option<PassKey>,
    fold_eval: Option<(NodeId, usize)>,
}

struct FoldReadFrame {
    entry_env_len: usize,
    entry_tool_item: Option<(usize, usize)>,
    reads: Vec<FoldChildRead>,
}

#[derive(Eq, Hash, PartialEq)]
struct AdmissionScopeKey<Path> {
    parent: Option<ScopeCursor>,
    frame: Option<usize>,
    kind: &'static str,
    path: Path,
}

impl Equivalent<AdmissionScopeKey<SmallVec<[u32; 4]>>> for AdmissionScopeKey<&[u32]> {
    fn equivalent(&self, other: &AdmissionScopeKey<SmallVec<[u32; 4]>>) -> bool {
        self.parent == other.parent
            && self.frame == other.frame
            && self.kind == other.kind
            && self.path == other.path.as_ref()
    }
}

#[derive(Clone)]
struct SettledFold {
    entry: (K, Cost),
    ledger: Ledger,
    latest: u32,
    reads: Option<Arc<[FoldChildRead]>>,
    occupied: Option<Arc<[u32]>>,
}

#[derive(Clone)]
struct PassValue {
    value: Result<Value, Fault>,
    rank: Cost,
    latest: u32,
    asked: bool,
    pending: Option<Arc<[PendingAdmission]>>,
}

#[derive(Clone)]
struct PassTruth {
    entry: (K, Cost),
    latest: u32,
    reads: Option<Arc<[FoldChildRead]>>,
    asked: bool,
    occupied: Option<Arc<[u32]>>,
    pending: Option<Arc<[PendingAdmission]>>,
}

#[derive(Default)]
struct PassMemo {
    context: Option<PassContext>,
    values: AHashMap<PassKey, PassValue>,
    truths: AHashMap<PassKey, PassTruth>,
    previous_values: AHashMap<PassKey, PassValue>,
    previous_truths: AHashMap<PassKey, PassTruth>,
    restart: u32,
    generation: u64,
}

impl PassMemo {
    fn has_current(&self) -> bool {
        !self.values.is_empty() || !self.truths.is_empty()
    }

    fn clear(&mut self) {
        self.context = None;
        self.values.clear();
        self.truths.clear();
        self.previous_values.clear();
        self.previous_truths.clear();
        self.restart += 1;
        self.generation += 1;
    }

    fn restart(&mut self) {
        self.context = None;
        self.previous_values.clear();
        self.previous_truths.clear();
        std::mem::swap(&mut self.values, &mut self.previous_values);
        std::mem::swap(&mut self.truths, &mut self.previous_truths);
        self.restart += 1;
        self.generation += 1;
    }

    fn ensure_epoch(&mut self, epoch: PassEpoch) {
        if self.context != Some(epoch.context) {
            self.values.clear();
            self.truths.clear();
            self.context = Some(epoch.context);
            self.generation += 1;
        }
    }
}

fn dedup_steps(steps: &mut Vec<Step>) {
    if steps.len() <= 1 {
        return;
    }
    let mut seen = HashSet::with_capacity(steps.len());
    steps.retain(|step| seen.insert((step.position, step.kind, step.path.clone())));
}

/// One rule binding's result.
#[derive(Clone, Debug)]
pub struct RuleResult {
    /// The root value (S-B-8).
    pub verdict: Truth,
    /// The witness of a match, by position.
    pub witness: Vec<Step>,
    /// The captured value of a match with a capture (S-C-32), redacted as evidence is
    /// (S-G-41, S-D-37).
    pub captured: Option<Arc<str>>,
    /// The match budget's report, when the binding has a budget (S-B-35).
    pub budget: Option<Box<BudgetReport>>,
    /// A matched rule's `collect:` collection (S-G-33).
    pub output: Option<Collection>,
    /// Whether the condition held but the `collect:` collection was empty, so the rule did
    /// not match: an explained result's reason `empty_collection` (S-G-33).
    pub empty_collection: bool,
    /// What the explanation pass found, once it ran (S-G-36 to S-G-40).
    pub evidence: Option<Box<crate::eval::evidence::Evidence>>,
    /// With decision paths, what the scan settled each check of the rule's tree to (S-G-43).
    pub decision: Option<Box<crate::eval::decision::DecisionReads>>,
    /// With traces, each atom at each candidate as the verdict settled it (S-G-74).
    pub trace: Option<Box<crate::eval::evidence::Trace>>,
    /// A composed rule's, or a caller's, members found true, in member order (S-F-26,
    /// S-G-34); `None` for any other rule and for a rule with no verdict.
    pub children: Option<Vec<Member>>,
}

#[derive(Debug, Default)]
struct AllocationPeak {
    live: AtomicUsize,
    peak: AtomicUsize,
}

impl AllocationPeak {
    fn replace(&self, old: usize, new: usize) {
        if new > old {
            let change = new - old;
            let live = self.live.fetch_add(change, Relaxed) + change;
            self.peak.fetch_max(live, Relaxed);
        } else if old > new {
            self.live.fetch_sub(old - new, Relaxed);
        }
    }
}

#[derive(Debug, Default)]
struct Visits {
    nodes: AtomicU64,
    items: AtomicU64,
    rebuilds: AtomicU64,
}

#[derive(Debug, Default)]
struct ScanMetrics {
    visits: Visits,
    index_bytes: AllocationPeak,
    memo_bytes: AllocationPeak,
}

struct BindingMetrics {
    scan: Arc<ScanMetrics>,
    visits: Visits,
    memo_bytes: usize,
}

impl BindingMetrics {
    fn new(scan: &Arc<ScanMetrics>) -> Self {
        Self {
            scan: Arc::clone(scan),
            visits: Visits::default(),
            memo_bytes: 0,
        }
    }
}

impl Drop for BindingMetrics {
    fn drop(&mut self) {
        let totals = &self.scan.visits;
        totals
            .nodes
            .fetch_add(*self.visits.nodes.get_mut(), Relaxed);
        totals
            .items
            .fetch_add(*self.visits.items.get_mut(), Relaxed);
        totals
            .rebuilds
            .fetch_add(*self.visits.rebuilds.get_mut(), Relaxed);
        self.scan.memo_bytes.replace(self.memo_bytes, 0);
    }
}

/// What one scan shares among its rule bindings, which may run on several threads at once:
/// the input view, the memo, the frames and the pattern jobs.
#[expect(
    clippy::struct_excessive_bools,
    reason = "cache retention, evidence and telemetry are independent options"
)]
pub struct ScanState<'a> {
    pub(crate) policy: &'a Policy,
    pub(crate) plan: &'a Plan,
    pub(crate) input: &'a Input,
    pub(crate) limits: &'a Limits,
    metrics: Arc<ScanMetrics>,
    /// The memo's settled entries, in shards by key hash, so bindings on several threads
    /// rarely meet on one lock: one memo for the rules that call no PII finder, one for
    /// those that call one ([`ScanState::memo_shard`]).
    memo: [OnceLock<Box<[MemoShard]>>; 2],
    /// The memo entries being computed, in the same two memos: a binding that asks for an
    /// entry another binding is computing waits for it.
    computing: [OnceLock<MemoFlights>; 2],
    /// The `conversation:` frames met so far, each held once; a frame is named by its index.
    frames: Mutex<Frames>,
    /// The message each section item a rule call reads gives, built once per scan, so every
    /// frame over it holds the same message and the call's memo finds it (S-F-25).
    item_messages: Mutex<ItemMessages>,
    /// The pattern bank's job of each text a string test has read, shared by every test of
    /// the scan (Pattern banks), by the text's address: the input view shares one copy of
    /// each text, and the entry holds the text so the address is not reused.
    jobs: RwLock<HashMap<usize, TextJob>>,
    /// Whether the scan's pattern results outlive it in the process (S-H-18); true unless
    /// set by [`ScanState::keeping_results`].
    pub(crate) keeps_results: bool,
    /// Whether this scan will report measurements of trimmed inputs.
    pub(crate) trim_evidence: bool,
    /// Whether the scan exposes detailed witness evidence.
    pub(crate) witness_details: bool,
    /// Whether faults retain the failing member's declaration for telemetry.
    pub(crate) trace_rule_failures: bool,
    /// Whether a matched decision's windows can be positioned after its verdict.
    eager_windowings: Option<&'a HashSet<Arc<str>>>,
    /// The Tier 1 store this scan reads and writes.
    pub(crate) tier1: Arc<crate::services::cache::Tier1>,
    /// The transforms of texts this scan has run, shared by its bindings while they run, so
    /// a text two bindings transform at once is transformed once.
    transforms: OnceLock<Arc<crate::transform::ScanResults>>,
    shared: Option<crate::services::shared::Tier>,
    message_projections: Mutex<derive::Projections>,
    next_replacement_reader: AtomicUsize,
    /// Spare token encodings and cut results pinned for the lifetime of this scan (S-H-17),
    /// dropped when the scan returns.
    token_pins: OnceLock<Arc<crate::tokens::cache::ScanPins>>,
    /// The renderings its windows and spans read, each made once (S-E-9, S-E-55).
    renderings: OnceLock<tokens::Renderings>,
    /// The chunks its splits cut and the parts its trims fitted, by their messages (S-E-24).
    fitted: Mutex<tokens::Fitted>,
    /// Certified widths shared by the selected aliases of this scan.
    host_count_widths: HashMap<Arc<str>, usize>,
    rejected_byte_bounds: OnceLock<Mutex<BTreeSet<String>>>,
}

#[derive(Clone)]
struct Memoized {
    value: Result<Value, Fault>,
    chars_dropped: usize,
}

/// The message each section item gives, by section and index: `None` for an item with no
/// content text.
type ItemMessages = HashMap<(Arc<str>, usize), Option<Value>>;

/// The frames of one scan, each held once and found by its messages.
#[derive(Default)]
struct Frames {
    held: Vec<Arc<Frame>>,
    index: HashMap<Key, usize>,
}

struct Frame {
    messages: Arc<[Value]>,
    calls: OnceLock<Arc<[Value]>>,
    response_candidates: OnceLock<Arc<[Value]>>,
}

impl<'a> ScanState<'a> {
    /// A scan of `input` against `policy`, using the default process Tier 1 store.
    #[must_use]
    pub fn new(
        policy: &'a Policy,
        plan: &'a Plan,
        input: &'a Input,
        limits: &'a Limits,
    ) -> ScanState<'a> {
        ScanState::with_tier1(policy, plan, input, limits, crate::services::cache::tier1())
    }

    /// A scan of `input` against `policy`, reading and writing `tier1`.
    #[must_use]
    pub fn with_tier1(
        policy: &'a Policy,
        plan: &'a Plan,
        input: &'a Input,
        limits: &'a Limits,
        tier1: Arc<crate::services::cache::Tier1>,
    ) -> ScanState<'a> {
        Self::with_cache(policy, plan, input, limits, tier1, None)
    }

    pub(crate) fn with_cache(
        policy: &'a Policy,
        plan: &'a Plan,
        input: &'a Input,
        limits: &'a Limits,
        tier1: Arc<crate::services::cache::Tier1>,
        shared: Option<crate::services::shared::Tier>,
    ) -> ScanState<'a> {
        ScanState {
            policy,
            plan,
            input,
            limits,
            metrics: Arc::default(),
            memo: [const { OnceLock::new() }; 2],
            computing: [const { OnceLock::new() }; 2],
            frames: Mutex::default(),
            item_messages: Mutex::default(),
            jobs: RwLock::new(HashMap::new()),
            keeps_results: true,
            trim_evidence: false,
            witness_details: false,
            trace_rule_failures: false,
            eager_windowings: None,
            transforms: OnceLock::new(),
            shared,
            message_projections: Mutex::default(),
            next_replacement_reader: AtomicUsize::new(1),
            token_pins: OnceLock::new(),
            tier1,
            renderings: OnceLock::new(),
            fitted: Mutex::default(),
            host_count_widths: HashMap::new(),
            rejected_byte_bounds: OnceLock::new(),
        }
    }

    pub(crate) fn defer_window_positions(&mut self, eager: &'a HashSet<Arc<str>>) {
        self.eager_windowings = Some(eager);
    }

    pub(crate) fn places_matched_windows(&self) -> bool {
        self.eager_windowings.is_some()
    }

    fn defers_windowing(&self, windowing: Option<&str>) -> bool {
        self.eager_windowings
            .is_some_and(|eager| windowing.is_some_and(|windowing| !eager.contains(windowing)))
    }

    pub(crate) fn reject_byte_bound(&self, alias: &str) {
        self.rejected_byte_bounds
            .get_or_init(Mutex::default)
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(alias.to_owned());
    }

    pub(crate) fn release_renderings(&self) {
        if let Some(renderings) = self.renderings.get() {
            renderings.release();
        }
    }

    pub(crate) fn window_placement_failures(&self) -> BTreeMap<&'static str, usize> {
        self.renderings
            .get()
            .map_or_else(BTreeMap::new, tokens::Renderings::placement_failures)
    }

    fn renderings(&self) -> &tokens::Renderings {
        self.renderings.get_or_init(tokens::Renderings::default)
    }

    fn transforms(&self) -> &Arc<crate::transform::ScanResults> {
        self.transforms.get_or_init(|| {
            Arc::new(crate::transform::ScanResults::with_shared(
                Arc::clone(&self.tier1),
                self.shared.clone(),
            ))
        })
    }

    fn token_pins(&self) -> &Arc<crate::tokens::cache::ScanPins> {
        self.token_pins.get_or_init(|| {
            Arc::new(crate::tokens::cache::ScanPins::with_shared(
                Arc::clone(&self.tier1),
                self.shared.clone(),
            ))
        })
    }

    pub(crate) fn take_advisories(&self) -> Vec<String> {
        let Some(rejected) = self.rejected_byte_bounds.get() else {
            return Vec::new();
        };
        let aliases = std::mem::take(&mut *rejected.lock().unwrap_or_else(PoisonError::into_inner));
        aliases
            .into_iter()
            .filter(|alias| {
                self.policy
                    .tokens()
                    .get(alias)
                    .is_some_and(|tokens| tokens.first_rejected_byte_bound())
            })
            .map(|alias| {
                format!(
                    "Inference model {} sets tokens.counts_within_bytes, but its tokenizer counted a probe over its UTF-8 bytes, so its texts are counted",
                    crate::foundation::quoting::quoted(&alias),
                )
            })
            .collect()
    }

    pub(crate) fn share_host_widths(&mut self, rules: &[usize]) {
        if self
            .policy
            .tokens()
            .values()
            .all(|tokens| tokens.host_width.is_none())
        {
            return;
        }
        let mut widths = HashMap::<Arc<str>, usize>::new();
        let mut revisions = HashMap::<Arc<str>, HashSet<Arc<str>>>::new();
        let mut pending = rules.to_vec();
        let mut reached = HashSet::new();
        while let Some(rule) = pending.pop() {
            if !reached.insert(rule) {
                continue;
            }
            for group in &self.policy.declarations()[rule].groups {
                match &group.kind {
                    GroupKind::Rule(member)
                    | GroupKind::Value(member)
                    | GroupKind::Call(member) => {
                        pending.push(*member);
                    }
                    GroupKind::Pack(members) => pending.extend(members),
                    GroupKind::Undefined => {}
                }
            }
            for alias in &self.policy.lowered()[rule].models {
                let Some(tokens) = self.policy.tokens().get(alias) else {
                    continue;
                };
                let Some(tokenizer) = &tokens.host_tokenizer else {
                    continue;
                };
                if let Some(revision) = &tokens.host_tokenizer_revision {
                    revisions
                        .entry(Arc::clone(tokenizer))
                        .or_default()
                        .insert(Arc::clone(revision));
                }
                if let Some(width) = tokens.host_width {
                    widths
                        .entry(Arc::clone(tokenizer))
                        .and_modify(|known| *known = (*known).min(width))
                        .or_insert(width);
                }
            }
        }
        widths.retain(|tokenizer, _| {
            revisions
                .get(tokenizer)
                .is_none_or(|versions| versions.len() == 1)
        });
        self.host_count_widths = widths;
    }

    pub(crate) fn statistics(&self) -> (u64, u64, u64, usize, usize) {
        (
            self.metrics.visits.nodes.load(Relaxed),
            self.metrics.visits.items.load(Relaxed),
            self.metrics.visits.rebuilds.load(Relaxed),
            self.metrics.index_bytes.peak.load(Relaxed),
            self.metrics.memo_bytes.peak.load(Relaxed),
        )
    }

    /// The chunks the scan's splits cut and the parts its trims fitted.
    fn fitted(&self) -> std::sync::MutexGuard<'_, tokens::Fitted> {
        self.fitted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The first `invalid_input` fault of `rule`'s explicit root reads, which fail the rule
    /// before its condition runs (S-A-40).
    pub(crate) fn explicit_reads_with(
        &self,
        rule: usize,
        params: &BTreeMap<String, Value>,
    ) -> Option<Fault> {
        let reads = &self.policy.rule_reads()[rule].explicit;
        if reads.is_empty() && self.policy.lowered()[rule].conversation.is_none() {
            return None;
        }
        let mut run = Run::new(self, params, None, &NoEffects, StopView::default());
        if let Err(fault) = run.enter_frame(rule) {
            return (fault.failure_type == FailureType::InvalidInput).then_some(fault);
        }
        let own = run.frame;
        let mut exclusions = HashMap::new();
        let mut env = Vec::new();
        for read in reads {
            run.frame = own;
            // A child's own frame that cannot be read fails the child where it is read, not
            // the rule before its condition runs.
            if read.frame != rule && run.enter_frame(read.frame).is_err() {
                continue;
            }
            if let Some(exclusion) = read.exclusion {
                let cover = exclusions
                    .entry((run.frame, exclusion.guard))
                    .or_insert_with(|| run.dropping(exclusion.guard, &mut env));
                if let Some(cover) = cover
                    && run
                        .covered_call(exclusion.owner, &mut env, cover)
                        .unwrap_or(false)
                {
                    continue;
                }
            }
            if let Err(fault) = run.value(read.field, &mut env)
                && fault.failure_type == FailureType::InvalidInput
            {
                return Some(fault);
            }
        }
        None
    }

    /// Whether the static environment settles every flow of `rule` that orders items, or
    /// only every clocked one when `clocked`: the static alternatives of each give its value
    /// whatever the order of its events ([`crate::load::reads::Settle`]).
    #[must_use]
    pub fn orders_settled(&self, rule: usize, clocked: bool) -> bool {
        let params = BTreeMap::new();
        let mut run = Run::new(self, &params, None, &NoEffects, StopView::default());
        let mut holds = |id: &NodeId, want: bool| {
            let k = run.truth(*id, &mut Vec::new());
            matches!((k, want), (K::T, true) | (K::F, false))
        };
        self.policy.rule_reads()[rule]
            .orderings
            .iter()
            .filter(|ordering| !clocked || ordering.clocked)
            .all(|ordering| match &ordering.settle {
                None => false,
                Some(Settle::AllFalse(ids)) => ids.iter().all(|id| holds(id, false)),
                Some(Settle::AnyTrue(ids)) => ids.iter().any(|id| holds(id, true)),
            })
    }

    /// The index of `frame`, held once per scan.
    fn frame_index(&self, frame: Arc<[Value]>) -> usize {
        let mut frames = self.frames.lock().unwrap_or_else(PoisonError::into_inner);
        let Frames { held, index } = &mut *frames;
        *index
            .entry(Key(Value::List(Arc::clone(&frame))))
            .or_insert_with(|| {
                held.push(Arc::new(Frame {
                    messages: frame,
                    calls: OnceLock::new(),
                    response_candidates: OnceLock::new(),
                }));
                held.len() - 1
            })
    }

    /// The message `make` builds for item `index` of `section`, built once per scan: the
    /// first message built is the one every later read gets.
    fn item_message(
        &self,
        section: &Arc<str>,
        index: usize,
        make: impl FnOnce() -> Result<Option<Value>, Fault>,
    ) -> Result<Option<Value>, Fault> {
        let key = (Arc::clone(section), index);
        let held = |messages: &Mutex<ItemMessages>| {
            messages
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&key)
                .cloned()
        };
        if let Some(message) = held(&self.item_messages) {
            return Ok(message);
        }
        let message = make()?;
        Ok(self
            .item_messages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(key)
            .or_insert(message)
            .clone())
    }

    /// This scan with `keeps_results` (S-H-18): when false, its pattern results are read from
    /// the process's kept jobs but not added to them.
    #[must_use]
    pub fn keeping_results(mut self, keeps_results: bool) -> ScanState<'a> {
        self.keeps_results = keeps_results;
        self
    }

    /// The binding's fault-precedence contract selects the settled memo and flight shard.
    fn memo_shard(
        &self,
        fault_order: FaultOrder,
        key: &MemoKey,
    ) -> MutexGuard<'_, HashMap<MemoKey, Arc<Memoized>>> {
        let mut hasher = std::hash::DefaultHasher::new();
        key.hash(&mut hasher);
        let shard = usize::try_from(hasher.finish() % MEMO_SHARDS as u64).expect("a shard index");
        let shards = self.memo[fault_order as usize].get_or_init(|| {
            (0..MEMO_SHARDS)
                .map(|_| Mutex::new(HashMap::new()))
                .collect()
        });
        shards[shard].lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The settled memo entry of `key`.
    fn memo_get(&self, fault_order: FaultOrder, key: &MemoKey) -> Option<Memoized> {
        self.memo_shard(fault_order, key)
            .get(key)
            .map(|memoized| (**memoized).clone())
    }

    /// Stores a settled memo entry.
    fn memo_put(
        &self,
        fault_order: FaultOrder,
        key: MemoKey,
        value: Result<Value, Fault>,
        chars_dropped: usize,
    ) {
        self.memo_shard(fault_order, &key).insert(
            key,
            Arc::new(Memoized {
                value,
                chars_dropped,
            }),
        );
    }

    /// The right to compute `key`, or the value another binding computed while this one
    /// waited (`Err(Some(..))`), or `Err(None)` when the binding's deadline passed or the scan
    /// was cancelled first: the caller then computes the entry without storing it, and its
    /// first primitive reads the stop.
    fn memo_start(
        &self,
        fault_order: FaultOrder,
        key: &MemoKey,
        watch: &StopView,
    ) -> Result<MemoStart, Option<Memoized>> {
        loop {
            match self.computing[fault_order as usize]
                .get_or_init(Flights::new)
                .join(key)
            {
                Joined::Start(starter, reader) => {
                    if let Some(found) = self.memo_get(fault_order, key) {
                        starter.abandon();
                        return Err(Some(found));
                    }
                    return Ok(MemoStart {
                        fault_order,
                        starter,
                        _reader: reader,
                    });
                }
                Joined::Wait(waiter) => {
                    match waiter.wait_until(watch.deadline(), || watch.stopped().is_some()) {
                        Read::Done(memoized) => {
                            return Err(Some((*memoized).clone()));
                        }
                        Read::Abandoned => {}
                        Read::TimedOut => return Err(None),
                    }
                }
                Joined::Busy(busy) => busy.wait(),
            }
        }
    }

    /// Frame `index`'s messages.
    pub(crate) fn frame(&self, index: usize) -> Arc<[Value]> {
        Arc::clone(
            &self
                .frames
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .held[index]
                .messages,
        )
    }

    fn shared_frame(&self, index: usize) -> Arc<Frame> {
        Arc::clone(
            &self
                .frames
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .held[index],
        )
    }
}

/// One shard of the memo's settled entries.
type MemoShard = Mutex<HashMap<MemoKey, Arc<Memoized>>>;
type MemoFlights = Arc<Flights<MemoKey, Arc<Memoized>>>;

/// A text's pattern job, with the text that keeps its address.
type TextJob = (Arc<str>, Arc<Job>);

/// The memo's shard count.
const MEMO_SHARDS: usize = 16;

/// A memo entry this binding computes.
struct MemoStart {
    /// Which of the scan's two memos holds it ([`ScanState::memo_shard`]).
    fault_order: FaultOrder,
    starter: Starter<MemoKey, Arc<Memoized>>,
    _reader: crate::services::flight::Waiter<Arc<Memoized>>,
}

impl MemoStart {
    /// Stores the entry and hands it to the bindings waiting for it.
    fn complete(self, scan: &ScanState<'_>, key: MemoKey, memoized: Memoized) {
        let memoized = Arc::new(memoized);
        scan.memo_shard(self.fault_order, &key)
            .insert(key, Arc::clone(&memoized));
        self.starter.complete(memoized);
    }
}

/// The effects of a read that asks for none: explicit root reads are field reads.
struct NoEffects;

impl Effects for NoEffects {
    fn ask(&self, _: &Request, _: &Input) -> Asked {
        Asked::Ready(Err(Fault::unsupported(
            "A model call in an explicit root read",
            "read the value inside a rule",
        )))
    }
}

/// One rule binding's evaluation, run in rounds: each round evaluates the rule as far as the
/// effects' answers allow, and a round that meets a pending call ends without a result. The
/// binding's cache, ledgers and flow state carry over, so no leaf runs twice.
pub struct Evaluation<'a> {
    run: Run<'a>,
    rule: usize,
    /// The cost class the next round starts at: the classes before it have settled.
    reached: Level,
    #[cfg(test)]
    visited_levels: Vec<Level>,
    /// For the explanation pass, the rule's atoms and tree, whose checks name each atom's
    /// node (S-G-37).
    shape: Option<(Arc<Shape>, Arc<crate::eval::decision::DecisionTree>)>,
    /// The verdict's conversation frame and timeline view, restored after an evidence fault.
    evidence_scope: Option<(Option<usize>, Option<usize>)>,
    /// Whether each verdict's trace is read from the record (S-G-74).
    traces: bool,
}

struct VerdictRead {
    verdict: Truth,
    output: Option<Collection>,
    empty_collection: bool,
}

impl<'a> Evaluation<'a> {
    /// The evaluation of declaration `rule` with `params` and, for a budgeted binding, the
    /// budget of its signatures (S-B-34), asking `effects`, stopped by `watch`.
    #[must_use]
    pub fn new(
        scan: &'a ScanState<'a>,
        rule: usize,
        params: &'a BTreeMap<String, Value>,
        budget: Option<Budget>,
        effects: &'a dyn Effects,
        watch: StopView,
    ) -> Evaluation<'a> {
        let mut run = Run::new(scan, params, budget, effects, watch);
        run.fault_order = FaultOrder::for_rule(scan.policy, rule);
        run.declaration = Some(rule);
        run.admission_level = scan.plan.rule_levels[rule].admission.unwrap_or(Level::MAX);
        run.finder_discovery = scan.plan.rule_levels[rule].discovery;
        let root = scan.policy.lowered()[rule].condition;
        run.latest = scan.plan.reads_member[root.index()].then_some(0);
        Evaluation {
            run,
            rule,
            reached: Level::Pure,
            #[cfg(test)]
            visited_levels: Vec::new(),
            shape: None,
            evidence_scope: None,
            traces: false,
        }
    }

    /// Polls the synchronous scan's caller while an inline round waits for a builder.
    pub(crate) fn set_builder_interrupt(&mut self, check: Option<&'a (dyn Fn() -> bool + Sync)>) {
        self.run.builder_interrupt = check;
    }

    /// Set the evidence deadline. Only the first phase starts a fresh call allowance.
    /// Subsequent split completion shares it under the earlier cutoff (S-G-40, S-G-43).
    pub fn explore(&mut self, deadline: Option<(std::time::Instant, Fault)>) -> bool {
        self.run.watch.deadline = deadline;
        if self.evidence_scope.is_some() {
            return false;
        }
        self.evidence_scope = Some((self.run.frame, self.run.timeline_view));
        self.run.order.clear_stops();
        if let Some(decision) = self.run.decision.as_deref_mut() {
            decision.clear_stopped_unreached();
        }
        true
    }

    /// Records the checks of `tree` and reads each verdict at them (S-G-43): `listing` lists
    /// every chunk of a split's step, `explore` grounds the checks the walk did not reach in
    /// the explanation pass.
    pub fn decide_by(
        &mut self,
        tree: Arc<crate::eval::decision::DecisionTree>,
        listing: bool,
        explore: bool,
    ) {
        self.run.decision = Some(Box::new(checks::Recording::new(tree, listing, explore)));
    }

    /// Retain score metadata for requested evidence, indexed like settled model values.
    pub fn record_score_reasons(&mut self) {
        self.run.score_notes = Some(HashMap::new());
    }

    /// Explains the verdict over `shape`'s atoms, each named by its check in `tree` (S-G-37).
    pub fn explain_by(
        &mut self,
        shape: Arc<Shape>,
        tree: Arc<crate::eval::decision::DecisionTree>,
    ) {
        self.run.record_explanation(&shape);
        self.shape = Some((shape, tree));
    }

    /// Reads each verdict's trace from the record over `shape`'s atoms (S-G-74).
    pub fn trace_by(&mut self, shape: Arc<Shape>, tree: Arc<crate::eval::decision::DecisionTree>) {
        self.run.record_trace(&shape);
        if self.shape.is_none() {
            self.shape = Some((shape, tree));
        }
        self.traces = true;
    }

    /// What the scan has settled each check of the rule's tree to, without a new call; `None`
    /// without decision paths.
    pub fn read_checks(&mut self) -> Option<Vec<crate::eval::decision::CheckRead>> {
        self.run.read_checks(false, false)
    }

    /// After an explored verdict's explanation pass, the read of each check its walk did not
    /// reach (S-G-40, S-G-43); `None` without decision paths.
    pub fn explored_checks(&mut self) -> Option<Vec<crate::eval::decision::CheckRead>> {
        self.run.clear_pass_memo();
        self.run.occupied_reads.clear();
        self.run.explored_checks()
    }

    /// One explanation round of grounding the chunk checks the verdict reached.
    pub(crate) fn ground_chunks(&mut self, matched: bool, work: ChunkWork) -> bool {
        let _searches = search_scope(&self.run.watch);
        self.run.clear_pass_memo();
        self.run.occupied_reads.clear();
        // Split completion drives its own rounds. Rebuild the finder barrier
        // from this round's reads. Windows share the current explanation round.
        if work == ChunkWork::Split {
            self.run.finder_pending = false;
            if let Some(discovery) = self.run.plan.rule_levels[self.rule].discovery {
                // An unread chunk can expose a finder before a cheaper paid
                // sibling. Walk only the remaining predicates, never the root.
                self.reached = Level::Pure;
                self.run.finder_discovery = Some(discovery);
                return matches!(
                    self.walk_levels(|run| {
                        Some(if run.ground_chunks(matched, work) {
                            K::T
                        } else {
                            K::Pending(Wait::future(run.pass))
                        })
                    }),
                    Some(K::T)
                );
            }
        }
        self.run.ground_chunks(matched, work)
    }

    /// Records the details that the explanation pass read for reached chunk checks.
    pub(crate) fn refresh_chunks(
        &mut self,
        reads: &mut [crate::eval::decision::CheckRead],
        work: ChunkWork,
    ) {
        let _searches = search_scope(&self.run.watch);
        self.run.clear_pass_memo();
        self.run.refresh_chunks(reads, work);
    }

    /// One round of the explanation pass over the binding's verdict `result` (S-G-37 to
    /// S-G-40): its atoms' evidence, or `None` while a call the pass asked for is pending.
    /// When exploring, the pass also computes every check of the rule's tree (S-G-43). The
    /// verdict is not read again and does not change.
    ///
    /// # Panics
    ///
    /// When the binding was not given its atoms ([`Evaluation::explain_by`]).
    pub fn explain(&mut self, result: &RuleResult) -> Option<crate::eval::evidence::Evidence> {
        // The pass's searches observe its deadline and the scan's cancellation (S-H-33).
        let _searches = search_scope(&self.run.watch);
        self.run.clear_pass_memo();
        self.run.occupied_reads.clear();
        let matched = matches!(result.verdict, Truth::True);
        let witness: Vec<usize> = result.witness.iter().map(|step| step.position).collect();
        let (shape, tree) = self
            .shape
            .clone()
            .expect("an explained binding has its atoms");
        self.run
            .explain(matched, &witness, &shape, &tree.shape().checks, None)
    }

    pub(crate) fn explain_verdict(
        &mut self,
        result: &RuleResult,
    ) -> crate::eval::evidence::Evidence {
        let _searches = search_scope(&self.run.watch);
        self.run.clear_pass_memo();
        let matched = matches!(result.verdict, Truth::True);
        let (shape, _) = self
            .shape
            .clone()
            .expect("an explained binding has its atoms");
        let root = self.run.policy.lowered()[self.rule].condition;
        self.run.explain_verdict(root, matched, &shape)
    }

    /// Finish a deferred path projection even if an optional atom or chunk panicked.
    pub(crate) fn recover_chunks(
        &mut self,
        reads: &mut [crate::eval::decision::CheckRead],
        fault: &Fault,
    ) {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (self.run.frame, self.run.timeline_view) = self.evidence_scope.expect("saved scope");
            self.run.declaration = Some(self.rule);
            self.run.reset_projection();
            for work in [ChunkWork::Window, ChunkWork::Split] {
                self.refresh_chunks(reads, work);
            }
        }))
        .is_err()
        {
            for read in reads.iter_mut().filter(|read| read.needs_chunks.is_some()) {
                read.needs_chunks = None;
                read.error = Some(fault.clone());
            }
        }
    }

    /// Projects settled evidence after the optional pass faulted (S-G-40).
    pub(crate) fn unexplained(
        &mut self,
        result: &RuleResult,
        fault: &Fault,
    ) -> crate::eval::evidence::Evidence {
        let matched = matches!(result.verdict, Truth::True);
        let witness: Vec<_> = result.witness.iter().map(|step| step.position).collect();
        let (shape, tree) = self
            .shape
            .as_ref()
            .expect("an explained binding has its atoms");
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (self.run.frame, self.run.timeline_view) = self
                .evidence_scope
                .expect("the evidence pass saved its scope");
            self.run.declaration = Some(self.rule);
            self.run.explain(
                matched,
                &witness,
                shape,
                &tree.shape().checks,
                Some(&fault.message),
            )
        }))
        .ok()
        .flatten()
        .unwrap_or_else(|| {
            (self.run.frame, self.run.timeline_view) = self.evidence_scope.expect("saved scope");
            self.run.declaration = Some(self.rule);
            shape.unexplained(&mut self.run, &tree.shape().checks, &fault.message)
        })
    }

    /// Runs one round: the rule's result, or `None` when a call it reads is pending.
    ///
    /// # Panics
    ///
    /// When a defect leaves a leaf unresolved after the last cost class while no call is
    /// pending.
    pub fn round(&mut self) -> Option<RuleResult> {
        let scope = self.run.begin_conversation_read(self.rule);
        let result = self.round_in_frame();
        self.run.end_replacement_read(scope);
        result
    }

    fn round_in_frame(&mut self) -> Option<RuleResult> {
        let _searches = search_scope(&self.run.watch);
        self.run.clear_pass_memo();
        self.run.occupied_reads.clear();
        self.run.unsettled = false;
        self.run.finder_pending = false;
        let root = self.run.policy.lowered()[self.rule].condition;
        let read = self.settle_verdict(root)?;
        self.run.effects.finish_finder_reads();
        self.run.finder_discovery = None;
        // The evidence driver keeps this result across chunk rounds. Resuming
        // completion must never restart the condition, collection or finder walk.
        Some(self.finish_verdict(root, read))
    }

    /// Settles the condition and its collection before any decision-path completion.
    fn settle_verdict(&mut self, root: NodeId) -> Option<VerdictRead> {
        let policy = self.run.policy;
        let rule = self.rule;
        let mut env = Vec::new();
        let mut collection = None;
        let verdict = self.condition(&mut env, &mut collection)?;
        let run = &mut self.run;
        let mut output = None;
        let mut empty_collection = false;
        let verdict = match verdict {
            K::T => {
                if run.witness.is_empty() && run.captured.is_none() {
                    if run.reports_witness_details() {
                        run.join_element = self.shape.as_ref().map_or_else(
                            || explain::join_element_with_plan(policy.ir(), run.plan, root),
                            |(shape, _)| shape.join_element,
                        );
                    }
                    run.witness = run.witness_of(root, &mut env);
                    run.captured = run.join_capture.take().and_then(explain::JoinCapture::text);
                }
                // A rule with `collect:` matches when its collection holds an item (S-G-32,
                // S-G-33). The verdict walk already read the collection (S-B-10).
                match policy.lowered()[rule].collect {
                    None => Truth::True,
                    Some(collect) => match collection.unwrap_or_else(|| run.collect(rule, collect))
                    {
                        Err(fault) if fault.is_pending() => return None,
                        Ok(collection) if collection.items.is_empty() => {
                            empty_collection = true;
                            Truth::False
                        }
                        Ok(collection) => {
                            output = Some(collection);
                            Truth::True
                        }
                        Err(fault) => {
                            Truth::Unknown(run.reason(fault, policy.ir().facts(collect).cost))
                        }
                    },
                }
            }
            K::F => Truth::False,
            K::U(reason) => Truth::Unknown(reason),
            K::Pending(_) if run.unsettled || crate::services::shared_reads::binding_waits() => {
                return None;
            }
            K::Pending(_) => unreachable!("the last pass resolves every leaf"),
        };
        Some(VerdictRead {
            verdict,
            output,
            empty_collection,
        })
    }

    fn finish_verdict(&mut self, root: NodeId, read: VerdictRead) -> RuleResult {
        let run = &mut self.run;
        let VerdictRead {
            verdict,
            output,
            empty_collection,
        } = read;
        // The members the condition accepted, whatever `collect:` made of the verdict (S-F-26).
        let children = match &verdict {
            Truth::True | Truth::False => run.children(self.rule, root, &mut Vec::new()),
            Truth::Unknown(_) => None,
        };
        if !matches!(verdict, Truth::True) {
            run.witness.clear();
            run.captured = None;
            run.decided = None;
        }
        let mut witness = std::mem::take(&mut run.witness);
        // One step per item, in timeline order: the first the witness gave, so an item two
        // tests read quotes the field the first of them reads (S-G-41). An input section's
        // item may share a position with a message when no timeline orders them.
        witness.sort_by(|a, b| (a.position, a.kind, &a.path).cmp(&(b.position, b.kind, &b.path)));
        witness.dedup_by(|a, b| (a.position, a.kind, &a.path) == (b.position, b.kind, &b.path));
        let cut = u32::try_from(run.cut.len()).expect("a group fits u32 members");
        let result = RuleResult {
            verdict,
            witness,
            captured: run.captured.take().map(|text| Arc::from(redact(&text))),
            budget: run.meter.as_ref().map(|meter| Box::new(meter.report(cut))),
            output,
            empty_collection,
            children,
            evidence: None,
            decision: None,
            trace: None,
        };
        self.with_reads(result)
    }

    /// A settled round's result with the checks its verdict read and, with traces, its trace.
    fn with_reads(&mut self, mut result: RuleResult) -> RuleResult {
        let decided = !matches!(&result.verdict, Truth::Unknown(_));
        result.decision = self
            .run
            .read_checks(decided, matches!(result.verdict, Truth::True))
            .map(|checks| {
                Box::new(crate::eval::decision::DecisionReads {
                    checks,
                    explored: None,
                })
            });
        if self.traces
            && let Some((shape, _)) = self.shape.clone()
        {
            let matched = matches!(result.verdict, Truth::True);
            result.trace = Some(Box::new(self.run.trace(&shape, matched)));
        }
        result
    }
}

/// Work a settled reply made reachable before the current walk may send again.
#[derive(Clone, Copy, Default)]
struct Reopen {
    min: Option<Level>,
    finder: bool,
}

impl Reopen {
    fn level(self, finder_floor: Option<Level>) -> Option<Level> {
        if self.finder
            && let Some(floor) = finder_floor
        {
            Some(self.min.map_or(floor, |min| min.min(floor)))
        } else {
            self.min
        }
    }
}

/// A value kept for one binding: the binding cache's entry. It is stored only once settled,
/// never while it waits for a call, so it is read under every ceiling (S-B-10, S-B-12).
///
/// The cache of a long conversation is probed at every item of every round. Faults are
/// boxed to keep entries small.
struct Kept {
    value: Result<Value, Box<Fault>>,
    ledger: Ledger,
    /// The dearest own class among the reads that computed it: a fault a computation that
    /// reads it creates ranks at least there (S-B-6).
    rank: Cost,
    /// The order in which the binding settled its entries (S-F-26).
    seq: u32,
}

struct CachedRead {
    value: Result<Value, Fault>,
    rank: Cost,
    ledger: Ledger,
}

/// A boolean position during evaluation: [`Truth`] with one more state, pending, for a
/// position that waits for a call of the class it carries: one not answered this round, or
/// one of a class the pass has not reached.
#[derive(Clone, Debug)]
enum K {
    T,
    F,
    U(Arc<Reason>),
    Pending(Wait),
}

impl From<bool> for K {
    fn from(holds: bool) -> K {
        if holds { K::T } else { K::F }
    }
}

/// What one computation in progress has done.
#[derive(Clone, Copy, Default)]
struct Ledger {
    /// Whether the computation asked for a call: its value is then kept for the binding, not
    /// in the shared memo, so every binding asks for its own calls and counts them toward its
    /// cap (S-B-18).
    asked: bool,
    /// Whether the binding sent any of the calls this computation read.
    answered: Answered,
    /// Characters trimmed by the calls this computation actually read.
    chars_dropped: usize,
    /// Latest committed admission this computation read, for later cached reads.
    committed: Option<u32>,
    /// This computation began past a waiting leaf, so its own memo needs its drop counts
    /// even though a check waiting at that leaf does not read them yet.
    speculative: bool,
}

fn record_tool_eval_slot(
    journal: &mut explain::ToolJournal,
    fold: usize,
    tool: usize,
    fold_id: NodeId,
    position: usize,
) {
    let positions = journal.folds[fold]
        .tools
        .entry(tool)
        .or_default()
        .fold_evals
        .entry(fold_id)
        .or_default();
    if !positions.contains(&position) {
        positions.push(position);
    }
}

#[derive(Clone, Copy)]
struct SplitPeers {
    outer_wait: Option<Wait>,
}

struct OperandOrder<'a> {
    prepared: &'a [usize],
    overlay: SmallVec<[usize; 8]>,
    settled: usize,
}

impl OperandOrder<'_> {
    fn positions(&self) -> &[usize] {
        if self.overlay.is_empty() {
            self.prepared
        } else {
            &self.overlay
        }
    }
}

/// Compact a fold's reads in first-use order. Replaying a reservation or releasing
/// a slot twice has no effect, but keeping every path through a shared DAG can
/// double both the memo and the next replay at each level.
fn distinct_reads<T: Copy + Eq + std::hash::Hash>(reads: &mut [T]) -> usize {
    let Some((&first, rest)) = reads.split_first() else {
        return 0;
    };
    if rest.iter().all(|&read| read == first) {
        return 1;
    }
    let mut seen = AHashSet::from_iter([first]);
    let mut end = 1;
    for at in 1..reads.len() {
        let read = reads[at];
        if seen.insert(read) {
            reads[end] = read;
            end += 1;
        }
    }
    end
}

/// One rule binding's evaluation.
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent flags of the round and the rule, each read on its own"
)]
struct Run<'a> {
    policy: &'a Policy,
    replacement_sources: &'a [bool],
    plan: &'a Plan,
    input: &'a Input,
    limits: &'a Limits,
    scan: &'a ScanState<'a>,
    metrics: BindingMetrics,
    params: &'a BTreeMap<String, Value>,
    effects: &'a dyn Effects,
    /// The binding's deadline and the scan's cancellation, observed at every primitive.
    watch: StopView,
    builder_interrupt: Option<&'a (dyn Fn() -> bool + Sync)>,
    /// Whether a paid leaf earlier in canonical order is unsettled this round (S-B-12): later
    /// leaves of the paid class are then read only to find the calls the dispatch window
    /// admits (S-B-15), and no fold decides by them.
    unsettled: bool,
    /// The item being entered is a peer in a reached multi-chunk split.
    split_peers: Option<SplitPeers>,
    spare: bool,
    /// The first unsettled read and its level, used by prefix and window checks (S-B-12).
    unsettled_wait: Wait,
    /// Whether a finder call of the rule is unsettled this round: no paid call is then asked,
    /// so a paid call waits for every cheaper finder call whose answer could make it
    /// irrelevant (S-B-10).
    finder_pending: bool,
    finder_prerequisite: Option<Level>,
    finder_discovery: Option<Level>,
    finder_deferred: Option<Level>,
    admission_level: Level,
    future_prefix: Option<Wait>,
    temporal_probe: bool,
    kind_limit: Option<Cost>,
    strict_predecessor: Option<Wait>,
    fault_order: FaultOrder,
    /// Boolean parts consumed within the binding's settled prefix, keyed by context.
    prefix_settled: AHashSet<MemoKey>,
    /// Settled parts whose memo key contains only the node identity, one bit per node.
    prefix_nodes: SmallVec<[u64; 4]>,
    /// The accepted positions of deciding folds, for composed children and evidence.
    fold_paths: Option<HashMap<FrameKey, Box<[usize]>>>,
    /// While a rule that calls a PII finder walks its condition: whether an answer that can
    /// open work cheaper than its call settled during the walk ([`Plan::opens`]). No call is
    /// asked after it, and the walk starts again from the cheapest class ([`Run::walk`]).
    /// `None` outside the condition's walks.
    fresh: Option<Reopen>,
    /// How many calls the evaluation has asked its effects for.
    asks: usize,
    /// The cost class this pass runs up to.
    pass: Level,
    /// The dearest class whose work may run now. A strict read can lower the current
    /// walk's ceiling to look for a cheaper fault (S-B-6, S-B-10).
    ceiling: Level,
    /// The dearest own class among the reads of the computation in progress (S-B-6).
    rank: Cost,
    /// How many entries the binding cache has settled ([`Kept::seq`]).
    seq: u32,
    /// The latest [`Kept::seq`] read while determining a composed member's order.
    latest: Option<u32>,
    /// Fold occurrences on the current walk. Only effect reads publish these cursors.
    admission_scopes: SmallVec<[ScopeCursor; 4]>,
    admission_scope_ids: IndexSet<AdmissionScopeKey<SmallVec<[u32; 4]>>, RandomState>,
    /// Scopes whose effect reads may have reserved a place, indexed by scope ID minus one.
    admission_effectful: Vec<bool>,
    incremental_prefix: HashMap<u32, quantifier::FoldPrefix>,
    retaining_speculation: bool,
    /// Continuation of the enclosing Boolean prefixes while deciding siblings wait.
    speculation: Option<Speculation>,
    spare_walks: usize,
    /// The model node that requested the current token reads.
    token_site: Option<NodeId>,
    /// The source path of the position being evaluated (S-B-10).
    path: SmallVec<[u32; 8]>,
    /// The frame the surfaces read (S-F-23): `None` for the scanned conversation.
    frame: Option<usize>,
    /// The message view whose event order a nested mixed flow inherits.
    timeline_view: Option<usize>,
    /// Inside a capture's existential: the candidate, or `None` for the no-value case.
    #[expect(
        clippy::option_option,
        reason = "outside a capture, its no-value case, or a candidate are three states"
    )]
    capture: Option<Option<Text>>,
    /// The source fault under the capture's error operand.
    capture_fault: Option<CaptureFault>,
    /// The `env` slot holding the active `Op::Exists` capture binder, if any.
    capture_slot: Option<usize>,
    /// Resolved leaves and hoisted values, by node and the values they read.
    cache: AHashMap<MemoKey, Kept>,
    /// The guard for a source's local edit spine, scoped to that source read.
    message_selection: Option<derive::MessageSelection>,
    /// Reached edits and their byte allowance for each replacement reader.
    replacement_reads: Option<Box<derive::ReplacementReads>>,
    /// The long texts `messages.extract()` has read, by address, each held with the
    /// code-point index of its second read on ([`spans::CharIndex`]).
    extract_reads: HashMap<usize, spans::ExtractRead>,
    /// The texts of the conversation's calls `messages.extract()` has read, by call and
    /// field, so each span of a call is one lookup, as Quarry's `_leaf_texts` is.
    call_leaves: HashMap<usize, spans::CallLeaves>,
    /// Notes are stored only for a requested projection and only for scores with metadata.
    score_notes: Option<HashMap<MemoKey, Arc<crate::services::effect::VerdictNote>>>,
    /// Retained trim projections awaiting a host builder or tokenizer, across rounds.
    pending_trims: tokens::PendingTrims,
    /// Resolved hoisted and shared boolean parts (S-C-10), by node and the values they read,
    /// each as [`Run::memo_entry`] keeps it, with call ownership, settlement sequence, and
    /// optional direct child reads for trace/capture journaling.
    settled: AHashMap<MemoKey, SettledFold>,
    /// Sent requests reached by saved memos. Each keeps the committed
    /// admission it read, rather than its position on the current traversal.
    occupied_reads: SmallVec<[u32; 4]>,
    /// Scratch for the pass memo stack. Each finished computation leaves its reads for
    /// its parent, or releases the scratch when there is no parent collecting reads.
    pending_reads: Vec<PendingAdmission>,
    recording_pending: bool,
    pending_admission_holds: u64,
    /// The items of a comprehension that settled, by the comprehension, the values it reads
    /// and the frame: each item's test, its mapped value and the dearest own class of the
    /// reads that gave them, so a later read of the comprehension, in a later walk or round,
    /// reads none of them again.
    items: AHashMap<FrameKey, Items<Mapped>>,
    /// The items of a quantifier that settled, by the quantifier, the values it reads and the
    /// frame, each as [`Run::memo_entry`] keeps it ([`Run::item_fold`]).
    folded: AHashMap<FrameKey, Items<K>>,
    /// The binding's ledger first, then one per memoized computation in progress.
    ledgers: SmallVec<[Ledger; 4]>,
    /// Each child's ledger while the child is unresolved, kept across passes, so a call any
    /// pass asked keeps the child's verdict out of the shared memo (S-B-18).
    child_ledgers: HashMap<MemoKey, Ledger>,
    /// The closed lists of spans several readers read one span at a time, by node and the
    /// values they read: the spans read so far and the rest (`stream::Shared`).
    shared: HashMap<MemoKey, stream::Shared>,
    /// The declaration being evaluated, whose strings a size-limit fault names as written.
    declaration: Option<usize>,
    /// The match budget's meter of a budgeted binding (S-B-34).
    meter: Option<MatchMeter>,
    /// Whether a signature of the budgeted group is being evaluated.
    in_budget: bool,
    /// How many members are being read: 0 while the binding's own condition is read, whose
    /// imported members are its signatures (S-B-34).
    member_depth: u32,
    /// The members the budgeted group settled, which keep their values once the budget is
    /// spent (S-B-33: positions before it keep their values).
    budget_settled: HashSet<MemoKey>,
    /// The group members the budget cut (S-B-33).
    cut: BTreeSet<usize>,
    captured: Option<Arc<str>>,
    join_capture: Option<explain::JoinCapture>,
    join_element: Option<NodeId>,
    /// The capture binding a match rests on: the candidate, or `None` for the no-value case,
    /// under which the explanation reads the atoms over the captured value (S-G-38).
    #[expect(
        clippy::option_option,
        reason = "no deciding binding, its no-value case, or a candidate are three states"
    )]
    decided: Option<Option<Text>>,
    /// Positions observed under capture bindings, including prefilter rejections.
    capture_reads: Option<Box<explain::CaptureReads>>,
    tool_trace: Option<Box<explain::ToolJournal>>,
    witness: Vec<Step>,
    /// Index reads that a trace can place. Their values are kept in the existing value memo.
    traced_indexes: HashSet<NodeId>,
    /// For a trace, the conversation facts and positions used by the selected witness, by frame.
    fact_support: Option<HashSet<(Option<usize>, NodeId, usize)>>,
    /// The checks used by the selected verdict, when model evidence is requested.
    proof_sites: Option<HashSet<NodeId>>,
    /// While a witness is read: only settled values are read, so reading the witness runs
    /// no effect, times nothing and stores nothing (S-B-11); an unsettled part reads as the
    /// stop `unsettled`, which is never stored.
    settled_only: bool,
    /// Single scoped pass-local memo for shared nodes evaluated within one `(settled_only,
    /// chunk_replies, pass, ceiling, unsettled, no_effects, budget_cuts, seq)` epoch.
    pass_memo: PassMemo,
    /// Stack of direct boolean child reads for enclosing memoized folds while trace or
    /// capture journaling is active.
    fold_read_frames: Vec<FoldReadFrame>,
    /// Chunk evidence may project scoring replies the verdict did not consume.
    chunk_replies: bool,
    /// While replaying a child rule whose verdict came from the scan's shared memo: effects
    /// are disabled so local leaves and flows settle without sending any call (S-B-11, S-B-17).
    no_effects: bool,
    /// Imported child keys whose verdicts this binding read from the scan's shared memo rather
    /// than evaluating locally; replayed on demand when building a witness (S-B-17).
    memo_children: HashSet<MemoKey>,
    /// Scoped witness-pass state (active citations + O(1) witness memos), swapped out cleanly
    /// on nested `witness_of` or `replay_memo_child` calls.
    witness_state: WitnessState,
    /// Whether the current `witness` pass is recording side effects (false while ranking
    /// fold operands).
    witness_recording: bool,
    /// Event order: the flows' outcomes and values (S-C-14 to S-C-31).
    order: order::Order,
    /// For the explanation pass: each atom position it read, and whether the verdict pass had
    /// settled it when the pass first read it (S-G-38's `explored`).
    explained: HashMap<MemoKey, bool>,
    /// Each alias's tokenizer reading the calls this binding made, when its counts and
    /// encodings are calls (S-E-38), kept across the binding's rounds.
    tokenizers: HashMap<String, tokens::BindingTokenizer>,
    /// For the explanation pass: the nodes the verdict's event-order series read at their
    /// events, taken when the pass first starts (S-G-38's `explored`).
    verdict_series: Option<Arc<HashSet<NodeId>>>,
    #[cfg(test)]
    recovery_panic: Option<explain::RecoveryPanic>,
    /// With decision paths, the record of the rule's checks (S-G-43).
    decision: Option<Box<checks::Recording>>,
}

impl<'a> Run<'a> {
    fn new(
        scan: &'a ScanState<'a>,
        params: &'a BTreeMap<String, Value>,
        budget: Option<Budget>,
        effects: &'a dyn Effects,
        watch: StopView,
    ) -> Run<'a> {
        Run {
            policy: scan.policy,
            replacement_sources: scan.policy.replacement_sources(),
            plan: scan.plan,
            input: scan.input,
            limits: scan.limits,
            scan,
            metrics: BindingMetrics::new(&scan.metrics),
            params,
            effects,
            watch,
            builder_interrupt: None,
            unsettled: false,
            split_peers: None,
            spare: false,
            unsettled_wait: Wait::held(Level::MAX),
            finder_pending: false,
            finder_prerequisite: None,
            finder_discovery: None,
            finder_deferred: None,
            admission_level: Level::MAX,
            future_prefix: None,
            temporal_probe: false,
            kind_limit: None,
            strict_predecessor: None,
            fault_order: FaultOrder::ByPosition,
            asks: 0,
            pass: Level::Pure,
            ceiling: Level::MAX,
            rank: Cost::Pure,
            seq: 0,
            latest: None,
            admission_scopes: SmallVec::new(),
            admission_scope_ids: IndexSet::default(),
            admission_effectful: Vec::new(),
            incremental_prefix: HashMap::new(),
            retaining_speculation: false,
            speculation: None,
            spare_walks: 0,
            token_site: None,
            path: SmallVec::new(),
            frame: None,
            timeline_view: None,
            capture: None,
            capture_fault: None,
            capture_slot: None,
            cache: AHashMap::new(),
            message_selection: None,
            replacement_reads: None,
            extract_reads: HashMap::new(),
            call_leaves: HashMap::new(),
            pending_trims: HashMap::new(),
            settled: AHashMap::new(),
            occupied_reads: SmallVec::new(),
            pending_reads: Vec::new(),
            recording_pending: false,
            pending_admission_holds: 0,
            items: AHashMap::new(),
            folded: AHashMap::new(),
            fresh: None,
            prefix_settled: AHashSet::new(),
            prefix_nodes: SmallVec::new(),
            fold_paths: None,
            ledgers: smallvec![Ledger::default()],
            child_ledgers: HashMap::new(),
            shared: HashMap::new(),
            declaration: None,
            meter: budget.map(MatchMeter::new),
            in_budget: false,
            member_depth: 0,
            budget_settled: HashSet::new(),
            cut: BTreeSet::new(),
            captured: None,
            join_capture: None,
            join_element: None,
            decided: None,
            capture_reads: None,
            tool_trace: None,
            witness: Vec::new(),
            traced_indexes: HashSet::new(),
            fact_support: None,
            proof_sites: None,
            settled_only: false,
            pass_memo: PassMemo::default(),
            fold_read_frames: Vec::new(),
            chunk_replies: false,
            no_effects: false,
            memo_children: HashSet::new(),
            witness_state: WitnessState::default(),
            witness_recording: true,
            order: order::Order::default(),
            explained: HashMap::new(),
            tokenizers: HashMap::new(),
            verdict_series: None,
            #[cfg(test)]
            recovery_panic: None,
            decision: None,
            score_notes: None,
        }
    }
}

impl<'a> Run<'a> {
    /// The stop a part reads while a witness is read and the part has not settled.
    fn unsettled() -> Fault {
        thread_local! {
            static UNSETTLED: Fault = Fault::stop(crate::foundation::fault::StopKind::Unsettled, "not evaluated");
        }
        UNSETTLED.with(Fault::clone)
    }

    fn pass_epoch(&self) -> PassEpoch {
        PassEpoch {
            context: PassContext {
                settled_only: self.settled_only,
                chunk_replies: self.chunk_replies,
                pass: self.pass,
                ceiling: self.ceiling,
                unsettled: self.unsettled,
                unsettled_wait: self.unsettled_wait,
                spare: self.spare,
                finder_pending: self.finder_pending,
                finder_prerequisite: self.finder_prerequisite,
                finder_discovery: self.finder_discovery,
                future_prefix: self.future_prefix,
                temporal_probe: self.temporal_probe,
                kind_limit: self.kind_limit,
                strict_predecessor: self.strict_predecessor,
                answers_only: self.answers_only(),
                no_effects: self.no_effects,
                budget_cuts: self.budget_cuts(),
                seq: self.seq,
                restart: self.pass_memo.restart,
                admission_head: if self.unsettled {
                    self.effects.admission_head()
                } else {
                    None
                },
            },
            hold_depth: self.admission_scopes.len(),
        }
    }

    fn pass_scope(&self) -> u8 {
        u8::from(self.in_budget) | (u8::from(self.member_depth == 0) << 1)
    }

    fn pass_key(&self, key: MemoKey) -> PassKey {
        let prefix = self.speculation.filter(|_| self.plan.estimates_speculation);
        (
            key,
            self.pass_scope(),
            self.admission_scopes.len(),
            self.pass_memo.generation,
            prefix.map(Speculation::key),
        )
    }

    fn cacheable_pass_value(&self, value: &Result<Value, Fault>, entry_epoch: PassEpoch) -> bool {
        match value {
            Err(fault) if fault.is_pending() => entry_epoch == self.pass_epoch(),
            Err(fault) => fault.is_stop(),
            Ok(_) => false,
        }
    }

    /// Runs `read` in an isolated witness traversal state, preserving any outer witness
    /// traversal if re-entered (for example through `replay_memo_child` hitting a capture).
    pub(super) fn with_fresh_witness<T>(&mut self, read: impl FnOnce(&mut Self) -> T) -> T {
        let saved_state = std::mem::take(&mut self.witness_state);
        let saved_recording = self.witness_recording;
        self.witness_recording = true;
        let out = read(self);
        self.witness_recording = saved_recording;
        self.witness_state = saved_state;
        out
    }

    fn account_pass_memo(&mut self) {
        let memo = &self.pass_memo;
        let bytes = (memo.values.capacity() + memo.previous_values.capacity())
            * std::mem::size_of::<(PassKey, PassValue)>()
            + (memo.truths.capacity() + memo.previous_truths.capacity())
                * std::mem::size_of::<(PassKey, PassTruth)>();
        self.metrics
            .scan
            .memo_bytes
            .replace(self.metrics.memo_bytes, bytes);
        self.metrics.memo_bytes = bytes;
    }

    pub(super) fn clear_pass_memo(&mut self) {
        self.pass_memo.clear();
    }

    /// Runs `read` with `self.settled_only = settled_only`, clearing the pass-local memo at
    /// every transition into or out of settled-only mode.
    pub(super) fn with_settled_only<T>(
        &mut self,
        settled_only: bool,
        read: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let outer = self.settled_only;
        if outer != settled_only {
            self.settled_only = settled_only;
            self.pass_memo.clear();
        }
        let value = read(self);
        if outer != settled_only {
            self.settled_only = outer;
            self.pass_memo.clear();
        }
        value
    }

    fn tracking_fold_reads(&self) -> bool {
        self.tool_trace.is_some() || self.capture_reads.is_some()
    }

    fn is_memoized_fold(&self, id: NodeId) -> bool {
        self.plan.memo_fold[id.index()]
    }

    /// Replays descendant boolean reads recorded when a shared fold first settled so tool
    /// journaling and capture-read tracking see every evaluated descendant on a memo hit,
    /// preserving each descendant's recorded tool journal owner and capture binder position.
    fn replay_fold_reads(
        &mut self,
        root: NodeId,
        held: Option<bool>,
        root_reads: Option<&[FoldChildRead]>,
        env: &[Value],
    ) {
        let caller_tool = self
            .tool_trace
            .as_ref()
            .and_then(|journal| journal.active_item);
        let needs_tool = caller_tool.is_some_and(|(fold, tool)| {
            !self
                .tool_trace
                .as_ref()
                .and_then(|journal| journal.folds[fold].tools.get(&tool))
                .is_some_and(|read| {
                    if held.is_some() {
                        read.reads.contains_key(&root)
                    } else {
                        read.replayed_unknown.contains(&root)
                    }
                })
        });
        let needs_capture = !self.settled_only
            && self.capture_reads.is_some()
            && self.capture.as_ref().is_some_and(Option::is_some);
        if !needs_tool && !needs_capture {
            return;
        }
        let Some(root_reads) = root_reads else {
            return;
        };
        let caller_pos = env.last().and_then(|item| self.step_position(item));
        let mut stack: Vec<ReplayEntry> = root_reads
            .iter()
            .cloned()
            .map(|read| (read, caller_tool, caller_pos))
            .collect();
        let mut visited: HashSet<ReplayVisitKey> = HashSet::from([(root, caller_tool, caller_pos)]);
        if needs_tool
            && let Some(journal) = &mut self.tool_trace
            && let Some((fold, tool)) = caller_tool
        {
            let read = journal.folds[fold].tools.entry(tool).or_default();
            if let Some(held) = held {
                read.reads.insert(root, held);
            } else {
                read.replayed_unknown.insert(root);
            }
        }
        while let Some((child, parent_tool, parent_pos)) = stack.pop() {
            let effective_tool = match child.tool_owner {
                ToolOwner::Caller => parent_tool,
                ToolOwner::Inner(owner) => owner,
            };
            let effective_pos = match child.capture_pos {
                CapturePos::Caller => parent_pos,
                CapturePos::Inner(pos) => pos,
            };
            if needs_tool
                && let Some((fold_id, position)) = child.fold_eval
                && let Some((fold, tool)) = effective_tool
                && let Some(journal) = &mut self.tool_trace
            {
                record_tool_eval_slot(journal, fold, tool, fold_id, position);
            }
            if !visited.insert((child.id, effective_tool, effective_pos)) {
                continue;
            }
            if !self.replay_fold_child(
                &child,
                effective_tool,
                effective_pos,
                needs_tool,
                needs_capture,
            ) {
                continue;
            }
            if let Some(child_key) = child.child_key
                && let Some(nested) = self.nested_fold_reads(&child_key)
            {
                stack.extend(
                    nested
                        .iter()
                        .cloned()
                        .map(|read| (read, effective_tool, effective_pos)),
                );
            }
        }
    }

    fn replay_fold_child(
        &mut self,
        child: &FoldChildRead,
        effective_tool: Option<(usize, usize)>,
        effective_pos: Option<usize>,
        needs_tool: bool,
        needs_capture: bool,
    ) -> bool {
        if let Some(child_held) = child.held {
            if needs_tool
                && let Some((fold, tool)) = effective_tool
                && let Some(journal) = &mut self.tool_trace
            {
                let reads = &mut journal.folds[fold].tools.entry(tool).or_default().reads;
                reads.entry(child.id).or_insert(child_held);
            }
            if needs_capture && let Some(position) = effective_pos {
                self.record_capture_read_at(child.id, position, child_held);
            }
            true
        } else if needs_tool
            && let Some((fold, tool)) = effective_tool
            && let Some(journal) = &mut self.tool_trace
        {
            let newly_replayed = journal.folds[fold]
                .tools
                .entry(tool)
                .or_default()
                .replayed_unknown
                .insert(child.id);
            newly_replayed || needs_capture
        } else {
            true
        }
    }

    fn nested_fold_reads(&self, child_key: &PassKey) -> Option<Arc<[FoldChildRead]>> {
        self.settled
            .get(&child_key.0)
            .and_then(|entry| entry.reads.as_ref())
            .or_else(|| {
                self.pass_memo
                    .truths
                    .get(child_key)
                    .or_else(|| self.pass_memo.previous_truths.get(child_key))
                    .and_then(|entry| entry.reads.as_ref())
            })
            .cloned()
    }

    /// The key of `id` under `env`: the values of its free bindings, the frame when it reads
    /// a surface, the parameters it reads, and the capture candidate when it reads one.
    fn key(&self, id: NodeId, env: &[Value]) -> MemoKey {
        let index = id.index();
        if self.plan.node_only_key[index]
            && self.frame.is_none()
            && self.timeline_view.is_none()
            && self.capture_fault.is_none()
            && self.replacement_reads.is_none()
            && self.message_selection.is_none()
        {
            return MemoKey {
                node: id,
                replacement_reader: 0,
                values: SmallVec::new(),
                fault: None,
                selected_shape: false,
            };
        }
        let facts = self.policy.ir().facts(id);
        let mut key: SmallVec<[Key; 1]> = facts
            .free
            .iter()
            .map(|index| Key(env[env.len() - 1 - *index as usize].clone()))
            .collect();
        let reads_timeline = self.plan.reads_timeline[id.index()];
        if let Some(frame) = self.frame
            && (reads_timeline
                || !facts.surfaces.is_empty()
                || matches!(self.policy.ir().node(id).op, Op::Child(_)))
        {
            key.push(Key(Value::Int(Int::Small(as_i64(frame)))));
        } else if reads_timeline && self.timeline_view.is_some() {
            // A view key has two position slots, independent of argument values.
            key.push(Key(Value::Missing));
        }
        if let Some(view) = self.timeline_view
            && reads_timeline
        {
            key.push(Key(Value::Int(Int::Small(as_i64(view)))));
        }
        if self.plan.reads_param[id.index()] {
            key.push(self.parameter_key());
        }
        if self.plan.reads_capture[id.index()] {
            key.push(Key(match &self.capture {
                Some(Some(text)) => Value::Text(text.clone()),
                _ => Value::Missing,
            }));
        }
        let fault = self
            .capture_fault
            .as_ref()
            .filter(|_| self.reads_capture_value(id, env.len()))
            .cloned();
        self.memo_key(id, key, fault)
    }

    fn memo_key(
        &self,
        id: NodeId,
        key: SmallVec<[Key; 1]>,
        fault: Option<CaptureFault>,
    ) -> MemoKey {
        MemoKey {
            node: id,
            replacement_reader: self
                .replacement_reads
                .as_ref()
                .map_or(0, |reads| reads.reader()),
            values: key,
            fault,
            selected_shape: self.selected_shape(id),
        }
    }

    /// The scan holds its immutable parameter maps at stable addresses for the life of
    /// the memo. Bindings that share a map can share its parameter-dependent entries.
    fn parameter_key(&self) -> Key {
        let address = std::ptr::from_ref(self.params).addr();
        Key(Value::Int(Int::Small(as_i64(address))))
    }

    /// `read` in a fresh rule environment, a member's frame and condition or an imported
    /// value: outside the reader's capture. Its value, fault and binder slot are cleared
    /// together and restored on every exit (S-C-33, S-F-23).
    fn outside_capture<T>(&mut self, read: impl FnOnce(&mut Self) -> T) -> T {
        let capture = self.capture.take();
        let fault = self.capture_fault.take();
        let slot = self.capture_slot.take();
        let value = read(self);
        self.capture = capture;
        self.capture_fault = fault;
        self.capture_slot = slot;
        value
    }

    /// Enters declaration `rule`'s frame: its `conversation:` value, evaluated over the
    /// scanned conversation (S-F-23), or the frame it is read in.
    fn enter_frame(&mut self, rule: usize) -> Result<(), Fault> {
        let Some(conversation) = self.policy.lowered()[rule].conversation else {
            return Ok(());
        };
        let outer = self.frame.take();
        let lowered = &self.policy.lowered()[rule];
        let needs_frame = self
            .plan
            .finder_floor(std::iter::once(lowered.condition).chain(lowered.collect));
        let value = self.with_finder_prerequisite(needs_frame, |run| {
            run.with_message_source(true, |run| run.value(conversation, &mut Vec::new()))
        });
        self.frame = outer;
        let frame = match value? {
            Value::List(items) => items,
            Value::Missing | Value::Null => Arc::from([]),
            message @ (Value::Message(_) | Value::Built(_)) => Arc::from([message]),
            _ => {
                return Err(Fault::unsupported(
                    "A conversation that is not messages",
                    "pass a messages value or one message",
                ));
            }
        };
        self.frame = Some(self.scan.frame_index(frame));
        Ok(())
    }

    /// One walk of rule `rule` under the ceiling (S-B-10):
    /// its `conversation:`, then its condition, then, once the condition holds, its
    /// `collect:` value, kept in `collection`. Work of a class above the ceiling waits for its
    /// pass. `None` while the frame's call is in flight.
    fn walk(
        &mut self,
        rule: usize,
        env: &mut Vec<Value>,
        collection: &mut Option<Result<Collection, Fault>>,
    ) -> Option<K> {
        let lowered = &self.policy.lowered()[rule];
        let root = lowered.condition;
        match self.enter_frame(rule) {
            Err(fault)
                if fault.is_pending()
                    && (fault.wait().level > self.ceiling || fault.wait().is_finder_barrier()) =>
            {
                return Some(K::Pending(fault.wait()));
            }
            Err(fault) if fault.is_pending() => return None,
            Err(fault) => {
                let cost = self.policy.ir().facts(root).cost;
                return Some(K::U(self.reason(fault, cost)));
            }
            Ok(()) => {}
        }
        let discovers_finder = self.plan.finder_floor(lowered.collect);
        let k = self.with_finder_prerequisite(discovers_finder, |run| run.truth(root, env));
        let (K::T, Some(collect)) = (&k, lowered.collect) else {
            return Some(k);
        };
        match self.collect(rule, collect) {
            Err(fault)
                if fault.is_pending()
                    && fault.wait().level <= self.ceiling
                    && !fault.wait().is_finder_barrier() =>
            {
                None
            }
            Err(fault) if fault.is_pending() => Some(K::Pending(fault.wait())),
            found => {
                *collection = Some(found);
                Some(k)
            }
        }
    }

    /// Enters a called rule's frame (S-F-25): its `conversation:` applied to the call's
    /// argument `frame`, or the argument's messages.
    fn enter_call_frame(&mut self, rule: usize, frame: usize) -> Result<(), Fault> {
        self.frame = Some(frame);
        let Some(conversation) = self.policy.lowered()[rule].conversation else {
            return Ok(());
        };
        let needs_frame = self
            .plan
            .finder_floor([self.policy.lowered()[rule].condition]);
        let frame = match self.with_finder_prerequisite(needs_frame, |run| {
            run.with_message_source(true, |run| run.value(conversation, &mut Vec::new()))
        })? {
            Value::List(items) => items,
            Value::Missing | Value::Null => Arc::from([]),
            message @ (Value::Message(_) | Value::Built(_)) => Arc::from([message]),
            _ => {
                return Err(Fault::unsupported(
                    "A conversation that is not messages",
                    "pass a messages value or one message",
                ));
            }
        };
        self.frame = Some(self.scan.frame_index(frame));
        Ok(())
    }

    // ----- Boolean folds -------------------------------------------------------------------

    fn truth(&mut self, id: NodeId, env: &mut Vec<Value>) -> K {
        *self.metrics.visits.nodes.get_mut() += 1;
        let value = if self.decision.is_some() && !self.settled_only {
            self.recorded_truth(id, env)
        } else {
            self.truth_node(id, env)
        };
        if !self.unsettled
            && let K::Pending(class) = &value
            && crate::services::shared_reads::binding_waits()
        {
            self.unsettle(*class);
        }
        self.note_prefix_settled(id, env, &value);
        let held = match value {
            K::T => Some(true),
            K::F => Some(false),
            K::U(_) | K::Pending(_) => None,
        };
        if !self.fold_read_frames.is_empty() && (held.is_some() || self.is_memoized_fold(id)) {
            let child_key = self
                .is_memoized_fold(id)
                .then(|| self.pass_key(self.key(id, env)));
            let current_tool = self.tool_trace.as_ref().and_then(|j| j.active_item);
            let current_pos = env.last().and_then(|item| self.step_position(item));
            if let Some(frame) = self.fold_read_frames.last_mut() {
                let tool_owner = if current_tool == frame.entry_tool_item {
                    ToolOwner::Caller
                } else {
                    ToolOwner::Inner(current_tool)
                };
                let capture_pos = if env.len() == frame.entry_env_len {
                    CapturePos::Caller
                } else {
                    CapturePos::Inner(current_pos)
                };
                frame.reads.push(FoldChildRead {
                    id,
                    held,
                    tool_owner,
                    capture_pos,
                    child_key,
                    fold_eval: None,
                });
            }
        }
        if let Some(held) = held {
            if let Some(reads) = &mut self.capture_reads
                && self.verdict_series.is_none()
                && !self.settled_only
                && let Some(outcome) = reads.outcomes.get_mut(&id)
            {
                outcome.get_or_insert(held);
            }
            if let Some(journal) = &mut self.tool_trace
                && let Some((fold, tool)) = journal.active_item
            {
                journal.folds[fold]
                    .tools
                    .entry(tool)
                    .or_default()
                    .reads
                    .insert(id, held);
            }
            if !self.settled_only && self.capture.as_ref().is_some_and(Option::is_some) {
                self.record_capture_read(id, env, held);
            }
        }
        value
    }

    fn finish_fold_read_frame(&mut self) -> Arc<[FoldChildRead]> {
        let mut frame = self.fold_read_frames.pop().expect("balanced fold frame");
        let mut seen = HashSet::with_capacity(frame.reads.len());
        frame.reads.retain(|read| {
            seen.insert((
                read.id,
                read.held,
                read.tool_owner,
                read.capture_pos,
                read.child_key.is_some(),
                read.fold_eval,
            ))
        });
        Arc::from(frame.reads)
    }

    fn replay_truth_hit(
        &mut self,
        id: NodeId,
        entry: &(K, Cost),
        latest: u32,
        reads: Option<&[FoldChildRead]>,
        env: &[Value],
    ) -> K {
        let k = self.memo_read(entry);
        self.note_latest(latest);
        let held = match k {
            K::T => Some(true),
            K::F => Some(false),
            K::U(_) | K::Pending(_) => None,
        };
        self.replay_fold_reads(id, held, reads, env);
        k
    }

    fn truth_node(&mut self, id: NodeId, env: &mut Vec<Value>) -> K {
        // A boolean part a quantifier hoists or shares reads no item (or reads the same
        // bindings), so it settles once per binding of what it reads and every later reader
        // reads the settled value (S-C-10, PM-9). Leaves keep their own cache.
        if self.is_memoized_fold(id) {
            return self.memoized_truth(id, env);
        }
        match self.fold_node(id, env) {
            // A call this round has not answered, or one of a dearer class, leaves its position
            // pending.
            K::U(reason) if reason.fault.is_pending() => K::Pending(reason.fault.wait()),
            k => k,
        }
    }

    fn note_committed(&mut self, committed: Option<u32>) {
        if committed.is_some() {
            for ledger in &mut self.ledgers {
                ledger.committed = ledger.committed.max(committed);
            }
        }
    }

    fn note_occupied(&mut self, kind: Cost, committed: Option<u32>) {
        if kind >= Cost::Finder
            && let Some(slot) = committed
        {
            self.occupied_reads.push(slot);
        }
    }

    fn release_cached_send(&self, slot: Option<u32>) {
        if !self.unsettled
            && !self.no_effects
            && !self.settled_only
            && let Some(slot) = slot
        {
            self.effects.release_send(slot);
        }
    }

    fn replay_occupied(&mut self, hoisted: bool, occupied: &[u32], apply_effects: bool) {
        if hoisted || occupied.is_empty() {
            return;
        }
        self.occupied_reads.extend_from_slice(occupied);
        if apply_effects {
            for &slot in occupied {
                self.release_cached_send(Some(slot));
            }
        }
    }

    fn take_occupied(&mut self, hoisted: bool, before: usize) -> Option<Arc<[u32]>> {
        if hoisted {
            self.occupied_reads.truncate(before);
            None
        } else {
            let count = distinct_reads(&mut self.occupied_reads[before..]);
            self.occupied_reads.truncate(before + count);
            let reads = &self.occupied_reads[before..];
            (!reads.is_empty()).then(|| Arc::from(reads))
        }
    }

    /// Collects the pending sends and reports whether admission can be replayed in
    /// another occurrence. A nested hold also invalidates its enclosing pending memo.
    fn with_pending_reads<T>(
        &mut self,
        shared: bool,
        read: impl FnOnce(&mut Self) -> T,
    ) -> (T, bool) {
        // A linked rule can send from its conversation before its condition runs.
        let was_recording = self.recording_pending;
        self.recording_pending = was_recording || (shared && !self.settled_only);
        let holds_before = self.pending_admission_holds;
        let value = read(self);
        self.recording_pending = was_recording;
        (value, self.pending_admission_holds == holds_before)
    }

    /// A scope blocker has no `PendingAdmission` to project. Mark it at the
    /// source, before a fold can combine it with an earlier in-flight wait.
    fn note_admission_hold(&mut self) {
        self.pending_admission_holds += u64::from(self.recording_pending);
    }

    fn take_pending_reads(&mut self, start: usize, save: bool) -> Option<Arc<[PendingAdmission]>> {
        if start == self.pending_reads.len() {
            return None;
        }
        if (save || self.recording_pending) && self.pending_reads.len() > start + 1 {
            let count = distinct_reads(&mut self.pending_reads[start..]);
            self.pending_reads.truncate(start + count);
        }
        let saved = save.then(|| Arc::from(&self.pending_reads[start..]));
        if !self.recording_pending {
            self.pending_reads.truncate(start);
        }
        saved
    }

    fn replay_pending_reads(&mut self, id: NodeId, pending: Option<&[PendingAdmission]>) {
        if let Some(pending) = pending
            && !self.settled_only
            && !self.no_effects
        {
            self.note_admission_effect();
            self.effects
                .project_pending(&self.admission_scopes, pending);
            if self.recording_pending {
                self.pending_reads.extend_from_slice(pending);
            }
        } else if self.retaining_speculation && self.policy.ir().facts(id).effect {
            // Let a retained walk revisit a pending read without a send to project.
            self.effects.project_pending(&self.admission_scopes, &[]);
        }
    }

    fn pass_truth_hit(
        &mut self,
        id: NodeId,
        key: &MemoKey,
        hoisted: bool,
        epoch: PassEpoch,
        env: &[Value],
    ) -> Option<K> {
        self.pass_memo.ensure_epoch(epoch);
        if self.pass_memo.truths.is_empty() {
            return None;
        }
        let pkey = self.pass_key(key.clone());
        let cached = self.pass_memo.truths.get(&pkey).cloned()?;
        if cached.asked {
            self.note_ask();
        }
        if let Some(occupied) = cached.occupied.as_deref() {
            self.replay_occupied(hoisted, occupied, false);
        }
        self.replay_pending_reads(id, cached.pending.as_deref());
        Some(self.replay_truth_hit(
            id,
            &cached.entry,
            cached.latest,
            cached.reads.as_deref(),
            env,
        ))
    }

    fn memoized_truth(&mut self, id: NodeId, env: &mut Vec<Value>) -> K {
        let key = self.key(id, env);
        let hoisted = self.plan.hoisted[id.index()];
        if let Some(settled) = self.settled.get(&key).cloned() {
            if !self.settled_only {
                self.read_call(settled.ledger.answered);
            }
            self.record_drops(settled.ledger.chars_dropped);
            if let Some(occupied) = settled.occupied.as_deref() {
                self.replay_occupied(hoisted, occupied, true);
            }
            return self.replay_truth_hit(
                id,
                &settled.entry,
                settled.latest,
                settled.reads.as_deref(),
                env,
            );
        }
        let shared = self.plan.readers[id.index()] > 1;
        let epoch = (self.settled_only || shared).then(|| self.pass_epoch());
        if let Some(epoch) = epoch {
            if let Some(hit) = self.pass_truth_hit(id, &key, hoisted, epoch, env) {
                return hit;
            }
        } else if self.pass_memo.has_current() || self.tracking_fold_reads() {
            // An intervening context invalidates other entries even when this fold has none.
            let epoch = self.pass_epoch();
            self.pass_memo.ensure_epoch(epoch);
        }
        let tracking = self.tracking_fold_reads();
        if tracking {
            let entry_tool_item = self.tool_trace.as_ref().and_then(|j| j.active_item);
            self.fold_read_frames.push(FoldReadFrame {
                entry_env_len: env.len(),
                entry_tool_item,
                reads: Vec::new(),
            });
        }
        let asks_before = self.asks;
        let occupied_before = self.occupied_reads.len();
        let outer = std::mem::replace(&mut self.rank, Cost::Pure);
        let pending_start = self.pending_reads.len();
        let (((k, ledger), latest), reusable) = self.with_pending_reads(shared, |run| {
            run.latest_of(|run| {
                if run.decision.is_some() && !run.settled_only {
                    run.measured(|run| run.fold_node(id, env))
                } else {
                    (run.fold_node(id, env), Ledger::default())
                }
            })
        });
        let reads = tracking.then(|| self.finish_fold_read_frame());
        let k = match k {
            K::U(reason) if reason.fault.is_pending() => K::Pending(reason.fault.wait()),
            k => k,
        };
        let rank = self.rank;
        self.rank = outer.max(rank);
        let is_stop = matches!(&k, K::U(reason) if reason.fault.is_stop());
        let settled_value = !is_stop && !matches!(k, K::Pending(_));
        let asked = self.asks != asks_before;
        let occupied = self.take_occupied(hoisted, occupied_before);
        let store_epoch = (self.settled_only || (shared && reusable && !settled_value))
            .then(|| self.pass_epoch())
            .filter(|store_epoch| self.settled_only || is_stop || Some(*store_epoch) == epoch);
        let pending =
            self.take_pending_reads(pending_start, store_epoch.is_some() && !settled_value);
        if settled_value && !self.settled_only {
            let entry = self.memo_entry(&k, rank);
            self.settled.insert(
                key,
                SettledFold {
                    entry,
                    ledger,
                    latest,
                    reads,
                    occupied,
                },
            );
        } else if let Some(store_epoch) = store_epoch {
            self.pass_memo.ensure_epoch(store_epoch);
            let store_key = self.pass_key(key);
            let entry = self.memo_entry(&k, rank);
            self.pass_memo.truths.insert(
                store_key,
                PassTruth {
                    entry,
                    latest,
                    reads,
                    asked,
                    occupied,
                    pending,
                },
            );
            self.account_pass_memo();
        }
        k
    }

    fn fold_node(&mut self, id: NodeId, env: &mut Vec<Value>) -> K {
        let policy = self.policy;
        let node = policy.ir().node(id);
        match &node.op {
            Op::And | Op::Or => {
                let any = matches!(node.op, Op::Or);
                self.fold(
                    id,
                    &node.children,
                    env,
                    if any { Fold::Any } else { Fold::All },
                )
            }
            Op::AtLeast(AtLeast::All) => self.fold(id, &node.children, env, Fold::All),
            Op::AtLeast(AtLeast::Count(n)) => self.fold(id, &node.children, env, Fold::AtLeast(*n)),
            Op::Not => {
                self.path.push(0);
                let k = self.truth(node.children[0], env);
                self.path.pop();
                match k {
                    K::T => K::F,
                    K::F => K::T,
                    other => other,
                }
            }
            Op::Quantifier(every) => self.quantifier(id, *every, env),
            Op::Cond if node.ty == Ty::Bool => {
                self.path.push(0);
                let discovers_finder = self.plan.finder_floor(node.children[1..].iter().copied());
                let test = self.with_finder_prerequisite(discovers_finder, |run| {
                    run.truth(node.children[0], env)
                });
                self.path.pop();
                let (branch, position) = match test {
                    K::T => (node.children[1], 1),
                    K::F => (node.children[2], 2),
                    other => return other,
                };
                self.branch(branch, position, env)
            }
            Op::Exists => self.exists(id, env),
            Op::Child(member) => self.child(id, *member),
            Op::CallRule(member) => self.call_rule(id, *member, env),
            Op::Flow(_) => self.flow(id, env),
            Op::Frame if node.ty == Ty::Bool => {
                let read = |run: &mut Self, env: &mut Vec<Value>| {
                    run.framed_condition(&node.children, env)
                };
                if self.plan.has_replacement[node.children[0].index()] {
                    self.with_replacement_read(id, env, !self.reading_replacement_source(), read)
                } else {
                    read(self, env)
                }
            }
            _ => self.leaf(id, env),
        }
    }

    fn framed_condition(&mut self, children: &[NodeId], env: &mut Vec<Value>) -> K {
        let receiver = children[0];
        let cost = self.policy.ir().facts(receiver).cost;
        let discovers_finder = self.plan.finder_floor([children[1]]);
        let frame = match self
            .with_finder_prerequisite(discovers_finder, |run| run.value_frame(receiver, env))
        {
            Ok(frame) => frame,
            Err(fault) if fault.is_pending() => return K::Pending(fault.wait()),
            Err(fault) => return K::U(self.reason(fault, cost)),
        };
        let outer = self.frame.replace(frame);
        let outcome = self.branch(children[1], 1, env);
        self.frame = outer;
        outcome
    }

    /// The frame a conversation function written on a messages value reads, such as
    /// `chunk.called_tool("x")` or `messages[1:].get_tool_calls("x")`: the value's messages,
    /// read as their own conversation (S-F-23, S-F-24).
    fn value_frame(&mut self, receiver: NodeId, env: &mut Vec<Value>) -> Result<usize, Fault> {
        let messages = self.with_message_source(true, |run| run.value(receiver, env))?;
        let frame = self.call_frame(&messages)?;
        Ok(self.scan.frame_index(frame))
    }

    fn with_admission_scope<T>(
        &mut self,
        kind: &'static str,
        read: impl FnOnce(&mut Self) -> T,
    ) -> T {
        self.with_scope(kind, false, |_| false, read)
    }

    fn with_demand_scope(&mut self, kind: &'static str, read: impl FnOnce(&mut Self) -> K) -> K {
        self.with_scope(kind, false, |value| !matches!(value, K::Pending(_)), read)
    }

    fn with_scope<T>(
        &mut self,
        kind: &'static str,
        split: bool,
        decided: impl FnOnce(&T) -> bool,
        read: impl FnOnce(&mut Self) -> T,
    ) -> T {
        if self.no_effects || self.settled_only || !self.admitting() && !split {
            return read(self);
        }
        let key = AdmissionScopeKey {
            parent: self.admission_scopes.last().copied(),
            frame: self.frame,
            kind,
            path: self.path.as_slice(),
        };
        let index = self
            .admission_scope_ids
            .get_index_of(&key)
            .unwrap_or_else(|| {
                self.admission_effectful.push(false);
                self.admission_scope_ids
                    .insert_full(AdmissionScopeKey {
                        parent: key.parent,
                        frame: key.frame,
                        kind: key.kind,
                        path: SmallVec::from_slice(key.path),
                    })
                    .0
            });
        // Scope zero is reserved for direct root reads.
        let scope = u32::try_from(index + 1).expect("admission scope fits in u32");
        self.admission_scopes.push(ScopeCursor {
            scope,
            member: 0,
            split,
        });
        let outer_unsettled = self.unsettled;
        let result = read(self);
        if decided(&result) {
            if self.effects.retire_preparations(scope) && !outer_unsettled {
                self.unsettled = false;
            }
            self.settle_admission_scope(true);
        }
        self.admission_scopes.pop();
        result
    }

    fn admission_member(&mut self, member: usize) {
        if !self.no_effects
            && !self.settled_only
            && self.admitting()
            && let Some(scope) = self.admission_scopes.last_mut()
        {
            scope.member = u32::try_from(member).expect("member fits in u32");
        }
    }

    fn resolved_cursor(&self, resolved: bool) -> Option<ScopeCursor> {
        if resolved
            && !self.unsettled
            && !self.spare
            && !self.no_effects
            && !self.settled_only
            && self.admitting()
        {
            self.admission_scopes.last().copied().filter(|cursor| {
                !cursor.split && self.admission_effectful[cursor.scope as usize - 1]
            })
        } else {
            None
        }
    }

    fn settle_admission_member(&self, resolved: bool) {
        if let Some(cursor) = self.resolved_cursor(resolved) {
            self.effects.settle_member(cursor);
        }
    }

    fn settle_admission_scope(&self, resolved: bool) {
        if let Some(cursor) = self.resolved_cursor(resolved) {
            self.effects.settle_scope(cursor.scope);
        }
    }

    fn note_admission_effect(&mut self) {
        for cursor in self.admission_scopes.iter().rev() {
            if std::mem::replace(
                &mut self.admission_effectful[cursor.scope as usize - 1],
                true,
            ) {
                break;
            }
        }
    }

    fn scheduled_effect_read(
        &mut self,
        request: &Request,
        node: Option<NodeId>,
        admit: bool,
        answered: Option<&mut Answered>,
        committed: Option<&mut Option<u32>>,
    ) -> ScheduledRead {
        let mut pending = None;
        let site = ReadSite {
            node,
            scopes: &self.admission_scopes,
            admit,
            committed,
            pending: self.recording_pending.then_some(&mut pending),
            strict_predecessor: self.strict_predecessor,
            retain: self.retaining_speculation,
            waits_for_finder: (self.finder_pending || self.finder_discovery.is_some())
                && (self.finder_prerequisite.is_none() || self.speculation.is_some()),
            speculation: self.speculation,
        };
        let read = self
            .effects
            .scheduled_read(request, self.input, site, answered);
        if matches!(read, ScheduledRead::InFlight | ScheduledRead::Held) {
            self.note_admission_effect();
        }
        if matches!(read, ScheduledRead::Held) {
            self.note_admission_hold();
        }
        if let Some(pending) = pending {
            self.pending_reads.push(pending);
        }
        read
    }

    // Pure evaluation only updates cursors. The dispatcher receives the path when a read can
    // affect admission, and shares the live prefix of the path with the preceding occurrence.
    fn admission_effects(&self) -> &dyn Effects {
        self.effects.admission_scope(&self.admission_scopes);
        self.effects
    }

    fn admits_more(&mut self) -> bool {
        let admits = self.effects.admits_more(&self.admission_scopes);
        if !admits {
            self.note_admission_hold();
        }
        admits
    }

    fn branch(&mut self, id: NodeId, position: u32, env: &mut Vec<Value>) -> K {
        self.path.push(position);
        let k = self.truth(id, env);
        self.path.pop();
        k
    }

    /// Records evidence for a dispatched position of a Boolean fold.
    fn record_tool_fold_eval(&mut self, fold_id: NodeId, child: NodeId, position: usize) {
        if let Some(journal) = &mut self.tool_trace
            && let Some((fold, tool)) = journal.active_item
        {
            record_tool_eval_slot(journal, fold, tool, fold_id, position);
        }
        if let Some(frame) = self.fold_read_frames.last_mut()
            && let Some(last) = frame.reads.last_mut()
            && last.id == child
            && last.fold_eval.is_none()
        {
            last.fold_eval = Some((fold_id, position));
        }
    }

    fn fold(
        &mut self,
        fold_id: NodeId,
        children: &[NodeId],
        env: &mut Vec<Value>,
        fold: Fold,
    ) -> K {
        self.with_demand_scope("boolean", |run| {
            run.fold_members(fold_id, children, env, fold)
        })
    }

    fn ordered_operands(&self, id: NodeId, children: &[NodeId], env: &[Value]) -> OperandOrder<'a> {
        let level = self.level();
        // The match budget can turn a previously unseen signature into a stop. Keep
        // the order in which enforcing budgets charge their work (S-B-33).
        let budget_order = self.meter.is_some()
            && (self.in_budget || (self.member_depth == 0 && self.plan.reads_member[id.index()]));
        let mut order = OperandOrder {
            prepared: &self.plan.fold_order[id.index()],
            overlay: SmallVec::new(),
            settled: 0,
        };
        if !budget_order && self.prefix_nodes.is_empty() && self.prefix_settled.is_empty() {
            return order;
        }
        let mut pending = SmallVec::<[usize; 8]>::new();
        for at in 0..children.len() {
            let position = if budget_order { at } else { order.prepared[at] };
            let child = children[position];
            let first = if budget_order {
                self.plan.schedule.levels[child.index()] < level
            } else {
                self.settled_before(child, env)
            };
            if first {
                order.overlay.push(position);
            } else {
                pending.push(position);
            }
        }
        order.settled = order.overlay.len();
        if budget_order || order.settled != 0 {
            order.overlay.extend(pending);
        }
        order
    }

    fn fold_path(&self, id: NodeId) -> Option<Vec<usize>> {
        (!self.spare
            && !self.no_effects
            && !self.settled_only
            && (self.plan.reads_member[id.index()]
                || self.plan.reads_param[id.index()]
                || self.tool_trace.is_some()))
        .then(Vec::new)
    }

    fn remember_fold_path(&mut self, id: NodeId, env: &[Value], positions: Vec<usize>) {
        if let Some(journal) = &mut self.tool_trace
            && let Some((fold, tool)) = journal.active_item
        {
            journal.folds[fold]
                .tools
                .entry(tool)
                .or_default()
                .fold_paths
                .insert(id, positions.clone());
        }
        if self.plan.reads_member[id.index()] || self.plan.reads_param[id.index()] {
            let key = (self.key(id, env), self.frame);
            self.fold_paths
                .get_or_insert_with(HashMap::new)
                .insert(key, positions.into_boxed_slice());
        }
    }

    fn reported_fold_order(&self, id: NodeId, env: &[Value]) -> Box<[usize]> {
        let key = (self.key(id, env), self.frame);
        self.fold_paths
            .as_ref()
            .and_then(|paths| paths.get(&key))
            .map_or_else(|| self.plan.fold_order[id.index()].clone(), Clone::clone)
    }

    fn fold_members(
        &mut self,
        fold_id: NodeId,
        children: &[NodeId],
        env: &mut Vec<Value>,
        fold: Fold,
    ) -> K {
        let need = match fold {
            Fold::Any => 1,
            Fold::All => children.len() as u64,
            Fold::AtLeast(n) => n,
        };
        if need == 0 {
            return K::T;
        }
        let total = children.len() as u64;
        let (mut held, mut failed) = (0u64, 0u64);
        let mut pending: Option<Wait> = None;
        let mut unknown: Option<Arc<Reason>> = None;
        let level = self.level();
        let order = self.ordered_operands(fold_id, children, env);
        let mut prefix = self.speculation;
        let mut path = self.fold_path(fold_id);
        for (at, &position) in order.positions().iter().enumerate() {
            let child = children[position];
            let dearer = at >= order.settled && self.plan.schedule.levels[child.index()] >= level;
            self.admission_member(position);
            // Past an unsettled leaf, an operand of this level is read only to find the calls
            // the window admits; its value decides nothing (S-B-12, S-B-15).
            let ahead = self.unsettled && dearer;
            if ahead && !self.admits_more() {
                let wait = self.held(level);
                pending = Some(pending.map_or(wait, |known| known.earlier(wait)));
                break;
            }
            self.path
                .push(u32::try_from(position).expect("a fold fits u32 operands"));
            let saved_future = self.future_prefix;
            if let Some(wait) = pending.filter(|wait| wait.is_future() && wait.level > level) {
                self.future_prefix = self.future_prefix.or(Some(wait));
            }
            let k = self.with_speculation(prefix, |run| {
                run.after_unknown(unknown.is_some(), |run| run.truth(child, env))
            });
            self.future_prefix = saved_future;
            self.path.pop();
            if ahead {
                let class = match k {
                    K::Pending(class) => class,
                    _ => self.held(level),
                };
                if !class.is_future_of(level) {
                    prefix = self.speculation_after(prefix, child, fold);
                }
                pending = Some(pending.map_or(class, |known| known.earlier(class)));
                continue;
            }
            self.settle_admission_member(!matches!(k, K::Pending(_)));
            if self.tool_trace.is_some() || !self.fold_read_frames.is_empty() {
                self.record_tool_fold_eval(fold_id, child, position);
            }
            if !matches!(k, K::Pending(_))
                && let Some(path) = &mut path
            {
                path.push(position);
            }
            match k {
                K::T => held += 1,
                K::F => failed += 1,
                K::Pending(class) => {
                    // Future work cannot be a deciding predecessor of this walk.
                    if !class.is_future_of(level) {
                        prefix = self.speculation_after(prefix, child, fold);
                    }
                    pending = Some(pending.map_or(class, |known| known.earlier(class)));
                }
                K::U(reason) => {
                    if unknown.as_ref().is_none_or(|known| reason.dominates(known)) {
                        unknown = Some(reason);
                    }
                }
            }
            if held >= need || total - failed < need {
                if dearer && self.admitting() {
                    let prefix = self.speculation_after(prefix, child, fold);
                    if let Some(wait) = self.with_speculation(prefix, |run| {
                        run.spare_walk(&order.positions()[at + 1..], children, env, fold)
                    }) {
                        return K::Pending(wait);
                    }
                }
                if let Some(path) = path {
                    self.remember_fold_path(fold_id, env, path);
                }
                return if held >= need { K::T } else { K::F };
            }
        }
        if let Some(class) = pending {
            K::Pending(class)
        } else {
            if let Some(path) = path {
                self.remember_fold_path(fold_id, env, path);
            }
            K::U(unknown.expect("an undecided fold over resolved operands has an unknown"))
        }
    }

    fn with_speculation<T>(
        &mut self,
        prefix: Option<Speculation>,
        read: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let outer = std::mem::replace(&mut self.speculation, prefix);
        let result = read(self);
        self.speculation = outer;
        result
    }

    fn speculation_after(
        &self,
        prefix: Option<Speculation>,
        child: NodeId,
        fold: Fold,
    ) -> Option<Speculation> {
        match fold {
            Fold::All | Fold::Any => Some(Speculation::after(
                prefix,
                self.plan.schedule.predicates[child.index()],
                matches!(fold, Fold::All),
            )),
            Fold::AtLeast(_) => prefix,
        }
    }

    /// An unknown antecedent permits later calls to run, but those calls cannot establish
    /// that the earlier operand held.
    fn after_unknown<T>(&mut self, after: bool, read: impl FnOnce(&mut Self) -> T) -> T {
        if after {
            self.effects.after_unknown(true);
        }
        let result = read(self);
        if after {
            self.effects.after_unknown(false);
        }
        result
    }

    /// After a settled finder or paid leaf decided a fold, offers the fold's remaining operands
    /// to the dispatch window as spare asks, whose values are not read (S-B-15, S-B-16). They
    /// are read at the pass's class, so a finder leaf's decision in the finder pass offers the
    /// fold's other finder leaves, never a paid one: a paid call waits for every finder call
    /// of its rule (S-B-10).
    fn spare_walk(
        &mut self,
        rest: &[usize],
        children: &[NodeId],
        env: &mut Vec<Value>,
        fold: Fold,
    ) -> Option<Wait> {
        self.spare_asks(
            rest.len(),
            |at| rest[at],
            |this, at| {
                let position = rest[at];
                this.path
                    .push(u32::try_from(position).expect("a fold fits u32 operands"));
                let _ = this.truth(children[position], env);
                this.path.pop();
                this.speculation =
                    this.speculation_after(this.speculation, children[position], fold);
            },
        )
    }

    /// Reads `count` parts with `read` as spare asks once a settled leaf of the finder or the
    /// paid class decided their fold, while the window admits them (S-B-15, S-B-16). A spare
    /// call is of a part the decision made irrelevant, so a finder call among them holds back
    /// no paid call.
    fn spare_asks(
        &mut self,
        count: usize,
        member: impl Fn(usize) -> usize,
        mut read: impl FnMut(&mut Self, usize),
    ) -> Option<Wait> {
        if !self.admitting()
            || self.settled_only
            || self.no_effects
            || self.unsettled
            || self.spare
            || self.answers_only()
            || count == 0
            || (self.split_peers.is_none() && !self.effects.offers_settled_spares())
        {
            return None;
        }
        self.spare_walks += 1;
        let finder_pending = self.finder_pending;
        self.unsettle(Wait::held(self.level()));
        self.spare = true;
        self.admission_effects().spare(true);
        for at in 0..count {
            self.admission_member(member(at));
            if !self.admits_more() {
                break;
            }
            read(self, at);
        }
        let waits_for_build = self.effects.spare(false);
        self.spare = false;
        self.unsettled = false;
        self.finder_pending = finder_pending;
        waits_for_build.then(|| {
            let wait = self.held(self.level());
            self.unsettle(wait);
            wait
        })
    }

    /// `any` and `all` (S-C-9): the `or` or `and` of the test over the items in order, read
    /// once the collection is. In a rule that calls a PII finder every pass reads every item
    /// up to its class, so every item's pure test runs before any item's finder call, and
    /// every finder call before any paid one (S-B-10).
    fn quantifier(&mut self, id: NodeId, every: Every, env: &mut Vec<Value>) -> K {
        self.with_quantifier_read(id, env, |run, env| {
            run.with_demand_scope("quantifier", |run| run.quantifier_read(id, every, env))
        })
    }

    fn with_quantifier_read<T>(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
        read: impl FnOnce(&mut Self, &mut Vec<Value>) -> T,
    ) -> T {
        if self.plan.has_replacement[self.policy.ir().node(id).children[0].index()] {
            self.with_replacement_read(id, env, true, read)
        } else {
            read(self, env)
        }
    }

    fn quantifier_read(&mut self, id: NodeId, every: Every, env: &mut Vec<Value>) -> K {
        let node = self.policy.ir().node(id);
        let mut collection = node.children[0];
        // A quantifier reads a filter item by item (S-C-7): over `[d for d in C if p]` it folds
        // `p and q` (`any`) or `not p or q` (`all`) over the items of C, so an item whose `p`
        // is unknown is one unknown operand.
        let mut filter = None;
        if matches!(self.policy.ir().node(collection).op, Op::Filter) {
            let inner = self.policy.ir().node(collection);
            filter = Some(inner.children[1]);
            collection = inner.children[0];
        }

        let body = node.children[1];
        let failed = |this: &Self, fault: Fault| {
            if fault.is_pending() {
                K::Pending(fault.wait())
            } else {
                K::U(this.reason(fault, this.policy.ir().facts(collection).cost))
            }
        };
        // A list of spans is read one span at a time and the fold stops once its value is
        // known, so it is never kept as a list (S-C-13); a string's spans in the tool calls the
        // filter drops whole are left unread (PM-71).
        let dropping = SpanGuard {
            test: filter.unwrap_or(body),
            when: filter.is_none() && every == Every::All,
        };
        let stream = match self.quantified_spans(collection, dropping, id, env) {
            Ok(stream) => stream,
            Err(fault) => return failed(self, fault),
        };
        if let Some(stream) = stream {
            let dearer = self.dearer(filter, body);
            let mut fold = ItemFold::new(every);
            let found = self.span_fold(stream, env, |this, item, env| {
                if let Ok((index, _)) = &item {
                    this.admission_member(*index);
                }
                let ahead = this.unsettled && dearer;
                if ahead && !this.admits_more() {
                    fold.wait(this.held(this.level()));
                    return Some(K::Pending(this.held(this.level())));
                }
                let k = this.after_unknown(fold.unknown.is_some(), |this| match item {
                    Ok((index, item)) => this.item_truth(filter, body, every, index, item, env),
                    Err(fault) => failed(this, fault),
                });
                if ahead {
                    fold.wait(match k {
                        K::Pending(class) => class,
                        _ => this.held(this.level()),
                    });
                    return None;
                }
                if let K::Pending(class) = k
                    && this.ends_read(class, this.ceiling)
                {
                    fold.wait(class);
                    return Some(K::Pending(class));
                }
                fold.add(k)
            });
            return found.unwrap_or_else(|| fold.finish());
        }
        if self.plan.has_replacement[collection.index()] {
            return self
                .replacement_quantifier(id, collection, filter, body, every, env)
                .unwrap_or_else(|fault| failed(self, fault));
        }
        let discovers_finder = self.plan.finder_floor(std::iter::once(body).chain(filter));
        let items = match self.with_finder_prerequisite(discovers_finder, |run| {
            run.quantifier_items(collection, env)
        }) {
            Ok(items) => items,
            Err(fault) => return failed(self, fault),
        };
        if self.tool_trace.is_some()
            && !self.settled_only
            && self.policy.ir().node(collection).ty.item() == Some(&Ty::ToolDefinition)
        {
            return self.traced_tool_fold(id, &items, filter, body, every, env);
        }
        let outer = self.timeline_view;
        if let Err(fault) = self.enter_timeline_view(collection, id, &items, env) {
            return failed(self, fault);
        }
        let peers = items.len() > 1
            && crate::load::decision::chunk_check(self.policy.ir(), id)
                .is_some_and(|check| check.is_split(self.policy.ir()));
        let value = self.with_split_peers(peers, |run| {
            run.item_fold(id, &items, filter, body, every, env)
        });
        self.timeline_view = outer;
        value
    }

    fn replacement_quantifier(
        &mut self,
        id: NodeId,
        collection: NodeId,
        filter: Option<NodeId>,
        body: NodeId,
        every: Every,
        env: &mut Vec<Value>,
    ) -> Result<K, Fault> {
        let source = if self.replacement_sources[collection.index()] {
            self.fold_message_source(collection, env)?
        } else {
            self.value(collection, env)?
        };
        let outer = self.timeline_view;
        let result = (|| {
            if crate::load::decision::is_split_collection(self.policy.ir(), collection) {
                let chunks = items(&source)?;
                self.enter_timeline_view(collection, id, &chunks, env)?;
                return Ok(self.with_split_peers(chunks.len() > 1, |run| {
                    run.item_fold(id, &chunks, filter, body, every, env)
                }));
            }
            if self.plan.reads_timeline[id.index()] {
                let source = self.materialized(source);
                self.enter_timeline_view(collection, id, &items(&source)?, env)?;
                self.replacement_fold(&source, filter, body, every, env)
            } else {
                self.replacement_fold(&source, filter, body, every, env)
            }
        })();
        self.timeline_view = outer;
        result
    }

    fn quantifier_items(
        &mut self,
        collection: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Arc<[Value]>, Fault> {
        if !self.replacement_sources[collection.index()] {
            return items(&self.value(collection, env)?);
        }
        let value = self.fold_message_source(collection, env)?;
        items(&self.materialized(value))
    }

    fn with_split_peers<T>(&mut self, peers: bool, read: impl FnOnce(&mut Self) -> T) -> T {
        if !peers || self.settled_only || self.no_effects {
            return read(self);
        }
        let saved = self.split_peers.replace(SplitPeers {
            outer_wait: self.unsettled.then_some(self.unsettled_wait),
        });
        let value = self.with_scope("split", true, |_| false, read);
        self.split_peers = saved;
        value
    }

    fn with_chunk_scope<T>(
        &mut self,
        kind: &'static str,
        peers: bool,
        read: impl FnOnce(&mut Self) -> T,
    ) -> T {
        if peers {
            self.with_split_peers(true, read)
        } else {
            self.with_admission_scope(kind, read)
        }
    }

    fn read_split_peer<T>(&mut self, read: impl FnOnce(&mut Self) -> T) -> T {
        let Some(group) = self.split_peers else {
            return read(self);
        };
        self.split_peers = None;
        // A peer starts with the split's incoming prefix. Its own requests still use
        // normal scopes, and the dispatcher keeps replies behind the committed prefix.
        let earlier = self.unsettled.then_some(self.unsettled_wait);
        let prefix = group
            .outer_wait
            .or_else(|| earlier.filter(|_| self.finder_pending));
        self.unsettled = prefix.is_some();
        if let Some(wait) = prefix {
            self.unsettled_wait = wait;
        }
        let value = self.with_admission_scope("split-peer", read);
        if let Some(class) = earlier {
            self.unsettled = true;
            self.unsettled_wait = class;
        }
        self.split_peers = Some(group);
        value
    }

    /// Whether a quantifier's test is of the level's class or dearer, so its items are read
    /// ahead past an unsettled leaf (S-B-12).
    fn dearer(&self, filter: Option<NodeId>, body: NodeId) -> bool {
        let level = self.level();
        self.plan.schedule.levels[body.index()] >= level
            || filter.is_some_and(|test| self.plan.schedule.levels[test.index()] >= level)
    }

    /// A quantifier keeps its settled items between level walks.
    pub(super) fn item_fold(
        &mut self,
        id: NodeId,
        items: &[Value],
        filter: Option<NodeId>,
        body: NodeId,
        every: Every,
        env: &mut Vec<Value>,
    ) -> K {
        // An item that settled is read from the quantifier's kept items, as a comprehension's
        // are ([`Run::kept_comprehension`]).
        let key = (self.key(id, env), self.frame);
        if items.len() == 1
            && !self.admitting()
            && !self.settled_only
            && let Some(kept) = self.folded.get(&key)
            && let Item::Waits(wait, rank) = kept.get(0)
            && wait.level > self.ceiling
        {
            self.rank = self.rank.max(*rank);
            return K::Pending(wait.above_ceiling());
        }
        let dearer = self.dearer(filter, body);
        if dearer
            && filter.is_none()
            && let Some(outcome) = self.resume_quantifier(id, items, body, every, env)
        {
            return outcome;
        }
        let level = self.level();
        let mut kept = self.folded.remove(&key).unwrap_or_else(|| {
            let replaces: fn(&K, &K) -> bool = if self.fault_order == FaultOrder::ByOrigin {
                Self::entry_replaces
            } else {
                |value, held| matches!((value, held), (K::U(value), K::U(held)) if value.dominates(held))
            };
            Items::new(items.len(), |k| matches!(k, K::U(_)), replaces)
        });
        let fold = ItemFold::new(every);
        let record = self.recorded_chunk_check(id, items.len());
        let mut path = self.fold_path(id);
        let k = self.fold_items(
            items, filter, body, every, env, dearer, level, fold, &mut kept, record, &mut path,
        );
        self.folded.insert(key, kept);
        if !matches!(k, K::Pending(_))
            && let Some(path) = path
        {
            self.remember_fold_path(id, env, path);
        }
        k
    }

    /// Offers the items after `index`, whose fold a settled leaf decided, as spare asks
    /// ([`Run::spare_asks`]).
    fn spare_items(
        &mut self,
        items: &[Value],
        (index, rank): (usize, Cost),
        filter: Option<NodeId>,
        body: NodeId,
        every: Every,
        env: &mut Vec<Value>,
    ) -> Option<Wait> {
        let rest = &items[index + 1..];
        let level = self.level();
        let deciding_level = self.plan.schedule.levels[body.index()]
            .max(filter.map_or(Level::Pure, |test| self.plan.schedule.levels[test.index()]));
        if self.split_peers.is_some()
            && !rest.is_empty()
            && !self.no_effects
            && !self.settled_only
            && !self.spare
        {
            if !self.admitting() && rank >= Cost::Finder {
                // A cached decision can be read after reopening a cheap walk. Its
                // remaining peers still need an admitting walk.
                return Some(Wait::future(deciding_level));
            }
            if self.answers_only() {
                return Some(Wait::future(level));
            }
        }
        self.spare_asks(
            rest.len(),
            |at| index + 1 + at,
            |this, at| {
                let later = index + 1 + at;
                let _ = this.item_truth(filter, body, every, later, &rest[at], env);
            },
        )
    }

    /// A quiet peer can settle ahead of a pending item on a cheaper walk.
    /// Commit it when it joins the prefix skipped by the next walk.
    fn record_fold_prefix(
        &mut self,
        kept: &Items<K>,
        from: usize,
        count: usize,
        record: Option<usize>,
        path: &mut Option<Vec<usize>>,
    ) {
        if let Some(at) = record {
            for index in self.recorded_chunks(at)..from {
                let Item::Settled { value, .. } = kept.get(index) else {
                    break;
                };
                self.record_chunk(at, index, count, value);
            }
        }
        if let Some(path) = path {
            path.extend((0..from).filter(|&index| matches!(kept.get(index), Item::Settled { .. })));
        }
    }

    /// The items of [`Run::item_fold`] folded into `fold`, each settled one kept in
    /// `kept`. The leading items the ceiling passes over add what each would ([`Items::lead`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "the fold's state, read item by item"
    )]
    fn fold_items(
        &mut self,
        items: &[Value],
        filter: Option<NodeId>,
        body: NodeId,
        every: Every,
        env: &mut Vec<Value>,
        dearer: bool,
        level: Level,
        mut fold: ItemFold,
        kept: &mut Items<K>,
        record: Option<usize>,
        path: &mut Option<Vec<usize>>,
    ) -> K {
        let mut from = 0;
        if !self.settled_only && kept.starts_lead(self.ceiling) {
            let lead = kept.lead(self.ceiling);
            from = lead.len;
            self.record_drops(lead.chars_dropped);
            if let Some(rank) = lead.rank() {
                self.rank = self.rank.max(rank);
            }
            if let Some(class) = lead.wait() {
                fold.wait(class);
            }
            if self.unsettled && dearer {
                if lead.settled() {
                    fold.wait(self.held(level));
                }
            } else if let Some(at) = lead.unknown
                && let Item::Settled { value, rank, .. } = kept.get(at)
            {
                fold.add(self.memo_read(&(value.clone(), *rank)));
            }
            if !(self.unsettled && dearer) {
                self.record_fold_prefix(kept, from, items.len(), record, path);
            }
        }
        for (index, item) in items.iter().enumerate().skip(from) {
            *self.metrics.visits.items.get_mut() += 1;
            self.admission_member(index);
            let ahead = self.unsettled && dearer;
            let (k, item_rank) = match kept.get(index) {
                Item::Settled {
                    value,
                    rank,
                    chars_dropped,
                    ..
                } => {
                    self.record_drops(*chars_dropped);
                    self.settle_admission_member(true);
                    (self.memo_read(&(value.clone(), *rank)), *rank)
                }
                Item::Waits(class, rank) if self.ceiling < class.level && !self.settled_only => {
                    self.rank = self.rank.max(*rank);
                    (K::Pending(*class), *rank)
                }
                _ => {
                    if ahead && !self.admits_more() {
                        return K::Pending(self.held(level));
                    }
                    let outer = std::mem::replace(&mut self.rank, Cost::Pure);
                    let (k, ledger) = self.after_unknown(fold.unknown.is_some(), |run| {
                        if run.decision.is_some() && !run.settled_only {
                            run.measured(|run| {
                                run.item_truth(filter, body, every, index, item, env)
                            })
                        } else {
                            (
                                run.item_truth(filter, body, every, index, item, env),
                                Ledger::default(),
                            )
                        }
                    });
                    let rank = self.rank;
                    self.rank = outer.max(rank);
                    if !self.settled_only {
                        kept.set(index, self.kept_item(&k, rank, every, ledger.chars_dropped));
                    }
                    (k, rank)
                }
            };
            if ahead {
                fold.wait(match k {
                    K::Pending(class) => class,
                    _ => self.held(level),
                });
                continue;
            }
            if let K::Pending(class) = k
                && self.ends_read(class, self.ceiling)
            {
                fold.wait(class);
                return fold.finish();
            }
            if let Some(at) = record {
                self.record_chunk(at, index, items.len(), &k);
            }
            if let Some(path) = path.as_mut().filter(|_| !matches!(k, K::Pending(_))) {
                path.push(index);
            }
            if let Some(decided) = fold.add(k) {
                if dearer
                    && item_rank >= Cost::Finder
                    && let Some(wait) =
                        self.spare_items(items, (index, item_rank), filter, body, every, env)
                {
                    return K::Pending(wait);
                }
                return decided;
            }
        }
        fold.finish()
    }

    /// A quantifier's item `k`, read with reads of rank `rank`, as its kept items hold it: a
    /// value that decides the fold alone is read again, so it is not passed over.
    fn kept_item(&self, k: &K, rank: Cost, every: Every, chars_dropped: usize) -> Item<K> {
        match k {
            K::Pending(class) => Item::Waits(*class, rank),
            K::U(reason) if reason.fault.is_stop() => Item::Open,
            K::T | K::F | K::U(_) => {
                let quiet = !matches!((k, every), (K::T, Every::Any) | (K::F, Every::All));
                let (value, rank) = self.memo_entry(k, rank);
                Item::Settled {
                    value,
                    rank,
                    quiet,
                    chars_dropped,
                }
            }
        }
    }

    /// A quantifier's test at item `index`, with its filter's membership (S-C-7, S-C-9): the
    /// two operands of one `and` (`any`) or `or` (`all`), read as [`Run::item_parts`] reads
    /// them.
    fn item_truth(
        &mut self,
        filter: Option<NodeId>,
        body: NodeId,
        every: Every,
        index: usize,
        item: &Value,
        env: &mut Vec<Value>,
    ) -> K {
        let outcome =
            self.read_split_peer(|run| run.item_truth_at(filter, body, every, index, item, env));
        if let Some(cursor) = self.resolved_cursor(!matches!(outcome, K::Pending(_)))
            && cursor.member as usize == index
        {
            self.effects.settle_member(cursor);
        }
        outcome
    }

    fn item_truth_at(
        &mut self,
        filter: Option<NodeId>,
        body: NodeId,
        every: Every,
        index: usize,
        item: &Value,
        env: &mut Vec<Value>,
    ) -> K {
        self.path
            .push(u32::try_from(index).expect("a collection fits u32 items"));
        let bound = self.bind_replacement_reader(env.len());
        env.push(item.clone());
        let trace = self.begin_tool_item(item, index);
        let k = match filter {
            None => {
                let value = self.truth(body, env);
                if let Some(trace) = trace {
                    self.end_tool_item(
                        trace,
                        Some(true),
                        explain::known_bool(Some(&value)),
                        &value,
                    );
                }
                value
            }
            Some(test) => {
                let decides = every == Every::All;
                let (member, body) = self.with_scope(
                    "item",
                    false,
                    |(member, body)| {
                        matches!(member, Some(K::F))
                            || matches!((body, decides), (Some(K::T), true) | (Some(K::F), false))
                    },
                    |run| run.item_operands(test, body, decides, env),
                );
                let observed = trace.map(|trace| {
                    (
                        trace,
                        explain::known_bool(member.as_ref()),
                        explain::known_bool(body.as_ref()),
                    )
                });
                let value = match (member, body) {
                    (Some(K::F), _) => K::from(decides),
                    (_, Some(k)) if matches!((&k, decides), (K::T, true) | (K::F, false)) => k,
                    (Some(member), Some(k)) => match (member, k) {
                        (K::T, k) => k,
                        (K::Pending(a), K::Pending(b)) => K::Pending(a.earlier(b)),
                        (K::Pending(class), _) | (_, K::Pending(class)) => K::Pending(class),
                        (K::U(a), K::U(b)) => K::U(if b.dominates(&a) { b } else { a }),
                        (K::U(reason), _) => K::U(reason),
                        (K::F, _) => unreachable!("a false member is decided above"),
                    },
                    (None, _) | (_, None) => unreachable!("an unread part is decided above"),
                };
                if let Some((trace, member, body)) = observed {
                    self.end_tool_item(trace, member, body, &value);
                }
                value
            }
        };
        self.unbind_replacement_reader(bound);
        env.pop();
        self.path.pop();
        k
    }

    /// An item's membership `filter` and test `test` (S-C-7), at positions 0 and 1 as a
    /// quantifier reads them (S-B-6): each part's value, `None` for a part left unread. A
    /// false membership decides the item without its test, and so does a test whose value is
    /// `decides`. A cheaper test can decide the item before evaluation reads its
    /// membership (S-B-10, S-B-11).
    pub(super) fn item_parts(
        &mut self,
        filter: NodeId,
        test: NodeId,
        decides: bool,
        env: &mut Vec<Value>,
    ) -> (Option<K>, Option<K>) {
        self.with_admission_scope("item", |run| run.item_operands(filter, test, decides, env))
    }

    fn item_operands(
        &mut self,
        filter: NodeId,
        test: NodeId,
        decides: bool,
        env: &mut Vec<Value>,
    ) -> (Option<K>, Option<K>) {
        if self.reads_first(test, filter, env) {
            self.admission_member(1);
            let k = self.branch(test, 1, env);
            self.settle_admission_member(!matches!(k, K::Pending(_)));
            if matches!((&k, decides), (K::T, true) | (K::F, false)) {
                return (None, Some(k));
            }
            self.admission_member(0);
            (Some(self.branch(filter, 0, env)), Some(k))
        } else {
            self.admission_member(0);
            let member = self.branch(filter, 0, env);
            self.settle_admission_member(!matches!(member, K::Pending(_)));
            if matches!(member, K::F) {
                return (Some(member), None);
            }
            self.admission_member(1);
            (Some(member), Some(self.branch(test, 1, env)))
        }
    }

    /// A leaf (S-B-9): a maximal boolean subexpression that is not a fold, run when its class
    /// is reached and kept in the binding's cache. In a rule that calls a PII finder it is read
    /// under the ceiling of every class's walk, so the finder call of a leaf that also calls a
    /// paid model goes before the paid call, and an unknown ranks at the class of the read
    /// that met it (S-B-6, S-B-10).
    fn leaf(&mut self, id: NodeId, env: &mut Vec<Value>) -> K {
        let facts = self.policy.ir().facts(id);
        let cost = facts.cost;
        let key = self.key(id, env);
        let (value, rank, committed) = match self.cached(&key) {
            Some(kept) => (kept.value, kept.rank, kept.ledger.committed),
            None if self.settled_only => {
                if !self.chunk_replies || !matches!(self.policy.ir().node(id).op, Op::Compare(_)) {
                    return K::Pending(
                        Wait::held(self.plan.schedule.levels[id.index()]).with_kind(cost),
                    );
                }
                let (value, rank) = self.ranked(id, env);
                (value, rank, None)
            }
            // After its budget is exhausted, every later position of the group reads the stop
            // without running (S-B-33).
            None if self.in_budget && self.budget_cuts() => {
                return K::U(self.reason(self.budget_stop(), cost));
            }
            None => {
                // An effect leaf can still read a settled reply. Its dispatcher checks
                // the stop before opening a new call (S-B-24).
                if !facts.effect
                    && let Err(fault) = self.check_stop()
                {
                    return K::U(self.reason(fault, cost));
                }
                let shared = self.plan.readers[id.index()] > 1;
                let entry_epoch = shared.then(|| self.pass_epoch());
                if let Some(entry_epoch) = entry_epoch {
                    self.pass_memo.ensure_epoch(entry_epoch);
                    let pkey = self.pass_key(key.clone());
                    if let Some(cached) = self.pass_memo.values.get(&pkey).cloned() {
                        self.replay_pass_value(id, &cached);
                        let class = self.rank_class(cached.rank, cost);
                        return self.leaf_outcome(id, cached.value, class);
                    }
                }
                let asks_before = self.asks;
                let occupied_before = self.occupied_reads.len();
                let pending_start = self.pending_reads.len();
                let ((((value, rank), ledger), latest), reusable) = self
                    .with_pending_reads(shared, |this| {
                        this.latest_of(|this| this.measured(|this| this.ranked(id, env)))
                    });
                let store_pass = reusable
                    && entry_epoch.is_some_and(|epoch| self.cacheable_pass_value(&value, epoch));
                let pending = self.take_pending_reads(pending_start, store_pass);
                self.occupied_reads.truncate(occupied_before);
                let committed = ledger.committed;
                if !matches!(&value, Err(fault) if fault.is_stop()) {
                    self.keep(key, value.clone(), ledger, rank);
                } else if store_pass {
                    self.pass_memo_put_value(
                        key,
                        value.clone(),
                        rank,
                        latest,
                        self.asks != asks_before,
                        pending,
                    );
                }
                (value, rank, committed)
            }
        };
        // A leaf can release a physical reservation once the prefix consumes it (S-B-15).
        if cost >= Cost::Finder && !matches!(&value, Err(fault) if fault.is_pending()) {
            self.release_cached_send(committed);
            self.note_occupied(cost, committed);
        }
        let class = self.rank_class(rank, cost);
        self.leaf_outcome(id, value, class)
    }

    fn leaf_outcome(&self, id: NodeId, value: Result<Value, Fault>, class: Cost) -> K {
        match value {
            Ok(value) if value.as_bool() == Some(true) => K::T,
            Ok(value) if value.as_bool() == Some(false) => K::F,
            // Missing model input stays missing as a value. A boolean predicate on that
            // value is false (S-E-3).
            Ok(Value::Missing | Value::Null) if self.policy.ir().node(id).ty == Ty::Bool => K::F,
            Ok(Value::Refused(refusal)) => K::U(self.reason(Fault::refused(&refusal), class)),
            Ok(_) => K::U(self.reason(
                Fault::unsupported(
                    "A condition that is not true or false",
                    "compare the value to give a boolean",
                ),
                class,
            )),
            Err(fault) if fault.is_pending() => K::Pending(fault.wait()),
            Err(fault) => K::U(self.reason(fault, class)),
        }
    }

    /// A child rule's verdict (S-F-21), evaluated inline so its leaves take their places in
    /// the owner's canonical order (S-B-9), in its own `conversation:` frame or the owner's
    /// (S-F-23), and shared through the memo once settled. A member that calls no model is a
    /// signature of a budgeted binding, cut once the budget is exhausted whether it would
    /// compute the verdict or find it in the memo (S-B-33, S-B-34).
    fn child(&mut self, id: NodeId, member: usize) -> K {
        let key = self.key(id, &[]);
        self.member_verdict(id, member, key, None)
    }

    /// A rule call `pi(x)` (S-F-25): the called rule's condition over the frame of `x`, with
    /// its own `conversation:` applied to it, evaluated inline as a child is and shared
    /// through the memo by the frame and the parameters it reads. A section item's message is
    /// built once per scan, so a frame over the same items is the same frame.
    fn call_rule(&mut self, id: NodeId, member: usize, env: &mut Vec<Value>) -> K {
        let argument = self.policy.ir().node(id).children[0];
        if self.plan.has_replacement[argument.index()] {
            self.with_replacement_read(id, env, !self.reading_replacement_source(), |run, env| {
                run.call_rule_in_frame(id, member, env)
            })
        } else {
            self.call_rule_in_frame(id, member, env)
        }
    }

    fn call_rule_in_frame(&mut self, id: NodeId, member: usize, env: &mut Vec<Value>) -> K {
        let argument = self.policy.ir().node(id).children[0];
        let cost = self.policy.ir().facts(id).cost;
        let lowered = &self.policy.lowered()[member];
        let discovers_finder = self
            .plan
            .finder_floor(std::iter::once(lowered.condition).chain(lowered.conversation));
        let value = self.with_finder_prerequisite(discovers_finder, |run| {
            run.with_message_source(true, |run| run.value(argument, env))
        });
        let frame = match value.and_then(|value| self.call_frame(&value)) {
            Ok(frame) => self.scan.frame_index(frame),
            Err(fault) if fault.is_pending() => return K::Pending(fault.wait()),
            Err(fault) => return K::U(self.reason(fault, cost)),
        };
        let mut key = smallvec::smallvec![Key(Value::Int(Int::Small(as_i64(frame))))];
        if self.plan.reads_param[id.index()] {
            key.push(self.parameter_key());
        }
        let timeline = self.timeline_view.take();
        let verdict = self.member_verdict(id, member, self.memo_key(id, key, None), Some(frame));
        self.timeline_view = timeline;
        verdict
    }

    /// The frame a rule call's argument gives (S-F-25): its messages, each section item read
    /// as one message of its section's role, and an item with no content part as none.
    fn call_frame(&self, argument: &Value) -> Result<Arc<[Value]>, Fault> {
        let one = |value: &Value| -> Result<Option<Value>, Fault> {
            let Value::Item(section, index) = value else {
                return match value {
                    Value::Missing | Value::Null => Ok(None),
                    Value::Message(_) | Value::Built(_) => Ok(Some(value.clone())),
                    _ => Err(Fault::unsupported(
                        "A rule call over a value that is not messages",
                        "call the rule over messages or an input-section item",
                    )),
                };
            };
            let Some(Part::Present(data)) = self.input.sections.get(&**section) else {
                return Err(Fault::invalid_input(format!(
                    "the input does not carry {section}"
                )));
            };
            self.scan.item_message(section, *index, || {
                let mut fields = Vec::with_capacity(data.content.len());
                for name in &data.content {
                    if let Value::Text(text) = self.field(value, name)?
                        && !text.text.is_empty()
                    {
                        fields.push((Arc::clone(name), text));
                    }
                }
                Ok(item_message(&data.role, section, *index, &fields)
                    .map(|built| Value::Built(Arc::new(built))))
            })
        };
        let max_messages = self.limits.bounds.max_messages;
        match argument {
            Value::Missing | Value::Null => Ok(Arc::from([])),
            Value::List(items) => {
                let capacity = max_messages
                    .and_then(|limit| usize::try_from(limit).ok())
                    .map_or(items.len(), |limit| items.len().min(limit));
                let mut frame = Vec::with_capacity(capacity);
                for item in items.iter() {
                    if let Some(message) = one(item)? {
                        check_message_count(max_messages, frame.len().saturating_add(1))?;
                        frame.push(message);
                    }
                }
                Ok(Arc::from(frame))
            }
            value => {
                let message = one(value)?;
                check_message_count(max_messages, usize::from(message.is_some()))?;
                Ok(message.into_iter().collect())
            }
        }
    }

    /// A member's verdict, a child's or a called rule's, with its budget. A signature is a
    /// member the budgeted binding's own condition imports that calls no model; members a
    /// signature reads run inside its scope, and a model member's are never held to the
    /// budget (S-B-34). A rule call is not an import, so it is no signature.
    fn member_verdict(
        &mut self,
        id: NodeId,
        member: usize,
        key: MemoKey,
        call: Option<usize>,
    ) -> K {
        let signature = self.meter.is_some()
            && self.member_depth == 0
            && call.is_none()
            && !self.plan.calls_model[member];
        let held = signature || self.in_budget;
        // A signature starts, and a member inside one is read, only while the budget is not
        // exhausted, before any stored verdict is read; one the group settled before keeps
        // its value (S-B-33).
        if held && !self.settled_only && self.budget_cuts() && !self.budget_settled.contains(&key) {
            if signature {
                self.cut.insert(member);
            }
            let cost = self.policy.ir().facts(id).cost;
            return self.member_failure(self.budget_stop(), cost, member);
        }
        let kept = held.then(|| key.clone());
        let outer_budget = self.in_budget;
        self.in_budget |= signature;
        self.member_depth += 1;
        let k = self.outside_capture(|run| {
            let scope = run.begin_conversation_read(member);
            let result = run.child_verdict(id, member, key, call);
            run.end_replacement_read(scope);
            result
        });
        self.member_depth -= 1;
        self.in_budget = outer_budget;
        if let Some(key) = kept
            && !self.settled_only
        {
            match &k {
                K::U(reason) if reason.fault.is_stop() => {
                    if signature
                        && reason.fault.stop_kind
                            == Some(crate::foundation::fault::StopKind::MatchBudget)
                    {
                        self.cut.insert(member);
                    }
                }
                K::Pending(_) => {}
                K::T | K::F | K::U(_) => {
                    self.budget_settled.insert(key);
                }
            }
        }
        k
    }

    fn known_child_verdict(
        &mut self,
        cost: Cost,
        value: Result<Value, Fault>,
        unread_frame: Option<(usize, Option<usize>)>,
    ) -> K {
        if let Err(fault) = self.check_stop() {
            return K::U(self.reason(fault, cost));
        }
        if let Some((member, call)) = unread_frame {
            let outer_frame = self.frame;
            let entered = match call {
                None => self.enter_frame(member),
                Some(frame) => self.enter_call_frame(member, frame),
            };
            if entered.is_ok() {
                self.count_frame();
            }
            self.frame = outer_frame;
        }
        match value {
            Ok(Value::Bool(true)) => K::T,
            Ok(_) => K::F,
            Err(fault) => K::U(self.reason(fault, cost)),
        }
    }

    fn child_verdict(&mut self, id: NodeId, member: usize, key: MemoKey, call: Option<usize>) -> K {
        let cost = self.policy.ir().facts(id).cost;
        let local = call.is_some() && self.capture_reads.is_some();
        let counts_chars = self.counts_chars();
        let count_first = counts_chars && !self.budget_settled.contains(&key);
        let known = match self.cached(&key) {
            // A memo read can release a previously sent request at the prefix (S-B-15).
            Some(kept) => {
                if kept.ledger.asked {
                    let committed = kept.ledger.committed;
                    self.note_occupied(cost, committed);
                    if !self.no_effects {
                        self.release_cached_send(committed);
                    }
                }
                Some(kept.value)
            }
            None if !local && self.accepts_shared_memo() => self.shared_child_verdict(&key),
            None => None,
        };
        if let Some(value) = known {
            let unread_frame = count_first.then_some((member, call));
            return self.known_child_verdict(cost, value, unread_frame);
        }
        if counts_chars && let Err(fault) = self.check_stop() {
            return self.member_failure(fault, cost, member);
        }
        let outer_frame = self.frame;
        let entered = match call {
            None => self.enter_frame(member),
            Some(frame) => self.enter_call_frame(member, frame),
        };
        match entered {
            Ok(()) => {}
            Err(fault) if fault.is_pending() => {
                self.frame = outer_frame;
                return K::Pending(fault.wait());
            }
            Err(fault) => {
                self.frame = outer_frame;
                return self.member_failure(fault, cost, member);
            }
        }
        if counts_chars {
            self.count_frame();
        }
        let share = self.accepts_shared_memo();
        let mut env = Vec::new();
        let root = self.policy.lowered()[member].condition;
        let mut ledger = self.child_ledgers.remove(&key).unwrap_or_default();
        ledger.chars_dropped = 0;
        ledger.speculative = self.unsettled;
        self.ledgers.push(ledger);
        let base = self.path.len();
        let occupied_before = self.occupied_reads.len();
        let mut k = self.truth(root, &mut env);
        self.occupied_reads.truncate(occupied_before);
        let ledger = self.pop_ledger();
        self.frame = outer_frame;
        if self.settled_only {
            // A read over settled values asks nothing: the member keeps its ledger.
            self.child_ledgers.insert(key, ledger);
            return k;
        }
        // A stored error keeps the class and the path below the member of the read that met
        // it (S-B-6).
        let value = match &mut k {
            K::T | K::F => Ok(Value::Bool(matches!(k, K::T))),
            K::U(reason) if !reason.fault.is_stop() => {
                self.attribute_member_failure(reason, member);
                Err(Self::fault_of(reason, base))
            }
            K::U(_) | K::Pending(_) => {
                if let K::U(reason) = &mut k {
                    self.attribute_member_failure(reason, member);
                }
                self.child_ledgers.insert(key, ledger);
                return k;
            }
        };
        let application = matches!(&value, Err(fault) if fault.application.is_some());
        if ledger.asked || local || application || !share {
            if ledger.asked {
                self.note_occupied(cost, ledger.committed);
            }
            let rank = match &value {
                Err(fault) => fault.origin.unwrap_or(cost),
                Ok(_) => cost,
            };
            self.keep(key, value, ledger, rank);
        } else if !self.no_effects {
            self.scan
                .memo_put(self.fault_order, key, value, ledger.chars_dropped);
        }
        k
    }

    fn member_failure(&self, fault: Fault, cost: Cost, member: usize) -> K {
        let mut reason = self.reason(fault, cost);
        self.attribute_member_failure(&mut reason, member);
        K::U(reason)
    }

    /// Stamp before memoizing the member's error, so a later reader keeps its origin.
    fn attribute_member_failure(&self, reason: &mut Arc<Reason>, member: usize) {
        if self.scan.trace_rule_failures && reason.fault.rule_origin.is_none() {
            let index = u32::try_from(member + 1).expect("declaration index fits u32");
            Arc::make_mut(reason).fault.rule_origin = std::num::NonZeroU32::new(index);
        }
    }

    // ----- Captures (S-C-33 to S-C-37) -----------------------------------------------------

    /// A capture's existential: the condition under each kept candidate in S-C-34's order,
    /// then with no value captured and with a failed source if there was one (S-C-34).
    /// Past the bound, add an unknown `size_limit` operand (S-C-35).
    fn exists(&mut self, id: NodeId, env: &mut Vec<Value>) -> K {
        let body = self.policy.ir().node(id).children[0];
        let failed = |this: &Self, fault: Fault| {
            if fault.is_pending() {
                K::Pending(fault.wait())
            } else {
                K::U(this.reason(fault, this.policy.ir().facts(id).cost))
            }
        };
        let mut walk = CandidateWalk::default();
        // Reserve the `Op::Exists` binder slot so outer binder indices stay aligned and
        // `candidates` can recognize expressions that read the not-yet-bound capture.
        env.push(Value::Missing);
        let unbound = env.len() - 1;
        let saved_path = self.path.len();
        let mut seen = HashSet::new();
        let collected = self.candidates(body, env, unbound, &mut seen, &mut walk);
        env.truncate(unbound);
        self.path.truncate(saved_path);
        if let Err(fault) = collected {
            return failed(self, fault);
        }
        // The candidates' pattern passes end like any search at a stop (S-H-33); a witness
        // read after the verdict reads what settled, as `compute` does.
        if !self.settled_only
            && let Some(stop) = self.watch.stopped()
        {
            return failed(self, stop);
        }
        let mut distinct: Vec<(Order, Text)> = walk.found.into_values().collect();
        distinct.sort_by_key(|candidate| candidate.0);
        let bound = self.limits.max_comprehension_size.unwrap_or(usize::MAX);
        let over = distinct.len() > bound;
        distinct.truncate(bound);
        // The reference prefilter (PM-28, S-C-34) skips a candidate no use site's text
        // contains, after the bound and order are taken.
        let kept = match self.plan.capture_proofs.get(&id) {
            Some(proof) if !distinct.is_empty() => match self.prefilter(proof, env, &distinct) {
                Ok(kept) => kept,
                Err(fault) => return failed(self, fault),
            },
            _ => None,
        };
        // The case with no value captured runs only when the condition can hold in it
        // (`Plan::unbound_may_hold`), as Quarry's `_unbound_run_may_match` says.
        let unbound = self.plan.unbound_may_hold.contains(&id).then_some(Ok(None));
        let candidates = distinct
            .into_iter()
            .map(|(_, text)| Ok(Some(text)))
            .chain(unbound)
            .chain(walk.fault.map(|fault| Err(CaptureFault(fault))))
            .enumerate()
            .filter(|(index, _)| {
                kept.as_ref()
                    .is_none_or(|kept| kept.get(*index) != Some(&false))
            });
        self.candidate_fold(body, candidates, over, env)
    }

    /// The condition `body` under each candidate in order, under the ceiling: the first that
    /// holds decides, and one whose call is pending holds back the later ones.
    fn candidate_fold(
        &mut self,
        body: NodeId,
        candidates: impl IntoIterator<Item = (usize, Result<Option<Text>, CaptureFault>)>,
        over: bool,
        env: &mut Vec<Value>,
    ) -> K {
        let mut unknown: Option<Arc<Reason>> = None;
        for (index, candidate) in candidates {
            self.path
                .push(u32::try_from(index).expect("candidates fit u32"));
            let (candidate, fault) = match candidate {
                Ok(text) => (text, None),
                Err(fault) => (None, Some(fault)),
            };
            env.push(candidate.clone().map_or(Value::Missing, Value::Text));
            let saved = self.capture.replace(candidate.clone());
            let saved_fault = std::mem::replace(&mut self.capture_fault, fault);
            let saved_slot = self.capture_slot.replace(env.len() - 1);
            let k = self.after_unknown(unknown.is_some(), |run| run.truth(body, env));
            if matches!(k, K::T) {
                self.witness = self.witness_of(body, env);
                self.decided = Some(candidate.clone());
                self.captured = candidate
                    .as_ref()
                    .map(|text| Arc::clone(text.text.as_arc()));
            }
            self.capture_slot = saved_slot;
            self.capture_fault = saved_fault;
            self.capture = saved;
            env.pop();
            self.path.pop();
            match k {
                K::T => return K::T,
                K::F => {}
                K::U(reason) => {
                    // S-B-6 keeps the first operand at equal rank.
                    if unknown
                        .as_ref()
                        .is_none_or(|known| !known.dominates(&reason))
                    {
                        unknown = Some(reason);
                    }
                }
                // A call of this candidate is pending: later candidates cannot settle first.
                K::Pending(class) => return K::Pending(class),
            }
        }
        if over {
            let size = self.reason(
                Fault::error(
                    FailureType::SizeLimit,
                    "the capture has more candidates than max_comprehension_items",
                )
                .with_reason(FaultReason::MaxComprehensionSize),
                Cost::Pure,
            );
            if unknown.as_ref().is_none_or(|known| !known.dominates(&size)) {
                unknown = Some(size);
            }
        }
        unknown.map_or(K::F, K::U)
    }

    /// Which of `candidates` some use site of `proof` can hold (PM-28): one literal-set pass
    /// over every text the use sites read, one search per text (S-B-31). `None`
    /// keeps every candidate: a use site's text did not read, so the pass proves nothing.
    fn prefilter(
        &mut self,
        proof: &Proof,
        env: &mut Vec<Value>,
        candidates: &[(Order, Text)],
    ) -> Result<Option<Vec<bool>>, Fault> {
        let mut texts = Vec::new();
        let mut positions = self
            .capture_reads
            .as_ref()
            .is_some_and(|reads| !reads.atoms.is_empty())
            .then(HashMap::new);
        // The captured value's binder, which no text a proof names reads.
        env.push(Value::Missing);
        let read = self.proof_texts(proof, env, &mut texts, &mut positions, None);
        env.pop();
        if !read {
            return Ok(None);
        }
        let needles: Vec<&str> = candidates.iter().map(|(_, text)| &*text.text).collect();
        let automaton = aho_corasick::AhoCorasick::new(&needles)
            .expect("a literal set of candidate texts builds");
        let mut kept = vec![false; needles.len()];
        let mut left = needles.len();
        for text in &texts {
            self.search(text.text.len(), || {
                literal::needles(
                    &automaton,
                    text.text.as_bytes(),
                    &mut 0,
                    &mut kept,
                    &mut left,
                )
            })?
            .expect("search propagates interruption");
            if left == 0 {
                break;
            }
        }
        if left > 0
            && let (Some(reads), Some(positions)) = (&mut self.capture_reads, positions)
        {
            for (node, at) in positions {
                let read = reads.positions.entry(node).or_default();
                for position in at {
                    read.entry(position).or_insert(false);
                }
            }
        }
        Ok(Some(kept))
    }

    /// Collects into `out` the texts the use sites of `proof` read under `env`; false when one
    /// does not read.
    fn proof_texts(
        &mut self,
        proof: &Proof,
        env: &mut Vec<Value>,
        out: &mut Vec<Text>,
        positions: &mut Option<HashMap<NodeId, Vec<usize>>>,
        position: Option<usize>,
    ) -> bool {
        match proof {
            Proof::Use(node) => {
                let haystack = self.policy.ir().node(*node).children[0];
                match self
                    .value(haystack, env)
                    .and_then(|value| self.texts_of(&value))
                {
                    Ok(texts) => {
                        if let (Some(positions), Some(at)) = (&mut *positions, position) {
                            positions.entry(*node).or_default().push(at);
                        }
                        out.extend(texts);
                        true
                    }
                    Err(_) => false,
                }
            }
            Proof::Every(proofs) => proofs
                .iter()
                .all(|proof| self.proof_texts(proof, env, out, positions, position)),
            Proof::Over(collection, body) => {
                let Ok(items) = self.value(*collection, env).and_then(|value| items(&value)) else {
                    return false;
                };
                for item in items.iter() {
                    let at = positions.as_ref().and_then(|_| self.step_position(item));
                    env.push(item.clone());
                    let read = self.proof_texts(body, env, out, positions, at);
                    env.pop();
                    if !read {
                        return false;
                    }
                }
                true
            }
        }
    }

    /// Whether `id`, read with `env_len` binders, reads the capture's binder at `unbound`,
    /// which holds no value while the candidates are collected.
    fn reads_unbound(&self, id: NodeId, env_len: usize, unbound: usize) -> bool {
        self.policy.ir().facts(id).free.iter().any(|&depth| {
            env_len
                .checked_sub(1 + depth as usize)
                .is_none_or(|slot| slot == unbound)
        })
    }

    fn reads_capture_value(&self, id: NodeId, env_len: usize) -> bool {
        if self.plan.reads_capture[id.index()] {
            return true;
        }
        self.capture_slot.is_some_and(|slot| {
            self.policy
                .ir()
                .facts(id)
                .free
                .iter()
                .any(|&depth| env_len.checked_sub(1 + depth as usize) == Some(slot))
        })
    }

    /// Collects the candidates of every bind site under `id` (S-C-34), each distinct value
    /// once with its earliest order key: event position, the field value's order in its
    /// item, match start and end. A comprehension is walked item by item over the collection
    /// under its filters, so an item whose filter test fails is skipped and one whose test is
    /// unknown still offers its candidates (S-C-7).
    fn candidates(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
        unbound: usize,
        seen: &mut HashSet<NodeId>,
        walk: &mut CandidateWalk,
    ) -> Result<(), Fault> {
        if !self.plan.reads_capture[id.index()] || !seen.insert(id) {
            return Ok(());
        }
        let policy = self.policy;
        let node = policy.ir().node(id);
        match &node.op {
            Op::Capture(pattern) => self.capture_candidates(id, *pattern, env, unbound, walk),
            Op::Quantifier(_) | Op::Filter | Op::Map => {
                // The collection under its filters, outermost last.
                let mut filters = Vec::new();
                let mut collection = node.children[0];
                while matches!(policy.ir().node(collection).op, Op::Filter) {
                    let filter = policy.ir().node(collection);
                    filters.push(filter.children[1]);
                    collection = filter.children[0];
                }
                self.path.push(0);
                self.candidates(collection, env, unbound, seen, walk)?;
                let body_reads_capture = filters
                    .iter()
                    .chain(&node.children[1..])
                    .any(|child| self.plan.reads_capture[child.index()]);
                if !body_reads_capture || self.reads_unbound(collection, env.len(), unbound) {
                    self.path.pop();
                    return Ok(());
                }
                let items = self.value(collection, env).and_then(|value| items(&value));
                let items = match items {
                    Ok(items) => {
                        self.path.pop();
                        items
                    }
                    Err(fault) => {
                        let outcome = self.candidate_fault(fault, collection, walk);
                        self.path.pop();
                        return outcome;
                    }
                };
                for (item_index, item) in items.iter().enumerate() {
                    env.push(item.clone());
                    self.path
                        .push(u32::try_from(item_index).expect("items fit u32"));
                    let mut inner_seen = HashSet::new();
                    let mut kept = true;
                    for (filter_index, test) in filters.iter().rev().enumerate() {
                        self.path
                            .push(u32::try_from(filter_index + 1).expect("filters fit u32"));
                        self.candidates(*test, env, unbound, &mut inner_seen, walk)?;
                        if !self.plan.reads_capture[test.index()]
                            && !self.reads_unbound(*test, env.len(), unbound)
                        {
                            match self.truth(*test, env) {
                                K::F => {
                                    kept = false;
                                    self.path.pop();
                                    break;
                                }
                                K::U(reason) if candidate_stop(&reason.fault) => {
                                    return Err(reason.fault.clone());
                                }
                                K::Pending(class) => return Err(Fault::suspended(class)),
                                _ => {}
                            }
                        }
                        self.path.pop();
                    }
                    if kept {
                        for (child_index, child) in node.children[1..].iter().enumerate() {
                            self.path.push(
                                u32::try_from(filters.len() + 1 + child_index)
                                    .expect("children fit u32"),
                            );
                            self.candidates(*child, env, unbound, &mut inner_seen, walk)?;
                            self.path.pop();
                        }
                    }
                    self.path.pop();
                    env.pop();
                }
                Ok(())
            }
            _ => {
                for (index, child) in node.children.iter().enumerate() {
                    self.path
                        .push(u32::try_from(index).expect("children fit u32"));
                    self.candidates(*child, env, unbound, seen, walk)?;
                    self.path.pop();
                }
                Ok(())
            }
        }
    }

    fn capture_candidates(
        &mut self,
        id: NodeId,
        pattern: crate::foundation::ir::PatternId,
        env: &mut Vec<Value>,
        unbound: usize,
        walk: &mut CandidateWalk,
    ) -> Result<(), Fault> {
        let policy = self.policy;
        let source = policy.ir().node(id).children[0];
        if self.reads_unbound(source, env.len(), unbound) {
            return Ok(());
        }
        let value = match self.value(source, env) {
            Ok(value) => value,
            Err(fault) => return self.candidate_fault(fault, source, walk),
        };
        let texts = match self.texts_of(&value) {
            Ok(texts) => texts,
            Err(fault) => return self.candidate_fault(fault, source, walk),
        };
        self.check_stop()?;
        for (order, text) in texts.iter().enumerate() {
            let event = self.event_of(&text.place);
            let job = self.job(text.text.as_arc());
            let found = self.search(text.text.len(), || {
                policy.bank().sequence(&job, pattern, &text.text, None)
            })?;
            for (start, end) in found {
                let key = (event, id.index(), order, start, end);
                let matched: Arc<str> = Arc::from(&text.text[start..end]);
                match walk.found.get(&matched) {
                    Some((earliest, _)) if *earliest <= key => {}
                    _ => {
                        let candidate = Text {
                            text: Arc::clone(&matched).into(),
                            place: text.place.clone(),
                        };
                        walk.found.insert(matched, (key, candidate));
                    }
                }
            }
        }
        Ok(())
    }

    fn candidate_fault(
        &self,
        fault: Fault,
        source: NodeId,
        walk: &mut CandidateWalk,
    ) -> Result<(), Fault> {
        if candidate_stop(&fault) {
            return Err(fault);
        }
        // The extra candidate reads the failing sources in the ordinary body fold.
        // A direct read of its unknown capture value takes the dominant source fault.
        if !fault.is_stop() {
            let reason = self.reason(fault, self.policy.ir().facts(source).cost);
            if walk
                .fault
                .as_ref()
                .is_none_or(|known| !known.dominates(&reason))
            {
                walk.fault = Some(reason);
            }
        }
        Ok(())
    }

    fn event_of(&self, place: &Place) -> usize {
        match (place, &self.input.chat) {
            (Place::Message(index), Part::Present(chat)) => chat.messages[*index].event,
            (
                Place::Call(index)
                | Place::CallField(index, _)
                | Place::CallArraySlice(index, ..)
                | Place::CallItems(index, _),
                Part::Present(chat),
            ) => chat.calls[*index].event,
            (
                Place::CutArgument(cut, ..) | Place::CutArgumentItems(cut, _),
                Part::Present(chat),
            ) => chat.calls[cut.call].event,
            (Place::Item(section, index) | Place::ItemField(section, index, _), _) => {
                self.input
                    .section_offsets
                    .get(&**section)
                    .copied()
                    .unwrap_or(0)
                    + index
            }
            _ => 0,
        }
    }

    // ----- The match budget (S-B-31 to S-B-36) ---------------------------------------------

    /// The binding's deadline or the scan's cancellation before opening work (S-B-24).
    /// Reading a witness is never stopped.
    fn check_stop(&self) -> Result<(), Fault> {
        if self.settled_only {
            return Ok(());
        }
        self.watch.stopped().map_or(Ok(()), Err)
    }

    /// Whether the budgeted group's enforcing meter is exhausted (S-B-33).
    fn budget_cuts(&self) -> bool {
        self.meter.as_ref().is_some_and(MatchMeter::cuts)
    }

    /// Shared evaluation results could skip a binding's own search reservations.
    fn accepts_shared_memo(&self) -> bool {
        self.meter.is_none()
    }

    /// The stop an exhausted enforcing budget gives (S-B-33).
    fn budget_stop(&self) -> Fault {
        self.effects.match_budget_exhausted();
        Fault::stop(
            crate::foundation::fault::StopKind::MatchBudget,
            "the match budget is exhausted",
        )
    }

    /// Whether a member read now counts the messages it reads toward the budget (S-B-34).
    fn counts_chars(&self) -> bool {
        self.in_budget && !self.settled_only && self.meter.is_some()
    }

    /// Counts the current frame's message content toward the budget, once (S-B-34).
    fn count_frame(&mut self) {
        let frame = self.frame;
        if let Some(mut meter) = self.meter.take() {
            meter.count_frame(frame, || self.frame_chars(frame));
            self.meter = Some(meter);
        }
    }

    /// Charge the requested haystack before reading or computing the answer.
    fn search<T>(&mut self, bytes: usize, f: impl FnOnce() -> T) -> Result<T, Fault> {
        self.check_stop()?;
        if self.counts_chars()
            && let Some(meter) = &mut self.meter
            && !meter.reserve(bytes)
        {
            return Err(self.budget_stop());
        }
        let value = f();
        self.searched()?;
        Ok(value)
    }

    /// A search the binding's stop interrupted gave a partial answer: the call takes the
    /// stop in its place (S-H-33).
    fn searched(&self) -> Result<(), Fault> {
        if interrupt::take_interrupted() {
            return Err(self
                .watch
                .stopped()
                .expect("a search is interrupted only once the binding's stop has come"));
        }
        Ok(())
    }

    /// The code points of message content in `frame` (`None`: the scanned conversation),
    /// skipping a message no rule can read (S-B-34).
    fn frame_chars(&self, frame: Option<usize>) -> usize {
        let items = match frame {
            Some(index) => self.scan.frame(index),
            None => match self.chat() {
                Ok(chat) => Arc::clone(&chat.views.messages),
                Err(_) => return 0,
            },
        };
        items
            .iter()
            .map(|item| match self.field(item, "content") {
                Ok(Value::Text(text)) => text.text.chars().count(),
                _ => 0,
            })
            .sum()
    }

    /// Ends the innermost computation in progress.
    fn pop_ledger(&mut self) -> Ledger {
        self.ledgers.pop().expect("a computation is open")
    }

    /// Runs `compute` as one memoized computation and returns its value and call ledger.
    fn measured<T>(&mut self, compute: impl FnOnce(&mut Self) -> T) -> (T, Ledger) {
        self.ledgers.push(Ledger {
            speculative: self.unsettled,
            ..Ledger::default()
        });
        let value = compute(self);
        (value, self.pop_ledger())
    }

    /// The binding cache's value of `key` and the rank of the reads that gave it; a value that
    /// asked for a call makes the computations in progress ask too. An entry is settled, so
    /// it is read under every ceiling (S-B-10).
    fn cached(&mut self, key: &MemoKey) -> Option<CachedRead> {
        let kept = self.cache.get(key)?;
        let value = match &kept.value {
            Ok(value) => Ok(value.clone()),
            Err(fault) => Err(Fault::clone(fault)),
        };
        let found = CachedRead {
            value,
            rank: kept.rank,
            ledger: kept.ledger,
        };
        self.note_latest(kept.seq);
        self.rank = self.rank.max(found.rank);
        let ledger = found.ledger;
        self.note_committed(ledger.committed);
        if ledger.asked && !self.settled_only {
            for ledger in &mut self.ledgers {
                ledger.asked = true;
            }
            self.read_call(ledger.answered);
        }
        self.record_drops(ledger.chars_dropped);
        Some(found)
    }

    /// Keeps `value` for the binding, with the rank of the reads that gave it. A value that
    /// rests on a call is settled: an answer is read only while no call before it is
    /// unsettled, and a read past an unsettled one reads only kept values (S-B-12).
    fn keep(&mut self, key: MemoKey, value: Result<Value, Fault>, ledger: Ledger, rank: Cost) {
        debug_assert!(
            !value.as_ref().is_err_and(Fault::is_stop),
            "a stop is never stored"
        );
        self.seq = self
            .seq
            .checked_add(1)
            .expect("a binding settles fewer than 2^32 entries");
        let seq = self.seq;
        self.note_latest(seq);
        self.cache.insert(
            key,
            Kept {
                value: value.map_err(Box::new),
                ledger,
                rank,
                seq,
            },
        );
    }

    /// The child's shared memo entry, if it may be read under the ceiling: another
    /// binding's entry may rest on calls of its node's class, whose answers this rule's sends
    /// must not depend on (S-B-16).
    fn shared_child_verdict(&mut self, key: &MemoKey) -> Option<Result<Value, Fault>> {
        if self.below_class(key.node) {
            return None;
        }
        let found = self.scan.memo_get(self.fault_order, key)?;
        self.memo_children.insert(key.clone());
        self.record_drops(found.chars_dropped);
        Some(found.value)
    }

    /// Whether part `id` is read under a ceiling cheaper than its class (S-B-10).
    fn below_class(&self, id: NodeId) -> bool {
        self.ceiling < self.plan.schedule.levels[id.index()]
    }

    /// The value of `id` with the dearest own class among the reads that gave it (S-B-6).
    fn ranked(&mut self, id: NodeId, env: &mut Vec<Value>) -> (Result<Value, Fault>, Cost) {
        let outer = std::mem::replace(&mut self.rank, Cost::Pure);
        let value = self.value(id, env);
        let rank = self.rank;
        self.rank = outer.max(rank);
        (value, rank)
    }

    // ----- Values --------------------------------------------------------------------------

    fn memoized(&self, id: NodeId) -> bool {
        self.plan.memo_value[id.index()] || self.traced_indexes.contains(&id)
    }

    /// The value of `id` under `env`.
    fn value(&mut self, id: NodeId, env: &mut Vec<Value>) -> Result<Value, Fault> {
        let value = self.projectable_value(id, env)?;
        let value = self.materialized(value);
        if self.replacement_reads.is_some() {
            let reader = self.bound_replacement_reader(id, env.len());
            self.reach_replacement(&value, reader)?;
        }
        Ok(value)
    }

    fn projectable_value(&mut self, id: NodeId, env: &mut Vec<Value>) -> Result<Value, Fault> {
        *self.metrics.visits.nodes.get_mut() += 1;
        if let Some(literal) = self.plan.literals[id.index()].as_deref() {
            self.searched().map_err(|mut fault| {
                fault.attribute(Cost::Pure);
                fault
            })?;
            return Ok(literal.clone());
        }
        let name = match &self.policy.ir().node(id).op {
            Op::Call("compiler_form:union") => "union() spans",
            Op::Call("compiler_form:outermost") => "outermost() spans",
            Op::Model {
                alias,
                operation: "compiler_form:model.spans",
            } if self.finder_spans_like_strings(alias) => "model().spans() spans",
            _ => return self.span_source_value(id, env),
        };
        let (value, rank) = self.with_rank(self.policy.ir().own_cost(id), |run| {
            let value = run.span_source_value(id, env)?;
            if let Value::List(spans) = &value {
                run.bound_spans(spans.len(), || name.to_owned())?;
            }
            Ok(value)
        });
        self.rank = self.rank.max(rank);
        value
    }

    /// Evaluates a pure/local node under `settled_only`, caching shared results within the
    /// active pass epoch and restoring rank and settlement sequence on hits.
    fn settled_only_value(
        &mut self,
        id: NodeId,
        key: MemoKey,
        env: &mut Vec<Value>,
        cacheable: bool,
    ) -> Result<Value, Fault> {
        if !cacheable {
            if self.pass_memo.has_current() || self.tracking_fold_reads() {
                let epoch = self.pass_epoch();
                self.pass_memo.ensure_epoch(epoch);
            }
            let (value, rank) = self.computed(id, env);
            self.rank = self.rank.max(rank);
            return value;
        }
        if let Some(value) = self.pass_memo_get_value(&key, self.pass_epoch()) {
            return value;
        }
        let asks_before = self.asks;
        let ((value, rank), latest) = self.latest_of(|this| this.computed(id, env));
        self.rank = self.rank.max(rank);
        self.pass_memo_put_value(
            key,
            value.clone(),
            rank,
            latest,
            self.asks != asks_before,
            None,
        );
        value
    }

    fn pass_memo_get_value(
        &mut self,
        key: &MemoKey,
        epoch: PassEpoch,
    ) -> Option<Result<Value, Fault>> {
        self.pass_memo.ensure_epoch(epoch);
        if self.pass_memo.values.is_empty() {
            return None;
        }
        let pkey = self.pass_key(key.clone());
        let cached = self.pass_memo.values.get(&pkey).cloned()?;
        self.replay_pass_value(key.node, &cached);
        Some(cached.value)
    }

    fn replay_pass_value(&mut self, id: NodeId, cached: &PassValue) {
        if cached.asked {
            self.note_ask();
        }
        self.rank = self.rank.max(cached.rank);
        self.note_latest(cached.latest);
        self.replay_pending_reads(id, cached.pending.as_deref());
    }

    fn pass_memo_put_value(
        &mut self,
        key: MemoKey,
        value: Result<Value, Fault>,
        rank: Cost,
        latest: u32,
        asked: bool,
        pending: Option<Arc<[PendingAdmission]>>,
    ) {
        let epoch = self.pass_epoch();
        self.pass_memo.ensure_epoch(epoch);
        let pkey = self.pass_key(key);
        self.pass_memo.values.insert(
            pkey,
            PassValue {
                value,
                rank,
                latest,
                asked,
                pending,
            },
        );
        self.account_pass_memo();
    }

    fn open_shared_value(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
    ) -> Option<Result<Value, Fault>> {
        let open_shared = self.plan.readers[id.index()] > 1 && {
            let node = self.policy.ir().node(id);
            !node.children.is_empty()
                && !matches!(
                    (&node.op, &self.policy.ir().node(node.children[0]).op),
                    (Op::Field(name), Op::Var(_)) if name != "arguments"
                )
        };
        if !self.plan.hoisted[id.index()] && !open_shared {
            return None;
        }
        let key = self.key(id, env);
        if let Some(kept) = self.cached(&key) {
            return Some(kept.value);
        }
        if self.settled_only {
            return Some(self.settled_only_value(id, key, env, true));
        }
        let entry_epoch = open_shared.then(|| self.pass_epoch());
        if let Some(epoch) = entry_epoch
            && let Some(value) = self.pass_memo_get_value(&key, epoch)
        {
            return Some(value);
        }
        let asks_before = self.asks;
        let pending_start = self.pending_reads.len();
        let ((((value, rank), ledger), latest), reusable) = self
            .with_pending_reads(open_shared, |this| {
                this.latest_of(|this| this.measured(|this| this.computed(id, env)))
            });
        let store_pass =
            reusable && entry_epoch.is_some_and(|epoch| self.cacheable_pass_value(&value, epoch));
        let pending = self.take_pending_reads(pending_start, store_pass);
        self.rank = self.rank.max(rank);
        if !matches!(&value, Err(fault) if fault.is_stop()) {
            self.keep(key, value.clone(), ledger, rank);
        } else if store_pass {
            self.pass_memo_put_value(
                key,
                value.clone(),
                rank,
                latest,
                self.asks != asks_before,
                pending,
            );
        }
        Some(value)
    }

    /// A constructed message owns the identity used by the prepared-request cache.
    /// Keep that identity when a speculative walk revisits its input in this binding.
    fn reuses_speculative_message(&self, id: NodeId) -> bool {
        self.unsettled
            && self.unsettled_wait.kind() == Some(Cost::Paid)
            && matches!(
                self.policy.ir().node(id).op,
                Op::Call("compiler_form:message")
            )
            && !self.spare
            && !self.settled_only
            && !self.no_effects
            && self.replacement_reads.is_none()
            && self.decision.is_none()
            && !self.tracking_fold_reads()
            && !self.plan.hoisted[id.index()]
            && self.plan.readers[id.index()] == 1
            && !self.policy.ir().facts(id).effect
    }

    fn reused_speculative_message(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let key = self.key(id, env);
        if let Some(kept) = self.cached(&key) {
            return kept.value;
        }
        let ((value, rank), ledger) = self.measured(|run| run.computed(id, env));
        self.rank = self.rank.max(rank);
        if value.is_ok() && !ledger.asked {
            self.keep(key, value.clone(), ledger, rank);
        }
        value
    }

    /// Materialized and streaming readers share the memoized source value. A union or
    /// pattern finder consumed by a span operation can defer its materialization limit.
    #[expect(
        clippy::too_many_lines,
        reason = "one source read owns its cache policy, accounting and effect replay"
    )]
    fn span_source_value(&mut self, id: NodeId, env: &mut Vec<Value>) -> Result<Value, Fault> {
        // A bounded split that restarts the walk keeps its result in this binding, so the
        // cheaper walk can read it. The whole split has a different key and may read more.
        let restarts_with_bound = self.plan.bounded_splits[id.index()]
            .as_ref()
            .is_some_and(|split| split.restarts);
        let memoized = self.memoized(id);
        if !restarts_with_bound && !memoized && self.reuses_speculative_message(id) {
            return self.reused_speculative_message(id, env);
        }
        if restarts_with_bound || memoized {
            let key = self.key(id, env);
            // A finder walk below the node's class keeps its own value (S-B-10). The
            // local pass of a flow without finders can still share a collection that
            // settled without asking for an effect.
            let early = self.below_class(id);
            let share = !early && !restarts_with_bound && self.accepts_shared_memo();
            let known = self.cached(&key).map(|kept| kept.value).or_else(|| {
                if !share {
                    return None;
                }
                let found = self.scan.memo_get(self.fault_order, &key);
                found.map(|found| {
                    self.rank = self.rank.max(self.policy.ir().facts(id).cost);
                    self.record_drops(found.chars_dropped);
                    found.value
                })
            });
            if let Some(value) = known {
                if key.selected_shape {
                    self.check_stop()?;
                }
                return value;
            }
            if self.settled_only {
                // A selected source's settled value owns the mask used in the verdict.
                if key.selected_shape {
                    return Err(Self::unsettled());
                }
                // Reading a witness never starts an effect (S-B-11).
                if self.policy.ir().facts(id).effect && !self.projects_model_reply(id) {
                    return Err(Self::unsettled());
                }
                let cacheable = self.plan.hoisted[id.index()] || self.plan.readers[id.index()] > 1;
                return self.settled_only_value(id, key, env, cacheable);
            }
            // Another binding may be computing the entry: its result is waited for, or, when
            // it ends without one (a stop, a pending call, or calls asked), computed here. An
            // effect node asks this binding's effects, which share the call by its key, so it
            // is kept for the binding alone.
            let starter = if !share
                || self.policy.ir().facts(id).effect
                    && matches!(
                        self.policy.ir().node(id).op,
                        Op::Model { .. } | Op::Transform(_) | Op::Call(_)
                    ) {
                Err(None)
            } else {
                self.scan.memo_start(self.fault_order, &key, &self.watch)
            };
            if let Err(Some(found)) = starter {
                self.check_stop()?;
                self.rank = self.rank.max(self.policy.ir().facts(id).cost);
                self.record_drops(found.chars_dropped);
                return found.value;
            }
            let shared = self.plan.readers[id.index()] > 1;
            let entry_epoch = shared.then(|| self.pass_epoch());
            if let Some(epoch) = entry_epoch
                && let Some(value) = self.pass_memo_get_value(&key, epoch)
            {
                return value;
            }
            let asks_before = self.asks;
            let pending_start = self.pending_reads.len();
            let ((((value, rank), ledger), latest), reusable) = self
                .with_pending_reads(shared, |this| {
                    this.latest_of(|this| this.measured(|this| this.computed(id, env)))
                });
            let store_pass = reusable
                && entry_epoch.is_some_and(|epoch| self.cacheable_pass_value(&value, epoch));
            let pending = self.take_pending_reads(pending_start, store_pass);
            self.rank = self.rank.max(rank);
            // A size-limit fault names the list as the current rule writes it. A registered
            // callback's exception belongs to the binding that reached the callback.
            let binding_only = matches!(&value, Err(fault)
                if fault.failure_type == FailureType::SizeLimit || fault.application.is_some());
            if !matches!(&value, Err(fault) if fault.is_stop()) {
                if ledger.asked || binding_only {
                    self.keep(key, value.clone(), ledger, rank);
                } else if let Ok(starter) = starter {
                    starter.complete(
                        self.scan,
                        key,
                        Memoized {
                            value: value.clone(),
                            chars_dropped: ledger.chars_dropped,
                        },
                    );
                } else {
                    // A value without a shared entry is kept for the binding's later rounds.
                    self.keep(key, value.clone(), ledger, rank);
                }
            } else if store_pass {
                self.pass_memo_put_value(
                    key,
                    value.clone(),
                    rank,
                    latest,
                    self.asks != asks_before,
                    pending,
                );
            }
            return value;
        }
        if let Some(value) = self.open_shared_value(id, env) {
            return value;
        }
        self.compute(id, env)
    }

    fn bool_of(&mut self, id: NodeId, env: &mut Vec<Value>) -> Result<Value, Fault> {
        let base = self.path.len();
        match self.truth(id, env) {
            K::T => Ok(Value::Bool(true)),
            K::F => Ok(Value::Bool(false)),
            K::U(reason) => Err(Self::fault_of(&reason, base)),
            // Only while a witness is read: a part whose leaves never ran has no value.
            K::Pending(_) if self.settled_only => Err(Self::unsettled()),
            K::Pending(class) => Err(Fault::suspended(class)),
        }
    }

    /// The value of node `id` computed, its reads' rank added to the computation in progress.
    fn compute(&mut self, id: NodeId, env: &mut Vec<Value>) -> Result<Value, Fault> {
        let (value, rank) = self.computed(id, env);
        self.rank = self.rank.max(rank);
        value
    }

    /// The value of node `id` computed, and the dearest own class among the reads that gave
    /// it: a fault the node creates ranks there (S-B-6).
    fn computed(&mut self, id: NodeId, env: &mut Vec<Value>) -> (Result<Value, Fault>, Cost) {
        let own = self.policy.ir().own_cost(id);
        // An operation above the ceiling waits for its class's walk, which only a rule that
        // calls a PII finder lowers the ceiling for; an effect reads its inputs first and
        // decides that itself ([`Run::effect`]) (S-B-10).
        let level = self.plan.schedule.own[id.index()].level;
        let waits = (level > self.ceiling || self.kind_limit.is_some_and(|limit| own >= limit))
            && !matches!(self.policy.ir().node(id).op, Op::Model { .. });
        self.with_rank(own, |run| {
            if waits {
                Err(Fault::suspended(Wait::future(level).with_kind(own)))
            } else {
                run.node_value(id, env)
            }
        })
    }

    /// Attributes a value or fault to the operation and the work it read (S-B-6).
    fn with_rank<T>(
        &mut self,
        own: Cost,
        read: impl FnOnce(&mut Self) -> Result<T, Fault>,
    ) -> (Result<T, Fault>, Cost) {
        let outer = std::mem::replace(&mut self.rank, own);
        let value = read(self);
        let rank = std::mem::replace(&mut self.rank, outer);
        let value = value.map_err(|mut fault| {
            fault.attribute(rank);
            fault
        });
        (value, rank)
    }

    /// The value of node `id` computed, and the stop a search the binding's stop interrupted
    /// takes in its place.
    fn node_value(&mut self, id: NodeId, env: &mut Vec<Value>) -> Result<Value, Fault> {
        let value = self.compute_node(id, env);
        // A search outside a metered search that the binding's stop interrupted (S-H-33).
        self.searched()?;
        // A search the deadline or a cancellation passed during has not resolved: it takes
        // the stop, which is never stored (S-H-33, S-B-25), while leaves that resolved
        // before the stop keep their values (S-B-24).
        if value.is_ok()
            && !self.settled_only
            && matches!(
                self.policy.ir().node(id).op,
                Op::Contains | Op::Pattern { .. } | Op::Regex { .. } | Op::Capture(_)
            )
            && let Some(stop) = self.watch.stopped()
        {
            return Err(stop);
        }
        value
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one arm per operation keeps each node's meaning in one place"
    )]
    fn compute_node(&mut self, id: NodeId, env: &mut Vec<Value>) -> Result<Value, Fault> {
        let policy = self.policy;
        let node = policy.ir().node(id);
        let children = &node.children;
        match &node.op {
            Op::Bool(_) | Op::Int(_) | Op::Float(_) | Op::Text(_) | Op::TextRef(_) | Op::Null => {
                Ok(self.plan.literals[id.index()]
                    .as_deref()
                    .expect("a literal has a prepared value")
                    .clone())
            }
            Op::Array => {
                let items =
                    self.strict(children.len(), |this, at| this.value(children[at], env))?;
                Ok(Value::List(items.into_vec().into()))
            }
            Op::Var(index) => {
                let slot = env.len() - 1 - *index as usize;
                if let Some(CaptureFault(reason)) = &self.capture_fault
                    && self.capture_slot == Some(slot)
                {
                    return Err(Self::fault_of(reason, reason.path.len()));
                }
                Ok(env[slot].clone())
            }
            Op::Surface(surface) => self.surface(*surface),
            Op::Section(name) => match self.input.sections.get(name) {
                Some(Part::Present(data)) => {
                    let section: Arc<str> = Arc::from(name.as_str());
                    if data.single {
                        Ok(Value::Item(section, 0))
                    } else {
                        Ok(Value::List(
                            (0..data.items.len())
                                .map(|index| Value::Item(Arc::clone(&section), index))
                                .collect(),
                        ))
                    }
                }
                Some(Part::Invalid(reason)) => Err(Fault::invalid_input(reason.as_str())),
                Some(Part::Failed(fault)) => Err(fault.clone()),
                _ => Err(Fault::invalid_input(format!(
                    "the input does not carry {name}"
                ))),
            },
            // `scan` refuses a selected rule with an unbound slot before any rule runs, so an
            // unbound read is an engine fault.
            Op::Param(name) => self.params.get(name).cloned().ok_or_else(|| {
                Fault::error(
                    FailureType::Internal,
                    format!("rule parameter '{name}' has no value after the scan checked it"),
                )
            }),
            Op::Field(name) => {
                if let "name" | "arguments" = name.as_str()
                    && let parent = policy.ir().node(children[0])
                    && matches!(&parent.op, Op::Field(field) if field == "function")
                {
                    let owner = self.value(parent.children[0], env)?;
                    if call_index(&owner).is_some() {
                        // Wire function fields alias the call's own independently checked
                        // fields. A read of one must not read or fail on the other.
                        let field = if name == "arguments" {
                            "raw_arguments"
                        } else {
                            name
                        };
                        return self.field(&owner, field);
                    }
                    return self.field(&self.field(&owner, "function")?, name);
                }
                let read = |run: &mut Self, env: &mut Vec<Value>| {
                    run.read_value_field(id, name, children[0], env)
                };
                if matches!(name.as_str(), "response" | "content")
                    && self.plan.has_replacement[children[0].index()]
                {
                    self.with_replacement_read(id, env, !self.reading_replacement_source(), read)
                } else {
                    read(self, env)
                }
            }
            Op::Index(index) => {
                if let Some(chunk) = self.bounded_split(id, env) {
                    return chunk;
                }
                let value = match self.cropped_message_source(id, children[0], env) {
                    Some(value) => value?,
                    None => self.value_receiver(children[0], env)?,
                };
                if let Value::Projected(view) = value {
                    return Ok(
                        position(view.len(), *index).map_or(Value::Missing, |ordinal| {
                            view.select(self.present_chat(), ordinal)
                        }),
                    );
                }
                index_of(&value, *index)
            }
            Op::Slice(from, to) => {
                if let Some(chunks) = self.bounded_split(id, env) {
                    return chunks;
                }
                let value = match self.cropped_message_source(id, children[0], env) {
                    Some(value) => value?,
                    None => self.projectable_value(children[0], env)?,
                };
                if let Value::Projected(view) = value {
                    let range = bounds(view.len(), *from, *to);
                    return Ok(Value::List(
                        (range.start..range.end)
                            .map(|ordinal| view.select(self.present_chat(), ordinal))
                            .collect(),
                    ));
                }
                slice_of(&value, *from, *to, node.ty != Ty::Json)
            }
            Op::Expand => match self.value(children[0], env)? {
                Value::Json(json, place) if let Some(call) = place.argument_call() => {
                    let mut values = Vec::new();
                    let mut paths = Vec::new();
                    spans::placed_argument_leaves(&json, &place, &mut |path, value| {
                        if !matches!(value, Json::Null) {
                            paths.push(Arc::from(path));
                            values.push(value.clone());
                        }
                        Ok(())
                    })?;
                    Ok(Value::Json(
                        Json::Array(values.into()),
                        match place.cut_call() {
                            Some(cut) => Place::CutArgumentItems(Arc::clone(cut), paths.into()),
                            None => Place::CallItems(call, paths.into()),
                        },
                    ))
                }
                Value::Json(json, place) => {
                    Ok(Value::Json(Json::Array(json_scalars(&json).into()), place))
                }
                Value::Refused(refusal) => Err(Fault::refused(&refusal)),
                Value::Unreadable(reason) => Err(Fault::invalid_input(&*reason)),
                _ => Ok(Value::Missing),
            },
            Op::Not
            | Op::And
            | Op::Or
            | Op::AtLeast(_)
            | Op::Quantifier(_)
            | Op::Exists
            | Op::Flow(_)
            | Op::Child(_) => self.bool_of(id, env),
            Op::Cond => {
                if node.ty == Ty::Bool {
                    return self.bool_of(id, env);
                }
                let branch = self.conditional_branch(children, env)?;
                self.selected_branch(id, branch, env)
            }
            Op::Compare(compare) => self.compare(*compare, children, env),
            Op::Arith(op) => {
                let [a, b] = self.strict_pair(children, env)?;
                for side in [&a, &b] {
                    if let Value::Refused(refusal) = side {
                        return Err(Fault::refused(refusal));
                    }
                }
                // `+` of two model inputs of messages joins them into a value of its own
                // (S-A-21).
                if *op == crate::foundation::ir::Arith::Add
                    && node.ty.is_model_input()
                    && is_messages(&a)
                    && is_messages(&b)
                {
                    return self.concat(&a, &b);
                }
                arithmetic(&a, *op, &b)
            }
            Op::Contains => {
                // A use of the captured value is false in the no-value case, whatever the
                // text it tests (S-C-33); the text is read first, as Quarry reads it,
                // so a fault reading it fails the use.
                let (haystack, needle) = if self.reads_capture_value(children[1], env.len()) {
                    let haystack = self.value(children[0], env)?;
                    let needle = self.value(children[1], env)?;
                    if !matches!(needle, Value::Text(_) | Value::Refused(_)) {
                        return Ok(Value::Bool(false));
                    }
                    (haystack, needle)
                } else {
                    let [haystack, needle] = self.strict_pair(children, env)?;
                    (haystack, needle)
                };
                // A needle of exactly one text is that text; one of none or several is never
                // found (S-D-30).
                let needle = match needle {
                    Value::Text(needle) => needle,
                    Value::Refused(refusal) => return Err(Fault::refused(&refusal)),
                    other => match self.texts_of(&other)?.as_slice() {
                        [one] => one.clone(),
                        _ => return Ok(Value::Bool(false)),
                    },
                };
                let texts = self.texts_of(&haystack)?;
                self.check_stop()?;
                if needle.text.is_empty() {
                    return Ok(Value::Bool(false));
                }
                // A literal needle of the policy is read from the text's literal pass, which
                // every such needle shares (PM-13).
                let literal = policy.bank().literal(&needle.text);
                for text in &texts {
                    let found = match literal {
                        Some(literal) => {
                            let job = self.job(text.text.as_arc());
                            self.search(text.text.len(), || {
                                policy.bank().contains(&job, literal, &text.text)
                            })?
                        }
                        None => {
                            self.search(text.text.len(), || contains(&text.text, &needle.text))?
                        }
                    };
                    if found {
                        return Ok(Value::Bool(true));
                    }
                }
                Ok(Value::Bool(false))
            }
            Op::Member => {
                let [value, array] = self.strict_pair(children, env)?;
                let Value::List(array) = array else {
                    unreachable!("membership reads a written array")
                };
                for item in array.iter() {
                    // A written `null` is `v == null`, which holds for null and missing
                    // (S-A-12, S-A-10).
                    let holds = if matches!(item, Value::Null) {
                        if let Value::Refused(refusal) = &value {
                            return Err(Fault::refused(refusal));
                        }
                        value.is_null()
                    } else {
                        equal(&value, item)?
                    };
                    if holds {
                        return Ok(Value::Bool(true));
                    }
                }
                Ok(Value::Bool(false))
            }
            Op::Pattern {
                strings,
                read,
                at_least,
            } => self.pattern(id, strings, *read, *at_least, None, env),
            Op::Capture(pattern) => {
                // A bind site is false in the no-value case before it reads its text (S-C-33).
                let failed = self.capture_fault.is_some();
                let candidate = match self.capture.clone() {
                    Some(Some(candidate)) => Some(candidate),
                    Some(None) if !failed => return Ok(Value::Bool(false)),
                    // Outside the condition, as in a `collect:` filter, no value is bound and
                    // the bind reads as its string's test, as in Quarry.
                    _ => None,
                };
                let text = self.value(children[0], env)?;
                let texts = self.texts_of(&text)?;
                self.check_stop()?;
                // This operand accounts for sources that failed. A readable source only
                // matches the concrete candidates it already supplied.
                if failed {
                    return Ok(Value::Bool(false));
                }
                let Some(candidate) = candidate else {
                    for text in &texts {
                        let job = self.job(text.text.as_arc());
                        if self.search(text.text.len(), || {
                            policy.bank().holds(&job, *pattern, &text.text)
                        })? {
                            return Ok(Value::Bool(true));
                        }
                    }
                    return Ok(Value::Bool(false));
                };
                // The bind holds where the string matches the candidate's text (S-C-33).
                for text in &texts {
                    if !self.search(text.text.len(), || contains(&text.text, &candidate.text))? {
                        continue;
                    }
                    let job = self.job(text.text.as_arc());
                    let found = self.search(text.text.len(), || {
                        policy.bank().sequence(&job, *pattern, &text.text, None)
                    })?;
                    if found
                        .iter()
                        .any(|(start, end)| text.text[*start..*end] == *candidate.text)
                    {
                        return Ok(Value::Bool(true));
                    }
                }
                Ok(Value::Bool(false))
            }
            Op::Filter | Op::Map => {
                if self.plan.has_replacement[children[0].index()] {
                    self.with_replacement_read(
                        id,
                        env,
                        !self.selected_shape(id) && !self.reading_replacement_source(),
                        |run, env| run.read_comprehension(id, env),
                    )
                } else {
                    self.read_comprehension(id, env)
                }
            }
            Op::Call(function) => self.call(id, function, children, env),
            Op::Model { alias, operation } if self.computes(alias, operation) => {
                let value = self.token_operation(id, crate::tokens::split::Read::All, env);
                if self.policy.ir().own_cost(id) == Cost::Paid {
                    self.note_settled_call(id, self.plan.schedule.own[id.index()], &value);
                }
                value
            }
            Op::Model { .. } => self.effect(id, children, env),
            Op::Transform(name) => self.transform(name, children, env),
            Op::Value(member) => {
                let root = self.policy.lowered()[*member].condition;
                self.outside_capture(|run| run.selected_branch(id, root, &mut Vec::new()))
            }
            Op::Regex { pattern, nocase } => {
                let value = self.value(children[0], env)?;
                let texts = self.texts_of(&value)?;
                self.check_stop()?;
                for text in &texts {
                    let job = self.job(text.text.as_arc());
                    let found = self
                        .search(text.text.len(), || {
                            policy.bank().tilde(&job, pattern, *nocase, &text.text)
                        })?
                        .map_err(|_| {
                            Fault::error(
                                FailureType::Internal,
                                "the regex search could not complete",
                            )
                        })?;
                    if found {
                        return Ok(Value::Bool(true));
                    }
                }
                Ok(Value::Bool(false))
            }
            Op::Inside => self.inside(children, env),
            Op::CallRule(_) => Err(Fault::unsupported(
                "A rule call used as a value",
                "use the rule call as a condition",
            )),
            Op::Frame => {
                if node.ty == Ty::Bool {
                    return self.bool_of(id, env);
                }
                let read = |run: &mut Self, env: &mut Vec<Value>| {
                    let frame = run.value_frame(children[0], env)?;
                    let outer = run.frame.replace(frame);
                    let value = run.value(children[1], env);
                    run.frame = outer;
                    value
                };
                if self.plan.has_replacement[children[0].index()] {
                    self.with_replacement_read(id, env, !self.reading_replacement_source(), read)
                } else {
                    read(self, env)
                }
            }
            Op::Strings(_) => Err(Fault::unsupported(
                "A strings declaration used as an argument",
                "test the strings in a condition",
            )),
            Op::Alias(_) => unreachable!("a model reference is read only as a receiver"),
        }
    }

    /// A filter's or a map's items (S-C-7, S-C-8) in a rule that keeps its items
    /// ([`Run::comprehension`]): every item's test, and a map's value of each item that
    /// passes, read as an operation's operands are ([`Run::strict`]).
    #[expect(
        clippy::too_many_lines,
        reason = "gathers settled items and handles waits in one pass"
    )]
    pub(super) fn kept_comprehension(
        &mut self,
        id: NodeId,
        items: derive::ComprehensionInput<'_>,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let node = self.policy.ir().node(id);
        let children = &node.children;
        let test = *children.last().expect("a comprehension has a test");
        // A map of messages values holds their messages (S-C-8).
        let flat = matches!(node.op, Op::Map) && node.ty == self.policy.ir().node(children[1]).ty;
        // The items that pass are gathered as they are read; a fault discards them.
        let mut out = Gathered::default();
        let max_messages = mapped_message_limit(node, self.limits.bounds.max_messages);
        let gather = |out: &mut Gathered, (passes, mapped): Mapped, item: &Value| {
            out.keep(flat, &passes, mapped, item, max_messages)
        };
        // Past an unsettled leaf the items are read ahead only while the dispatch window
        // admits their calls, as a quantifier's are (S-B-12, S-B-15).
        let dearer = self.dearer(matches!(node.op, Op::Map).then_some(children[1]), test);
        // An item that settled is read from the comprehension's kept items, so reading the
        // comprehension again costs nothing for it, at any walk or round; the leading items the
        // ceiling passes over add what each would ([`Items::lead`]). The lead's items are
        // gathered only once the read gives a list, so a read that waits costs the items it
        // reads, not the lead.
        let key = (self.key(id, env), self.frame);
        let mut kept = self
            .items
            .remove(&key)
            .unwrap_or_else(|| Items::new(items.len(), |_| false, |_, _| false));
        let empty_lead = items::Lead::default();
        let lead = if !self.settled_only && kept.starts_lead(self.ceiling) {
            kept.lead(self.ceiling)
        } else {
            &empty_lead
        };
        self.record_drops(lead.chars_dropped);
        let mut strict = Strict::<()>::new(0, self.fault_order);
        self.rank = self.rank.max(lead.rank().unwrap_or(Cost::Pure));
        for wait in lead.waits() {
            strict.skip(wait);
        }
        let leading = lead.len;
        let mut read = Ok(());
        for at in leading..items.len() {
            *self.metrics.visits.items.get_mut() += 1;
            self.admission_member(at);
            let Some(ceiling) = self.strict_ceiling(&strict) else {
                break;
            };
            let value = match kept.get(at) {
                Item::Settled {
                    value,
                    rank,
                    chars_dropped,
                    ..
                } => {
                    self.rank = self.rank.max(*rank);
                    self.record_drops(*chars_dropped);
                    Ok(value.clone())
                }
                Item::Waits(class, rank) if ceiling < class.level && !self.settled_only => {
                    self.rank = self.rank.max(*rank);
                    Err(Fault::suspended(*class))
                }
                _ if self.unsettled && dearer && !self.admits_more() => {
                    // Past an unsettled leaf with the window full, every later item that is
                    // read gives what this one gives (S-B-12), so with no fault the read
                    // ends here.
                    let waiting = Fault::suspended(self.held(self.level()));
                    read = Self::strict_add(&mut strict, ceiling, Cost::Pure, Err(waiting));
                    if read.is_err() || strict.first.is_none() {
                        break;
                    }
                    continue;
                }
                _ => self.with_strict_limit(&strict, |run| {
                    run.under(ceiling, |run| {
                        run.read_split_peer(|run| {
                            run.comprehension_item(node, test, items, at, &mut kept, env)
                        })
                    })
                }),
            };
            self.settle_admission_member(!value.as_ref().is_err_and(Fault::is_pending));
            let ends = matches!(
                &value,
                Err(fault) if fault.is_pending() && self.ends_read(fault.wait(), ceiling)
            );
            let value = value.and_then(|value| {
                let item = items.kept_item(at, &value.0, self.present_chat());
                gather(&mut out, value, &item)
            });
            read = Self::strict_add(&mut strict, ceiling, self.policy.ir().own_cost(id), value);
            if read.is_err() || ends {
                break;
            }
        }
        let value = read.and_then(|()| Self::strict_end(strict)).and_then(|_| {
            if leading == 0 {
                return Ok(Value::List(out.values.into()));
            }
            // A read that gives a list waits for nothing, so its lead is settled.
            let mut all = Gathered {
                values: Vec::with_capacity(leading + out.values.len()),
                messages: 0,
            };
            for at in 0..leading {
                let Item::Settled { value, .. } = kept.get(at) else {
                    unreachable!("a lead that leaves nothing waiting is settled")
                };
                let item = items.kept_item(at, &value.0, self.present_chat());
                gather(&mut all, value.clone(), &item)?;
            }
            all.count(max_messages, || out.messages)?;
            all.values.append(&mut out.values);
            Ok(Value::List(all.values.into()))
        });
        self.items.insert(key, kept);
        value
    }

    /// Item `at` of a comprehension in a rule that keeps items ([`Run::kept_comprehension`]):
    /// its test and, for a map whose test passes, its mapped value, kept in `kept` unless a
    /// witness is read.
    fn comprehension_item(
        &mut self,
        node: &crate::foundation::ir::Node,
        test: NodeId,
        items: derive::ComprehensionInput<'_>,
        at: usize,
        kept: &mut Items<Mapped>,
        env: &mut Vec<Value>,
    ) -> Result<Mapped, Fault> {
        let outer = std::mem::replace(&mut self.rank, Cost::Pure);
        let mut item_value = |run: &mut Self| {
            let Some(item) = items.read(run, at, env) else {
                return Ok((Value::Bool(false), None));
            };
            let bound = run.bind_replacement_reader(env.len());
            env.push((*item).clone());
            let passes = run.bool_of(test, env);
            let mapped = match (&node.op, &passes) {
                (Op::Map, Ok(Value::Bool(true))) => {
                    Some(run.map_value(node.children[1], &item, env))
                }
                _ => None,
            };
            run.unbind_replacement_reader(bound);
            env.pop();
            passes.and_then(|passes| Ok((passes, mapped.transpose()?)))
        };
        let (read, ledger) = if self.decision.is_some() && !self.settled_only {
            self.measured(item_value)
        } else {
            (item_value(self), Ledger::default())
        };
        let rank = self.rank;
        self.rank = outer.max(rank);
        if !self.settled_only {
            let item = match &read {
                Ok(value) => Item::Settled {
                    value: value.clone(),
                    rank,
                    quiet: true,
                    chars_dropped: ledger.chars_dropped,
                },
                Err(fault) if fault.is_pending() => Item::Waits(fault.wait(), rank),
                Err(_) => Item::Open,
            };
            kept.set(at, item);
        }
        read
    }

    /// The two operands of a strict binary operation ([`Run::strict`]).
    fn strict_pair(
        &mut self,
        children: &[NodeId],
        env: &mut Vec<Value>,
    ) -> Result<[Value; 2], Fault> {
        self.strict_two(|this, at| this.value(children[at], env))
    }

    /// Reads two operands in strict order with their own dispatch window.
    fn strict_two(
        &mut self,
        read: impl FnMut(&mut Self, usize) -> Result<Value, Fault>,
    ) -> Result<[Value; 2], Fault> {
        let mut both = self.with_admission_scope("strict", |run| run.strict_operands(2, read))?;
        let b = both.pop().expect("two operands");
        let a = both.pop().expect("two operands");
        Ok([a, b])
    }

    /// A surface of the frame (S-F-23): the scanned conversation's views, or the views of
    /// the frame's messages; `tools` is the input's in every frame (S-F-24).
    fn surface(&self, surface: Surface) -> Result<Value, Fault> {
        // A frame's views are its messages' (S-F-24): a frame of section items reads no chat.
        if let Some(frame) = self.frame
            && surface != Surface::Tools
        {
            return match surface {
                Surface::Messages => Ok(Value::List(self.scan.frame(frame))),
                Surface::ToolCalls => {
                    let frame = self.scan.shared_frame(frame);
                    let chat = self.present_chat();
                    Ok(Value::List(Arc::clone(frame.calls.get_or_init(|| {
                        crate::services::conversation::calls_of_messages(chat, &frame.messages)
                    }))))
                }
                other => self.list_field(&self.scan.frame(frame), other.name()),
            };
        }
        let chat = self.chat()?;
        let views = &chat.views;
        Ok(match surface {
            Surface::Messages => Value::List(Arc::clone(&views.messages)),
            Surface::SystemMessages => Value::List(Arc::clone(chat.role_view(Role::System))),
            Surface::DeveloperMessages => Value::List(Arc::clone(chat.role_view(Role::Developer))),
            Surface::UserMessages => Value::List(Arc::clone(chat.role_view(Role::User))),
            Surface::AssistantMessages => Value::List(Arc::clone(chat.role_view(Role::Assistant))),
            Surface::ToolResponses => Value::List(Arc::clone(chat.role_view(Role::Tool))),
            Surface::ToolCalls => Value::List(Arc::clone(chat.call_view())),
            Surface::Tools => match &chat.tools {
                Ok(_) => Value::List(Arc::clone(&views.tools)),
                Err(reason) => return Err(Fault::invalid_input(&**reason)),
            },
            Surface::SystemPrompt => self.system_prompt(&views.messages)?,
        })
    }

    /// The items of a list surface of the frame.
    fn view(&self, surface: Surface) -> Result<Arc<[Value]>, Fault> {
        match self.surface(surface)? {
            Value::List(items) => Ok(items),
            _ => unreachable!("a list surface is a list"),
        }
    }

    /// The response lookup's ordered candidate view, shared by the frame's lookups.
    fn response_candidates(&self) -> Result<Arc<[Value]>, Fault> {
        let chat = self.chat()?;
        if let Some(index) = self.frame {
            let frame = self.scan.shared_frame(index);
            return Ok(Arc::clone(frame.response_candidates.get_or_init(|| {
                crate::services::conversation::response_candidates(chat, &frame.messages)
            })));
        }
        let views = &chat.views;
        Ok(Arc::clone(views.response_candidates.get_or_init(|| {
            crate::services::conversation::response_candidates(chat, &views.messages)
        })))
    }

    fn chat(&self) -> Result<&Chat, Fault> {
        chat_of(self.input)
    }

    /// `system_prompt` of a messages value: its first message's content when that message
    /// is a system message, a derived one's included, else `""` (S-A-7, S-A-16).
    fn system_prompt(&self, items: &[Value]) -> Result<Value, Fault> {
        if let Some(first @ (Value::Message(_) | Value::Built(_))) = items.first()
            && matches!(self.field(first, "role"), Ok(Value::Text(role)) if &*role.text == "system")
        {
            return self.field(first, "content");
        }
        Ok(Value::Text(Text::built("")))
    }

    fn conditional_branch(
        &mut self,
        children: &[NodeId],
        env: &mut Vec<Value>,
    ) -> Result<NodeId, Fault> {
        let discovers_finder = self.plan.finder_floor(children[1..].iter().copied());
        let test = self.with_finder_prerequisite(discovers_finder, |run| {
            run.with_message_source(false, |run| run.bool_of(children[0], env))
        })?;
        Ok(if matches!(test, Value::Bool(true)) {
            children[1]
        } else {
            children[2]
        })
    }

    fn read_comprehension(&mut self, id: NodeId, env: &mut Vec<Value>) -> Result<Value, Fault> {
        let node = self.policy.ir().node(id);
        let children = &node.children;
        // A filter of a string's spans leaves unread the tool-call texts it drops whole
        // (PM-71).
        let test = *children.last().expect("a comprehension has a test");
        let discovers_finder = self.plan.finder_floor(children[1..].iter().copied());
        let collection = self.with_finder_prerequisite(discovers_finder, |run| {
            run.with_message_source(true, |run| {
                if node.op == Op::Filter {
                    run.filter_source(children[0], test, env)
                } else {
                    run.selected_message_source(children[0], Some(test), env)
                }
            })
        })?;
        let collection = if node.op == Op::Map {
            self.materialized(collection)
        } else {
            collection
        };
        if let Value::Projected(view) = &collection {
            let guards = self.metadata_prefix(test);
            return self.with_message_source(false, |run| {
                run.comprehension(
                    id,
                    derive::ComprehensionInput::Projection(view, &guards),
                    env,
                )
            });
        }
        let items = items(&collection)?;
        if node.op == Op::Map
            && let Some(bound) = self.limits.max_comprehension_size
            && items.len() > bound
        {
            return Err(Fault::error(
                FailureType::SizeLimit,
                format!(
                    "map comprehension source items: at least {}, exceeding max_comprehension_items={bound}",
                    bound + 1
                ),
            ).with_reason(FaultReason::MaxComprehensionSize));
        }
        self.with_message_source(false, |run| {
            run.comprehension(id, derive::ComprehensionInput::Values(&items), env)
        })
    }

    fn read_value_field(
        &mut self,
        id: NodeId,
        name: &str,
        source: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let value = if matches!(name, "content" | "response") {
            self.with_message_source(true, |run| run.message_field_source(id, name, source, env))?
        } else {
            self.message_field_source(id, name, source, env)?
        };
        // Reading a call's arguments decodes their text (S-B-24).
        if name == "arguments" && call_index(&value).is_some() {
            self.check_stop()?;
        }
        if name == "content" {
            let reader = self.bound_replacement_reader(source, env.len());
            self.reach_replacement(&value, reader)?;
        }
        let value = self.field(&value, name)?;
        if name == "response" {
            let reader = self.bound_replacement_reader(source, env.len());
            self.reach_replacement(&value, reader)?;
        }
        Ok(value)
    }

    /// A field or index can keep array slices under C-32. Ordinary reads of the
    /// same IR node are text cuts and must keep their own memoized value.
    fn value_receiver(&mut self, id: NodeId, env: &mut Vec<Value>) -> Result<Value, Fault> {
        let node = self.policy.ir().node(id);
        match (&node.op, &node.ty) {
            (Op::Slice(from, to), Ty::Json) => {
                self.check_stop()?;
                let value = self.value_receiver(node.children[0], env)?;
                slice_of(&value, *from, *to, true)
            }
            (Op::Cond, Ty::Json) => {
                self.check_stop()?;
                let branch = self.conditional_branch(&node.children, env)?;
                self.value_receiver(branch, env)
            }
            _ => self.projectable_value(id, env),
        }
    }

    /// `value.name` (S-A-7, S-A-26 to S-A-28, S-A-33).
    #[expect(
        clippy::too_many_lines,
        reason = "one arm per kind of item keeps each field's reading in one place"
    )]
    fn field(&self, value: &Value, name: &str) -> Result<Value, Fault> {
        if let Value::Projected(view) = value {
            return self.projected_field(view, name);
        }
        let invalid = |reason: &Arc<str>| Fault::invalid_input(&**reason);
        let text = |field: &Result<Text, Arc<str>>| match field {
            Ok(text) => Ok(Value::Text(text.clone())),
            Err(reason) => Err(invalid(reason)),
        };
        match value {
            Value::Message(index) => {
                let chat = self.chat()?;
                let message = &chat.messages[*index];
                match name {
                    "message_index" => return Ok(Value::Int(Int::Small(as_i64(message.index)))),
                    "role" => {
                        return match &message.role {
                            Ok(role) => Ok(Value::Text(Text {
                                text: Arc::clone(role).into(),
                                place: Place::Message(*index),
                            })),
                            Err(reason) => Err(invalid(reason)),
                        };
                    }
                    _ => {}
                }
                if let Some(reason) = &message.unreadable {
                    return Err(invalid(reason));
                }
                let is_tool = message.views.contains(&Role::Tool);
                match name {
                    "content" => text(&message.content),
                    "refusal" => match &message.refusal {
                        Ok(Some(text)) => Ok(Value::Text(text.clone())),
                        Ok(None) => Ok(Value::Null),
                        Err(reason) => Err(invalid(reason)),
                    },
                    "tool_calls" => Ok(Value::List(
                        message.calls.clone().map(Value::Call).collect(),
                    )),
                    "tool_call_id" | "call" | "name" if is_tool => {
                        let Some(call) = message.answers else {
                            return Err(crate::services::conversation::unlinked_result(
                                message.index,
                                &message.tool_call_id,
                            ));
                        };
                        match name {
                            "call" => Ok(Value::Call(call)),
                            "name" => text(&chat.calls[call].name),
                            _ => text(&chat.calls[call].id),
                        }
                    }
                    "tool_call_id" => match &message.tool_call_id {
                        Ok(Some(text)) => Ok(Value::Text(text.clone())),
                        Ok(None) => Ok(Value::Null),
                        Err(reason) => Err(invalid(reason)),
                    },
                    _ => Ok(Value::Missing),
                }
            }
            Value::Built(built) => {
                match name {
                    "message_index" => return Ok(Value::Int(Int::Small(as_i64(built.ordinal)))),
                    "role" => {
                        return match &built.role {
                            Ok(role) => Ok(Value::Text(Text::built(Arc::clone(role)))),
                            Err(reason) => Err(invalid(reason)),
                        };
                    }
                    _ => {}
                }
                if let Some(reason) = &built.unreadable {
                    return Err(invalid(reason));
                }
                match name {
                    "content" => Ok(Value::Text(self.built_content(built)?.text.clone())),
                    "refusal" => match &built.refusal {
                        Ok(Some(text)) => Ok(Value::Text(text.clone())),
                        Ok(None) => Ok(Value::Null),
                        Err(reason) => Err(invalid(reason)),
                    },
                    "tool_calls" => Ok(Value::List(
                        built.call_values(self.present_chat()).collect(),
                    )),
                    "tool_call_id" | "call" | "name" if built.views.contains(&Role::Tool) => {
                        // The value's own link names the call (S-A-28).
                        let Some(call) = built.answered_call(self.present_chat()) else {
                            return Err(crate::services::conversation::unlinked_result(
                                built.ordinal,
                                &built.tool_call_id,
                            ));
                        };
                        match name {
                            "call" => Ok(call),
                            "name" => self.field(&call, "name"),
                            _ => self.field(&call, "id"),
                        }
                    }
                    "tool_call_id" => match &built.tool_call_id {
                        Ok(Some(text)) => Ok(Value::Text(text.clone())),
                        Ok(None) => Ok(Value::Null),
                        Err(reason) => Err(invalid(reason)),
                    },
                    _ => Ok(Value::Missing),
                }
            }
            Value::DerivedCall(derived) => match name {
                "function" if let Some(cut) = &derived.cut => {
                    let call = &self.chat()?.calls[derived.call];
                    let name = call.name.as_ref().map_err(invalid)?;
                    Ok(call_function(derived.call, &name.text, &cut.raw))
                }
                "raw_arguments" | "arguments" if let Some(cut) = &derived.cut => {
                    let call = &self.chat()?.calls[derived.call];
                    if name == "raw_arguments" {
                        Ok(Value::Text(cut.text(call.message)))
                    } else {
                        Ok(Value::Json(
                            call.decode_arguments(&cut.raw, self.limits.max_nesting_depth)
                                .map_err(|reason| invalid(&reason))?,
                            Place::CutArgument(Arc::clone(cut), Arc::from("arguments"), 0),
                        ))
                    }
                }
                // A derived value's call: its `id` and `response` by the value's links, its
                // other fields as sent (S-A-28).
                "id" | "response" => {
                    let chat = self.chat()?;
                    let call = &chat.calls[derived.call];
                    if let Some(reason) = &call.unreadable {
                        return Err(invalid(reason));
                    }
                    if name == "id" {
                        match &derived.id {
                            Ok(()) => match &call.raw_id {
                                Ok(id) => Ok(id.as_text().map_or(Value::Missing, |id| {
                                    Value::Text(Text {
                                        text: Arc::clone(id).into(),
                                        place: Place::Call(derived.call),
                                    })
                                })),
                                Err(reason) => Err(invalid(reason)),
                            },
                            Err(reason) => Err(invalid(reason)),
                        }
                    } else {
                        match &derived.response {
                            Ok(Some(message)) => Ok(Value::Built(Arc::clone(message))),
                            Ok(None) => Ok(Value::Null),
                            Err(reason) => Err(invalid(reason)),
                        }
                    }
                }
                _ => self.field(&Value::Call(derived.call), name),
            },
            Value::Call(index) => {
                let chat = self.chat()?;
                let call = &chat.calls[*index];
                if name == "message_index" {
                    return Ok(Value::Int(Int::Small(as_i64(call.message))));
                }
                if let Some(reason) = &call.unreadable {
                    return Err(invalid(reason));
                }
                match name {
                    "id" => text(&call.id),
                    "type" => Ok(Value::Text(call.kind.clone())),
                    "name" => text(&call.name),
                    "raw_arguments" => text(&call.raw_arguments),
                    "function" => {
                        let name = call.name.as_ref().map_err(invalid)?;
                        let arguments = call.raw_arguments.as_ref().map_err(invalid)?;
                        Ok(call_function(*index, &name.text, &arguments.text))
                    }
                    "arguments" => match call.arguments(self.limits.max_nesting_depth) {
                        Ok(json) => Ok(Value::Json(
                            json.clone(),
                            Place::CallField(*index, Arc::from("arguments")),
                        )),
                        Err(reason) => Err(invalid(reason)),
                    },
                    "response" => match &call.response {
                        Ok(Some(message)) => Ok(Value::Message(*message)),
                        Ok(None) => Ok(Value::Null),
                        Err(reason) => Err(invalid(reason)),
                    },
                    _ => Ok(Value::Missing),
                }
            }
            Value::Tool(index) => {
                let chat = self.chat()?;
                let tools = chat.tools.as_ref().map_err(invalid)?;
                let tool = &tools[*index];
                Ok(match name {
                    "name" => Value::Text(tool.name.clone()),
                    "type" => Value::Text(tool.kind.clone()),
                    "description" => match &tool.description {
                        Ok(description) => description.clone().map_or(Value::Null, Value::Text),
                        Err(reason) => return Err(invalid(reason)),
                    },
                    "parameters" => match &tool.parameters {
                        Some(json) => Value::of_json(json, &Place::Tool(*index))?,
                        None => Value::Missing,
                    },
                    _ => Value::Missing,
                })
            }
            Value::Item(section, index) => {
                let Some(Part::Present(data)) = self.input.sections.get(&**section) else {
                    return Err(Fault::invalid_input(format!(
                        "the input does not carry {section}"
                    )));
                };
                match data.items[*index]
                    .iter()
                    .find(|(key, _)| &*key.text == name)
                {
                    Some((key, json @ Json::String(_))) => Value::of_json(
                        json,
                        &Place::ItemField(
                            Arc::clone(section),
                            *index,
                            Arc::clone(key.text.as_arc()),
                        ),
                    ),
                    Some((_, json)) => {
                        Value::of_json(json, &Place::Item(Arc::clone(section), *index))
                    }
                    None => Ok(Value::Null),
                }
            }
            Value::Json(json @ Json::Object(_), place) => match json.get(name) {
                Some(entry) => Value::of_json(entry, &child_place(place, name)),
                None => Ok(Value::Missing),
            },
            Value::List(items) => self.list_field(items, name),
            // The span fields the checker admits (S-G-18).
            Value::Span(span) => Ok(match name {
                "position" => Value::Int(Int::Small(as_i64(span.position))),
                "start" => Value::Int(Int::Small(as_i64(span.start))),
                "end" => Value::Int(Int::Small(as_i64(span.end))),
                "field" => Value::Text(Text::built(Arc::clone(&span.field))),
                // A model's score, read as `span.score.value` (S-G-18).
                "score" => span.score.map_or(Value::Null, |score| {
                    Value::Json(
                        Json::Object(Arc::from([(
                            JsonString::new("value"),
                            Json::Float(score.value()),
                        )])),
                        Place::Built,
                    )
                }),
                _ => Value::Missing,
            }),
            // A token window's IDs and the character window its tokens cover (S-E-55).
            Value::Window(window) => Ok(match name {
                "ids" => Value::List(
                    window
                        .ids()
                        .map(|id| Value::Int(Int::Small(i64::from(id))))
                        .collect(),
                ),
                "chars" => Value::Text(window.placed_chars().ok_or_else(|| {
                    Fault::error(FailureType::Internal, "A rule read an unplaced window")
                })?),
                _ => Value::Missing,
            }),
            Value::Unreadable(reason) => Err(invalid(reason)),
            Value::Refused(refusal) => Err(Fault::refused(refusal)),
            _ => Ok(Value::Missing),
        }
    }

    /// The surfaces of a messages value read as fields (`chunk.tool_calls`).
    fn list_field(&self, items: &Arc<[Value]>, name: &str) -> Result<Value, Fault> {
        if name == "tool_calls"
            && let Some(chat) = self.present_chat()
            && Arc::ptr_eq(items, &chat.views.messages)
        {
            return Ok(Value::List(Arc::clone(chat.call_view())));
        }
        // A value of derived messages alone may read no conversation (`message(...)`).
        let chat = if items.iter().any(|item| matches!(item, Value::Message(_))) {
            Some(self.chat()?)
        } else {
            None
        };
        // Each message with the roles whose views hold it.
        let messages = || {
            items.iter().filter_map(|item| match item {
                Value::Message(index) => {
                    let chat = chat.expect("a message of the conversation reads it");
                    Some((item, &chat.messages[*index].views))
                }
                Value::Built(built) => Some((item, &built.views)),
                _ => None,
            })
        };
        let role = |role: Role| -> Value {
            #[cfg(test)]
            if role == Role::Assistant {
                ASSISTANT_VIEW_BUILDS.set(ASSISTANT_VIEW_BUILDS.get() + 1);
            }
            Value::List(
                messages()
                    .filter(|(_, views)| views.contains(&role))
                    .map(|(item, _)| item.clone())
                    .collect(),
            )
        };
        Ok(match name {
            "tool_calls" => Value::List(crate::services::conversation::calls_of_messages(
                self.present_chat(),
                items,
            )),
            "tool_responses" => role(Role::Tool),
            "user_messages" => role(Role::User),
            "assistant_messages" => role(Role::Assistant),
            "system_messages" => role(Role::System),
            "developer_messages" => role(Role::Developer),
            "system_prompt" => self.system_prompt(items)?,
            _ => Value::Missing,
        })
    }

    /// The texts a string test reads in `value` (S-A-13, S-D-23), each with its place.
    /// The texts a string test searches in `value` (S-D-23): a message's content and its
    /// calls' texts, a call's argument values, a list's items' texts, each on its own.
    fn texts_of(&self, value: &Value) -> Result<Vec<Text>, Fault> {
        let mut out = Vec::new();
        self.collect_texts(value, true, &mut out)?;
        Ok(out)
    }

    /// Join scalar texts in order, checking the size before allocating the result.
    fn join_text(&self, value: &Value, separator: &str) -> Result<Text, Fault> {
        let mut texts = Vec::new();
        self.collect_texts(value, false, &mut texts)?;
        let mut size = separator
            .len()
            .saturating_mul(texts.len().saturating_sub(1));
        for text in &texts {
            size = size.saturating_add(text.text.len());
        }
        if let Some(limit) = self.limits.max_total_size
            && size as u64 > limit
        {
            return Err(Fault::oversized_text(format!(
                "join() text bytes: at least {}, exceeding max_total_bytes={limit}",
                limit + 1
            )));
        }
        let mut pieces = Vec::with_capacity(texts.len().saturating_mul(2));
        let separator: Arc<str> = Arc::from(separator);
        for (index, text) in texts.into_iter().enumerate() {
            let text = self.project_cut_argument(text)?;
            if index != 0 && !separator.is_empty() {
                pieces.push((Arc::clone(&separator), None));
            }
            let origin = (!matches!(text.place, Place::Built | Place::Slice(None)))
                .then(|| origin_of(&text));
            pieces.push((Arc::clone(text.text.as_arc()), origin));
        }
        let derived = joined(&pieces);
        if derived.runs.is_empty() {
            return Ok(Text::built(derived.text));
        }
        Ok(Text {
            text: derived.text.clone(),
            place: Place::Made(crate::services::value::Made {
                derived: Arc::new(derived),
                message: 0,
            }),
        })
    }

    fn collect_texts(&self, value: &Value, calls: bool, out: &mut Vec<Text>) -> Result<(), Fault> {
        match value {
            Value::Projected(_) => {
                return self.collect_texts(&self.materialized(value.clone()), calls, out);
            }
            Value::Text(text) => out.push(text.clone()),
            Value::PlacedScalar(scalar, place) => {
                out.push(self.project_cut_argument(scalar.to_text(place))?);
            }
            Value::Bool(_) | Value::Int(_) | Value::Float(_) => {
                out.push(Text::built(
                    value.scalar_text().expect("a scalar has a text"),
                ));
            }
            Value::Null | Value::Missing => {}
            Value::Json(json, place) => {
                if !calls && let Some(call) = place.argument_call() {
                    let mut values = Vec::new();
                    spans::argument_fields(json, place, &mut values)?;
                    match place.cut_call() {
                        Some(cut) => self.cut_argument_texts(cut, values, out)?,
                        None => out.extend(values.into_iter().map(|(path, text)| Text {
                            text: text.into(),
                            place: Place::CallField(call, path),
                        })),
                    }
                } else {
                    let mut texts = Vec::new();
                    json_texts(json, &mut texts)?;
                    out.extend(texts.into_iter().map(|text| Text {
                        text: text.into(),
                        place: place.clone(),
                    }));
                }
            }
            Value::Message(_) | Value::Built(_) => {
                if let Value::Text(text) = self.field(value, "content")? {
                    out.push(text);
                }
                // A message holds its calls' texts after its own (S-D-23, S-D-27).
                if calls {
                    match value {
                        Value::Message(index) => {
                            for call in self.chat()?.messages[*index].calls.clone() {
                                self.collect_texts(&Value::Call(call), calls, out)?;
                            }
                        }
                        Value::Built(built) => {
                            for call in built.call_values(self.present_chat()) {
                                self.collect_texts(&call, calls, out)?;
                            }
                        }
                        _ => unreachable!("a message"),
                    }
                }
            }
            Value::List(items) => {
                for item in items.iter() {
                    self.collect_texts(item, calls, out)?;
                }
            }
            Value::Unreadable(reason) => return Err(Fault::invalid_input(&**reason)),
            Value::Refused(refusal) => return Err(Fault::refused(refusal)),
            // A call holds the texts of its argument values; names, ids and keys are not
            // searched (S-D-23).
            Value::Call(_) | Value::DerivedCall(_) if calls => {
                // Decoding a call's arguments is a step: a stop ends the reading between calls
                // (S-B-24).
                self.check_stop()?;
                let arguments = self.call_texts(value)?;
                self.collect_texts(&arguments, calls, out)?;
            }
            Value::Call(_)
            | Value::DerivedCall(_)
            | Value::Tool(_)
            | Value::Item(..)
            | Value::Span(_)
            | Value::Window(_)
            | Value::WindowIds(_) => {
                return Err(Fault::unsupported(
                    "A string test of a whole call, tool, item, span or token window",
                    "test one of its text fields",
                ));
            }
        }
        Ok(())
    }

    /// The texts call `value` holds: its decoded arguments, or its `raw_arguments` when the
    /// argument text is not a JSON object and so names no argument (S-A-43), as Quarry
    /// searches such a call.
    pub(super) fn call_texts(&self, value: &Value) -> Result<Value, Fault> {
        if matches!(value, Value::DerivedCall(call) if call.cut.is_some()) {
            return self.field(value, "raw_arguments");
        }
        let arguments = self.field(value, "arguments")?;
        let index = match value {
            Value::Call(index) => *index,
            Value::DerivedCall(derived) => derived.call,
            _ => return Ok(arguments),
        };
        if self.chat()?.calls[index].unnamed(self.limits.max_nesting_depth) {
            return self.field(value, "raw_arguments");
        }
        Ok(arguments)
    }

    fn compare(
        &mut self,
        compare: Compare,
        children: &[NodeId],
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let ir = self.policy.ir();
        let literal = |id: NodeId| match &ir.node(id).op {
            Op::Int(text) => text.parse::<f64>().ok(),
            Op::Float(bits) => Some(f64::from_bits(*bits)),
            _ => None,
        };
        // A count compared with a constant stops at floor(n) + 1 (S-D-24, PM-42).
        let bound = match (literal(children[0]), literal(children[1])) {
            (None, Some(n)) => [Some(n), None],
            (Some(n), None) => [None, Some(n)],
            _ => [None, None],
        };
        let [a, b] = self.strict_two(|this, at| match bound[at] {
            Some(n) => this.bounded(children[at], n, env),
            None => this.value(children[at], env),
        })?;
        // A missing guarded model result (S-E-3) or an absent count or position
        // (S-D-24, S-D-25) makes every comparison of it false.
        let absent = |value: &Value, id| {
            matches!(value, Value::Missing)
                && (matches!(ir.node(id).op, Op::Call("compiler_form:if_refused"))
                    || self.pattern_number(id))
        };
        if absent(&a, children[0]) || absent(&b, children[1]) {
            return Ok(Value::Bool(false));
        }
        let null_test = |id: NodeId| matches!(ir.node(id).op, Op::Null);
        let holds = match compare {
            Compare::Eq | Compare::Ne => {
                let equal = if null_test(children[1]) {
                    if let Value::Refused(refusal) = &a {
                        return Err(Fault::refused(refusal));
                    }
                    a.is_null()
                } else if null_test(children[0]) {
                    if let Value::Refused(refusal) = &b {
                        return Err(Fault::refused(refusal));
                    }
                    b.is_null()
                } else {
                    equal(&a, &b)?
                };
                equal == (compare == Compare::Eq)
            }
            _ => ordered(&a, compare, &b)?,
        };
        Ok(Value::Bool(holds))
    }

    /// The value of `id`, a count compared with `n`: stopped at max(0, floor(n) + 1) when it
    /// is a count of matches or a sum of counts, which decides the comparison as the whole
    /// count would (S-D-24).
    fn bounded(&mut self, id: NodeId, n: f64, env: &mut Vec<Value>) -> Result<Value, Fault> {
        let cap = if n < 0.0 {
            0
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a non-negative floor saturates to the largest cap"
            )]
            let floor = n.floor() as usize;
            floor.saturating_add(1)
        };
        if matches!(
            &self.policy.ir().node(id).op,
            Op::Arith(crate::foundation::ir::Arith::Add)
        ) && self.is_count(id)
        {
            return self.bounded_sum(id, cap, env, &mut HashMap::new());
        }
        self.bounded_leaf(id, cap, env)
    }

    fn bounded_sum(
        &mut self,
        id: NodeId,
        cap: usize,
        env: &mut Vec<Value>,
        memo: &mut HashMap<NodeId, Result<Value, Fault>>,
    ) -> Result<Value, Fault> {
        let shared = self.plan.readers[id.index()] > 1;
        if shared && let Some(value) = memo.get(&id).cloned() {
            self.check_stop()?;
            if !self.settled_only
                && self.in_budget
                && self.meter.as_ref().is_some_and(MatchMeter::cuts)
            {
                return Err(self.budget_stop());
            }
            return value;
        }
        let node = self.policy.ir().node(id);
        let value = match &node.op {
            // Each term of a sum of counts is bounded alike (PM-42); every node in the DAG is
            // already validated by `is_count` so shared sub-expressions are evaluated once.
            Op::Arith(crate::foundation::ir::Arith::Add) => {
                let mut terms = self.strict(2, |this, at| {
                    this.bounded_sum(node.children[at], cap, env, memo)
                })?;
                let b = terms.pop().expect("two terms");
                let a = terms.pop().expect("two terms");
                arithmetic(&a, crate::foundation::ir::Arith::Add, &b)
            }
            _ => self.bounded_leaf(id, cap, env),
        };
        if shared {
            memo.insert(id, value.clone());
        }
        value
    }

    fn bounded_leaf(
        &mut self,
        id: NodeId,
        cap: usize,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let node = self.policy.ir().node(id);
        match &node.op {
            Op::Pattern {
                strings,
                read: PatternRead::Count,
                at_least,
            } => self.pattern(id, strings, PatternRead::Count, *at_least, Some(cap), env),
            // `len($s.spans(...))` stops at the cap too (PM-42), as does `len()` of a filter,
            // `outermost()` or `union()` of spans read one at a time (S-C-13).
            Op::Call("compiler_form:len" | "compiler_form:count")
                if let Some(names) = self.spans_of(node.children[0]) =>
            {
                self.span_count(node.children[0], &names, Some(cap), env)
            }
            Op::Call("compiler_form:len" | "compiler_form:count")
                if self.span_list(node.children[0]) =>
            {
                match self.span_reader(node.children[0], id, env)? {
                    Some(stream) => Ok(Value::Int(Int::Small(as_i64(self.stream_count(
                        stream,
                        Some(cap),
                        env,
                    )?)))),
                    None => self.value(id, env),
                }
            }
            _ => self.value(id, env),
        }
    }

    /// Whether `id` is a count or position of matches, or arithmetic over one.
    fn pattern_number(&self, id: NodeId) -> bool {
        let mut stack = vec![id];
        let mut seen = HashSet::new();
        while let Some(current) = stack.pop() {
            if !seen.insert(current) {
                continue;
            }
            let node = self.policy.ir().node(current);
            match &node.op {
                Op::Pattern {
                    read: PatternRead::Count | PatternRead::Position,
                    ..
                } => return true,
                Op::Arith(_) => stack.extend(node.children.iter().copied()),
                _ => {}
            }
        }
        false
    }

    /// The strings of `id` when it is `$s.spans(value)`.
    fn spans_of(&self, id: NodeId) -> Option<Box<[crate::foundation::ir::PatternId]>> {
        let node = self.policy.ir().node(id);
        match &node.op {
            Op::Pattern {
                strings,
                read: PatternRead::Spans,
                ..
            } if node.children.len() == 1 => Some(strings.clone()),
            _ => None,
        }
    }

    /// Whether `id` is a count of matches, a count of a string's spans, or a sum of such
    /// counts, which never decreases as its matches grow.
    fn is_count(&self, id: NodeId) -> bool {
        let mut stack = vec![id];
        let mut seen = HashSet::new();
        while let Some(current) = stack.pop() {
            if !seen.insert(current) {
                continue;
            }
            let node = self.policy.ir().node(current);
            match &node.op {
                Op::Pattern {
                    read: PatternRead::Count,
                    ..
                } => {}
                Op::Call("compiler_form:len" | "compiler_form:count")
                    if self.span_list(node.children[0]) => {}
                Op::Arith(crate::foundation::ir::Arith::Add) => {
                    stack.extend(node.children.iter().copied());
                }
                _ => return false,
            }
        }
        true
    }

    /// A test of declared strings (S-D-23 to S-D-25, S-D-29), read from the pattern bank's
    /// job of each text.
    fn pattern(
        &mut self,
        id: NodeId,
        names: &[crate::foundation::ir::PatternId],
        read: PatternRead,
        at_least: Option<AtLeast>,
        cap: Option<usize>,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let policy = self.policy;
        let node = policy.ir().node(id);
        // Over declared strings, `0 of` is true and `N of` with N past their number is false,
        // whatever the text (S-B-4).
        if read == PatternRead::Test {
            match at_least {
                Some(AtLeast::Count(0)) => return Ok(Value::Bool(true)),
                Some(AtLeast::Count(n)) if n > names.len() as u64 => {
                    return Ok(Value::Bool(false));
                }
                _ => {}
            }
        }
        // `#s` or `@s` written alone over a tool call or a tool definition reads its
        // `content`, which neither has: there is no count or position (S-D-24, S-D-25).
        let read_node = policy.ir().node(node.children[0]);
        if read != PatternRead::Test
            && read_node.op == Op::Field("content".into())
            && matches!(
                policy.ir().node(read_node.children[0]).ty,
                Ty::ToolCall | Ty::ToolDefinition
            )
        {
            return Ok(Value::Missing);
        }
        if read == PatternRead::Spans {
            return self.string_spans(id, names, env);
        }
        let value = self.value(node.children[0], env)?;
        let texts = self.texts_of(&value)?;
        self.check_stop()?;
        let bank = policy.bank();
        match read {
            PatternRead::Test => {
                // Each text's job is looked up when a string first reaches it.
                let mut jobs: Vec<Option<Arc<Job>>> = vec![None; texts.len()];
                let need = match at_least {
                    None => 1,
                    Some(AtLeast::All) => names.len() as u64,
                    Some(AtLeast::Count(n)) => n,
                };
                let mut held = 0u64;
                for name in names {
                    let mut found = false;
                    for (text, job) in texts.iter().zip(jobs.iter_mut()) {
                        let job = match job {
                            Some(job) => Arc::clone(job),
                            None => Arc::clone(job.insert(self.job(text.text.as_arc()))),
                        };
                        if self.search(text.text.len(), || bank.holds(&job, *name, &text.text))? {
                            found = true;
                            break;
                        }
                    }
                    if found {
                        held += 1;
                        if held >= need {
                            return Ok(Value::Bool(true));
                        }
                    }
                }
                Ok(Value::Bool(false))
            }
            PatternRead::Count => {
                // One remaining allowance across the texts: a count that reached its bound
                // searches no further (S-D-24, PM-42).
                let mut count = 0usize;
                for text in &texts {
                    #[cfg(feature = "fakes")]
                    crate::services::work::record(crate::services::work::Work::FixedTextRead, 1);
                    let remaining = cap.map(|cap| cap - count);
                    let job = self.job(text.text.as_arc());
                    count += self.search(text.text.len(), || {
                        bank.count(&job, names, &text.text, remaining)
                    })?;
                    if let Some(cap) = cap
                        && count >= cap
                    {
                        count = cap;
                        break;
                    }
                }
                Ok(Value::Int(Int::Small(as_i64(count))))
            }
            PatternRead::Position => {
                if texts.len() != 1 || matches!(value, Value::Json(..) | Value::List(_)) {
                    return Ok(Value::Missing);
                }
                let text = &texts[0].text;
                let job = self.job(text.as_arc());
                let first = self.search(text.len(), || {
                    names
                        .iter()
                        .filter_map(|name| {
                            bank.sequence(&job, *name, text, Some(1)).first().copied()
                        })
                        .min()
                })?;
                Ok(first.map_or(Value::Missing, |(start, _)| {
                    Value::Int(Int::Small(as_i64(text[..start].chars().count())))
                }))
            }
            PatternRead::Spans => unreachable!("spans are read before their texts"),
        }
    }

    /// The pattern bank's job of `text`, once per scan.
    fn job(&mut self, text: &Arc<str>) -> Arc<Job> {
        let address = Arc::as_ptr(text).cast::<u8>() as usize;
        let jobs = &self.scan.jobs;
        if let Some((_, job)) = jobs
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&address)
        {
            return Arc::clone(job);
        }
        // Found or made outside the scan's lock: a long text's digest does not hold up the
        // bindings reading other texts.
        let job = self
            .policy
            .bank()
            .job_in(&self.scan.tier1, text, self.scan.keeps_results);
        let mut jobs = jobs.write().unwrap_or_else(PoisonError::into_inner);
        let (_, kept) = jobs
            .entry(address)
            .or_insert_with(|| (Arc::clone(text), job));
        Arc::clone(kept)
    }

    /// Supplied finder providers consume the original messages.
    fn renders_spans(&self, alias: &str) -> bool {
        self.effects.native_finder(alias) || !self.policy.finders().contains_key(alias)
    }

    fn effect(
        &mut self,
        id: NodeId,
        children: &[NodeId],
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        if self.no_effects || (self.settled_only && !self.projects_model_reply(id)) {
            return Err(Self::unsettled());
        }
        let class = self.policy.ir().own_cost(id);
        // The call's input is read first, so the cheaper calls inside it go before it
        // (S-B-10).
        let policy = self.policy;
        let ir = policy.ir();
        let mut inputs = children
            .iter()
            .copied()
            .filter(|&child| !matches!(ir.node(child).op, Op::Alias(_)));
        let count = inputs.clone().count();
        let arguments = self.with_finder_prerequisite_at(
            class == Cost::Finder,
            self.plan.schedule.own[id.index()].level,
            |run| {
                run.strict(count, |this, _| {
                    this.value(inputs.next().expect("an input"), env)
                })
            },
        );
        let arguments = match arguments {
            Ok(arguments) => arguments,
            Err(fault) if fault.is_pending() => {
                self.finder_pending |= class == Cost::Finder && fault.wait().is_in_flight();
                return Err(self.pending_argument(id, class, fault, true));
            }
            Err(fault) => return Err(fault),
        };
        self.effect_with_arguments(id, arguments, env)
    }

    fn effect_with_arguments(
        &mut self,
        id: NodeId,
        arguments: SmallVec<[Value; 2]>,
        env: &[Value],
    ) -> Result<Value, Fault> {
        let ir = self.policy.ir();
        let node = ir.node(id);
        let Op::Model { alias, operation } = &node.op else {
            unreachable!("an effect request reads a model node");
        };
        let operation = *operation;
        let children = &node.children;
        let class = ir.own_cost(id);
        // The stock finders take rendered input. A supplied finder provider takes messages
        // and reads its reply through the same decoder as any other spans provider.
        if operation == "compiler_form:model.spans" {
            let threshold = self.spans_threshold(children.get(1).copied(), arguments.get(1));
            if self.renders_spans(alias) {
                return self.model_spans(id, alias, &arguments, threshold?);
            }
            threshold?;
        }
        // A model input with no message, such as an index past the end, makes no call
        // (S-C-5, S-E-3); its value is missing, so every comparison of it is false.
        let empty = match arguments.first() {
            Some(Value::Missing | Value::Null) => true,
            Some(item @ Value::Item(..)) => empty_input_item(item, self.input),
            Some(Value::List(items)) if !items.is_empty() => {
                items.iter().all(|item| empty_input_item(item, self.input))
            }
            Some(Value::List(_)) => {
                operation != "compiler_form:model.classify"
                    || !self
                        .policy
                        .tokens()
                        .get(alias)
                        .is_some_and(|tokens| tokens.request.indexed_messages)
            }
            _ => false,
        };
        if empty && !self.settled_only {
            if operation == crate::foundation::ir::INPUT_TOKENS {
                self.require_site(id, class)?;
            }
            return Ok(Value::Missing);
        }
        if !self.settled_only {
            self.require_site(id, class)?;
        }
        // A token window is classified with every window of its cut (S-E-56).
        if operation == "compiler_form:model.classify"
            && let Some(Value::Window(window)) = arguments.first()
        {
            return self.classify_window(id, alias, window);
        }
        let mut request = Request {
            effect: Effect::Model {
                alias: alias.clone(),
                operation,
            },
            arguments: arguments.into_vec(),
        };
        self.request_message_head(children.first().copied(), &mut request);
        if self.settled_only {
            return unrefused(self.recorded_score_reply(&request)?, &request.effect);
        }
        self.check_model_input(&request)?;
        self.with_finder_prerequisite_at(
            class == Cost::Finder,
            self.plan.schedule.own[id.index()].level,
            |run| run.within_input_limit(id, &request, class),
        )?;
        let reply = self.asked(id, class, &request)?;
        self.record_score_note(id, env, &request, &reply);
        let reply = self.finder_reply(&request, reply)?;
        unrefused(reply, &request.effect)
    }

    fn check_model_input(&self, request: &Request) -> Result<(), Fault> {
        // An unreadable message, or a media part no model or transform can read, fails the
        // rule that sends it (S-A-26, S-A-29, S-A-44).
        // A registered score builder may drop parts, so its request checks what survives it.
        let check_media = match &request.effect {
            Effect::Model {
                alias,
                operation: "compiler_form:model.score",
            } => !self
                .policy
                .tokens()
                .get(alias)
                .is_some_and(|tokens| tokens.request.hosts("score")),
            Effect::Model {
                alias,
                operation: "compiler_form:model.classify",
            } => !self
                .policy
                .tokens()
                .get(alias)
                .is_some_and(|tokens| tokens.request.indexed_messages),
            Effect::Model { .. } => true,
        };
        for argument in &request.arguments {
            self.sendable_with_media(argument, check_media)?;
        }
        Ok(())
    }

    fn record_score_note(&mut self, id: NodeId, env: &[Value], request: &Request, reply: &Value) {
        if self.score_notes.is_some()
            && matches!(reply, Value::Float(_))
            && matches!(
                request.effect,
                Effect::Model {
                    operation: "compiler_form:model.score",
                    ..
                }
            )
            && let Some(note) = self.effects.score_note(request)
        {
            let key = self.key(id, env);
            if let Some(notes) = &mut self.score_notes {
                notes.insert(key, note);
            }
        }
    }

    fn score_note(
        &self,
        model: NodeId,
        env: &[Value],
    ) -> Option<Arc<crate::services::effect::VerdictNote>> {
        self.score_notes
            .as_ref()?
            .get(&self.key(model, env))
            .cloned()
    }

    /// The one score a settled expression read, when it can be attributed in this frame.
    fn score_source(
        &mut self,
        roots: impl IntoIterator<Item = NodeId>,
        env: &mut Vec<Value>,
    ) -> Option<NodeId> {
        self.with_settled_only(true, |this| this.settled_score_source(roots, env))
    }

    fn settled_score_source(
        &mut self,
        roots: impl IntoIterator<Item = NodeId>,
        env: &mut Vec<Value>,
    ) -> Option<NodeId> {
        let ir = self.policy.ir();
        let mut pending: Vec<_> = roots.into_iter().collect();
        let mut seen = HashSet::new();
        let mut score = None;
        while let Some(at) = pending.pop() {
            if !seen.insert(at) {
                continue;
            }
            let node = ir.node(at);
            match &node.op {
                Op::Model {
                    operation: "compiler_form:model.score",
                    ..
                } if score.is_none_or(|prior| prior == at) => score = Some(at),
                Op::Model { .. } if ir.own_cost(at) >= Cost::Finder => return None,
                Op::CallRule(_) | Op::Child(_) => return None,
                Op::Quantifier(_) | Op::Filter | Op::Map | Op::Frame | Op::Exists | Op::Flow(_) => {
                    if ir.facts(at).cost >= Cost::Finder {
                        return None;
                    }
                    continue;
                }
                Op::Cond => {
                    let test = node.children[0];
                    pending.push(test);
                    match self.truth(test, env) {
                        K::T => pending.push(node.children[1]),
                        K::F => pending.push(node.children[2]),
                        _ => return None,
                    }
                    continue;
                }
                Op::And | Op::Or | Op::AtLeast(_) => {
                    let need = match node.op {
                        Op::Or => 1,
                        Op::AtLeast(AtLeast::Count(count)) => count,
                        _ => node.children.len() as u64,
                    };
                    if need == 0 {
                        continue;
                    }
                    let order = self.ordered_operands(at, &node.children, env);
                    let (mut held, mut failed) = (0, 0);
                    for &position in order.positions() {
                        let child = node.children[position];
                        pending.push(child);
                        match self.truth(child, env) {
                            K::T => held += 1,
                            K::F => failed += 1,
                            _ => {}
                        }
                        if held >= need || node.children.len() as u64 - failed < need {
                            break;
                        }
                    }
                    continue;
                }
                _ => {}
            }
            pending.extend(node.children.iter().copied());
        }
        score
    }

    /// The finite reply to the call `request` of node `id`, a call of `class`, or the wait for
    /// it.
    fn asked(&mut self, id: NodeId, class: Cost, request: &Request) -> Result<Value, Fault> {
        if self.settled_only {
            return self.recorded_score_reply(request);
        }
        let price = self.plan.schedule.own[id.index()];
        let level = self.scheduled_level(class, price.level);
        // A resolved call is read even past the deadline: the effects answer the stop only for
        // a call that has not resolved (S-B-24).
        // Once an answer that opens cheaper work settled in this walk, no call is asked until
        // the walk starts again from the cheapest class, but an answer already resolved is
        // read, so the answers of independent items that resolved together settle in one walk.
        // A read whose reply has not arrived is unsettled, as one that asks is, so no read past
        // it decides, and no answer past it is read before the walks start again (S-B-12). Out
        // of such a walk, a spare ask past an unsettled leaf is only offered to the window
        // (S-B-10, [`Run::walk`]).
        let reply = if self.answers_only() {
            let reply = self.settled_reply(class, level, request, Some(id))?;
            self.note_ask();
            reply
        } else {
            self.note_ask();
            if self.unsettled {
                // Past an unsettled paid leaf the answer is not read this round (S-B-12);
                // the ask only offers the call to the dispatch window.
                let offered = self.scheduled_effect_read(request, Some(id), true, None, None);
                self.finder_pending |= class == Cost::Finder || self.finder_prerequisite.is_some();
                let wait = if matches!(offered, ScheduledRead::InFlight) {
                    Wait::in_flight(level)
                } else {
                    self.held(level)
                };
                return Err(Fault::suspended(wait.with_kind(class)));
            }
            match self.effect_read(request, Some(id), true) {
                ScheduledRead::Ready(reply) => reply,
                ScheduledRead::InFlight => return Err(self.suspend_request(class, level, true)),
                ScheduledRead::Held => return Err(self.suspend_request(class, level, false)),
            }
        };
        self.note_settled_call(id, price, &reply);
        let reply = reply?;
        finite(&reply)?;
        Ok(reply)
    }

    fn projects_model_reply(&self, id: NodeId) -> bool {
        self.chunk_replies
            && matches!(
                self.policy.ir().node(id).op,
                Op::Model {
                    operation: "compiler_form:model.score" | "compiler_form:model.classify",
                    ..
                }
            )
    }

    fn recorded_score_reply(&self, request: &Request) -> Result<Value, Fault> {
        let reply = self
            .effects
            .recorded_score_reply(request)
            .ok_or_else(Self::unsettled)??;
        finite(&reply)?;
        Ok(reply)
    }

    fn note_ask(&mut self) {
        for ledger in &mut self.ledgers {
            ledger.asked = true;
        }
        self.asks += 1;
    }

    /// Reads an already settled reply during a walk that opened cheaper work.
    fn settled_reply(
        &mut self,
        kind: Cost,
        level: Level,
        request: &Request,
        site: Option<NodeId>,
    ) -> Result<Result<Value, Fault>, Fault> {
        if self.unsettled {
            return Err(Fault::suspended(self.held(level)));
        }
        match self.effect_read(request, site, false) {
            ScheduledRead::Ready(reply) => Ok(reply),
            waiting @ (ScheduledRead::InFlight | ScheduledRead::Held) => {
                Err(self.suspend_request(kind, level, matches!(waiting, ScheduledRead::InFlight)))
            }
        }
    }

    fn suspend_request(&mut self, kind: Cost, level: Level, in_flight: bool) -> Fault {
        let wait = if in_flight {
            Wait::in_flight(level)
        } else {
            self.held(level)
        };
        self.finder_pending |= kind == Cost::Finder || self.finder_prerequisite.is_some();
        self.suspend(wait.with_kind(kind))
    }

    /// Lets the walk read newly reachable cheaper work before the next ask (S-B-10).
    fn note_settled_call<T>(&mut self, id: NodeId, price: Price, result: &Result<T, Fault>) {
        if let Some(mut reopen) = self.fresh
            && !self.unsettled
            && !self.settled_only
            && !result
                .as_ref()
                .is_err_and(|fault| fault.is_stop() || fault.is_pending())
        {
            if let Some(opened) =
                self.plan.opens[id.index()].filter(|&opened| opened < price.estimate)
            {
                let level = opened.level();
                reopen.min = Some(reopen.min.map_or(level, |min| min.min(level)));
            }
            reopen.finder |= self.plan.opens_finder[id.index()];
            self.fresh = Some(reopen);
        }
    }

    /// Whether the messages of `value` can be sent to a model or a transform.
    fn sendable(&self, value: &Value) -> Result<(), Fault> {
        self.sendable_with_media(value, true)
    }

    fn sendable_with_media(&self, value: &Value, check_media: bool) -> Result<(), Fault> {
        match value {
            Value::Message(index) => {
                let message = &self.chat()?.messages[*index];
                if let Some(reason) = &message.unreadable {
                    return Err(Fault::invalid_input(&**reason));
                }
                if let Err(reason) = &message.content {
                    return Err(Fault::invalid_input(&**reason));
                }
                if check_media && let Some(reason) = &message.media {
                    return Err(Fault::invalid_input(&**reason));
                }
                Ok(())
            }
            Value::Built(built) => {
                if let Some(reason) = &built.unreadable {
                    return Err(Fault::invalid_input(&**reason));
                }
                if check_media && let Some(reason) = &built.media {
                    return Err(Fault::invalid_input(&**reason));
                }
                self.built_content(built).map(|_| ())
            }
            Value::List(items) => items
                .iter()
                .try_for_each(|item| self.sendable_with_media(item, check_media)),
            Value::Unreadable(reason) => Err(Fault::invalid_input(&**reason)),
            Value::Refused(refusal) => Err(Fault::refused(refusal)),
            _ => Ok(()),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one arm per catalog function keeps each meaning in one place"
    )]
    fn call(
        &mut self,
        id: NodeId,
        function: &'static str,
        children: &[NodeId],
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        if let Some(value) = self.builtin_message_edit(id, function, children, env) {
            return value;
        }
        let name_of = |this: &Self, at: usize| -> Arc<str> {
            let Some(Value::Text(text)) = this.plan.literals[children[at].index()].as_deref()
            else {
                unreachable!("the checker requires a literal name");
            };
            Arc::clone(text.text.as_arc())
        };
        match function {
            "compiler_form:len" | "compiler_form:count" => {
                // A string's spans are counted text by text, never kept (S-C-13).
                if let Some(names) = self.spans_of(children[0]) {
                    return self.span_count(children[0], &names, None, env);
                }
                // So are a filter, `outermost()` and `union()` of them, one span at a time.
                if let Some(stream) = self.span_stream(children[0], env)? {
                    let count = self.stream_count(stream, None, env)?;
                    return Ok(Value::Int(Int::Small(as_i64(count))));
                }
                length(&self.projectable_value(children[0], env)?)
            }
            "compiler_form:sha256" => match self.value(children[0], env)? {
                Value::Text(text) => {
                    #[cfg(feature = "fakes")]
                    crate::services::work::record(crate::services::work::Work::FixedTextRead, 1);
                    Ok(Value::Text(Text::built(sha256_hex(text.text.as_bytes()))))
                }
                Value::Refused(refusal) => Err(Fault::refused(&refusal)),
                _ => Ok(Value::Missing),
            },
            "compiler_form:join" => {
                let mut operands = self.strict(2, |this, at| match at {
                    0 => this.expanded_value(children[0], env),
                    _ => this.value(children[1], env),
                })?;
                let separator = match operands.pop().expect("a join has a separator") {
                    Value::Text(text) => Arc::clone(text.text.as_arc()),
                    Value::Refused(refusal) => return Err(Fault::refused(&refusal)),
                    _ => Arc::from(""),
                };
                let value = operands.pop().expect("a join has values");
                Ok(Value::Text(self.join_text(&value, &separator)?))
            }
            "compiler_form:refused" | "compiler_form:if_refused" => {
                let read = self.value(children[0], env);
                let refused = is_refused(&read);
                if function == "compiler_form:refused" {
                    if refused {
                        Ok(Value::Bool(true))
                    } else {
                        read.map(|_| Value::Bool(false))
                    }
                } else if refused {
                    self.value(children[1], env)
                } else {
                    read
                }
            }
            "function:user_said" | "function:assistant_said" => {
                let needle = name_of(self, 0);
                let case_sensitive = self.value(children[1], env)?.as_bool() == Some(true);
                let surface = if function == "function:user_said" {
                    Surface::UserMessages
                } else {
                    Surface::AssistantMessages
                };
                let view = self.view(surface)?;
                self.said(&needle, case_sensitive, &view)
            }
            "function:called_tool" => {
                let wanted = name_of(self, 0);
                let calls = self.view(Surface::ToolCalls)?;
                self.any_call(&calls, |name| *name == *wanted)
            }
            "function:has_tool" | "function:has_tools" => {
                let chat = self.chat()?;
                let tools = chat
                    .tools
                    .as_ref()
                    .map_err(|reason| Fault::invalid_input(&**reason))?;
                let names: Vec<Arc<str>> =
                    (0..children.len()).map(|at| name_of(self, at)).collect();
                Ok(Value::Bool(names.iter().all(|wanted| {
                    tools.iter().any(|tool| *tool.name.text == **wanted)
                })))
            }
            "function:get_tool_calls" | "function:count_tool_calls" => {
                let wanted = name_of(self, 0);
                let calls = self.view(Surface::ToolCalls)?;
                let chat = self.chat()?;
                let mut out = Vec::new();
                for item in calls.iter() {
                    let Some(index) = call_index(item) else {
                        continue;
                    };
                    let call = &chat.calls[index];
                    match &call.name {
                        Ok(name) if call.unreadable.is_none() => {
                            if *name.text == *wanted {
                                out.push(item.clone());
                            }
                        }
                        Ok(_) | Err(_) => out.push(Value::Unreadable(
                            call.unreadable
                                .clone()
                                .unwrap_or_else(|| Arc::from("the tool call is unreadable")),
                        )),
                    }
                }
                let list = Value::List(out.into());
                if function == "function:count_tool_calls" {
                    length(&list)
                } else {
                    Ok(list)
                }
            }
            "function:get_tool_responses" => {
                let wanted = name_of(self, 0);
                let candidates = self.response_candidates()?;
                let mut out = Vec::new();
                for item in candidates.iter() {
                    match self.field(item, "name") {
                        Ok(Value::Text(name)) if *name.text == *wanted => out.push(item.clone()),
                        Err(fault) => out.push(Value::Unreadable(fault.message)),
                        _ => {}
                    }
                }
                Ok(Value::List(out.into()))
            }
            "function:call_sequence" => {
                let calls = self.view(Surface::ToolCalls)?;
                let chat = self.chat()?;
                Ok(Value::List(
                    calls
                        .iter()
                        .filter_map(|item| call_index(item).map(|index| &chat.calls[index]))
                        .map(|call| match (&call.unreadable, &call.name) {
                            (None, Ok(name)) => Value::Text(name.clone()),
                            (Some(reason), _) | (None, Err(reason)) => {
                                Value::Unreadable(Arc::clone(reason))
                            }
                        })
                        .collect(),
                ))
            }
            "function:has_sequence" => {
                let names: Vec<Arc<str>> =
                    (0..children.len()).map(|at| name_of(self, at)).collect();
                self.has_sequence(&names)
            }
            "compiler_form:message" => self.message(children, env),
            "compiler_form:union" => {
                let spans = self.union_spans(children, env, None)?;
                Ok(Value::List(spans.into_iter().map(Value::Span).collect()))
            }
            "compiler_form:text.extract" => self.text_extract(children, env),
            "function:extract" => self.messages_extract(children, env),
            "compiler_form:outermost" => {
                let spans = self.span_operand(children[0], env, None)?;
                Ok(Value::List(
                    super::span::outermost_checked(&spans)?
                        .into_iter()
                        .map(Value::Span)
                        .collect(),
                ))
            }
            other => Err(Fault::unsupported(
                &format!(
                    "{}()",
                    other.split_once(':').map_or(other, |(_, name)| name)
                ),
                "rewrite the rule without it",
            )),
        }
    }

    /// `user_said` and `assistant_said` (S-D-33): some message of the view contains the text,
    /// as a `nocase` literal unless `case_sensitive`, folded by strong Kleene over the
    /// messages (S-A-40).
    fn said(
        &mut self,
        needle: &str,
        case_sensitive: bool,
        view: &Arc<[Value]>,
    ) -> Result<Value, Fault> {
        if needle.is_empty() {
            return Ok(Value::Bool(false));
        }
        let written = needle;
        let needle = if case_sensitive {
            needle.to_owned()
        } else {
            needle.to_lowercase()
        };
        let input = self.input;
        let chat = chat_of(input)?;
        // Each message's text, with the conversation's message whose lowercase copy is kept.
        let mut messages = Vec::with_capacity(view.len());
        let mut failure = None;
        for item in view.iter() {
            match self.field(item, "content") {
                Ok(Value::Text(text)) => match item {
                    Value::Message(index) => messages.push((text, Some(&chat.messages[*index]))),
                    _ => messages.push((text, None)),
                },
                Ok(_) => {}
                Err(fault) => {
                    failure.get_or_insert(fault);
                }
            }
        }
        // A `nocase` search times its lowercase copy with its search (S-B-31); the copy is
        // made once per message and scan (PM-49).
        self.check_stop()?;
        // A needle the policy writes is read from each text's literal pass (PM-13).
        let literal = self.policy.bank().said(written, case_sensitive);
        let mut found = false;
        let bank = self.policy.bank();
        for (text, message) in &messages {
            found = match (literal, message) {
                (Some(literal), _) => {
                    let job = self.job(text.text.as_arc());
                    self.search(text.text.len(), || bank.said_in(&job, literal, &text.text))?
                }
                _ if case_sensitive => {
                    self.search(text.text.len(), || contains(&text.text, &needle))?
                }
                (None, Some(message)) => self.search(text.text.len(), || {
                    message
                        .lowercase()
                        .is_some_and(|text| contains(text, &needle))
                })?,
                (None, None) => self.search(text.text.len(), || {
                    contains(&text.text.to_lowercase(), &needle)
                })?,
            };
            if found {
                break;
            }
        }
        match (found, failure) {
            (true, _) => Ok(Value::Bool(true)),
            (false, Some(fault)) => Err(fault),
            (false, None) => Ok(Value::Bool(false)),
        }
    }

    /// Some call's name satisfies `test`, by strong Kleene over the calls (S-A-26, S-A-40).
    fn any_call(&self, calls: &Arc<[Value]>, test: impl Fn(&str) -> bool) -> Result<Value, Fault> {
        let mut failure = None;
        for call in calls.iter() {
            match self.field(call, "name") {
                Ok(Value::Text(name)) if test(&name.text) => return Ok(Value::Bool(true)),
                Ok(_) => {}
                Err(fault) => {
                    failure.get_or_insert(fault);
                }
            }
        }
        failure.map_or(Ok(Value::Bool(false)), Err)
    }

    /// `has_sequence` (S-C-25): some run of consecutive calls has the names in order, by
    /// strong Kleene over the runs, an unreadable call's name being unknown.
    fn has_sequence(&self, names: &[Arc<str>]) -> Result<Value, Fault> {
        // S-C-28's rolling form, one pass over the calls: `steps[t]` is whether the run
        // ending at the latest call matches the first t + 1 names, strong Kleene, with the
        // error of the earliest unreadable call a still-eligible run passes through (S-C-25,
        // S-C-41).
        #[derive(Clone)]
        enum Step {
            T,
            F,
            E(usize, Fault),
        }
        let and = |a: &Step, b: Step| match (a, b) {
            (Step::F, _) | (_, Step::F) => Step::F,
            (Step::T, b) => b,
            (Step::E(p, a), Step::E(q, b)) => {
                if *p <= q {
                    Step::E(*p, a.clone())
                } else {
                    Step::E(q, b)
                }
            }
            (a @ Step::E(..), Step::T) => a.clone(),
        };
        if names.is_empty() {
            return Ok(Value::Bool(false));
        }
        let calls = self.view(Surface::ToolCalls)?;
        let mut steps: Vec<Step> = vec![Step::F; names.len()];
        let mut result: Option<(usize, Fault)> = None;
        for (index, call) in calls.iter().enumerate() {
            let name = match self.field(call, "name") {
                Ok(Value::Text(name)) => Ok(name.text),
                Ok(_) => Ok("".into()),
                Err(fault) => Err(fault),
            };
            let matches = |wanted: &str| match &name {
                Ok(name) if **name == *wanted => Step::T,
                Ok(_) => Step::F,
                Err(fault) => Step::E(index, fault.clone()),
            };
            for t in (0..names.len()).rev() {
                let before = if t == 0 { &Step::T } else { &steps[t - 1] };
                steps[t] = and(before, matches(&names[t]));
            }
            match &steps[names.len() - 1] {
                Step::T => return Ok(Value::Bool(true)),
                Step::E(position, fault) => {
                    if result.as_ref().is_none_or(|(known, _)| position < known) {
                        result = Some((*position, fault.clone()));
                    }
                }
                Step::F => {}
            }
        }
        match result {
            Some((_, fault)) => Err(fault),
            None => Ok(Value::Bool(false)),
        }
    }

    /// The members of rule `rule` whose verdict the canonical evaluation of its condition
    /// `root` accepted as true in recorded fold order (S-F-26, S-G-34). Returns `None` for a rule that is
    /// neither composed nor a caller of a composed rule.
    fn children(&mut self, rule: usize, root: NodeId, env: &mut Vec<Value>) -> Option<Vec<Member>> {
        let declarations = self.policy.declarations();
        if declarations[rule].groups.is_empty() && !declarations[rule].is_owner() {
            return None;
        }
        // Every rule the calls reach, through the rules they call, in the order the calls are
        // linked (S-F-26); the loader rejects a cycle of calls.
        let mut reached: Vec<usize> = Vec::new();
        let mut pending: Vec<usize> = vec![rule];
        while let Some(caller) = pending.pop() {
            let calls: Vec<usize> = declarations[caller]
                .groups
                .iter()
                .filter_map(|group| match group.kind {
                    GroupKind::Call(member) => Some(member),
                    _ => None,
                })
                .filter(|member| !reached.contains(member))
                .collect();
            for member in calls.iter().rev() {
                pending.push(*member);
            }
            reached.extend(calls);
        }
        let called: Vec<usize> = reached
            .into_iter()
            .filter(|member| declarations[*member].is_owner())
            .collect();
        if !declarations[rule].is_owner() && called.is_empty() {
            return None;
        }
        let mut found = Vec::new();
        self.with_settled_only(true, |this| {
            this.accepted(
                root,
                env,
                &mut found,
                &mut HashSet::new(),
                &mut HashSet::new(),
            );
        });
        let available: Vec<_> = std::iter::once(rule)
            .chain(called)
            .flat_map(|owner| members_of(&declarations[owner], declarations))
            .collect();
        let mut children = Vec::new();
        for accepted in found {
            for (_, member) in available.iter().filter(|(index, _)| *index == accepted) {
                if !children.contains(member) {
                    children.push(member.clone());
                }
            }
        }
        Some(children)
    }

    /// Reads `id` as the canonical evaluation does, over settled values only, and adds to
    /// `found` each child and called rule's member it accepts as true (S-F-26): the operands
    /// of a fold up to the one that decides it, a quantifier's items up to the deciding one,
    /// in their recorded walk order, and an item's
    /// membership unless the body settled first and decided the item; a conditional's test
    /// and the branch it takes. A member whose
    /// result arrived after a lower-indexed operand decided is not reached. Only parts that
    /// hold a child or a call are walked; a child's own condition is not, since its members
    /// are not its owner's.
    #[expect(
        clippy::mutable_key_type,
        reason = "MemoKey hashes immutable value bytes; Text OnceLock only caches its digest"
    )]
    fn accepted(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
        found: &mut Vec<usize>,
        seen: &mut HashSet<(Option<usize>, MemoKey)>,
        seen_calls: &mut HashSet<(usize, usize)>,
    ) {
        if !self.plan.reads_member[id.index()] {
            return;
        }
        if (self.plan.hoisted[id.index()] || self.plan.readers[id.index()] > 1)
            && !seen.insert((self.frame, self.key(id, env)))
        {
            return;
        }
        let policy = self.policy;
        let node = policy.ir().node(id);
        let need = match &node.op {
            Op::Or => Some(1),
            Op::And | Op::AtLeast(AtLeast::All) => Some(node.children.len() as u64),
            Op::AtLeast(AtLeast::Count(n)) => Some(*n),
            _ => None,
        };
        if let Some(need) = need {
            let total = node.children.len() as u64;
            let (mut held, mut failed) = (0u64, 0u64);
            let order = self.reported_fold_order(id, env);
            for child in order.iter().map(|&at| &node.children[at]) {
                if held >= need || failed > total.saturating_sub(need) {
                    break;
                }
                self.accepted(*child, env, found, seen, seen_calls);
                match self.truth(*child, env) {
                    K::T => held += 1,
                    K::F => failed += 1,
                    _ => {}
                }
            }
            return;
        }
        match &node.op {
            Op::Not => self.accepted(node.children[0], env, found, seen, seen_calls),
            Op::Cond if node.ty == Ty::Bool => {
                self.accepted(node.children[0], env, found, seen, seen_calls);
                match self.truth(node.children[0], env) {
                    K::T => self.accepted(node.children[1], env, found, seen, seen_calls),
                    K::F => self.accepted(node.children[2], env, found, seen, seen_calls),
                    _ => {}
                }
            }
            Op::Quantifier(every) => {
                self.accepted_items(id, *every, env, found, seen, seen_calls);
            }
            Op::Frame if node.ty == Ty::Bool => {
                if let Ok(frame) = self.value_frame(node.children[0], env) {
                    let outer = self.frame.replace(frame);
                    self.accepted(node.children[1], env, found, seen, seen_calls);
                    self.frame = outer;
                }
            }
            Op::Child(member) => {
                if matches!(self.truth(id, env), K::T) {
                    found.push(*member);
                }
            }
            // A called rule's members are read in its frame of the call's argument.
            Op::CallRule(member) => {
                let frame = self
                    .value(node.children[0], env)
                    .and_then(|value| self.call_frame(&value))
                    .map(|frame| self.scan.frame_index(frame));
                let outer = self.frame;
                if let Ok(frame) = frame
                    && seen_calls.insert((*member, frame))
                {
                    self.outside_capture(|run| {
                        if run.enter_call_frame(*member, frame).is_ok() {
                            let root = policy.lowered()[*member].condition;
                            run.accepted(root, &mut Vec::new(), found, seen, seen_calls);
                        }
                    });
                }
                self.frame = outer;
            }
            _ => {}
        }
    }

    /// [`Run::accepted`] of quantifier `id`'s items, in the order they settled, until one
    /// decides it.
    #[expect(
        clippy::mutable_key_type,
        reason = "MemoKey hashes immutable value bytes; Text OnceLock only caches its digest"
    )]
    fn accepted_items(
        &mut self,
        id: NodeId,
        every: Every,
        env: &mut Vec<Value>,
        found: &mut Vec<usize>,
        seen: &mut HashSet<(Option<usize>, MemoKey)>,
        seen_calls: &mut HashSet<(usize, usize)>,
    ) {
        self.with_quantifier_read(id, env, |run, env| {
            run.accepted_items_in_scope(id, every, env, found, seen, seen_calls);
        });
    }

    #[expect(
        clippy::mutable_key_type,
        reason = "MemoKey hashes immutable values, whose cells only cache derived data"
    )]
    fn accepted_items_in_scope(
        &mut self,
        id: NodeId,
        every: Every,
        env: &mut Vec<Value>,
        found: &mut Vec<usize>,
        seen: &mut HashSet<(Option<usize>, MemoKey)>,
        seen_calls: &mut HashSet<(usize, usize)>,
    ) {
        let ir = self.policy.ir();
        let node = ir.node(id);
        let mut collection = node.children[0];
        let mut filter = None;
        if matches!(ir.node(collection).op, Op::Filter) {
            let inner = ir.node(collection);
            filter = Some(inner.children[1]);
            collection = inner.children[0];
        }
        let Ok(items) = self.quantifier_items(collection, env) else {
            return;
        };
        let body = node.children[1];
        let key = (self.key(id, env), self.frame);
        let order = self
            .fold_paths
            .as_ref()
            .and_then(|paths| paths.get(&key))
            .map_or_else(|| (0..items.len()).collect::<Box<[_]>>(), Clone::clone);
        for item in order.iter().filter_map(|&at| items.get(at)) {
            env.push(item.clone());
            if let Some(test) = filter
                && !self.body_settled_first(test, body, every, env)
            {
                self.accepted(test, env, found, seen, seen_calls);
                if !matches!(self.truth(test, env), K::T) {
                    env.pop();
                    continue;
                }
            }
            self.accepted(body, env, found, seen, seen_calls);
            let k = self.truth(body, env);
            env.pop();
            if matches!((every, k), (Every::Any, K::T) | (Every::All, K::F)) {
                break;
            }
        }
    }

    // ----- Witness (S-C-32) ----------------------------------------------------------------

    /// The steps a position with the value `holds` rests on, by polarity: for `any` that holds,
    /// the first item whose test holds, and for `all` every item, each with its test's own
    /// steps (and the duals when the position is false, as under `not`); for `and` every
    /// operand's, for `or` and `N of` the deciding operands that decide at the earliest event
    /// (S-G-39); for a leaf, the items it names by index, the items a counted filter keeps,
    /// and the first item a conversation fact holds at (every item it reads when it is false).
    /// A fold's operands read after the one that decides it take a position the support
    /// already cites where they qualify there, so `a and b` over `"a"`, `"a b"` rests on the
    /// second message alone.
    fn witness_of(&mut self, id: NodeId, env: &mut Vec<Value>) -> Vec<Step> {
        if let Some(support) = &mut self.fact_support {
            support.clear();
        }
        self.with_settled_only(true, |this| {
            this.with_fresh_witness(|this| this.witness(id, env, true))
        })
    }

    /// Replays a child rule whose verdict this binding read from the scan's shared memo
    /// (which stores only verdicts settled without asking an effect) so this binding's local
    /// leaf and flow caches hold the settled entries `witness` reads (S-B-17, KI-446). Leaves
    /// `self.frame` set to `member`'s frame when it returns `true`.
    fn replay_memo_child(&mut self, member: usize, root: NodeId) -> bool {
        let saved_settled_only = self.settled_only;
        let saved_no_effects = self.no_effects;
        let saved_pass = self.pass;
        let saved_ceiling = self.ceiling;
        let saved_unsettled = self.unsettled;
        let saved_unsettled_wait = self.unsettled_wait;
        let saved_finder_pending = self.finder_pending;
        let saved_fresh = self.fresh.take();
        let saved_rank = self.rank;
        let saved_path = std::mem::take(&mut self.path);
        let saved_decision = self.decision.take();
        let saved_capture_reads = self.capture_reads.take();
        let saved_meter = self.meter.take();
        let saved_in_budget = self.in_budget;
        let saved_fact_support = self.fact_support.take();
        let saved_proof_sites = self.proof_sites.take();
        let saved_join_capture = self.join_capture.take();
        let saved_witness_state = std::mem::take(&mut self.witness_state);
        let saved_witness_recording = self.witness_recording;

        self.settled_only = false;
        self.no_effects = true;
        self.unsettled = false;
        self.finder_pending = false;
        self.in_budget = false;
        self.clear_pass_memo();

        let entered = self.enter_frame(member).is_ok();
        if entered {
            let mut env = Vec::new();
            for &pass in &self.plan.rule_levels[member].levels {
                self.pass = pass;
                self.unsettled = false;
                self.finder_pending = false;
                let k = self.under(pass, |run| run.truth(root, &mut env));
                if !matches!(k, K::Pending(_)) {
                    break;
                }
            }
        }

        self.settled_only = saved_settled_only;
        self.no_effects = saved_no_effects;
        self.pass = saved_pass;
        self.ceiling = saved_ceiling;
        self.unsettled = saved_unsettled;
        self.clear_pass_memo();
        self.unsettled_wait = saved_unsettled_wait;
        self.finder_pending = saved_finder_pending;
        self.fresh = saved_fresh;
        self.rank = saved_rank;
        self.path = saved_path;
        self.decision = saved_decision;
        self.capture_reads = saved_capture_reads;
        self.meter = saved_meter;
        self.in_budget = saved_in_budget;
        self.fact_support = saved_fact_support;
        self.proof_sites = saved_proof_sites;
        self.join_capture = saved_join_capture;
        self.witness_state = saved_witness_state;
        self.witness_recording = saved_witness_recording;
        entered
    }

    /// The steps of `take` of a fold's `children` whose value is `holds`: the operands that
    /// decide at the earliest event, the latest event their own steps cite, in canonical
    /// order among equals (S-G-39). An operand whose steps cite no event, such as `all` over
    /// an empty collection, decides at no event and comes after every one that does, so a
    /// witness keeps the events an operand rests on. The operand that decides last is read first; each later
    /// one takes a position the support already cites where it qualifies there.
    fn fold_witness(
        &mut self,
        children: &[NodeId],
        env: &mut Vec<Value>,
        holds: bool,
        take: usize,
    ) -> Vec<Step> {
        let policy = self.policy;
        let mut deciding: Vec<(bool, Option<usize>, Cost, usize, NodeId)> = Vec::new();
        // Comparing potential witnesses must not add their flow facts to the chosen proof.
        let support = self.fact_support.take();
        let join = self.join_capture.take();
        let proof = self.proof_sites.take();
        let recording = std::mem::replace(&mut self.witness_recording, false);
        for (position, child) in children.iter().enumerate() {
            if matches!(
                (self.truth(*child, env), holds),
                (K::T, true) | (K::F, false)
            ) {
                let decided = self
                    .witness(*child, env, holds)
                    .iter()
                    .map(|step| step.position)
                    .max();
                deciding.push((
                    decided.is_none(),
                    decided,
                    policy.ir().facts(*child).cost,
                    position,
                    *child,
                ));
            }
        }
        self.witness_recording = recording;
        self.fact_support = support;
        self.join_capture = join;
        self.proof_sites = proof;
        deciding.sort();
        deciding.truncate(take);
        let outer = self.witness_state.cited_len();
        let mut steps = Vec::new();
        for (_, _, _, _, child) in deciding.into_iter().rev() {
            let own = self.witness(child, env, holds);
            for step in &own {
                self.witness_state.push_cited(step.position);
            }
            steps.extend(own);
        }
        self.witness_state.truncate_cited(outer);
        steps
    }

    /// The field of a quantifier's item that its test `body` reads first, outside any binder
    /// the body opens: the field a witness step quotes (S-G-41), such as a call's `name`
    /// for `c.name = "x"` or one argument for `c.arguments.cmd = "x"`.
    fn tested_field(&self, body: NodeId) -> Option<NodeId> {
        let ir = self.policy.ir();
        let mut stack = vec![body];
        let mut visited = HashSet::new();
        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            let node = ir.node(id);
            if matches!(node.op, Op::Field(_)) {
                let mut bottom = id;
                while matches!(ir.node(bottom).op, Op::Field(_)) {
                    bottom = ir.node(bottom).children[0];
                }
                if matches!(ir.node(bottom).op, Op::Var(0)) {
                    return Some(id);
                }
                continue;
            }
            let open = node.op.binds_from().unwrap_or(node.children.len());
            for child in node.children[..open].iter().rev() {
                stack.push(*child);
            }
        }
        None
    }

    /// `step` quoting the text of its item's `tested` field, read under `env`, whose last
    /// binder is the item, when the field has settled to text; else its default quote.
    fn quote_tested(
        &mut self,
        mut step: Step,
        tested: Option<NodeId>,
        env: &mut Vec<Value>,
    ) -> Step {
        if let Some(tested) = tested
            && let Ok(Value::Text(text)) = self.value(tested, env)
        {
            step.quoted = Some(Arc::clone(text.text.as_arc()));
        }
        step
    }

    /// The index of the first of `items` whose test (`filter`, then `body`) is `holds` at a
    /// position the support already cites.
    fn cited_item(
        &mut self,
        items: &[Value],
        filter: Option<NodeId>,
        body: NodeId,
        env: &mut Vec<Value>,
        holds: bool,
    ) -> Option<usize> {
        items.iter().enumerate().find_map(|(index, item)| {
            let position = self.step_position(item)?;
            if !self.witness_state.contains_cited(position) {
                return None;
            }
            env.push(item.clone());
            let kept = filter.is_none_or(|test| matches!(self.truth(test, env), K::T));
            let decides =
                kept && matches!((self.truth(body, env), holds), (K::T, true) | (K::F, false));
            env.pop();
            decides.then_some(index)
        })
    }

    /// Sorted, deduplicated deciding positions of multi-choice first-match quantifiers under
    /// `(id, env, holds)`. Computed at most once per node when `cited` is non-empty so shared
    /// witness variants key only on `cited ∩ D`.
    fn witness_deciders(&mut self, id: NodeId, env: &mut Vec<Value>, holds: bool) -> Arc<[usize]> {
        let dkey = WitnessBaseKey {
            eval: self.key(id, env),
            frame: self.frame,
            timeline_view: self.timeline_view,
            flags: u8::from(holds) | (u8::from(self.proof_sites.is_some()) << 1),
        };
        if let Some(cached) = self.witness_state.deciders.get(&dkey) {
            return Arc::clone(cached);
        }
        let policy = self.policy;
        let node = policy.ir().node(id);
        let mut found: Vec<usize> = Vec::new();
        match &node.op {
            Op::Not => {
                found.extend(
                    self.witness_deciders(node.children[0], env, !holds)
                        .iter()
                        .copied(),
                );
            }
            Op::And | Op::Or | Op::AtLeast(_) => {
                for &child in &node.children {
                    if matches!(
                        (self.truth(child, env), holds),
                        (K::T, true) | (K::F, false)
                    ) {
                        found.extend(self.witness_deciders(child, env, holds).iter().copied());
                    }
                }
            }
            Op::Quantifier(every) => {
                self.quantifier_witness_deciders(id, *every, env, holds, &mut found);
            }
            Op::Child(member) => {
                let key = self.key(id, &[]);
                let root = policy.lowered()[*member].condition;
                let outer = self.frame;
                let replay = self.memo_children.remove(&key);
                self.outside_capture(|run| {
                    let scope = run.begin_conversation_read(*member);
                    let entered = if replay {
                        run.replay_memo_child(*member, root)
                    } else {
                        run.enter_frame(*member).is_ok()
                    };
                    if entered {
                        found.extend(
                            run.witness_deciders(root, &mut Vec::new(), holds)
                                .iter()
                                .copied(),
                        );
                    }
                    run.end_replacement_read(scope);
                });
                self.frame = outer;
            }
            Op::Frame if node.ty == Ty::Bool => {
                if let Ok(frame) = self.value_frame(node.children[0], env) {
                    let outer = self.frame.replace(frame);
                    found.extend(
                        self.witness_deciders(node.children[1], env, holds)
                            .iter()
                            .copied(),
                    );
                    self.frame = outer;
                }
            }
            Op::Cond if self.proof_sites.is_some() && node.ty == Ty::Bool => {
                let test = node.children[0];
                if let outcome @ (K::T | K::F) = self.truth(test, env) {
                    let selected = matches!(outcome, K::T);
                    found.extend(self.witness_deciders(test, env, selected).iter().copied());
                    found.extend(
                        self.witness_deciders(
                            node.children[if selected { 1 } else { 2 }],
                            env,
                            holds,
                        )
                        .iter()
                        .copied(),
                    );
                }
            }
            Op::Flow(_) if holds => {
                for &child in &node.children {
                    if policy.ir().node(child).ty == Ty::Bool {
                        found.extend(self.witness_deciders(child, env, true).iter().copied());
                    }
                }
            }
            _ => {}
        }
        found.sort_unstable();
        found.dedup();
        let result: Arc<[usize]> = Arc::from(found);
        self.witness_state
            .deciders
            .insert(dkey, Arc::clone(&result));
        result
    }

    fn quantifier_witness_deciders(
        &mut self,
        id: NodeId,
        every: Every,
        env: &mut Vec<Value>,
        holds: bool,
        found: &mut Vec<usize>,
    ) {
        self.with_quantifier_read(id, env, |run, env| {
            run.quantifier_witness_deciders_in_scope(id, every, env, holds, found);
        });
    }

    fn quantifier_witness_deciders_in_scope(
        &mut self,
        id: NodeId,
        every: Every,
        env: &mut Vec<Value>,
        holds: bool,
        found: &mut Vec<usize>,
    ) {
        let policy = self.policy;
        let node = policy.ir().node(id);
        let mut collection = node.children[0];
        let mut filter = None;
        if matches!(policy.ir().node(collection).op, Op::Filter) {
            let inner = policy.ir().node(collection);
            filter = Some(inner.children[1]);
            collection = inner.children[0];
        }
        let dropping = SpanGuard {
            test: filter.unwrap_or(node.children[1]),
            when: filter.is_none() && every == Every::All,
        };
        let Ok(None) = self.quantified_spans(collection, dropping, id, env) else {
            return;
        };
        let Ok(items) = self.quantifier_items(collection, env) else {
            return;
        };
        let first = (every == Every::Any) == holds;
        let timeline = self.timeline_view;
        if self
            .enter_timeline_view(collection, id, &items, env)
            .is_err()
        {
            return;
        }
        let mut first_pos: Option<Option<usize>> = None;
        let mut has_alt_choice = false;
        let mut local_positions = Vec::new();
        for item in items.iter() {
            env.push(item.clone());
            let kept = filter.is_none_or(|test| matches!(self.truth(test, env), K::T));
            let decides = kept
                && matches!(
                    (self.truth(node.children[1], env), holds),
                    (K::T, true) | (K::F, false)
                );
            if decides {
                if first && items.len() > 1 {
                    let pos = self.step_position(item);
                    if let Some(first_p) = first_pos {
                        if pos.is_some() && pos != first_p {
                            has_alt_choice = true;
                        }
                    } else {
                        first_pos = Some(pos);
                    }
                    if let Some(p) = pos {
                        local_positions.push(p);
                    }
                }
                if let Some(test) = filter {
                    found.extend(self.witness_deciders(test, env, true).iter().copied());
                }
                found.extend(
                    self.witness_deciders(node.children[1], env, holds)
                        .iter()
                        .copied(),
                );
            }
            env.pop();
        }
        if has_alt_choice {
            found.extend(local_positions);
        }
        self.timeline_view = timeline;
    }

    fn witness(&mut self, id: NodeId, env: &mut Vec<Value>, holds: bool) -> Vec<Step> {
        if let Some(proof) = &mut self.proof_sites {
            proof.insert(id);
        }
        let shared = self.plan.readers[id.index()] > 1;
        let pending_child_replay = matches!(self.policy.ir().node(id).op, Op::Child(_))
            && self.memo_children.contains(&self.key(id, &[]));
        let memo_key = (shared && !pending_child_replay).then(|| {
            let flags = u8::from(holds)
                | (u8::from(self.witness_recording) << 1)
                | (u8::from(self.fact_support.is_some()) << 2)
                | (u8::from(self.proof_sites.is_some()) << 3)
                | (u8::from(self.capture.is_some()) << 4);
            WitnessBaseKey {
                eval: self.key(id, env),
                frame: self.frame,
                timeline_view: self.timeline_view,
                flags,
            }
        });
        let cited_slot = if let Some(key) = &memo_key {
            if let Some(entry) = self.witness_state.memo_any.get(key).cloned() {
                if self.witness_recording {
                    explain::JoinCapture::merge(&mut self.join_capture, entry.join_capture);
                }
                return entry.steps;
            }
            let (cited_id, can_depend) = if self.witness_state.cited_is_empty() {
                (0u32, true)
            } else {
                let deciders = self.witness_deciders(id, env, holds);
                let cid = self.witness_state.intersect_cited_id(&deciders);
                (cid, !deciders.is_empty())
            };
            if let Some(entry) = self
                .witness_state
                .memo_cited
                .get(&(key.clone(), cited_id))
                .cloned()
            {
                if can_depend {
                    self.witness_state.mark_used_cited();
                }
                if self.witness_recording {
                    explain::JoinCapture::merge(&mut self.join_capture, entry.join_capture);
                }
                return entry.steps;
            }
            self.witness_state.used_cited_stack.push(false);
            Some((cited_id, can_depend))
        } else {
            None
        };
        let capture_join = memo_key.is_some() && self.witness_recording;
        let outer_join = if capture_join {
            self.join_capture.take()
        } else {
            None
        };
        let mut steps = self.witness_body(id, env, holds);
        if let Some(key) = memo_key {
            let used_cited = self.witness_state.used_cited_stack.pop().unwrap_or(false);
            let (cited_id, can_depend) = cited_slot.expect("memo key computes cited slot");
            let depends = used_cited && can_depend;
            if depends {
                self.witness_state.mark_used_cited();
            }
            let sub_join = if capture_join {
                let sub = self.join_capture.take();
                self.join_capture = outer_join;
                explain::JoinCapture::merge(&mut self.join_capture, sub.clone());
                sub
            } else {
                None
            };
            dedup_steps(&mut steps);
            let entry = WitnessMemoEntry {
                steps: steps.clone(),
                join_capture: sub_join,
            };
            if depends {
                self.witness_state.memo_cited.insert((key, cited_id), entry);
            } else {
                self.witness_state.memo_any.insert(key, entry);
            }
        }
        steps
    }

    fn quantifier_witness(
        &mut self,
        id: NodeId,
        every: Every,
        env: &mut Vec<Value>,
        holds: bool,
    ) -> Vec<Step> {
        let policy = self.policy;
        let node = policy.ir().node(id);
        let mut steps = Vec::new();
        self.mark_tool_witness(id, env);
        // A filtered collection is read item by item, as the quantifier read it.
        let mut collection = node.children[0];
        let mut filter = None;
        if matches!(policy.ir().node(collection).op, Op::Filter) {
            let inner = policy.ir().node(collection);
            filter = Some(inner.children[1]);
            collection = inner.children[0];
        }
        // A list of spans is read one span at a time, as the quantifier read it, the
        // tool calls its filter drops whole unread (S-C-13, PM-71).
        let dropping = SpanGuard {
            test: filter.unwrap_or(node.children[1]),
            when: filter.is_none() && every == Every::All,
        };
        let Ok(mut stream) = self.quantified_spans(collection, dropping, id, env) else {
            return steps;
        };
        let items = if stream.is_some() {
            Arc::from(Vec::new())
        } else {
            let Ok(items) = self.quantifier_items(collection, env) else {
                return steps;
            };
            items
        };
        // `any` that holds and `all` that fails rest on one deciding item, the first
        // the support already cites, else the first; the other two rest on every item.
        let first = (every == Every::Any) == holds;
        let timeline = self.timeline_view;
        if self
            .enter_timeline_view(collection, id, &items, env)
            .is_err()
        {
            return steps;
        }
        let tested = self.tested_field(node.children[1]);
        let chosen = if stream.is_none() && first {
            if items.len() > 1 {
                self.witness_state.mark_used_cited();
            }
            if self.witness_state.cited_is_empty() {
                None
            } else {
                self.cited_item(&items, filter, node.children[1], env, holds)
            }
        } else {
            None
        };
        let mut index = 0;
        loop {
            let item = match &mut stream {
                Some(stream) => match stream.next(self, env) {
                    None => break,
                    Some(Ok(span)) => Value::Span(span),
                    // A span that cannot be read decides nothing.
                    Some(Err(_)) => continue,
                },
                None => match items.get(index) {
                    None => break,
                    Some(item) => item.clone(),
                },
            };
            index += 1;
            if chosen.is_some_and(|chosen| chosen != index - 1) {
                continue;
            }
            let item = &item;
            env.push(item.clone());
            if let Some(test) = filter
                && !matches!(self.truth(test, env), K::T)
            {
                env.pop();
                continue;
            }
            let k = self.truth(node.children[1], env);
            if matches!((k, holds), (K::T, true) | (K::F, false)) {
                let step = self
                    .step(item)
                    .map(|step| self.quote_tested(step, tested, env));
                if self.witness_recording
                    && self.join_element == Some(id)
                    && holds
                    && let Some(step) = &step
                {
                    self.join_capture = Some(explain::JoinCapture::Element(step.path.clone()));
                }
                steps.extend(step);
                // The item's test is the filter's and the body's (S-C-32).
                if let Some(test) = filter {
                    steps.extend(self.witness(test, env, true));
                }
                steps.extend(self.witness(node.children[1], env, holds));
                if first {
                    env.pop();
                    break;
                }
            }
            env.pop();
        }
        self.timeline_view = timeline;
        steps
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one arm per fold and fact keeps each witness rule in one place"
    )]
    fn witness_body(&mut self, id: NodeId, env: &mut Vec<Value>, holds: bool) -> Vec<Step> {
        let policy = self.policy;
        let node = policy.ir().node(id);
        let mut steps = Vec::new();
        let conjunction = match &node.op {
            Op::And | Op::AtLeast(AtLeast::All) => Some(true),
            Op::Or => Some(false),
            _ => None,
        };
        if holds
            && self.witness_recording
            && self.reports_witness_details()
            && self.capture.is_none()
            && self.join_element.is_none()
            && matches!(node.op, Op::Contains)
        {
            self.note_join_capture(id, env);
        }
        match &node.op {
            Op::Not => steps.extend(self.witness(node.children[0], env, !holds)),
            _ if conjunction.is_some() => {
                // Every operand when the fold's own value needs all of them, else one deciding
                // operand.
                let take = if conjunction == Some(holds) {
                    usize::MAX
                } else {
                    1
                };
                steps.extend(self.fold_witness(&node.children, env, holds, take));
            }
            Op::AtLeast(AtLeast::Count(n)) => {
                let take = if holds {
                    usize::try_from(*n).unwrap_or(usize::MAX)
                } else {
                    usize::MAX
                };
                steps.extend(self.fold_witness(&node.children, env, holds, take));
            }
            Op::Quantifier(every) => {
                steps.extend(self.with_quantifier_read(id, env, |run, env| {
                    run.quantifier_witness(id, *every, env, holds)
                }));
            }
            Op::Child(member) => {
                let key = self.key(id, &[]);
                let root = policy.lowered()[*member].condition;
                let outer = self.frame;
                let replay = self.memo_children.remove(&key);
                self.outside_capture(|run| {
                    let scope = run.begin_conversation_read(*member);
                    let entered = if replay {
                        run.replay_memo_child(*member, root)
                    } else {
                        run.enter_frame(*member).is_ok()
                    };
                    if entered {
                        steps.extend(run.witness(root, &mut Vec::new(), holds));
                    }
                    run.end_replacement_read(scope);
                });
                self.frame = outer;
            }
            // A conversation function written on a messages value reads that value's frame,
            // and so does its witness.
            Op::Frame if node.ty == Ty::Bool => {
                if let Ok(frame) = self.value_frame(node.children[0], env) {
                    let outer = self.frame.replace(frame);
                    steps.extend(self.witness(node.children[1], env, holds));
                    self.frame = outer;
                }
            }
            Op::Call("function:called_tool") => {
                if let Op::Text(wanted) = &policy.ir().node(node.children[0]).op
                    && let Ok(calls) = self.view(Surface::ToolCalls)
                {
                    let named = |this: &Self, item: &Value| matches!(this.field(item, "name"), Ok(Value::Text(name)) if *name.text == **wanted);
                    steps.extend(self.fact_steps(id, &calls, holds, named));
                }
            }
            Op::Call("function:user_said" | "function:assistant_said") => {
                let surface = if matches!(node.op, Op::Call("function:user_said")) {
                    Surface::UserMessages
                } else {
                    Surface::AssistantMessages
                };
                if let Op::Text(wanted) = &policy.ir().node(node.children[0]).op
                    && let Ok(view) = self.view(surface)
                {
                    let case_sensitive =
                        matches!(policy.ir().node(node.children[1]).op, Op::Bool(true));
                    let wanted = if case_sensitive {
                        wanted.clone()
                    } else {
                        wanted.to_lowercase()
                    };
                    let said = |this: &Self, item: &Value| match (this.field(item, "content"), item)
                    {
                        (Ok(Value::Text(text)), _) if case_sensitive => {
                            contains(&text.text, &wanted)
                        }
                        (Ok(Value::Text(_)), Value::Message(index)) => this
                            .chat()
                            .ok()
                            .and_then(|chat| chat.messages[*index].lowercase())
                            .is_some_and(|text| contains(text, &wanted)),
                        (Ok(Value::Text(text)), _) => contains(&text.text.to_lowercase(), &wanted),
                        _ => false,
                    };
                    steps.extend(self.fact_steps(id, &view, holds, said));
                }
            }
            Op::Flow(_) => steps.extend(self.flow_witness(id, env, holds)),
            Op::Call("function:has_sequence") if holds => {
                let names: Vec<Arc<str>> = node
                    .children
                    .iter()
                    .filter_map(|child| match &policy.ir().node(*child).op {
                        Op::Text(text) => Some(Arc::from(text.as_str())),
                        _ => None,
                    })
                    .collect();
                if let Ok(calls) = self.view(Surface::ToolCalls)
                    && let Some(start) = (0..=calls.len().saturating_sub(names.len())).find(|start| {
                        calls.len() >= names.len()
                            && names.iter().enumerate().all(|(offset, wanted)| {
                                matches!(self.field(&calls[start + offset], "name"), Ok(Value::Text(name)) if *name.text == **wanted)
                            })
                    })
                {
                    for call in &calls[start..start + names.len()] {
                        steps.extend(self.step(call));
                    }
                }
            }
            Op::Cond if self.proof_sites.is_some() && node.ty == Ty::Bool => {
                let test = node.children[0];
                if let outcome @ (K::T | K::F) = self.truth(test, env) {
                    let selected = matches!(outcome, K::T);
                    let _ = self.witness(test, env, selected);
                    let _ = self.witness(node.children[if selected { 1 } else { 2 }], env, holds);
                }
            }
            Op::Exists | Op::Cond => {}
            _ => {
                let mut stack = vec![id];
                let mut seen = HashSet::new();
                while let Some(current) = stack.pop() {
                    if !seen.insert(current) {
                        continue;
                    }
                    let inner = policy.ir().node(current);
                    match inner.op {
                        Op::Index(_)
                            if matches!(policy.ir().node(inner.children[0]).op, Op::Surface(_)) =>
                        {
                            if let Ok(item) = self.value(current, env) {
                                steps.extend(self.step(&item));
                            }
                        }
                        // A span is no item of the conversation, so a list of spans has no
                        // step, and is not built for none (S-C-13).
                        Op::Filter if matches!(&inner.ty, Ty::List(item) if **item == Ty::Span) => {
                            continue;
                        }
                        Op::Filter => {
                            if let Ok(Value::List(kept)) = self.value(current, env) {
                                steps.extend(kept.iter().filter_map(|item| self.step(item)));
                            }
                            continue;
                        }
                        _ => {}
                    }
                    if !matches!(inner.op, Op::Quantifier(_) | Op::Map) {
                        stack.extend(inner.children.iter().copied());
                    }
                }
            }
        }
        if matches!(
            node.op,
            Op::Call("function:called_tool" | "function:user_said" | "function:assistant_said")
        ) {
            self.record_fact_steps(id, &steps);
        }
        steps
    }

    /// A conversation fact's steps: the first item it holds at, or every item when it fails.
    fn fact_steps(
        &self,
        node: NodeId,
        items: &Arc<[Value]>,
        holds: bool,
        test: impl Fn(&Self, &Value) -> bool,
    ) -> Vec<Step> {
        if holds {
            items
                .iter()
                .find(|item| test(self, item))
                .and_then(|item| self.fact_step(node, item))
                .into_iter()
                .collect()
        } else {
            items
                .iter()
                .filter_map(|item| self.fact_step(node, item))
                .collect()
        }
    }

    /// A conversation fact's witness quotes the field it actually tests (S-G-41).
    fn fact_step(&self, node: NodeId, item: &Value) -> Option<Step> {
        let mut step = self.step(item)?;
        if matches!(
            self.policy.ir().node(node).op,
            Op::Call("function:called_tool")
        ) {
            step.quoted.clone_from(&step.tool_name);
        }
        Some(step)
    }

    fn step(&self, item: &Value) -> Option<Step> {
        if let Value::DerivedCall(derived) = item {
            return self.step(&Value::Call(derived.call));
        }
        let mut step = self.chat_step(item)?;
        // Positions are timeline positions when a timeline orders the input (S-G-39).
        if let Part::Present(timeline) = self.input.timeline() {
            let position = match item {
                Value::Message(index) => timeline.messages.get(*index),
                Value::Call(index) => timeline.calls.get(*index),
                Value::Item(section, index) => timeline
                    .items
                    .get(&**section)
                    .and_then(|positions| positions.get(*index)),
                _ => None,
            };
            if let Some(position) = position {
                step.position = *position;
            }
        }
        Some(step)
    }

    /// The event position `item`'s step has, without building the step: a message's or a
    /// call's own event, or its timeline position.
    fn step_position(&self, item: &Value) -> Option<usize> {
        if let Value::DerivedCall(derived) = item {
            return self.step_position(&Value::Call(derived.call));
        }
        let Part::Present(chat) = &self.input.chat else {
            return self.step(item).map(|step| step.position);
        };
        let own = match item {
            Value::Message(index) => chat.messages[*index].event,
            Value::Call(index) => chat.calls[*index].event,
            _ => return self.step(item).map(|step| step.position),
        };
        if let Part::Present(timeline) = self.input.timeline() {
            let position = match item {
                Value::Message(index) => timeline.messages.get(*index),
                Value::Call(index) => timeline.calls.get(*index),
                _ => None,
            };
            if let Some(position) = position {
                return Some(*position);
            }
        }
        Some(own)
    }

    fn place_step(&self, place: &Place) -> Option<Step> {
        match place {
            Place::Message(index) => self.step(&Value::Message(*index)),
            Place::Call(index)
            | Place::CallField(index, _)
            | Place::CallArraySlice(index, ..)
            | Place::CallItems(index, _) => self.step(&Value::Call(*index)),
            Place::CutArgument(cut, ..) | Place::CutArgumentItems(cut, _) => {
                self.step(&Value::Call(cut.call))
            }
            Place::Item(section, index) | Place::ItemField(section, index, _) => {
                self.step(&Value::Item(Arc::clone(section), *index))
            }
            Place::Made(_) | Place::Built | Place::Slice(_) | Place::Tool(_) => None,
        }
    }

    fn chat_step(&self, item: &Value) -> Option<Step> {
        let chat = match &self.input.chat {
            Part::Present(chat) => Some(chat),
            _ => None,
        };
        match item {
            Value::Message(index) => {
                let chat = chat?;
                let message = &chat.messages[*index];
                let path = match message.views.first() {
                    Some(role) => {
                        // A role's view holds its messages in index order, so the message's
                        // place in it is found by bisection, not by a walk.
                        let view = chat.role_view(*role);
                        let at = view.partition_point(
                            |other| matches!(other, Value::Message(i) if i < index),
                        );
                        debug_assert!(
                            matches!(view.get(at), Some(Value::Message(i)) if i == index),
                            "a message is in its role's view"
                        );
                        format!("{}[{at}]", role.view())
                    }
                    None => format!("messages[{index}]"),
                };
                Some(Step {
                    position: message.event,
                    kind: "message",
                    path,
                    quoted: message
                        .content
                        .as_ref()
                        .ok()
                        .filter(|_| message.unreadable.is_none())
                        .map(|text| Arc::clone(text.text.as_arc())),
                    role: message.role.as_ref().ok().cloned(),
                    tool_name: message
                        .answers
                        .and_then(|call| chat.calls[call].name.as_ref().ok())
                        .map(|name| Arc::clone(name.text.as_arc())),
                })
            }
            Value::Call(index) => {
                let call = &chat?.calls[*index];
                Some(Step {
                    position: call.event,
                    kind: "tool_call",
                    path: format!("tool_calls[{index}]"),
                    quoted: call
                        .raw_arguments
                        .as_ref()
                        .ok()
                        .map(|raw| Arc::clone(raw.text.as_arc())),
                    role: None,
                    tool_name: call
                        .name
                        .as_ref()
                        .ok()
                        .map(|name| Arc::clone(name.text.as_arc())),
                })
            }
            Value::Item(section, index) => {
                // An item's excerpt quotes its first content field.
                let text = match self.input.sections.get(&**section) {
                    Some(Part::Present(data)) => data.content.iter().find_map(|field| {
                        data.items[*index]
                            .iter()
                            .find(|(key, _)| *key.text == **field)
                            .and_then(|(_, value)| match value {
                                Json::String(text) if !text.lone_surrogate => {
                                    Some(Arc::clone(text.text.as_arc()))
                                }
                                _ => None,
                            })
                    }),
                    _ => None,
                };
                Some(Step {
                    position: self.event_of(&Place::Item(Arc::clone(section), *index)),
                    kind: "extension",
                    path: format!("{section}[{index}]"),
                    quoted: text,
                    role: None,
                    tool_name: None,
                })
            }
            // A message of a derived value and the text made of it are no item of the input,
            // and give no step, as Quarry's witness gives none.
            // A text or JSON value of the conversation rests on the item it was read from,
            // such as a name of `call_sequence()` on its call.
            Value::Text(Text { place, .. }) | Value::Json(_, place) => self.place_step(place),
            _ => None,
        }
    }
}

/// A quantifier's fold over its items' values (S-C-9): decided by the first T of `any` or F
/// of `all`, else pending, else the dominant unknown, else the empty value.
struct ItemFold {
    every: Every,
    unknown: Option<Arc<Reason>>,
    /// The cheapest class a pending item waits for.
    pending: Option<Wait>,
}

impl ItemFold {
    fn new(every: Every) -> ItemFold {
        ItemFold {
            every,
            unknown: None,
            pending: None,
        }
    }

    /// Records an item that waits for a call of `class`.
    fn wait(&mut self, class: Wait) {
        self.pending = Some(self.pending.map_or(class, |known| known.earlier(class)));
    }

    /// Adds one item's value; the fold's value when it decides.
    fn add(&mut self, k: K) -> Option<K> {
        match (k, self.every) {
            (K::T, Every::Any) => return Some(K::T),
            (K::F, Every::All) => return Some(K::F),
            (K::T | K::F, _) => {}
            (K::Pending(class), _) => self.wait(class),
            (K::U(reason), _) => {
                if self
                    .unknown
                    .as_ref()
                    .is_none_or(|known| reason.dominates(known))
                {
                    self.unknown = Some(reason);
                }
            }
        }
        None
    }

    fn finish(self) -> K {
        if let Some(class) = self.pending {
            K::Pending(class)
        } else if let Some(reason) = self.unknown {
            K::U(reason)
        } else if self.every == Every::Any {
            K::F
        } else {
            K::T
        }
    }
}

/// An n-ary fold's kind.
#[derive(Clone, Copy)]
enum Fold {
    Any,
    All,
    AtLeast(u64),
}

fn as_i64(value: usize) -> i64 {
    i64::try_from(value).expect("a count fits i64")
}

/// A model call's reply with the alias set on its refusal, so an unhandled read of it names
/// the alias (S-E-23); a refusal the cache shares between aliases is named at each read.
fn named(reply: Value, effect: &Effect) -> Value {
    match (reply, effect) {
        (Value::Refused(refusal), Effect::Model { alias, .. }) if refusal.alias.is_none() => {
            Value::Refused(Arc::new(crate::foundation::fault::Refusal {
                check: refusal.check,
                alias: Some(Arc::from(alias.as_str())),
            }))
        }
        (reply, _) => reply,
    }
}

/// A model's reply as its operation reads it (S-E-21): a refusal of `score` or `complete` is
/// their value, named by the alias that answered it; a refusal of any other operation fails
/// the read with `provider_error`, as Quarry raises it (`REFUSABLE_OPERATIONS`).
fn unrefused(reply: Value, effect: &Effect) -> Result<Value, Fault> {
    let Effect::Model { operation, .. } = effect;
    let operation: &str = operation;
    let called = match operation.strip_prefix("compiler_form:model.") {
        Some(called) => called,
        // A window classification is the read of `classify()` (S-E-56).
        None if operation == "classify_windows" => "classify",
        None if operation == "window_spans" => "spans",
        None => operation,
    };
    match named(reply, effect) {
        Value::Refused(refusal) if !matches!(called, "score" | "complete") => Err(Fault::error(
            FailureType::ProviderError,
            format!(
                "model().{called}() cannot be refused: {}",
                refusal.message()
            ),
        )),
        reply => Ok(reply),
    }
}

/// Whether `value` is messages: a message, or a list of messages.
fn is_messages(value: &Value) -> bool {
    match value {
        Value::Message(_) | Value::Built(_) => true,
        Value::List(items) => items
            .iter()
            .all(|item| matches!(item, Value::Message(_) | Value::Built(_))),
        _ => false,
    }
}

fn is_refused(read: &Result<Value, Fault>) -> bool {
    match read {
        Ok(Value::Refused(_)) => true,
        Err(fault) => fault.failure_type == FailureType::ModelRefused,
        _ => false,
    }
}

pub(super) fn chat_of(input: &Input) -> Result<&Chat, Fault> {
    match &input.chat {
        Part::Present(chat) => Ok(chat),
        Part::Invalid(reason) => Err(Fault::invalid_input(reason.as_str())),
        Part::Failed(fault) => Err(fault.clone()),
        Part::Absent => Err(Fault::invalid_input("the input does not carry the chat")),
    }
}

/// A host's reply holds finite numbers only: a non-finite one is the provider's
/// `invalid_output` (S-A-1, S-B-1), never a value.
fn finite(reply: &Value) -> Result<(), Fault> {
    match reply {
        value if value.as_float().is_some_and(|number| !number.is_finite()) => Err(Fault::error(
            FailureType::InvalidOutput,
            "the reply holds a number that is not finite",
        )),
        Value::List(items) => items.iter().try_for_each(finite),
        _ => Ok(()),
    }
}

/// The items of a collection value: a list's, a JSON list's, none for null or missing.
fn items(value: &Value) -> Result<Arc<[Value]>, Fault> {
    match value {
        Value::List(items) => Ok(Arc::clone(items)),
        // `message(...)` is a one-message value.
        Value::Built(_) => Ok(Arc::from([value.clone()])),
        Value::Json(Json::Array(items), place) => items
            .iter()
            .enumerate()
            .map(|(index, item)| Value::of_json(item, &element_place(place, index)))
            .collect(),
        Value::Null | Value::Missing | Value::Json(Json::Object(_), _) => Ok(Arc::from([])),
        Value::Unreadable(reason) => Err(Fault::invalid_input(&**reason)),
        Value::Refused(refusal) => Err(Fault::refused(refusal)),
        _ => Err(Fault::unsupported(
            "A quantifier over a value that is not a list",
            "quantify over a list",
        )),
    }
}

/// `len(value)` (S-A-14, S-C-12).
fn length(value: &Value) -> Result<Value, Fault> {
    let count = match value {
        Value::Projected(view) => view.len(),
        Value::Text(text) => {
            #[cfg(feature = "fakes")]
            crate::services::work::record(crate::services::work::Work::TextLength, 1);
            text.text.chars().count()
        }
        Value::List(items) => {
            if let Some(Value::Unreadable(reason)) = items
                .iter()
                .find(|item| matches!(item, Value::Unreadable(_)))
            {
                return Err(Fault::invalid_input(&**reason));
            }
            items.len()
        }
        Value::Json(Json::Array(items), _) => items.len(),
        Value::Json(Json::Object(entries), _) => entries.len(),
        Value::Bool(_) | Value::Int(_) | Value::Float(_) | Value::PlacedScalar(..) => value
            .scalar_text()
            .expect("a scalar has a text")
            .chars()
            .count(),
        Value::Refused(refusal) => return Err(Fault::refused(refusal)),
        Value::Unreadable(reason) => return Err(Fault::invalid_input(&**reason)),
        _ => return Ok(Value::Missing),
    };
    Ok(Value::Int(Int::Small(as_i64(count))))
}

/// A Python index: negative from the end, missing past either end.
fn position(length: usize, index: i64) -> Option<usize> {
    let length = i64::try_from(length).ok()?;
    let at = if index < 0 { length + index } else { index };
    (0..length)
        .contains(&at)
        .then(|| usize::try_from(at).expect("non-negative"))
}

/// A Python slice's bounds over `length` items.
fn bounds(length: usize, from: Option<i64>, to: Option<i64>) -> Range {
    let length = i64::try_from(length).expect("a length fits i64");
    let clamp = |bound: i64| {
        let at = if bound < 0 { length + bound } else { bound };
        usize::try_from(at.clamp(0, length)).expect("clamped")
    };
    let start = from.map_or(0, clamp);
    let end = to.map_or(usize::try_from(length).expect("non-negative"), clamp);
    Range {
        start,
        end: end.max(start),
    }
}

struct Range {
    start: usize,
    end: usize,
}

fn index_of(value: &Value, index: i64) -> Result<Value, Fault> {
    Ok(match value {
        Value::List(items) => {
            position(items.len(), index).map_or(Value::Missing, |at| items[at].clone())
        }
        Value::Json(Json::Array(items), place) => match position(items.len(), index) {
            Some(at) => Value::of_json(&items[at], &element_place(place, at))?,
            None => Value::Missing,
        },
        Value::Unreadable(reason) => return Err(Fault::invalid_input(&**reason)),
        Value::Refused(refusal) => return Err(Fault::refused(refusal)),
        _ => Value::Missing,
    })
}

fn element_place(place: &Place, index: usize) -> Place {
    match place {
        Place::CallItems(call, paths) => Place::CallField(*call, Arc::clone(&paths[index])),
        Place::CutArgumentItems(cut, paths) => {
            Place::CutArgument(Arc::clone(cut), Arc::clone(&paths[index]), 0)
        }
        Place::CutArgument(_, _, first) => child_place(place, &(first + index).to_string()),
        Place::CallArraySlice(call, path, first) => child_place(
            &Place::CallField(*call, Arc::clone(path)),
            &(first + index).to_string(),
        ),
        _ => child_place(place, &index.to_string()),
    }
}

fn slice_of(
    value: &Value,
    from: Option<i64>,
    to: Option<i64>,
    slice_array: bool,
) -> Result<Value, Fault> {
    Ok(match value {
        Value::List(items) => {
            let range = bounds(items.len(), from, to);
            Value::List(items[range.start..range.end].iter().cloned().collect())
        }
        Value::Json(Json::Array(items), place) if slice_array => {
            let range = bounds(items.len(), from, to);
            let place = match (range.start, place) {
                (start, Place::CallItems(call, paths)) => {
                    Place::CallItems(*call, paths[start..range.end].into())
                }
                (start, Place::CutArgumentItems(cut, paths)) => {
                    Place::CutArgumentItems(Arc::clone(cut), paths[start..range.end].into())
                }
                (0, _) => place.clone(),
                (start, Place::CutArgument(cut, path, first)) => {
                    Place::CutArgument(Arc::clone(cut), Arc::clone(path), first + start)
                }
                (start, _) => place.argument_range().map_or_else(
                    || place.clone(),
                    |(call, path, first)| {
                        Place::CallArraySlice(call, Arc::clone(path), first + start)
                    },
                ),
            };
            Value::Json(
                Json::Array(items[range.start..range.end].iter().cloned().collect()),
                place,
            )
        }
        Value::Text(text) => {
            let length = text
                .text
                .input_points()
                .unwrap_or_else(|| text.text.chars().count());
            let range = bounds(length, from, to);
            let slice = super::value::slice_char_range(&text.text, range.start, range.end);
            let sourced = (!slice.is_empty())
                .then(|| {
                    let start = slice.as_ptr().addr() - text.text.as_ptr().addr();
                    text.text
                        .input_slice(start..start + slice.len(), range.start..range.end)
                })
                .flatten();
            Value::Text(Text {
                text: sourced.unwrap_or_else(|| slice.into()),
                place: Place::Slice(None),
            })
        }
        Value::Unreadable(reason) => return Err(Fault::invalid_input(&**reason)),
        Value::Refused(refusal) => return Err(Fault::refused(refusal)),
        _ => Value::Missing,
    })
}

/// A call's function object as sent, with the argument text retained by its view.
fn call_function(
    index: usize,
    name: &super::value::TextBytes,
    arguments: &super::value::TextBytes,
) -> Value {
    let field = |key: &str, value: &super::value::TextBytes| {
        (
            JsonString::new(key),
            Json::String(JsonString {
                text: value.clone(),
                lone_surrogate: false,
            }),
        )
    };
    Value::Json(
        Json::Object(Arc::from([
            field("name", name),
            field("arguments", arguments),
        ])),
        Place::CallField(index, Arc::from("function")),
    )
}

/// The tool call `value` is, a derived value's included.
fn call_index(value: &Value) -> Option<usize> {
    match value {
        Value::Call(index) => Some(*index),
        Value::DerivedCall(derived) => Some(derived.call),
        _ => None,
    }
}

/// Whether `needle` occurs in `text`, as `str::contains` answers; a stop ends the search with
/// the thread marked interrupted (S-H-33), and the caller takes the stop.
pub(crate) fn contains(text: &str, needle: &str) -> bool {
    literal::contains(text.as_bytes(), needle.as_bytes()).unwrap_or_default()
}

/// The scope in which a binding's searches observe its stop, and its waits for a shared pass
/// end at its deadline (S-H-33); none for a binding with neither a deadline nor a
/// cancellation.
fn search_scope(watch: &StopView) -> Option<interrupt::Scope> {
    watch
        .watches_searches()
        .then(|| interrupt::enter_binding(watch.clone()))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::ASSISTANT_VIEW_BUILDS;
    use super::Evaluation;
    use super::ScanState;
    use crate::eval::Plan;
    use crate::eval::Prepared;
    use crate::eval::RuleOutcome;
    use crate::eval::Scan;
    use crate::eval::ScanOutcome;
    use crate::eval::Truth;
    use crate::eval::effects::Fake;
    use crate::eval::effects::Request;
    use crate::eval::prepare;
    use crate::eval::scan;
    use crate::extension::input::Adapted;
    use crate::foundation::cancel::Cancel;
    use crate::load::Environment;
    use crate::load::Model;
    use crate::load::Policy;
    use crate::load::Source;
    use crate::load::Version;
    use crate::load::load;
    use crate::services::conversation::CANCEL_ON_ARGUMENT_DECODE;
    use crate::services::conversation::Input;
    use crate::services::conversation::Limits;
    use crate::services::json::Json;
    use crate::services::stop::StopView;
    use crate::services::value::Value;
    use crate::transform::messages::content_of;

    fn load_rule(text: String) -> Policy {
        let mut environment = Environment::empty(Version::parse("2.0.0a1").unwrap());
        environment.models.insert(
            "judge".to_owned(),
            Model {
                operations: ["score".to_owned()].into(),
                response_schema: false,
                windowing: None,
                tokens: None,
            },
        );
        load(
            &[Source {
                name: "inline:0".to_owned(),
                text,
            }],
            &environment,
        )
        .expect("the rule loads")
    }

    fn scored_message(policy: &Policy, input: &Json) -> (Truth, String) {
        let effects = Fake::new(|_: &Request, _: &Input| Ok(Value::Float(0.9)));
        let result = scan(
            &Scan {
                policy,
                plan: &Plan::new(policy),
                sections: &BTreeMap::new(),
                limits: &Limits::default(),
                rules: &[0],
                params: &BTreeMap::new(),
                budgets: &BTreeMap::new(),
                unconverted: &[],
            },
            input,
            &effects,
        );
        let rules = match result {
            ScanOutcome::Rules(rules) => rules,
            ScanOutcome::Invalid(reason) => panic!("input was rejected: {reason}"),
        };
        let [RuleOutcome::Evaluated(rule)] = rules.as_slice() else {
            panic!("the rule is evaluated");
        };
        let calls = effects.sent();
        let [call] = calls.as_slice() else {
            panic!("the rule sends exactly one model request");
        };
        let Value::List(messages) = &call.arguments[0] else {
            panic!("the model request sends messages");
        };
        let [message] = messages.as_ref() else {
            panic!("the model request sends exactly one message");
        };
        (
            rule.verdict.clone(),
            content_of(None, message).unwrap().text.text.to_string(),
        )
    }

    #[test]
    fn a_filter_builds_the_last_assistant_view_once() {
        let policy = load_rule(
            r#"rule "R"
condition:
    model("judge").score(message("user", join([r.content for r in messages[0:].tool_responses
        if r.message_index > messages[0:].assistant_messages[-1].message_index], "\n")), "p") > 0.5
"#
            .to_owned(),
        );
        let messages = ["one", "two", "three"].into_iter().flat_map(|id| {
            [
                serde_json::json!({"role": "assistant", "tool_calls": [{
                    "type": "function", "id": id, "function": {"name": "exec", "arguments": "{}"}
                }]}),
                serde_json::json!({"role": "tool", "tool_call_id": id, "content": id}),
            ]
        });
        let input = Json::parse(
            &serde_json::json!({"messages": messages.collect::<Vec<_>>()}).to_string(),
            false,
        )
        .unwrap();
        ASSISTANT_VIEW_BUILDS.set(0);
        assert_eq!(
            (scored_message(&policy, &input), ASSISTANT_VIEW_BUILDS.get()),
            ((Truth::True, "three".to_owned()), 1)
        );
    }

    #[test]
    fn a_map_filter_reads_fixed_text_once_as_items_grow() {
        use crate::services::work::Work;
        use crate::services::work::measure;

        for predicate in [
            r#"count(messages[-1].content, pattern="worker_") > 0"#.to_owned(),
            r#"m.role == "user" and count(messages[-1].content, pattern="worker_") > 0"#.to_owned(),
            format!(
                r#"m.role == "user" and sha256(messages[-1].content) != "{}""#,
                "0".repeat(64)
            ),
        ] {
            let policy = load_rule(format!(
                r#"rule "R"
condition:
    model("judge").score(message("user", join([m.content for m in user_messages
        if {predicate}], "\n")), "p") > 0.5
"#
            ));
            for size in [3, 12] {
                let mut texts: Vec<String> = (0..size).map(|n| format!("item {n}")).collect();
                texts.push(format!(
                    "worker_{} reports completed items",
                    "batch/".repeat(size)
                ));
                let messages: Vec<_> = texts
                    .iter()
                    .map(|text| serde_json::json!({"role": "user", "content": text}))
                    .collect();
                let input = Json::parse(
                    &serde_json::json!({"messages": messages}).to_string(),
                    false,
                )
                .unwrap();
                let (result, counts) = measure(|| scored_message(&policy, &input));
                assert_eq!(
                    (result, counts.get(Work::FixedTextRead)),
                    ((Truth::True, texts.join("\n")), 1),
                    "{predicate}, {size} items"
                );
            }
        }
    }

    #[test]
    fn recovery_isolates_nested_atom_panics_and_contains_series_panics() {
        use super::explain::RecoveryPanic;
        use crate::eval::decision::DecisionTree;
        use crate::foundation::failure_type::FailureType;
        use crate::foundation::fault::Fault;
        use std::sync::Arc;

        let policy =
            load_rule("rule \"R\"\ncondition: user_said(\"a\") and user_said(\"b\")\n".to_owned());
        let raw = Json::parse(r#"{"messages":[{"role":"user","content":"ab"}]}"#, false).unwrap();
        let plan = Plan::new(&policy);
        let limits = Limits::default();
        let params = BTreeMap::new();
        let scan = Scan {
            policy: &policy,
            plan: &plan,
            sections: &BTreeMap::new(),
            limits: &limits,
            rules: &[0],
            params: &params,
            budgets: &BTreeMap::new(),
            unconverted: &[],
        };
        let Prepared::Admitted(input, _) = prepare(&scan, &raw, &Adapted::default()) else {
            panic!("input is admitted");
        };
        let state = ScanState::new(&policy, &plan, &input, &limits);
        let effects = Fake::new(|_: &Request, _: &Input| panic!("no models"));
        for defect in [RecoveryPanic::Atom, RecoveryPanic::Series] {
            let mut evaluation =
                Evaluation::new(&state, 0, &params, None, &effects, StopView::default());
            evaluation.explain_by(
                Arc::new(super::Shape::of(&policy, 0)),
                Arc::new(DecisionTree::build(
                    &policy,
                    0,
                    &crate::load::decision::Resources::default(),
                )),
            );
            let result = evaluation.round().unwrap();
            assert!(matches!(result.verdict, Truth::True));
            evaluation.explore(None);
            evaluation.run.recovery_panic = Some(defect);
            let fault = Fault::error(FailureType::Internal, "optional read failed");
            let evidence = evaluation.unexplained(&result, &fault);
            let atoms = &evidence.atoms;
            assert_eq!(atoms.len(), 2);
            assert!(
                atoms
                    .iter()
                    .all(|atom| atom.status == "satisfied" && atom.reason.is_none())
            );
            if defect == RecoveryPanic::Atom {
                assert_eq!(atoms[1].true_positions, [0]);
            }
        }
    }

    #[test]
    fn a_stop_cuts_off_reads_of_tool_arguments() {
        let calls = ["x", "y", "z"].map(|id| {
            serde_json::json!({
                "type": "function",
                "id": id,
                "function": {"name": "exec", "arguments": r#"{"command":"same"}"#}
            })
        });
        let input = Json::parse(
            &serde_json::json!({"messages": [{
                "role": "assistant",
                "content": "",
                "tool_calls": calls,
            }]})
            .to_string(),
            false,
        )
        .unwrap();
        let regex = "strings:\n    $p = \"a\" regex\n";
        for (strings, condition) in [
            (regex, "len($p.spans(tool_calls)) > 100000000"),
            (regex, "#p in tool_calls > 100000000"),
            (
                "",
                r#"model("judge").score(message("user", join([c.arguments.command for c in tool_calls if c.name == "exec"], " ")), "p") > 0.5"#,
            ),
        ] {
            let policy = load_rule(format!(
                "rule \"R\"\n{strings}condition:\n    {condition}\n"
            ));
            let plan = Plan::new(&policy);
            let limits = Limits::default();
            let params = BTreeMap::new();
            let scan = Scan {
                policy: &policy,
                plan: &plan,
                sections: &BTreeMap::new(),
                limits: &limits,
                rules: &[0],
                params: &params,
                budgets: &BTreeMap::new(),
                unconverted: &[],
            };
            let Prepared::Admitted(input, _) = prepare(&scan, &input, &Adapted::default()) else {
                panic!("{condition}: input is admitted");
            };
            let state = ScanState::new(&policy, &plan, &input, &limits);
            let effects =
                Fake::new(|_: &Request, _: &Input| panic!("no model call before the stop"));
            let cancel = Cancel::new();
            CANCEL_ON_ARGUMENT_DECODE.set(Some((cancel.clone(), 0)));
            let result = Evaluation::new(
                &state,
                0,
                &params,
                None,
                &effects,
                StopView {
                    cancelled: Some(cancel),
                    ..StopView::default()
                },
            )
            .round()
            .expect("no effects are pending");
            let (_, decoded) = CANCEL_ON_ARGUMENT_DECODE.take().unwrap();
            let Truth::Unknown(reason) = result.verdict else {
                panic!("{condition}: the read stopped, got {:?}", result.verdict);
            };
            assert_eq!(
                (reason.fault.failure_type.as_str(), decoded),
                ("cancelled", 1),
                "{condition}"
            );
        }
    }
}
