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

//! A scan: the input admitted once into one
//! immutable view, then every selected rule binding evaluated in rounds on the CPU pool, the
//! bindings in parallel, sharing the view, the memo and the calls.
//!
//! The synchronous caller or the asynchronous scheduler drives the scan. It starts each
//! binding's first round and resumes it on a reply, deadline or cancellation. No pool or
//! effects thread waits for the policy's application calls or teardown. A round's admitted
//! calls start as it ends, in admission order (S-H-30): a call already read by the scan, or
//! held by tier 1, is answered at once; otherwise the binding joins the call in flight for its
//! key, or starts it on the effects runtime (S-H-19). A call outlives its starter while another
//! waiter remains (S-H-20), unless its caller-owned loop is cancelled. A remaining waiter
//! then reissues the call after teardown (S-H-21).
//!
//! The scan holds every call it read until it ends (S-H-17): another scan asking for the key
//! meanwhile reads the held reply, and when the scan ends it admits what it read to tier 1
//! under its admission (S-H-18) before releasing the holds, so no request for a finished call
//! starts another while its result is on its way to tier 1.

use crate::foundation::failure_type::FailureType;
use crate::foundation::fault::FaultReason;
use smallvec::SmallVec;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::future::Future;
use std::future::poll_fn;
use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;
use std::pin::Pin;
use std::pin::pin;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::OnceLock;
use std::sync::PoisonError;
use std::sync::Weak;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::task::Context as TaskContext;
use std::task::Poll;
use std::task::Waker;
use std::thread::ThreadId;
use std::time::Duration;
use std::time::Instant;

use futures_util::future::Either;
use futures_util::future::select;
use futures_util::stream::FuturesUnordered;
use futures_util::stream::StreamExt;

use super::api::{
    BoundServices, DirectRead, Driver, GateReport, Prepared, ScanEnvironment, ScanOutcome,
    ScanRequest, VerdictGate,
};
use super::call_policy::{StartDeadline, is_tokenizer_op};
use super::dispatch::{
    AdmittedCall, Build, BuildKey, Dispatcher, Requests, Resolved, Sending, Submission, Turns,
    UsageRecord,
};
use super::report::{RuleReport, ScanReport, ScanStatistics, Timing, Verdict};
use crate::config::costs::{Costs, Overrides};
use crate::config::{ConfigurationError, SafetyLimits};
use crate::eval::decision::{ChunkWork, DecisionTree};
use crate::eval::evidence::Level;
use crate::eval::meter::Budget;
use crate::eval::{
    Evaluation, Plan, Prepared as InputPrepared, RuleOutcome, RuleResult, Scan, ScanState, Shape,
    order_outcomes, prepare_input,
};
use crate::extension::input::Adapted;
use crate::foundation::cancel::Cancel;
use crate::foundation::deadlines::{
    Deadlines, Ended, PhaseDeadline, cleanup_at, first, timeout_on,
};
use crate::foundation::fault::{Fault, StopKind};
use crate::foundation::generation::generation;
use crate::foundation::panic::panic_text;
use crate::foundation::pools::on_caller;
use crate::foundation::process::PerProcess;
use crate::foundation::scheduling::Score;
use crate::load::Policy;
use crate::load::compiled::CompiledProgram;
use crate::providers::error::ProviderError;
use crate::providers::request::Request as ProviderRequest;
use crate::services::accounting::{FlightUsage, UsageCutoff, UsageGroups};
use crate::services::call::{Call, CallKey};

use crate::services::cached_reply::{CachedReply, ReplyScope, RetainedReply, SharedCall};

use crate::services::conversation::Limits;
use crate::services::conversation::Unconverted;
use crate::services::effect::Admission;
use crate::services::effect::Alias;
use crate::services::effect::Application;
use crate::services::effect::Attempt;
use crate::services::effect::PartialRead;
use crate::services::effect::Reply;
use crate::services::effect::Services;
use crate::services::effect::Transport;
use crate::services::effect::Turn;
use crate::services::execution::{
    Execution, Placement, RateCheck, SharedRequest, Tracking, model_span, rate_refusal, shared_call,
};
use crate::services::flight::{Departure, Flights, Hold, Joined, Read, Slot, Starter, Waiter};
use crate::services::json::Json;
use crate::services::root::{Root, root};
use crate::services::stop::StopView;
use crate::services::value::Value;

use crate::services::direct::DirectRequest;
use crate::services::telemetry::{Boundary, ScanTrace, Wait, phase_name};
use crate::tokens::LocalTokenizer;

pub(super) mod guardrail;
pub(crate) mod shared_reads;

pub(super) struct PreparedState {
    plan: Plan,
    call_policy: super::call_policy::CallPolicy,
    #[cfg(feature = "fakes")]
    test_windows: Option<std::sync::OnceLock<super::call_policy::CallPolicy>>,
    privacy_gate: PerProcess<GateReport>,
    /// Each declaration's decision tree, built on first use in each process generation
    /// (PM-115), so a child forked while a parent thread builds one builds its own instead of
    /// waiting for a thread it does not have (S-H-35).
    trees: Vec<PerProcess<Arc<DecisionTree>>>,
    window_heads: Vec<super::window_heads::Reads>,
    /// Windowing identities that need positions during evaluation. None means an indirect
    /// position read may use any cut.
    eager_windowings: Option<HashSet<Arc<str>>>,
    blocking_rounds: bool,
    score_source_tokenizers: Arc<BTreeMap<String, Arc<LocalTokenizer>>>,
    caller: super::caller::Plan,
    /// Each declaration's atoms, which its explanations and traces read, built on first use in
    /// each process generation (PM-115, S-H-35).
    shapes: Vec<PerProcess<Arc<Shape>>>,
}

impl Prepared {
    /// Binds the normal configured cost table to a prepared fake-provider fixture.
    #[cfg(feature = "fakes")]
    #[doc(hidden)]
    #[must_use]
    pub fn with_test_costs(self, configuration: &crate::config::Configuration) -> Self {
        Self::from_compiled(self.compiled, self.bound, &configuration.operation_costs)
    }

    pub(super) fn from_compiled(
        compiled: Arc<CompiledProgram>,
        bound: BoundServices,
        operation_costs: &Overrides,
    ) -> Self {
        let policy = &compiled.policy;
        let aliases = bound.services.aliases.keys().map(String::as_str);
        let costs = Costs::resolve(
            operation_costs,
            aliases,
            policy.transforms().values().map(AsRef::as_ref),
        );
        let prices = crate::eval::plan::OperationPrices::new(policy, &costs, Some(&bound.services));
        let call_policy = super::call_policy::CallPolicy::new(&prices, &bound.services);
        let plan = Plan::with_costs(policy, &costs, Some(prices));
        let caller = super::caller::Plan::new(policy);
        let trees = policy
            .declarations()
            .iter()
            .map(|_| PerProcess::new())
            .collect();
        let shapes = policy
            .declarations()
            .iter()
            .map(|_| PerProcess::new())
            .collect();
        let window_heads = super::window_heads::rule_reads(policy, &bound.services);
        let eager_windowings = eager_windowings(policy);
        let blocking_rounds = policy.tokens().values().any(|alias| {
            alias.request.placement_builder(false).is_some()
                || alias.request.placement_builder(true).is_some()
        });
        let score_source_tokenizers = Arc::new(
            policy
                .tokens()
                .iter()
                .filter_map(|(name, tokens)| Some((name.clone(), tokens.score_source_tokenizer()?)))
                .collect(),
        );
        if root().prepare().is_ok() {
            drop(bound.cache.tier1());
            drop(bound.cache.calls::<Settled>());
            // The loading thread can also drive a synchronous scan.
            drop(crate::foundation::fault::no_path());
        }
        Self {
            compiled,
            bound,
            state: PreparedState {
                plan,
                call_policy,
                #[cfg(feature = "fakes")]
                test_windows: None,
                privacy_gate: PerProcess::new(),
                trees,
                window_heads,
                eager_windowings,
                blocking_rounds,
                score_source_tokenizers,
                caller,
                shapes,
            },
        }
    }

    /// The verified compiler output shared by scans of this program.
    #[must_use]
    pub fn compiled(&self) -> &CompiledProgram {
        &self.compiled
    }

    /// The services bound for this program.
    #[must_use]
    pub fn services(&self) -> &Services {
        &self.bound.services
    }

    /// Override a service in an engine test.
    #[doc(hidden)]
    #[cfg(feature = "fakes")]
    pub fn services_mut(&mut self) -> &mut Services {
        self.state.test_windows = Some(std::sync::OnceLock::new());
        self.state.privacy_gate = PerProcess::new();
        Arc::make_mut(&mut self.bound.services)
    }

    /// Override a model identity before a decision tree is built in a test.
    #[doc(hidden)]
    #[cfg(feature = "fakes")]
    pub fn set_model_resource(&mut self, model: String, identity: (String, String)) {
        Arc::get_mut(&mut self.compiled)
            .expect("a test model identity is set before sharing its program")
            .resources
            .models
            .insert(model, identity);
    }

    fn call_policy(&self) -> &super::call_policy::CallPolicy {
        #[cfg(feature = "fakes")]
        if let Some(windows) = &self.state.test_windows {
            return windows.get_or_init(|| {
                super::call_policy::CallPolicy::new(
                    &crate::eval::plan::OperationPrices::new(
                        &self.compiled.policy,
                        &self.state.plan.costs,
                        Some(&self.bound.services),
                    ),
                    &self.bound.services,
                )
            });
        }
        &self.state.call_policy
    }

    /// Returns the prepared privacy readiness report.
    #[must_use]
    pub fn privacy_gate(&self) -> &GateReport {
        self.state.privacy_gate.get(|| GateReport {
            signature_gates: self
                .state
                .plan
                .privacy_gates(&self.compiled.policy, self.call_policy().widest(false) == 1),
        })
    }

    /// Whether the Python entry point can poll the initial work on its caller.
    #[doc(hidden)]
    #[must_use]
    pub fn permits_caller_poll(&self, input: &Json, options: &ScanOptions) -> bool {
        !self.state.blocking_rounds
            && !self.bound.cache.has_shared_tier()
            && self
                .state
                .caller
                .permits(&self.compiled.policy, input, options)
    }

    /// Whether a private host loop can drive a single-threaded scan until an effect
    /// actually needs to wait. A scheduled driver takes over an effect that suspends.
    #[doc(hidden)]
    #[must_use]
    pub fn permits_serial_caller_poll(&self, input: &Json, options: &ScanOptions) -> bool {
        !self.state.blocking_rounds
            && !self.bound.cache.has_shared_tier()
            && self.state.caller.fits_driver_stack(
                &self.compiled.policy,
                options.rules.as_deref(),
                super::caller::caller_visit_limit(input, options),
            )
            && root()
                .pool()
                .is_ok_and(|pool| pool.current_num_threads() == 1)
    }

    /// Declaration `rule`'s decision tree under the configuration (S-G-42), built once.
    #[must_use]
    pub fn tree(&self, rule: usize) -> Arc<DecisionTree> {
        Arc::clone(self.state.trees[rule].get(|| {
            Arc::new(DecisionTree::build(
                &self.compiled.policy,
                rule,
                &self.compiled.resources,
            ))
        }))
    }

    /// Declaration `rule`'s atoms (S-G-37, S-G-74), found once.
    #[must_use]
    pub fn shape(&self, rule: usize) -> Arc<Shape> {
        Arc::clone(self.state.shapes[rule].get(|| {
            Arc::new(Shape::of_with_plan(
                &self.compiled.policy,
                &self.state.plan,
                rule,
            ))
        }))
    }

    /// The public rules' declaration indexes, in load order (S-G-8).
    #[must_use]
    pub fn public_rules(&self) -> Vec<usize> {
        self.compiled.public_rules()
    }
}

fn eager_windowings(policy: &Policy) -> Option<HashSet<Arc<str>>> {
    use crate::foundation::ir::Node;
    use crate::foundation::ir::NodeId;
    use crate::foundation::ir::Op;
    use crate::foundation::ir::TOKEN_WINDOWS;
    use crate::foundation::ir::Ty;

    fn contains_window(ty: &Ty) -> bool {
        match ty {
            Ty::TokenWindow => true,
            Ty::List(items) => contains_window(items),
            _ => false,
        }
    }

    fn position_input(node: &Node) -> Option<NodeId> {
        match &node.op {
            Op::Field(name) if name == "chars" => node.children.first().copied(),
            Op::Model {
                operation: "compiler_form:model.spans",
                ..
            } => node.children.first().copied(),
            _ => None,
        }
    }

    fn source<'a>(
        policy: &'a Policy,
        mut id: NodeId,
        binders: &[Option<&'a Arc<str>>],
    ) -> Option<&'a Arc<str>> {
        loop {
            let node = policy.ir().node(id);
            match &node.op {
                Op::Model {
                    alias,
                    operation: TOKEN_WINDOWS,
                } => {
                    return policy.tokens().get(alias)?.windowing.as_ref();
                }
                Op::Var(index) => {
                    return binders.iter().rev().nth(*index as usize).copied().flatten();
                }
                Op::Index(_) | Op::Slice(..) | Op::Filter => id = node.children[0],
                _ => return None,
            }
        }
    }

    // Walk only subtrees that have position readers. The same IR node can occur under
    // multiple binders, so a position read must be resolved in its own scope.
    let mut readers = HashSet::new();
    for (id, node) in policy.ir().nodes() {
        if position_input(node).is_some_and(|input| contains_window(&policy.ir().node(input).ty))
            || node.children.iter().any(|child| readers.contains(child))
        {
            readers.insert(id);
        }
    }
    let mut eager = HashSet::new();
    for declaration in policy.lowered() {
        if let Some(collect) = declaration.collect
            && contains_window(&policy.ir().node(collect).ty)
        {
            eager.insert(Arc::clone(source(policy, collect, &[])?));
        }
        let mut walk: Vec<_> = [
            Some(declaration.condition),
            declaration.collect,
            declaration.conversation,
        ]
        .into_iter()
        .flatten()
        .filter(|id| readers.contains(id))
        .map(|id| (id, Vec::new()))
        .collect();
        let mut seen = HashSet::new();
        while let Some((id, binders)) = walk.pop() {
            if !seen.insert((id, binders.clone())) {
                continue;
            }
            let node = policy.ir().node(id);
            if let Some(input) = position_input(node)
                && contains_window(&policy.ir().node(input).ty)
            {
                eager.insert(Arc::clone(source(policy, input, &binders)?));
            }
            for (at, &child) in node
                .children
                .iter()
                .enumerate()
                .filter(|(_, id)| readers.contains(id))
            {
                let mut child_binders = binders.clone();
                match &node.op {
                    Op::Quantifier(_) | Op::Filter | Op::Map if at > 0 => {
                        child_binders.push(source(policy, node.children[0], &binders));
                    }
                    Op::Exists => child_binders.push(None),
                    _ => {}
                }
                walk.push((child, child_binders));
            }
        }
    }
    Some(eager)
}

/// Only bindings that can share model requests need to order their admissions.
fn admission_groups(
    rules: &[(usize, &str)],
    policy: &Policy,
    services: &Services,
) -> Vec<Option<usize>> {
    if rules.len() < 2 || services.aliases.len() < 2 {
        return Vec::new();
    }
    let reads = policy.rule_reads();
    let mut families = HashMap::new();
    for &(rule, _) in rules {
        for name in &reads[rule].model_aliases {
            let Some(alias) = services.aliases.get(name) else {
                continue;
            };
            // These fields precede the operation, reader and payload in the call key.
            let model = match alias.transport {
                Transport::Provider(_) => (
                    "provider",
                    alias.model.as_str(),
                    alias.endpoint.as_deref(),
                    alias.revision.as_deref(),
                ),
            };
            let tokenizer = policy.tokens().get(name).and_then(|tokens| {
                Some((
                    "tokenizer",
                    tokens.host_tokenizer.as_deref()?,
                    None,
                    tokens.host_tokenizer_revision.as_deref(),
                ))
            });
            for family in std::iter::once(model).chain(tokenizer) {
                let (first, members, shared) = families
                    .entry(family)
                    .or_insert_with(|| (name, Vec::new(), false));
                *shared |= *first != name;
                if members.last() != Some(&rule) {
                    members.push(rule);
                }
            }
        }
    }
    // A binding can bridge two families. Keep such dependencies on one queue.
    let mut groups = vec![None; reads.len()];
    let group_of = |mut rule: usize, groups: &[Option<usize>]| {
        while let Some(parent) = groups[rule] {
            if parent == rule {
                break;
            }
            rule = parent;
        }
        rule
    };
    for (_, members, shared) in families.into_values() {
        if shared && members.len() > 1 {
            for &rule in &members[1..] {
                let first = group_of(members[0], &groups);
                let second = group_of(rule, &groups);
                let group = first.min(second);
                groups[first] = Some(group);
                groups[second] = Some(group);
            }
        }
    }
    (0..groups.len())
        .map(|rule| groups[rule].map(|_| group_of(rule, &groups)))
        .collect()
}

/// The limits a scan runs under (S-G-61).
#[derive(Clone, Debug)]
pub struct ScanLimits {
    /// The input and value bounds.
    pub inputs: Limits,
    /// `rule_timeout_seconds`.
    pub rule_timeout: Option<Duration>,
    /// `max_model_calls` (default 256), `None` under `limits.enforce: false` (S-B-30).
    pub max_model_calls: Option<usize>,
    /// `explore_timeout_seconds`: the explanation pass's time per conversation
    /// (S-G-40).
    pub explore_timeout: Option<Duration>,
    /// `match_work` (S-B-34): no binding is budgeted without one.
    pub match_work: Option<Budget>,
}

impl ScanLimits {
    fn check(&self) -> Result<(), ConfigurationError> {
        SafetyLimits::check_ranges(
            self.rule_timeout.map(|timeout| timeout.as_secs_f64()),
            self.explore_timeout.map(|timeout| timeout.as_secs_f64()),
            self.inputs.max_nesting_depth as u64,
            self.max_model_calls.map(|limit| limit as u64),
            self.inputs.max_comprehension_size.map(|limit| limit as u64),
        )
    }
}

impl Default for ScanLimits {
    fn default() -> ScanLimits {
        Self::from(&SafetyLimits::defaults())
    }
}

impl From<&SafetyLimits> for ScanLimits {
    fn from(limits: &SafetyLimits) -> Self {
        let timeout = |seconds: f64| {
            Duration::try_from_secs_f64(seconds).ok().map(|duration| {
                // A positive configured timeout can round to zero at Duration's resolution.
                if seconds > 0.0 && duration.is_zero() {
                    Duration::from_nanos(1)
                } else {
                    duration
                }
            })
        };
        Self {
            inputs: Limits::from(limits),
            rule_timeout: limits.rule_timeout.and_then(timeout),
            max_model_calls: limits
                .enforce_limits
                .then(|| usize::try_from(limits.max_model_calls).unwrap_or(usize::MAX)),
            explore_timeout: timeout(limits.explore_timeout),
            match_work: limits.match_work.as_ref().map(|budget| Budget {
                base: budget.base_bytes,
                per_char: budget.bytes_per_char,
                cap: budget.cap_bytes,
            }),
        }
    }
}

/// What one scan runs with.
#[derive(Clone, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is one independent scan option a caller sets by name"
)]
pub struct ScanOptions {
    /// Passed only to provider calls this scan issues. Context never partitions
    /// the cache or changes a reply. A shared call and its retries can use
    /// this state after the scan returns while another reader waits. Keep it
    /// valid until the call settles, allow late writes and never recycle it.
    pub context: Option<crate::providers::ScanContext>,
    /// The selected public rules, by declaration index; every public rule when `None`. The
    /// record lists them in load order (S-G-8, S-H-2) whatever order they are given in; an
    /// empty selection, or an index that is no public rule, ends the scan with a
    /// `configuration` error and no rule run (S-G-11, S-G-35).
    pub rules: Option<Vec<usize>>,
    /// The parameter values.
    pub params: BTreeMap<String, Value>,
    /// Parameter values bound independently to the selected declarations.
    pub params_by_rule: BTreeMap<usize, BTreeMap<String, Value>>,
    /// Named bindings of public declarations, each with independent parameters.
    #[doc(hidden)]
    pub named_rules: BTreeMap<String, RuleBinding>,
    /// The limits.
    pub limits: ScanLimits,
    /// The host's inspection deadline (S-B-24).
    pub native_deadline: Option<Instant>,
    /// Whether the scan's results outlive it in tier 1 (S-H-18).
    pub keeps_results: bool,
    /// The host's cancellation of the scan (S-B-28).
    pub cancel: Option<ScanHandle>,
    /// The binding's application adapter scheduling state, when configured.
    #[doc(hidden)]
    pub application: Option<Application>,
    /// When the host's scan call began, which the scan's clock starts from so its wall time
    /// and rule timeouts count the host's input snapshot; when the engine is called if `None`.
    pub called: Option<Instant>,
    /// An incoming W3C traceparent, used when OpenTelemetry tracing is enabled.
    pub traceparent: Option<String>,
    /// W3C vendor state associated with `traceparent`.
    pub tracestate: Option<String>,
    /// The Python binding owns its span through projection.
    #[doc(hidden)]
    pub trace_boundary: Boundary,
    /// The engine task the host ran for this scan before calling it, such as its input's
    /// parse, which the scan's `queue_ms` and `cpu_ms` count (S-G-52).
    pub prior: Option<Task>,
    /// The explanation the scan gives (S-G-36): none, a match's support, or every rule's
    /// atoms from the explanation pass, which runs after every verdict (S-G-40).
    pub explain: Option<Level>,
    /// Whether each rule's verdict is read at the checks of its decision tree (S-G-43).
    pub decision_paths: bool,
    /// Let a caller that places matched windows itself defer positions.
    /// Explanations and traces always retain positions.
    pub defer_window_positions: bool,
    /// Whether to project model score reasons and confidence in scan evidence (S-G-43).
    pub reasons: bool,
    /// Count source-text tokens for accepted scores whose builder supports that metric.
    pub read_score_tokens: bool,
    /// Whether the scan explores its decision paths: every check is computed by the
    /// explanation pass, under its deadline and allowance, and read after it (S-G-43).
    pub explore: bool,
    /// Whether each verdict's trace is read from the record (S-G-74).
    pub traces: bool,
    /// The values of the input the host could not give as JSON, each failing the part that
    /// holds it (S-A-41).
    pub unconverted: Vec<Unconverted>,
    /// Space adjacent text parts in rule text without changing the source parts on the wire.
    #[doc(hidden)]
    pub space_text_parts: bool,
    /// Optional inspection ledger and the groups each named binding belongs to.
    #[doc(hidden)]
    pub usage_groups: Option<UsageGroups>,
    /// What the input's adapters gave, converted by the host before the scan (S-A-36).
    pub adapted: Adapted,
    /// Optional advisory sink, including for a scan that returns an error.
    pub on_advisory: Option<fn(&str)>,
    /// For a host batch, wait off the CPU pool between its verdict and evidence phases.
    #[doc(hidden)]
    pub before_evidence: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Called on the driver after it reads the last verdict round and before settling it.
    #[cfg(feature = "fakes")]
    #[doc(hidden)]
    pub before_last_round_settles: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Synchronizes first-round queueing, verdict settlement and test deadline clocks.
    #[cfg(feature = "fakes")]
    #[doc(hidden)]
    pub test_queue: Option<Arc<TestQueue>>,
    /// Signals that a scan found a key still reserved during provider teardown.
    #[cfg(feature = "fakes")]
    #[doc(hidden)]
    pub on_busy_call: Option<std::sync::mpsc::Sender<()>>,
    /// Observes reader registration and queued workers in source-count runtime tests.
    #[cfg(feature = "fakes")]
    #[doc(hidden)]
    pub on_score_count: Option<Arc<dyn Fn(ScoreCountEvent) + Send + Sync>>,
}

#[cfg(feature = "fakes")]
#[doc(hidden)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ScoreCountEvent {
    /// A binding has registered a pending count.
    Reader,
    /// A count worker has reached the point where it can take its queued input.
    Worker,
}

/// Queue and worker-clock controls used by the deterministic runtime tests.
#[cfg(feature = "fakes")]
#[doc(hidden)]
pub struct TestQueue {
    /// Called on the driver before any first round is queued.
    pub before: Box<dyn Fn() + Send + Sync>,
    /// Called on the driver after first rounds have been queued.
    pub after: Box<dyn Fn() + Send + Sync>,
    /// The time a binding's worker reads for its deadline.
    pub worker_clock: Arc<Mutex<Instant>>,
    /// Overrides the driver's deadline checks while workers use their own clock.
    pub driver_clock: Option<Arc<Mutex<Instant>>>,
    /// Called after a verdict is recorded, before the driver starts another round.
    pub verdict_settled: Option<VerdictSettled>,
}

#[cfg(feature = "fakes")]
type VerdictSettled = Box<dyn Fn(&str) + Send + Sync>;

impl ScanOptions {
    #[cfg_attr(
        not(feature = "fakes"),
        expect(
            clippy::unused_self,
            reason = "only the fakes feature's test clock reads the options"
        )
    )]
    fn reply_now(&self) -> Instant {
        #[cfg(feature = "fakes")]
        if let Some(now) = self.test_driver_now() {
            return now;
        }
        Instant::now()
    }

    #[cfg(feature = "fakes")]
    fn test_driver_now(&self) -> Option<Instant> {
        self.test_queue
            .as_ref()?
            .driver_clock
            .as_ref()
            .map(|clock| *lock(clock))
    }

    fn parameters(&self, rule: usize, name: &str) -> &BTreeMap<String, Value> {
        if let Some(binding) = self.named_rules.get(name) {
            &binding.parameters
        } else if self.params_by_rule.is_empty() {
            &self.params
        } else {
            const EMPTY: &BTreeMap<String, Value> = &BTreeMap::new();
            self.params_by_rule.get(&rule).unwrap_or(EMPTY)
        }
    }
}

/// One runtime binding of a compiled declaration.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct RuleBinding {
    /// Index of the public rule declaration.
    pub declaration: usize,
    /// Parameter values for this binding.
    pub parameters: BTreeMap<String, Value>,
}

/// One engine task of a scan, as its timing counts it (S-G-52): when it started on an engine
/// thread, and the CPU it used there and on the pool helpers it waited for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Task {
    /// When it started.
    pub started: Instant,
    /// Its CPU, summed over threads.
    pub cpu: Duration,
}

impl Task {
    /// Runs `work` on this thread as one task: its result and the task's timing.
    #[must_use]
    pub fn measure<R>(work: impl FnOnce() -> R) -> (R, Task) {
        let started = Instant::now();
        let began = crate::foundation::clock::work_cpu();
        let result = work();
        let cpu = crate::foundation::clock::work_cpu().saturating_sub(began);
        (result, Task { started, cpu })
    }
}

/// Why a scan returned no result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScanError {
    /// The host cancelled it (S-B-28).
    Cancelled,
    /// Its handle was made before this process forked (S-H-37).
    Forked,
    /// The process could not start the engine's CPU pool or effects runtime.
    Startup(String),
    /// A limit in the scan options was outside the supported range (S-G-61).
    Configuration(Box<ConfigurationError>),
    /// A shared cache callback failed.
    Cache(crate::services::shared::TierError),
    /// The scan was called on a thread of the engine's CPU pool, where its driver would hold
    /// a pool thread while it waits (S-H-39).
    OnPool,
}

impl ScanError {
    /// The failure type a host reads (S-G-25): `rule_timeout` for a deadline stop,
    /// `configuration` for invalid options or an engine that cannot start, and `internal`
    /// otherwise.
    #[must_use]
    pub fn error_type(&self) -> &'static str {
        match self {
            ScanError::Cache(crate::services::shared::TierError::Application(error))
                if error.timed_out =>
            {
                "rule_timeout"
            }
            ScanError::Startup(_) => FailureType::Startup.as_str(),
            ScanError::Configuration(_) => FailureType::Configuration.as_str(),
            ScanError::Cancelled => FailureType::Cancelled.as_str(),
            ScanError::Cache(_) | ScanError::Forked | ScanError::OnPool => {
                FailureType::Internal.as_str()
            }
        }
    }
}

impl std::fmt::Display for ScanError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScanError::Cache(_) => formatter.write_str("Shared result cache failed"),
            ScanError::Configuration(error) => error.fmt(formatter),
            ScanError::Cancelled => formatter.write_str("the scan was cancelled"),
            ScanError::Forked => formatter.write_str("Quarry scan started before fork"),
            ScanError::OnPool => {
                formatter.write_str("a Quarry scan cannot start on a thread of Quarry's CPU pool")
            }
            ScanError::Startup(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for ScanError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Cache(error) => Some(error),
            Self::Configuration(error) => Some(&**error),
            _ => None,
        }
    }
}

/// The host's handle on a scan: it cancels it, and it is refused in a forked child before it
/// touches anything inherited (S-H-37).
#[derive(Clone, Debug)]
pub struct ScanHandle {
    generation: usize,
    cancel: Cancel,
    cleanup_deadline: Option<Arc<Mutex<Option<Instant>>>>,
}

impl Default for ScanHandle {
    fn default() -> ScanHandle {
        ScanHandle::new()
    }
}

impl ScanHandle {
    /// A handle of this process.
    #[must_use]
    pub fn new() -> ScanHandle {
        ScanHandle {
            generation: generation(),
            cancel: Cancel::new(),
            cleanup_deadline: None,
        }
    }

    /// Let the host close its private event loop within the scan's cleanup window.
    #[doc(hidden)]
    pub fn share_cleanup_deadline(&mut self, deadline: Arc<Mutex<Option<Instant>>>) {
        self.cleanup_deadline = Some(deadline);
    }

    /// Cancels the scan.
    ///
    /// # Errors
    ///
    /// [`ScanError::Forked`] in a process forked after the handle was made.
    pub fn cancel(&self) -> Result<(), ScanError> {
        self.check()?;
        self.cancel.cancel();
        Ok(())
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    /// Whether the handle belongs to this process.
    ///
    /// # Errors
    ///
    /// [`ScanError::Forked`] in a process forked after the handle was made.
    pub fn check(&self) -> Result<(), ScanError> {
        if self.generation == generation() {
            Ok(())
        } else {
            Err(ScanError::Forked)
        }
    }
}

/// A retained reply and the engine metadata needed only by a retry or projection.
#[derive(Clone, Debug)]
pub(crate) struct Settled {
    retention: RetainedReply,
    details: Option<Arc<SettlementDetails>>,
}

#[derive(Debug)]
enum SettlementDetails {
    DeadlineVeto,
    Projection(Settled),
}

impl std::ops::Deref for Settled {
    type Target = RetainedReply;

    fn deref(&self) -> &RetainedReply {
        &self.retention
    }
}

impl From<RetainedReply> for Settled {
    fn from(retention: RetainedReply) -> Self {
        Self {
            retention,
            details: None,
        }
    }
}

impl Settled {
    pub(super) fn new(reply: Reply, started: Instant, finished: Instant) -> Self {
        Self::with_publication(
            CachedReply::new(reply, started, finished),
            ReplyScope::Any,
            None,
        )
    }

    fn with_publication(
        payload: CachedReply,
        scope: ReplyScope,
        shared: Option<Box<SharedCall>>,
    ) -> Self {
        RetainedReply::with_scope(payload, scope, shared).into()
    }

    fn deadline_veto(deadline: &StartDeadline) -> Self {
        let now = Instant::now();
        let reply = Reply {
            unsent: true,
            ..Reply::with_fault(deadline.fault.clone(), false)
        };
        Self::new(reply, now, now).with_details(Some(SettlementDetails::DeadlineVeto))
    }

    pub(super) fn deadline_stop(&self) -> Option<&Fault> {
        if matches!(
            self.details.as_deref(),
            Some(SettlementDetails::DeadlineVeto)
        ) {
            self.reply.answer.as_ref().err()
        } else {
            None
        }
    }

    fn with_details(mut self, details: Option<SettlementDetails>) -> Self {
        self.details = details.map(Arc::new);
        self
    }

    pub(super) fn physical(&self) -> &Self {
        match self.details.as_deref() {
            Some(SettlementDetails::Projection(physical)) => physical,
            _ => self,
        }
    }

    pub(super) fn retained(&self) -> &RetainedReply {
        &self.retention
    }

    pub(super) fn tier_key(&self) -> Option<CallKey> {
        match self.shared() {
            Some(SharedCall::Hit(key) | SharedCall::Computed { key, .. }) => Some(*key),
            None => None,
        }
    }

    pub(crate) fn reported_usage(&self) -> Option<[crate::services::effect::UsageCount; 4]> {
        if self.usage_missing {
            None
        } else {
            self.reply.usage.counts()
        }
    }

    /// An unsent final attempt does not undo an earlier submission of the flight.
    pub(super) fn never_sent(&self) -> bool {
        self.reply.unsent && self.physical().flight.is_none()
    }

    pub(super) fn usage_key(&self) -> Option<UsageKey> {
        let physical = self.physical();
        if let Some(key) = physical.shared_key() {
            return Some(UsageKey::Shared(key));
        }
        if let Some(read) = physical.reply.finder_read()
            && (physical.flight.is_some() || read.shared)
        {
            return physical
                .starter
                .map(|starter| UsageKey::Finder((starter, read.batch)));
        }
        physical.flight.map(UsageKey::Flight)
    }

    pub(crate) fn shared_key(&self) -> Option<CallKey> {
        match self.shared() {
            Some(SharedCall::Hit(key)) => Some(*key),
            _ => None,
        }
    }

    pub(crate) fn accept_shared_spans(&self) {
        if self.reply.has_unreadable_chunks()
            && let Some(SharedCall::Computed { spent, pending, .. }) = self.shared()
            && !spent.load(Ordering::Acquire)
            && let Some(payload) = lock(pending).as_mut()
        {
            payload.accepted = true;
        }
    }

    fn publish_shared(
        &self,
        launch: &Launch,
        tier1: &crate::services::cache::Tier1,
        tier: &crate::services::shared::Tier,
    ) -> Result<(), crate::services::shared::TierError> {
        let Some(SharedCall::Computed {
            key,
            spent,
            pending,
        }) = self.shared()
        else {
            return Ok(());
        };
        if spent.load(Ordering::Acquire) || self.is_retired() {
            return Ok(());
        }
        let kept = {
            let mut payload = lock(pending);
            if payload.as_ref().is_none_or(|payload| !payload.accepted) {
                return Ok(());
            }
            // A reader claims publication once. Later Tier 1 hits need only the reply.
            spent.store(true, Ordering::Release);
            payload.take().and_then(|payload| payload.kept)
        };
        let queued = launch
            .trace
            .as_ref()
            .and_then(|trace| trace.wait(Wait::Pool));
        let frame = launch.pool.install(|| {
            drop(queued);
            let began = crate::foundation::clock::work_cpu();
            let frame = crate::services::shared::reply::StoredReply::freeze(&self.reply, kept)
                .map(|reply| crate::services::shared::encode(&reply));
            launch.work.fetch_add(
                u64::try_from(
                    crate::foundation::clock::work_cpu()
                        .saturating_sub(began)
                        .as_nanos(),
                )
                .unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            frame
        });
        if let Some(frame) = frame
            && !self.is_retired()
            && crate::services::shared::finish_write(frame.and_then(|frame| tier.put(*key, frame)))?
        {
            tier1.remove_value_if(
                &crate::services::cache::Tier1Key::RejectedShared(*key),
                |_| !self.is_retired(),
            );
        }
        Ok(())
    }
}

static SCANS: AtomicU64 = AtomicU64::new(1);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the scan read of one key: the call it holds until it ends (S-H-17), and the admission
/// its readers give the result (S-H-18).
struct Pinned {
    hold: Hold<CallKey, Settled>,
    attached_at: Instant,
    /// Another binding may still ask for this admitted application call.
    application_reader: Option<Waiter<Settled>>,
    admission: Admission,
    /// When the scan found the result in Tier 1. Such a pin can touch the live reply
    /// while reading it but cannot admit it again when the scan ends (S-H-10, S-H-17).
    read: Option<Instant>,
    /// First pinning order within the scan, used for unread pins at scan end.
    order: u64,
}

impl Pinned {
    /// Applies the most permissive admission across readers of the same pin (S-H-18).
    fn upgrade_admission(&mut self, admission: Admission) {
        self.admission = self.admission.max(admission);
    }
}

/// Every call the scan has joined or read, by key: a later read of the key in the scan reads
/// the same call, so the scan reads one reply per key (S-H-12, S-H-17, S-H-25).
type Pins = Arc<Mutex<ScanPins>>;

#[derive(Default)]
struct ScanPins {
    entries: HashMap<CallKey, Pinned>,
    /// Joins queued for a key that was busy tearing down another scan's call.
    joining: HashMap<CallKey, Turns>,
    /// Admission turns retained across foreign flight replacements.
    replacements: HashMap<CallKey, Replacements>,
}

impl ScanPins {
    fn attach(
        &mut self,
        key: CallKey,
        old: Option<&Arc<Slot<Settled>>>,
        admission: Admission,
    ) -> Option<Waiter<Settled>> {
        let pinned = self.entries.get_mut(&key)?;
        if old.is_some_and(|old| Arc::ptr_eq(pinned.hold.slot(), old)) {
            return None;
        }
        let waiter = pinned.hold.slot().attach()?;
        pinned.upgrade_admission(admission);
        Some(waiter)
    }

    fn replacement(&mut self, key: CallKey, ordered: bool) -> Option<ReplacementTurn> {
        if ordered {
            Some(self.replacements.entry(key).or_default().next())
        } else {
            None
        }
    }
}

#[derive(Default)]
struct Replacements {
    turns: Turns,
    published: Arc<tokio::sync::Notify>,
}

impl Replacements {
    fn next(&mut self) -> ReplacementTurn {
        ReplacementTurn {
            turn: self.turns.turn(),
            published: Arc::clone(&self.published),
        }
    }
}

struct ReplacementTurn {
    turn: Turn,
    published: Arc<tokio::sync::Notify>,
}

/// The calls in flight of the process generation.
type Calls = Arc<Flights<CallKey, Settled>>;

enum CallLookup {
    Declined,
    Cached(Settled, Instant),
    Flight(Joined<CallKey, Settled>),
}

/// Rechecks Tier 1 under the flight lock before joining or reserving a call.
fn lookup_or_join_call(
    cache: &crate::services::cache::Cache,
    calls: &Calls,
    key: &CallKey,
    deadline: Option<&StartDeadline>,
) -> CallLookup {
    let tier1 = cache.tier1();
    if let Some((retained, read)) = tier1.probe_call(key) {
        return CallLookup::Cached(Settled::from(retained), read);
    }
    let ttl = cache.bounds().ttl;
    match calls.try_join_or(
        key,
        || tier1.probe_call(key),
        |settled| settled.reusable_at(Instant::now(), ttl),
        || deadline.is_none_or(|deadline| deadline.permits(Instant::now())),
    ) {
        Ok((retained, read)) => CallLookup::Cached(Settled::from(retained), read),
        Err(Some(joined)) => CallLookup::Flight(joined),
        Err(None) => CallLookup::Declined,
    }
}

/// One scan's shared context: what its rounds and its calls read.
struct Context<'a> {
    check_interrupt: Option<&'a (dyn Fn() -> bool + Sync)>,
    builder_interrupt: Option<&'a (dyn Fn() -> bool + Sync)>,
    first_signal_check: Option<Instant>,
    blocking_rounds: bool,
    runtime: tokio::runtime::Handle,
    services: &'a Services,
    options: &'a ScanOptions,
    cancel: Option<&'a ScanHandle>,
    direct: Option<&'a DirectRead<'a>>,
    /// The budgeted bindings' budgets, by declaration index (S-B-34).
    budgets: &'a BTreeMap<usize, Budget>,
    pins: Pins,
    launch: Arc<Launch>,
    /// The active pass's driver inbox: swapped to a fresh inbox when `explain` starts so late
    /// verdict waiters can never deliver replies to the explanation pass.
    sender: Arc<Mutex<Arc<Inbox>>>,
    started: &'a Started,
    call_policy: &'a super::call_policy::CallPolicy,
    following_work: &'a [Score],
}

impl Context<'_> {
    fn sender(&self) -> Arc<Inbox> {
        Arc::clone(&lock(&self.sender))
    }

    fn watch_cancellation(&self) {
        if let Some(handle) = self.cancel {
            self.started.watching.get_or_init(|| {
                watch_cancel(&self.runtime, handle, &self.launch.stop, &self.sender).abort_handle()
            });
        }
    }
}

/// The driver's messages. The driver waits on a condition variable rather than a channel:
/// std's channels park the waiting thread, and on macOS a thread's parker is a dispatch
/// semaphore that a forked child may not use when the parent made it (S-H-35).
#[derive(Default)]
struct Inbox {
    queue: Mutex<InboxQueue>,
    ready: Condvar,
    notified: Option<tokio::sync::Notify>,
}

thread_local! {
    /// A registered builder may suspend a Rayon round while running arbitrary host code.
    /// Its first wait tells the scheduled driver to hand off its executor slot.
    static BUILDER_WAIT: Cell<Option<BuilderWait>> = const { Cell::new(None) };
}

enum BuilderWait {
    Worker(Arc<Inbox>),
    Driver,
}

struct BuilderScope(Option<BuilderWait>);

impl Drop for BuilderScope {
    fn drop(&mut self) {
        BUILDER_WAIT.with(|slot| slot.set(self.0.take()));
    }
}

#[derive(Default)]
struct InboxQueue {
    messages: VecDeque<Message>,
    admissions: HashMap<usize, AdmissionQueue>,
    wait: InboxWait,
}

/// There is one driver. Only the first send after it parks needs to wake it.
#[derive(Default)]
enum InboxWait {
    #[default]
    Active,
    Blocking,
    Scheduled,
}

#[derive(Default)]
struct AdmissionQueue {
    /// Runnable model bindings reserve their places before evaluation starts.
    admissions: VecDeque<Option<ReadyRound>>,
    first: usize,
    launching: bool,
}

impl Inbox {
    fn new(scheduled: bool) -> Self {
        Self {
            notified: scheduled.then(tokio::sync::Notify::new),
            ..Self::default()
        }
    }

    fn send(&self, message: Message) {
        let wait = {
            let mut queue = lock(&self.queue);
            queue.messages.push_back(message);
            std::mem::take(&mut queue.wait)
        };
        match wait {
            InboxWait::Active => {}
            InboxWait::Blocking => self.ready.notify_one(),
            InboxWait::Scheduled => self
                .notified
                .as_ref()
                .expect("scheduled inbox")
                .notify_one(),
        }
    }

    fn reserve_admission(&self, group: usize) -> usize {
        let mut queue = lock(&self.queue);
        let queue = queue.admissions.entry(group).or_default();
        let ticket = queue.first + queue.admissions.len();
        queue.admissions.push_back(None);
        ticket
    }

    /// Publishes a completed evaluation. An out-of-order worker returns to the pool;
    /// the worker that reaches the head launches every ready round in order.
    fn ready_for_admission(&self, group: usize, ticket: usize, round: ReadyRound) -> bool {
        let mut queue = lock(&self.queue);
        let queue = queue.admissions.get_mut(&group).expect("reserved group");
        let at = ticket - queue.first;
        queue.admissions[at] = Some(round);
        if queue.launching || at != 0 {
            return false;
        }
        queue.launching = true;
        true
    }

    fn next_admission(&self, group: usize) -> Option<ReadyRound> {
        let mut queue = lock(&self.queue);
        let queue = queue.admissions.get_mut(&group).expect("reserved group");
        if let Some(round) = queue.admissions.front_mut().and_then(Option::take) {
            queue.admissions.pop_front();
            queue.first += 1;
            Some(round)
        } else {
            queue.launching = false;
            None
        }
    }

    /// The next message, or `None` once `deadline` passes.
    fn receive(
        &self,
        deadline: Option<Instant>,
        cancel: Option<&ScanHandle>,
        check_interrupt: Option<&(dyn Fn() -> bool + Sync)>,
        next_check: &mut Option<Instant>,
    ) -> Option<Message> {
        let mut queue = lock(&self.queue);
        loop {
            if let Some(check) = check_interrupt {
                if cancel.is_some_and(ScanHandle::is_cancelled) {
                    return Some(Message::Cancelled);
                }
                if next_check.is_some_and(|at| at <= Instant::now()) {
                    drop(queue);
                    *next_check = Some(Instant::now() + crate::config::timing().signal_interval);
                    if check() {
                        return Some(Message::Cancelled);
                    }
                    queue = lock(&self.queue);
                    continue;
                }
            }
            if let Some(message) = queue.messages.pop_front() {
                return Some(message);
            }
            let duration = if check_interrupt.is_some() {
                let now = Instant::now();
                let signal =
                    *next_check.get_or_insert(now + crate::config::timing().signal_interval);
                let wake = deadline.map_or(signal, |at| at.min(signal));
                if deadline.is_some_and(|at| at <= now) {
                    return None;
                }
                Some(wake.saturating_duration_since(now))
            } else {
                deadline.map(|at| at.saturating_duration_since(Instant::now()))
            };
            queue = match duration {
                Some(left) if left.is_zero() && check_interrupt.is_none() => return None,
                Some(left) => {
                    queue.wait = InboxWait::Blocking;
                    self.ready
                        .wait_timeout(queue, left)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0
                }
                None => {
                    queue.wait = InboxWait::Blocking;
                    self.ready
                        .wait(queue)
                        .unwrap_or_else(PoisonError::into_inner)
                }
            };
            queue.wait = InboxWait::Active;
        }
    }

    async fn receive_scheduled(
        &self,
        deadline: Option<Instant>,
        runtime: &tokio::runtime::Handle,
    ) -> Option<Message> {
        let notified = self.notified.as_ref().expect("scheduled inbox");
        loop {
            {
                let mut queue = lock(&self.queue);
                if let Some(message) = queue.messages.pop_front() {
                    return Some(message);
                }
                // notify_one saves a permit if the first send arrives before the await.
                queue.wait = InboxWait::Scheduled;
            }
            if let Some(at) = deadline {
                if timeout_on(runtime, at.into(), notified.notified())
                    .await
                    .is_err()
                {
                    let mut queue = lock(&self.queue);
                    queue.wait = InboxWait::Active;
                    return queue.messages.pop_front();
                }
            } else {
                notified.notified().await;
            }
        }
    }

    /// The caller can consume its own completed rounds without waiting for other workers.
    fn receive_caller_round(&self) -> Option<Message> {
        self.receive_caller_round_for(|_| true)
    }

    fn receive_caller_round_for(&self, ready: impl FnOnce(usize) -> bool) -> Option<Message> {
        let mut queue = lock(&self.queue);
        if matches!(queue.messages.front(), Some(Message::Round { binding, .. }) if ready(*binding))
        {
            queue.messages.pop_front()
        } else {
            None
        }
    }

    fn take_ready(&self) -> Option<Message> {
        lock(&self.queue).messages.pop_front()
    }
}

/// Set once a task has finished or was dropped; waited on with a condition variable rather
/// than a channel, for the same reason as `Inbox` (S-H-35).
#[derive(Default)]
struct Done {
    finished: Mutex<bool>,
    ready: Condvar,
}

impl Done {
    fn wait(&self) {
        let mut finished = lock(&self.finished);
        while !*finished {
            finished = self
                .ready
                .wait(finished)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
    fn wait_interruptible(&self, check: &(dyn Fn() -> bool + Sync), stop: &Cancel) {
        let mut finished = lock(&self.finished);
        while !*finished {
            let (held, elapsed) = self
                .ready
                .wait_timeout(finished, crate::config::timing().signal_interval)
                .unwrap_or_else(PoisonError::into_inner);
            if elapsed.timed_out() && !*held {
                drop(held);
                if check() {
                    stop.cancel();
                    self.wait();
                    return;
                }
                finished = lock(&self.finished);
            } else {
                finished = held;
            }
        }
    }
}

/// Marks its `Done` finished when dropped, whether the task holding it ran to its end or
/// was dropped by a runtime shutting down.
struct Finished(Arc<Done>);

impl Drop for Finished {
    fn drop(&mut self) {
        *lock(&self.0.finished) = true;
        self.0.ready.notify_all();
    }
}

/// How the scan's calls start, shared with its waiters, which start a call again when they
/// reissue it.
pub(crate) struct Launch {
    context: Option<crate::providers::ScanContext>,
    scan: u64,
    trace: Option<Arc<ScanTrace>>,
    caller_thread: Option<ThreadId>,
    serial: bool,
    caller_host_cpu: AtomicU64,
    usage_groups: Option<UsageGroups>,
    usage_cutoff: Option<Arc<UsageCutoff>>,
    runtime: tokio::runtime::Handle,
    /// The CPU pool, where work done in the process runs (S-H-39).
    pool: &'static rayon::ThreadPool,
    /// The pool's time on the work done in the process that this scan started, in
    /// nanoseconds, which its `cpu_ms` counts (S-G-52).
    work: Arc<AtomicU64>,
    cache: Arc<crate::services::cache::Cache>,
    shared_tier: Option<crate::services::shared::Tier>,
    cache_reads: OnceLock<Arc<shared_reads::Reads>>,
    calls: Calls,
    pins: Pins,
    completion_limit: Option<u64>,
    deadlines: Deadlines,
    cleanup_deadline: Option<Arc<Mutex<Option<Instant>>>>,
    shared_bindings: bool,
    stop: Cancel,
    score_source_tokenizers: Option<Arc<BTreeMap<String, Arc<LocalTokenizer>>>>,
    /// Count jobs may be registered while the binding is locked. Keep their ownership
    /// separate from call launch, which also records admissions back into that binding.
    guardrail_work: Mutex<Option<guardrail::Counts>>,
    #[cfg(feature = "fakes")]
    on_score_count: Option<Arc<dyn Fn(ScoreCountEvent) + Send + Sync>>,
    pub(crate) application: Option<Application>,
    application_owner: Option<ScanHandle>,
    state: Mutex<Launched>,
    #[cfg(test)]
    waiter_launches: AtomicU64,
}

/// What a scan's launch has started.
#[derive(Default)]
struct Launched {
    /// Set once the scan has ended: no call starts through it any more (S-H-27).
    closed: bool,
    /// Flights whose usage this scan can wait for until its deadline.
    usage_flights: Vec<Weak<Slot<Settled>>>,
    /// Application calls started by this scan and the waiters it gave those flights.
    submissions: Vec<Attempt>,
    caller_applications: Vec<Weak<Slot<Settled>>>,
    application_waits: Vec<(CallKey, tokio::task::JoinHandle<()>)>,
    /// Prepared requests belong to the scan. Stopping one binding leaves its peers' build live.
    builds: HashMap<BuildIdentity, PendingBuild>,
    build_tasks: Vec<tokio::task::AbortHandle>,
    /// The current pass sets the phase cap for operations it starts.
    phase_deadline: PhaseDeadline,
    /// The start order of the provider calls it started (S-H-30); an application call starts in
    /// order when it is queued.
    turns: Turns,
}

type BuildResult = Result<Arc<ProviderRequest>, ProviderError>;
type BuildReceiver = tokio::sync::watch::Receiver<Option<(BuildResult, Instant)>>;

#[derive(Clone, Hash, PartialEq, Eq)]
enum BuildIdentity {
    Classifier(CallKey),
    Alias(BuildKey),
}

struct PendingBuild {
    result: BuildReceiver,
    deadline: Option<Instant>,
    waiters: BTreeSet<(usize, BuildKey)>,
}

enum Message {
    BlockingBuilder,
    Round {
        binding: usize,
        /// Boxed: a rule result is far larger than the other messages.
        result: Option<Box<Result<RuleResult, Fault>>>,
        cpu: Duration,
        waits: RoundWaits,
        resolved_inline: bool,
    },
    Reply {
        binding: usize,
        key: CallKey,
        settled: Settled,
        usage: Option<FlightUsage>,
    },
    Built {
        identity: BuildIdentity,
        result: BuildResult,
        finished: Instant,
    },
    CacheRead {
        binding: usize,
    },
    Cancelled,
}

struct ReadyRound {
    binding: usize,
    deadline: Option<Instant>,
    result: Option<Box<Result<RuleResult, Fault>>>,
    cpu: Duration,
}

/// Where an evaluated binding's rounds stand.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Waiting for a call, a deadline or a cancellation.
    Idle,
    /// A round runs.
    Running,
    /// A round runs, and a reply or a stop came since it started: it runs again.
    Again,
}

/// One evaluated binding's driver state.
struct Driving {
    phase: Phase,
    first: bool,
    /// The deadline's or the cancellation's stop has been given to its dispatcher.
    stopped: bool,
    done: Option<Result<RuleResult, Fault>>,
    deadline: Option<(Instant, Fault)>,
    waits: Vec<tokio::task::AbortHandle>,
    finished: Option<Instant>,
    partial_reads: BTreeMap<String, PartialRead>,
    matched_finder_fault: Option<Fault>,
}

/// The evaluated bindings of one scan, with what their rounds read.
struct Bindings<'a> {
    context: Context<'a>,
    state: &'a ScanState<'a>,
    /// Each evaluated binding's declaration index and name.
    rules: Vec<(usize, &'a str)>,
    dispatchers: &'a [Dispatcher<'a>],
    evaluations: Vec<Mutex<Option<Evaluation<'a>>>>,
    /// Each binding observes host cancellation at its next primitive.
    stop: Cancel,
    /// Once the verdicts are in and the scan explains its rules: each binding's verdict,
    /// which its rounds explain from then on (S-G-40).
    explaining: OnceLock<Vec<Result<RuleResult, Fault>>>,
    splitting: OnceLock<Vec<Result<RuleResult, Fault>>>,
    admission_groups: Vec<Option<usize>>,
    #[cfg(test)]
    verdict_eval_rounds: AtomicU64,
}

impl<'a> Bindings<'a> {
    fn new(
        context: Context<'a>,
        state: &'a ScanState<'a>,
        rules: Vec<(usize, &'a str)>,
        dispatchers: &'a [Dispatcher<'a>],
        deadlines: &[Option<(Instant, Fault)>],
        stop: Cancel,
    ) -> Bindings<'a> {
        let options = context.options;
        let admission_groups = admission_groups(&rules, state.policy, context.services);
        let evaluations = rules
            .iter()
            .zip(dispatchers)
            .zip(deadlines)
            .map(|(((rule, name), dispatcher), deadline)| {
                let mut evaluation = Evaluation::new(
                    state,
                    *rule,
                    options.parameters(*rule, name),
                    context.budgets.get(rule).copied(),
                    dispatcher,
                    StopView {
                        deadline: deadline.clone(),
                        cancelled: Some(stop.clone()),
                        #[cfg(feature = "fakes")]
                        clock: options
                            .test_queue
                            .as_ref()
                            .map(|queue| Arc::clone(&queue.worker_clock)),
                    },
                );
                evaluation.set_builder_interrupt(context.builder_interrupt);
                Mutex::new(Some(evaluation))
            })
            .collect();
        Bindings {
            context,
            state,
            rules,
            dispatchers,
            evaluations,
            stop,
            explaining: OnceLock::new(),
            splitting: OnceLock::new(),
            admission_groups,
            #[cfg(test)]
            verdict_eval_rounds: AtomicU64::new(0),
        }
    }

    fn evidence(&self) -> Option<&[Result<RuleResult, Fault>]> {
        self.splitting
            .get()
            .or_else(|| self.explaining.get())
            .map(Vec::as_slice)
    }

    fn work(&self) -> ChunkWork {
        if self.splitting.get().is_some() {
            ChunkWork::Split
        } else {
            ChunkWork::Window
        }
    }

    /// Whether the pass after the verdicts computes their atoms.
    fn explains_after(&self) -> bool {
        let options = self.context.options;
        self.splitting.get().is_none() && (options.explain == Some(Level::Full) || options.explore)
    }

    fn with_evaluation<T>(&self, binding: usize, read: impl FnOnce(&mut Evaluation<'a>) -> T) -> T {
        let mut evaluation = lock(&self.evaluations[binding]);
        read(
            evaluation
                .as_mut()
                .expect("the binding still needs its evaluator"),
        )
    }

    fn reads_after_verdict(&self) -> bool {
        let options = self.context.options;
        options.decision_paths || self.explains_verdict() || self.explains_after()
    }

    fn explains_verdict(&self) -> bool {
        matches!(
            self.context.options.explain,
            Some(Level::Support | Level::Verdict)
        )
    }

    /// Copies the settled verdict and, at verdict level, projects the evidence it read.
    async fn verdict_for_explanation(
        &self,
        binding: usize,
        state: &Driving,
        scheduled: bool,
    ) -> Result<RuleResult, Fault> {
        let mut verdict = state.done.clone().expect("every binding finished");
        if self.explains_verdict()
            && let Ok(result) = &mut verdict
            && !matches!(result.verdict, crate::eval::Truth::Unknown(_))
            && (self.context.options.explain == Some(Level::Verdict)
                || matches!(result.verdict, crate::eval::Truth::True))
        {
            let project =
                || self.with_evaluation(binding, |evaluation| evaluation.explain_verdict(result));
            let (evidence, waits, deadline) =
                self.dispatchers[binding].score_evidence_waits(project);
            let evidence = if waits.is_empty() {
                evidence
            } else {
                drop(evidence);
                Box::pin(self.context.launch.wait_for_pinned_scores(
                    waits,
                    self.context.cancel,
                    &self.stop,
                    self.context.check_interrupt,
                    deadline,
                    scheduled,
                ))
                .await;
                project()
            };
            result.evidence = Some(Box::new(evidence));
        }
        verdict
    }

    #[cfg(feature = "fakes")]
    fn before_last_round_settles(&self, left: usize, settled: bool) {
        if left == 1
            && settled
            && self.evidence().is_none()
            && let Some(hook) = &self.context.options.before_last_round_settles
        {
            hook();
        }
    }
}

/// What driving the scan's rounds gives.
struct Drove {
    driving: Vec<Driving>,
    cpu: Duration,
    cancelled: bool,
}

/// The selected rules in load order, or the `configuration` failure of the selection
/// (S-G-11, S-G-35).
fn selection(loaded: &Prepared, rules: Option<&Vec<usize>>) -> Result<Vec<usize>, String> {
    let public = loaded.public_rules();
    let Some(rules) = rules else {
        return Ok(public);
    };
    if rules.is_empty() {
        return Err("Rule selection error: explicit rule subset is empty".to_owned());
    }
    let mut unknown: Vec<String> = rules
        .iter()
        .filter(|rule| public.binary_search(rule).is_err())
        .map(|rule| {
            loaded
                .compiled
                .policy
                .declarations()
                .get(*rule)
                .map_or_else(
                    || format!("#{rule}"),
                    |declaration| declaration.name.clone(),
                )
        })
        .collect();
    if !unknown.is_empty() {
        unknown.sort();
        unknown.dedup();
        return Err(format!(
            "Rule selection error: unknown rule(s) selected: {}",
            unknown.join(", ")
        ));
    }
    let mut selected = rules.clone();
    selected.sort_unstable();
    selected.dedup();
    Ok(selected)
}

fn named_selection<'a>(
    loaded: &'a Prepared,
    options: &'a ScanOptions,
) -> Result<(Vec<usize>, Vec<&'a str>), String> {
    if options.named_rules.is_empty() {
        let selected = selection(loaded, options.rules.as_ref())?;
        let names = selected
            .iter()
            .map(|rule| loaded.compiled.policy.declarations()[*rule].name.as_str())
            .collect();
        Ok((selected, names))
    } else {
        let mut bindings: Vec<_> = options
            .named_rules
            .iter()
            .map(|(name, binding)| (binding.declaration, name.as_str()))
            .collect();
        bindings.sort_unstable();
        let (declarations, names) = bindings.into_iter().unzip();
        selection(loaded, Some(&declarations))?;
        Ok((declarations, names))
    }
}

/// Contains a panic in any poll of a scheduled scan, including after an inbox wakeup.
#[doc(hidden)]
pub async fn contain_future<F: Future>(future: F) -> std::thread::Result<F::Output> {
    let mut future = pin!(future);
    poll_fn(
        |context| match catch_unwind(AssertUnwindSafe(|| future.as_mut().poll(context))) {
            Ok(poll) => poll.map(Ok),
            Err(panic) => Poll::Ready(Err(panic)),
        },
    )
    .await
}

/// Runs the existing phases under the containment and teardown required by its driver.
#[expect(
    clippy::large_futures,
    reason = "the task pins the scan future once, including its contained phases"
)]
pub(super) async fn advance(
    loaded: &Prepared,
    request: ScanRequest<'_>,
    env: ScanEnvironment<'_>,
    gate: &VerdictGate,
    cancel: Option<&ScanHandle>,
    direct: Option<&DirectRequest>,
) -> Result<ScanOutcome, ScanError> {
    let ScanRequest { input, options } = request;
    let direct = direct.map(DirectRead::new);
    let trace = env.trace;
    let outcome = {
        if let Some(handle) = cancel {
            handle.check()?;
        }
        if cancel.is_some_and(ScanHandle::is_cancelled) {
            return Err(ScanError::Cancelled);
        }
        let started = Started::default();
        let scheduled = matches!(env.driver, Driver::Scheduled { .. });
        let outcome = match contain_future(phases(
            loaded,
            input,
            options,
            &started,
            env,
            gate,
            cancel,
            trace,
            direct.as_ref(),
        ))
        .await
        {
            Ok(scanned) => scanned,
            Err(panic) => {
                if scheduled {
                    if let Some(watching) = started.watching.get() {
                        watching.abort();
                    }
                    if let Some(launch) = started.launch.get() {
                        let _ = contain_future(launch.close_scheduled()).await;
                    }
                } else {
                    close_caller(&started);
                }
                Ok(failed_scan(loaded, options, &*panic))
            }
        };
        #[cfg(test)]
        if !scheduled {
            LAST_SCAN_COUNTS.set((
                started.counts.verdict_eval_rounds.load(Ordering::Relaxed),
                started.counts.waiter_launches.load(Ordering::Relaxed),
            ));
            TRANSCRIPTS.set(started.counts.transcripts.load(Ordering::Relaxed));
            FIRST_ADMISSIONS.set(std::mem::take(&mut *lock(&started.counts.first_admissions)));
            LOGICAL_ADMISSIONS.set(std::mem::take(&mut *lock(
                &started.counts.logical_admissions,
            )));
        }
        // Check after cleanup and recording even if the last round raced the cancellation.
        if cancel.is_some_and(ScanHandle::is_cancelled) {
            return Err(ScanError::Cancelled);
        }
        outcome
    };
    outcome.map(|report| ScanOutcome {
        report,
        answer: direct.and_then(DirectRead::into_answer),
    })
}

#[cfg(test)]
thread_local! {
    static LAST_SCAN_COUNTS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    static TRANSCRIPTS: Cell<u64> = const { Cell::new(0) };
    static FIRST_ADMISSIONS: Cell<Vec<super::dispatch::AdmissionRecord>> = const { Cell::new(Vec::new()) };
    static LOGICAL_ADMISSIONS: Cell<HashSet<CallKey>> = Cell::default();
}

#[cfg(test)]
pub(crate) fn take_logical_admissions() -> HashSet<CallKey> {
    LOGICAL_ADMISSIONS.take()
}

/// What a scan started that ends even when a defect panics in it: the watcher of the host's
/// cancellation and the launch of its calls, whose application calls are cancelled and awaited
/// before the scan returns (S-H-27).
#[cfg(test)]
#[derive(Default)]
struct ScanCounts {
    transcripts: AtomicU64,
    first_admissions: Mutex<Vec<super::dispatch::AdmissionRecord>>,
    logical_admissions: Mutex<HashSet<CallKey>>,
    verdict_eval_rounds: AtomicU64,
    waiter_launches: AtomicU64,
}

#[derive(Default)]
struct Started {
    watching: OnceLock<tokio::task::AbortHandle>,
    launch: OnceLock<Arc<Launch>>,
    #[cfg(test)]
    counts: ScanCounts,
}

/// Runs a scan's `phases`; a panic in them ends what the scan `started` and fails every
/// selected rule with `internal`, or the scan with `internal` when its selection is no
/// selection.
#[cfg(test)]
fn contained(
    loaded: &Prepared,
    options: &ScanOptions,
    started: &Started,
    phases: impl FnOnce() -> Result<ScanReport, ScanError>,
) -> Result<ScanReport, ScanError> {
    let panic = match catch_unwind(AssertUnwindSafe(phases)) {
        Ok(scanned) => return scanned,
        Err(panic) => panic,
    };
    close_caller(started);
    Ok(failed_scan(loaded, options, &*panic))
}

fn close_caller(started: &Started) {
    // Ending what started is past the defect; a second defect there leaves it to the drop
    // of the scan's state rather than leaving the engine.
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(watching) = started.watching.get() {
            watching.abort();
        }
        if let Some(launch) = started.launch.get() {
            launch.close();
        }
    }));
}

fn failed_scan(
    loaded: &Prepared,
    options: &ScanOptions,
    panic: &(dyn std::any::Any + Send),
) -> ScanReport {
    let Ok((_, names)) = named_selection(loaded, options) else {
        return ScanReport::failed(
            "internal",
            format!("The scan failed inside the engine: {}", panic_text(panic)),
        );
    };
    ScanReport {
        rules: names
            .iter()
            .map(|&name| {
                RuleReport::of(name.to_owned(), Verdict::failed(&engine_fault(name, panic)))
            })
            .collect(),
        ..ScanReport::default()
    }
}

/// The scan's phases in order.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the scan's phases in order: admission, bindings, verdicts, evidence, record"
)]
async fn phases(
    loaded: &Prepared,
    input: &Json,
    options: &ScanOptions,
    started: &Started,
    env: ScanEnvironment<'_>,
    gate: &VerdictGate,
    cancel: Option<&ScanHandle>,
    trace: Option<&Arc<ScanTrace>>,
    direct: Option<&DirectRead<'_>>,
) -> Result<ScanReport, ScanError> {
    options
        .limits
        .check()
        .map_err(|error| ScanError::Configuration(Box::new(error)))?;
    let (scheduled, inline_thread, check_interrupt, trace_evidence_wait) = match env.driver {
        Driver::Caller { check_interrupt } => (false, None, check_interrupt, false),
        Driver::Scheduled {
            caller,
            trace_evidence_wait,
        } => (true, caller, None, trace_evidence_wait),
    };
    let called = options.called.unwrap_or_else(Instant::now);
    let deadlines = Deadlines::new(
        called,
        options.native_deadline,
        options.limits.rule_timeout,
        options.limits.explore_timeout,
    );
    let root = root();
    let (pool, runtime) = threads(root)?;
    let max_caller_visits = if scheduled && inline_thread.is_some() {
        super::caller::caller_visit_limit(input, options)
    } else {
        super::caller::MAX_CALLER_VISITS
    };
    let serial = pool.current_num_threads() == 1
        && (scheduled && root.on_driver()
            || (!scheduled || !loaded.state.blocking_rounds)
                && loaded.state.caller.fits_driver_stack(
                    &loaded.compiled.policy,
                    options.rules.as_deref(),
                    max_caller_visits,
                ));
    let (selected, names) = match named_selection(loaded, options) {
        Ok(selection) => selection,
        Err(message) => return Ok(ScanReport::selection_failed(message)),
    };
    // A selected rule's schema holds the slots of every rule it composes or calls (S-F-18),
    // so a scan that binds them all never reads an unbound slot.
    let mut rejected = BTreeMap::new();
    for (at, (&rule, name)) in selected.iter().zip(&names).enumerate() {
        let slots = &loaded.compiled.policy.declarations()[rule].parameters;
        if slots.is_empty() {
            continue;
        }
        match crate::eval::validate_parameters(slots, options.parameters(rule, name)) {
            Ok(()) => {}
            Err(crate::eval::ParameterError::Missing) => {
                return Ok(ScanReport::invalid_parameters(
                    crate::eval::MISSING_PARAMETERS,
                ));
            }
            Err(crate::eval::ParameterError::WrongType(fault)) => {
                rejected.insert(at, fault);
            }
        }
    }
    // Do not let input admission replace the parameter errors when no binding can run.
    if !rejected.is_empty() && rejected.len() == selected.len() {
        let rules = rejected
            .into_iter()
            .map(|(at, fault)| {
                if let Some(trace) = trace {
                    trace.rule_failure(names[at], &fault);
                }
                let mut report = RuleReport::of(names[at].to_owned(), Verdict::failed(&fault));
                report.declaration = Some(selected[at]);
                report.checks = options.decision_paths.then(Vec::new);
                report
            })
            .collect();
        return Ok(ScanReport {
            rules,
            ..ScanReport::default()
        });
    }
    // Only admitted bindings contribute input reads. Two names can bind the same rule.
    let admitted;
    let rules = if rejected.is_empty() {
        &selected
    } else {
        admitted = selected
            .iter()
            .enumerate()
            .filter_map(|(at, &rule)| (!rejected.contains_key(&at)).then_some(rule))
            .collect();
        &admitted
    };
    let mut budgets = BTreeMap::new();
    if let Some(budget) = options.limits.match_work {
        for &rule in rules {
            if loaded.state.plan.has_signature[rule] {
                budgets.insert(rule, budget);
            }
        }
    }
    let request = Scan {
        policy: &loaded.compiled.policy,
        plan: &loaded.state.plan,
        sections: &loaded.compiled.sections,
        limits: &options.limits.inputs,
        rules,
        params: &options.params,
        budgets: &budgets,
        unconverted: &options.unconverted,
    };
    // The single-thread driver and bounded caller polls admit and record their own work.
    // In wider scans the pool bounds that CPU work (S-H-39).
    let queued = trace.map(|_| Instant::now());
    let prepare = || {
        if let (Some(trace), Some(queued)) = (trace, queued) {
            trace.interval(Wait::Pool, queued, Instant::now());
        }
        Task::measure(|| prepare_input(&request, input, &options.adapted, options.space_text_parts))
    };
    let (prepared, admission) = if serial || on_caller(inline_thread) {
        prepare()
    } else {
        pool.install(prepare)
    };
    // The scan's first task, the host's parse when it ran one, starts its queue time's end;
    // every task's CPU is the scan's (S-G-52).
    let first_task = options
        .prior
        .map_or(admission.started, |prior| prior.started);
    let tasks_cpu = admission.cpu + options.prior.map_or(Duration::ZERO, |prior| prior.cpu);
    if let Some(trace) = trace {
        trace.timing(
            tasks_cpu.as_secs_f64() * 1000.0,
            first_task.saturating_duration_since(called).as_secs_f64() * 1000.0,
        );
    }
    let (view, decided) = match prepared {
        InputPrepared::Invalid(fault) => {
            if let Some(trace) = trace
                && fault.reason.is_some()
            {
                trace.limit(fault.failure_type, fault.reason, None, "input");
                trace.fail_with_reason(fault.failure_type.as_str(), fault.reason);
            }
            return Ok(ScanReport::invalid(fault.message.to_string()));
        }
        InputPrepared::AdapterFailed { name, fault, error } => {
            if let Some(trace) = trace {
                trace.rule_failure(&name, &fault);
            }
            return Ok(ScanReport {
                rules: vec![RuleReport::of(name, Verdict::failed(&fault))],
                adapter_error: Some(error),
                ..ScanReport::default()
            });
        }
        InputPrepared::Admitted(view, decided) => (view, decided),
    };
    let tier1 = loaded.bound.cache.tier1();
    let shared = loaded.bound.cache.shared().map_err(ScanError::Cache)?;
    let mut state = ScanState::with_cache(
        &loaded.compiled.policy,
        &loaded.state.plan,
        &view,
        &options.limits.inputs,
        Arc::clone(&tier1),
        shared.clone(),
    )
    .keeping_results(options.keeps_results);
    state.trim_evidence = options.explain == Some(Level::Full) || options.decision_paths;
    state.witness_details = options.explain.is_some() || options.explore || options.traces;
    state.trace_rule_failures = trace.is_some_and(|trace| trace.sampled());
    if options.defer_window_positions
        && !state.witness_details
        && let Some(eager) = &loaded.state.eager_windowings
    {
        state.defer_window_positions(eager);
    }
    state.share_host_widths(rules);
    let mut decided = order_outcomes(&request, &state, decided);
    if !rejected.is_empty() {
        let mut outcomes = decided.into_iter();
        decided = (0..selected.len())
            .map(|at| match rejected.remove(&at) {
                Some(fault) => Some(RuleOutcome::Failed(fault)),
                None => outcomes.next().expect("one outcome per admitted binding"),
            })
            .collect();
    }
    if let Some(trace) = trace {
        for outcome in decided.iter().flatten() {
            if let RuleOutcome::Failed(fault) = outcome
                && fault.reason.is_some()
            {
                trace.limit(fault.failure_type, fault.reason, None, "input");
                trace.fail_with_reason(fault.failure_type.as_str(), fault.reason);
            }
        }
    }
    let inbox = Arc::new(Inbox::new(scheduled));
    let sender = Arc::new(Mutex::new(Arc::clone(&inbox)));
    let id = SCANS.fetch_add(1, Ordering::Relaxed);
    let stop = cancel
        .filter(|_| serial || check_interrupt.is_some())
        .map_or_else(Cancel::new, |handle| Cancel::following(&handle.cancel));
    let rules: Vec<(usize, &str)> = (0..selected.len())
        .filter(|at| decided[*at].is_none())
        .map(|at| (selected[at], names[at]))
        .collect();
    let requests = Requests::with_window_heads(&loaded.state.window_heads, &rules);
    let binding_deadlines: Vec<_> = rules
        .iter()
        .map(|(_, name)| deadlines.bindings.map(|scope| scope.fault(name)))
        .collect();
    let pins: Pins = Arc::default();
    let launch = Arc::new(Launch::new(
        id,
        &runtime,
        pool,
        Arc::clone(&loaded.bound.cache),
        options
            .read_score_tokens
            .then(|| Arc::clone(&loaded.state.score_source_tokenizers)),
        shared,
        &pins,
        options,
        deadlines,
        stop.clone(),
        rules.len() > 1,
        inline_thread,
        serial,
        direct.map(|read| read.request),
        trace.cloned(),
    ));
    let _ = started.launch.set(Arc::clone(&launch));
    let call_policy = loaded.call_policy();
    let dispatchers: Vec<Dispatcher<'_>> = rules
        .iter()
        .zip(&binding_deadlines)
        .map(|((_, rule), deadline)| {
            Dispatcher::new(
                &loaded.bound.services,
                call_policy,
                &loaded.compiled.policy,
                &tier1,
                &launch,
                options.keeps_results,
                options.limits.max_model_calls,
                &requests,
                id,
                deadline.clone(),
                rule,
            )
            .with_direct(direct)
        })
        .collect();
    let builder_interrupt = check_interrupt
        .filter(|_| !scheduled && serial && loaded.state.blocking_rounds)
        .map(|check| {
            let sender = Arc::clone(&sender);
            move || {
                if !check() {
                    return false;
                }
                // Drain the scan even if the interrupted round is its last one.
                Arc::clone(&lock(&sender)).send(Message::Cancelled);
                true
            }
        });
    let context = Context {
        check_interrupt,
        builder_interrupt: builder_interrupt
            .as_ref()
            .map(|check| check as &(dyn Fn() -> bool + Sync)),
        first_signal_check: check_interrupt
            .and_then(|_| called.checked_add(crate::config::timing().signal_interval)),
        blocking_rounds: loaded.state.blocking_rounds,
        runtime,
        services: &loaded.bound.services,
        options,
        cancel,
        direct,
        budgets: &budgets,
        pins: Arc::clone(&pins),
        launch: Arc::clone(&launch),
        sender,
        started,
        call_policy,
        following_work: &loaded.state.plan.schedule.following_work,
    };
    if !serial && !context.launch.on_caller() && check_interrupt.is_none() {
        context.watch_cancellation();
    }
    let bindings = Bindings::new(
        context,
        &state,
        rules,
        &dispatchers,
        &binding_deadlines,
        stop,
    );
    let explains = bindings.explains_after();
    let explains_verdict = explains || bindings.explains_verdict();
    let needs_shape = explains_verdict || options.traces;
    let mut has_chunk_checks = false;
    for (binding, (rule, _)) in bindings.rules.iter().enumerate() {
        bindings.with_evaluation(binding, |evaluation| {
            if options.reasons {
                evaluation.record_score_reasons();
            }
            if options.decision_paths || needs_shape {
                let tree = loaded.tree(*rule);
                if options.decision_paths {
                    has_chunk_checks |= tree.has_chunk_checks();
                    evaluation.decide_by(Arc::clone(&tree), explains, options.explore);
                }
                if needs_shape {
                    let shape = loaded.shape(*rule);
                    if explains_verdict {
                        evaluation.explain_by(Arc::clone(&shape), Arc::clone(&tree));
                    }
                    if options.traces {
                        evaluation.trace_by(shape, tree);
                    }
                }
            }
        });
    }
    let mut drove = drive(pool, &bindings, &inbox, binding_deadlines, scheduled).await;
    #[cfg(test)]
    {
        started.counts.verdict_eval_rounds.store(
            bindings.verdict_eval_rounds.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        started.counts.waiter_launches.store(
            launch.waiter_launches.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        started.counts.transcripts.store(
            requests.transcripts.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        if let [dispatcher] = &dispatchers[..] {
            *lock(&started.counts.first_admissions) = dispatcher.first_admissions();
            *lock(&started.counts.logical_admissions) = dispatcher.logical_admissions();
        }
    }
    drop(inbox);
    for (state, dispatcher) in drove.driving.iter_mut().zip(&dispatchers) {
        let (finder_fault, partial_reads) = dispatcher.finder_reads();
        let settled = state
            .done
            .as_ref()
            .and_then(|outcome| outcome.as_ref().ok())
            .map(|result| &result.verdict);
        if matches!(settled, Some(crate::eval::Truth::True)) {
            state.matched_finder_fault = finder_fault;
        } else if matches!(settled, Some(crate::eval::Truth::False))
            && let Some(fault) = finder_fault
                .or_else(|| (!partial_reads.is_empty()).then(|| partial_fault(&partial_reads)))
        {
            state.done = Some(Err(fault));
        }
        state.partial_reads = partial_reads;
    }
    if !drove.cancelled {
        if let Some(before_evidence) = &options.before_evidence
            && !cancel.is_some_and(ScanHandle::is_cancelled)
        {
            before_evidence();
        }
        if !gate.is_released() && !cancel.is_some_and(ScanHandle::is_cancelled) {
            let _evidence_wait = trace
                .filter(|_| trace_evidence_wait)
                .and_then(|trace| trace.wait(Wait::Evidence));
            let cancelled = async {
                if let Some(handle) = cancel {
                    handle.cancel.cancelled().await;
                } else {
                    std::future::pending::<()>().await;
                }
            };
            // Once the inspection expires evidence can only project settled reads.
            let _ = first_on(
                &launch.runtime,
                gate.wait(),
                cancelled,
                launch.deadlines.inspection,
            )
            .await;
        }
        drove.cancelled = cancel.is_some_and(ScanHandle::is_cancelled);
    }
    // The verdicts' calls still in flight, which the pass after them joins rather than sends
    // again, until it ends.
    let kept: Vec<tokio::task::AbortHandle> = drove
        .driving
        .iter_mut()
        .flat_map(|state| std::mem::take(&mut state.waits))
        .collect();
    let grounds_chunks = has_chunk_checks
        && drove
            .driving
            .iter()
            .any(|state| state.done.as_ref().is_some_and(needs_chunks));
    if (options.explain.is_some() || options.explore || grounds_chunks) && !drove.cancelled {
        explain(pool, &bindings, &mut drove, scheduled, grounds_chunks).await;
    }
    for wait in kept {
        wait.abort();
    }
    // A rule that ended without a verdict still has the checks its walk settled (S-G-43).
    let unfinished: Vec<Option<Vec<crate::eval::decision::CheckRead>>> = drove
        .driving
        .iter()
        .enumerate()
        .map(|(binding, state)| match &state.done {
            Some(Err(_)) if options.decision_paths => {
                bindings.with_evaluation(binding, Evaluation::read_checks)
            }
            _ => None,
        })
        .collect();
    if launch.score_source_tokenizers.is_some() && !drove.cancelled {
        // Read accounting may finish after a score's verdict. Only accepted reads delay
        // the report; the binding no longer waits for the tokenizer to decide.
        let pending: Vec<_> = dispatchers
            .iter()
            .flat_map(Dispatcher::pending_guardrail_reads)
            .collect();
        if !pending.is_empty() {
            let stop = bindings.stop.clone();
            let runtime = launch.runtime.clone();
            let finish = async move {
                let counts = async {
                    for read in pending {
                        read.wait_until_deadline(&runtime).await;
                    }
                };
                let _ = first(counts, stop.cancelled(), None).await;
            };
            if scheduled {
                finish.await;
            } else {
                launch.wait_on_caller(finish, check_interrupt, &bindings.stop);
            }
        }
        drove.cancelled =
            cancel.is_some_and(ScanHandle::is_cancelled) || bindings.stop.is_cancelled();
    }
    if let Some(watching) = started.watching.get() {
        watching.abort();
    }
    let application_keys = if scheduled {
        launch.close_scheduled().await
    } else {
        launch.close()
    };
    let unsent = end(
        &tier1,
        &launch,
        &pins,
        &requests,
        &dispatchers,
        application_keys,
    )?;
    let cutoff = Instant::now();
    let advisories = if let Some(emit) = options.on_advisory {
        let advisories = state.take_advisories();
        if !advisories.is_empty() {
            let emit_all = || advisories.iter().for_each(|message| emit(message));
            if scheduled && !launch.on_caller() {
                tokio::task::block_in_place(emit_all);
            } else {
                emit_all();
            }
        }
        advisories
    } else if !drove.cancelled {
        state.take_advisories()
    } else {
        Vec::new()
    };
    let timing = Timing {
        wall_ms: called.elapsed().as_secs_f64() * 1000.0,
        cpu_ms: (tasks_cpu + drove.cpu + Duration::from_nanos(launch.work.load(Ordering::Relaxed)))
            .as_secs_f64()
            * 1000.0,
        queue_ms: first_task.saturating_duration_since(called).as_secs_f64() * 1000.0,
        model_ms: 0.0,
    };
    if let Some(trace) = trace {
        trace.timing(timing.cpu_ms, timing.queue_ms);
        if state.trace_rule_failures && !drove.cancelled {
            trace_rule_failures(
                trace,
                &loaded.compiled.policy,
                &names,
                &decided,
                &drove.driving,
            );
        }
    }
    if drove.cancelled {
        return Err(ScanError::Cancelled);
    }
    for evaluator in &bindings.evaluations {
        drop(lock(evaluator).take());
    }
    let queued = trace.map(|_| Instant::now());
    let driving = drove.driving;
    let record = || {
        if let (Some(trace), Some(queued)) = (trace, queued) {
            trace.interval(Wait::Pool, queued, Instant::now());
        }
        Task::measure(|| {
            state.release_renderings();
            requests.release_inputs();
            let mut report = record(
                loaded,
                state.input,
                &names,
                &selected,
                decided,
                driving,
                unfinished,
                &dispatchers,
                &unsent,
                called,
                timing,
                options.decision_paths,
                cutoff,
            );
            report.window_classifications = requests.take_window_classifications();
            report.window_placement_failures = state.window_placement_failures();
            let (node_visits, item_visits, temporal_rebuilds, peak_index_bytes, peak_memo_bytes) =
                state.statistics();
            report.statistics = ScanStatistics {
                node_visits,
                item_visits,
                temporal_rebuilds,
                peak_index_bytes,
                peak_memo_bytes,
            };
            report
        })
    };
    let (mut report, recorded) = if serial || launch.on_caller() {
        record()
    } else {
        pool.install(record)
    };
    report.advisories = advisories;
    // The record is the scan's last task: its CPU, and the wall time to the result, each
    // rounded to 0.1 ms once it is whole (S-G-52).
    if let Some(timing) = report.timing.as_mut() {
        let round = |ms: f64| (ms * 10.0).round() / 10.0;
        timing.cpu_ms = round(timing.cpu_ms + recorded.cpu.as_secs_f64() * 1000.0);
        timing.wall_ms = round(called.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(report)
}

/// The root's CPU pool and a handle of its effects runtime, for a scan called off the pool.
fn threads(root: &Root) -> Result<(&rayon::ThreadPool, tokio::runtime::Handle), ScanError> {
    let pool = root
        .pool()
        .map_err(|error| ScanError::Startup(error.to_owned()))?;
    // The scan's driver blocks on its inbox, so on a pool thread it would hold that thread
    // while it waits, and a one-thread pool would never run the scan's rounds.
    if pool.current_thread_index().is_some() {
        return Err(ScanError::OnPool);
    }
    let runtime = root
        .runtime()
        .map_err(|error| ScanError::Startup(error.to_owned()))?
        .handle()
        .clone();
    Ok((pool, runtime))
}

fn needs_chunks(result: &Result<RuleResult, Fault>) -> bool {
    pending_chunks(result, None)
}

fn pending_chunks(result: &Result<RuleResult, Fault>, work: Option<ChunkWork>) -> bool {
    result.as_ref().is_ok_and(|verdict| {
        verdict.decision.as_ref().is_some_and(|reads| {
            reads.checks.iter().any(|check| {
                check
                    .needs_chunks
                    .is_some_and(|kind| work.is_none_or(|wanted| wanted == kind))
            })
        })
    })
}

/// The explanation the scan asked for (S-G-36, S-G-40), added to each verdict: for the
/// support level the match's witness and model results from the verdict pass; for the full level
/// the explanation pass, run after every verdict, each binding under the pass's own
/// deadline and model-call allowance. Evidence failures preserve the verdict.
async fn explain<'s>(
    pool: &rayon::ThreadPool,
    bindings: &'s Bindings<'s>,
    drove: &mut Drove,
    scheduled: bool,
    grounds_chunks: bool,
) {
    let mut verdicts = Vec::with_capacity(drove.driving.len());
    for (binding, state) in drove.driving.iter().enumerate() {
        verdicts.push(
            bindings
                .verdict_for_explanation(binding, state, scheduled)
                .await,
        );
    }
    if bindings
        .context
        .cancel
        .is_some_and(ScanHandle::is_cancelled)
    {
        drove.cancelled = true;
        return;
    }
    if !bindings.explains_after() && !grounds_chunks {
        for (state, verdict) in drove.driving.iter_mut().zip(verdicts) {
            state.done = Some(verdict);
        }
        return;
    }
    // Both evidence phases share the original exploration allowance. Only split
    // completion also observes the verdict pass's absolute binding limit.
    let deadlines = &bindings.context.launch.deadlines;
    let evidence = deadlines.explore(Instant::now());
    if bindings.explains_after()
        || verdicts
            .iter()
            .any(|v| pending_chunks(v, Some(ChunkWork::Window)))
    {
        bindings
            .explaining
            .set(verdicts)
            .unwrap_or_else(|_| unreachable!());
        let deadline = evidence.map(|scope| scope.fault(""));
        evidence_pass(pool, bindings, drove, scheduled, deadline).await;
        if drove.cancelled
            || !drove
                .driving
                .iter()
                .any(|state| state.done.as_ref().is_some_and(needs_chunks))
        {
            return;
        }
        verdicts = drove
            .driving
            .iter_mut()
            .map(|state| state.done.take().expect("finished evidence"))
            .collect();
    }
    let deadline = deadlines.split_completion(evidence);
    bindings
        .splitting
        .set(verdicts)
        .unwrap_or_else(|_| unreachable!());
    evidence_pass(pool, bindings, drove, scheduled, deadline).await;
}

async fn evidence_pass<'s>(
    pool: &rayon::ThreadPool,
    bindings: &'s Bindings<'s>,
    drove: &mut Drove,
    scheduled: bool,
    deadline: Option<(Instant, Fault)>,
) {
    let options = bindings.context.options;
    let work = bindings.work();
    let verdicts = bindings.evidence().expect("evidence phase");
    bindings
        .context
        .launch
        .explore(deadline.as_ref().map(|(at, _)| *at));
    let mut deadlines = Vec::with_capacity(verdicts.len());
    for (binding, dispatcher) in bindings.dispatchers.iter().enumerate() {
        if !bindings.explains_after() && !pending_chunks(&verdicts[binding], Some(work)) {
            deadlines.push(None);
            continue;
        }
        deadlines.push(deadline.clone());
        if bindings.with_evaluation(binding, |evaluation| evaluation.explore(deadline.clone())) {
            dispatcher.explore(deadline.clone());
        } else {
            dispatcher.limit_completion(deadline.clone());
        }
    }
    let finished: Vec<_> = drove.driving.iter().map(|state| state.finished).collect();
    let inbox = Arc::new(Inbox::new(scheduled));
    *lock(&bindings.context.sender) = Arc::clone(&inbox);
    if bindings.stop.is_cancelled() {
        inbox.send(Message::Cancelled);
    }
    let mut explained = drive(pool, bindings, &inbox, deadlines, scheduled).await;
    drove.cpu += explained.cpu;
    drove.cancelled |= explained.cancelled;
    for (verdict, evidence) in drove.driving.iter_mut().zip(&mut explained.driving) {
        evidence.partial_reads = std::mem::take(&mut verdict.partial_reads);
        evidence.matched_finder_fault = verdict.matched_finder_fault.take();
    }
    drove.driving = explained.driving;
    for (binding, ((state, finished), verdict)) in drove
        .driving
        .iter_mut()
        .zip(finished)
        .zip(verdicts)
        .enumerate()
    {
        // A verdict's time is the verdict pass's (S-G-40, S-G-52); a pass that failed
        // inside the engine keeps the verdict and projects whatever evidence settled
        // before the fault (S-G-40).
        state.finished = finished;
        if let Some(Err(fault)) = &state.done {
            let mut unexplained = verdict.clone();
            if let Ok(result) = &mut unexplained
                && !matches!(result.verdict, crate::eval::Truth::Unknown(_))
            {
                bindings.with_evaluation(binding, |evaluation| {
                    if needs_chunks(verdict)
                        && let Some(reads) = &mut result.decision
                    {
                        evaluation.recover_chunks(&mut reads.checks, fault);
                    }
                    if work == ChunkWork::Window && options.explain == Some(Level::Full) {
                        result.evidence = Some(Box::new(evaluation.unexplained(result, fault)));
                    }
                });
            }
            state.done = Some(unexplained);
        }
        // An exploration runs the full pass; the scan keeps the explanation it asked for.
        if let Some(Ok(result)) = &mut state.done
            && options.explain != Some(Level::Full)
        {
            result.evidence = verdict
                .as_ref()
                .ok()
                .and_then(|result| result.evidence.clone());
        }
    }
}

/// Watches the host's cancellation of a scan: it sets the scan's stop, which every binding
/// observes at its next primitive, and tells the driver (S-B-28).
fn watch_cancel(
    runtime: &tokio::runtime::Handle,
    handle: &ScanHandle,
    stop: &Cancel,
    sender: &Arc<Mutex<Arc<Inbox>>>,
) -> tokio::task::JoinHandle<()> {
    let cancel = handle.cancel.clone();
    let stop = stop.clone();
    let sender = Arc::clone(sender);
    runtime.spawn(async move {
        cancel.cancelled().await;
        stop.cancel();
        Arc::clone(&lock(&sender)).send(Message::Cancelled);
    })
}

/// Ends a scan's calls once its bindings have their outcomes: no call starts through the scan
/// from now on, and it drains its application calls within the cleanup bound (S-H-27). What it read goes back
/// under tier 1's bounds in canonical binding order (S-H-1), then unread pins in key order,
/// then the scan's holds end (S-H-10, S-H-17, S-H-18).
fn end(
    tier1: &crate::services::cache::Tier1,
    launch: &Launch,
    pins: &Pins,
    requests: &Requests,
    dispatchers: &[Dispatcher],
    application_keys: HashSet<CallKey>,
) -> Result<HashSet<CallKey>, ScanError> {
    let shared = launch
        .shared_tier
        .as_ref()
        .filter(|tier| !tier.application_callbacks());
    requests.discard_rejected_classifications(tier1);
    let drained = std::mem::take(&mut lock(pins).entries);
    let unsent = application_keys
        .into_iter()
        .filter(|key| {
            drained.get(key).is_none_or(|pinned| {
                let slot = pinned.hold.slot();
                !slot.submitted() && slot.value().is_none_or(|settled| settled.reply.unsent)
            })
        })
        .collect();
    let mut read_keys = HashSet::with_capacity(drained.len());
    let candidate = |key: CallKey, pinned: &Pinned| {
        if pinned.read.is_some() {
            return None;
        }
        let settled = pinned.hold.slot().value()?;
        settled
            .reply
            .fits_completion(launch.completion_limit)
            .then_some((key, settled, pinned.admission))
    };
    let mut events = Vec::new();
    for dispatcher in dispatchers {
        for key in dispatcher.take_reads() {
            let Some(pinned) = drained.get(&key) else {
                continue;
            };
            if read_keys.insert(key)
                && let Some(tier) = shared
                && let Some(settled) = pinned.hold.slot().value()
            {
                settled
                    .publish_shared(launch, tier1, tier)
                    .map_err(ScanError::Cache)?;
            }
            events.extend(candidate(key, pinned));
        }
    }
    let mut remaining: Vec<_> = drained
        .iter()
        .filter(|(key, _)| !read_keys.contains(key))
        .collect();
    remaining.sort_by_key(|(_, pinned)| pinned.order);
    events.extend(remaining.into_iter().filter_map(|(&key, pinned)| {
        candidate(key, pinned).filter(|(_, settled, _)| !settled.reply.has_unreadable_chunks())
    }));
    tier1.admit_in_order(
        events
            .into_iter()
            .map(|(key, settled, admission)| (key, settled.retained().clone(), admission)),
    );
    drop(drained);
    Ok(unsent)
}

fn partial_fault(reads: &BTreeMap<String, PartialRead>) -> Fault {
    let described = reads
        .iter()
        .map(|(alias, entry)| {
            let missing = entry.missing.values().copied().fold(0, u64::saturating_add);
            let kinds = entry
                .missing
                .iter()
                .map(|(kind, count)| format!("{kind} {count}"))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "model '{alias}' {missing} of {} pieces missing ({kinds})",
                entry.pieces
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    Fault::error(
        FailureType::HostPartialRead,
        format!("The rule found nothing in a partial host reply: {described}"),
    )
}

/// Drives the bindings' rounds until each has its outcome: the first rounds, then a round
/// whenever a call a binding waits for answers, its deadline passes or the scan is cancelled.
async fn drive<'s>(
    pool: &rayon::ThreadPool,
    bindings: &'s Bindings<'s>,
    inbox: &Inbox,
    deadlines: Vec<Option<(Instant, Fault)>>,
    scheduled: bool,
) -> Drove {
    let driving: Vec<Driving> = deadlines
        .into_iter()
        .map(|deadline| Driving {
            phase: Phase::Idle,
            first: true,
            stopped: false,
            done: None,
            deadline,
            waits: Vec::new(),
            finished: None,
            partial_reads: BTreeMap::new(),
            matched_finder_fault: None,
        })
        .collect();
    let mut pass = Pass {
        bindings,
        inbox,
        left: 0,
        next_signal_check: bindings.context.first_signal_check,
        drove: Drove {
            driving,
            cpu: Duration::ZERO,
            cancelled: false,
        },
    };
    let serial = bindings.context.launch.serial;
    if scheduled {
        run_rounds(pool, serial, |scope| {
            pass.start(scope);
            pass.receive(scope, true, true);
        });
        if pass.left > 0 && bindings.context.launch.on_caller() {
            // Pending work belongs to the scheduled driver even when a worker has already
            // sent its reply. Return the loop before running any more evaluator rounds.
            if !serial {
                bindings.context.watch_cancellation();
            }
            tokio::task::yield_now().await;
            run_rounds(pool, serial, |scope| pass.start_deferred(scope));
        }
        while pass.left > 0 {
            let waiting = inbox.receive_scheduled(pass.deadline(), &bindings.context.runtime);
            let message = if let Some(handle) = bindings.context.cancel.filter(|_| serial) {
                // The inbox already owns the deadline. Check its message before cancellation.
                match select(pin!(waiting), pin!(handle.cancel.cancelled())).await {
                    Either::Left((message, _)) => message,
                    Either::Right(((), _)) => Some(Message::Cancelled),
                }
            } else {
                waiting.await
            };
            run_rounds(pool, serial, |scope| {
                pass.step(scope, message);
                pass.receive(scope, true, true);
            });
        }
    } else {
        run_rounds(pool, serial, |scope| {
            pass.start(scope);
            pass.receive(scope, false, false);
        });
    }
    bindings.context.launch.release_application_readers();
    pass.drove
}

type RoundScope<'a, 's> = Option<&'a rayon::Scope<'s>>;

/// The serial driver runs this turn without a pool scope. Parallel turns borrow the
/// scan state until all their admitted workers return.
fn run_rounds<'s>(pool: &rayon::ThreadPool, serial: bool, run: impl FnOnce(RoundScope<'_, 's>)) {
    if serial {
        run(None);
    } else {
        pool.in_place_scope(|scope| run(Some(scope)));
    }
}

struct Pass<'a, 's> {
    bindings: &'s Bindings<'s>,
    inbox: &'a Inbox,
    left: usize,
    next_signal_check: Option<Instant>,
    drove: Drove,
}

impl<'s> Pass<'_, 's> {
    fn start(&mut self, scope: RoundScope<'_, 's>) {
        self.left = start(scope, self.bindings, &mut self.drove.driving);
    }

    fn start_deferred(&mut self, scope: RoundScope<'_, 's>) {
        for (binding, state) in self.drove.driving.iter_mut().enumerate() {
            if state.first && state.done.is_none() {
                wake(scope, self.bindings, binding, state);
            }
        }
        self.receive(scope, true, true);
    }

    fn deadline(&self) -> Option<Instant> {
        self.drove
            .driving
            .iter()
            .filter(|state| state.done.is_none() && !state.stopped)
            .filter_map(|state| state.deadline.as_ref().map(|(at, _)| *at))
            .min()
    }

    fn receive(&mut self, scope: RoundScope<'_, 's>, scheduled: bool, hand_off: bool) {
        // Keep consuming replies while other rounds run. A scope can end only when
        // every borrowed job has returned. The scheduled driver waits asynchronously
        // for the next effect once no CPU rounds remain.
        while self.left > 0
            && (!scheduled
                || self
                    .drove
                    .driving
                    .iter()
                    .any(|state| !matches!(state.phase, Phase::Idle)))
        {
            let cancel = self.bindings.context.cancel;
            let check_interrupt = self
                .bindings
                .context
                .check_interrupt
                .filter(|_| !self.drove.cancelled);
            let serial_driver = !scheduled && self.bindings.context.launch.serial;
            let message = if self.bindings.context.launch.on_caller() {
                let Some(round) = self.inbox.receive_caller_round() else {
                    return;
                };
                Some(round)
            } else if serial_driver
                && (check_interrupt.is_none()
                    || (self.next_signal_check.is_none_or(|at| Instant::now() < at)
                        && !cancel.is_some_and(ScanHandle::is_cancelled)))
                && let Some(message) = self.inbox.take_ready()
            {
                Some(message)
            } else {
                if serial_driver && self.bindings.context.check_interrupt.is_none() {
                    self.bindings.context.watch_cancellation();
                }
                self.inbox.receive(
                    self.deadline(),
                    cancel,
                    check_interrupt,
                    &mut self.next_signal_check,
                )
            };
            if hand_off && matches!(message, Some(Message::BlockingBuilder)) {
                // A registered text builder may wait for another scan. Return the
                // driver's executor slot while its borrowed CPU rounds finish.
                tokio::task::block_in_place(|| self.receive(scope, scheduled, false));
                return;
            }
            self.step(scope, message);
        }
    }

    fn adapter_exit(
        &mut self,
        scope: RoundScope<'_, 's>,
        binding: usize,
        settled: &Settled,
    ) -> bool {
        let Some(exit) = settled.reply.application_exit() else {
            return false;
        };
        let state = &self.drove.driving[binding];
        let launch = &self.bindings.context.launch;
        if state.done.is_none()
            && !state.stopped
            && state
                .deadline
                .as_ref()
                .is_none_or(|(at, _)| settled.finished < *at)
            && !launch.is_cancelled()
        {
            exit.deliver(launch.application.as_ref().expect("adapter scan binding"));
            self.drove.cancelled = true;
            stop_scan(scope, self.bindings, &mut self.drove.driving);
        }
        true
    }

    fn step(&mut self, scope: RoundScope<'_, 's>, message: Option<Message>) {
        if let Some(Message::Reply {
            binding, settled, ..
        }) = &message
            && self.adapter_exit(scope, *binding, settled)
        {
            return;
        }
        let Self {
            bindings,
            left,
            drove,
            ..
        } = self;
        let driving = &mut drove.driving;
        match message {
            Some(Message::BlockingBuilder) => {}
            Some(Message::Round {
                binding,
                result,
                cpu,
                waits,
                resolved_inline,
            }) => {
                #[cfg(feature = "fakes")]
                bindings.before_last_round_settles(*left, result.is_some());
                drove.cpu += cpu;
                if resolved_inline && result.is_none() {
                    driving[binding].phase = Phase::Again;
                }
                if round_ended(
                    scope,
                    bindings,
                    &mut driving[binding],
                    binding,
                    result.map(|value| *value),
                    waits,
                ) {
                    *left -= 1;
                    #[cfg(feature = "fakes")]
                    if bindings.evidence().is_none()
                        && let Some(observer) = bindings
                            .context
                            .options
                            .test_queue
                            .as_ref()
                            .and_then(|queue| queue.verdict_settled.as_ref())
                    {
                        observer(bindings.rules[binding].1);
                    }
                }
                #[cfg(feature = "fakes")]
                if let Some(now) = bindings.context.options.test_driver_now() {
                    stop_all(scope, bindings, driving, |state| {
                        if state.stopped { None } else { due(state, now) }
                    });
                }
            }
            Some(Message::Reply {
                binding,
                key,
                settled,
                usage,
            }) => {
                reply_arrived(
                    scope,
                    bindings,
                    &mut driving[binding],
                    binding,
                    key,
                    (settled, usage),
                );
            }
            Some(Message::Built {
                identity,
                result,
                finished,
            }) => {
                deliver_build(scope, bindings, driving, &identity, &result, finished);
            }
            Some(Message::CacheRead { binding }) => {
                let state = &mut driving[binding];
                if state.done.is_none() {
                    wake(scope, bindings, binding, state);
                }
            }
            Some(Message::Cancelled) => {
                drove.cancelled = true;
                stop_scan(scope, bindings, driving);
            }
            None => {
                let now = Instant::now();
                bindings.context.launch.release_application_readers();
                stop_all(scope, bindings, driving, |state| {
                    if state.stopped { None } else { due(state, now) }
                });
            }
        }
    }
}

/// A shared preparation makes all of its existing readers ready at the same time.
fn deliver_build<'s>(
    scope: RoundScope<'_, 's>,
    bindings: &'s Bindings<'s>,
    driving: &mut [Driving],
    identity: &BuildIdentity,
    result: &BuildResult,
    finished: Instant,
) {
    for (binding, key) in bindings.context.launch.build_waiters(identity, finished) {
        let state = &mut driving[binding];
        if state.done.is_some()
            || state
                .deadline
                .as_ref()
                .is_some_and(|(at, _)| finished >= *at)
        {
            continue;
        }
        let result = result.clone().map_err(|error| error.fault(&key.0));
        if bindings.dispatchers[binding].resolve_build(&key, result) {
            wake(scope, bindings, binding, state);
        }
    }
}

/// Records an arrived reply and wakes a binding that can make progress or must stop.
fn reply_arrived<'s>(
    scope: RoundScope<'_, 's>,
    bindings: &'s Bindings<'s>,
    state: &mut Driving,
    binding: usize,
    key: CallKey,
    (settled, usage): (Settled, Option<FlightUsage>),
) {
    let dispatcher = &bindings.dispatchers[binding];
    if state.done.is_some() {
        if settled.never_sent() {
            dispatcher.unsent(key);
        }
        return;
    }
    let past_deadline = settled.reply.past_deadline;
    let resolved = dispatcher.resolve(key, settled, usage);
    let now = Instant::now();
    if !state.stopped
        && let Some(stop) = due_after(state, now, past_deadline)
    {
        if state.deadline.as_ref().is_some_and(|(at, _)| *at <= now) {
            bindings.context.launch.release_application_readers();
        }
        bindings
            .context
            .launch
            .trace_fault(&stop, bindings.evidence().is_none());
        stop_binding(state, dispatcher, stop);
        wake(scope, bindings, binding, state);
    } else if resolved {
        wake(scope, bindings, binding, state);
    }
}

/// Takes a binding's ended round: its outcome, or its next round when a reply or a stop came
/// while it ran. True when the binding has its outcome.
fn round_ended<'s>(
    scope: RoundScope<'_, 's>,
    bindings: &'s Bindings<'s>,
    state: &mut Driving,
    binding: usize,
    result: Option<Result<RuleResult, Fault>>,
    waits: RoundWaits,
) -> bool {
    let again = state.phase == Phase::Again;
    state.phase = Phase::Idle;
    state.waits.extend(waits);
    // A round that ends pending with no call to wait for is a defect: the binding fails
    // rather than waiting forever.
    let result = result.or_else(|| {
        (!again
            && !bindings.dispatchers[binding].waits()
            && !bindings
                .context
                .launch
                .cache_reads
                .get()
                .is_some_and(|reads| reads.waits(binding)))
        .then(|| {
            Err(Fault::error(
                FailureType::Internal,
                "the rule's evaluation waits for no call",
            ))
        })
    });
    if let Some(mut result) = result {
        let dispatcher = &bindings.dispatchers[binding];
        match &mut result {
            Err(fault) => dispatcher.attribute_timeout(fault),
            Ok(result) => {
                if let crate::eval::Truth::Unknown(reason) = &mut result.verdict
                    && reason.fault.is_verdict_timeout()
                {
                    dispatcher.attribute_timeout(&mut Arc::make_mut(reason).fault);
                }
            }
        }
        if bindings.context.launch.trace.is_some()
            && let Some(fault) = match &result {
                Ok(result) => match &result.verdict {
                    crate::eval::Truth::Unknown(reason) => Some(&reason.fault),
                    _ => None,
                },
                Err(fault) => Some(fault),
            }
        {
            bindings
                .context
                .launch
                .trace_fault(fault, bindings.evidence().is_none());
        }
        // The binding no longer needs its calls (S-B-16), unless the pass after the verdicts
        // explains or explores its verdict: that pass joins them, and the scan ends them once
        // it has (`scan`).
        let decided = matches!(
            &result,
            Ok(verdict) if !matches!(verdict.verdict, crate::eval::Truth::Unknown(_))
        );
        let read_after = decided
            && bindings.evidence().is_none()
            && (bindings.explains_after() || bindings.explains_verdict() || needs_chunks(&result));
        if !state.waits.is_empty() {
            bindings.dispatchers[binding].keep_reported_tokenizer_usage(Instant::now());
        }
        if !read_after {
            for wait in state.waits.drain(..) {
                wait.abort();
            }
        }
        if result.is_err() && !bindings.reads_after_verdict() {
            let completed = lock(&bindings.evaluations[binding]).take();
            drop(completed);
        }
        state.done = Some(result);
        state.finished = Some(Instant::now());
        return true;
    }
    if again {
        wake(scope, bindings, binding, state);
    }
    false
}

fn stop_scan<'s>(scope: RoundScope<'_, 's>, bindings: &'s Bindings<'s>, driving: &mut [Driving]) {
    bindings.stop.cancel();
    bindings.context.launch.release_application_readers();
    let cancelled = Fault::stop(StopKind::Cancelled, "the scan was cancelled");
    stop_all(scope, bindings, driving, |_| Some(cancelled.clone()));
}

/// Stops every unfinished binding that `stop` gives a stop, and runs its next round.
fn stop_all<'s>(
    scope: RoundScope<'_, 's>,
    bindings: &'s Bindings<'s>,
    driving: &mut [Driving],
    stop: impl Fn(&Driving) -> Option<Fault>,
) {
    for (binding, state) in driving.iter_mut().enumerate() {
        if state.done.is_some() {
            continue;
        }
        if let Some(fault) = stop(state) {
            bindings
                .context
                .launch
                .trace_fault(&fault, bindings.evidence().is_none());
            stop_binding(state, &bindings.dispatchers[binding], fault);
            wake(scope, bindings, binding, state);
        }
    }
}

/// Starts each binding's first round, and returns how many bindings are left. A binding whose
/// deadline passed before it started takes its stop without running, as a rule does whose
/// inspection budget is spent before it starts (S-B-26, S-G-10).
fn start<'s>(
    scope: RoundScope<'_, 's>,
    bindings: &'s Bindings<'s>,
    driving: &mut [Driving],
) -> usize {
    #[cfg(feature = "fakes")]
    let test_queue = bindings
        .context
        .options
        .test_queue
        .as_deref()
        .filter(|_| bindings.evidence().is_none());
    #[cfg(feature = "fakes")]
    if let Some(queue) = test_queue {
        (queue.before)();
    }
    let started = Instant::now();
    let mut left = driving.len();
    let launch = &bindings.context.launch;
    let mut start_binding = |binding: usize, state: &mut Driving| {
        if let Some(verdicts) = bindings.evidence()
            && !bindings.explains_after()
            && !pending_chunks(&verdicts[binding], Some(bindings.work()))
        {
            state.done = Some(verdicts[binding].clone());
            left -= 1;
            return;
        }
        if let Some(stop) = due(state, started)
            && bindings.evidence().is_some()
        {
            // An explanation pass out of time before it starts still explains, from what
            // the verdict settled; what it would compute reads the stop (S-G-40).
            launch.trace_fault(&stop, false);
            stop_binding(state, &bindings.dispatchers[binding], stop);
            wake(scope, bindings, binding, state);
        } else if let Some(stop) = due(state, started) {
            launch.trace_fault(&stop, true);
            state.stopped = true;
            state.done = Some(Err(stop));
            state.finished = Some(started);
            left -= 1;
        } else {
            wake(scope, bindings, binding, state);
        }
    };
    for (binding, state) in driving.iter_mut().enumerate() {
        start_binding(binding, state);
    }
    #[cfg(feature = "fakes")]
    if let Some(queue) = test_queue {
        (queue.after)();
    }
    left
}

/// The stop of `state`'s deadline, once it has passed.
fn due(state: &Driving, now: Instant) -> Option<Fault> {
    state
        .deadline
        .as_ref()
        .filter(|(at, _)| *at <= now)
        .map(|(_, stop)| stop.clone())
}

/// The stop due once a call settles: the deadline's stop when it has passed, or at once when
/// the call's attempt could not start before the deadline (S-E-29).
fn due_after(state: &Driving, now: Instant, past_deadline: bool) -> Option<Fault> {
    due(state, now).or_else(|| {
        state
            .deadline
            .as_ref()
            .filter(|_| past_deadline)
            .map(|(_, stop)| stop.clone())
    })
}

/// Runs `binding`'s next round, or marks the running one to run again.
#[expect(
    clippy::too_many_lines,
    reason = "the round owns wake, evaluation, call admission and result delivery"
)]
fn wake<'s>(
    scope: RoundScope<'_, 's>,
    bindings: &'s Bindings<'s>,
    binding: usize,
    state: &mut Driving,
) {
    let (rule, name) = bindings.rules[binding];
    let context = &bindings.context;
    let inline = context.launch.on_caller();
    if inline && !context.launch.serial && bindings.rules.len() > 1 {
        return;
    }
    if state.phase != Phase::Idle {
        state.phase = Phase::Again;
        return;
    }
    state.phase = Phase::Running;
    let first = std::mem::replace(&mut state.first, false);
    let deadline = state.deadline.as_ref().map(|(at, _)| *at);
    let inbox = context.sender();
    let cache_scope = context.launch.shared_tier.as_ref().map(|_| {
        if let Some(reads) = context.launch.cache_reads.get() {
            reads.begin(binding);
        }
        shared_reads::Scope {
            launch: Arc::clone(&context.launch),
            inbox: Arc::clone(&inbox),
            binding,
            watch: StopView {
                deadline: state.deadline.clone(),
                cancelled: Some(context.launch.stop.clone()),
                #[cfg(feature = "fakes")]
                clock: context
                    .options
                    .test_queue
                    .as_ref()
                    .map(|queue| Arc::clone(&queue.worker_clock)),
            },
        }
    });
    let ticket = bindings
        .admission_groups
        .get(rule)
        .copied()
        .flatten()
        .map(|group| (group, inbox.reserve_admission(group)));
    let queued = context
        .launch
        .trace
        .as_ref()
        .filter(|_| !inline && !context.launch.serial)
        .map(|_| Instant::now());
    let run = move || {
        if let (Some(trace), Some(queued)) = (context.launch.trace.as_ref(), queued) {
            trace.interval(Wait::Pool, queued, Instant::now());
        }
        let began = context.launch.round_clock();
        let _builder_scope = (context.blocking_rounds && inbox.notified.is_some()).then(|| {
            let wait = if context.launch.serial {
                BuilderWait::Driver
            } else {
                BuilderWait::Worker(Arc::clone(&inbox))
            };
            BuilderScope(BUILDER_WAIT.with(|slot| slot.replace(Some(wait))))
        });
        let dispatcher = &bindings.dispatchers[binding];
        let round = || {
            guarded(name, || {
                let mut waits = RoundWaits::new();
                let mut first_round = first;
                loop {
                    let result =
                        evaluate_round(bindings, binding, rule, std::mem::take(&mut first_round));
                    if ticket.is_some()
                        || (context.builder_interrupt.is_some() && bindings.stop.is_cancelled())
                    {
                        return (result, waits);
                    }
                    let resolved_any = context.start_calls(
                        binding,
                        name,
                        dispatcher,
                        bindings.evidence().map(|_| bindings.work()),
                        deadline,
                        false,
                        result.is_none(),
                        &mut waits,
                    );
                    if result.is_some() || !resolved_any {
                        return (result, waits);
                    }
                }
            })
        };
        let (result, waits) = if let Some(cache_scope) = cache_scope {
            crate::services::shared_reads::with_scope(Arc::new(cache_scope), round)
        } else {
            round()
        };
        // The helpers a round waits for lend this thread their CPU (S-G-52).
        let cpu = context.launch.round_cpu(began);
        let result = result.map(Box::new);
        if ticket.is_some() {
            let ready = ReadyRound {
                binding,
                deadline,
                result,
                cpu,
            };
            admit_ready(bindings, &inbox, ready, ticket, false);
        } else {
            inbox.send(Message::Round {
                binding,
                result,
                cpu,
                waits,
                resolved_inline: false,
            });
        }
    };
    // The eligibility plan bounds every selected round. The caller cannot wait on a
    // pool worker that might be running a Python builder for another scan.
    if let Some(scope) = scope.filter(|_| !inline) {
        scope.spawn(move |_| run());
    } else {
        run();
    }
}

/// Evaluates one round on the worker, resuming it after any resolved calls.
fn evaluate_round(
    bindings: &Bindings<'_>,
    binding: usize,
    rule: usize,
    first: bool,
) -> Option<Result<RuleResult, Fault>> {
    let context = &bindings.context;
    let dispatcher = &bindings.dispatchers[binding];
    let explicit = if first && bindings.evidence().is_none() {
        bindings.state.explicit_reads_with(
            rule,
            context.options.parameters(rule, bindings.rules[binding].1),
        )
    } else {
        None
    };
    if let Some(verdicts) = bindings.evidence() {
        match &verdicts[binding] {
            Ok(verdict) if !matches!(verdict.verdict, crate::eval::Truth::Unknown(_)) => {
                dispatcher.begin_round();
                bindings.with_evaluation(binding, |evaluation| {
                    let options = context.options;
                    let evidence = if bindings.explains_after() {
                        evaluation.explain(verdict).map(Some)
                    } else {
                        Some(None)
                    };
                    let work = bindings.work();
                    let chunks = pending_chunks(&verdicts[binding], Some(work));
                    let grounded = !chunks
                        || evaluation.ground_chunks(
                            matches!(verdict.verdict, crate::eval::Truth::True),
                            work,
                        );
                    evidence.filter(|_| grounded).map(|evidence| {
                        let mut explained = verdict.clone();
                        if let Some(evidence) = evidence {
                            explained.evidence = Some(Box::new(evidence));
                        }
                        if let Some(reads) = explained.decision.as_mut() {
                            if chunks {
                                evaluation.refresh_chunks(&mut reads.checks, work);
                            }
                            if options.explore && bindings.explains_after() {
                                reads.explored = evaluation.explored_checks();
                            }
                        }
                        Ok(explained)
                    })
                })
            }
            // A rule without a verdict is not explained (S-G-36).
            other => Some(other.clone()),
        }
    } else if let Some(fault) = explicit {
        Some(Err(fault))
    } else {
        #[cfg(test)]
        bindings.verdict_eval_rounds.fetch_add(1, Ordering::Relaxed);
        dispatcher.begin_round();
        let mut slot = lock(&bindings.evaluations[binding]);
        let evaluation = slot
            .as_mut()
            .expect("the binding still needs its evaluator");
        let result = if let Some(direct) = context.direct {
            evaluation.direct_round(direct)
        } else {
            evaluation.round().map(Ok)
        };
        if result.is_some() && !bindings.reads_after_verdict() {
            // Release private working state on the worker that performed the last read.
            let completed = slot.take();
            drop(slot);
            drop(completed);
        }
        result
    }
}

fn admit_ready(
    bindings: &Bindings<'_>,
    inbox: &Inbox,
    round: ReadyRound,
    ticket: Option<(usize, usize)>,
    from_driver: bool,
) {
    if let Some((group, ticket)) = ticket {
        if inbox.ready_for_admission(group, ticket, round) {
            while let Some(round) = inbox.next_admission(group) {
                admit_round(bindings, inbox, round, true, from_driver);
            }
        }
    } else {
        admit_round(bindings, inbox, round, false, from_driver);
    }
}

fn may_admit(bindings: &Bindings<'_>, round: &ReadyRound) -> bool {
    !round.result.as_deref().is_some_and(Result::is_err)
        && !bindings.stop.is_cancelled()
        && round.deadline.is_none_or(|at| Instant::now() < at)
}

/// Launches an evaluated binding before the later bindings that can share its calls.
fn admit_round(
    bindings: &Bindings<'_>,
    inbox: &Inbox,
    round: ReadyRound,
    ordered: bool,
    from_driver: bool,
) {
    let admit = may_admit(bindings, &round);
    let ReadyRound {
        binding,
        deadline,
        result,
        cpu,
    } = round;
    let (_, name) = bindings.rules[binding];
    let began = bindings.context.launch.round_clock();
    let mut resolved_inline = false;
    let (result, waits) = guarded(name, || {
        let mut waits = RoundWaits::new();
        if admit {
            resolved_inline = bindings.context.start_calls(
                binding,
                name,
                &bindings.dispatchers[binding],
                bindings.evidence().map(|_| bindings.work()),
                deadline,
                ordered,
                result.is_none(),
                &mut waits,
            );
        }
        (result.map(|value| *value), waits)
    });
    let finished = Message::Round {
        binding,
        result: result.map(Box::new),
        cpu: cpu + bindings.context.launch.round_cpu(began),
        waits,
        resolved_inline,
    };
    if from_driver {
        // The driver already has the inbox. Append in the same order as a worker
        // publication so replies received during admission stay ahead of this round.
        lock(&inbox.queue).messages.push_back(finished);
    } else {
        inbox.send(finished);
    }
}

/// What a round ends with: the binding's outcome, or `None` while a call is pending, and the
/// waiters of the calls it started.
type RoundEnd = (Option<Result<RuleResult, Fault>>, RoundWaits);
type RoundWaits = SmallVec<[tokio::task::AbortHandle; 1]>;

/// Runs `binding`'s round `round`. A defect that panics inside it fails the binding with
/// `internal`; the scan still ends, and tracked calls still get bounded cleanup (S-H-27).
fn guarded(rule: &str, round: impl FnOnce() -> RoundEnd) -> RoundEnd {
    catch_unwind(AssertUnwindSafe(round))
        .unwrap_or_else(|panic| (Some(Err(engine_fault(rule, &*panic))), RoundWaits::new()))
}

/// The `internal` failure of rule `rule` a defect ended with `panic` (S-G-26).
fn engine_fault(rule: &str, panic: &(dyn std::any::Any + Send)) -> Fault {
    Fault::error(
        FailureType::Internal,
        format!(
            "Rule '{rule}' failed inside the engine: {}",
            panic_text(panic)
        ),
    )
}

/// The effective provider model name recorded in `models_called`: for tokenizer requests,
/// `tokens.model` when declared, otherwise the alias's `model` (Python `484d94b9` parity).
fn called_model<'a>(loaded: &'a Prepared, alias: &str, tokenizer: bool) -> Option<&'a str> {
    if tokenizer
        && let Some(model) = loaded
            .compiled
            .policy
            .tokens()
            .get(alias)
            .and_then(|tokens| tokens.tokenizer_model.as_deref())
    {
        return Some(model);
    }
    loaded
        .bound
        .services
        .aliases
        .get(alias)
        .map(|service| service.model.as_str())
}

/// Name only the faults that made a selected binding fail, before projecting the reports.
fn trace_rule_failures(
    trace: &ScanTrace,
    policy: &Policy,
    names: &[&str],
    decided: &[Option<RuleOutcome>],
    driving: &[Driving],
) {
    let mut evaluated = driving.iter();
    for (&name, outcome) in names.iter().zip(decided) {
        let fault = match outcome {
            Some(RuleOutcome::Failed(fault)) => fault,
            Some(_) => continue,
            None => match evaluated.next().and_then(|state| state.done.as_ref()) {
                Some(Err(fault)) => fault,
                Some(Ok(result)) => match &result.verdict {
                    crate::eval::Truth::Unknown(reason) => &reason.fault,
                    _ => continue,
                },
                None => continue,
            },
        };
        let origin = fault.rule_origin.map_or(name, |index| {
            &policy.declarations()[(index.get() - 1) as usize].name
        });
        trace.rule_failure(origin, fault);
    }
}

/// The scan's record: each selected binding's outcome, usage and calls, in selection order.
/// `unfinished` holds, with decision paths, the checks a binding that ended without a
/// verdict settled; a rule failed before it ran settled none (S-G-43).
#[expect(clippy::too_many_arguments, reason = "the parts of one scan's record")]
fn record(
    loaded: &Prepared,
    input: &crate::services::conversation::Input,
    names: &[&str],
    declarations: &[usize],
    decided: Vec<Option<RuleOutcome>>,
    driving: Vec<Driving>,
    unfinished: Vec<Option<Vec<crate::eval::decision::CheckRead>>>,
    dispatchers: &[Dispatcher<'_>],
    unsent: &HashSet<CallKey>,
    called: Instant,
    timing: Timing,
    decision_paths: bool,
    cutoff: Instant,
) -> ScanReport {
    let mut evaluated = driving.into_iter().zip(unfinished).zip(dispatchers);
    let mut rules = Vec::with_capacity(names.len());
    let mut flights = BTreeMap::<UsageKey, FlightReport>::new();
    let mut attempts = Vec::new();
    let mut models_called: BTreeSet<String> = BTreeSet::new();
    for ((name, &declaration), outcome) in names.iter().zip(declarations).zip(decided) {
        let name = (*name).to_owned();
        let mut report = match outcome {
            Some(RuleOutcome::Skipped) => RuleReport::of(name, Verdict::Skipped),
            Some(RuleOutcome::Failed(fault)) => {
                let mut report = RuleReport::of(name, Verdict::failed(&fault));
                report.checks = decision_paths.then(Vec::new);
                report
            }
            Some(RuleOutcome::Evaluated(_)) => unreachable!("prepare decides no evaluation"),
            None => {
                let ((state, unfinished), dispatcher) =
                    evaluated.next().expect("one state per evaluation");
                let ledger = dispatcher.ledger(input, unsent, cutoff, &mut attempts);
                let mut report = match state.done.expect("every binding finished") {
                    Ok(result) => RuleReport::evaluated(name, result),
                    Err(fault) => {
                        let mut report = RuleReport::of(name, Verdict::failed(&fault));
                        report.failure_model_calls = fault.model_calls;
                        report.checks = unfinished;
                        report
                    }
                };
                let finished = state.finished;
                report.partial_reads = state.partial_reads;
                report.matched_finder_fault = state.matched_finder_fault;
                report.seconds = finished.map_or(0.0, |finished| {
                    finished.duration_since(called).as_secs_f64()
                });
                report.read_tokens = ledger.read_tokens;
                report.read_chars = ledger.read_chars;
                let mut models: Vec<String> = Vec::new();
                let mut usage_by_alias = BTreeMap::<Arc<str>, UsageRecord>::new();
                for call in ledger.calls {
                    if let Some(model) = called_model(loaded, &call.alias, call.tokenizer) {
                        models.push(model.to_owned());
                    }
                    let Some(key) = call.key else { continue };
                    if !call.sent && call.reply.is_none() {
                        continue;
                    }
                    let tokens = call.reply.as_ref().and_then(Settled::reported_usage);
                    let usage = usage_by_alias.entry(Arc::clone(&call.alias)).or_default();
                    let flight = flights.entry(key).or_default();
                    if call.sent {
                        usage.sent(tokens.clone(), call.speculative);
                        flight.sender = Some((call.alias, call.speculative));
                    } else {
                        usage.hit(tokens.clone());
                        flight.readers.insert(call.alias);
                    }
                    if flight.tokens.is_none() {
                        flight.tokens = tokens;
                    }
                }
                report.usage = usage_by_alias
                    .into_iter()
                    .map(|(alias, usage)| (alias.to_string(), usage))
                    .collect();
                models.sort();
                models.dedup();
                models_called.extend(models.iter().cloned());
                report.models_called = models;
                report
            }
        };
        report.declaration = Some(declaration);
        rules.push(report);
    }
    let mut report = ScanReport::project(
        rules,
        scan_usage(flights),
        &attempts,
        timing,
        called.elapsed().as_secs_f64(),
    );
    report.models_called = models_called.into_iter().collect();
    report
}

type UsageTokens = [crate::services::effect::UsageCount; 4];

/// One physical request or shared-cache reply, across all bindings that used it.
#[derive(Default)]
struct FlightReport {
    sender: Option<(Arc<str>, bool)>,
    readers: BTreeSet<Arc<str>>,
    tokens: Option<UsageTokens>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum UsageKey {
    Flight(u64),
    Finder((u64, u64)),
    Shared(CallKey),
}

/// Stops a binding's waiting: every unresolved leaf reads `stop`, and it leaves its calls,
/// which run on for their other waiters (S-H-23).
fn stop_binding(state: &mut Driving, dispatcher: &Dispatcher<'_>, stop: Fault) {
    state.stopped = true;
    dispatcher.stop(stop);
    for wait in state.waits.drain(..) {
        wait.abort();
    }
}

/// How a binding's waiter of a call begins.
enum Begin {
    /// Reading the call it joined or started.
    Read(Waiter<Settled>, Option<ReplacementTurn>),
    /// Joining the key once its teardown has ended (S-H-24), on the effects runtime, so no
    /// pool thread waits for it.
    Join {
        startup: Option<Turn>,
        replacement: Option<ReplacementTurn>,
    },
}

impl Context<'_> {
    /// Starts the calls the binding admitted during its last round and adds their waiters
    /// to the round buffer. Returns whether an inline reply opened more work.
    #[expect(clippy::too_many_arguments, reason = "the binding's current round")]
    #[allow(
        clippy::too_many_lines,
        reason = "a round reserves, starts, and resolves its calls"
    )]
    fn start_calls(
        &self,
        binding: usize,
        rule: &str,
        dispatcher: &Dispatcher<'_>,
        evidence: Option<ChunkWork>,
        deadline: Option<Instant>,
        ordered: bool,
        pending: bool,
        waits: &mut RoundWaits,
    ) -> bool {
        let mut resolved_any = false;
        let inline = self.launch.on_caller() || self.launch.serial;
        let mut pending_calls = SmallVec::<[_; 1]>::new();
        let mut rate_refusals = Vec::new();
        let binding_deadline = deadline.and_then(|_| dispatcher.binding_deadline());
        let mut ready = dispatcher.take_admitted();
        let explaining = evidence.is_some();
        // Split predicates retain the verdict walk's start order. Explanations
        // and host windows keep their reporting order.
        if evidence != Some(ChunkWork::Window) {
            self.call_policy
                .order_starts(&mut ready, self.following_work);
        }
        for AdmittedCall { keys, call, .. } in ready {
            if inline && deadline.is_some_and(|at| Instant::now() >= at) {
                dispatcher.unsent(keys.logical);
                continue;
            }
            let policy = self.call_policy.for_call(&call);
            let alias = &policy.service;
            let key = keys.physical;
            if pending
                && let Some(resolved) = self.launch.resolve_settled(
                    key,
                    &call,
                    alias,
                    self.options.keeps_results,
                    |settled, usage| {
                        if let Some(trace) = self.launch.trace.as_ref()
                            && let Err(fault) = &settled.reply.answer
                            && let Some(logical) =
                                model_span(trace, keys.logical, alias, &call, Instant::now())
                        {
                            logical.outcome(
                                crate::services::effect::ReportedUsage::Missing,
                                Some(fault.failure_type.as_str()),
                                fault.retry_reason.and_then(quarry_retry::StopReason::code),
                            );
                        }
                        dispatcher.resolve_if_timely(keys.logical, settled, usage, || {
                            self.options.reply_now()
                        })
                    },
                )
            {
                if matches!(resolved, Resolved::Wake) {
                    resolved_any = true;
                }
                continue;
            }
            let accepts_packed_windows = call.op == "window_spans"
                && match alias.transport_for(call.op) {
                    Transport::Provider(provider) => provider.packed_window_ids(),
                };
            let call = call.into_transport_call(accepts_packed_windows);
            let tracked = matches!(alias.transport_for(call.op), Transport::Provider(provider)
                if provider.tracks_submission(&call));
            let departure = tracked.then(|| Departure {
                stop: self.launch.stop.clone(),
                deadline,
            });
            let shared = departure.as_ref().filter(|_| self.launch.shared_bindings);
            let admission = admission_of(alias, &call, self.options.keeps_results);
            let start_deadline = binding_deadline
                .as_ref()
                .and_then(|deadline| policy.deadline(&call, deadline));
            let Some((begin, starter)) =
                self.begin_call(key, admission, shared, ordered, start_deadline.as_ref())
            else {
                let deadline = start_deadline
                    .as_ref()
                    .expect("a declined start has a deadline");
                let settled = Settled::deadline_veto(deadline);
                resolved_any |= matches!(
                    dispatcher.resolve_if_timely(keys.logical, settled, None, || self
                        .options
                        .reply_now()),
                    Resolved::Wake
                );
                continue;
            };
            let sending = dispatcher.sending(keys.logical);
            let rule: Arc<str> = Arc::from(rule);
            let own = starter.is_some();
            if let Some(starter) = starter {
                if !explaining
                    && self.launch.shared_tier.is_none()
                    && let Some(refusal) = rate_refusal(
                        alias,
                        &call,
                        RateCheck::Verdict(&self.launch.deadlines, deadline),
                        self.launch.scan,
                        self.launch.trace.as_ref(),
                        keys.logical,
                    )
                {
                    let settled = refusal.complete(starter, sending);
                    drop(begin);
                    rate_refusals.push((keys.logical, settled));
                    continue;
                }
                dispatcher.start_guardrail_read(keys.logical, &call);
                self.launch
                    .start(starter, alias, &call, &rule, &sending, true);
            }
            pending_calls.push((
                keys,
                call,
                alias,
                rule,
                begin,
                own,
                admission,
                sending,
                departure,
                start_deadline,
            ));
        }
        for (key, settled) in rate_refusals {
            self.sender().send(Message::Reply {
                binding,
                key,
                settled,
                usage: None,
            });
        }
        for (keys, call, alias, rule, begin, own, admission, sending, departure, start_deadline) in
            pending_calls
        {
            if pending
                && inline
                && let Some(resolved) = self.launch.resolve_settled(
                    keys.physical,
                    &call,
                    alias,
                    self.options.keeps_results,
                    |settled, usage| {
                        dispatcher.resolve_if_timely(keys.logical, settled, usage, || {
                            self.options.reply_now()
                        })
                    },
                )
            {
                resolved_any |= matches!(resolved, Resolved::Wake);
                continue;
            }
            waits.push(self.spawn_wait(
                binding,
                keys.physical,
                call,
                Arc::clone(alias),
                rule,
                begin,
                own,
                admission,
                explaining,
                sending,
                departure,
                start_deadline,
            ));
        }
        waits.extend(
            dispatcher
                .take_builds(pending)
                .filter_map(|build| self.spawn_build(binding, build)),
        );
        resolved_any
    }

    /// Joins a prior reader's pin or reserves the flight in this binding's admission turn.
    fn begin_call(
        &self,
        key: CallKey,
        admission: Admission,
        shared: Option<&Departure>,
        ordered: bool,
        deadline: Option<&StartDeadline>,
    ) -> Option<(Begin, Option<Starter<CallKey, Settled>>)> {
        let mut pins = lock(&self.pins);
        // Attaching never waits for an earlier ask; keep the most permissive admission across
        // readers (S-H-18). Only taking over a flight waits.
        if let Some(waiter) = pins.attach(key, None, admission) {
            let replacement = pins.replacements.get_mut(&key).map(Replacements::next);
            return Some((Begin::Read(waiter, replacement), None));
        }
        if let Some(turns) = pins.joining.get_mut(&key) {
            let startup = Some(turns.turn());
            let replacement = pins.replacement(key, ordered);
            return Some((
                Begin::Join {
                    startup,
                    replacement,
                },
                None,
            ));
        }
        if let Some(turns) = pins.replacements.get_mut(&key) {
            return Some((
                Begin::Join {
                    startup: None,
                    replacement: Some(turns.next()),
                },
                None,
            ));
        }
        match lookup_or_join_call(&self.launch.cache, &self.launch.calls, &key, deadline) {
            CallLookup::Declined => None,
            CallLookup::Cached(settled, read) => {
                let slot = Slot::settled(settled);
                let waiter = slot.attach().expect("a settled slot attaches");
                pin_call(
                    &mut pins,
                    &self.launch.calls,
                    key,
                    slot,
                    admission,
                    Some(read),
                    None,
                );
                Some((Begin::Read(waiter, None), None))
            }
            CallLookup::Flight(Joined::Start(starter, waiter)) => {
                pin_call(
                    &mut pins,
                    &self.launch.calls,
                    key,
                    waiter.slot(),
                    admission,
                    None,
                    shared,
                );
                Some((Begin::Read(waiter, None), Some(starter)))
            }
            CallLookup::Flight(Joined::Wait(waiter)) => {
                pin_call(
                    &mut pins,
                    &self.launch.calls,
                    key,
                    waiter.slot(),
                    admission,
                    None,
                    shared,
                );
                let replacement = pins.replacement(key, ordered);
                Some((Begin::Read(waiter, replacement), None))
            }
            CallLookup::Flight(Joined::Busy(_)) => {
                #[cfg(feature = "fakes")]
                if let Some(observer) = &self.options.on_busy_call {
                    let _ = observer.send(());
                }
                let startup = Some(pins.joining.entry(key).or_default().turn());
                let replacement = pins.replacement(key, ordered);
                Some((
                    Begin::Join {
                        startup,
                        replacement,
                    },
                    None,
                ))
            }
        }
    }

    fn spawn_build(&self, binding: usize, build: Build) -> Option<tokio::task::AbortHandle> {
        let (identity, mut receiver) = self.launch.build(binding, build)?;
        let sender = self.sender();
        let task = self.runtime.spawn(async move {
            if let Ok(result) = receiver.wait_for(Option::is_some).await
                && let Some((result, finished)) = result.clone()
            {
                sender.send(Message::Built {
                    identity,
                    result,
                    finished,
                });
            }
        });
        Some(task.abort_handle())
    }

    /// Spawns `binding`'s waiter of `key`: it reads the call's outcome and sends it to the
    /// driver, asking again through this scan when the call was abandoned or failed for a
    /// reason tied to another scan's host (S-H-21, S-H-22).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "the waiter owns attachment, attribution and reissues until it delivers a reply"
    )]
    fn spawn_wait(
        &self,
        binding: usize,
        key: CallKey,
        call: Arc<Call>,
        alias: Arc<Alias>,
        rule: Arc<str>,
        mut begin: Begin,
        own: bool,
        admission: Admission,
        explaining: bool,
        sending: Sending,
        departure: Option<Departure>,
        start_deadline: Option<StartDeadline>,
    ) -> tokio::task::AbortHandle {
        #[cfg(test)]
        if !explaining {
            self.launch.waiter_launches.fetch_add(1, Ordering::Relaxed);
        }
        let sender = self.sender();
        let launch = Arc::clone(&self.launch);
        let mut application = departure.is_some().then(|| lock(&self.launch.state));
        if let (Some(departure), Begin::Read(waiter, _)) = (&departure, &mut begin) {
            waiter.set_departure(departure);
        }
        let mut attached = launch
            .trace
            .as_ref()
            .filter(|_| !own)
            .and_then(|trace| joined_wait(trace, &begin));
        let task = self.runtime.spawn(async move {
            let ask = Ask {
                key,
                alias: &alias,
                call: &call,
                rule: &rule,
                admission,
                sending: &sending,
                shared: departure.as_ref().filter(|_| launch.shared_bindings),
                deadline: start_deadline.as_ref(),
            };
            let (mut waiter, mut own, replacement) = match begin {
                Begin::Read(waiter, replacement) => (waiter, own, replacement),
                Begin::Join {
                    startup,
                    replacement,
                } => {
                    if let Some(turn) = &startup {
                        turn.wait().await;
                    }
                    let joined = launch
                        .rejoin(&ask, None, explaining, replacement.as_ref())
                        .await;
                    drop(startup);
                    let Some((waiter, own)) = joined else { return };
                    (waiter, own, replacement)
                }
            };
            let mut reissued = false;
            loop {
                if !own && waiter.joined_running() {
                    sending.joined_in_flight();
                }
                if let Some(departure) = &departure {
                    waiter.set_departure(departure);
                }
                let read = if let Some(trace) = launch.trace.as_ref().filter(|_| !own) {
                    observed_read(trace, &waiter, sending.1, &alias, &call, attached.take()).await
                } else {
                    waiter.wait_async().await
                };
                let settled = match read {
                    Read::Done(settled) => settled,
                    // A call this waiter started ends without a reply only through a
                    // defect: it fails, rather than starting the call again and again.
                    Read::Abandoned | Read::TimedOut if own => missing_reply(&call.service),
                    Read::Abandoned | Read::TimedOut => {
                        let old = waiter.slot();
                        match launch
                            .rejoin(&ask, Some(&old), explaining, replacement.as_ref())
                            .await
                        {
                            Some(joined) => (waiter, own) = joined,
                            None => return,
                        }
                        continue;
                    }
                };
                let settled = match launch.settled_action(&settled, &call, reissued) {
                    SettledAction::WaitForStop => return,
                    action @ (SettledAction::Rejoin | SettledAction::ReissueOwn) => {
                        reissued = true;
                        let old = waiter.slot();
                        let joined = if matches!(action, SettledAction::Rejoin) {
                            launch
                                .rejoin(&ask, Some(&old), explaining, replacement.as_ref())
                                .await
                        } else {
                            launch
                                .reissue_own(&ask, &old, explaining, replacement.as_ref())
                                .await
                        };
                        let Some(joined) = joined else { return };
                        (waiter, own) = joined;
                        continue;
                    }
                    SettledAction::DecodeCompletion => {
                        launch.read_completion(settled, &call.service).await
                    }
                    SettledAction::Ready => settled,
                };
                drop(replacement);
                // Release the flight and scan state before the driver can finish the scan.
                let key = sending.1;
                let usage = launch
                    .usage_groups
                    .as_ref()
                    .and_then(|_| waiter.slot().usage.get().cloned());
                drop(waiter);
                drop(launch);
                drop(sending);
                sender.send(Message::Reply {
                    binding,
                    key,
                    settled,
                    usage,
                });
                return;
            }
        });
        let abort = task.abort_handle();
        if let Some(application) = &mut application {
            application.application_waits.push((key, task));
        }
        abort
    }
}

fn joined_wait(
    trace: &Arc<ScanTrace>,
    begin: &Begin,
) -> Option<crate::services::telemetry::Waiting> {
    match begin {
        Begin::Read(waiter, _) if waiter.slot().value().is_none() => trace.wait(Wait::InFlight),
        _ => None,
    }
}

async fn observed_read(
    trace: &Arc<ScanTrace>,
    waiter: &Waiter<Settled>,
    key: CallKey,
    alias: &Alias,
    call: &Call,
    attached: Option<crate::services::telemetry::Waiting>,
) -> Read<Settled> {
    let in_flight = attached.or_else(|| {
        waiter
            .slot()
            .value()
            .is_none()
            .then(|| trace.wait(Wait::InFlight))
            .flatten()
    });
    let waiting = in_flight
        .as_ref()
        .and_then(|_| model_span(trace, key, alias, call, Instant::now()));
    let reply = waiter.wait_async().await;
    drop(in_flight);
    if let Read::Done(settled) = &reply {
        let failure = settled
            .reply
            .answer
            .as_ref()
            .err()
            .map(|fault| fault.failure_type.as_str());
        let logical = waiting
            .or_else(|| failure.and_then(|_| model_span(trace, key, alias, call, Instant::now())));
        if let Some(logical) = logical {
            let reason = settled
                .reply
                .answer
                .as_ref()
                .err()
                .and_then(|fault| fault.retry_reason)
                .and_then(quarry_retry::StopReason::code);
            logical.outcome(
                crate::services::effect::ReportedUsage::Missing,
                failure,
                reason,
            );
        }
    }
    reply
}

/// Synthetic internal failure when a waiter's own started call ends without a reply.
fn missing_reply(service: &str) -> Settled {
    let now = Instant::now();
    Settled::new(
        Reply::model_failure("internal", service, "ended without a reply", false),
        now,
        now,
    )
}

/// Pins `slot`, the call of `key`, for the scan, keeping the most permissive admission of its
/// readers (S-H-18); `read` is when the scan read it from tier 1, for a hit.
fn pin_call(
    pins: &mut ScanPins,
    calls: &Calls,
    key: CallKey,
    slot: Arc<Slot<Settled>>,
    admission: Admission,
    read: Option<Instant>,
    departure: Option<&Departure>,
) {
    let existing = pins.entries.get(&key);
    let admission = existing.map_or(admission, |pinned| pinned.admission.max(admission));
    let order = existing.map_or_else(|| pins.entries.len() as u64, |pinned| pinned.order);
    let (hold, application_reader) = if departure.is_some() {
        calls.hold_reading(key, slot, departure)
    } else {
        (calls.hold(key, slot), None)
    };
    pins.entries.insert(
        key,
        Pinned {
            hold,
            attached_at: Instant::now(),
            application_reader,
            admission,
            read,
            order,
        },
    );
    if let Some(replacements) = pins.replacements.get(&key) {
        replacements.published.notify_waiters();
    }
}

/// What one binding asks of a call when it joins it again.
struct Ask<'a> {
    key: CallKey,
    alias: &'a Alias,
    call: &'a Arc<Call>,
    rule: &'a Arc<str>,
    admission: Admission,
    sending: &'a Sending,
    shared: Option<&'a Departure>,
    deadline: Option<&'a StartDeadline>,
}

impl Ask<'_> {
    fn declined(&self) -> (Waiter<Settled>, bool) {
        let deadline = self.deadline.expect("a declined start has a deadline");
        let waiter = Slot::settled(Settled::deadline_veto(deadline))
            .attach()
            .expect("a settled slot attaches");
        (waiter, false)
    }
}

/// What a reader does with a settled reply: shared by the asynchronous waiter and the
/// synchronous inline lookup so both apply identical reuse, reissue and decoding rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SettledAction {
    Ready,
    DecodeCompletion,
    Rejoin,
    ReissueOwn,
    WaitForStop,
}

fn admission_of(alias: &Alias, call: &Call, keeps_results: bool) -> Admission {
    match alias.transport_for(call.op) {
        Transport::Provider(provider) if provider.scan_only() => Admission::ScanOnly,
        _ if keeps_results
            || matches!(
                call.op,
                "score"
                    | "input_tokens"
                    | crate::services::call::COUNT_BUILT_REQUEST
                    | crate::services::call::BYTE_BOUND_PROBE
            ) =>
        {
            Admission::Kept
        }
        Transport::Provider(_) => Admission::ScanOnly,
    }
}

impl Launch {
    pub(crate) fn is_cancelled(&self) -> bool {
        self.stop.is_cancelled()
            || self
                .application_owner
                .as_ref()
                .is_some_and(|owner| owner.cancel.is_cancelled())
    }

    pub(crate) fn trace_call_limit(&self, alias: &str) {
        if let Some(trace) = &self.trace {
            trace.limit(FailureType::ModelCallLimit, None, Some(alias), "dispatch");
        }
    }

    pub(crate) fn trace_match_budget(&self) {
        if let Some(trace) = &self.trace {
            trace.limit(FailureType::MatchBudget, None, None, "evaluation");
        }
    }

    fn trace_fault(&self, fault: &Fault, verdict: bool) {
        let Some(trace) = &self.trace else { return };
        let code = fault.failure_type;
        let reason = fault.reason;
        if reason.is_some()
            || matches!(
                code,
                FailureType::Cancelled
                    | FailureType::MatchBudget
                    | FailureType::RuleTimeout
                    | FailureType::SizeLimit
            )
        {
            trace.limit(code, reason, None, phase_name(verdict));
            if verdict {
                trace.fail_with_reason(code.as_str(), reason);
            }
        }
    }

    fn on_caller(&self) -> bool {
        on_caller(self.caller_thread)
    }

    fn caller_host_cpu(&self) -> Duration {
        if self.on_caller() {
            Duration::from_nanos(self.caller_host_cpu.load(Ordering::Relaxed))
        } else {
            Duration::ZERO
        }
    }

    fn round_clock(&self) -> (Duration, Duration) {
        (crate::foundation::clock::work_cpu(), self.caller_host_cpu())
    }

    fn round_cpu(&self, (began, host): (Duration, Duration)) -> Duration {
        crate::foundation::clock::work_cpu()
            .saturating_sub(began)
            .saturating_sub(self.caller_host_cpu().saturating_sub(host))
    }

    fn fits_caller(&self, reply: &Reply) -> bool {
        self.serial || !self.on_caller() || reply.classifier_heads.is_none()
    }

    /// Decides whether `settled` can be delivered directly to a binding of this scan, needs
    /// completion decoding, must rejoin or reissue, or waits for the driver's deadline stop.
    fn settled_action(&self, settled: &Settled, call: &Call, reissued: bool) -> SettledAction {
        if settled.reply.application_exit().is_some() {
            return SettledAction::Ready;
        }
        let is_own_starter = settled.starter == Some(self.scan);
        let probe_failed = settled.byte_bound_cooldown().is_some();
        // An attempt this scan's own deadline cut: the binding reads its deadline stop, which
        // the driver gives it at that deadline; one the verdicts' deadline cut is asked again
        // once under the explanation pass's (S-B-26). A probe timeout lets that pass count
        // normally.
        if is_own_starter
            && settled.scope() == ReplyScope::StarterDeadline
            && settled.reply.past_deadline
            && !probe_failed
        {
            return if reissued || !self.reissues_cut() {
                SettledAction::WaitForStop
            } else {
                SettledAction::Rejoin
            };
        }
        // A rate-limit ticket lost to the verdicts' deadline is likewise asked again once when
        // the explanation pass still has time (S-B-26); a ticket lost under the explanation
        // pass's own deadline stops at once (S-E-29).
        if is_own_starter
            && settled.scope() == ReplyScope::VerdictDeadline
            && !reissued
            && self.reissues_cut()
        {
            return SettledAction::Rejoin;
        }
        let from_other_scan = settled.starter.is_some_and(|other| other != self.scan);
        let foreign =
            from_other_scan && (settled.scope() != ReplyScope::Any || settled.reply.past_deadline);
        let failed = settled.reply.answer.is_err();
        // Even after a deadline rejoin, a foreign finder failure or scan-local result must be
        // replaced through this scan (S-H-22).
        let foreign_finder = from_other_scan
            && call.op == "spans"
            && settled.reply.finder_read().is_some()
            && (failed
                || settled
                    .reply
                    .finder_read()
                    .is_some_and(|read| read.scan_only));
        let reissue_failure = foreign && !reissued && failed && !probe_failed;
        if (foreign_finder || reissue_failure) && !settled.reply.refused() {
            return SettledAction::ReissueOwn;
        }
        if settled.reply.completion.is_some() {
            return SettledAction::DecodeCompletion;
        }
        SettledAction::Ready
    }

    /// A settled reply already pinned by this scan, without reading Tier 1 or joining a call.
    pub(super) fn pinned_reply(&self, key: CallKey) -> Option<(Settled, Option<FlightUsage>)> {
        let pins = lock(&self.pins);
        let slot = pins.entries.get(&key)?.hold.slot();
        let settled = slot.value()?;
        let usage = self
            .usage_groups
            .as_ref()
            .and_then(|_| slot.usage.get().cloned());
        Some((settled, usage))
    }

    /// A call this scan started or joined that had not answered by the binding deadline.
    pub(super) fn call_pending_at(&self, key: CallKey, deadline: Instant) -> bool {
        lock(&self.pins).entries.get(&key).is_some_and(|pin| {
            pin.attached_at <= deadline
                && pin.hold.slot().value().is_none_or(|reply| {
                    !reply.never_sent() && (reply.reply.past_deadline || reply.finished >= deadline)
                })
        })
    }

    /// Waits on the exact admitted flights the chunk projection found still running.
    async fn wait_for_pinned_scores(
        &self,
        keys: HashSet<CallKey>,
        handle: Option<&ScanHandle>,
        stop: &Cancel,
        check_interrupt: Option<&(dyn Fn() -> bool + Sync)>,
        deadline: Option<Instant>,
        scheduled: bool,
    ) {
        let cancel = if scheduled {
            handle.map(|handle| handle.cancel.clone())
        } else {
            Some(stop.clone())
        };
        let pins = Arc::clone(&self.pins);
        let application = self.application.clone();
        let runtime = self.runtime.clone();
        let wait = async move {
            let scores = async {
                let waiters: Vec<_> = {
                    let pins = lock(&pins);
                    keys.into_iter()
                        .filter_map(|key| pins.entries.get(&key)?.hold.slot().attach_held())
                        .collect()
                };
                let mut replies: FuturesUnordered<_> = waiters
                    .into_iter()
                    .map(|waiter| async move { waiter.wait_async().await })
                    .collect();
                while let Some(read) = replies.next().await {
                    if let Read::Done(settled) = read
                        && let Some(exit) = settled.reply.application_exit()
                        && deadline.is_none_or(|at| settled.finished < at)
                    {
                        exit.deliver(application.as_ref().expect("adapter scan binding"));
                        return;
                    }
                }
            };
            let cancelled = async {
                if let Some(cancel) = cancel {
                    cancel.cancelled().await;
                } else {
                    std::future::pending::<()>().await;
                }
            };
            let _ = first_on(&runtime, scores, cancelled, deadline).await;
        };
        if scheduled {
            wait.await;
        } else {
            // The synchronous driver waits without polling the effects runtime on its caller.
            self.wait_on_caller(wait, check_interrupt, stop);
        }
    }

    fn wait_on_caller(
        &self,
        wait: impl Future<Output = ()> + Send + 'static,
        check_interrupt: Option<&(dyn Fn() -> bool + Sync)>,
        stop: &Cancel,
    ) {
        let done = Arc::new(Done::default());
        let finished = Finished(Arc::clone(&done));
        self.runtime.spawn(async move {
            wait.await;
            drop(finished);
        });
        if let Some(check) = check_interrupt {
            done.wait_interruptible(check, stop);
        } else {
            done.wait();
        }
    }

    /// Synchronously resolves a call from an existing scan pin or a live Tier 1 entry whose
    /// [`Self::settled_action`] is [`SettledAction::Ready`], holding the scan's pins lock across
    /// acceptance so no concurrent binding can pin a competing flight for `key` between probe
    /// and pin commitment (S-B-26, S-H-17, S-H-18).
    pub(super) fn resolve_settled(
        &self,
        key: CallKey,
        call: &Call,
        alias: &Alias,
        keeps_results: bool,
        resolve: impl FnOnce(Settled, Option<FlightUsage>) -> Resolved,
    ) -> Option<Resolved> {
        let admission = admission_of(alias, call, keeps_results);
        let mut pins = lock(&self.pins);
        if let Some(pinned) = pins.entries.get_mut(&key) {
            let settled = pinned.hold.slot().value()?;
            if settled.reply.past_deadline
                || !self.fits_caller(&settled.reply)
                || self.settled_action(&settled, call, false) != SettledAction::Ready
            {
                return None;
            }
            let usage = self
                .usage_groups
                .as_ref()
                .and_then(|_| pinned.hold.slot().usage.get().cloned());
            let resolved = resolve(settled, usage);
            if matches!(resolved, Resolved::Wake | Resolved::Accepted) {
                pinned.upgrade_admission(admission);
            }
            return Some(resolved);
        }
        if pins.joining.contains_key(&key) || pins.replacements.contains_key(&key) {
            return None;
        }
        // Probe without renewing tier 1; readers renew live entries once consumed (S-H-10).
        let (retained, read) = self.cache.tier1().probe_call(&key)?;
        let settled = Settled::from(retained);
        if settled.reply.past_deadline
            || !self.fits_caller(&settled.reply)
            || self.settled_action(&settled, call, false) != SettledAction::Ready
        {
            return None;
        }
        let resolved = resolve(settled.clone(), None);
        if matches!(resolved, Resolved::Wake | Resolved::Accepted) {
            pin_call(
                &mut pins,
                &self.calls,
                key,
                Slot::settled(settled),
                admission,
                Some(read),
                None,
            );
        }
        Some(resolved)
    }

    /// Check this scan's bound and read a completion. Concurrent waiters may wait for the
    /// same decode on the CPU pool without blocking the effects runtime's timers or I/O.
    async fn read_completion(&self, settled: Settled, alias: &Arc<str>) -> Settled {
        let Some(completion) = &settled.reply.completion else {
            return settled;
        };
        let limit = self.completion_limit;
        let (reply, finished) = if completion.needs_read(limit) {
            let (sender, receiver) = tokio::sync::oneshot::channel();
            let (source, name, work) = (settled.clone(), Arc::clone(alias), Arc::clone(&self.work));
            let queued = self.trace.as_ref().and_then(|trace| trace.wait(Wait::Pool));
            self.pool.spawn(move || {
                drop(queued);
                let began = crate::foundation::clock::work_cpu();
                let read = catch_unwind(AssertUnwindSafe(|| {
                    source.reply.read_completion(&name, limit)
                }));
                let spent = u64::try_from(
                    crate::foundation::clock::work_cpu()
                        .saturating_sub(began)
                        .as_nanos(),
                )
                .unwrap_or(u64::MAX);
                work.fetch_add(spent, Ordering::Relaxed);
                let _ = sender.send(read.ok().flatten());
            });
            let Ok(Some(read)) = receiver.await else {
                return missing_reply(alias);
            };
            read
        } else {
            settled
                .reply
                .read_completion(alias, limit)
                .expect("an application completion")
        };
        if let Some(trace) = &self.trace
            && reply
                .answer
                .as_ref()
                .is_err_and(|fault| fault.reason == Some(FaultReason::MaxTotalSize))
        {
            trace.limit(
                FailureType::InvalidOutput,
                Some(FaultReason::MaxTotalSize),
                Some(alias),
                "completion",
            );
        }
        Settled::with_publication(
            CachedReply {
                starter: settled.starter,
                ..CachedReply::new(
                    reply,
                    settled.started,
                    finished.map_or(settled.finished, |time| time.max(settled.finished)),
                )
            },
            settled.scope(),
            None,
        )
        .with_details(Some(SettlementDetails::Projection(settled)))
    }

    #[expect(clippy::too_many_arguments, reason = "one scan launch context")]
    fn new(
        scan: u64,
        runtime: &tokio::runtime::Handle,
        pool: &'static rayon::ThreadPool,
        cache: Arc<crate::services::cache::Cache>,
        score_source_tokenizers: Option<Arc<BTreeMap<String, Arc<LocalTokenizer>>>>,
        shared_tier: Option<crate::services::shared::Tier>,
        pins: &Pins,
        options: &ScanOptions,
        deadlines: Deadlines,
        stop: Cancel,
        shared_bindings: bool,
        caller_thread: Option<ThreadId>,
        serial: bool,
        direct: Option<&DirectRequest>,
        trace: Option<Arc<ScanTrace>>,
    ) -> Launch {
        let calls = cache.calls();
        Launch {
            scan,
            trace,
            caller_thread,
            serial,
            caller_host_cpu: AtomicU64::new(0),
            usage_groups: options.usage_groups.clone(),
            usage_cutoff: options
                .usage_groups
                .as_ref()
                .map(|_| Arc::new(UsageCutoff::new(deadlines.binding_at()))),
            runtime: runtime.clone(),
            pool,
            work: Arc::default(),
            cache,
            cache_reads: OnceLock::new(),
            shared_tier,
            calls,
            pins: Arc::clone(pins),
            completion_limit: direct
                .and_then(|read| read.completion_limit)
                .unwrap_or(options.limits.inputs.max_total_size),
            deadlines,
            cleanup_deadline: options
                .cancel
                .as_ref()
                .and_then(|handle| handle.cleanup_deadline.clone()),
            shared_bindings,
            stop,
            guardrail_work: Mutex::new(
                score_source_tokenizers
                    .is_some()
                    .then(guardrail::Counts::new),
            ),
            score_source_tokenizers,
            #[cfg(feature = "fakes")]
            on_score_count: options.on_score_count.clone(),
            context: options.context.clone(),
            application: options.application.clone(),
            application_owner: options
                .application
                .as_ref()
                .filter(|application| application.caller_loop)
                .and_then(|_| options.cancel.clone()),
            state: Mutex::new(Launched::default()),
            #[cfg(test)]
            waiter_launches: AtomicU64::new(0),
        }
    }

    pub(super) fn record_usage_read(&self, rule: &str, flight: &FlightUsage) {
        if let Some(groups) = &self.usage_groups {
            groups.read(rule, flight);
        }
    }

    pub(crate) fn writes_application_tier(&self) -> bool {
        self.shared_tier
            .as_ref()
            .is_some_and(|tier| tier.application_callbacks())
    }

    pub(crate) fn has_shared_tier(&self) -> bool {
        self.shared_tier.is_some()
    }

    pub(crate) fn accept_application_reply(&self, key: CallKey) -> Result<(), Fault> {
        let Some(tier) = self
            .shared_tier
            .as_ref()
            .filter(|tier| tier.application_callbacks())
        else {
            return Ok(());
        };
        let settled = lock(&self.pins)
            .entries
            .get(&key)
            .and_then(|pin| pin.hold.slot().value());
        if let Some(settled) = settled {
            settled
                .publish_shared(self, &self.cache.tier1(), tier)
                .map_err(crate::services::shared::TierError::into_fault)?;
        }
        Ok(())
    }

    fn release_application_readers(&self) {
        if self.shared_bindings {
            for pin in lock(&self.pins).entries.values_mut() {
                drop(pin.application_reader.take());
            }
        }
    }

    /// Starts one scan-owned preflight, after previously admitted sends. Each binding
    /// waits separately and accepts its reply only through its own deadline.
    fn build(&self, binding: usize, build: Build) -> Option<(BuildIdentity, BuildReceiver)> {
        let mut launched = lock(&self.state);
        if launched.closed {
            return None;
        }
        let deadline = launched.phase_deadline.at_or(self.deadlines.binding_at());
        let classifier = build.call.op == "classify" && build.prepared.hosts("classify");
        let identity = if classifier {
            BuildIdentity::Classifier(build.key.1)
        } else {
            BuildIdentity::Alias(build.key.clone())
        };
        if let Some(previous) = launched.builds.get_mut(&identity) {
            let finished = previous
                .result
                .borrow()
                .as_ref()
                .map(|(_, finished)| *finished);
            let reusable = match finished {
                Some(finished) => previous.deadline.is_none_or(|at| finished < at),
                // A pending verdict build may time out before the explanation does. A
                // waiter must live no longer than the build it joins.
                None => {
                    previous.result.has_changed().is_ok()
                        && previous
                            .deadline
                            .is_none_or(|at| deadline.is_some_and(|new| new <= at))
                }
            };
            if reusable {
                previous.waiters.insert((binding, build.key));
                return Some((identity, previous.result.clone()));
            }
        }
        // Classifier preparation can overlap inside a dispatch window. The actual
        // provider requests still take their turns at admission.
        let turn = if classifier {
            Turn::default()
        } else {
            launched.turns.turn()
        };
        let (sender, receiver) = tokio::sync::watch::channel(None);
        launched.builds.insert(
            identity.clone(),
            PendingBuild {
                result: receiver.clone(),
                deadline,
                waiters: BTreeSet::from([(binding, build.key)]),
            },
        );
        let task = self.runtime.spawn(async move {
            let prepare = async move {
                turn.wait().await;
                let result = crate::providers::request::hosted(build.call, build.prepared)
                    .await
                    .map(Arc::new);
                drop(turn);
                result
            };
            let result = if let Some(deadline) = deadline {
                let Ok(result) = tokio::time::timeout_at(deadline.into(), prepare).await else {
                    return;
                };
                result
            } else {
                prepare.await
            };
            sender.send_replace(Some((result, Instant::now())));
        });
        launched.build_tasks.push(task.abort_handle());
        Some((identity, receiver))
    }

    fn build_waiters(
        &self,
        identity: &BuildIdentity,
        finished: Instant,
    ) -> BTreeSet<(usize, BuildKey)> {
        let mut launched = lock(&self.state);
        let Some(build) = launched.builds.get_mut(identity) else {
            return BTreeSet::new();
        };
        if build
            .result
            .borrow()
            .as_ref()
            .is_some_and(|(_, at)| *at == finished)
        {
            std::mem::take(&mut build.waiters)
        } else {
            BTreeSet::new()
        }
    }

    /// Starts `call` for its waiters. A bounded ready window request can submit on the
    /// single-thread driver before a pending attempt moves to the effects runtime.
    /// Its first attempt begins in the scan's next turn, so the transport starts calls in order even
    /// when a request takes time to build (S-H-30, S-E-30). A shared call's own
    /// operation timeout is `rule_timeout` from its start, never past the starter's inspection
    /// deadline (S-H-20). Work done on the CPU pool (S-H-39) also observes the starter's
    /// binding deadline (S-H-33). Caller-owned work ends with its loop (S-H-21). Records the
    /// binding that started the call before its waiter reads it. False, with the call
    /// abandoned, once the scan has ended (S-H-27).
    #[expect(
        clippy::too_many_lines,
        reason = "one launch owns reservation, admission, transport startup and cleanup"
    )]
    fn start(
        &self,
        starter: Starter<CallKey, Settled>,
        alias: &Alias,
        call: &Arc<Call>,
        rule: &Arc<str>,
        sending: &Sending,
        initial: bool,
    ) -> bool {
        let mut launched = lock(&self.state);
        if launched.closed {
            starter.abandon();
            return false;
        }
        let transport = alias.transport_for(call.op);
        let in_process = matches!(transport, Transport::Provider(p) if p.in_process());
        let driver_local = self.serial && initial;
        let local = driver_local && in_process;
        let usage = if matches!(
            call.op,
            "score"
                | "complete"
                | "classify"
                | "classify_with_head"
                | "classify_windows"
                | "classify_messages"
                | "spans"
                | "window_spans"
        ) {
            let slot = starter.slot();
            let usage = self
                .usage_groups
                .as_ref()
                .zip(self.usage_cutoff.as_ref())
                .and_then(|(groups, cutoff)| groups.flight(rule, &call.service, cutoff));
            if let Some(usage) = &usage {
                let _ = slot.usage.set(usage.clone());
                if self.deadlines.binding_at().is_some() {
                    launched.usage_flights.push(Arc::downgrade(slot));
                }
            }
            usage
        } else {
            None
        };
        let now = Instant::now();
        let operation = self
            .deadlines
            .operation(now, launched.phase_deadline, in_process);
        let shared = self.shared_call(alias, call);
        let deferred = match transport {
            Transport::Provider(provider) => provider.observes_admission(call),
        };
        let flight = Submission::new((!deferred).then_some(now), shared.is_some());
        let cancel = if local {
            Cancel::following(&self.stop)
        } else {
            Cancel::new()
        };
        let attempts =
            sending.attempts(&call.service, call.op, usage, &flight, self.context.clone());
        let signal = cancel.clone();
        starter.on_cancel(move || signal.cancel());
        let tracking = Tracking::new(
            alias,
            call,
            &cancel,
            &operation,
            shared.is_some(),
            self.application.as_ref(),
            rule,
        );
        // Work done in the process starts at once on the CPU pool: it keeps no place in the
        // scan's start order (S-H-30).
        let turn = if in_process {
            Turn::default()
        } else {
            launched.turns.turn()
        }
        .with_attempts(attempts.clone())
        .with_wait_trace(self.trace.clone());
        sending.sent(
            &call.service,
            Arc::clone(&flight),
            call.op == "spans" && matches!(&alias.transport, Transport::Provider(provider) if provider.reads_finder_text()),
            tracking.as_ref().map(|tracked| tracked.attempt.clone()),
            is_tokenizer_op(call.op).then(|| Arc::clone(starter.slot())),
        );
        let execution = Execution {
            alias: alias.clone(),
            call: Arc::clone(call),
            rule: Arc::clone(rule),
            operation,
            cleanup: self.deadlines.cleanup(),
            cancel: cancel.clone(),
            starter_scan: self.scan,
            caller_thread: self
                .caller_thread
                .or_else(|| driver_local.then(|| std::thread::current().id())),
            attempts,
            trace: self.trace.clone(),
            tracking,
            shared,
            flight,
        };
        let placement = if local {
            Placement::Local
        } else if in_process {
            Placement::Pool(self.pool, &self.work)
        } else {
            Placement::Provider
        };
        let tracked = execution
            .tracking
            .as_ref()
            .map(|tracked| (Arc::clone(starter.slot()), tracked.attempt.clone()));
        let direct_tracked = execution.shared.is_none() && tracked.is_some();
        let run = execution.start(starter, sending.clone(), turn, placement, now);
        if let Some((slot, attempt)) = tracked {
            slot.track_submission(&attempt);
            launched.submissions.push(attempt);
            if self.application_owner.is_some() {
                launched.caller_applications.push(Arc::downgrade(&slot));
            }
        }
        // This bounded application request already has its cut and needs no host builder.
        // The first poll can submit it on the driver. A pending reply keeps the same attempt.
        let ready_window = driver_local
            && direct_tracked
            && call.op == "classify_windows"
            && call.packed_window_rows().is_some_and(|rows| {
                rows.len() <= 8 && rows.map(|row| row.len()).sum::<usize>() <= 4096
            });
        if local || ready_window {
            drop(launched);
            let _entered = self.runtime.enter();
            let submission_cpu = ready_window.then(crate::foundation::clock::work_cpu);
            if let Some(pending) = Self::poll_attempt(run) {
                self.runtime.spawn(pending);
            }
            if let Some(submission_cpu) = submission_cpu {
                self.record_host_cpu(submission_cpu);
            }
        } else {
            self.runtime.spawn(run);
        }
        true
    }

    fn record_host_cpu(&self, began: Duration) {
        if self.on_caller() {
            let cpu = crate::foundation::clock::work_cpu().saturating_sub(began);
            let nanos = u64::try_from(cpu.as_nanos()).unwrap_or(u64::MAX);
            self.caller_host_cpu.fetch_add(nanos, Ordering::Relaxed);
        }
    }

    fn poll_attempt<F: Future<Output = ()>>(attempt: F) -> Option<Pin<Box<F>>> {
        let mut attempt = Box::pin(attempt);
        let first = attempt
            .as_mut()
            .poll(&mut TaskContext::from_waker(Waker::noop()));
        first.is_pending().then_some(attempt)
    }

    fn shared_call(&self, alias: &Alias, call: &Call) -> Option<SharedRequest> {
        let tier = self
            .shared_tier
            .as_ref()
            .filter(|_| shared_call(alias, call))
            .map(Arc::clone)?;
        let key = call.shared_key(alias);
        let rejected = self.cache.tier1().rejected_shared(key);
        Some(SharedRequest {
            tier,
            key,
            rejected,
            pool: self.pool,
            work: Arc::clone(&self.work),
        })
    }

    /// Calls and retries use the current evidence phase's cutoff (S-G-40, S-G-43).
    fn explore(&self, at: Option<Instant>) {
        lock(&self.state).phase_deadline = PhaseDeadline::Explore(at);
    }

    /// Whether a reply this scan's deadline cut came from the verdicts' deadline while the
    /// explanation pass still has time: its waiter asks again under the pass's deadline.
    fn reissues_cut(&self) -> bool {
        match lock(&self.state).phase_deadline {
            PhaseDeadline::Explore(at) => at.is_none_or(|at| Instant::now() < at),
            PhaseDeadline::Verdict => false,
        }
    }

    fn accepts_waiter(&self, explaining: bool) -> bool {
        let launched = lock(&self.state);
        !launched.closed && (explaining || launched.phase_deadline.is_verdict())
    }

    /// A follower can attach as soon as the earlier reader pins the replacement.
    async fn await_replacement(
        &self,
        key: CallKey,
        old: Option<&Arc<Slot<Settled>>>,
        admission: Admission,
        replacement: &ReplacementTurn,
        explaining: bool,
    ) -> Option<Waiter<Settled>> {
        while self.accepts_waiter(explaining) {
            let published = replacement.published.notified();
            if let Some(waiter) = lock(&self.pins).attach(key, old, admission) {
                return Some(waiter);
            }
            if let Ended::Done(()) = first(replacement.turn.wait(), published, None).await {
                return None;
            }
        }
        None
    }

    /// Joins `ask`'s key again: the call another reader of this scan has joined since, when it
    /// replaced `old`, the call in flight, or a new one started through this scan. The waiter,
    /// and whether this waiter started the call; `None` once the scan has ended.
    async fn rejoin(
        &self,
        ask: &Ask<'_>,
        old: Option<&Arc<Slot<Settled>>>,
        explaining: bool,
        replacement: Option<&ReplacementTurn>,
    ) -> Option<(Waiter<Settled>, bool)> {
        if let Some(replacement) = replacement
            && let Some(waiter) = self
                .await_replacement(ask.key, old, ask.admission, replacement, explaining)
                .await
        {
            return Some((waiter, false));
        }
        loop {
            if !self.accepts_waiter(explaining) {
                return None;
            }
            let joined = {
                let mut pins = lock(&self.pins);
                if let Some(waiter) = pins.attach(ask.key, old, ask.admission) {
                    return Some((waiter, false));
                }
                match lookup_or_join_call(&self.cache, &self.calls, &ask.key, ask.deadline) {
                    CallLookup::Declined => return Some(ask.declined()),
                    CallLookup::Cached(settled, read) => {
                        let slot = Slot::settled(settled);
                        let waiter = slot.attach().expect("a settled slot attaches");
                        pin_call(
                            &mut pins,
                            &self.calls,
                            ask.key,
                            slot,
                            ask.admission,
                            Some(read),
                            None,
                        );
                        return Some((waiter, false));
                    }
                    CallLookup::Flight(Joined::Busy(busy)) => Err(busy),
                    CallLookup::Flight(Joined::Wait(waiter)) => {
                        pin_call(
                            &mut pins,
                            &self.calls,
                            ask.key,
                            waiter.slot(),
                            ask.admission,
                            None,
                            ask.shared,
                        );
                        return Some((waiter, false));
                    }
                    CallLookup::Flight(Joined::Start(starter, waiter)) => {
                        pin_call(
                            &mut pins,
                            &self.calls,
                            ask.key,
                            waiter.slot(),
                            ask.admission,
                            None,
                            ask.shared,
                        );
                        Ok((starter, waiter))
                    }
                }
            };
            match joined {
                Err(busy) => busy.wait_async().await,
                Ok((starter, waiter)) => {
                    let sending =
                        self.start(starter, ask.alias, ask.call, ask.rule, ask.sending, false);
                    return sending.then_some((waiter, true));
                }
            }
        }
    }

    /// Reissues `ask`'s key for this scan after a failure tied to another scan (S-H-22):
    /// attaches to a replacement slot this scan already pinned, waits for any cancellation
    /// teardown on the key (S-H-24), or starts this scan's own call directly without joining
    /// another scan's replacement (avoiding sequential failure chains across concurrent
    /// scans). Returns `None` once the scan has ended.
    async fn reissue_own(
        &self,
        ask: &Ask<'_>,
        old: &Arc<Slot<Settled>>,
        explaining: bool,
        replacement: Option<&ReplacementTurn>,
    ) -> Option<(Waiter<Settled>, bool)> {
        if let Some(replacement) = replacement
            && let Some(waiter) = self
                .await_replacement(ask.key, Some(old), ask.admission, replacement, explaining)
                .await
        {
            return Some((waiter, false));
        }
        loop {
            if !self.accepts_waiter(explaining) {
                return None;
            }
            let joined = {
                let mut pins = lock(&self.pins);
                if let Some(waiter) = pins.attach(ask.key, Some(old), ask.admission) {
                    return Some((waiter, false));
                }
                let ttl = self.cache.bounds().ttl;
                let Some(joined) = self.calls.start_own(
                    &ask.key,
                    |settled| settled.reusable_at(Instant::now(), ttl),
                    || {
                        ask.deadline
                            .is_none_or(|deadline| deadline.permits(Instant::now()))
                    },
                ) else {
                    return Some(ask.declined());
                };
                match joined {
                    Joined::Busy(busy) => Err(busy),
                    Joined::Wait(waiter) => {
                        pin_call(
                            &mut pins,
                            &self.calls,
                            ask.key,
                            waiter.slot(),
                            ask.admission,
                            None,
                            ask.shared,
                        );
                        return Some((waiter, false));
                    }
                    Joined::Start(starter, waiter) => {
                        pin_call(
                            &mut pins,
                            &self.calls,
                            ask.key,
                            waiter.slot(),
                            ask.admission,
                            None,
                            ask.shared,
                        );
                        Ok((starter, waiter))
                    }
                }
            };
            match joined {
                Err(busy) => busy.wait_async().await,
                Ok((starter, waiter)) => {
                    let sending =
                        self.start(starter, ask.alias, ask.call, ask.rule, ask.sending, false);
                    return sending.then_some((waiter, true));
                }
            }
        }
    }

    /// Ends the scan's launch: no call starts through it from now on; gives tracked calls
    /// one bounded cleanup window (S-H-21, S-H-27).
    fn close(&self) -> HashSet<CallKey> {
        let (keys, cleanup) = self.close_work();
        if let Some(cleanup) = cleanup {
            let mut cleanup = Box::pin(cleanup);
            // Already-settled calls can finish cleanup without waking the runtime.
            let pending = {
                let _entered = self.runtime.enter();
                cleanup
                    .as_mut()
                    .poll(&mut TaskContext::from_waker(Waker::noop()))
                    .is_pending()
            };
            if pending {
                let done = Arc::new(Done::default());
                let finished = Finished(Arc::clone(&done));
                self.runtime.spawn(async move {
                    cleanup.await;
                    drop(finished);
                });
                done.wait();
            }
        }
        keys
    }

    async fn close_scheduled(&self) -> HashSet<CallKey> {
        let (keys, cleanup) = self.close_work();
        if let Some(cleanup) = cleanup {
            cleanup.await;
        }
        keys
    }

    fn close_work(&self) -> (HashSet<CallKey>, Option<impl Future<Output = ()> + use<>>) {
        let usage_deadline = self.usage_cutoff.as_deref().and_then(UsageCutoff::close);
        if let Some(reads) = self.cache_reads.get() {
            reads.close();
        }
        let (submissions, application_waits, caller_flights, usage_flights, phase) = {
            let mut launched = lock(&self.state);
            launched.closed = true;
            for build in launched.build_tasks.drain(..) {
                build.abort();
            }
            (
                std::mem::take(&mut launched.submissions),
                std::mem::take(&mut launched.application_waits),
                std::mem::take(&mut launched.caller_applications),
                std::mem::take(&mut launched.usage_flights),
                launched.phase_deadline.at_or(self.deadlines.binding_at()),
            )
        };
        let owner = self.application_owner.clone();
        let keys: HashSet<_> = application_waits.iter().map(|(key, _)| *key).collect();
        let guardrail_work = if self.score_source_tokenizers.is_some() {
            lock(&self.guardrail_work).take().unwrap_or_default()
        } else {
            guardrail::Counts::new()
        };
        let cleanup_by = cleanup_at(self.deadlines.cleanup(), phase);
        if let Some(deadline) = &self.cleanup_deadline {
            // A batch closes its loop after the last conversation's drain.
            let mut last = lock(deadline);
            *last = (*last).max(Some(cleanup_by.into_std()));
        }
        if submissions.is_empty()
            && application_waits.is_empty()
            && guardrail_work.is_empty()
            && usage_flights.is_empty()
        {
            return (keys, None);
        }
        for read in guardrail_work.values() {
            read.cancel();
        }
        let runtime = self.runtime.clone();
        for (_, waiter) in &application_waits {
            waiter.abort();
        }
        let slots: Vec<_> = {
            let mut pins = lock(&self.pins);
            keys.iter()
                .filter_map(|key| {
                    let pin = pins.entries.get_mut(key)?;
                    drop(pin.application_reader.take());
                    Some(Arc::clone(pin.hold.slot()))
                })
                .collect()
        };
        let usage_runtime = runtime.clone();
        let cleanup = async move {
            for (_, waiter) in application_waits {
                let _ = waiter.await;
            }
            for read in guardrail_work.into_values() {
                read.wait().await;
            }
            for attempt in submissions {
                attempt.wait_for_submission().await;
            }
            for slot in slots {
                slot.finish_teardown().await;
            }
            wait_for_owned_usage(usage_flights, usage_deadline, &usage_runtime).await;
        };
        (
            keys,
            Some(async move {
                let cleanup = drain_application_owner(cleanup, owner, caller_flights);
                let _ = timeout_on(&runtime, cleanup_by, cleanup).await;
            }),
        )
    }
}

/// A caller-owned loop cannot continue serving a shared flight once its owner cancels.
async fn drain_application_owner(
    cleanup: impl Future<Output = ()>,
    owner: Option<ScanHandle>,
    flights: Vec<Weak<Slot<Settled>>>,
) {
    if let Some(owner) = owner.filter(|_| !flights.is_empty()) {
        let mut cleanup = pin!(cleanup);
        if matches!(
            select(pin!(owner.cancel.cancelled()), cleanup.as_mut()).await,
            Either::Right(_)
        ) {
            return;
        }
        for slot in flights.iter().filter_map(Weak::upgrade) {
            slot.retire();
        }
        cleanup.await;
        for slot in flights.iter().filter_map(Weak::upgrade) {
            slot.finish_teardown().await;
        }
    } else {
        cleanup.await;
    }
}

async fn wait_for_owned_usage(
    flights: Vec<Weak<Slot<Settled>>>,
    deadline: Option<Instant>,
    runtime: &tokio::runtime::Handle,
) {
    if let Some(deadline) = deadline {
        let _ = timeout_on(runtime, deadline.into(), async {
            for flight in flights.iter().filter_map(Weak::upgrade) {
                flight.wait_for_settlement().await;
            }
        })
        .await;
    }
}

/// Runs a local host builder under the binding's stop, using the same blocking pool and
/// deadline race as a host builder that prepares a provider request.
pub(crate) fn binding_builder<T: Send + 'static>(
    watch: &crate::services::stop::StopView,
    check_interrupt: Option<&(dyn Fn() -> bool + Sync)>,
    build: impl FnOnce() -> Result<T, Fault> + Send + 'static,
) -> Result<T, Fault> {
    if let Some(stop) = watch.stopped() {
        return Err(stop);
    }
    let driver = BUILDER_WAIT.with(|slot| match slot.take() {
        Some(BuilderWait::Worker(inbox)) => {
            inbox.send(Message::BlockingBuilder);
            false
        }
        Some(BuilderWait::Driver) => {
            slot.set(Some(BuilderWait::Driver));
            true
        }
        None => false,
    });
    let runtime = crate::services::root::root()
        .runtime()
        .map_err(|reason| Fault::error(FailureType::Internal, reason))?;
    let worker_watch = watch.clone();
    let mut work = crate::extension::builders::blocking(runtime.handle(), move || {
        if let Some(stop) = worker_watch.stopped() {
            return Err(stop);
        }
        build()
    });
    let cancelled = watch.cancelled.clone();
    let deadline = watch.deadline();
    // Run the race on the effects runtime and signal completion through a condition variable,
    // matching `Launch::close`: `runtime.block_on` panics when evaluation runs on a thread
    // inside another Tokio runtime (S-H-27) and uses std's thread parker in a forked child on
    // macOS (S-H-35).
    let done = Arc::new(Done::default());
    let outcome = Arc::new(Mutex::new(None));
    let finished = Finished(Arc::clone(&done));
    let slot = Arc::clone(&outcome);
    runtime.spawn(async move {
        let cancelled = async {
            match &cancelled {
                Some(cancel) => cancel.cancelled().await,
                None => std::future::pending::<()>().await,
            }
        };
        let ended = first(&mut work, cancelled, deadline).await;
        if !matches!(ended, Ended::Done(_)) {
            work.abort();
        }
        *lock(&slot) = Some(ended);
        drop(finished);
    });
    if driver {
        tokio::task::block_in_place(|| done.wait());
    } else if let (Some(check), Some(stop)) = (check_interrupt, watch.cancelled.as_ref()) {
        done.wait_interruptible(check, stop);
    } else {
        done.wait();
    }
    let ended = lock(&outcome).take();
    if let Some(stop) = watch.stopped() {
        return Err(stop);
    }
    match ended {
        Some(Ended::Done(Ok(result))) => result,
        Some(Ended::Done(Err(_))) => Err(Fault::error(
            FailureType::Internal,
            "the thread that ran the host builder panicked",
        )),
        Some(Ended::Cancelled) => Err(Fault::stop(StopKind::Cancelled, "the scan was cancelled")),
        Some(Ended::Late) => Err(watch
            .deadline
            .as_ref()
            .expect("a timed builder has a deadline")
            .1
            .clone()),
        None => Err(Fault::error(
            FailureType::Internal,
            "the effects runtime stopped before the host builder finished",
        )),
    }
}

pub(super) fn wait_shared<T: Send + 'static>(
    watch: Option<&StopView>,
    task: impl Future<Output = T> + Send + 'static,
) -> Result<T, crate::services::shared::TierError> {
    use crate::services::shared::TierError;
    if let Some(stop) = watch.and_then(StopView::stopped) {
        return Err(TierError::Stopped(stop));
    }
    let runtime = crate::services::root::root()
        .runtime()
        .map_err(|_| TierError::Transport)?;
    let cancel = watch.and_then(|watch| watch.cancelled.clone());
    let deadline = watch.and_then(StopView::deadline);
    let done = Arc::new(Done::default());
    let outcome = Arc::new(Mutex::new(None));
    let finished = Finished(Arc::clone(&done));
    let slot = Arc::clone(&outcome);
    runtime.spawn(async move {
        let cancelled = async {
            if let Some(cancel) = cancel {
                cancel.cancelled().await;
            } else {
                std::future::pending::<()>().await;
            }
        };
        *lock(&slot) = Some(first(task, cancelled, deadline).await);
        drop(finished);
    });
    done.wait();
    if let Some(stop) = watch.and_then(StopView::stopped) {
        return Err(TierError::Stopped(stop));
    }
    match lock(&outcome).take() {
        Some(Ended::Done(result)) => Ok(result),
        Some(Ended::Cancelled | Ended::Late) => Err(TierError::Timeout),
        None => Err(TierError::Closed),
    }
}

/// Races work on a scan driver that may be polled directly by a host outside Tokio.
async fn first_on<T>(
    runtime: &tokio::runtime::Handle,
    work: impl Future<Output = T>,
    cancelled: impl Future<Output = ()>,
    deadline: Option<Instant>,
) -> Ended<T> {
    let race = first(work, cancelled, None);
    match deadline {
        Some(at) => timeout_on(runtime, at.into(), race)
            .await
            .unwrap_or(Ended::Late),
        None => race.await,
    }
}

/// The scan counts each physical request once per reading alias (S-G-49).
fn scan_usage(flights: BTreeMap<UsageKey, FlightReport>) -> BTreeMap<String, UsageRecord> {
    let mut usage = BTreeMap::<Arc<str>, UsageRecord>::new();
    for mut flight in flights.into_values() {
        if let Some((alias, speculative)) = flight.sender {
            flight.readers.remove(&alias);
            usage
                .entry(alias)
                .or_default()
                .sent(flight.tokens.clone(), speculative);
        }
        for alias in flight.readers {
            usage.entry(alias).or_default().hit(flight.tokens.clone());
        }
    }
    usage
        .into_iter()
        .map(|(alias, usage)| (alias.to_string(), usage))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::dispatch::AdmissionRecord;
    use super::*;
    use crate::services::effect::{Answering, Usage};

    #[test]
    fn lookup_or_join_call_rejects_expired_held_refusal_and_kept_reply() {
        use crate::foundation::fault::Refusal;
        use crate::services::cache::{Bounds, Cache, REFUSAL_LIFETIME};

        let settled = |value, finished| {
            Settled::new(Reply::value(value, Usage::default()), finished, finished)
        };
        let cache = Cache::new(Bounds {
            ttl: Duration::from_millis(50),
            ..Bounds::default()
        });
        let calls = cache.calls();
        // Hold an expired refusal in Flights (finished > REFUSAL_LIFETIME ago).
        let expired_refusal_key = CallKey([20; 37]);
        let old_refusal = settled(
            Refusal::value("refusal_field"),
            Instant::now()
                .checked_sub(REFUSAL_LIFETIME + Duration::from_secs(1))
                .expect("clock past refusal lifetime"),
        );
        let slot_r = crate::services::flight::Slot::settled(old_refusal);
        let _hold_r = calls.hold(expired_refusal_key, slot_r);
        assert!(
            matches!(
                lookup_or_join_call(&cache, &calls, &expired_refusal_key, None),
                CallLookup::Flight(Joined::Start(_, _))
            ),
            "expired held refusal must not be offered to another scan"
        );

        // Hold an expired kept reply in Flights (finished > ttl ago).
        let expired_kept_key = CallKey([21; 37]);
        let old_kept = settled(
            Value::Float(0.7),
            Instant::now()
                .checked_sub(Duration::from_millis(100))
                .expect("clock past 100 ms"),
        );
        let slot_k = crate::services::flight::Slot::settled(old_kept);
        let _hold_k = calls.hold(expired_kept_key, slot_k);
        assert!(
            matches!(
                lookup_or_join_call(&cache, &calls, &expired_kept_key, None),
                CallLookup::Flight(Joined::Start(_, _))
            ),
            "expired held kept reply must not be offered to another scan"
        );
    }

    #[test]
    fn a_panicking_round_fails_its_binding_with_internal() {
        let (result, waits) = guarded("R", || panic!("a defect in the evaluator"));
        let Some(Err(fault)) = result else {
            panic!("the binding has its outcome");
        };
        assert_eq!(fault.failure_type, FailureType::Internal);
        assert_eq!(
            &*fault.message,
            "Rule 'R' failed inside the engine: a defect in the evaluator"
        );
        assert!(waits.is_empty());
    }

    #[test]
    fn a_panic_outside_a_round_fails_every_selected_rule_with_internal() {
        use crate::load::Environment;
        use crate::load::Source;
        use crate::load::Version;
        use crate::load::load;
        let sources = [Source {
            name: "inline:0".to_owned(),
            text: "rule \"A\"\ncondition:\n    user_said(\"a\")\n\n\
                   rule \"B\"\ncondition:\n    user_said(\"b\")\n"
                .to_owned(),
        }];
        let environment = Environment::empty(Version::parse("2.0.0a1").expect("a version"));
        let policy = load(&sources, &environment).expect("the rules load");
        let loaded = super::super::api::prepare(
            Arc::new(CompiledProgram::new(policy, BTreeMap::new())),
            Services::default().into(),
        );
        let defect = || -> Result<ScanReport, ScanError> { panic!("a defect in the record") };
        let report = contained(
            &loaded,
            &ScanOptions::default(),
            &Started::default(),
            defect,
        )
        .expect("a result");
        let failures: Vec<(&str, &Verdict)> = report
            .rules
            .iter()
            .map(|rule| (rule.name.as_str(), &rule.verdict))
            .collect();
        let failed = |rule: &str| Verdict::Failed {
            failure_type: Arc::from("internal"),
            message: Arc::from(format!(
                "Rule '{rule}' failed inside the engine: a defect in the record"
            )),
            reason: None,
            stop: false,
        };
        assert_eq!(failures, [("A", &failed("A")), ("B", &failed("B"))]);
        // A scan whose selection selects nothing has no rule to fail.
        let nothing = ScanOptions {
            rules: Some(Vec::new()),
            ..ScanOptions::default()
        };
        let report = contained(&loaded, &nothing, &Started::default(), defect).expect("a result");
        assert!(report.rules.is_empty());
        assert_eq!(
            report.error,
            Some(super::super::report::ScanFailure {
                code: "internal",
                message: "The scan failed inside the engine: a defect in the record".to_owned(),
            })
        );
    }

    fn count_payload_words(payload: &crate::services::call::Payload) -> usize {
        use crate::services::call::Payload;
        match payload {
            Payload::Text(text) => text.split_whitespace().count(),
            Payload::Message { content, .. } => content.split_whitespace().count(),
            Payload::List(items) => items.iter().map(count_payload_words).sum(),
            Payload::Json(json) | Payload::Written(json) => count_json_words(json),
            _ => 0,
        }
    }

    fn count_json_words(value: &crate::services::json::Json) -> usize {
        use crate::services::json::Json;
        match value {
            Json::String(text) => text.text.split_whitespace().count(),
            Json::Array(items) => items.iter().map(count_json_words).sum(),
            Json::Object(pairs) => pairs.iter().map(|(_, v)| count_json_words(v)).sum(),
            _ => 0,
        }
    }

    fn count_call_words(call: &Call) -> usize {
        let input_words = count_payload_words(&call.input);
        let part_words: usize = call
            .built
            .multipart()
            .iter()
            .flat_map(|(_, content)| content.parts.iter())
            .map(count_json_words)
            .sum();
        input_words + part_words
    }

    struct FakeRemote {
        tok_calls: std::sync::atomic::AtomicUsize,
        score_calls: std::sync::atomic::AtomicUsize,
    }

    impl crate::services::effect::Provider for FakeRemote {
        fn sends_message_parts(&self, op: &str) -> bool {
            matches!(op, "input_tokens" | "score")
        }

        fn call(&self, call: &Call) -> Answering {
            let reply = match call.op {
                "input_tokens" => {
                    self.tok_calls.fetch_add(1, Ordering::Relaxed);
                    let words = count_call_words(call).max(1);
                    let count = i64::try_from(words).expect("word count fits i64");
                    Reply::value(
                        Value::Int(crate::foundation::numbers::Int::Small(count)),
                        Usage::default(),
                    )
                }
                "score" => {
                    self.score_calls.fetch_add(1, Ordering::Relaxed);
                    Reply::value(Value::Float(0.1), Usage::default())
                }
                other => panic!("unexpected op {other}"),
            };
            Box::pin(async move { reply })
        }
    }

    fn assert_first_split_group() {
        let records = FIRST_ADMISSIONS.take();
        let sites: HashSet<_> = records.iter().filter_map(AdmissionRecord::site).collect();
        assert_eq!(sites.len(), 2);
        assert!(records.iter().any(AdmissionRecord::is_tokenizer));
        assert!(!records.iter().any(AdmissionRecord::lacks_tokenizer_site));
        let admitted: Vec<bool> = records
            .iter()
            .filter(|record| record.admitted())
            .map(AdmissionRecord::mandatory)
            .collect();
        // All eight peers share the split's place even though the window is five.
        assert_eq!(
            admitted,
            [true, false, false, false, false, false, false, false]
        );
        assert!(
            records
                .iter()
                .all(|record| record.held_at_window().is_none())
        );
    }

    #[test]
    fn warm_remote_split_finishes_in_one_verdict_round_without_waiters() {
        use crate::config::Configuration;
        use crate::config::yaml::read_bytes;
        use crate::load::{Source, Version};
        use crate::program::{Profile, Program};
        use crate::services::json::Json;
        use std::sync::atomic::AtomicUsize;

        let yaml = "config_version: 3
limits:
  max_model_calls: 16
models:
  judge:
    model: judge-model
    tokens:
      adapter: vllm
      model: judge-tokenizer
      endpoint: http://127.0.0.1:1/tokenize
      output:
        count: count
    score:
      input:
        boundary_seed: 7
      output:
        answer_tokens:
          positive: [yes]
          negative: [no]
";
        let document = read_bytes(yaml.as_bytes())
            .expect("config parses")
            .expect("config mapping");
        let config = Configuration::from_mapping(&document, std::path::Path::new("."), false)
            .expect("config loads");
        let provider = Arc::new(FakeRemote {
            tok_calls: AtomicUsize::new(0),
            score_calls: AtomicUsize::new(0),
        });
        let provider_ref = Arc::clone(&provider);
        let program = Program::load(
            &config,
            &[Source {
                name: "inline:0".to_owned(),
                text: "rule \"R\"\ncondition:\n    any chunk in model(\"judge\").split(messages, 80) where model(\"judge\").score(chunk, \"fiction\") > 0.995\n".to_owned(),
            }],
            Version::parse("2.0.0a1").expect("version"),
            Profile::Any,
            &move |_, _| Some(Transport::Provider(Arc::clone(&provider_ref) as _)),
        )
        .expect("program loads");

        let messages: Vec<serde_json::Value> = (0..32)
            .map(|i| {
                let role = if i % 2 == 0 { "user" } else { "assistant" };
                let content = (0..12)
                    .map(|j| format!("tok_{i}_{j}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                serde_json::json!({"role": role, "content": content})
            })
            .collect();
        let raw = serde_json::json!({"messages": messages}).to_string();
        let input = Json::parse(&raw, false).expect("valid json");

        let opts = ScanOptions {
            limits: program.limits.clone(),
            ..ScanOptions::default()
        };
        let cold = program.scan(&input, &opts).expect("cold scan succeeds");
        let (cold_rounds, cold_waits) = LAST_SCAN_COUNTS.get();
        let _ = FIRST_ADMISSIONS.take();
        assert!(matches!(cold.rules[0].verdict, Verdict::NoMatch));
        let cold_tok = provider.tok_calls.load(Ordering::Relaxed);
        let cold_scores = provider.score_calls.load(Ordering::Relaxed);
        assert!(cold_scores > 1 && cold_scores <= 16);
        assert!(
            cold_tok > 16,
            "tokenizer calls ({cold_tok}) exceeded max_model_calls"
        );
        assert!(cold_rounds > 1 && cold_waits > 0);
        assert_eq!(
            cold.models_called,
            vec!["judge-model".to_owned(), "judge-tokenizer".to_owned()]
        );

        provider.tok_calls.store(0, Ordering::Relaxed);
        provider.score_calls.store(0, Ordering::Relaxed);
        let warm = program.scan(&input, &opts).expect("warm scan succeeds");
        let (warm_rounds, warm_waits) = LAST_SCAN_COUNTS.get();
        assert_first_split_group();
        assert!(matches!(warm.rules[0].verdict, Verdict::NoMatch));
        assert_eq!(provider.tok_calls.load(Ordering::Relaxed), 0);
        assert_eq!(provider.score_calls.load(Ordering::Relaxed), 0);
        assert_eq!(warm.model_usage["judge"].calls, 0);
        assert_eq!(
            warm.model_usage["judge"].quarry_cache_hits,
            (cold_tok + cold_scores) as u64
        );
        assert_eq!(
            warm.models_called,
            vec!["judge-model".to_owned(), "judge-tokenizer".to_owned()]
        );
        // Split resolves its tokenizers and all eligible chunk scores in one wave.
        // The next round reads those scores, with no background waiter launches.
        assert!(cold_rounds > warm_rounds);
        assert_eq!(warm_rounds, 2);
        assert_eq!(warm_waits, 0);
    }

    struct ConfigurableProvider {
        calls: std::sync::atomic::AtomicUsize,
        scan_only: bool,
        delay: Duration,
    }

    impl crate::services::effect::Provider for ConfigurableProvider {
        fn scan_only(&self) -> bool {
            self.scan_only
        }

        fn call(&self, _call: &Call) -> Answering {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let delay = self.delay;
            Box::pin(async move {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                Reply::value(Value::Float(0.2), Usage::default())
            })
        }
    }

    #[test]
    fn kept_reader_upgrades_scan_only_pin_and_admits_to_tier1() {
        use crate::config::Configuration;
        use crate::config::yaml::read_bytes;
        use crate::load::Source;
        use crate::load::Version;
        use crate::program::Profile;
        use crate::program::Program;
        use crate::services::json::Json;
        use std::sync::atomic::AtomicUsize;

        let yaml = "config_version: 3
models:
  ephemeral:
    model: shared-clf
    classify:
      output:
        class_index: 0
  kept:
    model: shared-clf
    classify:
      output:
        class_index: 0
";
        let document = read_bytes(yaml.as_bytes())
            .expect("config parses")
            .expect("config mapping");
        let config = Configuration::from_mapping(&document, std::path::Path::new("."), false)
            .expect("config loads");
        let ephemeral = Arc::new(ConfigurableProvider {
            calls: AtomicUsize::new(0),
            scan_only: true,
            delay: Duration::ZERO,
        });
        let kept = Arc::new(ConfigurableProvider {
            calls: AtomicUsize::new(0),
            scan_only: false,
            delay: Duration::ZERO,
        });
        let (ephemeral_ref, kept_ref) = (Arc::clone(&ephemeral), Arc::clone(&kept));
        let program = Program::load(
            &config,
            &[Source {
                name: "inline:0".to_owned(),
                text: "rule \"A\"\ncondition:\n    model(\"ephemeral\").classify(messages) > 0.5\n\nrule \"B\"\ncondition:\n    model(\"kept\").classify(messages) > 0.5\n".to_owned(),
            }],
            Version::parse("2.0.0a1").expect("version"),
            Profile::Any,
            &move |alias, _| match alias {
                "ephemeral" => Some(Transport::Provider(Arc::clone(&ephemeral_ref) as _)),
                "kept" => Some(Transport::Provider(Arc::clone(&kept_ref) as _)),
                _ => None,
            },
        )
        .expect("program loads");
        let input = Json::parse(r#"{"messages":[{"role":"user","content":"hello"}]}"#, false)
            .expect("valid json");
        let opts = ScanOptions {
            limits: program.limits.clone(),
            keeps_results: true,
            ..ScanOptions::default()
        };

        // First scan: rule A pins the call as ScanOnly; rule B joins the pin as Kept and
        // upgrades it so end-of-scan admission stores it in Tier 1.
        let first = program.scan(&input, &opts).expect("first scan succeeds");
        assert!(matches!(first.rules[0].verdict, Verdict::NoMatch));
        assert!(matches!(first.rules[1].verdict, Verdict::NoMatch));
        assert_eq!(
            ephemeral.calls.load(Ordering::Relaxed) + kept.calls.load(Ordering::Relaxed),
            1
        );

        // Second scan of rule B alone must hit Tier 1 without issuing a second provider call.
        ephemeral.calls.store(0, Ordering::Relaxed);
        kept.calls.store(0, Ordering::Relaxed);
        let second = program
            .scan(
                &input,
                &ScanOptions {
                    rules: Some(vec![1]),
                    ..opts
                },
            )
            .expect("second scan succeeds");
        assert!(matches!(second.rules[0].verdict, Verdict::NoMatch));
        assert_eq!(ephemeral.calls.load(Ordering::Relaxed), 0);
        assert_eq!(kept.calls.load(Ordering::Relaxed), 0);
        assert_eq!(second.model_usage["kept"].quarry_cache_hits, 1);
    }

    #[test]
    fn end_admits_in_canonical_binding_order_under_tight_tier1_bound() {
        use crate::config::Configuration;
        use crate::config::yaml::read_bytes;
        use crate::load::Source;
        use crate::load::Version;
        use crate::program::Profile;
        use crate::program::Program;
        use crate::services::json::Json;
        use std::sync::atomic::AtomicUsize;

        let yaml = "config_version: 3
models:
  slow_a:
    model: model-a
    classify:
      output:
        class_index: 0
  fast_b:
    model: model-b
    classify:
      output:
        class_index: 0
";
        let document = read_bytes(yaml.as_bytes())
            .expect("config parses")
            .expect("config mapping");
        let config = Configuration::from_mapping(&document, std::path::Path::new("."), false)
            .expect("config loads");
        let slow_a = Arc::new(ConfigurableProvider {
            calls: AtomicUsize::new(0),
            scan_only: false,
            delay: Duration::from_millis(40),
        });
        let fast_b = Arc::new(ConfigurableProvider {
            calls: AtomicUsize::new(0),
            scan_only: false,
            delay: Duration::ZERO,
        });
        let (a_ref, b_ref) = (Arc::clone(&slow_a), Arc::clone(&fast_b));
        let mut program = Program::load(
            &config,
            &[Source {
                name: "inline:0".to_owned(),
                text: "rule \"A\"\ncondition:\n    model(\"slow_a\").classify(messages) > 0.5\n\nrule \"B\"\ncondition:\n    model(\"fast_b\").classify(messages) > 0.5\n".to_owned(),
            }],
            Version::parse("2.0.0a1").expect("version"),
            Profile::Any,
            &move |alias, _| match alias {
                "slow_a" => Some(Transport::Provider(Arc::clone(&a_ref) as _)),
                "fast_b" => Some(Transport::Provider(Arc::clone(&b_ref) as _)),
                _ => None,
            },
        )
        .expect("program loads");
        // Capacity 1: canonical binding order admits A then B, evicting A and keeping B,
        // even though B completed 40ms before A.
        program.set_result_cache(
            crate::services::cache::Cache::new(crate::services::cache::Bounds {
                max_entries: 1,
                max_bytes: 1 << 20,
                ttl: Duration::from_secs(600),
            })
            .into(),
        );
        let input = Json::parse(r#"{"messages":[{"role":"user","content":"hello"}]}"#, false)
            .expect("valid json");
        let opts = ScanOptions {
            limits: program.limits.clone(),
            keeps_results: true,
            ..ScanOptions::default()
        };

        let first = program.scan(&input, &opts).expect("first scan succeeds");
        assert!(matches!(first.rules[0].verdict, Verdict::NoMatch));
        assert!(matches!(first.rules[1].verdict, Verdict::NoMatch));

        slow_a.calls.store(0, Ordering::Relaxed);
        fast_b.calls.store(0, Ordering::Relaxed);
        let second = program
            .scan(
                &input,
                &ScanOptions {
                    rules: Some(vec![1]),
                    ..opts
                },
            )
            .expect("second scan succeeds");
        assert!(matches!(second.rules[0].verdict, Verdict::NoMatch));
        assert_eq!(fast_b.calls.load(Ordering::Relaxed), 0);
        assert_eq!(second.model_usage["fast_b"].quarry_cache_hits, 1);
    }

    #[test]
    fn scan_only_read_renews_kept_entry_without_inserting_new_entry() {
        use crate::config::Configuration;
        use crate::config::yaml::read_bytes;
        use crate::load::Source;
        use crate::load::Version;
        use crate::program::Profile;
        use crate::program::Program;
        use crate::services::json::Json;
        use std::sync::atomic::AtomicUsize;

        let yaml = "config_version: 3\nmodels:\n  kept:\n    model: shared-ttl-model\n    classify:\n      output:\n        class_index: 0\n  ephemeral:\n    model: shared-ttl-model\n    classify:\n      output:\n        class_index: 0\n";
        let doc = read_bytes(yaml.as_bytes())
            .expect("parses")
            .expect("mapping");
        let config =
            Configuration::from_mapping(&doc, std::path::Path::new("."), false).expect("loads");
        let kept = Arc::new(ConfigurableProvider {
            calls: AtomicUsize::new(0),
            scan_only: false,
            delay: Duration::ZERO,
        });
        let ephemeral = Arc::new(ConfigurableProvider {
            calls: AtomicUsize::new(0),
            scan_only: true,
            delay: Duration::ZERO,
        });
        let (kept_ref, ephemeral_ref) = (Arc::clone(&kept), Arc::clone(&ephemeral));
        let mut program = Program::load(
            &config,
            &[Source {
                name: "inline:0".to_owned(),
                text: "rule \"Warm0\"\ncondition:\n    model(\"kept\").classify(user_messages[0]) < 0.5\n\nrule \"EphemeralBoth\"\ncondition:\n    model(\"ephemeral\").classify(user_messages[0]) < 0.5 and model(\"ephemeral\").classify(user_messages[1]) < 0.5\n\nrule \"KeptBoth\"\ncondition:\n    model(\"kept\").classify(user_messages[0]) < 0.5 and model(\"kept\").classify(user_messages[1]) < 0.5\n".to_owned(),
            }],
            Version::parse("2.0.0a1").expect("version"),
            Profile::Any,
            &move |alias, _| match alias {
                "kept" => Some(Transport::Provider(Arc::clone(&kept_ref) as _)),
                "ephemeral" => Some(Transport::Provider(Arc::clone(&ephemeral_ref) as _)),
                _ => None,
            },
        )
        .expect("program loads");
        program.set_result_cache(
            crate::services::cache::Cache::new(crate::services::cache::Bounds {
                max_entries: 16,
                max_bytes: 1 << 20,
                ttl: Duration::from_millis(120),
            })
            .into(),
        );
        let input = Json::parse(
            r#"{"messages":[{"role":"user","content":"first"},{"role":"user","content":"second"}]}"#,
            false,
        )
        .expect("valid json");
        let run = |rule: usize| {
            program
                .scan(
                    &input,
                    &ScanOptions {
                        limits: program.limits.clone(),
                        keeps_results: true,
                        rules: Some(vec![rule]),
                        ..ScanOptions::default()
                    },
                )
                .expect("scan succeeds")
        };

        // Scan 1 populates Tier 1 with msg[0] as Kept (expires at ~120ms).
        assert!(matches!(run(0).rules[0].verdict, Verdict::Match));
        assert_eq!(kept.calls.load(Ordering::Relaxed), 1);

        // At ~70ms, the ScanOnly alias hits msg[0] (renewing its existing kept TTL) and misses
        // msg[1] (which must NOT be inserted into Tier 1).
        std::thread::sleep(Duration::from_millis(70));
        let second = run(1);
        assert!(matches!(second.rules[0].verdict, Verdict::Match));
        assert_eq!(ephemeral.calls.load(Ordering::Relaxed), 1);
        assert_eq!(second.model_usage["ephemeral"].quarry_cache_hits, 1);

        // At ~140ms (past original 120ms TTL, within renewed 70+120=190ms), msg[0] must hit
        // Tier 1 while msg[1] (never inserted by ScanOnly) must miss.
        std::thread::sleep(Duration::from_millis(70));
        kept.calls.store(0, Ordering::Relaxed);
        let third = run(2);
        assert!(matches!(third.rules[0].verdict, Verdict::Match));
        assert_eq!(kept.calls.load(Ordering::Relaxed), 1);
        assert_eq!(third.model_usage["kept"].quarry_cache_hits, 1);
    }

    #[test]
    fn capped_ask_does_not_renew_tier1_ttl_without_reading() {
        use crate::config::Configuration;
        use crate::config::yaml::read_bytes;
        use crate::load::Source;
        use crate::load::Version;
        use crate::program::Profile;
        use crate::program::Program;
        use crate::services::json::Json;
        use std::sync::atomic::AtomicUsize;

        let yaml = "config_version: 3\nmodels:\n  kept:\n    model: shared-cap-ttl-model\n    classify:\n      output:\n        class_index: 0\n";
        let doc = read_bytes(yaml.as_bytes())
            .expect("parses")
            .expect("mapping");
        let config =
            Configuration::from_mapping(&doc, std::path::Path::new("."), false).expect("loads");
        let kept = Arc::new(ConfigurableProvider {
            calls: AtomicUsize::new(0),
            scan_only: false,
            delay: Duration::ZERO,
        });
        let kept_ref = Arc::clone(&kept);
        let mut program = Program::load(
            &config,
            &[Source {
                name: "inline:0".to_owned(),
                text: "rule \"Warm1\"\ncondition:\n    model(\"kept\").classify(user_messages[1]) < 0.5\n\nrule \"Both\"\ncondition:\n    model(\"kept\").classify(user_messages[0]) < 0.5 and model(\"kept\").classify(user_messages[1]) < 0.5\n".to_owned(),
            }],
            Version::parse("2.0.0a1").expect("version"),
            Profile::Any,
            &move |alias, _| {
                (alias == "kept").then(|| Transport::Provider(Arc::clone(&kept_ref) as _))
            },
        )
        .expect("program loads");
        program.set_result_cache(
            crate::services::cache::Cache::new(crate::services::cache::Bounds {
                max_entries: 16,
                max_bytes: 1 << 20,
                ttl: Duration::from_millis(120),
            })
            .into(),
        );
        let input = Json::parse(
            r#"{"messages":[{"role":"user","content":"cold"},{"role":"user","content":"warm"}]}"#,
            false,
        )
        .expect("valid json");
        let run = |rule: usize, max_calls: usize| {
            let mut limits = program.limits.clone();
            limits.max_model_calls = Some(max_calls);
            program
                .scan(
                    &input,
                    &ScanOptions {
                        limits,
                        keeps_results: true,
                        rules: Some(vec![rule]),
                        ..ScanOptions::default()
                    },
                )
                .expect("scan succeeds")
        };

        // Scan 1 warms msg[1] into Tier 1 (expires at ~120ms).
        assert!(matches!(run(0, 10).rules[0].verdict, Verdict::Match));
        assert_eq!(kept.calls.load(Ordering::Relaxed), 1);

        // At ~70ms, rule Both uses its 1 allowed call on cold msg[0] and then asks msg[1],
        // hitting settled_unsent's Tier 1 probe before stopping at max_model_calls=1.
        std::thread::sleep(Duration::from_millis(70));
        let capped = run(1, 1);
        assert!(matches!(
            capped.rules[0].verdict,
            Verdict::Failed { ref failure_type, .. } if failure_type.as_ref() == "model_call_limit"
        ));

        // At ~140ms (past original 120ms TTL), msg[1] must have expired because Scan 2 never
        // consumed it.
        std::thread::sleep(Duration::from_millis(70));
        kept.calls.store(0, Ordering::Relaxed);
        assert!(matches!(run(0, 10).rules[0].verdict, Verdict::Match));
        assert_eq!(
            kept.calls.load(Ordering::Relaxed),
            1,
            "an ask stopped by max_model_calls must not renew Tier 1 TTL"
        );
    }
}
