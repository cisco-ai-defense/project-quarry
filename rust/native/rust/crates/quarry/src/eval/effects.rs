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

//! Effects (S-F-31): evaluation suspends at an effect node and asks the binding's [`Effects`]
//! for the effect's typed outcome. The answer is ready, or pending: the call was admitted
//! (or waits for admission) and the evaluation is run again when it resolves, so a binding's
//! evaluation is a sequence of rounds. The scan engine's
//! dispatcher (`crate::engine`) is the production side: it admits calls through the dispatch
//! window, counts them toward `max_model_calls` and shares them through the result cache.
//! [`Fake`] answers every request at once, which is sequential evaluation.

use crate::foundation::failure_type::FailureType;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::PoisonError;

use crate::foundation::fault::Fault;
use crate::foundation::ir::NodeId;
use crate::foundation::scheduling::Wait;
use crate::services::call::Call;
use crate::services::call::CallKey;
use crate::services::conversation::Input;
use crate::services::value::Value;
use crate::services::value::WindowCut;

/// What an effect node asks for.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Effect {
    /// A model operation of an alias, by the catalog id of the operation.
    Model {
        /// The alias.
        alias: String,
        /// The catalog id, such as `compiler_form:model.classify`.
        operation: &'static str,
    },
}

/// The current member of a fold occurrence. The evaluator advances the member in walk
/// order. The same fold occurrence keeps its scope number across walks.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ScopeCursor {
    pub(crate) scope: u32,
    pub(crate) member: u32,
    /// Peers of a single split share the place of their enclosing member.
    pub(crate) split: bool,
}

/// What the dispatcher needs from the next speculative member of an incremental fold.
#[doc(hidden)]
pub enum SpeculativeMember {
    Blocked,
    Walk(Option<usize>),
    Retained(u32),
}

/// The dispatcher's retained admission state for an incremental fold.
#[doc(hidden)]
pub trait FoldAdmissions: Sync {
    /// Reuses a range of projected members, or checkpoints a fresh speculative walk.
    fn speculative_member(&self, scopes: &[ScopeCursor]) -> SpeculativeMember;

    /// Retains a member if its walk only offered projected classifier reads.
    fn retain_member(&self, scopes: &[ScopeCursor], checkpoint: usize);

    /// Drops retained speculation when the fold's inputs change.
    fn reset_speculation(&self, scope: u32);

    /// Whether the canonical walk can retire a settled fold member.
    fn at_settled_prefix(&self) -> bool;
}

/// A binding-local reservation a memo can replay in another fold occurrence.
#[doc(hidden)]
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub struct PendingAdmission {
    pub(crate) slot: u32,
    pub(crate) width: usize,
}

/// Evaluator provenance and fold cursors at a scheduled read.
#[doc(hidden)]
#[derive(Default)]
pub struct ReadSite<'a> {
    pub(crate) node: Option<NodeId>,
    pub(crate) scopes: &'a [ScopeCursor],
    /// Whether the read may admit an unresolved request.
    pub admit: bool,
    pub(crate) strict_predecessor: Option<Wait>,
    pub(crate) committed: Option<&'a mut Option<u32>>,
    pub(crate) pending: Option<&'a mut Option<PendingAdmission>>,
    pub(crate) retain: bool,
    pub(crate) waits_for_finder: bool,
    pub(crate) speculation: Option<crate::foundation::scheduling::Speculation>,
}

/// One effect request: the effect and its evaluated arguments, in parameter order.
#[derive(Clone, Debug)]
pub struct Request {
    /// The effect.
    pub effect: Effect,
    /// Its arguments; items name their places in the input.
    pub arguments: Vec<Value>,
}

/// The answer to an ask.
#[derive(Clone, Debug)]
pub enum Asked {
    /// The outcome: a value (a number, a messages value, a refused value), or the typed error
    /// or stop the call ended with, which the evaluator folds as an unknown leaf.
    Ready(Result<Value, Fault>),
    /// Not resolved, or resolved but not settled (S-B-12): the leaf is pending this round.
    Pending,
}

impl Asked {
    /// Effects without shared replies own the replies they return.
    fn with_ownership(self) -> (Self, Answered) {
        let answered = match &self {
            Self::Ready(_) => Answered::Own,
            Self::Pending => Answered::Uncalled,
        };
        (self, answered)
    }
}

/// The evaluator's read of an effect, including whether it was held at admission.
#[doc(hidden)]
pub enum ScheduledRead {
    /// The reply is ready for this read.
    Ready(Result<Value, Fault>),
    /// This occurrence has passed admission and waits for a reply or an earlier member.
    InFlight,
    /// A prerequisite or the dispatch prefix is blocking this read (S-B-12, S-B-15),
    /// or the adapter has left its admission status opaque.
    Held,
}

impl From<ScheduledRead> for Asked {
    fn from(read: ScheduledRead) -> Self {
        match read {
            ScheduledRead::Ready(reply) => Self::Ready(reply),
            ScheduledRead::InFlight | ScheduledRead::Held => Self::Pending,
        }
    }
}

/// Which call answered a ready reply, which a decision path step's `cache_hit` reads
/// (S-G-43).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Answered {
    /// No call: the ask failed or stopped before one answered it.
    #[default]
    Uncalled,
    /// A call the binding sent itself.
    Own,
    /// A call Quarry's result cache or another request answered (S-G-48's
    /// `quarry_cache_hits`).
    Shared,
}

impl Answered {
    /// Combines the ownership of all replies read by one computation.
    pub(crate) fn merge(&mut self, other: Self) {
        if other == Self::Own || *self == Self::Uncalled {
            *self = other;
        }
    }
}

/// The binding side of effects. One value serves one rule binding of one scan; it is shared
/// with the threads its evaluation runs on, so it answers through `&self`.
pub trait Effects: Sync {
    /// Records that the enforcing match meter stopped a local read.
    #[doc(hidden)]
    fn match_budget_exhausted(&self) {}

    /// Records whether a model reader accepted its reply.
    ///
    /// # Errors
    ///
    /// A registered cache callback rejected the accepted reply.
    fn model_reply_read(
        &self,
        _request: &Request,
        _input: &Input,
        _accepted: bool,
    ) -> Result<(), Fault> {
        Ok(())
    }

    /// Records a binding's request to read one token cut, including cached replies.
    #[doc(hidden)]
    fn window_read(&self, _alias: &str, _cut: &WindowCut) {}

    /// Answers `request` over `input`.
    fn ask(&self, request: &Request, input: &Input) -> Asked;

    /// Whether this host accepts the cut's token ranges directly.
    #[doc(hidden)]
    fn packed_window_ids(&self, _alias: &str) -> bool {
        false
    }

    /// Whether this cut's scalar request also serves a host token-head span reader.
    fn keeps_window_head(
        &self,
        _alias: &str,
        _input: Option<crate::foundation::ir::NodeId>,
    ) -> bool {
        false
    }

    /// Span readers that can use this ordinary classifier's reply when their text is equal.
    fn message_head_readers(
        &self,
        _alias: &str,
        _input: crate::foundation::ir::NodeId,
    ) -> Option<&std::collections::HashSet<crate::foundation::ir::NodeId>> {
        None
    }

    /// Whether the built-in host span reader can consume the cutter's native ranges.
    #[doc(hidden)]
    fn reads_native_window_geometry(&self, _alias: &str) -> bool {
        false
    }

    /// Placement after the verdict is optional evidence, outside the verdict's usage.
    #[doc(hidden)]
    fn placing_windows(&self, _active: bool) {}

    /// The detached metadata of an already read score. This never starts or counts a call.
    fn score_note(&self, _request: &Request) -> Option<Arc<crate::services::effect::VerdictNote>> {
        None
    }

    /// Whether this alias's host can encode IDs without building offsets.
    ///
    /// # Errors
    ///
    /// The host failed while exposing its tokenizer capability.
    fn host_encodes_ids(&self, _alias: &str) -> Result<bool, Fault> {
        Ok(false)
    }

    /// The native IDs of an already read host encode. This never admits a call.
    fn host_token_ids(&self, _request: &Request) -> Option<Arc<Vec<u32>>> {
        None
    }

    /// The native payload of an already read host encode. This never admits a call.
    #[doc(hidden)]
    fn host_encoding(&self, _request: &Request) -> Option<Arc<crate::tokens::Encoding>> {
        None
    }

    /// Whether the built-in finder takes the rendered text and its message ranges.
    fn native_finder(&self, _alias: &str) -> bool {
        false
    }

    /// The verdict and its collection settled. Later path reads only supply evidence.
    fn finish_finder_reads(&self) {}

    /// A finder is waiting for input preflight. Later finder routes may be discovered,
    /// but their searches must wait for this leaf to be admitted or fail.
    fn finder_preflight_pending(&self) {}

    /// The call `request` sends over `input`, shared by every binding of the scan;
    /// `None` from effects that keep no calls. A cold render outside the admitted
    /// prefix returns a pending fault so another scope can retry it.
    fn call(
        &self,
        _request: &Request,
        _input: &Input,
        _admit: bool,
        _scopes: &[ScopeCursor],
    ) -> Option<Result<(CallKey, Arc<Call>), Fault>> {
        None
    }

    /// Prepares a request on the host-builder executor. None means its build is pending.
    ///
    /// # Errors
    ///
    /// Returns the build fault or an internal fault when no executor is installed.
    fn build(
        &self,
        _call: &Call,
        _key: Option<CallKey>,
        _prepared: &Arc<crate::providers::request::Prepared>,
        _admit: bool,
        _scopes: &[ScopeCursor],
    ) -> Result<Option<Arc<crate::providers::request::Request>>, Fault> {
        Err(Fault::error(
            FailureType::Internal,
            "the evaluation has no host builder executor",
        ))
    }

    /// Answers `request` only from a reply already resolved, admitting no call: `Pending`
    /// when none is (S-B-10, a walk past an answer that opens cheaper work).
    fn answered(&self, _request: &Request, _input: &Input) -> Asked {
        Asked::Pending
    }

    /// Reads a scoring reply from this binding's record without admitting a request,
    /// preparing inputs, or changing call attribution.
    fn recorded_score_reply(&self, _request: &Request) -> Option<Result<Value, Fault>> {
        None
    }

    /// Reads with scheduler status. The legacy hooks report whether the reply is ready.
    /// Only an adapter that tracks admission can report an in-flight request.
    #[doc(hidden)]
    fn scheduled_read(
        &self,
        request: &Request,
        input: &Input,
        site: ReadSite<'_>,
        attribution: Option<&mut Answered>,
    ) -> ScheduledRead {
        let asked = if let Some(attribution) = attribution {
            let (asked, answered) = if site.admit {
                self.ask(request, input).with_ownership()
            } else {
                self.answered(request, input).with_ownership()
            };
            *attribution = answered;
            asked
        } else if site.admit {
            self.ask(request, input)
        } else {
            self.answered(request, input)
        };
        match asked {
            Asked::Ready(reply) => ScheduledRead::Ready(reply),
            Asked::Pending => ScheduledRead::Held,
        }
    }

    /// Changes the enclosing scopes for the next admission operation.
    #[doc(hidden)]
    fn admission_scope(&self, _scopes: &[ScopeCursor]) {}

    /// Logical key of the first unresolved request in the current round, for memo replays.
    #[doc(hidden)]
    fn admission_head(&self) -> Option<CallKey> {
        None
    }

    /// Whether a later ask of this round could still be admitted, so evaluating past a pending
    /// leaf to find the calls the dispatch window admits (S-B-15) is worth it.
    fn admits_more(&self, _scopes: &[ScopeCursor]) -> bool {
        false
    }

    /// A bound on the number of alternatives worth retaining for one temporal wave.
    /// Each actual offer still has to fit its alias's window and every ancestor.
    #[doc(hidden)]
    fn temporal_width(&self) -> u32 {
        1
    }

    /// Whether a call cap requires settling each admitted temporal wave before the next.
    #[doc(hidden)]
    fn caps_temporal_waves(&self) -> bool {
        false
    }

    /// Whether the next temporal member could still fit the widest window.
    #[doc(hidden)]
    fn temporal_room(&self, _scopes: &[ScopeCursor], _width: usize) -> bool {
        false
    }

    /// Drops preparations that only served the completed scope. True when they
    /// were the only source of the current unsettled prefix.
    #[doc(hidden)]
    fn retire_preparations(&self, _scope: u32) -> bool {
        false
    }

    /// The scheduler's optional support for incremental folds.
    #[doc(hidden)]
    fn fold_admissions(&self) -> Option<&dyn FoldAdmissions> {
        None
    }

    /// Records a paid leaf that cannot be asked this round because the values its call is
    /// built from are not settled: no later leaf can pass it in that scope (S-B-15,
    /// conditions 1 and 2).
    fn defer(&self) {}

    /// Holds an enclosing call while its input's call is pending.
    fn defer_input(&self) {
        self.defer();
    }

    /// Marks calls still owed after a fold decides (S-B-15, S-B-16). Spare asks count
    /// from the deciding leaf and take no part in the round's other admissions. Ending
    /// the walk returns whether an owed split peer still needs a queued build.
    fn spare(&self, _on: bool) -> bool {
        false
    }

    /// Whether the reference schedule still offers spare work after settlement.
    #[doc(hidden)]
    fn offers_settled_spares(&self) -> bool {
        true
    }

    /// Enters or leaves a fold operand visited after a prior operand failed to decide.
    fn after_unknown(&self, _enter: bool) {}

    /// Projects pending sends from a pass-local memo into the folds reading it.
    fn project_pending(&self, _scopes: &[ScopeCursor], _pending: &[PendingAdmission]) {}

    /// Releases a resolved member and its descendant windows from the settled prefix.
    fn settle_member(&self, _cursor: ScopeCursor) {}

    /// Drops the reservations of a fold whose outcome is known at the settled prefix.
    fn settle_scope(&self, _scope: u32) {}

    /// Releases a previously sent request whose memo was consumed at the settled prefix.
    fn release_send(&self, _slot: u32) {}
}

/// Effects answered by a function, recording every request in the order sent.
pub struct Fake<F> {
    answer: Mutex<F>,
    sent: Mutex<Vec<Request>>,
}

impl<F> Fake<F>
where
    F: FnMut(&Request, &Input) -> Result<Value, Fault> + Send,
{
    /// Effects answered by `answer`.
    pub fn new(answer: F) -> Fake<F> {
        Fake {
            answer: Mutex::new(answer),
            sent: Mutex::new(Vec::new()),
        }
    }

    /// The requests sent, in order.
    pub fn sent(&self) -> Vec<Request> {
        self.sent
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl<F> Effects for Fake<F>
where
    F: FnMut(&Request, &Input) -> Result<Value, Fault> + Send,
{
    fn ask(&self, request: &Request, input: &Input) -> Asked {
        self.sent
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request.clone());
        let mut answer = self.answer.lock().unwrap_or_else(PoisonError::into_inner);
        Asked::Ready((answer)(request, input))
    }
}
