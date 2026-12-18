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

//! Deadline arithmetic for scan scopes and provider operations.

use std::time::{Duration, Instant};

use super::fault::{Fault, StopKind};

/// The scan's inspection and verdict cutoffs and its allowance for the later evidence pass.
pub(crate) struct Deadlines {
    pub(crate) inspection: Option<Instant>,
    pub(crate) bindings: Option<ScopeDeadline>,
    explore: Option<Duration>,
    operation: Option<Duration>,
}

#[derive(Clone, Copy)]
pub(crate) struct ScopeDeadline {
    pub(crate) at: Instant,
    pub(crate) kind: StopKind,
}

impl ScopeDeadline {
    pub(crate) fn fault(self, rule: &str) -> (Instant, Fault) {
        let message = match self.kind {
            StopKind::RuleTimeout => format!("Rule '{rule}' exceeded its deadline"),
            StopKind::InspectionDeadline => "Inspection deadline exceeded".to_owned(),
            StopKind::ExploreBudget => "The explanation pass exceeded its deadline".to_owned(),
            _ => unreachable!("scope deadlines are time stops"),
        };
        (self.at, Fault::stop(self.kind, message))
    }
}

/// The deadline in effect when a scan launches work.
#[derive(Clone, Copy, Default)]
pub(crate) enum PhaseDeadline {
    #[default]
    Verdict,
    Explore(Option<Instant>),
}

impl PhaseDeadline {
    pub(crate) fn at_or(self, verdict: Option<Instant>) -> Option<Instant> {
        match self {
            Self::Verdict => verdict,
            Self::Explore(at) => at,
        }
    }

    pub(crate) fn is_verdict(self) -> bool {
        matches!(self, Self::Verdict)
    }
}

impl Deadlines {
    pub(crate) fn new(
        called: Instant,
        inspection: Option<Instant>,
        rule_timeout: Option<Duration>,
        explore: Option<Duration>,
    ) -> Self {
        let (at, cut) = cap(called, rule_timeout, inspection, false);
        let bindings = at.map(|at| ScopeDeadline {
            at,
            kind: if cut {
                StopKind::InspectionDeadline
            } else {
                StopKind::RuleTimeout
            },
        });
        Self {
            inspection,
            bindings,
            explore,
            operation: rule_timeout,
        }
    }

    pub(crate) fn binding_at(&self) -> Option<Instant> {
        self.bindings.map(|scope| scope.at)
    }

    pub(crate) fn explore(&self, now: Instant) -> Option<ScopeDeadline> {
        let (at, _) = cap(now, self.explore, self.inspection, true);
        at.map(|at| ScopeDeadline {
            at,
            kind: StopKind::ExploreBudget,
        })
    }

    /// Split completion can use only the time left on both the evidence and rule clocks.
    pub(crate) fn split_completion(
        &self,
        evidence: Option<ScopeDeadline>,
    ) -> Option<(Instant, Fault)> {
        let (at, rule_cut) = earlier(evidence.map(|scope| scope.at), self.binding_at(), false);
        if rule_cut {
            return at.map(|at| {
                (
                    at,
                    Fault::stop(
                        StopKind::ExploreBudget,
                        "Split completion reached the rule deadline",
                    ),
                )
            });
        }
        evidence.map(|scope| scope.fault(""))
    }

    /// Uses the same configured allowance as evidence gathering, even when no evidence is
    /// requested. Native callers that disable that allowance give cleanup no grace period.
    pub(crate) fn cleanup(&self) -> Duration {
        self.explore.unwrap_or_default()
    }

    pub(crate) fn operation(
        &self,
        now: Instant,
        phase: PhaseDeadline,
        in_process: bool,
    ) -> Operation {
        let (limit, kind) = if let PhaseDeadline::Explore(at) = phase {
            (at, StopKind::ExploreBudget)
        } else if in_process {
            // In-process finders can run on the driver before it can deliver a stop.
            let kind = self
                .bindings
                .map_or(StopKind::RuleTimeout, |scope| scope.kind);
            (self.binding_at(), kind)
        } else {
            (self.inspection, StopKind::InspectionDeadline)
        };
        let own = self.operation.and_then(|timeout| now.checked_add(timeout));
        let (at, cut) = earlier(own, limit, true);
        Operation {
            at,
            reader: phase.at_or(self.binding_at()),
            verdict_phase: phase.is_verdict(),
            kind: if cut {
                kind
            } else if phase.is_verdict() {
                StopKind::RuleTimeout
            } else {
                StopKind::ExploreBudget
            },
            cut: cut.then_some(Cut { uncapped: own }),
        }
    }
}

/// The operation's cutoff and stop cause, its launching reader's deadline and whether
/// the launch was for a verdict. A phase cut retains the original operation allowance
/// so a retry denied by that cut can be attributed to the starter.
pub(crate) struct Operation {
    pub(crate) at: Option<Instant>,
    /// The launching reader may stop before the shared operation.
    pub(crate) reader: Option<Instant>,
    pub(crate) verdict_phase: bool,
    pub(crate) kind: StopKind,
    pub(crate) cut: Option<Cut>,
}

#[derive(Clone, Copy)]
pub(crate) struct Cut {
    uncapped: Option<Instant>,
}

impl Cut {
    /// A retry that would have fit the operation's own time but for the phase cutoff.
    pub(crate) fn prevents_retry(self, retry_at: tokio::time::Instant) -> bool {
        self.uncapped.is_none_or(|at| retry_at < at.into())
    }
}

pub(crate) fn cleanup_at(grace: Duration, cutoff: Option<Instant>) -> tokio::time::Instant {
    let now = tokio::time::Instant::now();
    let start = cutoff.map_or(now, |at| now.min(at.into()));
    start
        .checked_add(grace)
        .expect("validated cleanup duration")
}

/// Creates a timer for futures that a host can poll outside a Tokio runtime.
pub(crate) fn timeout_on<F: std::future::Future>(
    runtime: &tokio::runtime::Handle,
    at: tokio::time::Instant,
    work: F,
) -> tokio::time::Timeout<F> {
    let _entered = runtime.enter();
    tokio::time::timeout_at(at, work)
}

/// The earliest instant and whether the external cutoff determined it.
fn cap(
    now: Instant,
    timeout: Option<Duration>,
    limit: Option<Instant>,
    limit_wins_tie: bool,
) -> (Option<Instant>, bool) {
    earlier(
        timeout.and_then(|timeout| now.checked_add(timeout)),
        limit,
        limit_wins_tie,
    )
}

fn earlier(
    own: Option<Instant>,
    limit: Option<Instant>,
    limit_wins_tie: bool,
) -> (Option<Instant>, bool) {
    if let Some(limit) = limit
        && own.is_none_or(|own| limit < own || (limit_wins_tie && limit == own))
    {
        return (Some(limit), true);
    }
    (own, false)
}

/// How [`first`] ended.
pub(crate) enum Ended<T> {
    Done(T),
    Cancelled,
    Late,
}

/// Polls `work` until it ends, `cancelled` ends or `deadline` passes, whichever is first.
pub(crate) async fn first<T>(
    work: impl std::future::Future<Output = T>,
    cancelled: impl std::future::Future<Output = ()>,
    deadline: Option<Instant>,
) -> Ended<T> {
    let race = async {
        tokio::select! {
            biased;
            value = work => Ended::Done(value),
            () = cancelled => Ended::Cancelled,
        }
    };
    match deadline {
        Some(at) => tokio::time::timeout_at(at.into(), race)
            .await
            .unwrap_or(Ended::Late),
        None => race.await,
    }
}
