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

//! A scan's result (S-G-2 to S-G-15, S-G-48 to
//! S-G-52): each rule binding's record projected when the scan ends, in selection order,
//! which is load order (S-G-8, S-H-2). The Python result classes (M4b) are built from it field by field.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use super::dispatch::AttemptInterval;
use super::dispatch::UsageRecord;
use crate::eval::RuleResult;
use crate::eval::Step;
use crate::eval::Truth;
pub use crate::eval::evidence::{Level, MAX_WITNESS_STEPS, ModelEvidence, TraceRead};
use crate::eval::meter::BudgetReport;
use crate::eval::span::Collection;
pub use crate::eval::span::Ids;
use crate::foundation::fault::FailedModelCall;
use crate::foundation::fault::Fault;
use crate::load::compiled::Member;
use crate::services::effect::PartialRead;
use crate::services::json::Json;

/// A rule binding's outcome (S-B-8, S-B-27).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// A match.
    Match,
    /// A clean non-match.
    NoMatch,
    /// The input lacks a part the rule reads (S-G-9).
    Skipped,
    /// An error or a stop, with its failure type and message.
    Failed {
        /// The failure type, such as `invalid_input` or the stop `rule_timeout`.
        failure_type: Arc<str>,
        /// The message.
        message: Arc<str>,
        /// A typed reason that refines the failure code.
        reason: Option<quarry_retry::StopReason>,
        /// Whether it is a stop.
        stop: bool,
    },
}

impl Verdict {
    /// The failure `fault` gives.
    #[must_use]
    pub fn failed(fault: &Fault) -> Verdict {
        Verdict::Failed {
            failure_type: Arc::from(fault.failure_type.as_str()),
            message: Arc::clone(&fault.message),
            reason: fault.retry_reason,
            stop: fault.is_stop(),
        }
    }
}

/// One rule binding's record.
#[derive(Clone, Debug)]
pub struct RuleReport {
    /// The rule's name.
    pub name: String,
    /// Its source declaration, even when the binding uses a distinct name.
    #[doc(hidden)]
    pub declaration: Option<usize>,
    /// Its outcome.
    pub verdict: Verdict,
    /// The failed or unfinished operations associated with the binding's failure.
    pub failure_model_calls: Option<Arc<[FailedModelCall]>>,
    /// A match's witness (S-C-32).
    pub witness: Vec<Step>,
    /// A match's captured value, redacted (S-G-41).
    pub captured: Option<Arc<str>>,
    /// A matched rule's `collect:` collection (S-G-33).
    pub output: Option<Collection>,
    /// Whether the condition held with an empty collection (S-G-33).
    pub empty_collection: bool,
    /// The match budget's report (S-B-35, S-G-51).
    pub budget: Option<BudgetReport>,
    /// Usage by alias (S-G-48, S-G-49).
    pub usage: BTreeMap<String, UsageRecord>,
    /// Input tokens the rule read, separate from billed provider usage.
    pub read_tokens: BTreeMap<String, crate::services::effect::UsageCount>,
    /// Original content characters per alias, counted once per window cut read by this rule.
    pub read_chars: BTreeMap<String, usize>,
    /// Missing pieces of the host finder replies this rule read in its verdict pass.
    pub partial_reads: BTreeMap<String, PartialRead>,
    /// A reached host finder failed, and another operand proved the match.
    pub matched_finder_fault: Option<Fault>,
    /// The provider models its calls named, sorted (S-G-50).
    pub models_called: Vec<String>,
    /// Seconds from the scan's start to the verdict (S-G-52).
    pub seconds: f64,
    /// The explanation, for a scan that asks for one: the atoms the explanation pass found,
    /// or none for the support level (S-G-36); `None` for a rule it does not explain.
    pub evidence: Option<crate::eval::evidence::Evidence>,
    /// With decision paths, what the verdict settled each check of its tree to (S-G-43).
    pub checks: Option<Vec<crate::eval::decision::CheckRead>>,
    /// With an explored decision path, each check after the explanation pass.
    pub explored: Option<Vec<crate::eval::decision::CheckRead>>,
    /// With traces, each atom at each candidate as the verdict settled it (S-G-74).
    pub trace: Option<crate::eval::evidence::Trace>,
    /// A composed rule's, or a caller's, members found true (S-F-26, S-G-34).
    pub children: Option<Vec<Member>>,
}

impl RuleReport {
    /// A record with only an outcome.
    #[must_use]
    pub fn of(name: String, verdict: Verdict) -> RuleReport {
        RuleReport {
            name,
            declaration: None,
            verdict,
            failure_model_calls: None,
            witness: Vec::new(),
            captured: None,
            output: None,
            empty_collection: false,
            budget: None,
            usage: BTreeMap::new(),
            read_tokens: BTreeMap::new(),
            read_chars: BTreeMap::new(),
            partial_reads: BTreeMap::new(),
            matched_finder_fault: None,
            models_called: Vec::new(),
            seconds: 0.0,
            evidence: None,
            checks: None,
            explored: None,
            trace: None,
            children: None,
        }
    }

    /// The record of an evaluated binding.
    #[must_use]
    pub fn evaluated(name: String, result: RuleResult) -> RuleReport {
        let failure_model_calls = match &result.verdict {
            Truth::Unknown(reason) => reason.fault.model_calls.clone(),
            _ => None,
        };
        let verdict = match &result.verdict {
            Truth::True => Verdict::Match,
            Truth::False => Verdict::NoMatch,
            Truth::Unknown(reason) => Verdict::failed(&reason.fault),
        };
        RuleReport {
            name,
            declaration: None,
            verdict,
            failure_model_calls,
            witness: result.witness,
            captured: result.captured,
            output: result.output,
            empty_collection: result.empty_collection,
            budget: result.budget.map(|budget| *budget),
            usage: BTreeMap::new(),
            read_tokens: BTreeMap::new(),
            read_chars: BTreeMap::new(),
            partial_reads: BTreeMap::new(),
            matched_finder_fault: None,
            models_called: Vec::new(),
            seconds: 0.0,
            evidence: result.evidence.map(|evidence| *evidence),
            checks: result.decision.as_ref().map(|reads| reads.checks.clone()),
            explored: result.decision.and_then(|reads| reads.explored),
            trace: result.trace.map(|trace| *trace),
            children: result.children,
        }
    }

    /// The typed reason, when the failure code carries one.
    #[must_use]
    pub fn failure_reason(&self) -> Option<quarry_retry::StopReason> {
        match &self.verdict {
            Verdict::Failed { reason, .. } => *reason,
            _ => self
                .matched_finder_fault
                .as_ref()
                .and_then(|fault| fault.retry_reason),
        }
    }

    /// The rule's typed failure, including a finder fault alongside a definite match.
    #[must_use]
    pub fn failure(&self) -> Option<(&str, &str)> {
        match &self.verdict {
            Verdict::Failed {
                failure_type,
                message,
                ..
            } => Some((failure_type, message)),
            _ => self
                .matched_finder_fault
                .as_ref()
                .map(|fault| (fault.failure_type.as_str(), &*fault.message)),
        }
    }
}

/// `timing` (S-G-52), in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    /// From the scan call to its result.
    pub wall_ms: f64,
    /// CPU the engine's threads spent on the scan's tasks, summed over threads: the host's
    /// parse, admission, the rounds with the pool helpers they wait for, and the record.
    pub cpu_ms: f64,
    /// From the scan call until its first task started on an engine thread.
    pub queue_ms: f64,
    /// Time during which at least one call the scan sent was in flight.
    pub model_ms: f64,
}

/// A scan-level failure that ended the scan before any rule ran (S-G-11).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanFailure {
    /// `error_code`, such as `configuration`.
    pub code: &'static str,
    /// `error`.
    pub message: String,
}

/// Translate a typed engine failure into the stable public category shared by the SDK and CLI.
#[must_use]
pub fn compatibility_category(code: &str) -> Option<&'static str> {
    crate::foundation::failure_type::FailureType::from_code(code)
        .filter(|code| code.is_public())
        .map(|code| code.metadata().category)
}

/// Bounded counts of physical adapter attempts, grouped by alias and operation.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct ModelUsageSummary {
    calls: u64,
    records: Vec<ModelUsageAttempt>,
    truncated: bool,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct ModelUsageAttempt {
    model: String,
    operation: String,
    calls: u64,
}

impl ModelUsageSummary {
    /// Whether the scan recorded any physical attempts.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.calls == 0 && !self.truncated
    }

    fn record(&mut self, model: &str, operation: &str, calls: u64) {
        let accepted = calls.min(1_000_000_u64.saturating_sub(self.calls));
        self.calls += accepted;
        self.truncated |= accepted != calls;
        if accepted == 0 {
            return;
        }
        let key = (model, operation);
        match self
            .records
            .binary_search_by(|record| (record.model.as_str(), record.operation.as_str()).cmp(&key))
        {
            Ok(at) => self.records[at].calls += accepted,
            Err(at) => {
                let known = self
                    .records
                    .get(at)
                    .is_some_and(|record| record.model == model)
                    || at > 0 && self.records[at - 1].model == model;
                if self.records.len() == 512
                    || model.is_empty()
                    || model.chars().count() > 200
                    || (!known && self.records.chunk_by(|a, b| a.model == b.model).count() == 128)
                {
                    self.truncated = true;
                    return;
                }
                self.records.insert(
                    at,
                    ModelUsageAttempt {
                        model: model.to_owned(),
                        operation: operation.to_owned(),
                        calls: accepted,
                    },
                );
            }
        }
    }

    /// Merge one scan's physical attempts into a batch's summary.
    pub fn merge(&mut self, other: &Self) {
        let mut represented = 0_u64;
        for record in &other.records {
            self.record(&record.model, &record.operation, record.calls);
            represented = represented.saturating_add(record.calls);
        }
        self.record("", "", other.calls.saturating_sub(represented));
        self.truncated |= other.truncated;
    }
}

/// Scheduler measurements for the replay benchmark.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ScanStatistics {
    /// Boolean and value node reads.
    pub node_visits: u64,
    /// Collection items visited by folds, comprehensions and temporal reads.
    pub item_visits: u64,
    /// Temporal index constructions and refreshes.
    pub temporal_rebuilds: u64,
    /// Peak bytes of live temporal index storage.
    pub peak_index_bytes: usize,
    /// Peak bytes of live pass-memo entry capacity.
    pub peak_memo_bytes: usize,
}

/// A scan's result.
#[derive(Clone, Debug, Default)]
pub struct ScanReport {
    /// Why the whole input was rejected: no rule ran (S-G-9).
    pub validation_error: Option<String>,
    /// A scan-level failure, such as a rule selection's (S-G-11, S-G-35): no rule ran.
    pub error: Option<ScanFailure>,
    /// Stable category when the scan-level error code has more than one meaning.
    pub error_category: Option<&'static str>,
    /// Each selected binding's record, in selection order.
    pub rules: Vec<RuleReport>,
    /// Usage by alias, each request counted once (S-G-49).
    pub model_usage: BTreeMap<String, UsageRecord>,
    /// The physical model attempts made by the scan, including retries.
    pub model_usage_summary: ModelUsageSummary,
    /// Classifier replies for token cuts, grouped by the alias that read them.
    #[doc(hidden)]
    pub window_classifications: BTreeMap<String, Vec<WindowClassification>>,
    /// Why optional placement of matched window evidence failed.
    #[doc(hidden)]
    pub window_placement_failures: BTreeMap<&'static str, usize>,
    /// Scheduler measurements for this scan.
    #[doc(hidden)]
    pub statistics: ScanStatistics,
    /// The provider models the scan's calls named, sorted (S-G-50).
    pub models_called: Vec<String>,
    /// Wall time of sent calls by alias, in ms (S-G-52).
    pub model_ms_by_alias: BTreeMap<String, f64>,
    /// `timing`; `None` for a scan that stopped before it evaluated a rule (S-G-52).
    pub timing: Option<Timing>,
    /// Seconds from the scan call to its result; 0.0 for an invalid result.
    pub scan_time: f64,
    /// `error` of a scan an input adapter's own failure ended, which sets no `error_code`:
    /// `Input adapter '<name>' failed: <class>` (S-A-41).
    pub adapter_error: Option<String>,
    /// Operator advisories that do not affect verdicts or scan completion.
    pub advisories: Vec<String>,
}

/// One observed window classification. Aliases share the immutable rows.
#[derive(Clone, Debug)]
pub struct WindowClassification {
    /// The provider model.
    pub model: String,
    /// All scalar class probabilities for each window.
    pub windows: Arc<[Json]>,
    /// Whether a different scan supplied the reply.
    pub cached: bool,
}

impl ScanReport {
    /// The result of an input rejected at admission (S-G-9).
    #[must_use]
    pub fn invalid(reason: String) -> ScanReport {
        ScanReport {
            validation_error: Some(reason),
            ..ScanReport::default()
        }
    }

    /// The result of a scan whose selected rules declare a parameter slot it binds no value
    /// for, before any rule ran (S-F-10): `validation_error` `reason`, and `error_code`
    /// `invalid_parameters` beside `error` `Parameter validation error: <reason>`.
    #[must_use]
    pub fn invalid_parameters(reason: &str) -> ScanReport {
        ScanReport {
            validation_error: Some(reason.to_owned()),
            error: Some(ScanFailure {
                code: "invalid_parameters",
                message: format!("Parameter validation error: {reason}"),
            }),
            ..ScanReport::default()
        }
    }

    /// The result of a scan a scan-level failure ended before any rule ran (S-G-11).
    #[must_use]
    pub fn failed(code: &'static str, message: String) -> ScanReport {
        ScanReport {
            error: Some(ScanFailure { code, message }),
            ..ScanReport::default()
        }
    }

    /// The requested rule selection was invalid.
    #[must_use]
    pub fn selection_failed(message: String) -> ScanReport {
        ScanReport {
            error_category: Some("rule_selection"),
            ..Self::failed("configuration", message)
        }
    }

    /// Projects usage from logical calls and time from the scan's physical attempts.
    pub(crate) fn project(
        rules: Vec<RuleReport>,
        model_usage: BTreeMap<String, UsageRecord>,
        attempts: &[AttemptInterval],
        mut timing: Timing,
        scan_time: f64,
    ) -> ScanReport {
        let mut model_ms_by_alias: BTreeMap<String, f64> = BTreeMap::new();
        let mut model_usage_summary = ModelUsageSummary::default();
        let mut intervals: Vec<(Instant, Instant)> = Vec::with_capacity(attempts.len());
        for (alias, operation, started, ended) in attempts {
            let ms = ended.saturating_duration_since(*started).as_secs_f64() * 1000.0;
            *model_ms_by_alias.entry(alias.to_string()).or_default() += ms;
            intervals.push((*started, *ended));
            let operation = match *operation {
                "score" => "score",
                "classify" | "classify_messages" | "classify_windows" | "classify_with_head" => {
                    "classify"
                }
                "complete" | "complete_message" => "complete",
                "tokenize" | "input_tokens" | crate::services::call::BYTE_BOUND_PROBE => {
                    "input_tokens"
                }
                "transform" => "transform",
                "spans" | "window_spans" => "spans",
                _ => continue,
            };
            model_usage_summary.record(alias, operation, 1);
        }
        intervals.sort();
        let mut model_ms = 0.0;
        let mut open: Option<(Instant, Instant)> = None;
        for (start, end) in intervals {
            open = match open {
                Some((from, to)) if start <= to => Some((from, to.max(end))),
                Some((from, to)) => {
                    model_ms += to.saturating_duration_since(from).as_secs_f64() * 1000.0;
                    Some((start, end))
                }
                None => Some((start, end)),
            };
        }
        if let Some((from, to)) = open {
            model_ms += to.saturating_duration_since(from).as_secs_f64() * 1000.0;
        }
        timing.model_ms = model_ms;
        let round = |ms: f64| (ms * 10.0).round() / 10.0;
        // The scan rounds the wall and CPU times once it has added the record's (S-G-52).
        let timing = Timing {
            wall_ms: timing.wall_ms,
            cpu_ms: timing.cpu_ms,
            queue_ms: round(timing.queue_ms),
            model_ms: round(timing.model_ms),
        };
        for ms in model_ms_by_alias.values_mut() {
            *ms = round(*ms);
        }
        ScanReport {
            validation_error: None,
            error: None,
            error_category: None,
            rules,
            model_usage,
            model_usage_summary,
            window_classifications: BTreeMap::new(),
            window_placement_failures: BTreeMap::new(),
            statistics: ScanStatistics::default(),
            models_called: Vec::new(),
            model_ms_by_alias,
            timing: Some(timing),
            scan_time,
            adapter_error: None,
            advisories: Vec::new(),
        }
    }

    /// `rule_matches`, in selection order.
    #[must_use]
    pub fn rule_matches(&self) -> Vec<&str> {
        self.rules
            .iter()
            .filter(|rule| rule.verdict == Verdict::Match)
            .map(|rule| rule.name.as_str())
            .collect()
    }

    /// `timed_out_rules`: rules a deadline stopped (S-B-27).
    #[must_use]
    pub fn timed_out_rules(&self) -> Vec<&str> {
        self.failed_with(|failure_type| failure_type == "rule_timeout")
    }

    /// `skipped_rules`.
    #[must_use]
    pub fn skipped_rules(&self) -> Vec<&str> {
        self.rules
            .iter()
            .filter(|rule| rule.verdict == Verdict::Skipped)
            .map(|rule| rule.name.as_str())
            .collect()
    }

    /// `evaluation_errors` and `evaluation_error_types`: every other failed rule, with its
    /// message and type.
    #[must_use]
    pub fn evaluation_errors(&self) -> Vec<(&str, &str, &str)> {
        self.rules
            .iter()
            .filter_map(|rule| {
                let (kind, message) = rule.failure()?;
                (kind != "rule_timeout").then_some((rule.name.as_str(), kind, message))
            })
            .collect()
    }

    /// `failure_types` (S-G-10).
    #[must_use]
    pub fn failure_types(&self) -> BTreeMap<&str, &str> {
        self.rules
            .iter()
            .filter_map(|rule| {
                let kind = if rule.verdict == Verdict::Skipped {
                    "rule_skipped"
                } else {
                    rule.failure()?.0
                };
                Some((rule.name.as_str(), kind))
            })
            .collect()
    }

    /// `completion_state` (S-G-9): `invalid`, `incomplete` or `complete`.
    #[must_use]
    pub fn completion_state(&self) -> &'static str {
        if self.validation_error.is_some() {
            "invalid"
        } else if self.error.is_some()
            || self
                .rules
                .iter()
                .any(|rule| rule.verdict == Verdict::Skipped || rule.failure().is_some())
        {
            "incomplete"
        } else {
            "complete"
        }
    }

    /// The record of `name`.
    #[must_use]
    pub fn rule(&self, name: &str) -> Option<&RuleReport> {
        self.rules.iter().find(|rule| rule.name == name)
    }

    fn failed_with(&self, keep: impl Fn(&str) -> bool) -> Vec<&str> {
        self.rules
            .iter()
            .filter(|rule| matches!(&rule.verdict, Verdict::Failed { failure_type, .. } if keep(failure_type)))
            .map(|rule| rule.name.as_str())
            .collect()
    }
}
