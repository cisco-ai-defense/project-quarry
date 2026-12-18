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

//! Evaluation: input admission, values, the
//! evaluator over the IR and the outcome of each rule binding of one scan.
//!
//! [`prepare`] admits the input for the parts the selected rules read and decides each rule's
//! part outcome (skipped, failed by a part fault or an explicit read, S-A-40, S-A-41); each
//! other rule is an [`Evaluation`] over one [`ScanState`], whose memo the bindings share, run
//! in rounds until its effects have answered. Evaluator tests run bindings one after another
//! with immediate effects. The scan engine (`crate::engine`) runs them in parallel with its
//! dispatcher.

mod adapted;
pub mod decision;
pub mod effects;
mod engine;
pub mod evidence;
pub mod input;
pub mod meter;
pub mod outcome;
pub mod plan;
pub mod span;
#[cfg(test)]
mod tests;
pub mod value;

use std::collections::BTreeMap;

use crate::services::value::Value;
pub use engine::{Evaluation, RuleResult, ScanState, Shape, Step};
pub use outcome::Reason;
pub use outcome::Truth;
pub use plan::Plan;

use crate::extension::input::Adapted;
use crate::foundation::failure_type::FailureType;
use crate::foundation::fault::Fault;
use crate::load::Policy;
use crate::load::Section;
use crate::services::conversation::Input;
use crate::services::conversation::Limits;
use crate::services::conversation::Part;
use crate::services::conversation::Reads;
use crate::services::conversation::Unconverted;
use crate::services::json::Json;
use adapted::Ending;
#[cfg(test)]
use effects::Effects;
use input::Admission;
use meter::Budget;

/// A rule binding's outcome in a scan.
#[derive(Clone, Debug)]
pub enum RuleOutcome {
    /// The input does not supply a part the rule reads (S-A-23, S-A-32).
    Skipped,
    /// A part fault or an explicit read failed the rule before its condition ran (S-A-40,
    /// S-A-41), or its condition holds a feature not ported yet.
    Failed(Fault),
    /// The condition ran.
    Evaluated(RuleResult),
}

/// A scan's outcome.
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) enum ScanOutcome {
    /// A whole-input fault, or a chat part fault when every rule reads the chat: no rule
    /// runs (S-A-41).
    Invalid(String),
    /// Each selected rule's outcome, in the order given.
    Rules(Vec<RuleOutcome>),
}

/// What one scan evaluates.
pub struct Scan<'a> {
    /// The loaded policy.
    pub policy: &'a Policy,
    /// Its plan.
    pub plan: &'a Plan,
    /// The declared input sections.
    pub sections: &'a BTreeMap<String, Section>,
    /// The limits.
    pub limits: &'a Limits,
    /// The selected rules, by declaration index.
    pub rules: &'a [usize],
    /// The scan's parameter values.
    pub params: &'a BTreeMap<String, Value>,
    /// The budgeted bindings' budgets, by declaration index (S-B-34).
    pub budgets: &'a BTreeMap<usize, Budget>,
    /// The values of the input the host could not give as JSON (S-A-41).
    pub unconverted: &'a [Unconverted],
}

/// A scan's input, admitted for the selected rules, with each rule's outcome when its parts
/// decide it before it runs.
pub enum Prepared {
    /// A whole-input fault, or a chat part fault when every rule reads the chat: no rule
    /// runs (S-A-41).
    Invalid(Fault),
    /// An input adapter's own error when every rule reads what it fills: the scan's one
    /// failure, under the name `input_adapter:<key>`, and the scan's `error` (S-A-41).
    AdapterFailed {
        /// `input_adapter:<key>`.
        name: String,
        /// The failure.
        fault: Fault,
        /// `Input adapter '<name>' failed: <class>`.
        error: String,
    },
    /// The admitted input, and per selected rule its outcome when the input's parts decide
    /// it, else `None`: the rule is evaluated.
    Admitted(Box<Input>, Vec<Option<RuleOutcome>>),
}

pub(crate) const MISSING_PARAMETERS: &str = "parameterized rules require CompiledPolicy";

/// A missing value refuses the scan (S-F-10). A wrong type fails this binding (S-F-7).
pub(crate) enum ParameterError {
    Missing,
    WrongType(Fault),
}

pub(crate) fn validate_parameters(
    slots: &[crate::load::ParameterSpec],
    values: &BTreeMap<String, Value>,
) -> Result<(), ParameterError> {
    let mut wrong_type = None;
    for slot in slots {
        // A later missing slot takes precedence over an earlier type error.
        let value = values.get(&slot.name).ok_or(ParameterError::Missing)?;
        let expected = match (slot.kind.as_str(), value) {
            ("boolean", Value::Bool(_)) | ("number", Value::Int(_)) | ("text", Value::Text(_)) => {
                continue;
            }
            ("number", Value::Float(n)) if n.is_finite() => continue,
            ("number", Value::Float(_)) => "finite",
            ("number", _) => "a number",
            ("boolean", _) => "a boolean",
            _ => "text",
        };
        wrong_type.get_or_insert((slot, expected));
    }
    if let Some((slot, expected)) = wrong_type {
        return Err(ParameterError::WrongType(Fault::error(
            FailureType::InvalidParameters,
            format!("parameter '{}' must be {expected}", slot.name),
        )));
    }
    Ok(())
}

/// Admits `input`, with what its input adapters gave in `adapted`, for the rules `scan`
/// selects and decides the rules its parts decide.
#[must_use]
pub fn prepare(scan: &Scan<'_>, input: &Json, adapted: &Adapted) -> Prepared {
    for &rule in scan.rules {
        if let Err(fault) =
            validate_parameters(&scan.policy.declarations()[rule].parameters, scan.params)
        {
            return Prepared::Invalid(match fault {
                ParameterError::Missing => {
                    Fault::error(FailureType::InvalidParameters, MISSING_PARAMETERS)
                }
                ParameterError::WrongType(fault) => fault,
            });
        }
    }
    prepare_input(scan, input, adapted, false)
}

pub(crate) fn prepare_input(
    scan: &Scan<'_>,
    input: &Json,
    adapted: &Adapted,
    space_text_parts: bool,
) -> Prepared {
    if !adapted.faults.is_empty() {
        // What each selected rule reads, the sections it reads only as a flow's clock
        // included, as the adapters were asked for them (`Program::keys_read_by`).
        let selected: Vec<crate::load::reads::RuleReads> = scan
            .rules
            .iter()
            .map(|rule| {
                let mut reads = scan.policy.rule_reads()[*rule].clone();
                if reads.clocked() {
                    let clocks: Vec<String> =
                        clock_sections(scan, &reads).map(str::to_owned).collect();
                    reads.sections.extend(clocks);
                }
                reads
            })
            .collect();
        match adapted.ending(&selected) {
            Some(Ending::Invalid(fault)) => return Prepared::Invalid(fault.clone()),
            Some(Ending::Failed { name, fault, error }) => {
                return Prepared::AdapterFailed { name, fault, error };
            }
            None => {}
        }
    }
    let applied = adapted.apply(input);
    let input = applied.as_ref().unwrap_or(input);
    let rule_facts = scan.policy.rule_reads();
    let mut reads = Reads::default();
    for rule in scan.rules {
        let rule_reads = &rule_facts[*rule];
        reads.chat |= rule_reads.chat;
        reads.tools |= rule_reads.tools;
        reads.sections.extend(rule_reads.sections.iter().cloned());
        reads.timeline |= rule_reads.timeline;
        if rule_reads.clocked() {
            reads
                .sections
                .extend(clock_sections(scan, rule_reads).map(str::to_owned));
        }
    }
    let input = match input::admit_with_chat_projection(
        input,
        &reads,
        scan.sections,
        scan.limits,
        scan.unconverted,
        adapted,
        crate::services::conversation::ChatProjection {
            all_selected_rules_read_tools: scan.rules.iter().all(|rule| rule_facts[*rule].tools),
            request_backed: scan.policy.profile == crate::load::Profile::RequestBacked,
            space_text_parts,
        },
    ) {
        Admission::Invalid(reason) => return Prepared::Invalid(Fault::invalid_input(reason)),
        Admission::Admitted(input) => input,
    };
    if let Some(fault) = input.chat.fault()
        && scan
            .rules
            .iter()
            .all(|rule| rule_facts[*rule].chat || rule_facts[*rule].tools)
    {
        return Prepared::Invalid(fault);
    }
    let decided = scan
        .rules
        .iter()
        .map(|rule| {
            adapted
                .fault_of(&rule_facts[*rule])
                .map(|fault| RuleOutcome::Failed(fault.clone()))
                .or_else(|| part_outcome(scan, &input, *rule))
        })
        .collect();
    Prepared::Admitted(input, decided)
}

/// Scans `input` with `effects` answering every effect at once, one rule after another. Run
/// it on a thread with [`EVALUATION_STACK`] bytes of stack.
///
/// # Panics
///
/// When `effects` leaves a call pending: this scan has no dispatcher to wait for it.
#[cfg(test)]
pub(crate) fn scan(scan: &Scan<'_>, input: &Json, effects: &dyn Effects) -> ScanOutcome {
    let (input, decided) = match prepare(scan, input, &Adapted::default()) {
        Prepared::Invalid(fault) => return ScanOutcome::Invalid(fault.message.to_string()),
        Prepared::AdapterFailed { .. } => unreachable!("a scan without input adapters"),
        Prepared::Admitted(input, decided) => (input, decided),
    };
    let state = ScanState::new(scan.policy, scan.plan, &input, scan.limits);
    let decided = order_outcomes(scan, &state, decided);
    let outcomes = scan
        .rules
        .iter()
        .zip(decided)
        .map(|(rule, decided)| {
            if let Some(outcome) = decided {
                return outcome;
            }
            if let Some(fault) = state.explicit_reads_with(*rule, scan.params) {
                return RuleOutcome::Failed(fault);
            }
            let budget = scan.budgets.get(rule).copied();
            let mut evaluation = Evaluation::new(
                &state,
                *rule,
                scan.params,
                budget,
                effects,
                crate::services::stop::StopView::default(),
            );
            RuleOutcome::Evaluated(
                evaluation
                    .round()
                    .expect("effects that answer at once leave no call pending"),
            )
        })
        .collect();
    ScanOutcome::Rules(outcomes)
}

/// The outcome the input's parts give `rule` before it runs, if they decide it.
fn part_outcome(scan: &Scan<'_>, input: &Input, rule: usize) -> Option<RuleOutcome> {
    let reads = &scan.policy.rule_reads()[rule];
    // A chat the input does not supply skips a rule that reads it before its sections are
    // looked at, as Quarry does; the contract does not order the two (S-A-23, S-A-41).
    let mut skipped = false;
    if reads.chat || reads.tools {
        match &input.chat {
            Part::Invalid(reason) => {
                return Some(RuleOutcome::Failed(Fault::invalid_input(reason.as_str())));
            }
            Part::Present(chat) => {
                if reads.chat && !chat.supplied {
                    return Some(RuleOutcome::Skipped);
                }
                if reads.tools
                    && let Err(reason) = &chat.tools
                {
                    return Some(RuleOutcome::Failed(Fault::invalid_input(&**reason)));
                }
            }
            Part::Failed(fault) => return Some(RuleOutcome::Failed(fault.clone())),
            Part::Absent => unreachable!("a read chat is admitted"),
        }
    }
    for section in &reads.sections {
        match input.sections.get(section) {
            Some(Part::Invalid(reason)) => {
                return Some(RuleOutcome::Failed(Fault::invalid_input(reason.as_str())));
            }
            Some(Part::Failed(fault)) => return Some(RuleOutcome::Failed(fault.clone())),
            Some(Part::Absent) | None => skipped = true,
            Some(Part::Present(_)) => {}
        }
    }
    if skipped {
        return Some(RuleOutcome::Skipped);
    }
    None
}

/// `decided`, the part outcomes of the selected rules, with the outcome the clock of each
/// undecided rule's flows gives it ([`order_outcome`]).
#[must_use]
pub fn order_outcomes(
    scan: &Scan<'_>,
    state: &ScanState<'_>,
    decided: Vec<Option<RuleOutcome>>,
) -> Vec<Option<RuleOutcome>> {
    decided
        .into_iter()
        .zip(scan.rules)
        .map(|(decided, rule)| decided.or_else(|| order_outcome(scan, state, *rule)))
        .collect()
}

/// The declared list sections a clocked rule reads only as its clock (S-C-16): those its
/// condition does not read itself.
fn clock_sections<'a>(
    scan: &'a Scan<'_>,
    reads: &'a crate::load::reads::RuleReads,
) -> impl Iterator<Item = &'a str> {
    scan.sections
        .iter()
        .filter(|(name, section)| !section.single && !reads.sections.contains(*name))
        .map(|(name, _)| name.as_str())
}

/// The outcome the clock of `rule`'s flows gives it before it runs, if it decides it: a
/// clock section the input does not supply skips it, and a faulty clock section or a faulty
/// timeline fails it, unless the static environment settles every flow they order, so that
/// no order of the events could change the verdict (S-A-35; Quarry's
/// `clock_feeds_settled` and `flows_settled`). The timeline is admitted here, on the first
/// rule that orders items.
fn order_outcome(scan: &Scan<'_>, state: &ScanState<'_>, rule: usize) -> Option<RuleOutcome> {
    let reads = &scan.policy.rule_reads()[rule];
    if !reads.timeline {
        return None;
    }
    if reads.clocked() {
        let mut outcome = None;
        for section in clock_sections(scan, reads) {
            match state.input.sections.get(section) {
                Some(Part::Invalid(reason)) => {
                    outcome = Some(RuleOutcome::Failed(Fault::invalid_input(reason.as_str())));
                    break;
                }
                Some(Part::Failed(fault)) => {
                    outcome = Some(RuleOutcome::Failed(fault.clone()));
                    break;
                }
                Some(Part::Absent) | None => outcome = Some(RuleOutcome::Skipped),
                Some(Part::Present(_)) => {}
            }
        }
        if outcome.is_some() && !state.orders_settled(rule, true) {
            return outcome;
        }
    }
    if let Some(fault) = state.input.timeline().fault()
        && !state.orders_settled(rule, false)
    {
        return Some(RuleOutcome::Failed(fault));
    }
    None
}
