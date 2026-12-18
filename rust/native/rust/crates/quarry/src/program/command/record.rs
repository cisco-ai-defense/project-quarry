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

//! One scanned file's result, as the CLI reports it: the fields of `ScanResult` the outputs
//! read (S-G-2, S-G-9 to S-G-12), projected from the engine's report, and a batch file's
//! conversations merged into one (S-G-54).

#[cfg(test)]
use crate::foundation::failure_type::FailureType;
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::engine::report::{ModelUsageSummary, compatibility_category};
use crate::engine::{ScanReport, UsageRecord, Verdict};
use crate::eval::Step;
use crate::eval::evidence::{Evidence, MAX_WITNESS_STEPS, ModelEvidence};
use crate::eval::span::Ids;
use crate::services::effect::UsageCount;

use super::out::Out;

/// A rule's explanation as every output reads it: `RuleEvidence.to_dict()` (S-G-37), which
/// a scan's record and a Python `ScanResult` both give.
#[derive(Clone, Debug)]
pub struct Explained {
    /// The rule's name, `conv_<i>:<rule>` in a batch.
    pub rule_name: String,
    /// Whether it matched.
    pub matched: bool,
    /// `RuleEvidence.to_dict()`.
    pub out: Out,
}

impl Explained {
    /// This explanation under `name`, its `rule_name` key included.
    fn renamed(mut self, name: String) -> Explained {
        if let Out::Map(fields) = &mut self.out
            && let Some((_, value)) = fields.iter_mut().find(|(key, _)| key == "rule_name")
        {
            *value = Out::Str(name.clone());
        }
        self.rule_name = name;
        self
    }
}

/// A rule's explanation in the record (S-G-36, S-G-37).
#[derive(Clone, Debug)]
struct Explanation {
    /// The rule's name, `conv_<i>:<rule>` in a batch.
    pub rule_name: String,
    /// Whether it matched.
    pub matched: bool,
    /// Whether the condition held with an empty collection.
    pub empty_collection: bool,
    /// The match's witness.
    pub witness: Vec<Step>,
    /// The captured value, redacted.
    pub captured: Option<Arc<str>>,
    /// The atoms and model results.
    pub evidence: Evidence,
}

/// One scanned file's result.
#[derive(Clone, Debug, Default)]
pub struct FileResult {
    /// The file.
    pub file: String,
    /// `rule_matches`.
    pub rule_matches: Vec<String>,
    /// `scan_time`.
    pub scan_time: f64,
    /// `error`.
    pub error: Option<String>,
    /// `validation_error`.
    pub validation_error: Option<String>,
    /// `error_code`.
    pub error_code: Option<String>,
    /// Stable category of a scan-level error when the Rust code is less specific.
    pub error_category: Option<&'static str>,
    /// Number of submitted conversations in a batch file.
    pub batch_size: Option<usize>,
    /// A caller's serialized stable failure records.
    failures: Option<Vec<Out>>,
    /// Whether an externally produced scan truncated its input.
    pub was_truncated: bool,
    /// Details for truncation in an externally produced scan.
    pub truncation_info: Option<Out>,
    /// `evaluation_errors`, in selection order.
    pub evaluation_errors: Vec<(String, String)>,
    /// `evaluation_error_types`.
    pub evaluation_error_types: Vec<(String, String)>,
    /// `evaluation_warnings`, which only a host-built result sets (S-G-15).
    pub evaluation_warnings: Vec<String>,
    /// `timed_out_rules`.
    pub timed_out_rules: Vec<String>,
    /// `skipped_rules`.
    pub skipped_rules: Vec<String>,
    /// `matched_children` (S-G-34): each member as `CompositionMember.to_dict()` writes it.
    pub matched_children: Vec<(String, Vec<Out>)>,
    /// `rule_timings`, seconds by rule.
    pub rule_timings: Vec<(String, f64)>,
    /// `outputs`: each matched rule's collection, as `to_dict()` writes it.
    pub outputs: Vec<(String, Out)>,
    /// `model_usage`.
    pub model_usage: Vec<(String, UsageRecord)>,
    /// Physical attempt counts, including retries.
    pub model_usage_summary: ModelUsageSummary,
    /// `models_called`.
    pub models_called: Vec<String>,
    /// `explanations`.
    pub explanations: Vec<Explained>,
}

/// A `model_usage` entry as `UsageRecord`'s fields write it, each missing count 0.
fn usage_from_json(record: &Out) -> UsageRecord {
    let count = |key: &str| match record.get(key) {
        Some(Out::Int(value)) => u64::try_from(*value).unwrap_or(0).into(),
        Some(Out::WideInt(value)) => UsageCount::from_exact(value.clone()).unwrap_or_default(),
        _ => UsageCount::default(),
    };
    UsageRecord {
        calls: count("calls").as_u64().unwrap_or_default(),
        input_tokens: count("input_tokens"),
        output_tokens: count("output_tokens"),
        provider_cache_read_input_tokens: count("provider_cache_read_input_tokens"),
        provider_cache_write_input_tokens: count("provider_cache_write_input_tokens"),
        quarry_cache_hits: count("quarry_cache_hits").as_u64().unwrap_or_default(),
        quarry_cached_input_tokens: count("quarry_cached_input_tokens"),
        quarry_cached_output_tokens: count("quarry_cached_output_tokens"),
        ..UsageRecord::default()
    }
}

/// A composed rule's member as `CompositionMember.to_dict()` writes it.
fn member(member: &crate::load::compiled::Member) -> Out {
    Out::Map(vec![
        ("rule".to_owned(), Out::str(&member.name)),
        ("group".to_owned(), Out::str(&member.group)),
        (
            "metadata".to_owned(),
            Out::Map(
                member
                    .metadata
                    .iter()
                    .map(|(key, value)| (key.clone(), Out::str(value)))
                    .collect(),
            ),
        ),
    ])
}

/// `explanations` as a Python `ScanResult` gives them, each `RuleEvidence.to_dict()`.
fn explanations_from_json(value: &Out) -> Result<Vec<Explained>, String> {
    match value {
        Out::Null => Ok(Vec::new()),
        Out::List(items) => Ok(items
            .iter()
            .map(|item| Explained {
                rule_name: item
                    .get("rule_name")
                    .and_then(Out::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                matched: matches!(item.get("matched"), Some(Out::Bool(true))),
                out: item.clone(),
            })
            .collect()),
        _ => Err("explanations must be a list".to_owned()),
    }
}

impl FileResult {
    /// The result of a file that could not be scanned: `error` and its type.
    pub fn failed(file: &str, scan_time: f64, error: String, code: &str) -> FileResult {
        FileResult {
            file: file.to_owned(),
            scan_time,
            error: Some(error),
            error_code: Some(code.to_owned()),
            ..FileResult::default()
        }
    }

    /// The invalid result of input rejected before any rule ran (S-G-9).
    pub fn invalid(file: &str, reason: String, code: Option<&str>) -> FileResult {
        FileResult {
            file: file.to_owned(),
            error: Some(format!("Conversation validation error: {reason}")),
            validation_error: Some(reason),
            error_code: code.map(str::to_owned),
            ..FileResult::default()
        }
    }

    /// The result a Python `ScanResult` holds, as `quarry.cli.format_results` writes its
    /// fields: each output and explanation as its `to_dict()`, usage by field.
    ///
    /// # Errors
    ///
    /// A field missing or of another type.
    #[expect(
        clippy::too_many_lines,
        reason = "each field is decoded in report order"
    )]
    pub fn from_json(value: &Out) -> Result<FileResult, String> {
        let field = |name: &str| value.get(name).unwrap_or(&Out::Null);
        let text = |name: &str| -> Result<Option<String>, String> {
            match field(name) {
                Out::Null => Ok(None),
                Out::Str(text) => Ok(Some(text.clone())),
                _ => Err(format!("{name} must be a string or None")),
            }
        };
        let names = |name: &str| -> Result<Vec<String>, String> {
            match field(name) {
                Out::Null => Ok(Vec::new()),
                Out::List(items) => items
                    .iter()
                    .map(|item| {
                        item.as_str()
                            .map(str::to_owned)
                            .ok_or_else(|| format!("{name} must hold strings"))
                    })
                    .collect(),
                _ => Err(format!("{name} must be a list")),
            }
        };
        let pairs = |name: &str| -> Result<Vec<(String, String)>, String> {
            match field(name) {
                Out::Null => Ok(Vec::new()),
                Out::Map(map) => map
                    .iter()
                    .map(|(key, item)| {
                        item.as_str()
                            .map(|item| (key.clone(), item.to_owned()))
                            .ok_or_else(|| format!("{name} must map to strings"))
                    })
                    .collect(),
                _ => Err(format!("{name} must be a dict")),
            }
        };
        let object = |name: &str| -> Result<Vec<(String, Out)>, String> {
            match field(name) {
                Out::Null => Ok(Vec::new()),
                Out::Map(map) => Ok(map.clone()),
                _ => Err(format!("{name} must be a dict")),
            }
        };
        let mut rule_timings = Vec::new();
        for (name, seconds) in object("rule_timings")? {
            let seconds = seconds
                .as_f64()
                .ok_or_else(|| "rule_timings must map to numbers".to_owned())?;
            rule_timings.push((name, seconds));
        }
        let model_usage = object("model_usage")?
            .into_iter()
            .map(|(alias, record)| (alias, usage_from_json(&record)))
            .collect();
        let matched_children = object("matched_children")?
            .into_iter()
            .map(|(name, members)| match members {
                Out::List(members) => Ok((name, members)),
                _ => Err("matched_children must map to lists".to_owned()),
            })
            .collect::<Result<_, String>>()?;
        let explanations = explanations_from_json(field("explanations"))?;
        let failures = match field("failures") {
            Out::Null => None,
            Out::List(failures) => Some(failures.clone()),
            _ => return Err("failures must be a list".to_owned()),
        };
        let model_usage_summary = if field("model_usage_summary").is_null() {
            ModelUsageSummary::default()
        } else {
            serde_json::from_str(&field("model_usage_summary").compact())
                .map_err(|err| err.to_string())?
        };
        let batch_size = match field("batch_size") {
            Out::Null => None,
            Out::Int(size) => Some(usize::try_from(*size).map_err(|err| err.to_string())?),
            _ => return Err("batch_size must be an unsigned count or None".to_owned()),
        };
        Ok(FileResult {
            file: text("file")?.unwrap_or_else(|| "None".to_owned()),
            rule_matches: names("rule_matches")?,
            scan_time: field("scan_time").as_f64().unwrap_or(0.0),
            error: text("error")?,
            validation_error: text("validation_error")?,
            error_code: text("error_code")?,
            error_category: None,
            batch_size,
            failures,
            was_truncated: matches!(field("was_truncated"), Out::Bool(true)),
            truncation_info: (!field("truncation_info").is_null())
                .then(|| field("truncation_info").clone()),
            evaluation_errors: pairs("evaluation_errors")?,
            evaluation_error_types: pairs("evaluation_error_types")?,
            evaluation_warnings: names("evaluation_warnings")?,
            timed_out_rules: names("timed_out_rules")?,
            skipped_rules: names("skipped_rules")?,
            matched_children,
            rule_timings,
            outputs: object("outputs")?,
            model_usage,
            model_usage_summary,
            models_called: names("models_called")?,
            explanations,
        })
    }

    /// The result of `report`.
    pub fn of(file: &str, report: &ScanReport) -> FileResult {
        if let Some(reason) = &report.validation_error {
            let mut invalid = FileResult::invalid(file, reason.clone(), None);
            // An invalid scan's own failure, such as unbound parameters, gives its error and
            // type.
            if let Some(failure) = &report.error {
                invalid.error = Some(failure.message.clone());
                invalid.error_code = Some(failure.code.to_owned());
            }
            return invalid;
        }
        let mut result = FileResult {
            file: file.to_owned(),
            scan_time: report.scan_time,
            error_category: report.error_category,
            model_usage: report
                .model_usage
                .iter()
                .filter(|(_, usage)| usage.has_reported_usage())
                .map(|(alias, usage)| (alias.clone(), usage.clone()))
                .collect(),
            models_called: report.models_called.clone(),
            model_usage_summary: report.model_usage_summary.clone(),
            ..FileResult::default()
        };
        if let Some(failure) = &report.error {
            result.error = Some(failure.message.clone());
            result.error_code = Some(failure.code.to_owned());
        }
        let mut ids = Ids::default();
        for rule in &report.rules {
            match &rule.verdict {
                Verdict::Match => {
                    result.rule_matches.push(rule.name.clone());
                    result.rule_timings.push((rule.name.clone(), rule.seconds));
                    if let Some(output) = &rule.output {
                        result.outputs.push((
                            rule.name.clone(),
                            collection(&output.to_wire_json(&mut ids)),
                        ));
                    }
                }
                Verdict::NoMatch => result.rule_timings.push((rule.name.clone(), rule.seconds)),
                Verdict::Skipped => result.skipped_rules.push(rule.name.clone()),
                Verdict::Failed { .. } => {}
            }
            if let Some((kind, message)) = rule.failure() {
                if kind == "rule_timeout" {
                    result.timed_out_rules.push(rule.name.clone());
                } else {
                    result
                        .evaluation_errors
                        .push((rule.name.clone(), message.to_owned()));
                    result
                        .evaluation_error_types
                        .push((rule.name.clone(), kind.to_owned()));
                }
            }
            if let Some(members) = &rule.children {
                result
                    .matched_children
                    .push((rule.name.clone(), members.iter().map(member).collect()));
            }
            if let Some(evidence) = &rule.evidence {
                let explanation = Explanation {
                    rule_name: rule.name.clone(),
                    matched: rule.verdict == Verdict::Match,
                    empty_collection: rule.empty_collection,
                    witness: rule.witness.clone(),
                    captured: rule.captured.clone(),
                    evidence: evidence.clone(),
                };
                result.explanations.push(Explained {
                    rule_name: explanation.rule_name.clone(),
                    matched: explanation.matched,
                    out: explanation.to_out(),
                });
            }
        }
        result
    }

    /// `completion_state` (S-G-9).
    pub fn completion_state(&self) -> &'static str {
        if self.validation_error.is_some() {
            "invalid"
        } else if self.error.is_some()
            || !self.timed_out_rules.is_empty()
            || !self.skipped_rules.is_empty()
            || !self.evaluation_errors.is_empty()
            || !self.evaluation_warnings.is_empty()
            || self.was_truncated
        {
            "incomplete"
        } else {
            "complete"
        }
    }

    /// `is_complete`.
    pub fn is_complete(&self) -> bool {
        self.completion_state() == "complete"
    }

    /// The OSS category records in completion-signal order.
    pub fn failure_records(&self) -> Vec<Out> {
        if let Some(failures) = &self.failures {
            return failures.clone();
        }
        let mut failures = Vec::new();
        let mut add = |category: &str, rule: Option<&str>| {
            let mut record = vec![("category".to_owned(), Out::str(category))];
            if let Some(rule) = rule {
                record.push(("rule_name".to_owned(), Out::str(rule)));
            }
            failures.push(Out::Map(record));
        };
        if self.validation_error.is_some() {
            add("invalid_input", None);
        } else if self.error.is_some()
            && !(self.batch_size.is_some() && self.error_category == Some("invalid_input"))
        {
            let category = self
                .error_category
                .or_else(|| self.error_code.as_deref().and_then(compatibility_category));
            add(category.unwrap_or("unknown"), None);
        }
        for (name, _) in &self.evaluation_errors {
            add(
                compatibility_category(self.error_type(name)).unwrap_or("evaluation"),
                Some(name),
            );
        }
        for name in &self.timed_out_rules {
            add("timeout", Some(name));
        }
        for name in &self.skipped_rules {
            add("skipped", Some(name));
        }
        if self.was_truncated {
            add("truncated_input", None);
        }
        if !self.evaluation_warnings.is_empty() {
            add("evaluation_limit", None);
        }
        failures
    }

    /// `scan_error_type` (S-G-11).
    pub fn scan_error_type(&self) -> Option<String> {
        // An empty `error_code` is no code, as Python's `or` reads it.
        let code = |fallback: &str| {
            self.error_code
                .clone()
                .filter(|code| !code.is_empty())
                .unwrap_or_else(|| fallback.to_owned())
        };
        if self.validation_error.is_some() {
            return Some(code("invalid_input"));
        }
        let failed_rule = !self.timed_out_rules.is_empty()
            || !self.skipped_rules.is_empty()
            || !self.evaluation_errors.is_empty();
        if self.error.is_some() && !failed_rule {
            return Some(code("scan_error"));
        }
        None
    }

    /// `failure_types` (S-G-10): each timed-out rule, then each skipped rule, then each
    /// failed rule with its type, `internal` when it has none; a later entry for a rule
    /// replaces its type in place.
    pub fn failure_types(&self) -> Vec<(String, String)> {
        let mut types: Vec<(String, String)> = Vec::new();
        let mut set = |rule: &str, kind: &str| match types.iter_mut().find(|(name, _)| name == rule)
        {
            Some(entry) => kind.clone_into(&mut entry.1),
            None => types.push((rule.to_owned(), kind.to_owned())),
        };
        for rule in &self.timed_out_rules {
            set(rule, "rule_timeout");
        }
        for rule in &self.skipped_rules {
            set(rule, "rule_skipped");
        }
        for (rule, _) in &self.evaluation_errors {
            set(rule, self.error_type(rule));
        }
        types
    }

    /// The type of failed rule `rule`: its `evaluation_error_types` entry, else `internal`
    /// (S-G-10).
    fn error_type(&self, rule: &str) -> &str {
        self.evaluation_error_types
            .iter()
            .find(|(name, _)| name == rule)
            .map_or("internal", |(_, kind)| kind.as_str())
    }

    /// The human report's lines under `[INVALID]` or `[INCOMPLETE]`: `completion_issues`
    /// (S-G-12) with `rule evaluation failed: <rules>` written out as one line per failed
    /// rule, `<rule> (<type>): <message>`.
    pub fn report_issues(&self) -> Vec<String> {
        let mut issues = Vec::new();
        if let Some(reason) = &self.validation_error {
            issues.push(format!("invalid conversation: {reason}"));
        } else if !self.evaluation_errors.is_empty() {
            for (rule, message) in &self.evaluation_errors {
                issues.push(format!("{rule} ({}): {message}", self.error_type(rule)));
            }
        } else if let Some(error) = &self.error {
            issues.push(error.clone());
        }
        if !self.timed_out_rules.is_empty() {
            issues.push(format!(
                "rules timed out: {}",
                self.timed_out_rules.join(", ")
            ));
        }
        if !self.skipped_rules.is_empty() {
            issues.push(format!("rules skipped: {}", self.skipped_rules.join(", ")));
        }
        if !self.evaluation_warnings.is_empty() {
            issues.push("evaluation was limited".to_owned());
        }
        issues
    }

    /// The output of `rule`.
    pub fn output(&self, rule: &str) -> Option<&Out> {
        self.outputs
            .iter()
            .find(|(name, _)| name == rule)
            .map(|(_, output)| output)
    }

    /// The explanation of `rule`.
    pub fn explanation(&self, rule: &str) -> Option<&Explained> {
        self.explanations
            .iter()
            .find(|explanation| explanation.rule_name == rule)
    }
}

/// A conversation of a batch: its result, or the failure that stopped its scan.
pub enum Conversation {
    /// Its result.
    Scanned(Box<FileResult>),
    /// Its scan's failure, as the exception's `str()` and its type.
    Failed(String, &'static str),
}

/// A batch file's conversations' results merged into one, each labelled `conv_<i>`
/// (S-G-54); an empty batch is invalid.
#[expect(
    clippy::too_many_lines,
    reason = "each field of the merged result in S-G-54's order"
)]
pub fn merged(
    file: &str,
    conversations: Vec<Conversation>,
    scan_time: f64,
    batch_size: usize,
) -> FileResult {
    if conversations.is_empty() {
        return FileResult {
            file: file.to_owned(),
            validation_error: Some("Batch must contain at least one conversation".to_owned()),
            batch_size: Some(batch_size),
            ..FileResult::default()
        };
    }
    let mut merged = FileResult {
        file: file.to_owned(),
        scan_time,
        batch_size: Some(batch_size),
        ..FileResult::default()
    };
    let mut errors: Vec<String> = Vec::new();
    let mut has_summary_error = false;
    let mut timings: Vec<(String, Vec<f64>)> = Vec::new();
    let mut usages: BTreeMap<String, UsageRecord> = BTreeMap::new();
    let mut models = std::collections::BTreeSet::new();
    for (at, conversation) in conversations.into_iter().enumerate() {
        let number = at + 1;
        let label = format!("conv_{number}");
        let result = match conversation {
            Conversation::Failed(message, code) => {
                errors.push(format!("Conversation {number}: {message}"));
                has_summary_error = true;
                merged.evaluation_errors.push((label.clone(), message));
                merged
                    .evaluation_error_types
                    .push((label.clone(), code.to_owned()));
                continue;
            }
            Conversation::Scanned(result) => result,
        };
        let prefixed = |name: &str| format!("{label}:{name}");
        merged
            .rule_matches
            .extend(result.rule_matches.iter().map(|name| prefixed(name)));
        merged
            .explanations
            .extend(result.explanations.iter().cloned().map(|explanation| {
                let name = prefixed(&explanation.rule_name);
                explanation.renamed(name)
            }));
        for (name, output) in &result.outputs {
            merged
                .outputs
                .push((prefixed(name), labelled_ids(output, &label)));
        }
        merged.matched_children.extend(
            result
                .matched_children
                .iter()
                .map(|(name, members)| (prefixed(name), members.clone())),
        );
        for (alias, record) in &result.model_usage {
            usages.entry(alias.clone()).or_default().merge(record);
        }
        merged
            .model_usage_summary
            .merge(&result.model_usage_summary);
        models.extend(result.models_called.iter().cloned());
        for (name, seconds) in &result.rule_timings {
            match timings.iter_mut().find(|(rule, _)| rule == name) {
                Some((_, times)) => times.push(*seconds),
                None => timings.push((name.clone(), vec![*seconds])),
            }
        }
        if let Some(kind) = result.scan_error_type() {
            let message = match &result.validation_error {
                Some(reason) => format!("invalid conversation: {reason}"),
                None => result.error.clone().unwrap_or_default(),
            };
            merged.evaluation_errors.push((label.clone(), message));
            merged.evaluation_error_types.push((label.clone(), kind));
        }
        for (name, message) in &result.evaluation_errors {
            merged
                .evaluation_errors
                .push((prefixed(name), message.clone()));
        }
        for (name, kind) in &result.evaluation_error_types {
            merged
                .evaluation_error_types
                .push((prefixed(name), kind.clone()));
        }
        merged
            .skipped_rules
            .extend(result.skipped_rules.iter().map(|name| prefixed(name)));
        if let Some(error) = &result.error {
            errors.push(format!("Conversation {number}: {error}"));
            has_summary_error |= result.validation_error.is_none();
        }
        for rule in &result.timed_out_rules {
            merged.timed_out_rules.push(prefixed(rule));
            errors.push(format!(
                "Conversation {number}: Rule '{rule}' exceeded its deadline"
            ));
            has_summary_error = true;
        }
    }
    if !errors.is_empty() {
        merged.error = Some(errors.join("; "));
        if !has_summary_error {
            merged.error_category = Some("invalid_input");
        }
    }
    merged.rule_timings = timings
        .into_iter()
        .map(|(name, times)| {
            #[expect(
                clippy::cast_precision_loss,
                reason = "a batch holds far fewer than 2^52 conversations"
            )]
            let mean = times.iter().sum::<f64>() / times.len() as f64;
            (name, mean)
        })
        .collect();
    merged.model_usage = usages.into_iter().collect();
    merged.models_called = models.into_iter().collect();
    merged
}

/// A span dict's keys in the order `Span.to_dict()` writes them (S-G-18).
const SPAN_KEYS: [&str; 16] = [
    "position",
    "field",
    "start",
    "end",
    "end_position",
    "end_field",
    "score",
    "precision",
    "label",
    "found_in",
    "source",
    "message_index",
    "end_message_index",
    "source_ranges",
    "source_unmapped",
    "source_parts",
];

/// A collection's `to_dict()` keys in the order Python writes them.
fn collection(value: &serde_json::Value) -> Out {
    let items = value["items"].as_array().map_or_else(Vec::new, |items| {
        items
            .iter()
            .map(|item| {
                Out::Map(vec![
                    ("item_id".into(), Out::json(&item["item_id"])),
                    ("value".into(), ordered(&item["value"], &SPAN_KEYS)),
                ])
            })
            .collect()
    });
    Out::Map(vec![
        ("type".into(), Out::json(&value["type"])),
        ("category".into(), Out::json(&value["category"])),
        (
            "source".into(),
            ordered(&value["source"], &["kind", "name", "run_id"]),
        ),
        ("items".into(), Out::List(items)),
    ])
}

/// `value`'s keys named in `keys` first, in that order, then the rest.
fn ordered(value: &serde_json::Value, keys: &[&str]) -> Out {
    let Some(map) = value.as_object() else {
        return Out::json(value);
    };
    let mut entries: Vec<(String, Out)> = keys
        .iter()
        .filter_map(|key| {
            map.get(*key)
                .map(|item| ((*key).to_owned(), Out::json(item)))
        })
        .collect();
    entries.extend(
        map.iter()
            .filter(|(key, _)| !keys.contains(&key.as_str()))
            .map(|(key, item)| (key.clone(), Out::json(item))),
    );
    Out::Map(entries)
}

/// A conversation's collection with its run and item ids prefixed by its label, which keeps
/// them unique across the merged result (S-G-19).
fn labelled_ids(output: &Out, label: &str) -> Out {
    let Out::Map(entries) = output else {
        return output.clone();
    };
    let relabel = |id: &Out| match id {
        Out::Str(id) => Out::Str(format!("{label}:{id}")),
        other => other.clone(),
    };
    Out::Map(
        entries
            .iter()
            .map(|(key, value)| {
                let value = match (key.as_str(), value) {
                    ("source", Out::Map(source)) => Out::Map(
                        source
                            .iter()
                            .map(|(key, value)| {
                                let value = if key == "run_id" {
                                    relabel(value)
                                } else {
                                    value.clone()
                                };
                                (key.clone(), value)
                            })
                            .collect(),
                    ),
                    ("items", Out::List(items)) => Out::List(
                        items
                            .iter()
                            .map(|item| match item {
                                Out::Map(fields) => Out::Map(
                                    fields
                                        .iter()
                                        .map(|(key, value)| {
                                            let value = if key == "item_id" {
                                                relabel(value)
                                            } else {
                                                value.clone()
                                            };
                                            (key.clone(), value)
                                        })
                                        .collect(),
                                ),
                                other => other.clone(),
                            })
                            .collect(),
                    ),
                    _ => value.clone(),
                };
                (key.clone(), value)
            })
            .collect(),
    )
}

impl Explanation {
    /// `RuleEvidence.to_dict()` (S-G-37).
    #[expect(
        clippy::too_many_lines,
        reason = "RuleEvidence.to_dict()'s keys, one after another"
    )]
    fn to_out(&self) -> Out {
        let witness = self
            .witness
            .iter()
            .take(MAX_WITNESS_STEPS)
            .map(step)
            .collect();
        let atoms = self
            .evidence
            .atoms
            .iter()
            .map(|atom| {
                let mut fields = vec![
                    ("atom".to_owned(), Out::str(&atom.description)),
                    ("status".to_owned(), Out::str(atom.status)),
                    ("reason".to_owned(), Out::opt_str(atom.reason)),
                    ("cost".to_owned(), Out::str(atom.cost)),
                    (
                        "true_positions".to_owned(),
                        Out::List(
                            atom.true_positions
                                .iter()
                                .map(|&at| Out::size(at))
                                .collect(),
                        ),
                    ),
                    (
                        "false_positions".to_owned(),
                        Out::List(
                            atom.false_positions
                                .iter()
                                .map(|&at| Out::size(at))
                                .collect(),
                        ),
                    ),
                    (
                        "omitted_positions".to_owned(),
                        Out::size(atom.omitted_positions),
                    ),
                    (
                        "excerpts".to_owned(),
                        Out::List(
                            atom.excerpts
                                .iter()
                                .map(|(position, text)| {
                                    Out::Map(vec![
                                        ("position".into(), Out::size(*position)),
                                        ("excerpt".into(), Out::str(text)),
                                    ])
                                })
                                .collect(),
                        ),
                    ),
                    (
                        "candidate_events".to_owned(),
                        Out::size(atom.candidate_events),
                    ),
                    ("explored".to_owned(), Out::Bool(atom.explored)),
                    ("note".to_owned(), Out::opt_str(atom.note.as_deref())),
                    (
                        "source_nodes".to_owned(),
                        Out::strs(atom.source_nodes.iter().map(|index| format!("n{index}"))),
                    ),
                    (
                        "model_results".to_owned(),
                        Out::List(atom.model_results.iter().map(model).collect()),
                    ),
                ];
                // Quarry writes `spans` only on an atom that has them.
                if let Some(spans) = &atom.spans {
                    fields.push((
                        "spans".to_owned(),
                        Out::List(spans.iter().map(|span| ordered(span, &SPAN_KEYS)).collect()),
                    ));
                }
                Out::Map(fields)
            })
            .collect();
        Out::Map(vec![
            ("rule_name".into(), Out::str(&self.rule_name)),
            ("matched".into(), Out::Bool(self.matched)),
            (
                "reason".into(),
                Out::opt_str(self.empty_collection.then_some("empty_collection")),
            ),
            ("witness".into(), Out::List(witness)),
            (
                "omitted_witness_steps".into(),
                Out::size(self.omitted_steps()),
            ),
            (
                "captured_value".into(),
                Out::opt_str(self.captured.as_deref()),
            ),
            ("formula_note".into(), Out::Null),
            (
                "model_results".into(),
                Out::List(self.evidence.model_results.iter().map(model).collect()),
            ),
            (
                "omitted_model_results".into(),
                Out::size(self.evidence.omitted_model_results),
            ),
            ("atoms".into(), Out::List(atoms)),
            (
                "omitted_atoms".into(),
                Out::size(self.evidence.omitted_atoms),
            ),
        ])
    }

    /// The witness steps past the first [`MAX_WITNESS_STEPS`].
    fn omitted_steps(&self) -> usize {
        self.witness.len().saturating_sub(MAX_WITNESS_STEPS)
    }
}

fn step(step: &Step) -> Out {
    let mut fields = vec![
        ("position".to_owned(), Out::size(step.position)),
        ("path".to_owned(), Out::str(&step.path)),
        ("kind".to_owned(), Out::str(step.kind)),
    ];
    if let Some(role) = &step.role {
        fields.push(("role".to_owned(), Out::str(&**role)));
    }
    if let Some(tool) = &step.tool_name {
        fields.push(("tool_name".to_owned(), Out::str(&**tool)));
    }
    if let Some(excerpt) = step.excerpt() {
        fields.push(("excerpt".to_owned(), Out::Str(excerpt)));
    }
    Out::Map(fields)
}

/// `ModelResultEvidence.to_dict()`: the fields the record does not carry hold their empty
/// values.
fn model(result: &ModelEvidence) -> Out {
    Out::Map(vec![
        ("operation".into(), Out::str(&result.operation)),
        ("models".into(), Out::strs(&result.models)),
        ("omitted_models".into(), Out::Int(0)),
        ("arguments".into(), Out::List(Vec::new())),
        ("omitted_arguments".into(), Out::Int(0)),
        (
            "expression_value".into(),
            Out::json(&result.expression_value),
        ),
        (
            "score_summary".into(),
            result
                .score_summary
                .as_ref()
                .map_or(Out::Null, |summary| Out::json(&summary.to_json())),
        ),
        ("operator".into(), Out::opt_str(result.operator)),
        ("threshold".into(), Out::json(&result.threshold)),
        ("matched".into(), Out::Bool(result.matched)),
        ("source_path".into(), Out::Null),
        (
            "input_span".into(),
            result
                .input_span
                .as_ref()
                .map_or(Out::Null, |span| Out::json(&span.to_json())),
        ),
        (
            "refusals".into(),
            Out::List(
                result
                    .refusals
                    .iter()
                    .map(|refusal| {
                        Out::Map(vec![
                            ("model".into(), Out::str(&refusal.model)),
                            ("operation".into(), Out::str(&refusal.operation)),
                            ("reason".into(), Out::str(refusal.reason)),
                            ("check".into(), Out::str(refusal.check)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}
#[cfg(test)]
mod tests {
    use crate::engine::RuleReport;
    use crate::foundation::fault::Fault;

    use super::*;

    #[test]
    fn the_cli_record_keeps_a_match_and_its_finder_fault() {
        let mut rule = RuleReport::of("P".to_owned(), Verdict::Match);
        rule.matched_finder_fault = Some(Fault::error(
            FailureType::InvalidOutput,
            "finder reply is malformed",
        ));
        let report = ScanReport {
            rules: vec![rule],
            ..ScanReport::default()
        };

        let result = FileResult::of("input.json", &report);

        assert_eq!(result.rule_matches, ["P"]);
        assert_eq!(
            result.evaluation_error_types,
            [("P".to_owned(), "invalid_output".to_owned())]
        );
        assert_eq!(result.completion_state(), "incomplete");
    }
}
