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

//! The scan report in its three formats: `json` and `csv` with the report fields and
//! the failure types of `ScanResult`, and the `human` report, which prints the same content as
//! plain text, each failed rule with its type (S-G-82, C-220).

use std::fmt::{self, Write as _};
use std::path::Path;

use crate::program::RuleInfo;

use super::out::{Csv, Out, python_float};
use super::record::{Explained, FileResult};

/// The JSON report: one object per file, in scan order.
pub fn json(results: &[FileResult]) -> Result<String, String> {
    let report = Out::List(results.iter().map(json_result).collect());
    if report.has_wide_integer() {
        return Err("Integer exceeds 64-bit range".to_owned());
    }
    Ok(report.pretty())
}

fn optional_map(entries: &[(String, String)]) -> Out {
    if entries.is_empty() {
        Out::Null
    } else {
        string_map(entries)
    }
}

fn string_map(entries: &[(String, String)]) -> Out {
    Out::Map(
        entries
            .iter()
            .map(|(key, value)| (key.clone(), Out::str(value)))
            .collect(),
    )
}

fn children_out(result: &FileResult) -> Out {
    Out::Map(
        result
            .matched_children
            .iter()
            .map(|(rule, members)| (rule.clone(), Out::List(members.clone())))
            .collect(),
    )
}

fn optional_list(items: &[String]) -> Out {
    if items.is_empty() {
        Out::Null
    } else {
        Out::strs(items)
    }
}

fn usage_out(result: &FileResult) -> Out {
    Out::Map(
        result
            .model_usage
            .iter()
            .map(|(alias, record)| {
                (
                    alias.clone(),
                    Out::Map(
                        record
                            .fields()
                            .into_iter()
                            .map(|(name, count)| {
                                let value = count
                                    .as_u64()
                                    .map_or_else(|| Out::WideInt(count.exact()), Out::count);
                                (name.to_owned(), value)
                            })
                            .collect(),
                    ),
                )
            })
            .collect(),
    )
}

fn timings_out(result: &FileResult) -> Out {
    let rules = result
        .rule_timings
        .iter()
        .map(|(name, seconds)| (name.clone(), Out::Float(*seconds)))
        .collect();
    Out::Map(vec![
        ("total_seconds".to_owned(), Out::Float(result.scan_time)),
        ("rules".to_owned(), Out::Map(rules)),
    ])
}

fn json_result(result: &FileResult) -> Out {
    let matches = result
        .rule_matches
        .iter()
        .map(|rule| {
            let mut entry = vec![("rule".to_owned(), Out::str(rule))];
            if let Some(output) = result.output(rule) {
                entry.push(("output".to_owned(), output.clone()));
            }
            Out::Map(entry)
        })
        .collect();
    let mut fields = vec![
        ("file".to_owned(), Out::str(&result.file)),
        ("matches".to_owned(), Out::List(matches)),
        ("scan_time".to_owned(), Out::Float(result.scan_time)),
        (
            "completion_state".to_owned(),
            Out::str(result.completion_state()),
        ),
        ("complete".to_owned(), Out::Bool(result.is_complete())),
        ("error".to_owned(), Out::opt_str(result.error.as_deref())),
        (
            "validation_error".to_owned(),
            Out::opt_str(result.validation_error.as_deref()),
        ),
        (
            "evaluation_errors".to_owned(),
            optional_map(&result.evaluation_errors),
        ),
        (
            "timed_out_rules".to_owned(),
            optional_list(&result.timed_out_rules),
        ),
        (
            "skipped_rules".to_owned(),
            optional_list(&result.skipped_rules),
        ),
        (
            "evaluation_warnings".to_owned(),
            optional_list(&result.evaluation_warnings),
        ),
        // The type fields, where `ScanResult.to_dict()` orders them, then the two derived
        // types (S-G-10, S-G-11).
        (
            "error_code".to_owned(),
            Out::opt_str(result.error_code.as_deref()),
        ),
        (
            "evaluation_error_types".to_owned(),
            optional_map(&result.evaluation_error_types),
        ),
        (
            "failure_types".to_owned(),
            string_map(&result.failure_types()),
        ),
        (
            "scan_error_type".to_owned(),
            Out::opt_str(result.scan_error_type()),
        ),
        ("model_usage".to_owned(), usage_out(result)),
        (
            "model_usage_summary".to_owned(),
            Out::json(&serde_json::json!(result.model_usage_summary)),
        ),
        ("failures".to_owned(), Out::List(result.failure_records())),
        (
            "batch_size".to_owned(),
            result.batch_size.map_or(Out::Null, Out::size),
        ),
        ("was_truncated".to_owned(), Out::Bool(result.was_truncated)),
        (
            "truncation_info".to_owned(),
            result.truncation_info.clone().unwrap_or(Out::Null),
        ),
        ("timings".to_owned(), timings_out(result)),
        ("models_called".to_owned(), Out::strs(&result.models_called)),
        ("matched_children".to_owned(), children_out(result)),
    ];
    if !result.explanations.is_empty() {
        fields.push((
            "explanations".to_owned(),
            Out::List(
                result
                    .explanations
                    .iter()
                    .map(|explanation| explanation.out.clone())
                    .collect(),
            ),
        ));
    }
    Out::Map(fields)
}

/// A result's CSV completion cells before `matched` and type cells after it (S-G-82).
fn result_cells(result: &FileResult) -> (Vec<String>, Vec<String>) {
    let compact = |value: Out| {
        if value.is_null() {
            String::new()
        } else {
            value.compact()
        }
    };
    let completion = vec![
        result.completion_state().to_owned(),
        result.validation_error.clone().unwrap_or_default(),
        compact(optional_map(&result.evaluation_errors)),
        compact(optional_list(&result.timed_out_rules)),
        compact(optional_list(&result.skipped_rules)),
        compact(optional_list(&result.evaluation_warnings)),
    ];
    let types = vec![
        result.error_code.clone().unwrap_or_default(),
        compact(optional_map(&result.evaluation_error_types)),
        compact(optional_map(&result.failure_types())),
        result.scan_error_type().unwrap_or_default(),
        if result.matched_children.is_empty() {
            String::new()
        } else {
            children_out(result).compact()
        },
    ];
    (completion, types)
}

/// The CSV report: a row per match, and with `--explain` a row per explained non-match; a
/// file with neither gets one row with no rule. The type columns and `matched_children`
/// follow `matched` (S-G-82).
pub fn csv(results: &[FileResult], explain: bool) -> String {
    let mut csv = Csv::default();
    csv.row([
        "file",
        "rule",
        "scan_time",
        "error",
        "captures",
        "output",
        "completion_state",
        "validation_error",
        "evaluation_errors",
        "timed_out_rules",
        "skipped_rules",
        "evaluation_warnings",
        "matched",
        "error_code",
        "evaluation_error_types",
        "failure_types",
        "scan_error_type",
        "matched_children",
    ]);
    for result in results {
        let (completion, types) = result_cells(result);
        let scan_time = python_float(result.scan_time);
        let error = result.error.clone().unwrap_or_default();
        let mut rows: Vec<(&str, bool)> = result
            .rule_matches
            .iter()
            .map(|rule| (rule.as_str(), true))
            .collect();
        if explain {
            rows.extend(
                result
                    .explanations
                    .iter()
                    .filter(|explanation| !explanation.matched)
                    .map(|explanation| (explanation.rule_name.as_str(), false)),
            );
        }
        for (rule, matched) in &rows {
            let captures = if explain {
                result
                    .explanation(rule)
                    .map_or_else(String::new, |explanation| explanation.out.compact())
            } else {
                String::new()
            };
            let output = if *matched {
                result.output(rule).map_or_else(String::new, Out::compact)
            } else {
                String::new()
            };
            let mut row = vec![
                result.file.clone(),
                (*rule).to_owned(),
                scan_time.clone(),
                error.clone(),
                captures,
                output,
            ];
            row.extend(completion.iter().cloned());
            row.push(matched.to_string());
            row.extend(types.iter().cloned());
            csv.row(row);
        }
        if rows.is_empty() {
            let mut row = vec![
                result.file.clone(),
                String::new(),
                scan_time.clone(),
                error,
                String::new(),
                String::new(),
            ];
            row.extend(completion.iter().cloned());
            row.push(String::new());
            row.extend(types.iter().cloned());
            csv.row(row);
        }
    }
    csv.into_text()
}

/// A tree of labels drawn with guide lines.
struct Tree {
    label: String,
    children: Vec<Tree>,
}

impl Tree {
    fn new(label: impl Into<String>) -> Tree {
        Tree {
            label: label.into(),
            children: Vec::new(),
        }
    }

    fn add(&mut self, label: impl Into<String>) -> &mut Tree {
        self.children.push(Tree::new(label));
        self.children.last_mut().expect("a child was just added")
    }

    fn push(&mut self, child: Tree) {
        self.children.push(child);
    }

    fn render(&self, indent: usize, text: &mut String) {
        let pad = " ".repeat(indent);
        let _ = writeln!(text, "{pad}{}", self.label);
        self.render_children(&pad, "", text);
    }

    fn render_children(&self, pad: &str, prefix: &str, text: &mut String) {
        for (at, child) in self.children.iter().enumerate() {
            let last = at + 1 == self.children.len();
            let (branch, continuation) = if last {
                ("└── ", "    ")
            } else {
                ("├── ", "│   ")
            };
            let _ = writeln!(text, "{pad}{prefix}{branch}{}", child.label);
            child.render_children(pad, &format!("{prefix}{continuation}"), text);
        }
    }
}

/// The lines of one atom (`AtomEvidence.to_dict()`), as `AtomEvidence.format_explain()`
/// writes them.
fn atom_lines(atom: &Out) -> (String, Vec<String>) {
    let positions = |key: &str| {
        list(atom, key)
            .iter()
            .map(python_out)
            .collect::<Vec<_>>()
            .join(", ")
    };
    let status = text(atom, "status").unwrap_or_default();
    let mut lines = Vec::new();
    if status == "unknown" {
        lines.push(format!(
            "unknown ({})",
            text(atom, "reason").unwrap_or("None")
        ));
    } else if status == "no_candidates" {
        lines.push("never applied -- nothing on this surface".to_owned());
    } else if !list(atom, "true_positions").is_empty() {
        lines.push(format!("true at {}", positions("true_positions")));
    } else if !list(atom, "false_positions").is_empty() {
        lines.push(format!("false at {}", positions("false_positions")));
    } else {
        lines.push(format!("{status}, with no timeline position to cite"));
    }
    if status == "unknown" && !list(atom, "false_positions").is_empty() {
        lines.push(format!("false at {}", positions("false_positions")));
    }
    let omitted = int(atom, "omitted_positions");
    if omitted > 0 {
        lines.push(format!("(+{omitted} more positions)"));
    }
    let candidates = int(atom, "candidate_events");
    let plural = if candidates == 1 { "" } else { "s" };
    lines.push(format!(
        "{candidates} candidate event{plural} on this surface"
    ));
    for excerpt in list(atom, "excerpts") {
        lines.push(format!(
            "[{}] \"{}\"",
            field(excerpt, "position").map_or_else(String::new, python_out),
            text(excerpt, "excerpt").unwrap_or_default()
        ));
    }
    for result in list(atom, "model_results") {
        lines.push(format!(
            "{}: {}",
            text(result, "operation").unwrap_or_default(),
            field(result, "expression_value").map_or_else(|| "None".to_owned(), python_out)
        ));
    }
    if let Some(note) = text(atom, "note") {
        lines.push(format!("note: {note}"));
    }
    (text(atom, "atom").unwrap_or_default().to_owned(), lines)
}

/// One rule's explanation: a match's support and model results, then each atom.
fn explanation_tree(explanation: &Explained, title: &str) -> Tree {
    let out = &explanation.out;
    let mut tree = Tree::new(title);
    if text(out, "reason") == Some("empty_collection") {
        tree.add("the condition held, but collect: kept nothing");
    }
    if let Some(captured) = text(out, "captured_value") {
        tree.add(format!("captured: \"{captured}\""));
    }
    let witness = list(out, "witness");
    if !witness.is_empty() {
        let support = tree.add("witness (load-bearing turns)");
        for step in witness {
            let mut label = format!(
                "[{}] {}",
                field(step, "position").map_or_else(String::new, python_out),
                text(step, "path").unwrap_or_default()
            );
            if let Some(excerpt) = text(step, "excerpt") {
                let _ = write!(label, ": \"{excerpt}\"");
            }
            support.add(label);
        }
        let omitted = int(out, "omitted_witness_steps");
        if omitted > 0 {
            support.add(format!("… {omitted} more"));
        }
    }
    let results = list(out, "model_results");
    if !results.is_empty() {
        let models = tree.add("model results");
        for result in results {
            let names: Vec<String> = list(result, "models").iter().map(python_out).collect();
            let mut label = format!(
                "{} ({}): {}",
                text(result, "operation").unwrap_or_default(),
                names.join(", "),
                field(result, "expression_value").map_or_else(|| "None".to_owned(), python_out)
            );
            if let Some(operator) = text(result, "operator") {
                let _ = write!(
                    label,
                    " {operator} {}",
                    field(result, "threshold").map_or_else(|| "None".to_owned(), python_out)
                );
            }
            models.add(label);
        }
    }
    for atom in list(out, "atoms") {
        let (heading, details) = atom_lines(atom);
        let node = tree.add(heading);
        for line in details {
            node.add(line);
        }
    }
    let omitted = int(out, "omitted_atoms");
    if omitted > 0 {
        tree.add(format!("… {omitted} more atoms"));
    }
    tree
}

/// The value of `key` in map `out`.
fn field<'o>(out: &'o Out, key: &str) -> Option<&'o Out> {
    match out {
        Out::Map(entries) => entries
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value),
        _ => None,
    }
}

/// The text of `key`, when it holds one.
fn text<'o>(out: &'o Out, key: &str) -> Option<&'o str> {
    match field(out, key) {
        Some(Out::Str(text)) => Some(text),
        _ => None,
    }
}

/// The items of `key`, none when it holds no list.
fn list<'o>(out: &'o Out, key: &str) -> &'o [Out] {
    match field(out, key) {
        Some(Out::List(items)) => items,
        _ => &[],
    }
}

/// The integer of `key`, 0 when it holds none.
fn int(out: &Out, key: &str) -> i128 {
    match field(out, key) {
        Some(Out::Int(int)) => *int,
        _ => 0,
    }
}

/// A value as Python's `str()` prints it.
fn python_out(value: &Out) -> String {
    match value {
        Out::Null => "None".to_owned(),
        Out::Bool(true) => "True".to_owned(),
        Out::Bool(false) => "False".to_owned(),
        Out::Int(int) => int.to_string(),
        Out::Float(float) => python_float(*float),
        Out::Str(text) => text.clone(),
        other => other.compact(),
    }
}

/// One collection, as a summary and, with `--explain`, its items.
fn output_tree(output: &Out, items: bool) -> Tree {
    let field = |name: &str| match output {
        Out::Map(entries) => entries
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.clone()),
        _ => None,
    };
    let kind = match field("type") {
        Some(Out::Str(kind)) => kind,
        _ => String::new(),
    };
    let category = match field("category") {
        Some(Out::Str(category)) => format!(" [{category}]"),
        _ => String::new(),
    };
    let listed = match field("items") {
        Some(Out::List(listed)) => listed,
        _ => Vec::new(),
    };
    let noun = if listed.len() == 1 { "item" } else { "items" };
    let mut tree = Tree::new(format!(
        "output: {kind}{category} ({} {noun})",
        listed.len()
    ));
    if items {
        for item in &listed {
            let value = match item {
                Out::Map(entries) => entries
                    .iter()
                    .find(|(key, _)| key == "value")
                    .map(|(_, value)| value.clone()),
                _ => None,
            };
            if let Some(value) = value {
                tree.add(span_line(&value).unwrap_or_else(|| value.compact()));
            }
        }
    }
    tree
}

/// A span item as its location and, when a model scored or labelled it, its score and label.
fn span_line(value: &Out) -> Option<String> {
    let Out::Map(entries) = value else {
        return None;
    };
    let get = |name: &str| {
        entries
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value)
    };
    let number = |name: &str| match get(name) {
        Some(Out::Int(value)) => Some(value.to_string()),
        _ => None,
    };
    let text = |name: &str| match get(name) {
        Some(Out::Str(value)) if !value.is_empty() => format!(" {value}"),
        _ => String::new(),
    };
    let position = number("position")?;
    let start = number("start")?;
    let end = number("end")?;
    let mut line = match number("end_position") {
        None => format!(
            "position {position}{}, characters {start}:{end}",
            text("field")
        ),
        Some(end_position) => format!(
            "position {position}{} character {start} to position {end_position}{} character {end}",
            text("field"),
            text("end_field")
        ),
    };
    if let Some(Out::Map(score)) = get("score")
        && let Some((_, Out::Float(value))) = score.iter().find(|(key, _)| key == "value")
    {
        let _ = write!(line, ", score {}", python_float(*value));
    }
    if let Some(Out::Str(label)) = get("label") {
        let _ = write!(line, ", label {label}");
    }
    Some(line)
}

/// What the human report reads besides the results.
pub struct Human<'a> {
    /// The loaded public rules.
    pub rules: &'a [RuleInfo],
    /// The number of rules the summary counts.
    pub total_rules: usize,
    /// `--show-timing`.
    pub show_timing: bool,
    /// `--explain`.
    pub explain: bool,
}

/// A usage counter that exceeds the report's range when summed across files.
#[derive(Debug)]
pub struct UsageOverflow<'a> {
    alias: &'a str,
    field: &'static str,
}

impl fmt::Display for UsageOverflow<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Model usage total for alias {:?} exceeds the maximum unsigned 64-bit count for {}",
            self.alias, self.field
        )
    }
}

impl std::error::Error for UsageOverflow<'_> {}

const USAGE_LABELS: [(&str, &str); 8] = [
    ("calls", "Requests sent"),
    ("input_tokens", "Input tokens"),
    (
        "provider_cache_read_input_tokens",
        "  of input, provider cache read",
    ),
    (
        "provider_cache_write_input_tokens",
        "  of input, provider cache write",
    ),
    ("output_tokens", "Output tokens"),
    ("quarry_cache_hits", "Quarry cache hits"),
    ("quarry_cached_input_tokens", "Quarry-cached input tokens"),
    ("quarry_cached_output_tokens", "Quarry-cached output tokens"),
];

/// A number with thousands separators.
fn grouped(digits: &str) -> String {
    let mut text = String::new();
    for (at, digit) in digits.chars().enumerate() {
        if at > 0 && (digits.len() - at).is_multiple_of(3) {
            text.push(',');
        }
        text.push(digit);
    }
    text
}

impl Human<'_> {
    /// The human report.
    ///
    /// # Errors
    /// A model usage total across files exceeds `u64::MAX` in a checked report.
    pub fn render<'a>(
        &self,
        results: &'a [FileResult],
        checked: bool,
    ) -> Result<String, UsageOverflow<'a>> {
        let mut text = String::new();
        let matches: usize = results.iter().map(|result| result.rule_matches.len()).sum();
        let with_matches = results
            .iter()
            .filter(|result| !result.rule_matches.is_empty())
            .count();
        let incomplete = results
            .iter()
            .filter(|result| !result.is_complete())
            .count();
        let mut rows = vec![
            ("Total rules:", self.total_rules),
            ("Files scanned:", results.len()),
            ("Files with matches:", with_matches),
            ("Total rule matches:", matches),
        ];
        if incomplete > 0 {
            rows.push(("Invalid/incomplete files:", incomplete));
        }
        text.push_str("\nScan Summary\n");
        for (label, value) in rows {
            let _ = writeln!(text, "  {label:<26}{value}");
        }
        text.push('\n');
        Self::usage(results, checked, &mut text)?;
        if self.show_timing {
            timing(results, &mut text);
        }
        for result in results {
            self.result(result, &mut text);
        }
        Ok(text)
    }

    fn usage<'a>(
        results: &'a [FileResult],
        checked: bool,
        text: &mut String,
    ) -> Result<(), UsageOverflow<'a>> {
        let mut totals = std::collections::BTreeMap::<&str, _>::new();
        for result in results {
            for (alias, record) in &result.model_usage {
                let entry = totals
                    .entry(alias.as_str())
                    .or_insert_with(|| crate::engine::UsageRecord::default().fields());
                for ((_, total), (field, value)) in entry.iter_mut().zip(record.fields()) {
                    *total = total.plus(&value);
                    if checked && total.as_u64().is_none() {
                        return Err(UsageOverflow { alias, field });
                    }
                }
            }
        }
        let mut models: Vec<&str> = results
            .iter()
            .flat_map(|result| result.models_called.iter().map(String::as_str))
            .collect();
        models.sort_unstable();
        models.dedup();
        if totals.is_empty() && models.is_empty() {
            return Ok(());
        }
        text.push_str("Model Usage\n");
        let _ = write!(text, "  {:<34}", "");
        for alias in totals.keys() {
            let _ = write!(text, "{alias:>16}");
        }
        text.push('\n');
        for (name, label) in USAGE_LABELS {
            let _ = write!(text, "  {label:<34}");
            for fields in totals.values() {
                let value = fields
                    .iter()
                    .find(|(field, _)| *field == name)
                    .expect("each label belongs to a usage field");
                let _ = write!(text, "{:>16}", grouped(&value.1.to_string()));
            }
            text.push('\n');
        }
        let _ = writeln!(text, "\n  Models called: {}\n", models.join(", "));
        Ok(())
    }

    fn result(&self, result: &FileResult, text: &mut String) {
        if !result.is_complete() {
            let label = if result.completion_state() == "invalid" {
                "INVALID"
            } else {
                "INCOMPLETE"
            };
            let _ = writeln!(text, "[{label}] {}", result.file);
            for issue in result.report_issues() {
                let _ = writeln!(text, "  - {issue}");
            }
            if !result.rule_matches.is_empty() {
                let _ = writeln!(
                    text,
                    "  Partial matches (not an authoritative decision): {}",
                    result.rule_matches.join(", ")
                );
            }
            text.push('\n');
            return;
        }
        if !result.rule_matches.is_empty() {
            let _ = writeln!(
                text,
                "[MATCH] {} ({} matches)",
                result.file,
                result.rule_matches.len()
            );
            if result
                .rule_matches
                .iter()
                .any(|rule| rule.starts_with("conv_") && rule.contains(':'))
            {
                self.batch(result, text);
            } else {
                self.matches(result, text);
            }
            text.push('\n');
        }
        let non_matches: Vec<&Explained> = result
            .explanations
            .iter()
            .filter(|explanation| !explanation.matched)
            .collect();
        if self.explain && !non_matches.is_empty() {
            if result.rule_matches.is_empty() {
                let _ = writeln!(text, "[NO MATCH] {}", result.file);
            }
            for explanation in non_matches {
                let title = format!("[{}] why it did not match", explanation.rule_name);
                explanation_tree(explanation, &title).render(2, text);
            }
            text.push('\n');
        }
    }

    fn matches(&self, result: &FileResult, text: &mut String) {
        for name in &result.rule_matches {
            match self.rules.iter().find(|rule| &rule.name == name) {
                Some(rule) => {
                    let source = if rule.source.starts_with("inline:") {
                        String::new()
                    } else {
                        Path::new(&rule.source)
                            .file_name()
                            .map_or_else(String::new, |file| {
                                format!(" ({})", file.to_string_lossy())
                            })
                    };
                    let _ = writeln!(text, "  [{name}]{source}");
                    if let Some((_, description)) = rule
                        .metadata
                        .iter()
                        .find(|(key, _)| key == "description")
                        .filter(|(_, description)| !description.is_empty())
                    {
                        let _ = writeln!(text, "    description: {description}");
                    }
                    if self.explain
                        && let Some(explanation) = result.explanation(name)
                    {
                        explanation_tree(explanation, "Why it matched").render(4, text);
                    }
                }
                None => {
                    let _ = writeln!(text, "  [{name}]");
                }
            }
            if let Some(output) = result.output(name) {
                output_tree(output, self.explain).render(4, text);
            }
        }
    }

    fn batch(&self, result: &FileResult, text: &mut String) {
        let mut groups: Vec<(String, Vec<(String, String)>)> = Vec::new();
        for key in &result.rule_matches {
            let (group, rule) = match key.split_once(':') {
                Some((group, rule)) if group.starts_with("conv_") => {
                    (group.to_owned(), rule.to_owned())
                }
                _ => ("other".to_owned(), key.clone()),
            };
            match groups.iter_mut().find(|(name, _)| *name == group) {
                Some((_, rules)) => rules.push((rule, key.clone())),
                None => groups.push((group, vec![(rule, key.clone())])),
            }
        }
        groups.sort_by(|a, b| a.0.cmp(&b.0));
        for (group, rules) in groups {
            let mut tree = Tree::new(group);
            for (rule, key) in rules {
                let mut node = Tree::new(rule);
                if self.explain
                    && let Some(explanation) = result.explanation(&key)
                {
                    node.push(explanation_tree(explanation, "Why it matched"));
                }
                if let Some(output) = result.output(&key) {
                    node.push(output_tree(output, self.explain));
                }
                tree.push(node);
            }
            tree.render(2, text);
        }
    }
}

fn timing(results: &[FileResult], text: &mut String) {
    let mut timings: Vec<(String, Vec<f64>)> = Vec::new();
    for result in results {
        for (name, seconds) in &result.rule_timings {
            match timings.iter_mut().find(|(rule, _)| rule == name) {
                Some((_, times)) => times.push(*seconds),
                None => timings.push((name.clone(), vec![*seconds])),
            }
        }
    }
    if timings.is_empty() {
        return;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "a run scans far fewer than 2^52 files"
    )]
    let mut rows: Vec<(String, f64, f64, usize)> = timings
        .into_iter()
        .map(|(name, times)| {
            let mean = times.iter().sum::<f64>() / times.len() as f64;
            let max = times.iter().copied().fold(f64::MIN, f64::max);
            (name, mean, max, times.len())
        })
        .collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top = rows.first().map_or(1.0, |row| row.1);
    text.push_str("Rule Performance\n");
    let _ = writeln!(
        text,
        "  {:<35} {:>10} {:>10} {:>7}  Performance",
        "Rule", "Avg (ms)", "Max (ms)", "Calls"
    );
    for (name, mean, max, calls) in rows {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "the bar is at most 40 cells"
        )]
        let bar = if top > 0.0 {
            ((mean / top) * 40.0) as usize
        } else {
            0
        }
        .max(1);
        let _ = writeln!(
            text,
            "  {name:<35} {:>10.2} {:>10.2} {calls:>7}  {}",
            mean * 1000.0,
            max * 1000.0,
            "█".repeat(bar)
        );
    }
    text.push('\n');
}
