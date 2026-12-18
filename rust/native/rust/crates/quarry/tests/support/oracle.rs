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

//! Runs recorded engine cases and returns normalized results for comparison.
//!
//! The configuration subset the cases use is read here: `limits` (with `max_model_calls`),
//! `model_calls`, `inputs`, `texts`, `transforms` and the model aliases. A case runs through
//! the scan engine, under `sequential` dispatch unless its configuration sets `model_calls`,
//! as the contract's `calls:` counts are written. Models are a fake provider answering from
//! the case's `fake_models` entries that answer every request of an operation, or the
//! requests whose message contents contain an entry's `when_contains`; a keyed entry needs the
//! request rendering of the model operations, which is not ported, so its request fails as
//! `unsupported`. Each case's aliases name provider models of their own, so no case reads
//! another's calls from the result cache. The requests sent are reported as `fake_requests`
//! by alias, operation and message contents.

#![allow(dead_code, reason = "each includer uses part of the runner")]

use quarry::foundation::failure_type::FailureType;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(test)]
use quarry::config::{Configuration, yaml};
use quarry::engine::api::prepare as prepare_engine;
use quarry::engine::{ScanLimits, ScanOptions, Verdict};
#[cfg(test)]
use quarry::eval::effects::{Fake, Request};
use quarry::eval::span::Ids;
#[cfg(test)]
use quarry::eval::{Evaluation, Prepared, Scan, ScanState, prepare};
#[cfg(test)]
use quarry::extension::input::Adapted;
use quarry::foundation::fault::Fault;
use quarry::load::compiled::CompiledProgram;
use quarry::load::{
    ContentField, Environment, ErrorClass, Fact, Model, Section, Source, Version, load,
};
#[cfg(test)]
use quarry::program::{Profile, Program};
#[cfg(test)]
use quarry::services::cache::{Bounds, Cache};
use quarry::services::call::{Call, Payload};
use quarry::services::effect::{
    Alias, Answering, Mode, ModelCalls, Provider, Reply, Services, Transport, Usage,
};

#[cfg(test)]
use quarry::services::conversation::Input;
use quarry::services::conversation::Limits;

#[cfg(test)]
use quarry::services::stop::StopView;
use quarry::services::value::Value;

use quarry::services::json::Json;

#[cfg(test)]
use quarry::services::work;
use serde_json::{Map, Value as J, json};

/// The repository root, which a case's rule paths are relative to.
pub fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../..")
        .canonicalize()
        .expect("the repository root exists")
}

/// The `_meta` line of a result file.
pub fn meta() -> J {
    json!({"_meta": {"engine": "rust", "version": env!("CARGO_PKG_VERSION")}})
}

/// Runs one case line.
pub fn run_line(line: &str) -> J {
    // The case's fields, read with each unpaired surrogate escape as U+FFFD, which serde_json
    // refuses; the conversation itself is read from the exact line (`conversation`).
    let case: J =
        serde_json::from_str(&without_lone_surrogates(line)).expect("a case line is JSON");
    let id = case["id"].clone();
    let mut out = run_case(&case, line);
    out.insert("id".into(), id);
    J::Object(out)
}

/// Evaluates one rule with fresh scan state and a work probe on its evaluator thread.
#[cfg(test)]
pub fn measured(
    rule: &str,
    input: &J,
    config: &J,
    deadline: Option<(quarry::services::work::Work, usize)>,
) -> (quarry::eval::RuleResult, quarry::services::work::Counts) {
    let document = yaml::read_bytes(config.to_string().as_bytes())
        .expect("configuration parses")
        .expect("configuration document");
    let config =
        Configuration::from_mapping(&document, &repository(), false).expect("configuration loads");
    let program = Program::load(
        &config,
        &[Source {
            name: "inline:0".into(),
            text: rule.to_owned(),
        }],
        Version::parse("2.0.0a1").expect("a version"),
        Profile::Any,
        &|_, _| {
            Some(Transport::Provider(Arc::new(FakeModels::new(
                None,
                &J::Null,
            ))))
        },
    )
    .expect("the rule loads");
    let input = Json::parse(&input.to_string(), false).expect("the input is JSON");
    let policy = program.compiled_policy();
    let plan = quarry::eval::Plan::new(policy);
    let scan = Scan {
        policy,
        plan: &plan,
        sections: &BTreeMap::new(),
        limits: &program.limits.inputs,
        rules: &[0],
        params: &BTreeMap::new(),
        budgets: &BTreeMap::new(),
        unconverted: &[],
    };
    let Prepared::Admitted(input, decided) = prepare(&scan, &input, &Adapted::default()) else {
        panic!("all test cases admit the input");
    };
    assert!(decided[0].is_none(), "the rule is evaluated");
    let state = ScanState::with_tier1(
        scan.policy,
        scan.plan,
        &input,
        scan.limits,
        Cache::new(Bounds::default()).tier1(),
    );
    let effects = Fake::new(|_: &Request, _: &Input| panic!("the rule makes no provider call"));
    let execute = || {
        Evaluation::new(&state, 0, scan.params, None, &effects, StopView::default())
            .round()
            .expect("the rule settles in one round")
    };
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(quarry::foundation::panic::EVALUATION_STACK)
            .spawn_scoped(scope, move || match deadline {
                Some((event, budget)) => work::limit(event, budget, execute),
                None => work::measure(execute),
            })
            .expect("the evaluator thread starts")
            .join()
            .expect("the rule evaluates")
    })
}

/// `line` with every `\\uXXXX` escape of an unpaired surrogate written as `\\ufffd`.
fn without_lone_surrogates(line: &str) -> String {
    let escape = |at: usize| -> Option<u16> {
        let digits = line.get(at + 2..at + 6)?;
        (line.get(at..at + 2)? == "\\u").then_some(())?;
        u16::from_str_radix(digits, 16).ok()
    };
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut at = 0;
    while at < line.len() {
        if bytes[at] == b'\\' {
            // An escaped backslash is two characters of text, never an escape's start.
            if bytes.get(at + 1) == Some(&b'\\') {
                out.push_str("\\\\");
                at += 2;
                continue;
            }
            if let Some(unit) = escape(at) {
                let high = (0xD800..0xDC00).contains(&unit);
                let low = (0xDC00..0xE000).contains(&unit);
                if high && escape(at + 6).is_some_and(|next| (0xDC00..0xE000).contains(&next)) {
                    out.push_str(&line[at..at + 12]);
                    at += 12;
                    continue;
                }
                if high || low {
                    out.push_str("\\ufffd");
                    at += 6;
                    continue;
                }
            }
        }
        let character = line[at..].chars().next().expect("in bounds");
        out.push(character);
        at += character.len_utf8();
    }
    out
}

fn failure(error_type: &str, code: Option<&str>, message: &str) -> J {
    json!({"error_type": error_type, "chain": [error_type], "code": code, "message": message})
}

#[expect(
    clippy::too_many_lines,
    reason = "the case's phases in order: configuration, load, input, scan, normalization"
)]
fn run_case(case: &J, line: &str) -> Map<String, J> {
    let mut out = Map::new();
    let config = case.get("config").cloned().unwrap_or(J::Null);
    let (environment, limits) = match configuration(&config) {
        Ok(parts) => parts,
        Err(message) => {
            out.insert("load".into(), failure("ConfigurationError", None, &message));
            out.insert("load_warnings".into(), json!([]));
            return out;
        }
    };
    let root = repository();
    let sources: Vec<Source> = case["rules"]
        .as_array()
        .expect("a case has rules")
        .iter()
        .enumerate()
        .map(|(index, rule)| {
            let rule = rule.as_str().expect("a rule is a string");
            let path = root.join(rule);
            let is_rule_file = Path::new(rule)
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("rule"));
            if !rule.contains('\n') && is_rule_file && path.is_file() {
                Source {
                    name: path.display().to_string(),
                    text: std::fs::read_to_string(&path).expect("the rule file reads"),
                }
            } else {
                Source {
                    name: format!("inline:{index}"),
                    text: rule.to_owned(),
                }
            }
        })
        .collect();
    let policy = match load(&sources, &environment) {
        Ok(policy) => policy,
        Err(error) => {
            let class = match error.class {
                ErrorClass::Unsupported => "unsupported",
                other => other.python_name(),
            };
            out.insert(
                "load".into(),
                failure(class, error.code, &error.to_string()),
            );
            out.insert("load_warnings".into(), json!([]));
            return out;
        }
    };
    out.insert("load".into(), J::Null);
    let mut warnings: Vec<String> = policy.warnings().iter().map(ToString::to_string).collect();
    warnings.sort();
    out.insert("load_warnings".into(), json!(warnings));
    let mut rules: Vec<(String, usize)> = policy
        .declarations()
        .iter()
        .enumerate()
        .filter(|(_, declaration)| declaration.is_public_rule())
        .map(|(index, declaration)| (declaration.name.clone(), index))
        .collect();
    rules.sort();
    let names: Vec<String> = rules.iter().map(|(name, _)| name.clone()).collect();
    let input = match conversation(case, line) {
        Ok(input) => input,
        Err(message) => {
            let verdicts: Map<String, J> = names
                .iter()
                .map(|name| (name.clone(), json!("not_run")))
                .collect();
            out.extend(
                Normalized {
                    state: "incomplete",
                    verdicts,
                    error: Some(message),
                    error_code: Some("invalid_input"),
                    ..Normalized::default()
                }
                .into_map(),
            );
            return out;
        }
    };
    let indexes: Vec<usize> = rules.iter().map(|(_, index)| *index).collect();
    let provider = Arc::new(FakeModels::new(case.get("fake_models"), &config));
    let services = services(&config, &case["id"], &provider);
    let loaded = prepare_engine(
        Arc::new(CompiledProgram::new(policy, environment.inputs.clone())),
        services.into(),
    );
    let mut scan_limits = ScanLimits {
        inputs: limits,
        ..ScanLimits::default()
    };
    let enforce = config
        .pointer("/limits/enforce_limits")
        .and_then(J::as_bool)
        .unwrap_or(true);
    if let Some(cap) = config
        .pointer("/limits/max_model_calls")
        .and_then(J::as_u64)
    {
        scan_limits.max_model_calls = Some(usize::try_from(cap).expect("fits usize"));
    }
    if !enforce {
        scan_limits.max_model_calls = None;
    }
    let options = ScanOptions {
        rules: Some(indexes),
        limits: scan_limits,
        keeps_results: true,
        ..ScanOptions::default()
    };
    let report = quarry::program::driver::scan(&loaded, &input, &options)
        .expect("a case scan is not cancelled");
    let sent = std::mem::take(&mut *provider.sent.lock().expect("unpoisoned"));
    if let Some(message) = report.validation_error {
        let verdicts: Map<String, J> = names
            .iter()
            .map(|name| (name.clone(), json!("not_run")))
            .collect();
        out.extend(
            Normalized {
                state: "invalid",
                verdicts,
                error: Some(format!("Conversation validation error: {message}")),
                validation_error: Some(message),
                ..Normalized::default()
            }
            .into_map(),
        );
        return out;
    }
    let mut verdicts = Map::new();
    let mut failures = Map::new();
    let mut errors = Map::new();
    let mut matches = Vec::new();
    // The collections' ids are unique within the result (S-G-19).
    let mut ids = Ids::default();
    // The record lists rules in load order (S-G-8); the normalized result lists them by name.
    let mut reported = report.rules;
    reported.sort_by(|one, other| one.name.cmp(&other.name));
    for rule in reported {
        let name = &rule.name;
        let verdict = match &rule.verdict {
            Verdict::Skipped => {
                failures.insert(name.clone(), json!("rule_skipped"));
                json!("fails rule_skipped")
            }
            Verdict::Failed {
                failure_type,
                message,
                ..
            } => {
                failures.insert(name.clone(), json!(&**failure_type));
                errors.insert(name.clone(), json!(&**message));
                json!(format!("fails {failure_type}"))
            }
            Verdict::Match => {
                let witness: Vec<J> = rule
                    .witness
                    .iter()
                    .map(|step| json!({"kind": step.kind, "path": step.path, "position": step.position}))
                    .collect();
                let excerpts: Vec<J> = rule
                    .witness
                    .iter()
                    .map(|step| json!(step.excerpt()))
                    .collect();
                let mut found = json!({
                    "rule": name,
                    "witness": witness,
                    "excerpts": excerpts,
                    "captured_value": rule.captured.as_deref(),
                });
                if let Some(output) = &rule.output {
                    found["output"] = output.to_json(&mut ids);
                }
                matches.push(found);
                json!("match")
            }
            Verdict::NoMatch => json!("no_match"),
        };
        verdicts.insert(name.clone(), verdict);
    }
    let state = if failures.is_empty() {
        "complete"
    } else {
        "incomplete"
    };
    out.extend(
        Normalized {
            state,
            verdicts,
            failures,
            errors,
            matches,
            sent,
            ..Normalized::default()
        }
        .into_map(),
    );
    out
}

/// One normalized result, in `run.py`'s field names.
#[derive(Default)]
struct Normalized {
    state: &'static str,
    verdicts: Map<String, J>,
    failures: Map<String, J>,
    errors: Map<String, J>,
    matches: Vec<J>,
    error: Option<String>,
    error_code: Option<&'static str>,
    validation_error: Option<String>,
    sent: Vec<J>,
}

impl Normalized {
    fn into_map(self) -> Map<String, J> {
        let J::Object(map) = json!({
            "completion_state": self.state,
            "verdicts": self.verdicts,
            "failure_types": self.failures,
            "error": self.error,
            "error_code": self.error_code,
            "validation_error": self.validation_error,
            "evaluation_errors": self.errors,
            "evaluation_warnings": [],
            "was_truncated": false,
            "matches": self.matches,
            "matched_children": {},
            "model_usage": {},
            "models_called": [],
            "model_usage_by_rule": {},
            "fake_requests": self.sent,
        }) else {
            unreachable!("an object literal")
        };
        map
    }
}

/// The case's input: its `conversation` value as Python's `json` module read it (NaN and
/// Infinity admitted, as `scan_data` receives them), or its exact `conversation_json` text.
fn conversation(case: &J, line: &str) -> Result<Json, String> {
    if let Some(text) = case.get("conversation_json").and_then(J::as_str) {
        return Json::parse(text, false).map_err(|error| error.to_string());
    }
    let whole = Json::parse(line, true).expect("a case line is JSON");
    let value = whole.get("conversation").cloned().unwrap_or(Json::Null);
    Ok(match value {
        Json::Array(_) => {
            Json::Object(vec![(quarry::services::json::JsonString::new("messages"), value)].into())
        }
        other => other,
    })
}

fn configuration(config: &J) -> Result<(Environment, Limits), String> {
    let mut environment = Environment::empty(Version::parse("2.0.0a1").expect("a version"));
    let mut limits = Limits::default();
    let empty = Map::new();
    let config = config.as_object().unwrap_or(&empty);
    if let Some(given) = config.get("limits").and_then(J::as_object) {
        let enforce = given
            .get("enforce_limits")
            .and_then(J::as_bool)
            .unwrap_or(true);
        if let Some(size) = given.get("max_total_size").and_then(J::as_u64) {
            limits.max_total_size = Some(size);
        }
        if let Some(depth) = given.get("max_nesting_depth") {
            let depth = depth
                .as_u64()
                .filter(|depth| (1..=100).contains(depth))
                .ok_or("max_nesting_depth must be an integer from 1 to 100".to_owned())?;
            limits.max_nesting_depth = usize::try_from(depth).expect("at most 100");
        }
        if let Some(size) = given.get("max_comprehension_size").and_then(J::as_u64) {
            limits.max_comprehension_size = Some(usize::try_from(size).expect("fits usize"));
        }
        if !enforce {
            limits.max_total_size = None;
            limits.max_comprehension_size = None;
        }
    }
    if let Some(inputs) = config.get("inputs").and_then(J::as_object) {
        for (name, declaration) in inputs {
            environment
                .inputs
                .insert(name.clone(), section(declaration));
        }
    }
    if let Some(texts) = config.get("texts").and_then(J::as_object) {
        for (name, text) in texts {
            let text = text
                .as_str()
                .or_else(|| text.get("text").and_then(J::as_str))
                .unwrap_or_default();
            environment.texts.insert(name.clone(), text.to_owned());
        }
    }
    provide(&mut environment, config)?;
    let configs = model_configs(config)?;
    if let Some(models) = config.get("models").and_then(J::as_object) {
        for (alias, model) in models {
            let read = configs
                .get(alias)
                .ok_or_else(|| format!("model '{alias}' did not load"))?;
            let operations: BTreeSet<String> = [
                "score",
                "classify",
                "complete",
                "spans",
                "input_tokens",
                "split",
                "token_windows",
                "char_windows",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect();
            environment.models.insert(
                alias.clone(),
                Model {
                    operations,
                    response_schema: model.pointer("/complete/response_schema").is_some(),
                    windowing: quarry::services::windowing::windowing(read),
                    tokens: Some(std::sync::Arc::new(
                        quarry::tokens::alias::AliasTokens::of(read).map_err(|error| {
                            format!("Inference model '{alias}' {}", error.message)
                        })?,
                    )),
                },
            );
        }
    }
    Ok((environment, limits))
}

/// The models of a configuration given as JSON, read by the configuration loader.
fn model_configs(
    config: &Map<String, J>,
) -> Result<indexmap::IndexMap<String, quarry::config::ModelConfig>, String> {
    let Some(models) = config.get("models") else {
        return Ok(indexmap::IndexMap::new());
    };
    let mapping = json!({"config_version": quarry::config::CONFIG_VERSION, "models": models});
    let node = quarry::config::yaml::read(&mapping.to_string())
        .map_err(|error| error.to_string())?
        .ok_or_else(|| "an empty configuration".to_owned())?;
    quarry::config::Configuration::from_mapping(&node, Path::new("."), false)
        .map(|configuration| configuration.models)
        .map_err(|error| error.to_string())
}

/// The configured transforms of a configuration given as JSON,
/// read by the configuration loader as a configuration file is, with the models its
/// transforms name.
fn provide(environment: &mut Environment, config: &Map<String, J>) -> Result<(), String> {
    let mut mapping = Map::new();
    mapping.insert(
        "config_version".to_owned(),
        json!(quarry::config::CONFIG_VERSION),
    );
    if let Some(value) = config.get("transforms") {
        mapping.insert("transforms".to_owned(), value.clone());
    }
    let named: Map<String, J> = config
        .get("transforms")
        .and_then(J::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(_, entry)| entry.get("model")?.as_str())
        .filter_map(|alias| Some((alias.to_owned(), config.get("models")?.get(alias)?.clone())))
        .collect();
    if !named.is_empty() {
        mapping.insert("models".to_owned(), J::Object(named));
    }
    let node = quarry::config::yaml::read(&J::Object(mapping).to_string())
        .map_err(|error| error.to_string())?
        .ok_or_else(|| "an empty configuration".to_owned())?;
    let configuration = quarry::config::Configuration::from_mapping(&node, Path::new("."), false)
        .map_err(|error| error.to_string())?;
    environment
        .provide(&configuration)
        .map_err(|error| error.to_string())
}

fn section(declaration: &J) -> Section {
    Section {
        single: declaration
            .get("single")
            .and_then(J::as_bool)
            .unwrap_or(false),
        facts: declaration
            .get("facts")
            .and_then(J::as_object)
            .map_or_else(BTreeMap::new, facts),
        content: declaration
            .get("content")
            .and_then(J::as_array)
            .map_or_else(Vec::new, |fields| {
                fields
                    .iter()
                    .filter_map(|field| match field {
                        J::String(name) => Some(ContentField {
                            name: name.clone(),
                            optional: false,
                        }),
                        J::Object(entry) => Some(ContentField {
                            name: entry.get("name")?.as_str()?.to_owned(),
                            optional: entry.get("optional").and_then(J::as_bool).unwrap_or(false),
                        }),
                        _ => None,
                    })
                    .collect()
            }),
        role: declaration
            .get("role")
            .and_then(J::as_str)
            .unwrap_or("user")
            .to_owned(),
    }
}

fn facts(declared: &Map<String, J>) -> BTreeMap<String, Fact> {
    declared
        .iter()
        .map(|(name, fact)| {
            (
                name.clone(),
                Fact {
                    ty: fact
                        .get("type")
                        .and_then(J::as_str)
                        .unwrap_or("string")
                        .to_owned(),
                    optional: fact.get("optional").and_then(J::as_bool).unwrap_or(false),
                    values: fact
                        .get("values")
                        .and_then(J::as_array)
                        .map(|values| values.iter().cloned().map(Into::into).collect()),
                    items: fact.get("items").and_then(J::as_str).map(str::to_owned),
                    fields: fact
                        .get("fields")
                        .and_then(J::as_object)
                        .map_or_else(BTreeMap::new, facts),
                },
            )
        })
        .collect()
}

/// The case's aliases as the scan engine serves them: each a fake provider model named after
/// the case and the alias, so the result cache never answers one case with another's call.
fn services(config: &J, case: &J, provider: &Arc<FakeModels>) -> Services {
    let model_calls = |value: Option<&J>| {
        let value = value?;
        let mode = match value.get("dispatch").and_then(J::as_str) {
            Some("concurrent") => Mode::Aggressive,
            _ => Mode::Cost,
        };
        let window = value.get("window").and_then(J::as_u64).unwrap_or(5);
        Some(ModelCalls {
            mode,
            window: usize::try_from(window).expect("fits usize"),
            balanced_cutoff_ms: 50.0,
        })
    };
    let mut services = Services {
        schedule: model_calls(config.get("model_calls")).unwrap_or(ModelCalls {
            mode: Mode::Cost,
            window: 5,
            balanced_cutoff_ms: 50.0,
        }),
        ..Services::default()
    };
    if let Some(J::Object(models)) = config.get("models") {
        let provider: Arc<dyn Provider> = Arc::clone(provider) as Arc<dyn Provider>;
        for (alias, model) in models {
            services.aliases.insert(
                alias.clone(),
                Alias {
                    reader: model.to_string(),
                    ..Alias::new(
                        format!("{case}/{alias}"),
                        Transport::Provider(Arc::clone(&provider)),
                    )
                },
            );
        }
    }
    services
}

/// Models answered by a case's op-wide and content-predicate `fake_models` entries.
struct FakeModels {
    replies: BTreeMap<String, Vec<J>>,
    class_index: BTreeMap<String, usize>,
    sent: std::sync::Mutex<Vec<J>>,
    /// The tokenizer calls and window classifications, answered as the engine's fake answers
    /// them from the oracle's entries.
    tokens: quarry::engine::fake::FakeModels,
}

impl FakeModels {
    fn new(fake: Option<&J>, config: &J) -> FakeModels {
        let mut replies = BTreeMap::new();
        if let Some(J::Object(aliases)) = fake {
            for (alias, entries) in aliases {
                replies.insert(
                    alias.clone(),
                    entries.as_array().cloned().unwrap_or_default(),
                );
            }
        }
        let mut class_index = BTreeMap::new();
        if let Some(J::Object(models)) = config.get("models") {
            for (alias, model) in models {
                let index = model
                    .pointer("/classify/output/class_index")
                    .and_then(J::as_u64)
                    .unwrap_or(0);
                class_index.insert(alias.clone(), usize::try_from(index).unwrap_or(0));
            }
        }
        FakeModels {
            tokens: quarry::engine::fake::FakeModels::new(
                fake.unwrap_or(&J::Null),
                config.get("models").unwrap_or(&J::Null),
            ),
            replies,
            class_index,
            sent: std::sync::Mutex::new(Vec::new()),
        }
    }
}

impl Provider for FakeModels {
    fn call(&self, call: &Call) -> Answering {
        let answer = self.answer(call);
        Box::pin(async move {
            Reply {
                answer,
                ..Reply::value(Value::Missing, Usage::default())
            }
        })
    }
}

impl FakeModels {
    fn answer(&self, call: &Call) -> Result<Value, Fault> {
        let (alias, op) = (&*call.service, call.op);
        let contents = contents(call);
        self.sent
            .lock()
            .expect("unpoisoned")
            .push(json!({"alias": alias, "op": op, "contents": contents}));
        if matches!(op, "encode" | "input_tokens" | "classify_windows") {
            return self.tokens.answer(call).0.answer;
        }
        let entries = self.replies.get(alias).map_or(&[][..], Vec::as_slice);
        let plain = |entry: &&J| {
            entry["op"] == op && entry.get("request").is_none() && entry.get("key").is_none()
        };
        let contains = entries.iter().filter(plain).find(|entry| {
            entry
                .get("when_contains")
                .and_then(J::as_str)
                .is_some_and(|text| contents.iter().any(|content| content.contains(text)))
        });
        let default = entries
            .iter()
            .filter(plain)
            .find(|entry| entry.get("when_contains").is_none());
        let entry = contains.or(default).ok_or_else(|| {
            Fault::unsupported(
                "A keyed fake model reply",
                "give the case a reply for the call",
            )
        })?;
        let reply = &entry["reply"];
        if let Some(code) = reply.get("error").and_then(J::as_str) {
            if code == "model_refused" && matches!(op, "score" | "complete") {
                let check = reply.get("check").and_then(J::as_str);
                return Ok(quarry::foundation::fault::Refusal::value(
                    check.unwrap_or("refusal_field"),
                ));
            }
            return Err(Fault::error(
                FailureType::registered(code),
                format!("fake model {alias}: {code}"),
            ));
        }
        match op {
            "score" => reply.as_f64().map(Value::Float).ok_or_else(|| {
                Fault::error(FailureType::InvalidOutput, "a score reply is a number")
            }),
            "classify" => {
                let index = self.class_index.get(alias).copied().unwrap_or(0);
                let first = match reply {
                    J::Array(items) if items.first().is_some_and(J::is_array) => &items[0],
                    other => other,
                };
                first
                    .get(index)
                    .and_then(J::as_f64)
                    .map(Value::Float)
                    .ok_or_else(|| {
                        Fault::error(FailureType::InvalidOutput, "a classify reply is a list")
                    })
            }
            _ => Err(Fault::unsupported(
                "This model operation in the oracle runner",
                "use score or classify",
            )),
        }
    }
}

/// The text contents of the messages a call sends, one per message.
fn contents(call: &Call) -> Vec<String> {
    fn add(payload: &Payload, out: &mut Vec<String>) {
        match payload {
            Payload::Message { content, .. } => out.push(content.to_string()),
            Payload::List(items) => {
                for item in items {
                    if let Payload::Message { content, .. } = item {
                        out.push(content.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    add(&call.input, &mut out);
    for arg in &call.args {
        add(arg, &mut out);
    }
    out
}

/// Detailed evaluator result used for comparison.
pub fn detail(result: &J) -> J {
    let code = result
        .get("load")
        .and_then(|load| load.get("code"))
        .cloned()
        .unwrap_or(J::Null);
    serde_json::json!({
        "load_code": code,
        "load_warnings": result.get("load_warnings").cloned().unwrap_or(J::Array(Vec::new())),
    })
}

/// Normalized evaluator result used for comparison.
pub fn normalize(mut result: J) -> J {
    let map = result.as_object_mut().expect("a result is an object");
    for key in [
        "fake_requests",
        "load_warnings",
        "model_usage",
        "models_called",
        "model_usage_by_rule",
    ] {
        map.remove(key);
    }
    if let Some(load) = map.get_mut("load")
        && let Some(error_type) = load.get("error_type").cloned()
    {
        *load = error_type;
    }
    for key in ["error", "validation_error"] {
        if let Some(value) = map.get_mut(key) {
            *value = J::Bool(!value.is_null());
        }
    }
    if let Some(J::Object(errors)) = map.get("evaluation_errors") {
        let mut names: Vec<J> = errors.keys().cloned().map(J::String).collect();
        names.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
        map.insert("evaluation_errors".into(), J::Array(names));
    }
    // A collection's run and item ids are opaque (S-G-19).
    if let Some(J::Array(matches)) = map.get_mut("matches") {
        for found in matches {
            if let Some(output) = found.get_mut("output") {
                output["source"]["run_id"] = J::String("<id>".into());
                if let Some(J::Array(items)) = output.get_mut("items") {
                    for item in items {
                        item["item_id"] = J::String("<id>".into());
                    }
                }
            }
        }
    }
    result
}

use std::io::Write as _;

pub fn run_file() {
    let path = std::env::args()
        .nth(1)
        .expect("expected a JSON-lines case file");
    let text = std::fs::read_to_string(&path).expect("the case file reads");
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    writeln!(out, "{}", meta()).expect("stdout writes");
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        // Each case runs on its own thread with a deep stack, as `load` does.
        let line = line.to_owned();
        let result = std::thread::Builder::new()
            .stack_size(quarry::foundation::panic::EVALUATION_STACK)
            .spawn(move || run_line(&line))
            .expect("the case thread starts")
            .join()
            .expect("a case runs to its result");
        writeln!(out, "{result}").expect("stdout writes");
    }
}
