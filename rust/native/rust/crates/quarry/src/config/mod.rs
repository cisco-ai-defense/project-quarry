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

//! Quarry configuration, decoded as YAML 1.2 and validated before use.

mod beside;
pub(crate) mod costs;
mod fprcal;
mod limits;
mod models;
mod resources;
mod retries;
mod schema;
mod transport;
mod typed;
pub mod value;
pub mod yaml;

use crate::foundation::process::PerProcess;
use std::fmt;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::foundation::files::python_path;
use crate::services::effect::Mode;
use crate::services::json::Json as Exact;
use indexmap::{IndexMap, IndexSet};

use serde_json::{Value as Json, json};

pub use beside::{
    Beside, INFERENCE_CONFIG_FILENAME, inference_config_beside, inference_config_path,
    inference_document,
};
#[cfg(feature = "fakes")]
#[doc(hidden)]
pub use fprcal::parse as parse_fprcal_joblib;
pub use limits::{InputBounds, LIMIT_KEYS, MatchWork, SafetyLimits};
pub use models::{
    AnswerTokens, Calibration, CalibrationTable, ClassifyConfig, CompleteConfig, DEFAULT_ADAPTER,
    JsonVerdict, ModelConfig, PROVIDER_ADAPTERS, RequestFault, SampleTemplate, ScoreConfig,
    SpanConfig, TokensConfig, WindowsConfig, answer_token_value, counts_texts, engine_adapter,
    node_json, request_body, text_pair,
};
pub use resources::input_declaration;
pub use resources::{
    AdapterConfig, ContentField, DynamoDbColumns, DynamoDbTier, FactType, InputDeclaration,
    ModelCacheConfig, RateLimit, Tier, Transform,
};
pub use retries::default_retry_policy;
pub use transport::TransportConfig;
pub use value::{Node, Value};

pub(crate) fn shipped(section: &str) -> &'static Node {
    static DEFAULTS: PerProcess<Node> = PerProcess::new();
    DEFAULTS
        .get(|| {
            yaml::read_bytes(include_bytes!("defaults.yaml"))
                .expect("valid shipped configuration YAML")
                .expect("shipped configuration document")
        })
        .get(section)
        .expect("shipped configuration section")
}

/// Process-wide timing settings from the shipped v3 configuration.
pub struct Timing {
    /// Interval between checks for host signals.
    pub signal_interval: std::time::Duration,
    /// Interval between stop checks during shared reads.
    pub wait_slice: std::time::Duration,
    /// Maximum time for offline verification, including witness replay.
    pub verification_timeout: std::time::Duration,
    /// Time for a verification request without an explicit caller budget.
    pub verification_default: std::time::Duration,
}

/// The validated timing settings shared by the engine and the host bindings.
///
/// # Panics
/// If a timing interval is missing or invalid in the packaged defaults.
#[must_use]
pub fn timing() -> &'static Timing {
    static TIMING: PerProcess<Timing> = PerProcess::new();
    TIMING.get(|| {
        let duration = |key| {
            let node = shipped("timing").get(key).expect("shipped timing field");
            transport::positive_duration(node).expect("valid shipped timing interval")
        };
        Timing {
            signal_interval: duration("signal_interval_seconds"),
            wait_slice: duration("wait_slice_seconds"),
            verification_timeout: duration("verification_timeout_seconds"),
            verification_default: duration("verification_default_seconds"),
        }
    })
}

/// Optional fields of the engine-wide schedule.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct ScheduleConfig {
    /// The admission mode, when set.
    pub mode: Option<Mode>,
    /// The configured window, when set.
    pub window: Option<u32>,
    /// The balanced-mode limit for a speculative occurrence, in milliseconds.
    pub balanced_cutoff_ms: Option<f64>,
}

impl ScheduleConfig {
    fn to_json(self, costs: &costs::Overrides) -> Json {
        let mut value = serde_json::Map::new();
        if let Some(mode) = self.mode {
            value.insert("mode".into(), json!(mode.name()));
        }
        if let Some(window) = self.window {
            value.insert("window".into(), json!(window));
        }
        if let Some(balanced_cutoff_ms) = self.balanced_cutoff_ms {
            value.insert("balanced_cutoff_ms".into(), json!(balanced_cutoff_ms));
        }
        value.insert("costs".into(), costs.to_json());
        Json::Object(value)
    }
}

/// One value of the wrong type, of the several one `from_yaml` reports at once (S-G-56).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeFault {
    /// Its dotted path, such as `limits.rule_timeout`.
    pub field: String,
    /// Its 1-based line, 0 when it came from a mapping.
    pub line: u32,
    /// Its 1-based column, 0 when it came from a mapping.
    pub column: u32,
    /// What is wrong, as the check of that key says it.
    pub message: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reason {
    CountOverflow,
    InvalidDuration,
    InvalidTelemetrySetting,
    InapplicableProviderField,
    MigrationRequired,
    UnknownRateLimitTarget,
    UnsupportedVersion,
}

impl Reason {
    fn name(self) -> &'static str {
        match self {
            Self::CountOverflow => "count_overflow",
            Self::InvalidDuration => "invalid_duration",
            Self::InvalidTelemetrySetting => "invalid_telemetry_setting",
            Self::InapplicableProviderField => "inapplicable_provider_field",
            Self::MigrationRequired => "migration_required",
            Self::UnknownRateLimitTarget => "unknown_rate_limit_target",
            Self::UnsupportedVersion => "unsupported_version",
        }
    }
}

/// `ConfigurationError` (S-G-56): the message names the field; `details` carries `code`
/// `configuration`, the field when one is at fault, and every type fault of a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigurationError {
    /// The message.
    pub message: String,
    /// The one field at fault, when there is one.
    pub field: Option<String>,
    /// The line and column of a structural YAML error.
    pub position: Option<(u32, u32)>,
    /// Every type fault, when the error reports type faults.
    pub errors: Vec<TypeFault>,
    /// The inference files at fault beside the rules (S-G-68), when the error is about them.
    pub paths: Vec<String>,
    reason: Option<Reason>,
}

impl ConfigurationError {
    /// An error with no field.
    #[must_use]
    pub fn new(message: impl Into<String>) -> ConfigurationError {
        ConfigurationError {
            message: message.into(),
            field: None,
            position: None,
            errors: Vec::new(),
            paths: Vec::new(),
            reason: None,
        }
    }

    /// An error of one field.
    #[must_use]
    pub fn at(field: impl Into<String>, message: impl Into<String>) -> ConfigurationError {
        ConfigurationError {
            field: Some(field.into()),
            ..Self::new(message)
        }
    }

    pub(crate) fn with_reason(mut self, reason: Reason) -> Self {
        self.reason = Some(reason);
        self
    }

    /// `details` as JSON: `code`, then `field`, `line` and `column`, `errors` and `paths`,
    /// each when it applies.
    #[must_use]
    pub fn details(&self) -> Json {
        let mut details = serde_json::Map::new();
        details.insert("code".into(), json!("configuration"));
        if let Some(reason) = self.reason {
            details.insert("reason".into(), json!(reason.name()));
        }
        if let Some(field) = &self.field {
            details.insert("field".into(), json!(field));
        }
        if let Some((line, column)) = self.position {
            details.insert("line".into(), json!(line));
            details.insert("column".into(), json!(column));
        }
        if !self.errors.is_empty() {
            let errors: Vec<Json> = self
                .errors
                .iter()
                .map(|fault| {
                    json!({"field": fault.field, "line": fault.line, "column": fault.column,
                           "message": fault.message})
                })
                .collect();
            details.insert("errors".into(), Json::Array(errors));
        }
        if !self.paths.is_empty() {
            details.insert("paths".into(), json!(self.paths));
        }
        Json::Object(details)
    }
}

impl fmt::Display for ConfigurationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ConfigurationError {}

/// Why `from_yaml` failed: the file is missing, the OS refused a read, or the configuration
/// could not be decoded or validated.
#[derive(Debug)]
pub enum LoadFailure {
    /// The file does not exist.
    NotFound(PathBuf),
    /// The operating system could not open or read the configuration file.
    Read(std::io::Error),
    /// A `ConfigurationError`.
    Configuration(ConfigurationError),
}

impl From<ConfigurationError> for LoadFailure {
    fn from(error: ConfigurationError) -> LoadFailure {
        LoadFailure::Configuration(error)
    }
}

pub(crate) type Result<T> = std::result::Result<T, ConfigurationError>;

/// The configuration: `QuarryConfig` (S-G-59), immutable once built.
#[derive(Clone, Debug)]
pub struct Configuration {
    /// `rules`: rule files and directories, as written (resolved by the caller).
    pub rules_paths: Vec<PathBuf>,
    /// Rule texts a host passes beside the configuration.
    pub rule_texts: Vec<String>,
    /// `llm_rate_limits`, the built-in `default` first.
    pub llm_rate_limits: IndexMap<String, RateLimit>,
    /// The resolved `retries` entries, with the default first.
    pub retries: IndexMap<String, quarry_retry::RetryPolicy>,
    /// The resolved upstream HTTP transport timeouts.
    pub transport: TransportConfig,
    /// The resolved `texts` resources.
    pub texts: IndexMap<String, String>,
    /// Raw and resolved SHA-256 of files whose line endings changed during reading.
    pub(crate) text_line_endings: IndexMap<String, (String, String)>,
    /// `limits`, over their defaults.
    pub limits: SafetyLimits,
    /// `models`, each with what it extends merged in.
    pub models: IndexMap<String, ModelConfig>,
    /// Each alias's `description`, which is not inherited.
    pub model_descriptions: IndexMap<String, String>,
    /// Each alias's `display_name`, which is not inherited.
    pub model_display_names: IndexMap<String, String>,
    /// The aliases whose `tokens.counts_within_bytes` is true.
    pub model_counts_within_bytes: IndexSet<String>,
    /// `cache`.
    pub model_cache: ModelCacheConfig,
    /// `transforms`.
    pub transforms: IndexMap<String, Transform>,
    /// `inputs`.
    pub inputs: IndexMap<String, InputDeclaration>,
    /// `adapters`: native conversation keys and their input adapters.
    pub adapters: IndexMap<String, AdapterConfig>,
    /// `schedule` (S-B-13).
    pub schedule: ScheduleConfig,
    /// Runtime estimates, kept separate from the portable configuration and identity.
    pub(crate) operation_costs: costs::Overrides,
}

impl PartialEq for Configuration {
    fn eq(&self, other: &Self) -> bool {
        // The former fingerprint explains a migration fault. Settings compare by
        // the resolved text the runtime uses.
        self.rules_paths == other.rules_paths
            && self.rule_texts == other.rule_texts
            && self.llm_rate_limits == other.llm_rate_limits
            && self.retries == other.retries
            && self.transport == other.transport
            && self.texts == other.texts
            && self.limits == other.limits
            && self.models == other.models
            && self.model_descriptions == other.model_descriptions
            && self.model_display_names == other.model_display_names
            && self.model_counts_within_bytes == other.model_counts_within_bytes
            && self.model_cache == other.model_cache
            && self.transforms == other.transforms
            && self.inputs == other.inputs
            && self.adapters == other.adapters
            && self.schedule == other.schedule
            && self.operation_costs == other.operation_costs
    }
}

impl Configuration {
    /// The configuration `QuarryConfig()` builds: no rules, no models, the defaults.
    #[must_use]
    pub fn empty() -> Configuration {
        Configuration {
            rules_paths: Vec::new(),
            rule_texts: Vec::new(),
            llm_rate_limits: resources::default_rate_limits(),
            retries: retries::default_policies(),
            transport: TransportConfig::default(),
            texts: IndexMap::new(),
            text_line_endings: IndexMap::new(),
            limits: SafetyLimits::defaults(),
            models: IndexMap::new(),
            model_descriptions: IndexMap::new(),
            model_display_names: IndexMap::new(),
            model_counts_within_bytes: IndexSet::new(),
            model_cache: ModelCacheConfig::default(),
            transforms: IndexMap::new(),
            inputs: IndexMap::new(),
            adapters: IndexMap::new(),
            schedule: ScheduleConfig::default(),
            operation_costs: costs::Overrides::default(),
        }
    }

    /// `QuarryConfig.from_yaml(path)`: one YAML file read as plain YAML 1.2, then
    /// `from_mapping(document, path.parent, require_rules=True)`; every wrong-typed value is
    /// reported in one error (S-G-56).
    ///
    /// # Errors
    ///
    /// `NotFound` for a missing file, `Read` for another filesystem failure, and
    /// `ConfigurationError` for malformed content or invalid settings.
    pub fn from_yaml(path: &Path) -> std::result::Result<Configuration, LoadFailure> {
        Self::from_yaml_document_with_rules(path, true).map(|(configuration, _)| configuration)
    }

    /// Loads a YAML configuration with optional rule-path requirements.
    ///
    /// # Errors
    ///
    /// As [`Self::from_yaml`].
    pub fn from_yaml_document_with_rules(
        path: &Path,
        require_rules: bool,
    ) -> std::result::Result<(Configuration, Node), LoadFailure> {
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(LoadFailure::NotFound(path.to_path_buf()));
            }
            Err(error) => return Err(LoadFailure::Read(error)),
        };
        let document = read_document(&bytes, path)?;
        let directory = path.parent().map_or_else(PathBuf::new, Path::to_path_buf);
        let directory = crate::foundation::files::canonical_path(&directory).unwrap_or(directory);
        let configuration =
            Configuration::validate_document(&document, &directory, path, require_rules)?;
        Ok((configuration, document))
    }

    fn validate_document(
        document: &Node,
        config_dir: &Path,
        source: &Path,
        require_rules: bool,
    ) -> Result<Configuration> {
        config_version(document.get("config_version"))?;
        let faults = typed::faults(document);
        if !faults.is_empty() {
            return Err(type_faults_error(source, faults));
        }
        Configuration::from_mapping(document, config_dir, require_rules)
    }

    /// `QuarryConfig.from_mapping(document, config_dir, require_rules=)`: no YAML is read, and
    /// type faults are not collected (S-G-56).
    ///
    /// # Errors
    ///
    /// The first problem, in Quarry's check order.
    pub fn from_mapping(
        document: &Node,
        config_dir: &Path,
        require_rules: bool,
    ) -> Result<Configuration> {
        let Some(entries) = document.as_map() else {
            return Err(ConfigurationError::new(format!(
                "Config must be a mapping, got {}",
                document.value.type_name()
            )));
        };
        config_version(document.get("config_version"))?;
        mapping(document, "Configuration", "", TOP_LEVEL)?;
        let limit_entries = limits::limit_document(document)?;
        let rules_paths = parse_rule_paths(document.get("rules"), require_rules)?;
        let mut models = models::parse_models(document, config_dir)?;
        let llm_rate_limits = resources::rate_limits(document.get("rate_limits"), &models.aliases)?;
        let retries = retries::retries(document.get("retries"), &models.aliases)?;
        let transport = TransportConfig::resolve(document.get("transport"))?;
        let limits = SafetyLimits::from_entries(limit_entries)?;
        let texts = resources::texts(document, config_dir)?;
        let model_cache = resources::model_cache(document.get("cache"))?;
        let transforms = resources::transforms(document.get("transforms"))?;
        let inputs = resources::inputs(document.get("inputs"))?;
        let adapters = resources::adapters(document.get("adapters"))?;
        let schedule_node = document.get("schedule");
        let schedule =
            schedule_node.map_or_else(|| Ok(ScheduleConfig::default()), parse_schedule)?;
        let operation_costs = costs::Overrides::parse(
            schedule_node.and_then(|node| node.get("costs")),
            &models.aliases,
            &transforms,
        )?;
        models::check_frozen(&mut models.aliases, config_dir)?;
        for (name, description) in &models.descriptions {
            resources::check_description(
                &Node::new(Value::Str(description.clone())),
                &format!("Inference model '{name}'"),
                &format!("models.{name}.description"),
            )?;
        }
        for (name, transform) in &transforms {
            if let Transform::Model { model, .. } = transform
                && !models.aliases.contains_key(model)
            {
                return Err(ConfigurationError::at(
                    format!("transforms.{name}.model"),
                    format!(
                        "Transform '{name}' names model '{model}', which is not configured \
                         under 'models'"
                    ),
                ));
            }
        }
        models::check_transports(&models.aliases)?;
        crate::telemetry::validate_environment()?;
        for (key, node) in entries {
            finite_numbers(node, key)?;
        }
        Ok(Configuration {
            rules_paths,
            rule_texts: Vec::new(),
            llm_rate_limits,
            retries,
            transport,
            texts: texts.values,
            text_line_endings: texts.before_line_normalization,
            limits,
            models: models.aliases,
            model_descriptions: models.descriptions,
            model_display_names: models.display_names,
            model_counts_within_bytes: models.counts_within_bytes,
            model_cache,
            transforms,
            inputs,
            adapters,
            schedule,
            operation_costs,
        })
    }

    /// The resolved engine-wide schedule, with defaults for omitted fields.
    #[must_use]
    pub fn schedule(&self) -> crate::services::effect::ModelCalls {
        let defaults = crate::services::effect::ModelCalls::default();
        crate::services::effect::ModelCalls {
            mode: self.schedule.mode.unwrap_or(defaults.mode),
            window: self.schedule.window.map_or(defaults.window, |n| n as usize),
            balanced_cutoff_ms: self
                .schedule
                .balanced_cutoff_ms
                .unwrap_or(defaults.balanced_cutoff_ms),
        }
    }

    /// The policy for a configured model alias.
    #[must_use]
    pub fn retry_policy(&self, alias: &str) -> quarry_retry::RetryPolicy {
        self.retries
            .get(alias)
            .or_else(|| self.retries.get("default"))
            .copied()
            .unwrap_or_else(default_retry_policy)
    }

    /// The declared input adapters as JSON in the Python configuration's field names.
    #[must_use]
    pub fn adapters_json(&self) -> Json {
        Json::Object(
            self.adapters
                .iter()
                .map(|(name, entry)| {
                    (
                        name.clone(),
                        json!({"key": entry.key, "adapter": entry.adapter}),
                    )
                })
                .collect(),
        )
    }

    /// The configuration as plain JSON in Quarry's field names, for the oracle
    /// differential, including the resolved configuration fields.
    /// `operation_costs` is runtime-only. The scanner binds it separately, and configuration
    /// round trips use the original document rather than this oracle projection.
    #[must_use]
    pub fn to_json(&self) -> Exact {
        let map = |entries: &IndexMap<String, String>| -> Json {
            Json::Object(entries.iter().map(|(k, v)| (k.clone(), json!(v))).collect())
        };
        with_exact_fields(
            json!({
                "rules": self.rules_paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
                "quarry_rule_texts": self.rule_texts,
                "config_version": CONFIG_VERSION,
                "texts": map(&self.texts),
                "limits": self.limits.to_json(),
                "model_descriptions": map(&self.model_descriptions),
                "model_display_names": map(&self.model_display_names),
                "model_counts_within_bytes": sorted_names(&self.model_counts_within_bytes),
                "adapters": self.adapters_json(),
                "schedule": self.schedule.to_json(&self.operation_costs),
                "retries": self.retries.iter().map(|(alias, policy)| (alias.clone(), retries::policy_json(policy))).collect::<serde_json::Map<_, _>>(),
                "transport": self.transport.to_json(),
            }),
            [
                (
                    "rate_limits",
                    exact_mapping(&self.llm_rate_limits, RateLimit::to_json),
                ),
                ("cache", self.model_cache.to_json()),
                ("models", exact_mapping(&self.models, ModelConfig::to_json)),
                (
                    "transforms",
                    exact_mapping(&self.transforms, Transform::to_json),
                ),
                (
                    "inputs",
                    exact_mapping(&self.inputs, InputDeclaration::to_json),
                ),
            ],
        )
    }
}

/// Whether `digits` is an integer as [`Value::Int`] holds it, canonical decimal digits: `0`,
/// or an optional `-` and ASCII digits with no leading zero. The configuration's JSON view
/// writes the digits as they are, so `0001` would make it invalid JSON; `-0` is valid JSON
/// but not the canonical spelling of zero, which is `0`.
fn canonical_digits(digits: &str) -> bool {
    let unsigned = digits.strip_prefix('-').unwrap_or(digits);
    digits == "0"
        || (!unsigned.is_empty()
            && !unsigned.starts_with('0')
            && unsigned.bytes().all(|byte| byte.is_ascii_digit()))
}

fn sorted_names(names: &IndexSet<String>) -> Vec<&String> {
    let mut names: Vec<&String> = names.iter().collect();
    names.sort();
    names
}

fn with_exact_fields<'a>(plain: Json, exact: impl IntoIterator<Item = (&'a str, Exact)>) -> Exact {
    let Json::Object(plain) = plain else {
        unreachable!("configuration fields form an object");
    };
    let mut fields: std::collections::BTreeMap<_, _> = plain
        .into_iter()
        .map(|(key, value)| (key, Exact::from(value)))
        .collect();
    fields.extend(
        exact
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value)),
    );
    Exact::object(fields)
}

fn exact_mapping<T>(values: &IndexMap<String, T>, convert: impl Fn(&T) -> Exact) -> Exact {
    let fields: std::collections::BTreeMap<_, _> = values
        .iter()
        .map(|(name, value)| (name.as_str(), convert(value)))
        .collect();
    Exact::object(fields)
}

/// Rejects non-finite floats and invalid decimal integer nodes supplied by a Rust caller.
pub(super) fn finite_numbers(node: &Node, path: &str) -> Result<()> {
    match &node.value {
        Value::Int(digits) if !canonical_digits(digits) => Err(ConfigurationError::at(
            path,
            format!(
                "{path}: the integer {digits:?} is not canonical decimal digits; configuration \
                 integers are written in decimal digits with no leading zero"
            ),
        )),
        Value::Float(number) if !number.is_finite() => Err(ConfigurationError::at(
            path,
            format!(
                "{path}: {} is not a finite number; configuration numbers are finite",
                node.repr()
            ),
        )),
        Value::Seq(items) => items
            .iter()
            .enumerate()
            .try_for_each(|(index, item)| finite_numbers(item, &format!("{path}.{index}"))),
        Value::Map(entries) => entries
            .iter()
            .try_for_each(|(key, item)| finite_numbers(item, &format!("{path}.{key}"))),
        _ => Ok(()),
    }
}

/// The document `read_config_document` returns: YAML 1.2, and a non-empty mapping.
fn read_document(bytes: &[u8], path: &Path) -> Result<Node> {
    let document = yaml::read_bytes(bytes).map_err(|error| ConfigurationError {
        field: error.field.clone(),
        position: Some((error.line, error.column)),
        ..ConfigurationError::new(format!("Invalid YAML config {}: {error}", path.display()))
    })?;
    let empty = match document.as_ref().map(|node| &node.value) {
        None | Some(Value::Null | Value::Bool(false)) => true,
        Some(Value::Map(entries)) => entries.is_empty(),
        Some(Value::Seq(items)) => items.is_empty(),
        Some(Value::Str(text)) => text.is_empty(),
        Some(Value::Int(digits)) => digits == "0",
        Some(Value::Float(number)) => *number == 0.0,
        Some(Value::Bool(true)) => false,
    };
    if empty {
        return Err(ConfigurationError::new(format!(
            "Empty or invalid YAML config: {}",
            path.display()
        )));
    }
    let document = document.unwrap_or_else(|| Node::new(Value::Null));
    if document.as_map().is_none() {
        return Err(ConfigurationError::new(format!(
            "Config must be a mapping: {}",
            path.display()
        )));
    }
    Ok(document)
}

fn type_faults_error(path: &Path, faults: Vec<TypeFault>) -> ConfigurationError {
    if let [fault] = faults.as_slice() {
        let message = fault.message.clone();
        return ConfigurationError {
            field: Some(fault.field.clone()),
            errors: faults,
            ..ConfigurationError::new(message)
        };
    }
    let mut message = format!(
        "Configuration {} has {} values to fix:",
        path.display(),
        faults.len()
    );
    for fault in &faults {
        let _ = write!(
            message,
            "\nline {} column {}, {}: {}",
            fault.line, fault.column, fault.field, fault.message
        );
    }
    ConfigurationError {
        errors: faults,
        ..ConfigurationError::new(message)
    }
}

/// The top-level keys (S-G-59).
pub const TOP_LEVEL: &[&str] = &[
    "config_version",
    "rules",
    "texts",
    "transforms",
    "inputs",
    "adapters",
    "models",
    "schedule",
    "limits",
    "rate_limits",
    "retries",
    "transport",
    "cache",
];

/// The configuration version. An omitted version uses the current layout.
pub const CONFIG_VERSION: u8 = 3;

fn config_version(node: Option<&Node>) -> Result<()> {
    match node.map(Node::as_i64) {
        None | Some(Some(3)) => Ok(()),
        Some(Some(2)) => Err(ConfigurationError::at(
            "config_version",
            "Configuration version 2 requires migration to version 3",
        )
        .with_reason(Reason::MigrationRequired)),
        Some(_) => Err(ConfigurationError::at(
            "config_version",
            "Configuration requires config_version: 3",
        )
        .with_reason(Reason::UnsupportedVersion)),
    }
}

/// Parse the configured rule paths, using the same normalization for a loaded document and
/// a later replacement of its rule sources.
///
/// # Errors
/// A non-list or a list containing a non-path value, or an absent list when required.
pub fn parse_rule_paths(node: Option<&Node>, require_rules: bool) -> Result<Vec<PathBuf>> {
    let paths = match node.map(|n| &n.value) {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Seq(items)) => items
            .iter()
            .map(|item| item.as_str().map(expand_user))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| ConfigurationError::at("rules", "rules must be a list of rule paths"))?,
        Some(_) => {
            return Err(ConfigurationError::at(
                "rules",
                "rules must be a list of rule paths",
            ));
        }
    };
    if require_rules && paths.is_empty() {
        return Err(ConfigurationError::at(
            "rules",
            "Config must specify at least one Quarry rule path in 'rules' field",
        ));
    }
    Ok(paths)
}

/// `Path(path).expanduser()`, spelled as pathlib spells it.
pub(crate) fn expand_user(path: &str) -> PathBuf {
    if (path == "~" || path.starts_with("~/"))
        && let Some(home) = std::env::var_os("HOME")
    {
        let rest = path.strip_prefix('~').unwrap_or_default();
        return python_path(&format!("{}{rest}", home.to_string_lossy()));
    }
    python_path(path)
}

pub(crate) fn default_schedule() -> crate::services::effect::ModelCalls {
    use crate::services::effect::ModelCalls;
    static SCHEDULE: PerProcess<ModelCalls> = PerProcess::new();
    *SCHEDULE.get(|| {
        let schedule = parse_schedule(shipped("schedule")).expect("valid shipped schedule");
        ModelCalls {
            mode: schedule.mode.expect("shipped schedule mode"),
            window: schedule.window.expect("shipped schedule window") as usize,
            balanced_cutoff_ms: schedule
                .balanced_cutoff_ms
                .expect("shipped speculation limit"),
        }
    })
}

fn parse_schedule(node: &Node) -> Result<ScheduleConfig> {
    let path = "schedule";
    mapping(
        node,
        path,
        path,
        &["mode", "window", "costs", "balanced_cutoff_ms"],
    )?;
    let mode = node
        .get("mode")
        .map(|value| match value.as_str() {
            Some("cost") => Ok(Mode::Cost),
            Some("balanced") => Ok(Mode::Balanced),
            Some("aggressive") => Ok(Mode::Aggressive),
            _ => Err(ConfigurationError::at(
                format!("{path}.mode"),
                format!("{path}.mode must be 'cost', 'balanced' or 'aggressive'"),
            )),
        })
        .transpose()?;
    let window = node
        .get("window")
        .map(|value| {
            value
                .as_i64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n != 0)
                .ok_or_else(|| {
                    ConfigurationError::at(
                        format!("{path}.window"),
                        format!("{path}.window must be a positive 32-bit integer"),
                    )
                })
        })
        .transpose()?;
    let balanced_cutoff_ms = node
        .get("balanced_cutoff_ms")
        .map(|value| costs::cost(value, "schedule.balanced_cutoff_ms"))
        .transpose()?;
    Ok(ScheduleConfig {
        mode,
        window,
        balanced_cutoff_ms,
    })
}

/// `_limit_flag`: a real boolean, nothing else.
fn flag(name: &str, field: &str, node: &Node) -> Result<bool> {
    match node.value {
        Value::Bool(flag) => Ok(flag),
        _ => Err(ConfigurationError::at(
            field,
            format!("{name} must be true or false, got {}", node.repr()),
        )),
    }
}

/// `_reject_unknown_fields`'s unknown-field error.
fn unknown_fields(owner: &str, path: &str, unknown: &[&str]) -> ConfigurationError {
    let label = if unknown.len() == 1 {
        "field"
    } else {
        "fields"
    };
    let names: Vec<String> = unknown
        .iter()
        .map(|name| crate::foundation::quoting::py_repr_str(name))
        .collect();
    let field = if path.is_empty() {
        unknown[0].to_owned()
    } else {
        format!("{path}.{}", unknown[0])
    };
    let hint = if path.ends_with(".spans.input") {
        ". To keep a suffix, write model(alias).spans(messages, last_chars=N) in the rule"
    } else {
        ""
    };
    ConfigurationError::at(
        field,
        format!("{owner} has unknown {label}: {}{hint}", names.join(", ")),
    )
}

/// `_mapping(value, owner, allowed)`: a mapping that names only `allowed` fields.
fn mapping<'a>(
    node: &'a Node,
    owner: &str,
    path: &str,
    allowed: &[&str],
) -> Result<&'a [(String, Node)]> {
    let Some(entries) = node.as_map() else {
        return Err(ConfigurationError::at(
            path,
            format!("{owner} must be a mapping"),
        ));
    };
    let mut unknown: Vec<&str> = entries
        .iter()
        .map(|(key, _)| key.as_str())
        .filter(|key| !allowed.contains(key))
        .collect();
    unknown.sort_unstable();
    if !unknown.is_empty() {
        return Err(unknown_fields(owner, path, &unknown));
    }
    Ok(entries)
}

/// The entry `key` of `entries`.
fn get<'a>(entries: &'a [(String, Node)], key: &str) -> Option<&'a Node> {
    entries
        .iter()
        .find_map(|(name, node)| (name == key).then_some(node))
}

/// `_required_string`.
fn required_string(
    entries: &[(String, Node)],
    name: &str,
    owner: &str,
    path: &str,
) -> Result<String> {
    match get(entries, name).and_then(Node::as_str) {
        Some(text) if !text.is_empty() => Ok(text.to_owned()),
        _ => Err(ConfigurationError::at(
            format!("{path}.{name}"),
            format!("{owner} requires a non-empty '{name}' string"),
        )),
    }
}

/// `_optional_string`.
fn optional_string(
    entries: &[(String, Node)],
    name: &str,
    owner: &str,
    path: &str,
) -> Result<Option<String>> {
    match get(entries, name) {
        None => Ok(None),
        Some(node) if node.is_null() => Ok(None),
        Some(node) => match node.as_str() {
            Some(text) if !text.is_empty() => Ok(Some(text.to_owned())),
            _ => Err(ConfigurationError::at(
                format!("{path}.{name}"),
                format!("{owner} '{name}' must be a non-empty string or null"),
            )),
        },
    }
}

/// `_required_int`.
fn required_int(
    entries: &[(String, Node)],
    name: &str,
    owner: &str,
    path: &str,
    minimum: i64,
) -> Result<i64> {
    match get(entries, name).and_then(Node::as_i64) {
        Some(value) if value >= minimum => Ok(value),
        _ => Err(ConfigurationError::at(
            format!("{path}.{name}"),
            format!("{owner} requires an integer '{name}' of at least {minimum}"),
        )),
    }
}

/// `_resolve_environment_reference`: a value that is exactly `${NAME}` is the variable's
/// value; an unset or empty variable fails.
fn environment_reference(
    value: Option<String>,
    owner: &str,
    field: &str,
) -> Result<Option<String>> {
    let Some(text) = value else {
        return Ok(None);
    };
    let Some(name) = text
        .strip_prefix("${")
        .and_then(|rest| rest.strip_suffix('}'))
        .filter(|name| {
            let mut chars = name.chars();
            chars
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        })
    else {
        return Ok(Some(text));
    };
    match std::env::var(name) {
        Ok(resolved) if !resolved.is_empty() => Ok(Some(resolved)),
        _ => Err(ConfigurationError::at(
            field,
            format!("{owner} references unset environment variable '{name}'"),
        )),
    }
}
