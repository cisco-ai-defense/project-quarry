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

//! Model aliases and their operation settings.

use crate::foundation::numbers::Int;
use crate::services::json::Json as Exact;
use indexmap::{IndexMap, IndexSet};

use serde_json::{Value as Json, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use super::value::{Node, Value};
use super::{
    ConfigurationError, Result, environment_reference, get, mapping, optional_string, required_int,
    required_string,
};
use std::sync::Arc;

use crate::extension;
use crate::extension::Cutter;
use crate::template::builders::split_sample;
use crate::tokens::{LocalTokenizer, PinnedTokenizer};

/// The adapter an alias that names none uses.
pub const DEFAULT_ADAPTER: &str = "litellm";

/// Whether the score builder `builder` counts its prompt as texts with the alias's tokenizer:
/// a builder the build's extension marks so.
#[must_use]
pub fn counts_texts(builder: &str) -> bool {
    extension::record_plan(builder)
        .is_some_and(|plan| !matches!(plan.render, extension::Render::Evidence))
}

/// Whether the score builder `builder`'s prompt is two texts.
#[must_use]
pub fn text_pair(builder: &str) -> bool {
    builder == "constitution_pair"
        || extension::builder(builder).is_some_and(|b| b.text_pair)
        || extension::record_plan(builder)
            .is_some_and(|plan| matches!(plan.render, extension::Render::Evidence))
}

/// The score builders that read a sample template, `score.input.<builder>` (S-E-30).
fn sample_template_builders() -> impl Iterator<Item = &'static str> {
    extension::installed()
        .builders
        .iter()
        .filter(|builder| builder.sample_template)
        .map(|builder| builder.name)
}

/// `tokens`: the alias's tokenizer (S-E-38).
#[derive(Clone, Debug, PartialEq)]
pub struct TokensConfig {
    /// `adapter`: `hf_tokenizer` for a declared local tokenizer, `vllm` for a remote count, a
    /// host-counting adapter of the build, or an application adapter.
    pub adapter: String,
    /// `endpoint`.
    pub endpoint: Option<String>,
    /// `output.count`, the reply field of a count.
    pub count_field: Option<String>,
    /// `model`: a Hub repository or a local path.
    pub model: Option<String>,
    /// `revision`.
    pub revision: Option<String>,
    /// Local tokenizer asset and its SHA-256 digest.
    pub tokenizer_file: Option<String>,
    /// The digest of `tokenizer_file`.
    pub sha256: Option<String>,
    pub(crate) pinned_tokenizer: Option<PinnedTokenizer>,
    /// `margin`.
    pub margin: Option<i64>,
    /// `margin_per_message`.
    pub margin_per_message: Option<i64>,
}

/// `windows` (S-E-55, S-E-57).
#[derive(Clone, PartialEq, Eq)]
pub struct WindowsConfig {
    /// `tokens` or `chars`.
    pub unit: String,
    /// `size`.
    pub size: i64,
    /// `overlap`.
    pub overlap: i64,
    /// `cutter`: a preset, or None for plain windows.
    pub cutter: Option<String>,
    /// Inline adapter operations, mutually exclusive with a named preset.
    pub plan: Option<Cutter>,
    /// Whether windows away from the head carry the starting message's role.
    pub role_prefix: bool,
}

impl std::fmt::Debug for WindowsConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut fields = formatter.debug_struct("WindowsConfig");
        fields
            .field("unit", &self.unit)
            .field("size", &self.size)
            .field("overlap", &self.overlap)
            .field("cutter", &self.cutter);
        if let Some(plan) = self.plan {
            fields.field("plan", &plan);
        }
        // Windowing and request identities use this spelling. A disabled setting is equivalent
        // to an older configuration without it.
        if self.role_prefix {
            fields.field("role_prefix", &self.role_prefix);
        }
        fields.finish()
    }
}

/// One side of `score.output.answer_tokens`: one token or several.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AnswerTokens {
    /// One token.
    One(String),
    /// Several, in order.
    Many(Vec<String>),
}

impl AnswerTokens {
    /// The tokens in order.
    #[must_use]
    pub fn tokens(&self) -> Vec<&str> {
        match self {
            AnswerTokens::One(token) => vec![token],
            AnswerTokens::Many(tokens) => tokens.iter().map(String::as_str).collect(),
        }
    }

    /// The side as JSON: the one token, or the list.
    #[must_use]
    pub fn to_json(&self) -> Json {
        match self {
            AnswerTokens::One(token) => json!(token),
            AnswerTokens::Many(tokens) => json!(tokens),
        }
    }
}

/// `score.output.json_verdict`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonVerdict {
    /// `verdict`.
    pub verdict: String,
    /// `reason`.
    pub reason: Option<String>,
    /// `confidence`.
    pub confidence: Option<String>,
}

/// A sample template, `score.input.<builder>` of a builder that reads one, with the template
/// split at `{sample}` and its doubled braces undoubled (S-E-30).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SampleTemplate {
    /// `template` as written.
    pub template: String,
    /// `nonce`.
    pub nonce: String,
    /// The text before `{sample}`.
    pub prefix: String,
    /// The text after `{sample}`.
    pub suffix: String,
}

/// `score` (S-E-4).
#[derive(Clone, Debug, PartialEq)]
pub struct ScoreConfig {
    /// `input.builder`, default `constitution`.
    pub message_builder: String,
    /// `input.boundary_seed`: an integer of any size, as canonical decimal digits.
    pub boundary_seed: String,
    /// Adapter-supplied record operations.
    pub split: Option<extension::RecordPlan<String>>,
    /// `output.answer_tokens.negative`.
    pub negative_token: Option<AnswerTokens>,
    /// `output.answer_tokens.positive`.
    pub positive_token: Option<AnswerTokens>,
    /// `output.probabilities`.
    pub probabilities_field: Option<String>,
    /// `output.json_verdict`.
    pub json_verdict: Option<JsonVerdict>,
    /// `output.calibration` (S-E-19, S-E-20).
    pub calibration: Option<Calibration>,
    /// `input.reasoning.max_tokens`.
    pub reasoning_max_tokens: Option<i64>,
    /// `input.max_input_tokens`.
    pub max_input_tokens: Option<i64>,
    /// `input.request`, provider-native and sent as written (S-E-63).
    pub request: Option<Node>,
    /// `input.<builder>` of a builder that reads a sample template.
    pub sample_template: Option<SampleTemplate>,
}

/// A score calibration (S-E-20): a callback loaded by name, or an inline or file-backed
/// table read by linear interpolation.
#[derive(Clone, Debug, PartialEq)]
pub enum Calibration {
    /// A reference for the host's calibrator loader, with the native rejection if probed.
    Loaded {
        /// The resolved reference passed to the loader.
        name: String,
        /// Why the candidate file could not load in Rust.
        native_error: Option<String>,
    },
    /// A table.
    Table(CalibrationTable),
    /// A table decoded from a reference. An already-registered callback is unused.
    Joblib(CalibrationTable),
}

/// A calibration table (S-E-20): an input scale in (0, 1] and at least two
/// `[scaled input, calibrated]` points. Inputs increase strictly from 0 to 1,
/// and every value is in [0, 1].
#[derive(Clone, Debug, PartialEq)]
pub struct CalibrationTable {
    input_scale: f64,
    points: Arc<[(f64, f64)]>,
    scaled_sha256: Option<Arc<str>>,
}

impl CalibrationTable {
    /// The table of `points`, or why they are no table: the end of `{owner} table ...`.
    ///
    /// # Errors
    ///
    /// Fewer than two points, a value outside [0, 1], or raw values that do not increase
    /// strictly from 0 to 1.
    pub fn new(points: Vec<(f64, f64)>) -> std::result::Result<CalibrationTable, &'static str> {
        Self::with_input_scale(points, 1.0)
    }

    #[expect(clippy::float_cmp, reason = "a table's end points are exactly 0 and 1")]
    pub(super) fn with_input_scale(
        points: Vec<(f64, f64)>,
        input_scale: f64,
    ) -> std::result::Result<CalibrationTable, &'static str> {
        if !(input_scale > 0.0 && input_scale <= 1.0) {
            return Err("input scale must be in (0, 1]");
        }
        if points.len() < 2 {
            return Err("must be a list of at least two [raw, calibrated] points");
        }
        if !points
            .iter()
            .all(|(raw, calibrated)| (0.0..=1.0).contains(raw) && (0.0..=1.0).contains(calibrated))
        {
            return Err("values must be numbers in [0, 1]");
        }
        let increasing = points.windows(2).all(|pair| pair[0].0 < pair[1].0);
        if !increasing || points[0].0 != 0.0 || points[points.len() - 1].0 != 1.0 {
            return Err("raw values must increase strictly from 0 to 1");
        }
        let scaled_sha256 = (input_scale < 1.0).then(|| {
            let mut digest = Sha256::new();
            digest.update(b"quarry.scaled-calibration-table.v1\0");
            digest.update(input_scale.to_le_bytes());
            for &(x, y) in &points {
                digest.update(x.to_le_bytes());
                digest.update(y.to_le_bytes());
            }
            let mut hex = String::with_capacity(64);
            for byte in digest.finalize() {
                write!(hex, "{byte:02x}").expect("writing to a String");
            }
            Arc::from(hex)
        });
        Ok(CalibrationTable {
            input_scale,
            points: Arc::from(points),
            scaled_sha256,
        })
    }

    /// The points in scaled input coordinates, in order.
    #[must_use]
    pub fn points(&self) -> &[(f64, f64)] {
        &self.points
    }

    /// Scale `raw`, a score in [0, 1], then read or interpolate the calibrated value.
    #[must_use]
    #[expect(clippy::float_cmp, reason = "an exact knot returns its fitted value")]
    pub fn interpolate(&self, raw: f64) -> f64 {
        let scaled = raw * self.input_scale;
        let points = &*self.points;
        let above = points.partition_point(|(point, _)| *point < scaled);
        if let Some((point, calibrated)) = points.get(above)
            && *point == scaled
        {
            return *calibrated;
        }
        let above = above.clamp(1, points.len() - 1);
        let ((x0, y0), (x1, y1)) = (points[above - 1], points[above]);
        let width = x1 - x0;
        let change = y1 - y0;
        let distance = scaled - x0;
        // Match NumPy's operation order for scaled tables. Keep the existing order for
        // unscaled tables and for any subnormal interval with an overflowing slope.
        if self.input_scale < 1.0 {
            let slope = change / width;
            if slope.is_finite() {
                return slope * distance + y0;
            }
        }
        distance / width * change + y0
    }
}

impl Calibration {
    /// The reference for the host's calibrator loader, when a callback is needed.
    #[must_use]
    pub fn callback_name(&self) -> Option<&str> {
        match self {
            Self::Loaded { name, .. } => Some(name),
            Self::Table(_) | Self::Joblib(_) => None,
        }
    }

    /// The reason a file reference needs the host's calibrator loader.
    #[must_use]
    pub fn native_error(&self) -> Option<&str> {
        match self {
            Self::Loaded { native_error, .. } => native_error.as_deref(),
            Self::Table(_) | Self::Joblib(_) => None,
        }
    }

    fn fingerprint_json(&self) -> Json {
        if let Self::Table(table) | Self::Joblib(table) = self
            && let Some(digest) = &table.scaled_sha256
        {
            return json!({"scaled_table_sha256": digest.as_ref()});
        }
        self.to_json()
    }

    /// The effective calibration: a callback name, or the points and any non-identity scale.
    #[must_use]
    pub fn to_json(&self) -> Json {
        match self {
            Calibration::Loaded { name, .. } => json!(name),
            Calibration::Table(table) | Calibration::Joblib(table) => {
                let mut value = json!({"table": table.points()});
                if !table.input_scale.total_cmp(&1.0).is_eq() {
                    value["input_scale"] = json!(table.input_scale);
                }
                value
            }
        }
    }
}

/// `output.calibration`: a callback reference, a table, an `FPRCal` file, or null (S-E-20).
fn calibration(
    output: &[(String, Node)],
    owner: &str,
    path: &str,
    config_dir: &Path,
) -> Result<Option<Calibration>> {
    fn list(node: &Node) -> Option<&[Node]> {
        match &node.value {
            Value::Seq(items) => Some(items),
            _ => None,
        }
    }
    let field = format!("{path}.calibration");
    let Some(table) = get(output, "calibration").filter(|node| node.as_map().is_some()) else {
        let name = optional_string(output, "calibration", owner, path)?;
        return Ok(environment_reference(name, owner, &field)?.map(|name| {
            let native_error = if Path::new(&name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("joblib"))
            {
                let artifact = config_dir.join(super::expand_user(&name));
                match super::fprcal::load(&artifact) {
                    Ok(table) => return Calibration::Joblib(table),
                    Err(error) => Some(error),
                }
            } else {
                None
            };
            Calibration::Loaded { name, native_error }
        }));
    };
    let owner = format!("{owner} calibration");
    let entries = mapping(table, &owner, &field, &["table", "input_scale"])?;
    let fail = |message: &str| {
        ConfigurationError::at(format!("{field}.table"), format!("{owner} table {message}"))
    };
    let number = |node: &Node| match &node.value {
        Value::Int(digits) => digits.parse::<f64>().ok(),
        Value::Float(value) => Some(*value),
        _ => None,
    };
    let points = get(entries, "table")
        .and_then(list)
        .filter(|points| points.len() >= 2)
        .ok_or_else(|| fail("must be a list of at least two [raw, calibrated] points"))?
        .iter()
        .map(|point| match list(point) {
            Some([raw, calibrated]) => match (number(raw), number(calibrated)) {
                (Some(raw), Some(calibrated)) => Ok((raw, calibrated)),
                _ => Err(fail("values must be numbers in [0, 1]")),
            },
            _ => Err(fail(
                "must be a list of at least two [raw, calibrated] points",
            )),
        })
        .collect::<Result<Vec<_>>>()?;
    let input_scale = match get(entries, "input_scale") {
        None => 1.0,
        Some(node) => number(node)
            .filter(|scale| *scale > 0.0 && *scale <= 1.0)
            .ok_or_else(|| {
                ConfigurationError::at(
                    format!("{field}.input_scale"),
                    format!("{owner} input scale must be in (0, 1]"),
                )
            })?,
    };
    CalibrationTable::with_input_scale(points, input_scale)
        .map(|table| Some(Calibration::Table(table)))
        .map_err(fail)
}

/// `classify` (S-E-5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassifyConfig {
    /// `output.class_index`.
    pub class_index: i64,
    /// `input.builder`.
    pub input_builder: Option<String>,
    /// `input.max_input_tokens`.
    pub max_input_tokens: Option<i64>,
}

/// `spans` (S-E-9).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanConfig {
    /// `output.class_index`.
    pub class_index: Option<i64>,
    /// `input.builder`.
    pub input_builder: Option<String>,
    /// `input.max_input_tokens`.
    pub max_input_tokens: Option<i64>,
}

/// `complete` (S-E-7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompleteConfig {
    /// `output.response_schema` as compact JSON text.
    pub response_schema: Option<String>,
    /// `input.max_input_tokens`.
    pub max_input_tokens: Option<i64>,
}

/// One model alias (S-G-63), with what it extends merged in.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    /// `adapter`.
    pub adapter: String,
    /// `model`.
    pub model: String,
    /// `endpoint`.
    pub endpoint: Option<String>,
    /// `aws_profile`.
    pub aws_profile: Option<String>,
    /// `region`.
    pub region: Option<String>,
    /// `tokens`.
    pub tokens: Option<TokensConfig>,
    /// `score`.
    pub score: Option<ScoreConfig>,
    /// `spans.output.category`.
    pub category: Option<String>,
    /// `classify`.
    pub classify: Option<ClassifyConfig>,
    /// `spans`.
    pub spans: Option<SpanConfig>,
    /// `complete`.
    pub complete: Option<CompleteConfig>,
    /// `windows`.
    pub windows: Option<WindowsConfig>,
    /// `revision`.
    pub revision: Option<String>,
    /// The section named after its provider adapter (`PROVIDER_ADAPTERS`), as written; the
    /// adapter checks it.
    pub provider: Option<Node>,
}

impl ModelConfig {
    /// Settings for a reply shared between serving locations.
    pub(crate) fn shared_request_settings(&self) -> Self {
        let mut shared = self.clone();
        shared.endpoint = None;
        shared.aws_profile = None;
        shared.region = None;
        if let Some(tokens) = &mut shared.tokens {
            tokens.endpoint = None;
        }
        shared
    }

    /// Settings that can shape an ordinary provider classification request.
    pub(crate) fn classify_request_settings(&self) -> Exact {
        super::with_exact_fields(
            json!({
                "adapter": self.adapter,
                "aws_profile": self.aws_profile,
                "region": self.region,
                "input_builder": self.classify.as_ref().and_then(|c| c.input_builder.as_deref()),
                "max_input_tokens": self.classify.as_ref().and_then(|c| c.max_input_tokens),
            }),
            [(
                "provider",
                Exact::from(self.provider.as_ref().map(node_json)),
            )],
        )
    }

    /// Settings sent with a completion or read to validate its reply.
    pub(crate) fn completion_request_settings(&self) -> Exact {
        super::with_exact_fields(
            json!({
                "adapter": self.adapter,
                "aws_profile": self.aws_profile,
                "region": self.region,
                "complete": self.complete.as_ref().map(|complete| json!({
                    "response_schema": complete.response_schema,
                })),
            }),
            [("provider", self.provider.as_ref().map(node_json).into())],
        )
    }

    /// Whether the score reads the written answer token instead of probabilities.
    #[must_use]
    pub fn score_reads_written_token(&self) -> bool {
        self.score
            .as_ref()
            .is_some_and(|score| score.probabilities_field.is_none())
            && extension::adapter(&self.adapter)
                .is_some_and(|adapter| adapter.score_output == extension::ScoreOutput::WrittenToken)
    }

    /// Whether the alias configures what `model(alias).<operation>()` needs (S-E-1, as
    /// Quarry's `InferenceModelConfig.serves`): `score`, `classify` and `spans` their
    /// sections, `complete` nothing, `input_tokens` and `split` a tokenizer that counts a
    /// request (`output.count`) or a score builder that counts texts, and the window cuts
    /// windows in their unit; `classify_windows` (a classification of a token window's IDs,
    /// S-E-56) a classify section beside token windows; `trim_<op>`, a `trim()` of `<op>`'s
    /// messages measured as `<op>` sends them (S-E-52), a tokenizer that counts a request or
    /// an `<op>` that counts its input as texts (an input builder's text, a two-text score
    /// prompt), as Quarry's resource manager checks a trimmed input; `room_<op>`, a
    /// `trim()` of `<op>`'s messages with its size left out (S-E-53), `<op>.input.max_input_tokens`;
    /// `spans_unthresholded`, a `spans()` call without a threshold, a spans section without
    /// `output.class_index` (S-E-9). An unknown operation is not served.
    #[must_use]
    pub fn serves(&self, operation: &str) -> bool {
        match operation {
            "score" => self.score.is_some(),
            "classify" => self.classify.is_some(),
            "spans" => self.spans.is_some(),
            "spans_unthresholded" => self
                .spans
                .as_ref()
                .is_some_and(|spans| spans.class_index.is_none()),
            "complete" => true,
            "input_tokens" | "split" => self.tokens.as_ref().is_some_and(|tokens| {
                tokens.count_field.is_some()
                    || self.score.as_ref().is_some_and(|score| {
                        let builder = score.message_builder.as_str();
                        score.split.is_some()
                            || counts_texts(builder)
                            || score.max_input_tokens.is_some() && text_pair(builder)
                    })
            }),
            "trim_score" | "trim_classify" | "trim_spans" | "trim_complete" => {
                self.tokens.as_ref().is_some_and(|tokens| {
                    tokens.count_field.is_some()
                        || match operation {
                            "trim_score" => self
                                .score
                                .as_ref()
                                .is_some_and(|score| text_pair(&score.message_builder)),
                            "trim_classify" => self
                                .classify
                                .as_ref()
                                .is_some_and(|classify| classify.input_builder.is_some()),
                            "trim_spans" => self
                                .spans
                                .as_ref()
                                .is_some_and(|spans| spans.input_builder.is_some()),
                            _ => false,
                        }
                })
            }
            // A trim with its size left out is cut to the room under the operation's limit
            // (S-E-53).
            "room_score" => self
                .score
                .as_ref()
                .is_some_and(|s| s.max_input_tokens.is_some()),
            "room_classify" => self
                .classify
                .as_ref()
                .is_some_and(|c| c.max_input_tokens.is_some()),
            "room_spans" => self
                .spans
                .as_ref()
                .is_some_and(|s| s.max_input_tokens.is_some()),
            "room_complete" => self
                .complete
                .as_ref()
                .is_some_and(|c| c.max_input_tokens.is_some()),
            "token_windows" => self.windows.as_ref().is_some_and(|w| w.unit == "tokens"),
            "char_windows" => self.windows.as_ref().is_some_and(|w| w.unit == "chars"),
            "classify_windows" => {
                self.classify.is_some() && self.windows.as_ref().is_some_and(|w| w.unit == "tokens")
            }
            _ => false,
        }
    }

    /// The alias as JSON in `InferenceModelConfig`'s field names, for its read-only Python view.
    #[must_use]
    pub fn to_json(&self) -> Exact {
        self.json_with_score(ScoreConfig::to_json, WindowsConfig::to_json)
    }

    // Scaled tables include their content digest in identities (S-F-39, S-G-42).
    pub(crate) fn fingerprint_json(&self) -> Exact {
        self.json_with_score(
            ScoreConfig::fingerprint_json,
            WindowsConfig::fingerprint_json,
        )
    }

    fn json_with_score(
        &self,
        score: fn(&ScoreConfig) -> Exact,
        windows: fn(&WindowsConfig) -> Json,
    ) -> Exact {
        super::with_exact_fields(
            json!({
                "adapter": self.adapter,
                "model": self.model,
                "endpoint": self.endpoint,
                "aws_profile": self.aws_profile,
                "region": self.region,
                "category": self.category,
                "classify": self.classify.as_ref().map(ClassifyConfig::to_json),
                "spans": self.spans.as_ref().map(SpanConfig::to_json),
                "complete": self.complete.as_ref().map(CompleteConfig::to_json),
                "windows": self.windows.as_ref().map(windows),
                "revision": self.revision,
            }),
            [
                ("provider", self.provider.as_ref().map(node_json).into()),
                ("score", self.score.as_ref().map(score).into()),
                (
                    "tokens",
                    self.tokens.as_ref().map(TokensConfig::to_json).into(),
                ),
            ],
        )
    }
}

impl TokensConfig {
    /// The section as JSON in the tokenizer configuration's field names.
    #[must_use]
    pub fn to_json(&self) -> Exact {
        Exact::from(json!({
            "adapter": self.adapter,
            "endpoint": self.endpoint,
            "count_field": self.count_field,
            "model": self.model,
            "revision": self.revision,
            "sha256": self.sha256,
            "margin": self.margin,
            "margin_per_message": self.margin_per_message,
            "tokenizer_file": self.tokenizer_file,
        }))
    }
}

impl ScoreConfig {
    /// `boundary_seed` as configured: an integer, or the text that does not read as one.
    #[must_use]
    pub fn boundary_seed_json(&self) -> Exact {
        Int::parse(&self.boundary_seed)
            .map_or_else(|| Exact::from(self.boundary_seed.as_str()), Exact::Int)
    }

    /// The section as JSON in `ScoreConfig`'s field names.
    #[must_use]
    pub fn to_json(&self) -> Exact {
        self.json_with_calibration(Calibration::to_json, None)
    }

    fn fingerprint_json(&self) -> Exact {
        self.json_with_calibration(
            Calibration::fingerprint_json,
            self.registered_plan().as_ref(),
        )
    }

    /// The builder's trim measure still applies when an inline plan overrides split.
    pub(crate) fn registered_plan(&self) -> Option<extension::RecordPlan<String>> {
        extension::record_plan(&self.message_builder).map(|plan| plan.owned())
    }

    fn json_with_calibration(
        &self,
        calibration: fn(&Calibration) -> Json,
        registered: Option<&extension::RecordPlan<String>>,
    ) -> Exact {
        let mut plain = json!({
            "message_builder": self.message_builder,
            "negative_token": self.negative_token.as_ref().map(AnswerTokens::to_json),
            "positive_token": self.positive_token.as_ref().map(AnswerTokens::to_json),
            "probabilities_field": self.probabilities_field,
            "json_verdict": self.json_verdict.as_ref().map(JsonVerdict::to_json),
            "calibration": self.calibration.as_ref().map(calibration),
            "reasoning_max_tokens": self.reasoning_max_tokens,
            "max_input_tokens": self.max_input_tokens,
        });
        if let Some(plan) = self.split.as_ref().or(registered) {
            plain["split"] = json!(plan);
        }
        if let Some(plan) = registered {
            plain["trim_measure"] = json!(plan);
        }
        let extras = [
            ("boundary_seed", self.boundary_seed_json()),
            ("request", self.request.as_ref().map(node_json).into()),
        ];
        super::with_exact_fields(
            plain,
            extras
                .into_iter()
                .chain(sample_template_builders().map(|builder| {
                    (
                        builder,
                        self.sample_template
                            .as_ref()
                            .filter(|_| self.message_builder == builder)
                            .map_or(Exact::Null, |sample| Exact::from(sample.to_json())),
                    )
                })),
        )
    }
}

impl JsonVerdict {
    /// The section as JSON in `JsonVerdictConfig`'s field names.
    #[must_use]
    pub fn to_json(&self) -> Json {
        json!({"verdict": self.verdict, "reason": self.reason, "confidence": self.confidence})
    }
}

impl SampleTemplate {
    /// The section as JSON in `SampleTemplateConfig`'s field names.
    #[must_use]
    pub fn to_json(&self) -> Json {
        json!({"template": self.template, "nonce": self.nonce})
    }
}

impl ClassifyConfig {
    /// The section as JSON in `ClassifyConfig`'s field names.
    #[must_use]
    pub fn to_json(&self) -> Json {
        json!({
            "class_index": self.class_index,
            "input_builder": self.input_builder,
            "max_input_tokens": self.max_input_tokens,
        })
    }
}

impl SpanConfig {
    /// The section as JSON in `SpanConfig`'s field names.
    #[must_use]
    pub fn to_json(&self) -> Json {
        json!({
            "class_index": self.class_index,
            "input_builder": self.input_builder,
            "max_input_tokens": self.max_input_tokens,
        })
    }
}

impl CompleteConfig {
    /// The section as JSON in `CompleteConfig`'s field names.
    #[must_use]
    pub fn to_json(&self) -> Json {
        json!({"response_schema": self.response_schema, "max_input_tokens": self.max_input_tokens})
    }
}

impl WindowsConfig {
    fn fingerprint_json(&self) -> Json {
        let mut value = self.to_json();
        if let Some(name) = &self.cutter {
            value["cutter"] = json!(extension::cutter(name).expect("validated cutter"));
        }
        value
    }

    /// The section as JSON in `WindowsConfig`'s field names.
    #[must_use]
    pub fn to_json(&self) -> Json {
        let mut json = json!({
            "unit": self.unit,
            "size": self.size,
            "overlap": self.overlap,
            "cutter": self.cutter,
        });
        if let Some(plan) = self.plan {
            json["cutter"] = json!(plan);
        }
        if self.role_prefix {
            json["role_prefix"] = json!(true);
        }
        json
    }
}

/// A configuration value as exact JSON, at any depth.
///
/// # Panics
/// An integer node contains invalid decimal digits. Configuration loading rejects it.
#[must_use]
pub fn node_json(node: &Node) -> Exact {
    match &node.value {
        Value::Null => Exact::Null,
        Value::Bool(value) => Exact::Bool(*value),
        Value::Int(digits) => Exact::Int(Int::parse(digits).expect("configuration integer digits")),
        Value::Float(value) => Exact::Float(*value),
        Value::Str(text) => Exact::from(text.as_str()),
        Value::Seq(items) => Exact::Array(items.iter().map(node_json).collect()),
        Value::Map(entries) => {
            let fields: std::collections::BTreeMap<_, _> = entries
                .iter()
                .map(|(name, item)| (name.as_str(), node_json(item)))
                .collect();
            Exact::object(fields)
        }
    }
}

/// What makes a `score.input.request` value one no request body carries: `key` is the dotted
/// path below `request` (empty for the request itself), and `text` what is wrong with it.
#[derive(Debug)]
pub struct RequestFault {
    /// `.temperature`, `.stop.0`, or empty.
    pub key: String,
    /// The fault, as the message's predicate.
    pub text: String,
}

/// `score.input.request` as the exact JSON fields merged into a provider request.
///
/// # Errors
/// A request that is not a mapping or holds a non-finite number.
pub fn request_body(
    request: &Node,
) -> std::result::Result<std::collections::BTreeMap<String, Exact>, RequestFault> {
    fn check(node: &Node, key: &str) -> std::result::Result<(), RequestFault> {
        match &node.value {
            Value::Int(digits) if !super::canonical_digits(digits) => Err(RequestFault {
                key: key.to_owned(),
                text: "must write integers in canonical decimal digits".to_owned(),
            }),
            Value::Float(value) if !value.is_finite() => Err(RequestFault {
                key: key.to_owned(),
                text: "must hold only mappings, lists, text, numbers and booleans".to_owned(),
            }),
            Value::Seq(items) => items
                .iter()
                .enumerate()
                .try_for_each(|(at, item)| check(item, &format!("{key}.{at}"))),
            Value::Map(entries) => entries
                .iter()
                .try_for_each(|(name, item)| check(item, &format!("{key}.{name}"))),
            _ => Ok(()),
        }
    }
    let Value::Map(entries) = &request.value else {
        return Err(RequestFault {
            key: String::new(),
            text: "must be a mapping of argument names".to_owned(),
        });
    };
    check(request, "")?;
    Ok(entries
        .iter()
        .map(|(name, item)| (name.clone(), node_json(item)))
        .collect())
}

/// What the `models` block yields.
pub(super) struct Models {
    pub aliases: IndexMap<String, ModelConfig>,
    pub descriptions: IndexMap<String, String>,
    pub display_names: IndexMap<String, String>,
    pub counts_within_bytes: IndexSet<String>,
}

/// The alias fields other than the operation blocks.
const MODEL_FIELDS: [&str; 8] = [
    "description",
    "display_name",
    "adapter",
    "model",
    "endpoint",
    "aws_profile",
    "region",
    "revision",
];

/// The Rust engine's provider adapters (`crate::providers`): an alias of one may hold a section
/// named after it, whose fields that adapter checks when it is built.
pub const PROVIDER_ADAPTERS: [&str; 8] = [
    "openai",
    "azure_openai",
    "anthropic",
    "vertex",
    "gemini",
    "bedrock",
    "vllm",
    "openai_compatible",
];

/// One operation block: its own fields and its `input` and `output` fields.
struct Section {
    name: &'static str,
    own: &'static [&'static str],
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
}

/// The operation blocks, in `_MODEL_SECTIONS`' order.
const SECTIONS: [Section; 6] = [
    Section {
        name: "spans",
        own: &[],
        inputs: &["builder", "max_input_tokens"],
        outputs: &["class_index", "category"],
    },
    Section {
        name: "classify",
        own: &[],
        inputs: &["builder", "max_input_tokens"],
        outputs: &["class_index"],
    },
    Section {
        name: "tokens",
        own: &[
            "adapter",
            "endpoint",
            "model",
            "revision",
            "tokenizer_file",
            "margin",
            "margin_per_message",
            "counts_within_bytes",
            "sha256",
        ],
        inputs: &[],
        outputs: &["count"],
    },
    Section {
        name: "windows",
        own: &["cutter", "unit", "size", "overlap"],
        inputs: &[],
        outputs: &[],
    },
    Section {
        name: "score",
        own: &[],
        inputs: &[
            "builder",
            "boundary_seed",
            "split",
            "reasoning",
            "max_input_tokens",
            "request",
        ],
        outputs: &[
            "answer_tokens",
            "probabilities",
            "json_verdict",
            "calibration",
        ],
    },
    Section {
        name: "complete",
        own: &[],
        inputs: &["max_input_tokens"],
        outputs: &["response_schema"],
    },
];

fn section(name: &str) -> &'static Section {
    SECTIONS
        .iter()
        .find(|s| s.name == name)
        .unwrap_or(&SECTIONS[0])
}

fn alias_fields() -> Vec<&'static str> {
    let mut fields: Vec<&str> = MODEL_FIELDS.to_vec();
    fields.extend(SECTIONS.iter().map(|s| s.name));
    fields.extend(PROVIDER_ADAPTERS);
    fields
}

/// The installed extension's checks of an alias or template's written entries.
fn extension_checks(entries: &[(String, Node)], owner: &str, path: &str) -> Result<()> {
    for check in extension::installed().alias_checks {
        check(entries, owner, path)?;
    }
    Ok(())
}

/// A block's own fields, its `input` fields and its `output` fields.
type SectionParts<'a> = (
    &'a [(String, Node)],
    Vec<(String, Node)>,
    Vec<(String, Node)>,
);

/// `_operation_section`: a block's own fields, `input` and `output`, each checked for unknown
/// fields.
fn operation_section<'a>(
    owner: &str,
    path: &str,
    name: &str,
    node: &'a Node,
) -> Result<SectionParts<'a>> {
    let spec = section(name);
    let owner = format!("{owner} {name}");
    let path = format!("{path}.{name}");
    let mut allowed: Vec<&str> = spec.own.to_vec();
    if name == "windows" && extension::installed().role_prefix_builder.is_some() {
        allowed.push("role_prefix");
    }
    let mut inputs = spec.inputs.to_vec();
    if name == "score" {
        inputs.extend(sample_template_builders());
    }
    if !spec.inputs.is_empty() {
        allowed.push("input");
    }
    if !spec.outputs.is_empty() {
        allowed.push("output");
    }
    let fields = mapping(node, &owner, &path, &allowed)?;
    let part = |key: &str, allowed: &[&str]| -> Result<Vec<(String, Node)>> {
        match get(fields, key) {
            None => Ok(Vec::new()),
            Some(node) => Ok(mapping(
                node,
                &format!("{owner} {key}"),
                &format!("{path}.{key}"),
                allowed,
            )?
            .to_vec()),
        }
    };
    Ok((
        fields,
        part("input", &inputs)?,
        part("output", spec.outputs)?,
    ))
}

/// Loads the aliases in the models block.
pub(super) fn parse_models(document: &Node, config_dir: &Path) -> Result<Models> {
    let entries = match document.get("models") {
        None => &[][..],
        Some(node) => node.as_map().ok_or_else(|| {
            ConfigurationError::at("models", "Models must be a mapping of aliases to settings")
        })?,
    };
    let mut out = Models {
        aliases: IndexMap::new(),
        descriptions: IndexMap::new(),
        display_names: IndexMap::new(),
        counts_within_bytes: IndexSet::new(),
    };
    for (name, data) in entries {
        let owner = format!("Inference model '{name}'");
        let path = format!("models.{name}");
        let model = parse_model(name, data, config_dir)?;
        if let Some(check) =
            extension::adapter(&model.adapter).and_then(|adapter| adapter.check_model)
        {
            check(&model, &owner, &path)?;
        }
        let entries = data.as_map().unwrap_or_default();
        if let Some(description) = optional_string(entries, "description", &owner, &path)? {
            out.descriptions.insert(name.clone(), description);
        }
        if let Some(display) = optional_string(entries, "display_name", &owner, &path)? {
            out.display_names.insert(name.clone(), display);
        }
        if let Some(flag) = get(entries, "tokens").and_then(|t| t.get("counts_within_bytes"))
            && super::flag(
                &format!("{owner} tokens counts_within_bytes"),
                &format!("{path}.tokens.counts_within_bytes"),
                flag,
            )?
        {
            out.counts_within_bytes.insert(name.clone());
        }
        out.aliases.insert(name.clone(), model);
    }
    Ok(out)
}

/// `_parse_inference_model`.
fn parse_model(name: &str, data: &Node, config_dir: &Path) -> Result<ModelConfig> {
    let owner = format!("Inference model '{name}'");
    let path = format!("models.{name}");
    if let Some(entries) = data.as_map() {
        extension_checks(entries, &owner, &path)?;
    }
    let entries = mapping(data, &owner, &path, &alias_fields())?;
    let adapter = if get(entries, "adapter").is_some() {
        required_string(entries, "adapter", &owner, &path)?
    } else {
        DEFAULT_ADAPTER.to_owned()
    };
    if get(entries, "adapter").is_some() && adapter == DEFAULT_ADAPTER {
        return Err(ConfigurationError::at(
            format!("{path}.adapter"),
            format!(
                "{owner} uses the default provider router. Omit adapter to route by model prefix"
            ),
        ));
    }
    let model_name = required_string(entries, "model", &owner, &path)?;
    let model_name = environment_reference(Some(model_name), &owner, &format!("{path}.model"))?
        .unwrap_or_default();
    let mut model = ModelConfig {
        adapter,
        model: model_name,
        endpoint: None,
        aws_profile: None,
        region: None,
        tokens: None,
        score: None,
        category: None,
        classify: None,
        spans: None,
        complete: None,
        windows: None,
        revision: None,
        provider: None,
    };
    let route = crate::providers::registry::route(&model);
    let provider = route.as_ref().map(|route| route.adapter);
    model.provider = select_provider_settings(entries, provider, &owner, &path)?;
    for spec in &SECTIONS {
        let Some(node) = get(entries, spec.name) else {
            continue;
        };
        let (own, inputs, output) = operation_section(&owner, &path, spec.name, node)?;
        let place = format!("{path}.{}", spec.name);
        match spec.name {
            "spans" => {
                let (spans, category) = parse_spans(name, &place, &inputs, &output)?;
                model.spans = Some(spans);
                model.category = Some(category);
            }
            "classify" => model.classify = Some(parse_classify(name, &place, &inputs, &output)?),
            "tokens" => model.tokens = Some(parse_tokens(name, &place, own, &output)?),
            "windows" => model.windows = Some(parse_windows(name, &place, own)?),
            "score" => model.score = Some(parse_score(name, &place, &inputs, &output, config_dir)?),
            _ => model.complete = Some(parse_complete(name, &place, &inputs, &output)?),
        }
    }
    check_alias(&owner, &path, &model)?;
    for (field, slot) in [
        ("endpoint", &mut model.endpoint),
        ("aws_profile", &mut model.aws_profile),
        ("region", &mut model.region),
        ("revision", &mut model.revision),
    ] {
        *slot = environment_reference(
            optional_string(entries, field, &owner, &path)?,
            &owner,
            &format!("{path}.{field}"),
        )?;
    }
    for (field, written, applicable) in [
        (
            "aws_profile",
            model.aws_profile.is_some(),
            provider == Some("bedrock"),
        ),
        (
            "region",
            model.region.is_some(),
            matches!(provider, Some("vertex" | "bedrock")),
        ),
    ] {
        if written && !applicable {
            let field = format!("{path}.{field}");
            return Err(ConfigurationError::at(
                &field,
                format!("{owner} cannot use {field} with its provider"),
            )
            .with_reason(super::Reason::InapplicableProviderField));
        }
    }
    Ok(model)
}

fn select_provider_settings(
    entries: &[(String, Node)],
    provider: Option<&str>,
    owner: &str,
    path: &str,
) -> Result<Option<Node>> {
    let mut found = None;
    for section in PROVIDER_ADAPTERS {
        if let Some(settings) = get(entries, section) {
            if provider != Some(section) {
                let field = format!("{path}.{section}");
                return Err(ConfigurationError::at(
                    &field,
                    format!("{owner} {section} settings require the {section} provider"),
                )
                .with_reason(super::Reason::InapplicableProviderField));
            }
            found = Some(settings.clone());
        }
    }
    Ok(found)
}

/// The checks across an alias's blocks, in `_parse_inference_model`'s order.
#[expect(
    clippy::too_many_lines,
    reason = "validation order determines the first error"
)]
fn check_alias(owner: &str, path: &str, model: &ModelConfig) -> Result<()> {
    let err = |field: &str, message: String| {
        Err(ConfigurationError::at(format!("{path}.{field}"), message))
    };
    if model.classify.as_ref().is_some_and(|classifier| {
        classifier.input_builder.is_some() || classifier.max_input_tokens.is_some()
    }) && extension::adapter(&model.adapter).is_some_and(|adapter| adapter.indexed_messages)
    {
        return err(
            "classify.input",
            format!(
                "{owner} classifies indexed messages and cannot use a classify input builder or max_input_tokens"
            ),
        );
    }
    if model.spans.is_some()
        && model
            .classify
            .as_ref()
            .is_some_and(|c| c.input_builder.is_some())
    {
        return err(
            "spans",
            format!("{owner} cannot configure spans with a classify input builder"),
        );
    }
    if model
        .spans
        .as_ref()
        .is_some_and(|s| s.input_builder.is_some())
        && model.classify.is_some()
    {
        return err(
            "classify",
            format!("{owner} cannot classify when its spans render their input"),
        );
    }
    if model.windows.as_ref().is_some_and(|w| w.unit == "tokens") && model.tokens.is_none() {
        return err(
            "windows",
            format!("{owner} windows in tokens require a 'tokens' tokenizer"),
        );
    }
    let classify_builder = model
        .classify
        .as_ref()
        .and_then(|c| c.input_builder.as_ref());
    if model.windows.as_ref().is_some_and(|w| w.role_prefix)
        && let Some(builder) = extension::installed().role_prefix_builder
        && classify_builder.map(String::as_str) != Some(builder)
    {
        let written = classify_builder.map_or_else(
            || "None".to_owned(),
            |name| Node::new(Value::Str(name.clone())).repr(),
        );
        return err(
            "windows.role_prefix",
            format!(
                "{owner} windows role_prefix needs the classify input builder {builder} \
                 (user and assistant messages as 'role: content' lines), not {written}"
            ),
        );
    }
    let limited: Vec<(&str, bool)> = [
        (
            "score",
            model
                .score
                .as_ref()
                .and_then(|s| s.max_input_tokens)
                .map(|_| {
                    model
                        .score
                        .as_ref()
                        .is_some_and(|s| text_pair(&s.message_builder))
                }),
        ),
        (
            "classify",
            model
                .classify
                .as_ref()
                .and_then(|c| c.max_input_tokens.map(|_| c.input_builder.is_some())),
        ),
        (
            "spans",
            model
                .spans
                .as_ref()
                .and_then(|s| s.max_input_tokens.map(|_| s.input_builder.is_some())),
        ),
        (
            "complete",
            model
                .complete
                .as_ref()
                .and_then(|c| c.max_input_tokens.map(|_| false)),
        ),
    ]
    .into_iter()
    .filter_map(|(name, texts)| texts.map(|t| (name, t)))
    .collect();
    for (name, counts_texts) in &limited {
        let Some(tokens) = &model.tokens else {
            return err(
                name,
                format!("{owner} {name} input max_input_tokens requires a 'tokens' tokenizer"),
            );
        };
        if !counts_texts && tokens.count_field.is_none() {
            return err(
                name,
                format!(
                    "{owner} {name} input max_input_tokens counts a request, which needs tokens \
                     output.count"
                ),
            );
        }
    }
    let uses_text_counts = model
        .score
        .as_ref()
        .is_some_and(|s| s.split.is_some() || counts_texts(&s.message_builder))
        || limited.iter().any(|(_, texts)| *texts);
    if let Some(tokens) = &model.tokens
        && tokens.count_field.is_none()
        && model.windows.as_ref().is_none_or(|w| w.unit != "tokens")
        && !uses_text_counts
    {
        // Sorted by name, as Quarry lists them, whatever order the extension declares.
        let mut counting: Vec<String> = extension::installed()
            .builders
            .iter()
            .filter(|builder| counts_texts(builder.name))
            .map(|builder| format!("'{}'", builder.name))
            .collect();
        counting.sort();
        let scores = if counting.is_empty() {
            String::new()
        } else {
            format!(" scores with {},", counting.join(" or "))
        };
        return err(
            "tokens",
            format!(
                "{owner} tokens requires output.count unless the alias cuts windows in \
                 tokens,{scores} or sets an input max_input_tokens counted as texts"
            ),
        );
    }
    Ok(())
}

fn input_limit(inputs: &[(String, Node)], owner: &str, path: &str) -> Result<Option<i64>> {
    if get(inputs, "max_input_tokens").is_some() {
        Ok(Some(required_int(
            inputs,
            "max_input_tokens",
            owner,
            path,
            1,
        )?))
    } else {
        Ok(None)
    }
}

fn parse_spans(
    name: &str,
    place: &str,
    inputs: &[(String, Node)],
    output: &[(String, Node)],
) -> Result<(SpanConfig, String)> {
    let input_owner = format!("Inference model '{name}' spans input");
    let input_path = format!("{place}.input");
    let input_builder = optional_string(inputs, "builder", &input_owner, &input_path)?;
    let owner = format!("Inference model '{name}' spans output");
    let output_path = format!("{place}.output");
    let category = required_string(output, "category", &owner, &output_path)?;
    if category
        .trim_matches(crate::template::pyjinja::py_isspace)
        .is_empty()
    {
        return Err(ConfigurationError::at(
            format!("{output_path}.category"),
            format!("{owner} requires a non-empty 'category' string"),
        ));
    }
    let class_index = if get(output, "class_index").is_some() {
        Some(required_int(
            output,
            "class_index",
            &owner,
            &output_path,
            0,
        )?)
    } else {
        None
    };
    Ok((
        SpanConfig {
            class_index,
            input_builder,
            max_input_tokens: input_limit(inputs, &input_owner, &input_path)?,
        },
        category,
    ))
}

fn parse_classify(
    name: &str,
    place: &str,
    inputs: &[(String, Node)],
    output: &[(String, Node)],
) -> Result<ClassifyConfig> {
    let owner = format!("Inference model '{name}' classify output");
    let output_path = format!("{place}.output");
    let input_owner = format!("Inference model '{name}' classify input");
    let input_path = format!("{place}.input");
    Ok(ClassifyConfig {
        class_index: required_int(output, "class_index", &owner, &output_path, 0)?,
        input_builder: optional_string(inputs, "builder", &input_owner, &input_path)?,
        max_input_tokens: input_limit(inputs, &input_owner, &input_path)?,
    })
}

fn parse_tokens(
    name: &str,
    place: &str,
    own: &[(String, Node)],
    output: &[(String, Node)],
) -> Result<TokensConfig> {
    let owner = format!("Inference model '{name}' tokens");
    if get(own, "adapter").is_none() {
        return Err(ConfigurationError::at(
            format!("{place}.adapter"),
            format!(
                "{owner} names no tokenizer adapter, and LiteLLM counts no tokens: set adapter: \
                 hf_tokenizer and model: the model's Hugging Face repository or tokenizer.json, \
                 or adapter: vllm and endpoint: its tokenize URL"
            ),
        ));
    }
    let adapter = required_string(own, "adapter", &owner, place)?;
    let margin = |key: &str| -> Result<Option<i64>> {
        if get(own, key).is_some() {
            Ok(Some(required_int(own, key, &owner, place, 0)?))
        } else {
            Ok(None)
        }
    };
    Ok(TokensConfig {
        adapter,
        endpoint: environment_reference(
            optional_string(own, "endpoint", &owner, place)?,
            &owner,
            &format!("{place}.endpoint"),
        )?,
        count_field: optional_string(
            output,
            "count",
            &format!("{owner} output"),
            &format!("{place}.output"),
        )?,
        model: environment_reference(
            optional_string(own, "model", &owner, place)?,
            &owner,
            &format!("{place}.model"),
        )?,
        revision: optional_string(own, "revision", &owner, place)?,
        tokenizer_file: optional_string(own, "tokenizer_file", &owner, place)?,
        pinned_tokenizer: None,
        margin: margin("margin")?,
        margin_per_message: margin("margin_per_message")?,
        sha256: optional_string(own, "sha256", &owner, place)?,
    })
}

fn operation<T: serde::de::DeserializeOwned>(node: &Node, path: &str) -> Result<T> {
    super::finite_numbers(node, path)?;
    serde_json::from_str(&node_json(node).to_string())
        .map_err(|error| ConfigurationError::at(path, format!("invalid split operation: {error}")))
}

fn parse_windows(name: &str, place: &str, fields: &[(String, Node)]) -> Result<WindowsConfig> {
    let owner = format!("Inference model '{name}' windows");
    let unit = required_string(fields, "unit", &owner, place)?;
    if unit != "tokens" && unit != "chars" {
        return Err(ConfigurationError::at(
            format!("{place}.unit"),
            format!("{owner} unit must be one of: tokens, chars"),
        ));
    }
    let size = required_int(fields, "size", &owner, place, 1)?;
    let overlap = if get(fields, "overlap").is_some() {
        required_int(fields, "overlap", &owner, place, 0)?
    } else {
        0
    };
    if overlap >= size {
        return Err(ConfigurationError::at(
            format!("{place}.overlap"),
            format!("{owner} overlap must be smaller than size"),
        ));
    }
    let (cutter, plan) = match get(fields, "cutter") {
        Some(node) if matches!(node.value, Value::Map(_)) => {
            (None, Some(operation(node, &format!("{place}.cutter"))?))
        }
        _ => (optional_string(fields, "cutter", &owner, place)?, None),
    };
    let resolved = plan.or_else(|| Cutter::named(cutter.as_deref()));
    if let Some(cutter) = &cutter
        && extension::cutter(cutter).is_none()
    {
        let presets: Vec<_> = extension::cutters().map(|(name, _)| name).collect();
        let message = format!(
            "{owner} cutter must be one of: {} (without one, Quarry cuts plain windows)",
            presets.join(", ")
        );
        return Err(ConfigurationError::at(format!("{place}.cutter"), message));
    }
    if resolved.is_some_and(Cutter::framed) && (unit != "tokens" || size - 2 <= overlap) {
        return Err(ConfigurationError::at(format!("{place}.cutter"), {
            let cutter = cutter.as_deref().unwrap_or("framed");
            format!(
                "{owner} cutter {cutter} requires unit: tokens and an overlap smaller than \
                 size - 2"
            )
        }));
    }
    let role_prefix = get(fields, "role_prefix")
        .map(|node| {
            super::flag(
                &format!("{owner} role_prefix"),
                &format!("{place}.role_prefix"),
                node,
            )
        })
        .transpose()?
        .unwrap_or(false);
    if role_prefix && (unit != "tokens" || !resolved.is_some_and(Cutter::prefix)) {
        let expected =
            extension::cutter_name(Cutter::LAST_MESSAGE).unwrap_or("a last-message cutter");
        return Err(ConfigurationError::at(
            format!("{place}.role_prefix"),
            format!("{owner} role_prefix requires cutter: {expected} and unit: tokens"),
        ));
    }
    Ok(WindowsConfig {
        unit,
        size,
        overlap,
        cutter,
        plan,
        role_prefix,
    })
}

/// `answer_token_value`: the JSON value a token spells as Python's `json.loads` reads it
/// (`NaN`, `Infinity` and a number past the float range included, integers exact), else the
/// token itself as a string.
#[must_use]
pub fn answer_token_value(token: &str) -> Exact {
    Exact::parse(token, true)
        .unwrap_or_else(|_| Exact::String(crate::services::json::JsonString::new(token)))
}

fn parse_answer_side(
    answer_tokens: &[(String, Node)],
    side: &str,
    owner: &str,
    path: &str,
) -> Result<AnswerTokens> {
    let bad = || {
        ConfigurationError::at(
            format!("{path}.{side}"),
            format!("{owner} requires '{side}': a token, or a non-empty list of tokens"),
        )
    };
    let items: Vec<String> = match get(answer_tokens, side).map(|n| &n.value) {
        Some(Value::Str(token)) => vec![token.clone()],
        Some(Value::Seq(items)) if !items.is_empty() => items
            .iter()
            .map(|item| item.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(bad)?,
        _ => return Err(bad()),
    };
    let tokens: Vec<String> = items
        .iter()
        .map(|t| crate::template::pyjinja::py_strip(t, None, true, true))
        .collect();
    if tokens.iter().any(String::is_empty) {
        return Err(ConfigurationError::at(
            format!("{path}.{side}"),
            format!("{owner} positive and negative must be non-empty"),
        ));
    }
    let unique: IndexSet<&String> = tokens.iter().collect();
    if unique.len() < tokens.len() {
        return Err(ConfigurationError::at(
            format!("{path}.{side}"),
            format!("{owner} {side} lists a token more than once"),
        ));
    }
    Ok(if tokens.len() == 1 {
        AnswerTokens::One(tokens.into_iter().next().unwrap_or_default())
    } else {
        AnswerTokens::Many(tokens)
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "validation order determines the first error"
)]
fn parse_score(
    name: &str,
    place: &str,
    inputs: &[(String, Node)],
    output: &[(String, Node)],
    config_dir: &Path,
) -> Result<ScoreConfig> {
    let owner = format!("Inference model '{name}' score");
    let input_owner = format!("{owner} input");
    let output_owner = format!("{owner} output");
    let input_path = format!("{place}.input");
    let output_path = format!("{place}.output");
    let boundary_seed = match get(inputs, "boundary_seed").map(|n| &n.value) {
        Some(Value::Int(digits)) => Some(digits.clone()),
        _ => None,
    }
    .ok_or_else(|| {
        ConfigurationError::at(
            format!("{input_path}.boundary_seed"),
            format!("{input_owner} requires an integer 'boundary_seed'"),
        )
    })?;
    let mut reasoning_max_tokens = None;
    if let Some(reasoning) = get(inputs, "reasoning") {
        let reasoning_owner = format!("{input_owner} reasoning");
        let reasoning_path = format!("{input_path}.reasoning");
        let fields = mapping(
            reasoning,
            &reasoning_owner,
            &reasoning_path,
            &["max_tokens"],
        )?;
        reasoning_max_tokens = Some(required_int(
            fields,
            "max_tokens",
            &reasoning_owner,
            &reasoning_path,
            16,
        )?);
    }
    let mut request = None;
    if let Some(node) = get(inputs, "request") {
        request_body(node).map_err(|fault| {
            ConfigurationError::at(
                format!("{input_path}.request{}", fault.key),
                format!("{input_owner} request{} {}", fault.key, fault.text),
            )
        })?;
        if reasoning_max_tokens.is_some() {
            return Err(ConfigurationError::at(
                format!("{input_path}.request"),
                format!(
                    "{input_owner} request and reasoning cannot both be set: the request sets \
                     the reply's generation itself"
                ),
            ));
        }
        request = Some(node.clone());
    }
    let (mut negative_token, mut positive_token) = (None, None);
    if let Some(node) = get(output, "answer_tokens") {
        let tokens_owner = format!("{output_owner} answer_tokens");
        let tokens_path = format!("{output_path}.answer_tokens");
        let fields = mapping(node, &tokens_owner, &tokens_path, &["negative", "positive"])?;
        let negative = parse_answer_side(fields, "negative", &tokens_owner, &tokens_path)?;
        let positive = parse_answer_side(fields, "positive", &tokens_owner, &tokens_path)?;
        let mut shared: Vec<&str> = negative
            .tokens()
            .into_iter()
            .filter(|t| positive.tokens().contains(t))
            .collect();
        shared.sort_unstable();
        if !shared.is_empty() {
            let names: Vec<String> = shared
                .iter()
                .map(|t| crate::foundation::quoting::py_repr_str(t))
                .collect();
            return Err(ConfigurationError::at(
                tokens_path,
                format!(
                    "{tokens_owner} positive and negative must differ: {} is on both sides",
                    names.join(", ")
                ),
            ));
        }
        negative_token = Some(negative);
        positive_token = Some(positive);
    }
    if reasoning_max_tokens.is_some() && negative_token.is_none() {
        return Err(ConfigurationError::at(
            format!("{input_path}.reasoning"),
            format!(
                "{input_owner} reasoning requires {output_owner} answer_tokens: the reply leads \
                 with one of them, then gives its reason"
            ),
        ));
    }
    let mut json_verdict = None;
    if let Some(node) = get(output, "json_verdict") {
        let verdict_owner = format!("{output_owner} json_verdict");
        let verdict_path = format!("{output_path}.json_verdict");
        let keys = mapping(
            node,
            &verdict_owner,
            &verdict_path,
            &["verdict", "reason", "confidence"],
        )?;
        let (Some(negative), Some(positive)) = (&negative_token, &positive_token) else {
            return Err(verdict_requires(&verdict_owner, &verdict_path));
        };
        if get(output, "probabilities").is_some() {
            return Err(verdict_requires(&verdict_owner, &verdict_path));
        }
        let negatives: Vec<Exact> = negative
            .tokens()
            .into_iter()
            .map(answer_token_value)
            .collect();
        let shared: Vec<String> = positive
            .tokens()
            .into_iter()
            .filter(|token| {
                let value = answer_token_value(token);
                negatives
                    .iter()
                    .any(|other| crate::services::json::py_equal(&value, other))
            })
            .map(crate::foundation::quoting::py_repr_str)
            .collect();
        if !shared.is_empty() {
            return Err(ConfigurationError::at(
                verdict_path,
                format!(
                    "{verdict_owner} reads answer tokens as JSON values, and {} equals a \
                     negative token's value",
                    shared.join(", ")
                ),
            ));
        }
        json_verdict = Some(JsonVerdict {
            verdict: required_string(keys, "verdict", &verdict_owner, &verdict_path)?,
            reason: optional_string(keys, "reason", &verdict_owner, &verdict_path)?,
            confidence: optional_string(keys, "confidence", &verdict_owner, &verdict_path)?,
        });
    }
    let builder = optional_string(inputs, "builder", &input_owner, &input_path)?
        .unwrap_or_else(|| "constitution".to_owned());
    for reader in sample_template_builders() {
        if get(inputs, reader).is_some() && builder != reader {
            return Err(ConfigurationError::at(
                format!("{input_path}.{reader}"),
                format!(
                    "{input_owner} {reader} is read only by builder '{reader}', not '{builder}'"
                ),
            ));
        }
    }
    let sample_template = if sample_template_builders().any(|reader| reader == builder) {
        Some(parse_sample_template(
            inputs,
            &builder,
            &input_owner,
            &input_path,
        )?)
    } else {
        None
    };
    let max_input_tokens = input_limit(inputs, &input_owner, &input_path)?;
    let split = get(inputs, "split")
        .map(|node| {
            let path = format!("{input_path}.split");
            let plan: extension::RecordPlan<String> = operation(node, &path)?;
            plan.validate()
                .map_err(|message| ConfigurationError::at(path, message))?;
            Ok(plan)
        })
        .transpose()?;
    Ok(ScoreConfig {
        split,
        message_builder: builder,
        boundary_seed,
        negative_token,
        positive_token,
        probabilities_field: optional_string(output, "probabilities", &output_owner, &output_path)?,
        json_verdict,
        calibration: calibration(output, &output_owner, &output_path, config_dir)?,
        reasoning_max_tokens,
        max_input_tokens,
        request,
        sample_template,
    })
}

fn verdict_requires(owner: &str, path: &str) -> ConfigurationError {
    ConfigurationError::at(
        path,
        format!(
            "{owner} requires answer_tokens and no probabilities: its verdict is the answer \
             token the reply writes as the key's value"
        ),
    )
}

/// The sample template of the builder `name`, `score.input.<name>`: a `template` with
/// `{sample}` once and a `nonce`.
fn parse_sample_template(
    inputs: &[(String, Node)],
    name: &str,
    owner: &str,
    path: &str,
) -> Result<SampleTemplate> {
    let section = format!("{owner} {name}");
    let section_path = format!("{path}.{name}");
    let Some(node) = get(inputs, name) else {
        return Err(ConfigurationError::at(
            section_path,
            format!("{owner} builder '{name}' requires {name}"),
        ));
    };
    let fields = mapping(node, &section, &section_path, &["template", "nonce"])?;
    let template = required_string(fields, "template", &section, &section_path)?;
    let (prefix, suffix) = split_sample(&template).map_err(|_| {
        ConfigurationError::at(
            format!("{section_path}.template"),
            format!(
                "{section} template must contain {{sample}} exactly once and no other field, \
                 with other braces doubled"
            ),
        )
    })?;
    Ok(SampleTemplate {
        nonce: required_string(fields, "nonce", &section, &section_path)?,
        template,
        prefix,
        suffix,
    })
}

fn parse_complete(
    name: &str,
    place: &str,
    inputs: &[(String, Node)],
    output: &[(String, Node)],
) -> Result<CompleteConfig> {
    let owner = format!("Inference model '{name}' complete output");
    let max_input_tokens = input_limit(
        inputs,
        &format!("Inference model '{name}' complete input"),
        &format!("{place}.input"),
    )?;
    let schema = get(output, "response_schema").filter(|n| !n.is_null());
    if schema.is_none() && max_input_tokens.is_none() {
        return Err(ConfigurationError::at(
            format!("{place}.output.response_schema"),
            format!("{owner} requires a 'response_schema', or complete input max_input_tokens"),
        ));
    }
    let response_schema = match schema {
        None => None,
        Some(node) => Some(super::schema::response_schema_text(node).map_err(|reason| {
            ConfigurationError::at(
                format!("{place}.output.response_schema"),
                format!("{owner} response_schema {reason}"),
            )
        })?),
    };
    Ok(CompleteConfig {
        response_schema,
        max_input_tokens,
    })
}

/// The checks `QuarryConfig.__post_init__` makes of every alias: the host-counting width
/// bound, a score request's names and values, display names and descriptions.
/// Whether the engine serves an alias whose `adapter:` (or `tokens.adapter:`) names `adapter`
/// itself: a provider adapter or a built-in one ([`extension::adapter`], as
/// `ModelInferenceBackend` checks them when it is built, `_default_adapters`). Any other name
/// is an application adapter, which `ModelInferenceBackend(config, adapters=...)` registers.
#[must_use]
pub fn engine_adapter(adapter: &str) -> bool {
    PROVIDER_ADAPTERS.contains(&adapter) || extension::adapter(adapter).is_some()
}

/// The tokens adapters that count with margins (`count_margin`).
const MARGIN_ADAPTERS: [&str; 1] = ["hf_tokenizer"];

/// The request arguments the `litellm` transport sends from the alias's own settings, which a
/// `score.input.request` cannot set (S-E-63; `LiteLLMAdapter.owned_request_arguments`).
const LITELLM_OWNED: [&str; 7] = [
    "aws_profile_name",
    "aws_region_name",
    "base_url",
    "logprobs",
    "messages",
    "model",
    "top_logprobs",
];

/// The request fields a provider transport sets from the alias (S-E-63): the model, the
/// messages and system text, the tools, streaming, and the probability fields its reader
/// needs. Gemini merges `score.input.request` into `generationConfig` and Bedrock into the
/// Converse inference settings and additional fields, so only Gemini's probability fields are
/// the transport's there.
fn transport_owned(adapter: &str) -> &'static [&'static str] {
    match adapter {
        "anthropic" => &[
            "messages",
            "model",
            "stream",
            "system",
            "tool_choice",
            "tools",
        ],
        "gemini" => &["logprobs", "responseLogprobs"],
        // Vertex sends a Messages body for an Anthropic model and a Gemini one otherwise.
        "vertex" => &[
            "anthropic_version",
            "logprobs",
            "messages",
            "model",
            "responseLogprobs",
            "stream",
            "system",
            "tool_choice",
            "tools",
        ],
        "bedrock" => &[],
        _ => &[
            "logprobs",
            "messages",
            "model",
            "stream",
            "stream_options",
            "tools",
            "top_logprobs",
        ],
    }
}

/// The checks `ModelInferenceBackend` makes of each alias when it is built, in its order, for
/// the built-in adapters: what a tokens adapter can count, encode and add margins to (S-E-38),
/// a `vllm` endpoint, and a score request's transport-owned fields (S-E-63). The Rust loader
/// makes them when the configuration loads, since where a count is made is decided then
/// (S-E-38 point 3).
pub(super) fn check_transports(models: &IndexMap<String, ModelConfig>) -> Result<()> {
    for (name, model) in models {
        let path = format!("models.{name}");
        let at = |field: &str, message: String| {
            Err(ConfigurationError::at(format!("{path}.{field}"), message))
        };
        crate::providers::registry::validate_section(name, model).map_err(|error| {
            let field = error
                .key
                .as_ref()
                .map_or_else(|| path.clone(), |field| format!("{path}.{field}"));
            ConfigurationError::at(field, error.message)
                .with_reason(super::Reason::InapplicableProviderField)
        })?;
        let owner = format!("Inference model '{name}' tokens adapter");
        if let Some(tokens) = &model.tokens {
            let adapter = tokens.adapter.as_str();
            let built_in = extension::adapter(adapter);
            if adapter == "litellm" {
                return at(
                    "tokens.adapter",
                    format!(
                        "{owner} 'litellm' counts no tokens: set tokens.adapter: hf_tokenizer and \
                         tokens.model: the model's Hugging Face repository or tokenizer.json, or \
                         tokens.adapter: vllm and tokens.endpoint: its tokenize URL"
                    ),
                );
            }
            if (tokens.margin.is_some() || tokens.margin_per_message.is_some())
                && !MARGIN_ADAPTERS.contains(&adapter)
            {
                return at(
                    "tokens.margin",
                    format!(
                        "{owner} '{adapter}' counts with no margin: remove tokens.margin and \
                         tokens.margin_per_message"
                    ),
                );
            }
            if built_in.is_some_and(|built_in| !built_in.counting.tokenizes())
                && tokens.count_field.is_some()
            {
                return at(
                    "tokens.adapter",
                    format!("{owner} '{adapter}' cannot tokenize"),
                );
            }
            if adapter == "vllm" {
                crate::tokens::remote::tokenize_endpoint(
                    tokens.endpoint.as_deref(),
                    model.endpoint.as_deref(),
                )
                .map_err(|e| {
                    ConfigurationError::at(format!("{path}.tokens.endpoint"), e.message)
                })?;
            }
            let encodes = built_in.is_none_or(|built_in| built_in.counting.encodes());
            if model.windows.as_ref().is_some_and(|w| w.unit == "tokens") && !encodes {
                return at(
                    "windows",
                    format!("{owner} '{adapter}' cannot encode, which its token windows need"),
                );
            }
            let text_limited = [
                model
                    .score
                    .as_ref()
                    .is_some_and(|s| s.max_input_tokens.is_some() && text_pair(&s.message_builder)),
                model
                    .classify
                    .as_ref()
                    .is_some_and(|c| c.max_input_tokens.is_some() && c.input_builder.is_some()),
                model
                    .spans
                    .as_ref()
                    .is_some_and(|s| s.max_input_tokens.is_some() && s.input_builder.is_some()),
            ];
            let tokenized_score = model
                .score
                .as_ref()
                .is_some_and(|s| s.split.is_some() || counts_texts(&s.message_builder));
            if (text_limited.contains(&true) || tokenized_score) && !encodes {
                return at(
                    "tokens.adapter",
                    format!(
                        "Inference model '{name}' tokens adapter '{adapter}' cannot count the tokens of texts"
                    ),
                );
            }
        }
        check_score_request(name, model)?;
    }
    Ok(())
}

/// A score request's transport-owned fields (S-E-63; `owned_request_arguments`).
fn check_score_request(name: &str, model: &ModelConfig) -> Result<()> {
    let path = format!("models.{name}");
    let at = |field: &str, message: String| {
        Err(ConfigurationError::at(format!("{path}.{field}"), message))
    };
    // Converse carries a reply budget of at most `i32::MAX` tokens (S-E-63).
    if let Some(tokens) = model.score.as_ref().and_then(|s| s.reasoning_max_tokens)
        && tokens > i64::from(i32::MAX)
        && crate::providers::registry::route(model).is_some_and(|route| route.adapter == "bedrock")
    {
        return at(
            "score.input.reasoning.max_tokens",
            format!(
                "Inference model '{name}' score input reasoning requires an integer \
                 'max_tokens' of at most {}, which Converse carries",
                i32::MAX
            ),
        );
    }
    if let Some(request) = model.score.as_ref().and_then(|s| s.request.as_ref()) {
        let field = "score.input.request";
        let keys: Vec<&str> = request
            .as_map()
            .unwrap_or_default()
            .iter()
            .map(|(key, _)| key.as_str())
            .collect();
        let taken = |owned: &[&str], native: bool| {
            let mut taken: Vec<&str> = keys
                .iter()
                .copied()
                .filter(|key| {
                    owned.contains(key)
                        || native && matches!(*key, "num_retries" | "timeout" | "max_retries")
                })
                .collect();
            taken.sort_unstable();
            taken
        };
        let refused = |taken: &[&str], adapter: &str| {
            at(
                field,
                format!(
                    "Inference model '{name}' score.input.request cannot set {}: adapter \
                     '{adapter}' sends them from the alias's own settings",
                    taken.join(", ")
                ),
            )
        };
        let route = crate::providers::registry::route(model);
        if model.adapter == "litellm" {
            let litellm = taken(&LITELLM_OWNED, route.is_some());
            if !litellm.is_empty() {
                return refused(&litellm, "litellm");
            }
        }
        // The fields the resolved provider's transport sets itself (S-E-63), on every route.
        if let Some(route) = route {
            let owned = transport_owned(route.adapter);
            let mut provider = taken(owned, true);
            // A transport that reserves streaming can still send an explicit opt-out.
            if matches!(
                request.get("stream").map(|node| &node.value),
                Some(Value::Bool(false))
            ) && (route.adapter != "vertex"
                || crate::providers::vertex::uses_messages(&route.model, model))
            {
                provider.retain(|key| *key != "stream");
            }
            if !provider.is_empty() {
                return refused(&provider, &model.adapter);
            }
            // Bedrock reads the Converse settings out of the request (S-E-63).
            if route.adapter == "bedrock"
                && let Err(fault) = request_body(request)
                    .and_then(|body| crate::providers::converse::inference(&body).map(drop))
            {
                return at(
                    &format!("{field}{}", fault.key),
                    format!(
                        "Inference model '{name}' {field}{} {}",
                        fault.key, fault.text
                    ),
                );
            }
        } else if model.adapter != DEFAULT_ADAPTER && extension::adapter(&model.adapter).is_some() {
            // A `litellm` model no route names is refused when its transport is built.
            return at(
                field,
                format!(
                    "Inference model '{name}' score.input.request needs an adapter that sends \
                     request arguments; adapter '{}' sends none",
                    model.adapter
                ),
            );
        }
    }
    Ok(())
}

pub(super) fn check_frozen(
    models: &mut IndexMap<String, ModelConfig>,
    config_dir: &Path,
) -> Result<()> {
    let mut verified_files = HashMap::new();
    for (name, model) in models {
        let Some(tokens) = &mut model.tokens else {
            continue;
        };
        if tokens.adapter == "hf_tokenizer"
            && let Some(model) = tokens.model.as_mut()
        {
            let path = super::expand_user(model);
            let resolved = config_dir.join(&path);
            if !path.is_absolute()
                && (model.starts_with("./") || model.starts_with("../") || resolved.exists())
            {
                *model = resolved.to_string_lossy().into_owned();
            }
        }
        if tokens.tokenizer_file.is_none() && tokens.sha256.is_some() {
            return Err(ConfigurationError::at(
                format!("models.{name}.tokens.sha256"),
                format!("Inference model '{name}' tokens sha256 requires tokenizer_file"),
            ));
        }
        if let Some(file) = &tokens.tokenizer_file {
            tokens.pinned_tokenizer = Some(verify_tokenizer_file(
                name,
                tokens,
                file,
                config_dir,
                &mut verified_files,
            )?);
        }
    }
    Ok(())
}

struct VerifiedTokenizerAsset {
    sha256: String,
    tokenizer: PinnedTokenizer,
}

fn verify_tokenizer_file(
    name: &str,
    tokens: &TokensConfig,
    file: &str,
    directory: &Path,
    verified_files: &mut HashMap<PathBuf, VerifiedTokenizerAsset>,
) -> Result<PinnedTokenizer> {
    let owner = format!("Inference model '{name}' tokens");
    if tokens.adapter != "hf_tokenizer" {
        return Err(ConfigurationError::at(
            format!("models.{name}.tokens.tokenizer_file"),
            format!("{owner} tokenizer_file requires adapter: hf_tokenizer"),
        ));
    }
    check_local_tokenizer_file(name, &owner, tokens)?;
    let digest_error =
        |message: String| ConfigurationError::at(format!("models.{name}.tokens.sha256"), message);
    let expected = tokens
        .sha256
        .as_deref()
        .filter(|value| value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .ok_or_else(|| digest_error(format!("{owner} requires the tokenizer file's SHA-256")))?;
    let check_sha = |actual: &str| {
        if actual.eq_ignore_ascii_case(expected) {
            return Ok(());
        }
        Err(digest_error(format!(
            "{owner} SHA-256 does not match tokenizer_file"
        )))
    };
    let path = directory.join(file);
    let key = path;
    if let Some(asset) = verified_files.get(&key) {
        check_sha(&asset.sha256)?;
        return Ok(asset.tokenizer.clone());
    }
    let file_error = |message: String| {
        ConfigurationError::at(format!("models.{name}.tokens.tokenizer_file"), message)
    };
    let read_error = |error: std::io::Error| {
        file_error(format!(
            "{owner} tokenizer_file {file:?} cannot be read: {error}"
        ))
    };
    if !std::fs::metadata(&key).map_err(read_error)?.is_file() {
        return Err(file_error(format!(
            "{owner} tokenizer_file {file:?} must be a regular file"
        )));
    }
    let bytes = std::fs::read(&key).map_err(read_error)?;
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    let mut sha256 = String::with_capacity(64);
    for byte in digest {
        write!(sha256, "{byte:02x}").expect("writing to a String");
    }
    check_sha(&sha256)?;
    let tokenizer = LocalTokenizer::load_pinned(file, bytes, digest)
        .map_err(|error| file_error(format!("{owner} {}", error.message)))?;
    verified_files.insert(
        key,
        VerifiedTokenizerAsset {
            sha256,
            tokenizer: tokenizer.clone(),
        },
    );
    Ok(tokenizer)
}

fn check_local_tokenizer_file(name: &str, owner: &str, tokens: &TokensConfig) -> Result<()> {
    for (field, written) in [
        ("model", tokens.model.is_some()),
        ("revision", tokens.revision.is_some()),
        ("endpoint", tokens.endpoint.is_some()),
        ("margin", tokens.margin.is_some()),
        ("margin_per_message", tokens.margin_per_message.is_some()),
    ] {
        if written {
            let reason = match field {
                "margin" | "margin_per_message" => {
                    " because tokenizer_file counts requests as summed text"
                }
                _ => "",
            };
            return Err(ConfigurationError::at(
                format!("models.{name}.tokens.{field}"),
                format!("{owner} {field} cannot be set with tokenizer_file{reason}"),
            ));
        }
    }
    if tokens
        .count_field
        .as_deref()
        .is_some_and(|field| field != "count")
    {
        return Err(ConfigurationError::at(
            format!("models.{name}.tokens.output.count"),
            format!("{owner} tokenizer_file answers a count as 'count': set output.count: count"),
        ));
    }
    Ok(())
}
