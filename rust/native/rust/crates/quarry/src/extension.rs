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

//! The Rust extension layer: the parts a build adds to
//! the engine under names, beside the built-in ones: builder templates, window cut presets,
//! part transforms, adapters and alias checks.
//!
//! A build installs its [`Extension`] once per process, before the first configuration loads
//! ([`install`]); a process that installs none runs with the built-in parts alone.

pub mod builders;
pub mod input;
pub mod python;

/// Contracts for application adapters that build, admit and interpret provider calls.
pub mod provider {
    pub use crate::providers::error::{
        ProviderError, normalize, retry_class, retry_deadline_message, retryable,
    };
    pub use crate::providers::limit::{Admitted, Limit, Limiter, Refused, settings_of};
    pub use crate::providers::read::{
        ApplicationCompletion, Read, chunks_value, classification, read_head, score, written_score,
    };
    pub use crate::providers::request::{
        Built, Prepared, Request, Settings, ordered_score_source, sends_no_request,
    };
    pub use crate::providers::transport::{Limited, Transport, admitted, built, failure, unsent};
    pub use crate::providers::vllm::Tokenize;
    pub use crate::providers::{
        Answer, Answered, Attempt, FirstToken, Generation, Provider, ScanContext, Stop,
    };
}

/// Build and inspect finder ranges in the rendered input.
pub mod finder {
    pub use crate::pii::{finder_names, reply_spans, span_reply};
}

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use once_cell::race::OnceBox;

pub use crate::config::{ConfigurationError, Node};
pub use crate::transform::origin::RawRun;

/// Adapter-supplied window and record operations.
pub mod split;
pub use split::{Fit, RecordPlan, Render, Separator};

/// Runtime contract for a compiled adapter. Unlike the HTTP provider interface,
/// this receives engine calls, including packed windows, finder reads and counts.
pub mod runtime {
    pub use crate::config::ModelConfig;
    pub use crate::services::call::{COUNT_BUILT_REQUEST, Call, HOST_TEXT_COUNT_CAP, Payload};
    pub use crate::services::effect::{
        Answering, Attempt, AttemptObserver, ClassifierHeads, FinderRead, InspectionUsage, Kept,
        PartialRead, Provider, Reply, ReportedUsage, ResponseAttribution, ResponseHeaders, Turn,
        Usage, UsageCount, UsageGroups, WindowTokenRows,
    };
    pub use crate::services::json::Json;
    pub use crate::services::value::{Place, Text, Value, WindowCut};
    pub use crate::tokens::windows::window_rows_value;
}

/// Which configuration section requested this binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binding {
    /// The alias's model calls, including finder and head reads.
    Model,
    /// Text batches and encodings. Read tokenizer settings from `model.tokens`.
    Tokenizer,
}

/// Bind an alias once per program and role. Return a diagnostic on invalid settings.
/// The factory must not start inference or fetch credentials for an unused capability.
pub type Bind = fn(
    &str,
    &runtime::ModelConfig,
    Binding,
) -> Result<std::sync::Arc<dyn runtime::Provider>, String>;

/// Operations for an end-anchored search, in code points and content tokens.
/// Probe from the cut, near and far behind it, through `span` past it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Suffix {
    /// Distance to the near probe.
    pub near: std::num::NonZeroU16,
    /// Distance to the far probe and length of the comparison region.
    pub span: std::num::NonZeroU16,
    /// Number of leading content IDs the suffix comparison may ignore.
    pub slack: u16,
    /// Extra content tokens needed for a late start.
    pub margin: u16,
    /// Initial code points per token.
    pub density: std::num::NonZeroU16,
    /// Grow by at least double, also using this percentage of observed density when short.
    /// Zero selects doubling alone.
    pub observed_percent: u16,
    /// Count a last-message context separately even when it prefixes the rendering.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub standalone_context: bool,
}

/// Window alignment and the operation that measures context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Cutter {
    /// Start at the beginning.
    Plain,
    /// Cover the final message.
    Prefix(Suffix),
    /// Count offsets through the previous turn, preserving a special token at each end.
    Framed(Suffix),
}

impl Cutter {
    /// Locate new source text in the full encoding.
    pub const LAST_MESSAGE: Self = Self::Prefix(Suffix {
        near: std::num::NonZeroU16::MIN,
        span: std::num::NonZeroU16::new(2048).unwrap(),
        slack: 8,
        margin: 16,
        density: std::num::NonZeroU16::new(10).unwrap(),
        observed_percent: 125,
        standalone_context: false,
    });
    /// Standalone last-turn preset.
    pub const FRAMED_LAST_TURN: Self = Self::Framed(Suffix {
        near: std::num::NonZeroU16::MIN,
        span: std::num::NonZeroU16::new(2048).unwrap(),
        slack: 8,
        margin: 16,
        density: std::num::NonZeroU16::new(10).unwrap(),
        observed_percent: 0,
        standalone_context: false,
    });

    pub(crate) fn framed(self) -> bool {
        matches!(self, Self::Framed(_))
    }
    pub(crate) fn prefix(self) -> bool {
        matches!(self, Self::Prefix(_))
    }
    pub(crate) fn search(self) -> Option<Suffix> {
        match self {
            Self::Plain => None,
            Self::Prefix(s) | Self::Framed(s) => Some(s),
        }
    }
    /// The cutter `windows.cutter` names: a preset of the build's extension.
    #[must_use]
    pub fn named(name: Option<&str>) -> Option<Cutter> {
        match name {
            None => Some(Cutter::Plain),
            Some(name) => crate::extension::cutter(name),
        }
    }
}

/// A builder template a build adds (S-E-30), with what the configuration reads of it.
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)] // Registrations opt into independent capabilities.
pub struct Builder {
    /// The name `input.builder` gives.
    pub name: &'static str,
    /// Its template, in the built-in builders' environment.
    pub template: &'static str,
    /// The message roles a text builder reads, or every role when this slice is empty.
    pub input_roles: &'static [&'static str],
    /// A score builder whose prompt is two texts.
    pub text_pair: bool,
    /// A score builder that reads the section `score.input.<name>`, a sample template
    /// ([`crate::config::SampleTemplate`]).
    pub sample_template: bool,
    /// A score builder that reads only each message's text and skips inputs without text.
    pub text_only_score: bool,
    /// Whether score read accounting counts the selected text before prompt rendering.
    pub count_score_source_text: bool,
    /// A text builder that joins the selected messages as `role: content` with newlines.
    /// This framing supports bounded newest classifier trimming and direct window rendering.
    pub bounded_classifier_trim: bool,
    /// Joins all message texts without escaping or dropping empty messages, using this
    /// separator. A bounded spans reader can construct only the tail of that rendering, and
    /// window cutters can use the same join and its placement map directly.
    pub span_text_separator: Option<&'static str>,
}

/// A program-owned text transform. Offsets count Unicode code points.
pub trait ApplicationTransform: Send + Sync + std::fmt::Debug {
    /// Stable implementation version or process-local instance identity.
    fn identity(&self) -> &str;
    /// Portable callback version for compiled policies. Omit it for an unversioned callback.
    ///
    /// # Errors
    /// The host could not read the declared version.
    fn archive_version(&self) -> Result<Option<String>, String> {
        Ok(None)
    }

    /// Return replacement text and origin runs, or None for unchanged input.
    ///
    /// # Errors
    /// A failed transformation must report a fault.
    fn apply(
        &self,
        text: &str,
    ) -> Result<Option<(String, Vec<RawRun>)>, crate::foundation::fault::Fault>;
}

/// Build a native token reply from a host's IDs and Unicode offsets.
/// Invalid ranges are rejected before the reply reaches any cache.
#[must_use]
pub fn token_encoding(
    ids: Vec<u32>,
    offsets: Vec<(usize, usize)>,
    points: usize,
) -> Option<crate::tokens::Encoding> {
    (ids.len() == offsets.len()
        && offsets
            .iter()
            .all(|&(start, end)| start <= end && end <= points))
    .then_some(crate::tokens::Encoding { ids, offsets })
}

/// A part transform a build adds (S-A-21): a text part in, and either `None` (the part as it
/// is) or its new text with the map onto the part.
pub trait PartTransform: Send + Sync {
    /// The adapter name a `transforms:` entry gives.
    fn name(&self) -> &'static str;
    /// Its version, part of every key of its results.
    fn version(&self) -> &'static str;
    /// Whether `text` surely comes back as it is: a fast test read before a cache lookup.
    fn unchanged(&self, text: &str) -> bool;
    /// A cheap estimate of the local work, when it can replace a more expensive shared read.
    fn estimated_compute_time(&self, _bytes: usize, _chars: usize) -> Option<Duration> {
        None
    }
    /// The transformed text and its raw runs, or `None` for the part as it is.
    fn apply(&self, text: &str) -> Option<(String, Vec<RawRun>)>;
}

impl fmt::Debug for dyn PartTransform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A built-in adapter, as the configuration checks an alias, a `tokens` section or a
/// `transforms:` entry that names it.
#[derive(Clone, Copy, Debug)]
#[allow(clippy::struct_excessive_bools)] // Registrations opt into independent capabilities.
pub struct Adapter {
    /// Its name.
    pub name: &'static str,
    /// Native implementation for this registration, resolved before capability checks.
    pub bind: Option<Bind>,
    /// What it transforms: `Some(true)` whole messages, `Some(false)` content parts, `None`
    /// nothing.
    pub transforms: Option<bool>,
    /// The content part types a part transform of it reads.
    pub parts: &'static [&'static str],
    /// Whether its transform runs in the process (else for a model alias).
    pub local: bool,
    /// What it counts as a `tokens` adapter.
    pub counting: Counting,
    /// Deliver a native classifier's selected messages as `runtime::Payload::Written`.
    /// Each object has `role`, `content` (including ordered multipart arrays) and
    /// `conversation_index` (zero-based, null for messages without a source).
    /// The provider owns rendering. Nonempty tool definitions are rejected.
    pub indexed_messages: bool,
    /// A check of the adapter's settings after the alias is resolved.
    pub check_model: Option<ModelCheck>,
    /// How the adapter reads a score without a probabilities field.
    pub score_output: ScoreOutput,
    /// The bound provider implements finder reads.
    pub finder: bool,
}

/// What a `tokens` adapter counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Counting {
    /// Nothing: it is no `tokens` adapter.
    None,
    /// The tokens of a request.
    Requests,
    /// The tokens of a request, and of texts it encodes.
    Texts,
}

/// How a score gets its value when the alias does not name a probabilities field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreOutput {
    /// The adapter defines its own score output.
    Adapter,
    /// The score reads the reply's written answer token.
    WrittenToken,
}

impl Counting {
    /// Whether it tokenizes a request.
    #[must_use]
    pub fn tokenizes(self) -> bool {
        self != Counting::None
    }

    /// Whether it encodes and counts texts.
    #[must_use]
    pub fn encodes(self) -> bool {
        matches!(self, Counting::Texts)
    }
}

impl Adapter {
    /// An adapter that serves model calls only.
    #[must_use]
    pub const fn serving(name: &'static str) -> Adapter {
        Adapter {
            name,
            bind: None,
            transforms: None,
            parts: &[],
            local: false,
            counting: Counting::None,
            indexed_messages: false,
            check_model: None,
            score_output: ScoreOutput::Adapter,
            finder: false,
        }
    }
}

/// A check of an alias or model template's written entries, before any is read: its entries,
/// its owner (`Inference model 'a'`) and its path (`models.a`).
pub type AliasCheck = fn(&[(String, Node)], &str, &str) -> Result<(), ConfigurationError>;

/// A check of a resolved alias, its diagnostic owner and its configuration path.
pub type ModelCheck = fn(&crate::config::ModelConfig, &str, &str) -> Result<(), ConfigurationError>;

/// Loop exits for a known chat template, selected by its exact source digest.
#[derive(Clone, Copy, Debug)]
pub struct ChatTemplateQuirk {
    /// The template source's lowercase hexadecimal SHA-256.
    pub sha256: &'static str,
    /// Flags whose assignments can end their surrounding searches.
    pub loop_stop_flags: &'static [&'static str],
}

/// The parts a build adds.
#[derive(Clone, Copy, Debug)]
pub struct Extension {
    /// Reporting key reserved to public rules and included in profile diagnostics.
    pub reporting_key: Option<&'static str>,
    /// Builder templates.
    pub builders: &'static [Builder],
    /// Record plans keyed by builder name, including built-in builders.
    pub record_plans: &'static [(&'static str, RecordPlan<&'static str>)],
    /// Loop exits for chat templates supplied by this extension.
    pub chat_template_quirks: &'static [ChatTemplateQuirk],
    /// Window cut presets: the name `windows.cutter` gives, and the cut (S-E-57).
    pub cutters: &'static [(&'static str, Cutter)],
    /// Part transforms.
    pub transforms: &'static [&'static dyn PartTransform],
    /// JSON object mapping extension operations to their default cost in milliseconds.
    pub costs: &'static str,
    /// Adapters, each of which is also an engine adapter (not an application adapter).
    pub adapters: &'static [Adapter],
    /// Checks of each alias and model template.
    pub alias_checks: &'static [AliasCheck],
    /// Enables role-prefixed token windows with this input builder.
    pub role_prefix_builder: Option<&'static str>,
    /// The diagnostic when compiling a program from an empty archive selection.
    pub empty_archive_message: &'static str,
    /// Set `ScanOptions::defer_window_positions` on every scan the Python bridge issues, for a
    /// build whose host places matched windows itself.
    pub defer_window_positions: bool,
    /// Space adjacent text parts in rule text on every scan the Python bridge issues, without
    /// changing the parts sent on the wire, for a build whose rules expect parts separated.
    pub space_text_parts: bool,
}

impl Extension {
    /// No parts.
    pub const NONE: Extension = Extension {
        reporting_key: None,
        builders: &[],
        chat_template_quirks: &[],
        cutters: &[],
        record_plans: &[],
        transforms: &[],
        costs: "{}",
        adapters: &[],
        alias_checks: &[],
        role_prefix_builder: None,
        empty_archive_message: "No compiled policies to load",
        defer_window_positions: false,
        space_text_parts: false,
    };
}

pub(crate) const TOOL_RESULTS_ADAPTER: &str = "quarry_tool_results";

/// The adapters every build has.
const BUILT_IN: [Adapter; 5] = [
    Adapter {
        transforms: Some(true),
        local: true,
        ..Adapter::serving(TOOL_RESULTS_ADAPTER)
    },
    Adapter {
        counting: Counting::Texts,
        ..Adapter::serving("hf_tokenizer")
    },
    Adapter::serving("litellm"),
    Adapter::serving("pii_finders"),
    Adapter {
        counting: Counting::Requests,
        ..Adapter::serving("vllm")
    },
];

struct Installed {
    extension: &'static Extension,
    costs: BTreeMap<String, f64>,
}

/// The installed extension: a reference set once by a compare-and-swap, never a blocking init,
/// so a forked child reads its parent's (S-H-35).
static INSTALLED: OnceBox<Installed> = OnceBox::new();

/// Installs `extension` in this process, once: a later call keeps the first. It must run before
/// the first configuration loads, since builders and transforms are compiled and cached once
/// per process.
///
/// # Panics
///
/// Record plans must be valid, unique and belong to a builder in this extension.
/// Extension prices must be a JSON object of finite costs from 0 to 1e9 ms.
pub fn install(extension: &'static Extension) {
    if INSTALLED.get().is_some() {
        return;
    }
    for (index, (name, plan)) in extension.record_plans.iter().enumerate() {
        assert!(
            extension
                .builders
                .iter()
                .any(|builder| builder.name == *name),
            "record plan requires an extension-owned builder: {name}"
        );
        assert!(
            !extension.record_plans[..index]
                .iter()
                .any(|(other, _)| other == name),
            "duplicate record plan: {name}"
        );
        plan.validate().expect("valid extension record plan");
    }
    let costs: BTreeMap<String, f64> =
        serde_json::from_str(extension.costs).expect("valid extension operation costs");
    for (name, cost) in &costs {
        assert!(
            (0.0..=crate::config::costs::MAX_COST).contains(cost),
            "Extension cost '{name}' must be a finite number from 0 to 1e9 ms"
        );
    }
    let _ = INSTALLED.set(Box::new(Installed { extension, costs }));
}

pub(crate) fn costs() -> Option<&'static BTreeMap<String, f64>> {
    INSTALLED.get().map(|installed| &installed.costs)
}

/// The installed extension, or [`Extension::NONE`].
#[must_use]
pub fn installed() -> &'static Extension {
    INSTALLED
        .get()
        .map_or(&Extension::NONE, |installed| installed.extension)
}

/// The built-in adapter `name`: one every build has, or one the extension adds.
#[must_use]
pub fn adapter(name: &str) -> Option<&'static Adapter> {
    BUILT_IN
        .iter()
        .chain(installed().adapters)
        .find(|adapter| adapter.name == name)
}

/// The builder `name` the extension adds.
#[must_use]
pub fn builder(name: &str) -> Option<&'static Builder> {
    installed()
        .builders
        .iter()
        .find(|builder| builder.name == name)
}

pub(crate) fn record_plan(name: &str) -> Option<RecordPlan<&'static str>> {
    installed()
        .record_plans
        .iter()
        .find_map(|(builder, plan)| (*builder == name).then_some(*plan))
}

/// Installed presets take precedence in both lookup and diagnostics.
pub(crate) fn cutters() -> impl Iterator<Item = (&'static str, Cutter)> {
    let extra = installed().cutters;
    let standard = [
        ("last_message", Cutter::LAST_MESSAGE),
        ("framed_last_turn", Cutter::FRAMED_LAST_TURN),
    ];
    extra.iter().copied().chain(
        standard
            .into_iter()
            .filter(move |(name, _)| !extra.iter().any(|(registered, _)| registered == name)),
    )
}

/// The cut the preset `name` gives.
#[must_use]
pub fn cutter(name: &str) -> Option<Cutter> {
    cutters().find_map(|(preset, cut)| (preset == name).then_some(cut))
}

/// Prefer the standard name in diagnostics when an adapter adds a synonym.
#[must_use]
pub fn cutter_name(cut: Cutter) -> Option<&'static str> {
    match cut {
        Cutter::LAST_MESSAGE => Some("last_message"),
        Cutter::FRAMED_LAST_TURN => Some("framed_last_turn"),
        _ => cutters().find_map(|(name, preset)| (preset == cut).then_some(name)),
    }
}

/// The part transform `name` the extension adds.
#[must_use]
pub fn transform(name: &str) -> Option<&'static dyn PartTransform> {
    installed()
        .transforms
        .iter()
        .copied()
        .find(|transform| transform.name() == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_process_without_an_extension_has_the_built_in_parts_alone() {
        assert_eq!(adapter("hf_tokenizer").unwrap().counting, Counting::Texts);
        assert!(adapter("vllm").is_some_and(|a| a.counting.tokenizes() && !a.counting.encodes()));
        assert_eq!(
            adapter("quarry_tool_results").unwrap().transforms,
            Some(true)
        );
        assert!(adapter("unknown").is_none());
        assert!(builder("constitution").is_none());
        assert!(cutter("plain").is_none());
        assert_eq!(cutter_name(Cutter::LAST_MESSAGE), Some("last_message"));
        assert!(transform("unknown").is_none());
    }
}
