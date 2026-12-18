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

//! A loaded program combines a [`Configuration`] with compiled rules for the scan engine.
//! Hosts and the CLI use the same loader for the environment, sections, services and limits.

mod analysis;
pub mod command;
pub mod conversation;
pub use crate::load::{Authored, Input};
pub use analysis::{Requirements, RuleCheck, Severity, Warning as CheckWarning};
#[doc(hidden)]
pub mod driver;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::collections::HashSet;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;
use std::sync::Arc;
use std::thread::ThreadId;
use std::time::Instant;

use indexmap::IndexMap;
use serde_json::Map;
use serde_json::Value as Json;
use serde_json::json;

pub use self::driver::EvidenceGate;
use self::driver::ScheduledScan;
use crate::archive::{self, ArchiveError};
use crate::config::{
    Calibration, Configuration, FactType, InputDeclaration, ModelConfig, node_json,
};
use crate::engine::api::{self, BoundServices, Prepared as EnginePrepared};
use crate::engine::{ScanError, ScanLimits, ScanOptions, ScanReport};
use crate::eval::Shape;
use crate::eval::decision::DecisionTree;
use crate::eval::input::whole_input_fault;
use crate::extension::input::AdapterSpec;
use crate::foundation::ir::Op;
use crate::foundation::ir::Ty;
use crate::foundation::process::PerProcess;
use crate::input_adapters::{self, InputAdapter};
use crate::load::ContentField;
use crate::load::Declared;
pub use crate::load::Environment;
use crate::load::ErrorClass;
use crate::load::Fact;
use crate::load::LoadError;
use crate::load::Model;
use crate::load::ParameterSpec;
use crate::load::Policy;
use crate::load::Section;
pub use crate::load::Source;
use crate::load::Version;
use crate::load::Warning;
use crate::load::compiled::CompiledProgram;
use crate::load::compiled::Member;
use crate::load::compiled::members_of;
use crate::load::decision::Resources;
pub mod matchability;
use crate::extension::builders::HostBuilders;
use crate::services::cache::{Bounds, Cache};
use crate::services::effect::{Alias, Calibrator, ScoreCalibration, Services, Transport};
use crate::services::shared::TierError;

use crate::services::effect as service;

use crate::services::json::Json as InputJson;

use crate::services::direct::DirectAnswer;
use crate::services::windowing::windowing;
use crate::tokens::alias::AliasTokens;

pub use crate::load::Profile;

/// Checks configured input adapters and returns the declarations they add, in load order.
///
/// # Errors
///
/// The same adapter configuration error as a program load.
pub fn adapter_declarations(
    configured: &[(String, String)],
    existing_sections: Vec<String>,
    supplied: &BTreeMap<String, AdapterSpec>,
) -> Result<IndexMap<String, InputDeclaration>, LoadError> {
    input_adapters::load_declared(
        configured
            .iter()
            .map(|(key, name)| (key.as_str(), name.as_str())),
        existing_sections,
        supplied,
    )
    .map(|(_, declarations)| declarations)
}

/// The model operations, each served by an alias when it configures what the operation needs
/// (S-E-1, [`ModelConfig::serves`]).
const OPERATIONS: [&str; 18] = [
    "score",
    "classify",
    "complete",
    "spans",
    "spans_unthresholded",
    "input_tokens",
    "split",
    "token_windows",
    "char_windows",
    "classify_windows",
    "trim_score",
    "trim_classify",
    "trim_spans",
    "trim_complete",
    "room_score",
    "room_classify",
    "room_spans",
    "room_complete",
];

/// A public rule as a host lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleInfo {
    /// Its declaration index, which a scan selects it by.
    pub index: usize,
    /// Its name.
    pub name: String,
    /// The source it was loaded from.
    pub source: String,
    /// Its metadata, in written order.
    pub metadata: Vec<(String, String)>,
    /// Its private children in import order when it is a composed owner, else none (S-G-20).
    pub members: Vec<Member>,
}

/// The members of `owner` (S-G-20): each group's children, groups in written order and a
/// pack's children in its order.
fn members(owner: &Declared, declarations: &[Declared]) -> Vec<Member> {
    members_of(owner, declarations)
        .into_iter()
        .map(|(_, member)| member)
        .collect()
}

/// A loaded program.
pub struct Program {
    authored: Option<Authored>,
    /// The compiler's verified policy and the facts read by the facade.
    compiled: Arc<CompiledProgram>,
    /// The engine's prepared policy and bound services.
    prepared: EnginePrepared,
    /// The limits its scans run under.
    pub limits: ScanLimits,
    /// Its public rules, in load order (S-G-8).
    pub rules: Vec<RuleInfo>,
    /// The snapshot's keys and role-only proof for all public rules.
    every_rule_reads: (ReadKeys, bool),
    /// Each public rule's identities, by declaration index, computed on first read: each
    /// encodes the rule's IR (S-F-37), and each process keeps its own cell so a fork never
    /// parks on another thread's build (S-H-35).
    identities: HashMap<usize, PerProcess<archive::Identity>>,
    /// The input adapters of the configuration's `adapters:` entries, in their order.
    pub input_adapters: Vec<InputAdapter>,
    /// The sections those adapters declare themselves, which an archive fingerprints as the
    /// configuration's own (S-F-39).
    adapter_inputs: IndexMap<String, InputDeclaration>,
    builders: HostBuilders,
}

/// A host's immutable cache handle, shared across source and archive loads.
#[derive(Clone)]
pub struct ResultCache(Arc<Cache>);

impl From<Arc<Cache>> for ResultCache {
    fn from(cache: Arc<Cache>) -> Self {
        Self(cache)
    }
}

impl ResultCache {
    /// Use the process cache only for default bounds without a shared tier.
    #[must_use]
    pub fn shared_default(config: &Configuration) -> Option<Self> {
        let settings = &config.model_cache;
        (settings.tier.is_none() && Bounds::from_model_cache(settings) == Bounds::default())
            .then(|| Self(Cache::default_shared()))
    }

    /// Create a dedicated cache from the given configuration or the default bounds.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for an unavailable shared tier.
    pub fn dedicated(
        config: Option<&Configuration>,
    ) -> Result<Self, crate::config::ConfigurationError> {
        match config {
            Some(config) => Cache::from_model_cache(&config.model_cache).map(Self),
            None => Ok(Self(Cache::new(Bounds::default()))),
        }
    }

    /// Connect the shared tier.
    ///
    /// # Errors
    ///
    /// The shared tier's startup callback failed.
    pub fn start(&self) -> Result<(), TierError> {
        self.0.start()
    }

    /// Flush queued shared writes.
    ///
    /// # Errors
    ///
    /// The shared store failed to flush.
    pub fn flush(&self) -> Result<(), TierError> {
        self.0.flush()
    }

    /// Clear this generation's in-process results.
    pub fn clear(&self) {
        self.0.clear();
    }
}

/// What a host supplies beside the configuration and the rule sources: the extensions a
/// configuration may name (S-A-36, S-E-20). The pure-Rust binary supplies none, so a
/// configuration that names one fails to load there.
#[derive(Clone, Default)]
pub struct Extensions {
    /// Program-owned part transforms keyed by configured transform name.
    pub part_transforms: BTreeMap<String, Arc<dyn crate::extension::ApplicationTransform>>,
    /// Independent token routes keyed by model alias.
    pub tokenizers: BTreeMap<String, Transport>,
    /// The input adapters of the configuration's `adapters:` keys, by key.
    pub input_adapters: BTreeMap<String, AdapterSpec>,
    /// The score calibration callbacks of the aliases whose `score.output.calibration` names
    /// one, by alias, each loaded once by the host's calibrator loader.
    pub calibrators: BTreeMap<String, Arc<dyn Calibrator>>,
    /// The score and input builders the host registered beside the built-in ones (S-E-30).
    pub builders: HostBuilders,
    /// The immutable result cache to bind to the loaded program; when `None`, the program
    /// uses the process's shared default cache when `config.model_cache` has default bounds,
    /// or builds a dedicated immutable [`Cache`] with `config.model_cache`'s bounds.
    pub cache: Option<ResultCache>,
}

/// An archive checked through S-F-38 step 6, with its verified model services.
pub struct ArchiveRead {
    configuration: Arc<Configuration>,
    archives: Vec<(Policy, Archived)>,
    environment: Environment,
    services: Services,
    extensions: Extensions,
    input_adapters: Vec<InputAdapter>,
    adapter_inputs: IndexMap<String, InputDeclaration>,
}

impl ArchiveRead {
    /// The configuration the archive loads under: the runtime's, or the defaults when the
    /// caller gave none.
    #[must_use]
    pub fn configuration(&self) -> &Arc<Configuration> {
        &self.configuration
    }
}

/// What a loaded archive records besides its rule (S-F-36, S-F-40).
#[derive(Clone, Debug)]
pub struct Archived {
    /// The policy-bound values.
    pub policy_values: serde_json::Map<String, serde_json::Value>,
    /// Its `policy_digest`.
    pub policy_digest: String,
    /// Its `compiled_sha256`.
    pub compiled_sha256: String,
}

/// The input a scan of some rules reads, for the host's snapshot (PM-66): the top-level keys,
/// and for each read namespace the sections to look up in it, whose siblings are never listed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReadKeys {
    /// The top-level keys read.
    pub keys: BTreeSet<String>,
    /// Each read namespace's read sections.
    pub members: BTreeMap<String, BTreeSet<String>>,
    /// Whether a malformed tool definition can be skipped by a selected rule.
    pub skips_tools: bool,
    /// Whether a rule reads the timeline, whose entries name more sections to look up.
    pub timeline: bool,
}

impl Program {
    /// Runs a synchronous scan with the supplied options.
    ///
    /// # Errors
    /// The same typed scan failures as [`driver::scan`].
    pub fn scan(&self, input: &InputJson, options: &ScanOptions) -> Result<ScanReport, ScanError> {
        driver::scan(&self.prepared, input, options)
    }

    /// Runs a synchronous scan with a host signal check on the calling thread.
    ///
    /// # Errors
    /// The same typed scan failures as [`Self::scan`].
    #[doc(hidden)]
    pub fn scan_interruptible(
        &self,
        input: &InputJson,
        options: &ScanOptions,
        check_interrupt: Option<&(dyn Fn() -> bool + Sync)>,
    ) -> Result<ScanReport, ScanError> {
        driver::scan_interruptible(&self.prepared, input, options, check_interrupt)
    }

    /// Runs a scheduled scan, yielding at effect and evidence boundaries.
    ///
    /// # Errors
    /// The same typed scan failures as [`Self::scan`].
    #[doc(hidden)]
    pub fn scan_scheduled<'a>(
        &'a self,
        input: &'a InputJson,
        options: &'a ScanOptions,
        evidence: Option<EvidenceGate>,
        caller: Option<ThreadId>,
    ) -> impl Future<Output = Result<ScanReport, ScanError>> + use<'a> {
        driver::scan_scheduled(&self.prepared, input, options, evidence, caller)
    }

    /// Runs a scheduled scan and returns the detached answer of a direct binding.
    ///
    /// # Errors
    /// The same typed scan failures as [`Self::scan`].
    #[doc(hidden)]
    pub fn scan_scheduled_with_answer<'a>(
        &'a self,
        input: &'a InputJson,
        options: &'a ScanOptions,
        schedule: ScheduledScan<'a>,
    ) -> impl Future<Output = Result<(ScanReport, Option<DirectAnswer>), ScanError>> + use<'a> {
        driver::scan_scheduled_with_answer(&self.prepared, input, options, schedule)
    }

    /// Whether the caller can poll the initial work.
    #[doc(hidden)]
    #[must_use]
    pub fn permits_caller_poll(&self, input: &InputJson, options: &ScanOptions) -> bool {
        self.prepared.permits_caller_poll(input, options)
    }

    /// Whether the caller can drive the scan on a single worker.
    #[doc(hidden)]
    #[must_use]
    pub fn permits_serial_caller_poll(&self, input: &InputJson, options: &ScanOptions) -> bool {
        self.prepared.permits_serial_caller_poll(input, options)
    }

    /// Sets the result cache used by subsequent scans.
    pub fn set_result_cache(&mut self, cache: ResultCache) {
        self.prepared.set_result_cache(cache.0);
    }

    /// Flushes the program's result cache.
    ///
    /// # Errors
    /// The configured shared tier could not finish its writes.
    pub fn flush_result_cache(&self) -> Result<(), TierError> {
        self.prepared.result_cache().flush()
    }

    /// The compiled policy for static analysis.
    #[must_use]
    pub fn compiled_policy(&self) -> &Policy {
        &self.compiled.policy
    }

    /// The load's deprecation warnings in occurrence order.
    #[must_use]
    pub fn warnings(&self) -> &[Warning] {
        self.compiled.policy.warnings()
    }

    /// The parameters of a declaration, in written order.
    ///
    /// # Panics
    /// The declaration index is out of bounds.
    #[must_use]
    pub fn rule_parameters(&self, rule: usize) -> &[ParameterSpec] {
        &self.compiled.policy.declarations()[rule].parameters
    }

    /// A declaration's decision tree under the loaded configuration.
    ///
    /// # Panics
    /// The declaration index is out of bounds.
    #[must_use]
    pub fn decision_tree(&self, rule: usize) -> Arc<DecisionTree> {
        self.prepared.tree(rule)
    }

    /// A declaration's atoms for source graph inspection.
    ///
    /// # Panics
    /// The declaration index is out of bounds.
    #[must_use]
    pub fn rule_shape(&self, rule: usize) -> Arc<Shape> {
        self.prepared.shape(rule)
    }

    /// Searches for a matchability proof or a replay candidate.
    #[must_use]
    pub fn matchability(
        &self,
        rule: usize,
        checks: usize,
        states: usize,
        end: Instant,
    ) -> matchability::Outcome {
        matchability::search(&self.compiled.policy, rule, checks, states, end)
    }

    /// The input's top-level fault, checked before invoking application input adapters.
    #[must_use]
    pub fn whole_input_fault(
        &self,
        input: &InputJson,
        adapter_keys: &BTreeSet<String>,
    ) -> Option<String> {
        whole_input_fault(input, &self.compiled.sections, adapter_keys)
    }

    /// Whether a bound model sends requests through an application adapter.
    #[must_use]
    pub fn has_application_adapters(&self) -> bool {
        self.prepared.services().aliases.values().any(|alias| {
            [&alias.transport, alias.transport_for("input_tokens")].into_iter().any(|route| matches!(route, Transport::Provider(provider) if provider.application_adapter()))
        })
    }

    /// Each privacy signature by name, and whether it has Quarry's gate: its first check
    /// in canonical order is false when its PII finders find nothing (PM-5,
    /// `DSLScanner.privacy_signature_gates()`).
    #[must_use]
    pub fn privacy_signature_gates(&self) -> BTreeMap<String, bool> {
        self.prepared.privacy_gate().signature_gates.clone()
    }

    /// Loads `sources` under `config` for `profile`, serving each alias over the transport
    /// `transport` supplies for it, else as [`services`] resolves it, as the package `version`
    /// (`requires_quarry`, S-F-4).
    ///
    /// # Errors
    ///
    /// The rules' first [`LoadError`].
    pub fn load(
        config: &Configuration,
        sources: &[Source],
        version: Version,
        profile: Profile,
        transport: &dyn Fn(&str, &ModelConfig) -> Option<Transport>,
    ) -> Result<Program, LoadError> {
        Program::load_with(
            config,
            sources,
            version,
            profile,
            &|alias, model| Ok(transport(alias, model)),
            &Extensions::default(),
            &|_, _| None,
        )
    }

    /// [`Program::load`], with the extensions a host supplies ([`Extensions`]), where
    /// `lacks(alias, operation)` also says why the transport that serves an alias cannot serve
    /// an operation its configuration names, as a provider adapter's capabilities do (S-E-1):
    /// a rule that calls it fails to load.
    ///
    /// # Errors
    ///
    /// The extensions' or the rules' first [`LoadError`].
    pub fn load_with<'a>(
        config: &Configuration,
        sources: impl Into<Input<'a>>,
        version: Version,
        profile: Profile,
        transport: &RouteResolver<'_>,
        extensions: &Extensions,
        lacks: &dyn Fn(&str, &str) -> Option<String>,
    ) -> Result<Program, LoadError> {
        // S-H-38: a CPU `graviola` cannot run on fails the first load, not a scan's first call.
        crate::providers::http::cpu_check().map_err(|message| {
            LoadError::new(crate::load::ErrorClass::Configuration, message)
                .with_reason("unsupported_cpu")
        })?;
        let mut environment = environment_serving(config, version, profile, extensions)?;
        let (input_adapters, declared) = input_adapters::load(config, &extensions.input_adapters)?;
        environment.inputs.extend(
            declared
                .values()
                .map(|declaration| (declaration.section.clone(), section(declaration))),
        );
        let mut prepared = crate::load::prepare(sources.into(), &environment)?;
        let authored = prepared.authored.take();
        let mut transports = Routes::default();
        resolve_routes(
            config,
            &prepared.lowered,
            transport,
            extensions,
            &mut transports,
        )?;
        apply_capabilities(&mut environment, config, extensions, lacks, &transports);
        let policy = prepared.finish(&environment)?;
        check_span_readers(&policy, &transports)?;
        let services = bind_services(config, &transports, extensions)?;
        let mut program = Program::assemble(
            config,
            policy,
            environment,
            services,
            extensions,
            (input_adapters, declared),
        );
        program.authored = authored;
        Ok(program)
    }

    /// Loads the archive `data` (S-F-38, steps 1 to 6) under `config` for `profile`, as
    /// [`Program::load`] loads rule sources: a program whose one listed rule is the archived
    /// rule, with the archive as read.
    ///
    /// # Errors
    ///
    /// The first check of S-F-38 that fails.
    pub fn from_archive(
        config: &Configuration,
        data: &[u8],
        version: Version,
        profile: Profile,
        transport: &dyn Fn(&str, &ModelConfig) -> Option<Transport>,
    ) -> Result<(Program, Archived), ArchiveError> {
        let extensions = Extensions::default();
        let read = Self::read_archive(
            Some(Arc::new(config.clone())),
            data,
            version,
            profile,
            &extensions,
            None,
            &|alias, model| Ok(transport(alias, model)),
        )?;
        Self::from_read(read)
    }

    /// Reads and checks the archive `data` (S-F-38, steps 1 to 6) under `config` for
    /// `profile`, with the builders and calibrators the host supplies in `extensions` serving
    /// the operations whose sections name them, as a source load ([`Program::load_with`]), and
    /// builds its policy; with no `config`, under the defaults
    /// ([`Configuration::empty`]): an archive compiled for another `config_version` is then
    /// `recompile_required`, as under any configuration (C-180). The input adapters of the
    /// configuration's `adapters:` keys are `extensions.input_adapters`, by key, unless
    /// `adapter_error` gives the host's reason it could not supply one, which fails step 6.
    /// Steps 1 to 3 run before the runtime's configuration is read, its aliases' tokenizers
    /// included, so a configuration error comes after them and before step 4.
    ///
    /// # Errors
    ///
    /// The first check of S-F-38 that fails. An archive whose IR the engine cannot build,
    /// which no compiler writes, is `invalid_compiled_policy` with reason `inconsistent`.
    fn read_archive(
        config: Option<Arc<Configuration>>,
        data: &[u8],
        version: Version,
        profile: Profile,
        extensions: &Extensions,
        adapter_error: Option<String>,
        transport: &RouteResolver<'_>,
    ) -> Result<ArchiveRead, ArchiveError> {
        Self::read_archives(
            config,
            [data],
            version,
            profile,
            extensions,
            adapter_error,
            transport,
        )
    }

    /// Checks archives in input order and retains the routes selected during verification.
    ///
    /// # Errors
    ///
    /// An archive fails the checks of S-F-38, or the selection is empty.
    #[expect(clippy::too_many_lines, reason = "keeps verification stages in order")]
    pub fn read_archives<'a>(
        config: Option<Arc<Configuration>>,
        data: impl IntoIterator<Item = &'a [u8]>,
        version: Version,
        profile: Profile,
        extensions: &Extensions,
        adapter_error: Option<String>,
        transport: &RouteResolver<'_>,
    ) -> Result<ArchiveRead, ArchiveError> {
        crate::providers::http::cpu_check().map_err(|message| {
            ArchiveError::Load(
                LoadError::new(crate::load::ErrorClass::Configuration, message)
                    .with_reason("unsupported_cpu"),
            )
        })?;
        let mut data = data.into_iter();
        let first = data.next().ok_or_else(|| {
            ArchiveError::Load(LoadError::new(
                ErrorClass::Configuration,
                crate::extension::installed().empty_archive_message,
            ))
        })?;
        let parsed = archive::parse(first)?;
        let configuration = config.unwrap_or_else(|| Arc::new(Configuration::empty()));
        // The archive's own checks come before the runtime's configuration is loaded, so an
        // alias whose tokenizer does not load fails no archive that S-F-38 refuses at step 3;
        // step 3 reads only which declared aliases are PII finders (S-B-10).
        let finders: std::collections::BTreeSet<String> = configuration
            .models
            .iter()
            .filter(|(_, model)| crate::pii::is_finder(model))
            .map(|(alias, _)| alias.clone())
            .collect();
        let consistent = unwound(|| parsed.consistent(&finders))?;
        let mut routes = Routes::default();
        let mut environment = environment_serving(&configuration, version, profile, extensions)
            .map_err(ArchiveError::Load)?;
        // The runtime's adapters, whose failure is reported at step 6, after the archive's own
        // checks; the sections they declare are the runtime's as its `inputs:` are.
        let adapters = adapter_error.map_or_else(
            || input_adapters::load(&configuration, &extensions.input_adapters),
            |reason| Err(LoadError::new(ErrorClass::Configuration, reason)),
        );
        let declared = adapters
            .as_ref()
            .map_or_else(|_| IndexMap::new(), |(_, declared)| declared.clone());
        environment.inputs.extend(
            declared
                .values()
                .map(|declaration| (declaration.section.clone(), section(declaration))),
        );
        let mut archives = Vec::new();
        for consistent in std::iter::once(Ok(consistent))
            .chain(data.map(|bytes| unwound(|| archive::parse(bytes)?.consistent(&finders))))
        {
            let consistent = consistent?;
            archives.push(unwound(|| {
                let read = consistent.check(
                    &configuration,
                    adapters
                        .as_ref()
                        .map(|_| &declared)
                        .map_err(|error| error.detail.as_str()),
                    &environment,
                )?;
                let (input_adapters, _) = adapters.as_ref().map_err(|error| {
                    archive::adapters_unavailable(&configuration, &error.detail)
                })?;
                let runtime = archive::adapter_fingerprints(
                    input_adapters.iter().map(InputAdapter::archive_identity),
                    read.reads,
                    &read.inputs,
                );
                archive::check_adapters(&read.adapters, &runtime)?;
                resolve_routes(
                    &configuration,
                    &read.lowered,
                    transport,
                    extensions,
                    &mut routes,
                )
                .map_err(ArchiveError::Load)?;
                let runtime = extension_fingerprints(
                    read.ir.nodes().map(|(_, node)| {
                        (
                            &node.op,
                            node.children.first().map(|id| &read.ir.node(*id).ty),
                        )
                    }),
                    &configuration,
                    &extensions.builders,
                    |alias| routes.models.get(alias).and_then(Option::as_ref),
                    |alias| routes.tokenizer(alias, extensions),
                    |name| extensions.part_transforms.get(name).map(Arc::as_ref),
                    |alias| extensions.calibrators.get(alias).map(Arc::as_ref),
                )
                .map_err(|error| ArchiveError::recompile("extensions", Vec::new(), error))?;
                archive::check_registrations("extensions", &read.extensions, &runtime)?;
                apply_capabilities(
                    &mut environment,
                    &configuration,
                    extensions,
                    &|_, _| None,
                    &routes,
                );
                crate::check::request_backed(&read.declarations, &read.lowered, &environment)
                    .map_err(ArchiveError::Load)?;
                crate::check::resources(&read.lowered, &environment).map_err(ArchiveError::Load)?;
                environment
                    .check_span_cuts(&read.ir)
                    .map_err(ArchiveError::Load)?;
                let saved = Archived {
                    policy_values: read.policy_values,
                    policy_digest: read.policy_digest,
                    compiled_sha256: read.compiled_sha256,
                };
                let policy = Policy::build(
                    read.ir,
                    read.bank,
                    read.declarations,
                    read.lowered,
                    Vec::new(),
                    &environment,
                );
                check_span_readers(&policy, &routes).map_err(ArchiveError::Load)?;
                Ok((policy, saved))
            })?);
        }
        let (input_adapters, _) = adapters
            .map_err(|error| archive::adapters_unavailable(&configuration, &error.detail))?;
        let services =
            bind_services(&configuration, &routes, extensions).map_err(ArchiveError::Load)?;
        Ok(ArchiveRead {
            configuration,
            archives,
            environment,
            services,
            extensions: extensions.clone(),
            input_adapters,
            adapter_inputs: declared,
        })
    }

    /// The program and metadata of the archive, with the services verified by `read`.
    ///
    /// # Errors
    ///
    /// An archive whose IR the engine cannot plan, which no compiler writes:
    /// `invalid_compiled_policy` with reason `inconsistent`.
    fn from_read(read: ArchiveRead) -> Result<(Program, Archived), ArchiveError> {
        if read.archives.len() != 1 {
            return Err(ArchiveError::Load(LoadError::new(
                ErrorClass::Configuration,
                "expected one compiled policy",
            )));
        }
        let (program, records) = Self::from_reads(read)?;
        let (_, saved) = records
            .into_iter()
            .next()
            .ok_or_else(|| ArchiveError::inconsistent("the archive returned no public rule"))?;
        Ok((program, saved))
    }

    /// Assembles one program from archives verified for the same runtime.
    ///
    /// # Errors
    ///
    /// No archives, duplicate public names, or inconsistent combined IR.
    pub fn from_reads(
        read: ArchiveRead,
    ) -> Result<(Program, Vec<(String, Archived)>), ArchiveError> {
        let ArchiveRead {
            configuration,
            archives: read,
            environment,
            services,
            extensions,
            input_adapters,
            adapter_inputs,
        } = read;
        let mut names = BTreeSet::new();
        let mut repeated = BTreeSet::new();
        let mut verified = Vec::with_capacity(read.len());
        let mut archives = Vec::with_capacity(read.len());
        for (policy, archived) in read {
            let name = policy
                .declarations()
                .last()
                .ok_or_else(|| ArchiveError::inconsistent("the archive returned no public rule"))?
                .name
                .clone();
            if !names.insert(name.clone()) {
                repeated.insert(name.clone());
            }
            archives.push((name, archived));
            verified.push(policy);
        }
        if !repeated.is_empty() {
            let names = repeated.into_iter().collect::<Vec<_>>().join(", ");
            return Err(ArchiveError::Load(LoadError::new(
                ErrorClass::Configuration,
                format!("compiled policies hold the same rule name: {names}"),
            )));
        }
        // An archive loads with the runtime's input adapters, which step 6 checked, and the
        // host's calibration callbacks: a configuration that names one the host did not load
        // is refused as a source load without it is.
        let program = unwound(|| {
            let policy = if verified.len() == 1 {
                verified.pop().ok_or_else(|| {
                    ArchiveError::inconsistent("the archive returned no public rule")
                })?
            } else {
                Policy::from_archives(&verified, &environment)
            };
            Ok(Program::assemble(
                &configuration,
                policy,
                environment,
                services,
                &extensions,
                (input_adapters, adapter_inputs),
            ))
        })?;
        Ok((program, archives))
    }

    /// Checks local credentials before a host prepares this program to scan. Loading or
    /// inspecting a program in a host that does not prepare credentials leaves them to its
    /// provider transports. Local cuts and counts do not use an alias's model credentials.
    ///
    /// # Errors
    ///
    /// A paid provider call checked at startup has a missing credential source.
    pub fn require_model_credentials(&self, config: &Configuration) -> Result<(), LoadError> {
        let providers: BTreeSet<&str> = self
            .compiled
            .policy
            .lowered()
            .iter()
            .flat_map(|lowered| &lowered.model_calls)
            .filter(|(_, operation)| {
                matches!(
                    operation.as_str(),
                    "score" | "classify" | "complete" | "spans"
                )
            })
            .map(|(alias, _)| alias.as_str())
            .collect();
        for alias in providers {
            let field = || format!("models.{alias}");
            let model = config.models.get(alias).ok_or_else(|| {
                LoadError::new(
                    ErrorClass::Configuration,
                    format!("Inference model '{alias}' is not configured"),
                )
                .with_field(field())
            })?;
            crate::providers::registry::require_credentials(alias, model).map_err(|error| {
                LoadError::new(ErrorClass::Configuration, error.message).with_field(field())
            })?;
        }
        Ok(())
    }

    /// The program of `policy`, loaded under `config` in `environment`, with the score
    /// calibration callbacks `calibrators`, optional immutable result `cache`, and the input
    /// adapters `input_adapters`, with the sections they declare.
    fn assemble(
        config: &Configuration,
        policy: Policy,
        environment: Environment,
        services: Services,
        extensions: &Extensions,
        (input_adapters, adapter_inputs): (Vec<InputAdapter>, IndexMap<String, InputDeclaration>),
    ) -> Program {
        // What decision tree node IDs hash of each alias the policy calls (S-G-42): a tree
        // reads no other alias, and a program of one archived rule calls few of the
        // configuration's aliases.
        let models = config
            .models
            .iter()
            .filter(|(alias, _)| services.aliases.contains_key(*alias))
            .map(|(alias, model)| (alias.clone(), Resources::model(&model.fingerprint_json())))
            .collect();
        let cache = if let Some(handle) = &extensions.cache {
            Arc::clone(&handle.0)
        } else {
            let bounds = Bounds::from_model_cache(&config.model_cache);
            if bounds == Bounds::default() {
                Cache::default_shared()
            } else {
                Cache::new(bounds)
            }
        };
        let mut compiled = CompiledProgram::new(policy, environment.inputs);
        compiled.resources.models = models;
        let compiled = Arc::new(compiled);
        let prepared = api::prepare_with_costs(
            Arc::clone(&compiled),
            BoundServices::with_cache(services, cache),
            &config.operation_costs,
        );
        let rules: Vec<RuleInfo> = compiled
            .public_rules()
            .into_iter()
            .map(|index| {
                let declaration = &compiled.policy.declarations()[index];
                RuleInfo {
                    index,
                    name: declaration.name.clone(),
                    source: declaration.source.clone(),
                    metadata: declaration.metadata.clone(),
                    members: members(declaration, compiled.policy.declarations()),
                }
            })
            .collect();
        let identities = rules
            .iter()
            .map(|rule| (rule.index, PerProcess::new()))
            .collect();
        let mut program = Program {
            authored: None,
            compiled,
            prepared,
            limits: scan_limits(config),
            rules,
            every_rule_reads: (ReadKeys::default(), false),
            identities,
            input_adapters,
            adapter_inputs,
            builders: extensions.builders.clone(),
        };
        let every: Vec<usize> = program.rules.iter().map(|rule| rule.index).collect();
        program.every_rule_reads = program.keys_read_by(&every);
        program
    }

    /// The archive of the listed rule `rule`, compiled under `config`, with its policy-bound
    /// `values` (S-F-36).
    ///
    /// # Errors
    ///
    /// When `values` are not exactly the rule's policy-bound slots, each of its type.
    pub fn archive(
        &self,
        config: &Configuration,
        rule: usize,
        values: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<archive::Written, String> {
        let reads = self.compiled.policy.rule_reads().get(rule).map_or_else(
            archive::ChatReads::default,
            |reads| archive::ChatReads {
                chat: reads.chat,
                tools: reads.tools,
            },
        );
        let adapters: Vec<_> = self
            .input_adapters
            .iter()
            .map(InputAdapter::archive_identity)
            .collect();
        let adapted = archive::Adapted {
            adapters: &adapters,
            declared: &self.adapter_inputs,
        };
        archive::write(
            (&self.compiled.policy).into(),
            config,
            adapted,
            reads,
            |ops| {
                let aliases = &self.prepared.services().aliases;
                extension_fingerprints(
                    ops,
                    config,
                    &self.builders,
                    |alias| aliases.get(alias).map(|entry| &entry.transport),
                    |alias| aliases.get(alias)?.tokenizer.as_ref(),
                    |name| self.compiled.policy.transforms().get(name)?.application(),
                    |alias| match &aliases.get(alias)?.calibration {
                        Some(ScoreCalibration::Callback(callback)) => Some(callback.as_ref()),
                        _ => None,
                    },
                )
            },
            rule,
            values,
        )
    }

    /// The identities of the listed rule `rule` (S-F-37), computed once.
    ///
    /// # Panics
    ///
    /// When `rule` is not a listed rule's declaration index.
    #[must_use]
    pub fn identity(&self, rule: usize) -> archive::Identity {
        self.identities
            .get(&rule)
            .expect("a listed rule")
            .get(|| archive::identity((&self.compiled.policy).into(), rule))
            .clone()
    }

    /// The declaration index of the public rule `name`.
    #[must_use]
    pub fn rule(&self, name: &str) -> Option<usize> {
        self.rules
            .iter()
            .find(|rule| rule.name == name)
            .map(|rule| rule.index)
    }

    /// The top-level keys of a scan's input that the selected rules (every public rule for
    /// `None`) read, which the snapshot reads; every other key's value is never read, so a
    /// host need not convert it. `messages` for the chat, `tools`, `timeline` and the namespace of
    /// each read input section, with the sections to look up in it.
    #[must_use]
    pub fn read_keys(&self, rules: Option<&[usize]>) -> ReadKeys {
        self.snapshot_reads(rules).0.into_owned()
    }

    /// The input keys and whether their chat reads can use roles alone. The common
    /// all-rules scan borrows the same immutable read set the loader computed.
    #[doc(hidden)]
    #[must_use]
    pub fn snapshot_reads(&self, rules: Option<&[usize]>) -> (Cow<'_, ReadKeys>, bool) {
        match rules {
            None => (
                Cow::Borrowed(&self.every_rule_reads.0),
                self.every_rule_reads.1,
            ),
            Some(rules) => {
                let (keys, role_only_chat) = self.keys_read_by(rules);
                (Cow::Owned(keys), role_only_chat)
            }
        }
    }

    fn keys_read_by(&self, rules: &[usize]) -> (ReadKeys, bool) {
        let mut read = ReadKeys::default();
        let mut reads_content = false;
        for rule in rules {
            let Some(reads) = self.compiled.policy.rule_reads().get(*rule) else {
                continue;
            };
            if reads.timeline {
                read.timeline = true;
                read.keys.insert("timeline".to_owned());
            }
            if reads.chat {
                read.keys.insert("messages".to_owned());
            }
            reads_content |= reads.message_content || !reads.model_aliases.is_empty();
            read.skips_tools |= !reads.tools;
            if reads.tools {
                read.keys.insert("tools".to_owned());
            }
            // A clocked flow reads every declared list section as its clock (S-C-16).
            let clock = self
                .compiled
                .sections
                .iter()
                .filter(|(_, section)| reads.clocked() && !section.single)
                .map(|(name, _)| name);
            for section in reads.sections.iter().chain(clock) {
                if let Some((namespace, member)) = section.split_once('.') {
                    read.keys.insert(namespace.to_owned());
                    read.members
                        .entry(namespace.to_owned())
                        .or_default()
                        .insert(member.to_owned());
                }
            }
        }
        let role_only_chat = !reads_content
            && !read.timeline
            && read.keys.contains("messages")
            && !read.keys.contains("tools");
        (read, role_only_chat)
    }
}

/// The typed argument distinguishes window decoders from ordinary span readers. The
/// distinction is checked on the verified IR so archive resource metadata stays unchanged.
fn check_span_readers(policy: &Policy, routes: &Routes) -> Result<(), LoadError> {
    for (_, node) in policy.ir().nodes() {
        let Op::Model {
            alias,
            operation: "compiler_form:model.spans",
        } = &node.op
        else {
            continue;
        };
        let Some(input) = node.children.first().map(|id| &policy.ir().node(*id).ty) else {
            continue;
        };
        let windows = matches!(input, Ty::TokenWindow)
            || matches!(input, Ty::List(items) if **items == Ty::TokenWindow);
        if node.children.len() > 2
            && policy.finders().contains_key(alias)
            && matches!(routes.models.get(alias), Some(Some(Transport::Provider(p))) if !crate::pii::is_native_provider(p.as_ref()))
        {
            return Err(LoadError::new(
                ErrorClass::Configuration,
                format!(
                    "Inference model '{alias}' cannot use last_chars because its supplied finder provider reads original messages"
                ),
            ));
        }
        let missing = if windows
            && policy
                .tokens()
                .get(alias)
                .is_none_or(|tokens| tokens.spans_class_index.is_none())
        {
            Some("spans.output.class_index")
        } else {
            match routes.models.get(alias).and_then(Option::as_ref) {
                Some(Transport::Provider(provider)) if windows && !provider.window_spans() => {
                    Some("classify_windows and decode_window_spans")
                }
                Some(Transport::Provider(provider)) if !windows && !provider.message_spans() => {
                    Some("classify_messages and decode_spans")
                }
                _ => None,
            }
        };
        if let Some(missing) = missing {
            return Err(LoadError::new(
                ErrorClass::Resource,
                format!("Inference model '{alias}' cannot serve spans(): it requires {missing}"),
            )
            .with_requirements(crate::load::Requirements {
                models: policy
                    .lowered()
                    .iter()
                    .flat_map(|rule| rule.models.iter().cloned())
                    .collect(),
                texts: policy.texts().keys().cloned().collect(),
                transforms: policy.transforms().keys().cloned().collect(),
            }));
        }
    }
    Ok(())
}

/// Runs `build` over an archive's decoded IR: a panic, which only an IR no compiler writes
/// reaches, is the archive's `invalid_compiled_policy` with reason `inconsistent` (S-F-38).
fn unwound<T>(build: impl FnOnce() -> Result<T, ArchiveError>) -> Result<T, ArchiveError> {
    catch_unwind(AssertUnwindSafe(build)).unwrap_or_else(|panic| {
        let text = panic
            .downcast_ref::<&str>()
            .map(|text| (*text).to_owned())
            .or_else(|| panic.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "a defect".to_owned());
        Err(ArchiveError::inconsistent(format!(
            "compiled policy holds an IR the engine cannot build: {text}"
        )))
    })
}

/// What `config` provides to the rules being loaded under `profile`: each alias offers the
/// operations it serves (S-E-1), with the configured transforms ([`Environment::provide`]).
///
/// # Errors
///
/// The first transform entry that fails to load, as a `ConfigurationError`.
pub fn environment(
    config: &Configuration,
    version: Version,
    profile: Profile,
) -> Result<Environment, LoadError> {
    environment_lacking(config, version, profile, &|_, _| None)
}

#[derive(Default)]
struct ExtensionFingerprints(Map<String, Json>);

impl ExtensionFingerprints {
    fn record(
        &mut self,
        alias: &str,
        kind: &str,
        name: &str,
        version: impl FnOnce() -> Option<Result<Option<String>, String>>,
    ) -> Result<(), String> {
        let key = archive::extension_key(kind, alias, name);
        if !self.0.contains_key(&key)
            && let Some(version) = version()
        {
            let version = version.map_err(|error| format!("extension {key:?}: {error}"))?;
            let identity = json!({"kind": kind, "name": name, "version": version});
            self.0.insert(
                key,
                Json::String(crate::foundation::digests::sha256_hex(
                    crate::load::canonical::canonical_json(&identity).as_bytes(),
                )),
            );
        }
        Ok(())
    }
}

/// Portable names and versions of the registered callbacks this unit can read.
fn extension_fingerprints<'a, 'b>(
    ops: impl IntoIterator<Item = (&'a Op, Option<&'a Ty>)>,
    config: &Configuration,
    builders: &HostBuilders,
    transport: impl Fn(&str) -> Option<&'b Transport>,
    tokenizer: impl Fn(&str) -> Option<&'b Transport>,
    transform: impl Fn(&str) -> Option<&'b dyn crate::extension::ApplicationTransform>,
    calibrator: impl Fn(&str) -> Option<&'b dyn Calibrator>,
) -> Result<Map<String, Json>, String> {
    let mut fingerprints = ExtensionFingerprints::default();
    let mut seen = HashSet::new();
    for (op, input) in ops {
        let (alias, operation) = match op {
            Op::Model { alias, operation } => (alias, *operation),
            Op::Transform(name) => {
                use crate::config::Transform;
                let (registration, model_alias) = match config.transforms.get(name) {
                    Some(Transform::Model { model, .. }) => (model, Some(model)),
                    Some(Transform::Local { adapter, .. }) => (adapter, None),
                    _ => continue,
                };
                if let Some(callback) = transform(name) {
                    fingerprints.record(name, "application_transform", registration, || {
                        Some(callback.archive_version())
                    })?;
                }
                let Some(model) = model_alias else { continue };
                (model, "transform")
            }
            _ => continue,
        };
        if !seen.insert((alias, operation, input)) {
            continue;
        }
        let Some(model) = config.models.get(alias) else {
            continue;
        };
        if (operation == "transform" || crate::foundation::ir::PAID_OPERATIONS.contains(&operation))
            && let Some(Transport::Provider(provider)) = transport(alias)
        {
            fingerprints.record(alias, "application_adapter", &model.adapter, || {
                provider.archive_version()
            })?;
        }
        if operation == "compiler_form:model.score"
            && let Some(score) = &model.score
        {
            if let Some(builder) = builders.score.get(alias) {
                fingerprints.record(alias, "score_builder", &score.message_builder, || {
                    Some(builder.archive_version())
                })?;
            }
            if let Some(name) = score
                .calibration
                .as_ref()
                .and_then(Calibration::callback_name)
                && let Some(callback) = calibrator(alias)
            {
                fingerprints.record(alias, "calibrator", name, || {
                    Some(callback.archive_version())
                })?;
            }
        }
        let classify = model
            .classify
            .as_ref()
            .and_then(|section| section.input_builder.as_deref());
        let spans = model
            .spans
            .as_ref()
            .and_then(|section| section.input_builder.as_deref());
        let window = input.is_some_and(|ty| {
            matches!(ty, Ty::TokenWindow)
                || matches!(ty, Ty::List(items) if **items == Ty::TokenWindow)
        });
        // Besides explicit token operations, a model can count its request to enforce a limit.
        if let Some(tokens) = &model.tokens
            && let Some(Transport::Provider(provider)) = tokenizer(alias)
            && (op.token_alias().is_some()
                || !window
                    && operation
                        .strip_prefix("compiler_form:model.")
                        .is_some_and(|called| model.serves(&format!("room_{called}"))))
        {
            fingerprints.record(alias, "application_tokenizer", &tokens.adapter, || {
                provider.archive_version()
            })?;
        }
        let text = match operation {
            "compiler_form:model.classify" if !window && input != Some(&Ty::Text) => classify,
            "compiler_form:model.spans" if !window => spans,
            crate::foundation::ir::TOKEN_WINDOWS | "compiler_form:model.char_windows" => {
                classify.or(spans)
            }
            _ => None,
        };
        if let Some(name) = text
            && let Some(builder) = builders.text.get(name)
        {
            fingerprints.record(alias, "text_builder", name, || {
                Some(builder.archive_version())
            })?;
        }
    }
    Ok(fingerprints.0)
}

/// The reason `operation` of alias `alias` cannot run for want of what the host supplies
/// (S-E-20, S-E-30), so a rule calling it fails to load: its section names a builder that is
/// neither built in nor registered by the host, as Quarry's backend refuses an
/// unregistered builder when it loads the alias; a host-answered alias names a builder the host
/// registered, which it never calls, since the host builds that alias's requests; or its score
/// names a calibration no calibrator loader loaded.
fn unserved_extension(
    alias: &str,
    model: &ModelConfig,
    operation: &str,
    extensions: &Extensions,
) -> Option<String> {
    let (section, builder) = match operation {
        "score" => (
            "score",
            model.score.as_ref().map(|s| s.message_builder.as_str()),
        ),
        "classify" => (
            "classify",
            model
                .classify
                .as_ref()
                .and_then(|c| c.input_builder.as_deref()),
        ),
        "spans" => (
            "spans",
            model
                .spans
                .as_ref()
                .and_then(|s| s.input_builder.as_deref()),
        ),
        _ => return None,
    };
    let registry = if operation == "score" {
        "message_builders"
    } else {
        "classify_input_builders"
    };
    if let Some(builder) = builder {
        let registered = extensions.builders.serves(alias, operation, builder);
        if !registered && !crate::template::builders::is_built_in(builder) {
            return Some(format!(
                "its {section}.input.builder names '{builder}', which is no built-in builder: \
                 register it with ModelInferenceBackend({registry}={{'{builder}': ...}}) or name \
                 a built-in builder"
            ));
        }
    }
    if let ("score", Some(calibration)) = (
        operation,
        model.score.as_ref().and_then(|s| s.calibration.as_ref()),
    ) && let Some(name) = calibration.callback_name()
        && !extensions.calibrators.contains_key(alias)
    {
        let native = calibration
            .native_error()
            .map_or_else(String::new, |error| {
                format!("; native FPRCal load failed: {error}")
            });
        return Some(format!(
            "configures calibration '{name}' but no calibrator loader was provided: pass \
             ModelInferenceBackend(calibrator_loader=...), with the alias among its \
             models_to_load{native}"
        ));
    }
    None
}

/// [`environment`], with `lacks` as [`Program::load_with`] takes it.
///
/// # Errors
///
/// As [`environment`].
pub fn environment_lacking(
    config: &Configuration,
    version: Version,
    profile: Profile,
    lacks: &dyn Fn(&str, &str) -> Option<String>,
) -> Result<Environment, LoadError> {
    let mut environment = environment_serving(config, version, profile, &Extensions::default())?;
    apply_capabilities(
        &mut environment,
        config,
        &Extensions::default(),
        lacks,
        &Routes::default(),
    );
    Ok(environment)
}

fn environment_serving(
    config: &Configuration,
    version: Version,
    profile: Profile,
    extensions: &Extensions,
) -> Result<Environment, LoadError> {
    let mut environment = Environment::empty(version);
    environment.profile = profile;
    for (alias, model) in &config.models {
        environment.models.insert(
            alias.clone(),
            Model {
                operations: OPERATIONS
                    .iter()
                    .filter(|operation| model.serves(operation))
                    .map(|operation| (*operation).to_owned())
                    .collect(),
                response_schema: model
                    .complete
                    .as_ref()
                    .is_some_and(|complete| complete.response_schema.is_some()),
                windowing: windowing(model),
                tokens: Some(Arc::new(
                    AliasTokens::of(model)
                        .map_err(|error| {
                            LoadError::new(
                                ErrorClass::Configuration,
                                format!("Inference model '{alias}' {}", error.message),
                            )
                        })?
                        .with_builders(extensions.builders.of(alias, model))
                        .with_byte_bound(config.model_counts_within_bytes.contains(alias)),
                )),
            },
        );
        if crate::pii::is_finder(model) {
            let finder = crate::load::Finder {
                one_at_a_time: crate::pii::reads_one_at_a_time(&model.model),
                // Quarry's `_privacy_gate`: the host's finder, read whole (no
                // `spans.output.class_index`) with its category and no input limit.
                gates: crate::pii::registered_finder(model)
                    && model.category.is_some()
                    && model.spans.as_ref().is_some_and(|spans| {
                        spans.class_index.is_none() && spans.max_input_tokens.is_none()
                    }),
            };
            environment.finders.insert(alias.clone(), finder);
        }
    }
    environment.texts = config
        .texts
        .iter()
        .map(|(name, text)| (name.clone(), text.clone()))
        .collect();
    environment.inputs = config
        .inputs
        .values()
        .map(|declaration| (declaration.section.clone(), section(declaration)))
        .collect();
    environment.provide(config).map_err(|error| {
        let field = error.field.clone();
        let loaded = LoadError::new(ErrorClass::Configuration, error.message);
        match field {
            Some(field) => loaded.with_field(field),
            None => loaded,
        }
    })?;
    for alias in extensions.tokenizers.keys() {
        if let Some(tokens) = environment
            .models
            .get_mut(alias)
            .and_then(|m| m.tokens.as_mut())
        {
            // A bound text counter uses the summed-text request form and capped batches.
            Arc::make_mut(tokens).source = Some(crate::tokens::remote::CountSource::Host);
        }
    }
    environment
        .part_transforms
        .clone_from(&extensions.part_transforms);
    Ok(environment)
}

fn section(declaration: &InputDeclaration) -> Section {
    Section {
        single: declaration.single,
        facts: facts(&declaration.facts),
        content: declaration
            .content
            .iter()
            .map(|field| ContentField {
                name: field.name.clone(),
                optional: field.optional,
            })
            .collect(),
        role: declaration.role.clone(),
    }
}

fn facts(declared: &IndexMap<String, FactType>) -> BTreeMap<String, Fact> {
    declared
        .iter()
        .map(|(name, fact)| {
            (
                name.clone(),
                Fact {
                    ty: fact.ty.clone(),
                    optional: fact.optional,
                    values: fact
                        .values
                        .as_ref()
                        .map(|values| values.iter().map(node_json).collect()),
                    items: fact.items.clone(),
                    fields: fact.fields.as_ref().map_or_else(BTreeMap::new, facts),
                },
            )
        })
        .collect()
}

/// Resolves a referenced alias's runtime route, or reports a provider settings error.
pub type RouteResolver<'a> =
    dyn Fn(&str, &ModelConfig) -> Result<Option<Transport>, LoadError> + 'a;
/// Builds a native provider route for a referenced alias.
///
/// # Errors
///
/// Invalid provider settings, with the exact configuration field when available.
pub fn builtin_route(
    config: &Configuration,
    alias: &str,
    model: &ModelConfig,
    finish: impl FnOnce(
        crate::providers::transport::Transport,
    ) -> crate::providers::transport::Transport,
) -> Result<Option<Transport>, LoadError> {
    crate::providers::registry::provider(alias, model, &config.llm_rate_limits, finish)
        .map(|provider| provider.map(Transport::Provider))
        .map_err(|error| {
            let field = error.key.map_or_else(
                || format!("models.{alias}"),
                |key| format!("models.{alias}.{key}"),
            );
            LoadError::new(ErrorClass::Configuration, error.message).with_field(field)
        })
}

#[derive(Default)]
struct Routes {
    models: BTreeMap<String, Option<Transport>>,
    tokenizers: BTreeMap<String, Transport>,
}

impl Routes {
    fn tokenizer<'a>(&'a self, alias: &str, extensions: &'a Extensions) -> Option<&'a Transport> {
        extensions
            .tokenizers
            .get(alias)
            .or_else(|| self.tokenizers.get(alias))
    }
}

fn registered_route(
    alias: &str,
    model: &ModelConfig,
    adapter: &str,
    binding: crate::extension::Binding,
) -> Result<Option<Transport>, LoadError> {
    let Some(bind) = crate::extension::adapter(adapter).and_then(|a| a.bind) else {
        return Ok(None);
    };
    bind(alias, model, binding)
        .map(|provider| Some(Transport::Provider(provider)))
        .map_err(|cause| {
            LoadError::new(
                ErrorClass::Configuration,
                format!("Inference model '{alias}' cannot bind adapter '{adapter}': {cause}"),
            )
        })
}

fn resolve_routes(
    config: &Configuration,
    lowered: &[crate::check::Lowered],
    resolver: &RouteResolver<'_>,
    extensions: &Extensions,
    routes: &mut Routes,
) -> Result<(), LoadError> {
    for alias in lowered
        .iter()
        .flat_map(|rule| &rule.models)
        .collect::<BTreeSet<_>>()
    {
        if !routes.models.contains_key(alias)
            && let Some(model) = config.models.get(alias)
        {
            let route = match resolver(alias, model)? {
                Some(route) => Some(route),
                None => registered_route(
                    alias,
                    model,
                    &model.adapter,
                    crate::extension::Binding::Model,
                )?,
            };
            if !extensions.tokenizers.contains_key(alias)
                && let Some(tokens) = &model.tokens
                && let Some(route) = registered_route(
                    alias,
                    model,
                    &tokens.adapter,
                    crate::extension::Binding::Tokenizer,
                )?
            {
                routes.tokenizers.insert(alias.clone(), route);
            }
            routes.models.insert(alias.clone(), route);
        }
    }
    Ok(())
}

// Frame the suffix from the right since both provider identities can contain delimiters.
fn append_tokenizer(key: &mut String, identity: &str) {
    key.push_str(identity);
    key.push(':');
    key.push_str(&identity.len().to_string());
}

fn bind_services(
    config: &Configuration,
    routes: &Routes,
    extensions: &Extensions,
) -> Result<Services, LoadError> {
    let mut bound = services(
        config,
        &routes.models.keys().map(String::as_str).collect(),
        &|alias, _| routes.models.get(alias).cloned().flatten(),
        &extensions.calibrators,
    )?;
    for (name, alias) in &mut bound.aliases {
        if let Some(route) = routes.tokenizer(name, extensions) {
            alias.tokenizer = Some(route.clone());
            let Transport::Provider(provider) = route;
            {
                append_tokenizer(&mut alias.reader, provider.identity());
                if let Some(windowing) = &mut alias.windowing {
                    append_tokenizer(windowing, provider.identity());
                }
                if let Some(shared) = &mut alias.shared_readers {
                    append_tokenizer(&mut shared.reader, provider.shared_identity());
                    if let Some(windows) = &mut shared.windows {
                        append_tokenizer(windows, provider.shared_identity());
                    }
                }
            }
        }
    }
    Ok(bound)
}

fn missing_token_method(
    model: &ModelConfig,
    tokens: &AliasTokens,
    route: Option<&Transport>,
    operation: &str,
) -> Option<String> {
    let cut = operation == "split" || operation.starts_with("trim_");
    let windows = operation == "token_windows";
    if !cut && !windows && operation != "input_tokens" && tokens.input_limit(operation).is_none() {
        return None;
    }
    let name = &model.tokens.as_ref()?.adapter;
    if route.is_none() && crate::config::engine_adapter(name) {
        return None;
    }
    match route {
        Some(Transport::Provider(provider)) => {
            let methods: &[&str] = if windows {
                &["encode"]
            } else if cut {
                &["count_texts", "encode"]
            } else {
                &["count_texts"]
            };
            methods
                .iter()
                .find_map(|method| provider.lacks_operation(method))
        }
        None => Some(format!("tokens adapter '{name}' is not registered")),
    }
}

fn apply_capabilities(
    environment: &mut Environment,
    config: &Configuration,
    extensions: &Extensions,
    lacks: &dyn Fn(&str, &str) -> Option<String>,
    transports: &Routes,
) {
    for (alias, model) in &config.models {
        let stock_finder =
            crate::pii::registered_finder(model) || model.adapter == crate::pii::ADAPTER;
        let lacking: BTreeMap<String, String> = OPERATIONS
            .iter()
            .filter(|operation| model.serves(operation))
            .filter_map(|operation| {
                environment
                    .models
                    .get(alias)
                    .and_then(|m| m.tokens.as_deref())
                    .and_then(|tokens| {
                        missing_token_method(
                            model,
                            tokens,
                            transports.tokenizer(alias, extensions),
                            operation,
                        )
                    })
                    .or_else(|| crate::providers::registry::lacks(model, operation))
                    .or_else(|| {
                        if stock_finder {
                            crate::pii::lacks(model, operation)
                        } else {
                            None
                        }
                    })
                    .or_else(|| unserved_extension(alias, model, operation, extensions))
                    .or_else(|| match transports.models.get(alias) {
                        Some(Some(Transport::Provider(provider))) => {
                            provider.lacks_operation(operation)
                        }
                        _ => None,
                    })
                    .or_else(|| lacks(alias, operation))
                    .map(|reason| ((*operation).to_owned(), reason))
            })
            .collect();
        if let Some(resource) = environment.models.get_mut(alias) {
            resource.operations = OPERATIONS
                .iter()
                .filter(|operation| model.serves(operation) && !lacking.contains_key(**operation))
                .map(|operation| (*operation).to_owned())
                .collect();
        }
        if lacking.is_empty() {
            environment.lacking.remove(alias);
        } else {
            environment.lacking.insert(alias.clone(), lacking);
        }
    }
}

/// The aliases of `config` as the scan engine serves them, each over the transport
/// `transport` supplies for it (a provider transport the host built, or an application
/// adapter registered for the alias), else as [`served`] resolves it, given whether the loaded
/// rules call it (`called`), and each score calibration a table or the callback
/// `calibrators` holds for the alias.
///
/// # Errors
///
/// A `ConfigurationError` for an alias a rule calls that no transport serves ([`served`]), or
/// for a callback
/// given to an alias whose calibration names none.
pub fn services(
    config: &Configuration,
    called: &BTreeSet<&str>,
    transport: &dyn Fn(&str, &ModelConfig) -> Option<Transport>,
    calibrators: &BTreeMap<String, Arc<dyn Calibrator>>,
) -> Result<Services, LoadError> {
    let mut aliases = BTreeMap::new();
    for (name, model) in config
        .models
        .iter()
        .filter(|(name, _)| called.contains(name.as_str()))
    {
        let calibration = match model.score.as_ref().and_then(|s| s.calibration.as_ref()) {
            None => None,
            Some(Calibration::Table(table) | Calibration::Joblib(table)) => {
                Some(ScoreCalibration::Table(table.clone()))
            }
            // Without its callback the alias's score is unserved, so no loaded rule reads it
            // (`unserved_extension`).
            Some(Calibration::Loaded { .. }) => calibrators
                .get(name)
                .map(|callback| ScoreCalibration::Callback(Arc::clone(callback))),
        };
        // Calibration reads a reply and the score input limit checks the rendered prompt.
        // Neither is sent. A transport that returns all heads also shares across heads.
        let mut sent = model.clone();
        if let Some(score) = sent.score.as_mut() {
            score.calibration = None;
            score.max_input_tokens = None;
        }
        let transport = served(name, model, transport(name, model))?;
        let (identity, classify_identity, reads_spans) = match &transport {
            Transport::Provider(provider) => (
                provider.identity(),
                provider.classify_identity(),
                provider.reads_heads(),
            ),
        };
        let reads_heads = transport.reads_heads();
        let head = sent
            .classify
            .as_mut()
            .filter(|_| reads_heads)
            .map(|classify| {
                let head = usize::try_from(classify.class_index).unwrap_or(0);
                classify.class_index = 0;
                head
            });
        // Such a transport's spans reads decode its whole classification after the cache, so
        // the spans settings and category are reading settings too; what a spans read sends is
        // its call's input (S-E-2, S-E-9, S-E-62).
        if reads_spans {
            sent.spans = None;
            sent.category = None;
        }
        let spans_classify = reads_spans
            && model
                .classify
                .as_ref()
                .is_none_or(|classify| classify.input_builder.is_none());
        let heads = if head.is_some() { "|heads" } else { "" };
        let alias = Alias {
            revision: model.revision.clone(),
            shared_readers: shared_readers(&sent, &transport, reads_heads, heads),
            endpoint: model.endpoint.clone(),
            reader: format!("{}{identity}{heads}", sent.to_json()),
            classify_reader: reads_heads
                .then(|| format!("{}|{classify_identity}", model.classify_request_settings())),
            completion_reader: completion_reader(model, &transport, false),
            retry: config.retry_policy(name),
            transport_config: config.transport,
            calibration,
            // Windows and encodings are keyed by who reads them too: two transports with
            // equal configurations, such as two instances of one unversioned application
            // adapter, each answer their own (S-H-8).
            windowing: windowing(model).map(|windowing| format!("{windowing}{identity}")),
            head,
            spans_classify,
            ..Alias::new(model.model.clone(), transport.clone())
        };
        aliases.insert(name.clone(), alias);
    }
    // A native file takes precedence over an embedding host's registered callback.
    // Reject callback registrations without a calibration reference.
    if let Some(alias) = calibrators.keys().find(|alias| {
        !matches!(
            config
                .models
                .get(*alias)
                .and_then(|model| model.score.as_ref())
                .and_then(|score| score.calibration.as_ref()),
            Some(Calibration::Loaded { .. } | Calibration::Joblib(_))
        )
    }) {
        return Err(LoadError::new(
            ErrorClass::Configuration,
            format!(
                "Inference model '{alias}' is given a calibrator but configures no calibration \
                 to load"
            ),
        ));
    }
    Ok(Services {
        aliases,
        schedule: config.schedule(),
    })
}

fn shared_readers(
    sent: &ModelConfig,
    transport: &Transport,
    reads_heads: bool,
    heads: &str,
) -> Option<Box<service::SharedReaders>> {
    sent.revision.as_ref().map(|_| {
        let shared = sent.shared_request_settings();
        let (identity, classify) = match transport {
            Transport::Provider(provider) => (
                provider.shared_identity(),
                provider.shared_classify_identity(),
            ),
        };
        Box::new(service::SharedReaders {
            reader: format!("{}{identity}{heads}", shared.to_json()),
            classify: reads_heads
                .then(|| format!("{}|{classify}", shared.classify_request_settings())),
            completion: completion_reader(&shared, transport, true),
            windows: windowing(&shared).map(|windows| format!("{windows}{identity}")),
        })
    })
}

fn completion_reader(model: &ModelConfig, transport: &Transport, shared: bool) -> Option<String> {
    let Transport::Provider(provider) = transport;
    provider
        .completion_identity(shared)
        .map(|identity| format!("{}|{identity}", model.completion_request_settings()))
}

/// Resolve a supplied provider or report why the alias cannot be served.
/// A known adapter without a provider reports unsupported when called.
///
/// # Errors
///
/// A `configuration` error naming an alias a rule calls: a `litellm` model of no provider
/// prefix this version routes, or an adapter that is neither built in nor registered.
fn served(
    alias: &str,
    model: &ModelConfig,
    supplied: Option<Transport>,
) -> Result<Transport, LoadError> {
    if let Some(transport) = supplied {
        return Ok(transport);
    }
    let known = crate::extension::adapter(&model.adapter);
    let unported = || {
        Ok(Transport::Provider(Arc::new(Unported {
            alias: alias.to_owned(),
            adapter: model.adapter.clone(),
        })))
    };
    if let Some(message) = crate::providers::registry::unrouted(alias, model) {
        return Err(LoadError::new(ErrorClass::Configuration, message)
            .with_field(format!("models.{alias}")));
    }
    if known.is_some() {
        return unported();
    }
    // Quarry's words, which its backend and credential check also use.
    Err(LoadError::new(
        ErrorClass::Configuration,
        format!(
            "Inference model '{alias}' uses unregistered adapter '{}'",
            model.adapter
        ),
    )
    .with_field(format!("models.{alias}.adapter")))
}

/// The transport of an alias whose adapter the build knows but runs no transport for yet,
/// or of an alias no loaded rule calls ([`served`]): each call
/// fails with the typed `unsupported` error, which fails only the rules that call the alias.
struct Unported {
    alias: String,
    adapter: String,
}

impl service::Provider for Unported {
    fn call(&self, call: &crate::services::call::Call) -> service::Answering {
        let reply = service::Reply::model_failure(
            "unsupported",
            &self.alias,
            &crate::foundation::fault::unsupported_text(
                &format!("{}() through adapter '{}'", call.op, self.adapter),
                "give the alias an adapter this version runs",
            ),
            false,
        );
        Box::pin(async move { reply })
    }
}

/// The limits `config`'s scans run under (S-G-61, S-B-30).
#[must_use]
pub fn scan_limits(config: &Configuration) -> ScanLimits {
    ScanLimits::from(&config.limits)
}

/// Clear cross-scan results for the current process generation.
pub fn clear_result_cache() {
    crate::services::root::root().tier1().clear();
}

/// Check a host alias and prepare its local tokenizer before its first use.
///
/// # Errors
///
/// Returns the configuration field that prevented preparation.
pub fn prepare_alias(
    alias: &str,
    model: &ModelConfig,
) -> Result<(), crate::config::ConfigurationError> {
    AliasTokens::local(model).map(drop).map_err(|error| {
        crate::config::ConfigurationError::at(
            format!("models.{alias}.tokens"),
            format!("Inference model '{alias}' {}", error.message),
        )
    })
}
