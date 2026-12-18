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

//! Compiled-policy archives (S-F-35 to S-F-40): one public rule's compiled form as one
//! canonical JSON document, which loads without its rule source, and the identities a loaded
//! rule reports.

mod unit;

use std::collections::BTreeMap;
use std::collections::BTreeSet;

use crate::load::canonical::exact_json;
use crate::services::json::Json as Exact;
use indexmap::IndexMap;
use serde::Deserialize as _;

use serde_json::Map;
use serde_json::Value as J;
use serde_json::json;

use crate::check::Lowered;
use crate::config::Configuration;
use crate::config::InputDeclaration;
use crate::config::ModelConfig;
use crate::foundation::digests::sha256_hex;
use crate::foundation::ir::Ir;
use crate::foundation::ir::Op;
use crate::load::Declared;
use crate::load::Environment;
use crate::load::ErrorClass;
use crate::load::GroupKind;
use crate::load::Hashes;
use crate::load::Import;
use crate::load::Kind;
use crate::load::LoadError;
use crate::load::Model;
use crate::load::REQUIREMENT_KEY;
use crate::load::canonical::canonical_json;
use crate::load::check_requirement;
use crate::load::compiled::member_metadata;
use crate::load::linked_values;

/// The archive `kind` (S-F-35).
pub const KIND: &str = "quarry.compiled-policy";
/// The archive `format`.
pub const FORMAT: u64 = 2;
/// The archive `engine`.
pub const ENGINE: &str = "rust";
/// The compiler identity versions the evaluator IR and the authored verifier input. It changes
/// when either encoding or its meaning changes. An archive holds its regexes as patterns, which the
/// loader compiles with the engine's own regex crates, so their versions are not part of it
/// (S-F-36).
pub const COMPILER: &str = concat!("quarry ", env!("CARGO_PKG_VERSION"), "; ir 10; proof 1");
/// The source name of every declaration an archive loads.
pub const SOURCE: &str = "<compiled policy>";

/// The fields of an archive, header included (S-F-35, S-F-36).
const FIELDS: [&str; 13] = [
    "authored",
    "compiled_sha256",
    "compiler",
    "composition",
    "config_version",
    "engine",
    "format",
    "ir",
    "kind",
    "parameters",
    "policy_digest",
    "resources",
    "rule",
];

/// The resource kinds of S-F-39, in the order the loader checks them.
const RESOURCES: [&str; 6] = [
    "texts",
    "models",
    "transforms",
    "inputs",
    "adapters",
    "extensions",
];

/// A runtime's input adapters and the sections they declare themselves (S-A-36), which an
/// archive's `inputs` and `adapters` fingerprints read (S-F-39).
#[derive(Clone, Copy)]
pub struct Adapted<'a> {
    /// The loaded adapters, in the configuration's order.
    pub adapters: &'a [AdapterIdentity<'a>],
    /// The sections they declare, beside the configuration's `inputs:`.
    pub declared: &'a IndexMap<String, InputDeclaration>,
}

/// The parts of a bound adapter that contribute to an archive's identity.
#[derive(Clone, Copy)]
pub struct AdapterIdentity<'a> {
    /// The conversation key the adapter consumes.
    pub key: &'a str,
    /// Its declared name.
    pub name: &'a str,
    /// Its version.
    pub version: &'a str,
    /// The sections it fills.
    pub sections: &'a [String],
}

/// What a rule reads of the conversation itself, which decides the adapters that fill it.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChatReads {
    /// Whether it reads `messages` or a surface derived from it.
    pub chat: bool,
    /// Whether it reads `tools`.
    pub tools: bool,
}

/// Why an archive does not load (S-F-38).
#[derive(Clone, Debug)]
pub enum ArchiveError {
    /// `invalid_compiled_policy`: malformed or inconsistent bytes, or a text fingerprint
    /// mismatch that the runtime cannot attribute to line-ending normalization.
    Invalid {
        /// `malformed` or `inconsistent` for a byte error.
        reason: Option<&'static str>,
        /// What is wrong.
        message: String,
    },
    /// `recompile_required`: the bytes are intact, but this runtime cannot run them as
    /// compiled.
    Recompile {
        /// `other_engine`, `format`, `compiler`, `config_version`, or the
        /// resource kind that differs.
        reason: &'static str,
        /// The resources that differ, sorted.
        names: Vec<String>,
        /// What differs.
        message: String,
    },
    /// The rule's requirement excludes the running version (S-F-4), or the runtime cannot
    /// serve what the rule names.
    Load(LoadError),
}

impl ArchiveError {
    fn malformed(message: impl Into<String>) -> ArchiveError {
        ArchiveError::Invalid {
            reason: Some("malformed"),
            message: message.into(),
        }
    }

    pub(crate) fn inconsistent(message: impl Into<String>) -> ArchiveError {
        ArchiveError::Invalid {
            reason: Some("inconsistent"),
            message: message.into(),
        }
    }

    pub(crate) fn recompile(
        reason: &'static str,
        names: Vec<String>,
        message: impl Into<String>,
    ) -> Self {
        ArchiveError::Recompile {
            reason,
            names,
            message: message.into(),
        }
    }

    /// `details["code"]`.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            ArchiveError::Invalid { .. } => "invalid_compiled_policy",
            ArchiveError::Recompile { .. } => "recompile_required",
            ArchiveError::Load(error) => error.error_type(),
        }
    }
}

impl std::fmt::Display for ArchiveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ArchiveError::Invalid { message, .. } | ArchiveError::Recompile { message, .. } => {
                f.write_str(message)
            }
            ArchiveError::Load(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for ArchiveError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Load(error) => Some(error),
            _ => None,
        }
    }
}

/// A rule's identities (S-F-37).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    /// The rule's source identity, combined with what it links, calls and reads.
    pub rule_sha256: String,
    /// The SHA-256 of its module's text.
    pub source_sha256: String,
    /// The SHA-256 of the canonical `{"compiler": ..., "ir": ...}`.
    pub compiled_sha256: String,
}

/// The parts of a policy an archive reads.
#[derive(Clone, Copy)]
pub struct Parts<'a> {
    /// The arena.
    pub ir: &'a Ir,
    /// The declarations.
    pub declarations: &'a [Declared],
    /// Their lowered parts.
    pub lowered: &'a [Lowered],
}

impl<'a> From<&'a crate::load::Policy> for Parts<'a> {
    fn from(policy: &'a crate::load::Policy) -> Parts<'a> {
        Parts {
            ir: policy.ir(),
            declarations: policy.declarations(),
            lowered: policy.lowered(),
        }
    }
}

/// The SHA-256 of the canonical `{"compiler": COMPILER, "ir": ir}`.
fn compiled_sha256(ir: &J) -> String {
    compiled_digest(&canonical_json(ir))
}

/// [`compiled_sha256`] of an IR whose canonical form is `ir`: the digest of the canonical
/// `{"compiler": COMPILER, "ir": ir}`.
fn compiled_digest(ir: &str) -> String {
    let compiler = canonical_json(&J::String(COMPILER.to_owned()));
    sha256_hex(format!("{{\"compiler\":{compiler},\"ir\":{ir}}}").as_bytes())
}

/// The identities of public rule `rule`.
///
/// # Panics
///
/// When the rule has no source identities, which only the rules an archive calls lack.
#[must_use]
pub fn identity(parts: Parts<'_>, rule: usize) -> Identity {
    let encoded = unit::encode::<false>(parts, rule);
    let ir = serde_json::to_value(&encoded.ir).expect("an IR encodes as JSON");
    let hashes = parts.declarations[rule]
        .hashes
        .as_ref()
        .expect("a listed rule has its source identities");
    Identity {
        rule_sha256: hashes.rule_sha256.clone(),
        source_sha256: hashes.source_sha256.clone(),
        compiled_sha256: compiled_sha256(&ir),
    }
}

/// An archive as written.
#[derive(Clone, Debug)]
pub struct Written {
    /// The canonical document.
    pub text: String,
    /// Its `policy_digest`.
    pub policy_digest: String,
    /// Its `compiled_sha256`.
    pub compiled_sha256: String,
}

/// The archive of public rule `rule`, compiled under `config`, with its policy-bound
/// `values` (S-F-36).
///
/// # Errors
///
/// When `values` are not exactly the rule's policy-bound slots with values of their types.
///
/// # Panics
///
/// When the rule has no source identities, which only the rules an archive calls lack.
pub(crate) fn write(
    parts: Parts<'_>,
    config: &Configuration,
    adapted: Adapted<'_>,
    reads: ChatReads,
    extensions: impl for<'a> FnOnce(
        &mut dyn Iterator<Item = (&'a Op, Option<&'a crate::foundation::ir::Ty>)>,
    ) -> Result<Map<String, J>, String>,
    rule: usize,
    values: &Map<String, J>,
) -> Result<Written, String> {
    let encoded = unit::encode::<true>(parts, rule);
    let declared = &parts.declarations[rule];
    let lowered = &parts.lowered[rule];
    check_values(&lowered.parameters, values)?;
    let hashes = declared
        .hashes
        .as_ref()
        .expect("a listed rule has its source identities");
    let ir = serde_json::to_value(&encoded.ir).expect("an IR encodes as JSON");
    let compiled = compiled_sha256(&ir);
    let mut names = needed(&encoded.ir);
    if clocked(parts, &encoded.declarations) {
        names
            .get_mut("inputs")
            .expect("every kind")
            .extend(list_sections(config, adapted.declared));
    }
    let mut resources = fingerprints(config, adapted.declared, &names);
    resources["adapters"] = J::Object(adapter_fingerprints(
        adapted.adapters.iter().copied(),
        reads,
        &names["inputs"],
    ));
    resources["extensions"] = J::Object(extensions(&mut encoded.ir.nodes.iter().map(
        |(op, children, _)| {
            (
                op,
                children.first().map(|index| &encoded.ir.nodes[*index].2.0),
            )
        },
    ))?);
    let mut document = json!({
        "kind": KIND,
        "format": FORMAT,
        "engine": ENGINE,
        "compiler": COMPILER,
        "config_version": crate::config::CONFIG_VERSION,
        "rule": {
            "name": declared.name,
            "metadata": metadata_json(&declared.metadata),
            "source_sha256": hashes.source_sha256,
            "rule_sha256": hashes.rule_sha256,
        },
        "parameters": {
            "schema": schema_json(&lowered.parameters),
            "policy_values": values,
        },
        "composition": composition(parts, &encoded.declarations, rule),
        "resources": resources,
        "ir": ir,
        "authored": serde_json::to_value(&encoded.authored).expect("labels encode as JSON"),
        "compiled_sha256": compiled,
    });
    let digest = sha256_hex(canonical_json(&document).as_bytes());
    document["policy_digest"] = J::String(digest.clone());
    Ok(Written {
        text: canonical_json(&document),
        policy_digest: digest,
        compiled_sha256: compiled,
    })
}

/// An archive loaded: its declarations lowered into `ir`, the archived rule last.
pub struct Read {
    /// The arena.
    pub ir: Ir,
    /// The declarations; only the archived rule is listed.
    pub declarations: Vec<Declared>,
    /// Their lowered parts.
    pub lowered: Vec<Lowered>,
    /// The policy-bound values.
    pub policy_values: Map<String, J>,
    /// The recorded `policy_digest`, which the loader recomputed.
    pub policy_digest: String,
    /// The recorded `compiled_sha256`, which the loader recomputed.
    pub compiled_sha256: String,
    /// Whether the rule reads every declared list section as its clock (S-C-16), which
    /// `resources.inputs` then lists.
    pub clocked: bool,
    /// The input sections `resources.inputs` records.
    pub inputs: BTreeSet<String>,
    /// The adapter fingerprints `resources.adapters` records, by conversation key, which the
    /// loader checks against the runtime's ([`check_adapters`]).
    pub adapters: Map<String, J>,
    /// Registered callback identities recorded by the compiler.
    pub extensions: Map<String, J>,
    /// Whether the rule reads the chat and the tools, which the runtime's adapters fill.
    pub reads: ChatReads,
    /// The pattern bank of `ir`: every string and regex compiled, and the automata built,
    /// at step 3 (S-F-36).
    pub bank: crate::pattern::Bank,
}

/// An archive whose form and header passed steps 1 and 2 of S-F-38.
pub struct Parsed<'a> {
    text: &'a str,
    fields: Map<String, J>,
}

impl Parsed<'_> {
    /// Step 3 of S-F-38: the archive's fields, canonical form and digests, what its IR
    /// needs, and its strings and regexes compiled. Of the runtime it reads only `finders`,
    /// the aliases its configuration declares as PII finders, whose calls are of the finder
    /// class (S-B-10); it loads no tokenizer, adapter or resource.
    ///
    /// # Errors
    ///
    /// The first check that fails.
    pub fn consistent(self, finders: &BTreeSet<String>) -> Result<Consistent, ArchiveError> {
        let read = consistent(self.text, &self.fields, finders)?;
        Ok(Consistent {
            read,
            fields: self.fields,
        })
    }
}

/// An archive that passed steps 1 to 3 of S-F-38.
pub struct Consistent {
    read: Read,
    fields: Map<String, J>,
}

impl Consistent {
    /// Steps 4 to 6 of S-F-38 for a runtime of `config`, whose input adapters declare the
    /// sections `declared`, or could not load for the reason `Err` holds, and `environment`;
    /// the runtime's adapters are checked with the adapters themselves ([`check_adapters`]).
    /// An adapter that could not load fails step 6 before the inputs are compared, as
    /// Quarry's `_checked_inputs` reports `runtime input configuration` first: the
    /// sections it would declare are unknown.
    ///
    /// # Errors
    ///
    /// The first check that fails.
    pub fn check(
        self,
        config: &Configuration,
        declared: Result<&IndexMap<String, InputDeclaration>, &str>,
        environment: &Environment,
    ) -> Result<Read, ArchiveError> {
        check(self.read, &self.fields, config, declared, environment)
    }
}

/// Steps 1 and 2 of S-F-38: the form and the header of archive `data`.
///
/// # Errors
///
/// The first check that fails.
pub fn parse(data: &[u8]) -> Result<Parsed<'_>, ArchiveError> {
    // Step 1: one JSON object, with no repeated key or non-finite number.
    let text = std::str::from_utf8(data)
        .map_err(|_| ArchiveError::malformed("compiled policy is not UTF-8"))?;
    let parsed = Exact::parse(text, false).map_err(|error| {
        ArchiveError::malformed(format!("compiled policy is not JSON: {}", error.message))
    })?;
    let python_archive = parsed.get("kind").and_then(Exact::as_str) == Some(KIND)
        && parsed.get("format_version").and_then(Exact::as_i64) == Some(9)
        && parsed.get("engine").is_none()
        && parsed.get("format").is_none();
    let max_depth = if python_archive {
        PYTHON_ARCHIVE_MAX_DEPTH
    } else {
        MAX_DEPTH
    };
    if let Some(fault) = parsed.fault(max_depth) {
        return Err(ArchiveError::malformed(format!(
            "compiled policy is not valid JSON: {}",
            fault.describe()
        )));
    }
    if python_archive {
        return Err(other_engine());
    }
    let document: J = serde_json::from_str(text).map_err(|error| {
        ArchiveError::malformed(format!("compiled policy is not JSON: {error}"))
    })?;
    let J::Object(fields) = document else {
        return Err(ArchiveError::malformed(
            "compiled policy is not a JSON object",
        ));
    };
    // Step 2: the header.
    if fields.get("kind").and_then(J::as_str) != Some(KIND) {
        return Err(ArchiveError::malformed(
            "compiled policy is not a Quarry archive",
        ));
    }
    if fields.get("engine").and_then(J::as_str) != Some(ENGINE) {
        return Err(other_engine());
    }
    if !matches!(fields.get("format").and_then(J::as_u64), Some(1 | FORMAT)) {
        return Err(ArchiveError::recompile(
            "format",
            Vec::new(),
            format!("compiled policy format is not {FORMAT}; compile the rule again"),
        ));
    }
    if fields.get("compiler").and_then(J::as_str) != Some(COMPILER) {
        return Err(ArchiveError::recompile(
            "compiler",
            Vec::new(),
            format!(
                "compiled policy was compiled by another compiler than {COMPILER:?}; compile the rule again"
            ),
        ));
    }
    Ok(Parsed { text, fields })
}

fn other_engine() -> ArchiveError {
    ArchiveError::recompile(
        "other_engine",
        Vec::new(),
        "compiled policy was written by another engine; compile the rule again",
    )
}

fn check(
    read: Read,
    fields: &Map<String, J>,
    config: &Configuration,
    adapters: Result<&IndexMap<String, InputDeclaration>, &str>,
    environment: &Environment,
) -> Result<Read, ArchiveError> {
    let none = IndexMap::new();
    let declared = adapters.unwrap_or(&none);
    // Step 4: the linked requirement.
    let rule = read.declarations.last().expect("an archive holds its rule");
    let _ = check_requirement(
        SOURCE,
        &rule.name,
        rule.metadata(REQUIREMENT_KEY),
        &environment.version,
    )
    .map_err(ArchiveError::Load)?
    .map_err(|issue| {
        ArchiveError::Load(
            LoadError::new(ErrorClass::Compatibility, String::new()).with_issues(vec![issue]),
        )
    })?;
    // Step 5: the policy-bound values.
    let parameters = &read
        .lowered
        .last()
        .expect("an archive holds its rule")
        .parameters;
    check_values(parameters, &read.policy_values).map_err(ArchiveError::inconsistent)?;
    // Step 6: the runtime's configuration version and resources.
    if fields["format"].as_u64() == Some(1) {
        return Err(ArchiveError::recompile(
            "extensions",
            Vec::new(),
            format!("compiled policy predates extension fingerprints; {RECOMPILE}"),
        ));
    }
    if fields["config_version"].as_u64() != Some(u64::from(crate::config::CONFIG_VERSION)) {
        return Err(ArchiveError::recompile(
            "config_version",
            Vec::new(),
            format!(
                "compiled policy was compiled for config_version {}, not {}",
                fields["config_version"],
                crate::config::CONFIG_VERSION
            ),
        ));
    }
    let recorded = &fields["resources"];
    let runtime = fingerprints(config, declared, &recorded_names(recorded));
    if read.clocked && adapters.is_ok() {
        // A list section the runtime adds is one more clock of the rule's flows.
        let added: Vec<String> = list_sections(config, declared)
            .filter(|name| recorded["inputs"].get(name).is_none())
            .collect();
        if !added.is_empty() {
            return Err(ArchiveError::recompile(
                "inputs",
                added.clone(),
                format!(
                    "runtime configuration declares list inputs the compiled policy's flows do \
                     not count as their clock: {}; {RECOMPILE}",
                    added.join(", ")
                ),
            ));
        }
    }
    check_fingerprints(config, recorded, &runtime, adapters)?;
    check_token_counter_costs(&read.ir, environment)?;
    Ok(read)
}

fn check_fingerprints(
    config: &Configuration,
    recorded: &J,
    runtime: &J,
    adapters: Result<&IndexMap<String, InputDeclaration>, &str>,
) -> Result<(), ArchiveError> {
    for kind in RESOURCES
        .into_iter()
        .filter(|kind| !matches!(*kind, "adapters" | "extensions"))
    {
        let (J::Object(recorded), J::Object(runtime)) = (&recorded[kind], &runtime[kind]) else {
            unreachable!("step 3 checked every resource kind");
        };
        let named = |missing: bool| -> Vec<String> {
            recorded
                .iter()
                .filter(|(name, fingerprint)| match runtime.get(*name) {
                    None => missing,
                    Some(found) => !missing && found != *fingerprint,
                })
                .map(|(name, _)| name.clone())
                .collect()
        };
        if let ("inputs", Err(problem)) = (kind, adapters) {
            return Err(adapters_unavailable(config, problem));
        }
        let (plural, configuration) = resource_words(kind);
        let missing = named(true);
        if !missing.is_empty() {
            return Err(ArchiveError::recompile(
                kind,
                missing.clone(),
                format!(
                    "runtime configuration is missing {plural}: {}; {RECOMPILE}",
                    missing.join(", ")
                ),
            ));
        }
        let differ = named(false);
        if !differ.is_empty() {
            if kind == "texts" {
                return Err(text_fingerprint_mismatch(config, recorded, runtime, differ));
            }
            return Err(ArchiveError::recompile(
                kind,
                differ.clone(),
                format!(
                    "runtime {configuration} from the compiled policy for: {}; {RECOMPILE}",
                    differ.join(", ")
                ),
            ));
        }
    }
    Ok(())
}

fn text_fingerprint_mismatch(
    config: &Configuration,
    recorded: &Map<String, J>,
    runtime: &Map<String, J>,
    different: Vec<String>,
) -> ArchiveError {
    let only_line_endings = different.iter().all(|name| {
        config
            .text_line_endings
            .get(name)
            .is_some_and(|(raw, resolved)| {
                recorded[name].as_str() == Some(raw.as_str())
                    && runtime[name].as_str() == Some(resolved.as_str())
            })
    });
    if only_line_endings {
        let message = format!(
            "compiled text fingerprints match the file bytes before line-ending normalization \
             for: {}; compile the rule again under this runtime's configuration",
            different.join(", ")
        );
        return ArchiveError::recompile("texts", different, message);
    }
    ArchiveError::Invalid {
        reason: None,
        message: "invalid compiled policy: runtime text resources differ from the compiled policy"
            .into(),
    }
}

/// A token operation's compiled class must agree with the runtime checked at step 6.
fn check_token_counter_costs(ir: &Ir, environment: &Environment) -> Result<(), ArchiveError> {
    let different_counters: Vec<_> = ir
        .nodes()
        .filter_map(|(_, node)| node.op.token_alias())
        .filter(|alias| {
            ir.has_paid_token_counter(alias)
                != environment
                    .models
                    .get(*alias)
                    .is_some_and(Model::has_paid_token_counter)
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(str::to_owned)
        .collect();
    if !different_counters.is_empty() {
        let message = format!(
            "runtime token counter cost differs from the compiled policy for: {}; {RECOMPILE}",
            different_counters.join(", ")
        );
        return Err(ArchiveError::recompile(
            "models",
            different_counters,
            message,
        ));
    }
    Ok(())
}

/// The deepest an archive nests: its IR is a flat list of nodes.
const MAX_DEPTH: usize = 128;

/// Format-9 Python archives use nested payloads and can have 254 container levels.
const PYTHON_ARCHIVE_MAX_DEPTH: usize = 254;

/// Checks the fields, form and both digests of an archive's `fields` written as `text`: its
/// `policy_digest` and `compiled_sha256`, recomputed.
fn sealed(text: &str, fields: &Map<String, J>) -> Result<(String, String), ArchiveError> {
    let keys: BTreeSet<&str> = fields.keys().map(String::as_str).collect();
    if keys != FIELDS.into_iter().collect() {
        return Err(ArchiveError::inconsistent(
            "compiled policy fields do not match the archive format",
        ));
    }
    // The canonical form of the document and of the document without its `policy_digest`,
    // from one encoding of each field.
    let (mut whole, mut without) = (String::from("{"), String::from("{"));
    let mut ir = String::new();
    for (at, (key, value)) in fields.iter().enumerate() {
        let encoded = canonical_json(value);
        let field = format!("{}:{encoded}", canonical_json(&J::String(key.clone())));
        if at > 0 {
            whole.push(',');
        }
        whole.push_str(&field);
        if key != "policy_digest" {
            if without.len() > 1 {
                without.push(',');
            }
            without.push_str(&field);
        }
        if key == "ir" {
            ir = encoded;
        }
    }
    whole.push('}');
    without.push('}');
    if whole != text {
        return Err(ArchiveError::inconsistent(
            "compiled policy is not in canonical form",
        ));
    }
    let digest = sha256_hex(without.as_bytes());
    if fields["policy_digest"].as_str() != Some(digest.as_str()) {
        return Err(ArchiveError::inconsistent(
            "compiled policy's policy_digest differs from its content",
        ));
    }
    let compiled = compiled_digest(&ir);
    if fields["compiled_sha256"].as_str() != Some(compiled.as_str()) {
        return Err(ArchiveError::inconsistent(
            "compiled policy's compiled_sha256 differs from its IR",
        ));
    }
    Ok((digest, compiled))
}

/// The policy-bound values of an archive's `parameters`.
fn policy_values(parameters: &J) -> Result<Map<String, J>, &'static str> {
    match parameters {
        J::Object(parameters)
            if parameters.len() == 2
                && parameters.contains_key("schema")
                && parameters.contains_key("policy_values") =>
        {
            match &parameters["policy_values"] {
                J::Object(values) => Ok(values.clone()),
                _ => Err("policy_values is not an object"),
            }
        }
        _ => Err("parameters are not a schema and policy values"),
    }
}

/// Checks that an archive's `resources` list exactly what the unit `encoded` reads, each
/// with a digest; whether the unit reads every list section as its clock, and what its rule
/// reads that an input adapter fills ([`adapter_reads`]).
fn resources_read(
    fields: &Map<String, J>,
    parts: Parts<'_>,
    encoded: &unit::Encoded,
) -> Result<(bool, ChatReads), ArchiveError> {
    let inconsistent = |what: &str| ArchiveError::inconsistent(format!("compiled policy {what}"));
    let clocked = clocked(parts, &encoded.declarations);
    let recorded = recorded_names(&fields["resources"]);
    let mut needs = needed(&encoded.ir);
    if clocked {
        // The clock sections are the compiling configuration's list sections, which the IR
        // does not name: they are recorded beside the sections it reads.
        if !needs["inputs"].is_subset(&recorded["inputs"]) {
            return Err(inconsistent("resources differ from those the IR reads"));
        }
        needs.insert("inputs", recorded["inputs"].clone());
    }
    // The adapters are named by the compiling configuration's conversation keys, which the IR
    // does not hold; the loader checks them against the runtime's (`check_adapters`).
    needs.insert("adapters", recorded["adapters"].clone());
    needs.insert("extensions", recorded["extensions"].clone());
    if fields["format"].as_u64() == Some(1) && !recorded["extensions"].is_empty()
        || !recorded["extensions"]
            .iter()
            .all(|key| extension_key_is_valid(key))
    {
        return Err(inconsistent("holds an invalid extension key"));
    }
    if recorded != needs
        || !RESOURCES.iter().all(|kind| {
            fields["resources"][kind].as_object().is_some_and(|map| {
                map.values()
                    .all(|value| value.as_str().is_some_and(is_sha256))
            })
        })
        || fields["resources"].as_object().map(Map::len) != Some(RESOURCES.len())
    {
        return Err(inconsistent("resources differ from those the IR reads"));
    }
    Ok((
        clocked,
        adapter_reads(fields, parts, parts.declarations.len() - 1)?,
    ))
}

/// The registration kind and the escaped alias and configured name are separate.
pub(crate) fn extension_key(kind: &str, alias: &str, name: &str) -> String {
    let escape = |component: &str| component.replace('%', "%25").replace(':', "%3A");
    format!("{kind}:{}:{}", escape(alias), escape(name))
}

fn extension_key_is_valid(key: &str) -> bool {
    let mut parts = key.split(':');
    matches!(
        parts.next(),
        Some(
            "application_adapter"
                | "application_tokenizer"
                | "application_transform"
                | "score_builder"
                | "text_builder"
                | "calibrator"
        )
    ) && parts.next().is_some()
        && parts.next().is_some()
        && parts.next().is_none()
}

/// What rule `last` of `parts` reads that an input adapter fills: the chat, the tools or an
/// input section. A rule that reads none of them records no adapter fingerprint.
fn adapter_reads(
    fields: &Map<String, J>,
    parts: Parts<'_>,
    last: usize,
) -> Result<ChatReads, ArchiveError> {
    let reads = crate::load::reads::rule_reads(parts.ir, parts.lowered, last);
    let recorded = &fields["resources"];
    if recorded["adapters"]
        .as_object()
        .is_some_and(|adapters| !adapters.is_empty())
        && !reads.chat
        && !reads.tools
        && recorded_names(recorded)["inputs"].is_empty()
    {
        return Err(ArchiveError::inconsistent(
            "compiled policy resources differ from those the IR reads",
        ));
    }
    Ok(ChatReads {
        chat: reads.chat,
        tools: reads.tools,
    })
}

/// Step 3 of S-F-38, with the PII finder aliases `finders`, whose calls are of the finder
/// class (S-B-10).
#[expect(
    clippy::too_many_lines,
    reason = "checks the archive records in stage order"
)]
fn consistent(
    text: &str,
    fields: &Map<String, J>,
    finders: &BTreeSet<String>,
) -> Result<Read, ArchiveError> {
    let (digest, compiled) = sealed(text, fields)?;
    let inconsistent = |what: &str| ArchiveError::inconsistent(format!("compiled policy {what}"));
    let unit: unit::UnitIr = unit::UnitIr::deserialize(&fields["ir"])
        .map_err(|error| inconsistent(&format!("IR does not decode: {error}")))?;
    let authored: Vec<unit::AuthoredIr> = Vec::<unit::AuthoredIr>::deserialize(&fields["authored"])
        .map_err(|error| inconsistent(&format!("authored does not decode: {error}")))?;
    let rule =
        Rule::of(&fields["rule"]).ok_or_else(|| inconsistent("rule is not a rule record"))?;
    let values = policy_values(&fields["parameters"]).map_err(inconsistent)?;
    let members = Members::of(&fields["composition"])
        .ok_or_else(|| inconsistent("composition is not a composition record"))?;
    let mut ir = Ir::default();
    ir.set_finders(finders.iter().cloned());
    let decoded = unit::decode(unit, authored, &mut ir)
        .map_err(|message| inconsistent(&format!("IR is out of place: {message}")))?;
    let last = decoded.declarations.len() - 1;
    let mut declarations: Vec<Declared> = decoded
        .declarations
        .into_iter()
        .enumerate()
        .map(|(at, (kind, name, groups))| {
            let archived = at == last;
            let kind = match kind {
                unit::KindIr::Rule => Kind::Rule,
                unit::KindIr::PrivateRule => Kind::PrivateRule,
                unit::KindIr::Value => Kind::Value,
            };
            Declared {
                metadata: if archived {
                    rule.metadata.clone()
                } else {
                    members.metadata.get(&name).cloned().unwrap_or_default()
                },
                hashes: archived.then(|| rule.hashes.clone()),
                listed: archived,
                name,
                source: SOURCE.to_owned(),
                kind,
                groups: groups
                    .into_iter()
                    .map(|(name, kind)| Import { name, kind })
                    .collect(),
                parameters: Vec::new(),
            }
        })
        .collect();
    for (declaration, lowered) in declarations.iter_mut().zip(&decoded.lowered) {
        declaration.parameters.clone_from(&lowered.parameters);
    }
    let parts = Parts {
        ir: &ir,
        declarations: &declarations,
        lowered: &decoded.lowered,
    };
    if !declarations[last].is_public_rule() || declarations[last].name != rule.name {
        return Err(inconsistent("rule is not the IR's last declaration"));
    }
    if !unit::in_unit_order(parts, last) {
        return Err(inconsistent("IR declarations are not in canonical order"));
    }
    // The IR encodes as it was written: canonical numbering, every derived part as the
    // declarations hold it.
    let encoded = unit::encode::<true>(parts, last);
    if serde_json::to_value(&encoded.ir).ok().as_ref() != Some(&fields["ir"])
        || serde_json::to_value(&encoded.authored).ok().as_ref() != Some(&fields["authored"])
    {
        return Err(inconsistent("IR is not in canonical order"));
    }
    if fields["parameters"]["schema"] != schema_json(&decoded.lowered[last].parameters) {
        return Err(inconsistent("parameter schema differs from the IR's"));
    }
    if fields["composition"] != composition(parts, &encoded.declarations, last) {
        return Err(inconsistent("composition differs from the IR's"));
    }
    let (clocked, reads) = resources_read(fields, parts, &encoded)?;
    if declarations[last].groups.is_empty() && rule.hashes.rule_sha256 != rule.hashes.source_sha256
    {
        return Err(inconsistent(
            "rule_sha256 differs from source_sha256 for a rule that links nothing",
        ));
    }
    if !fields["config_version"].is_u64() {
        return Err(inconsistent("config_version is not a number"));
    }
    // Last of the step: every string and regex checked against the dialect and compiled, as
    // a source load does, so a regex its source load refuses fails here, before any check of
    // the runtime, and no scan meets one (S-F-36).
    let bank = crate::pattern::Bank::new(&ir)
        .map_err(|error| inconsistent(&format!("holds a string that does not compile: {error}")))?;
    let registrations = |kind: &str| {
        fields["resources"][kind]
            .as_object()
            .cloned()
            .unwrap_or_default()
    };
    Ok(Read {
        ir,
        declarations,
        lowered: decoded.lowered,
        policy_values: values,
        policy_digest: digest,
        compiled_sha256: compiled,
        clocked,
        inputs: recorded_names(&fields["resources"])["inputs"].clone(),
        adapters: registrations("adapters"),
        extensions: registrations("extensions"),
        reads,
        bank,
    })
}

fn is_sha256(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// The `rule` record.
struct Rule {
    name: String,
    metadata: Vec<(String, String)>,
    hashes: Hashes,
}

impl Rule {
    fn of(value: &J) -> Option<Rule> {
        let J::Object(fields) = value else {
            return None;
        };
        if fields.len() != 4 {
            return None;
        }
        let text = |key: &str| fields.get(key)?.as_str().map(str::to_owned);
        let metadata = fields
            .get("metadata")?
            .as_object()?
            .iter()
            .map(|(key, value)| Some((key.clone(), value.as_str()?.to_owned())))
            .collect::<Option<Vec<_>>>()?;
        let hashes = Hashes {
            source_sha256: text("source_sha256").filter(|hash| is_sha256(hash))?,
            rule_sha256: text("rule_sha256").filter(|hash| is_sha256(hash))?,
        };
        Some(Rule {
            name: text("name")?,
            metadata,
            hashes,
        })
    }
}

/// The member metadata a `composition` record gives each linked child, by name.
struct Members {
    metadata: BTreeMap<String, Vec<(String, String)>>,
}

impl Members {
    fn of(value: &J) -> Option<Members> {
        let mut metadata = BTreeMap::new();
        let mut add = |members: &J| -> Option<()> {
            for member in members.as_array()? {
                let name = member.get("name")?.as_str()?.to_owned();
                let pairs = member
                    .get("metadata")?
                    .as_object()?
                    .iter()
                    .map(|(key, value)| Some((key.clone(), value.as_str()?.to_owned())))
                    .collect::<Option<Vec<_>>>()?;
                metadata.insert(name, pairs);
            }
            Some(())
        };
        add(value.get("members")?)?;
        for called in value.get("called")?.as_array()? {
            add(called.get("members")?)?;
        }
        Some(Members { metadata })
    }
}

/// Checks that `values` hold exactly the policy-bound slots of `schema`, each of its type.
fn check_values(
    schema: &[crate::load::ParameterSpec],
    values: &Map<String, J>,
) -> Result<(), String> {
    let slots: BTreeMap<&str, &str> = schema
        .iter()
        .filter(|slot| slot.binding == "policy")
        .map(|slot| (slot.name.as_str(), slot.kind.as_str()))
        .collect();
    for name in values.keys() {
        if !slots.contains_key(name.as_str()) {
            return Err(format!("policy value {name:?} names no policy parameter"));
        }
    }
    for (name, kind) in slots {
        let fits = match (kind, values.get(name)) {
            ("boolean", Some(J::Bool(_)))
            | ("number", Some(J::Number(_)))
            | ("text", Some(J::String(_))) => true,
            (_, None) => return Err(format!("policy parameter {name:?} has no value")),
            _ => false,
        };
        if !fits {
            return Err(format!("policy value of {name:?} is not a {kind}"));
        }
    }
    Ok(())
}

fn metadata_json(metadata: &[(String, String)]) -> J {
    J::Object(
        metadata
            .iter()
            .map(|(key, value)| (key.clone(), J::String(value.clone())))
            .collect(),
    )
}

fn schema_json(parameters: &[crate::load::ParameterSpec]) -> J {
    J::Array(
        parameters
            .iter()
            .map(|slot| json!({"name": slot.name, "type": slot.kind, "binding": slot.binding}))
            .collect(),
    )
}

/// The `composition` record of `rule` (S-F-36): its members, each composed rule a call
/// reaches with its members, and the values it links, by name.
fn composition(parts: Parts<'_>, unit: &[usize], rule: usize) -> J {
    let declarations = parts.declarations;
    let members = |owner: usize| -> J {
        let owner = &declarations[owner];
        let mut listed = Vec::new();
        for group in &owner.groups {
            let children: &[usize] = match &group.kind {
                GroupKind::Rule(index) => std::slice::from_ref(index),
                GroupKind::Pack(indices) if owner.is_owner() => indices,
                _ => &[],
            };
            for child in children {
                listed.push(json!({
                    "name": declarations[*child].name,
                    "group": group.name,
                    "metadata": metadata_json(&member_metadata(&declarations[*child].metadata)),
                }));
            }
        }
        J::Array(listed)
    };
    let called: Vec<J> = unit
        .iter()
        .filter(|index| **index != rule)
        .filter(|index| declarations[**index].is_public_rule() && declarations[**index].is_owner())
        .map(|index| json!({"name": declarations[*index].name, "members": members(*index)}))
        .collect();
    let values: BTreeSet<&str> = linked_values(declarations, rule)
        .into_iter()
        .map(|index| declarations[index].name.as_str())
        .collect();
    json!({
        "members": members(rule),
        "called": called,
        "values": values.into_iter().collect::<Vec<_>>(),
    })
}

/// The resources a unit reads, by kind and name.
type Names = BTreeMap<&'static str, BTreeSet<String>>;

fn needed(unit: &unit::UnitIr) -> Names {
    let mut names: Names = RESOURCES
        .iter()
        .map(|kind| (*kind, BTreeSet::new()))
        .collect();
    for declaration in &unit.declarations {
        let entry = |names: &mut Names, kind: &'static str, items: &[String]| {
            names
                .get_mut(kind)
                .expect("every kind")
                .extend(items.iter().cloned());
        };
        entry(&mut names, "texts", &declaration.texts);
        entry(&mut names, "transforms", &declaration.transforms);
    }
    for (op, ..) in &unit.nodes {
        match op {
            Op::Section(section) => {
                names
                    .get_mut("inputs")
                    .expect("every kind")
                    .insert(section.clone());
            }
            Op::Model { alias, .. } | Op::Alias(alias) => {
                names
                    .get_mut("models")
                    .expect("every kind")
                    .insert(alias.clone());
            }
            _ => {}
        }
    }
    names
}

fn recorded_names(resources: &J) -> Names {
    RESOURCES
        .iter()
        .map(|kind| {
            let names = resources
                .get(kind)
                .and_then(J::as_object)
                .map_or_else(BTreeSet::new, |map| map.keys().cloned().collect());
            (*kind, names)
        })
        .collect()
}

/// Whether the declarations `unit` of `parts` read every declared list section as their
/// flows' clock (S-C-16).
fn clocked(parts: Parts<'_>, unit: &[usize]) -> bool {
    crate::load::reads::archive_clocked(
        parts.ir,
        unit.iter().flat_map(|index| {
            let lowered = &parts.lowered[*index];
            [
                Some(lowered.condition),
                lowered.conversation,
                lowered.collect,
            ]
            .into_iter()
            .flatten()
        }),
    )
}

/// The list sections `config` and its adapters (`declared`) declare, which a clocked flow
/// reads.
fn list_sections<'a>(
    config: &'a Configuration,
    declared: &'a IndexMap<String, InputDeclaration>,
) -> impl Iterator<Item = String> + 'a {
    config
        .inputs
        .iter()
        .chain(declared)
        .filter(|(_, input)| !input.single)
        .map(|(name, _)| name.clone())
}

/// What every recompile error of a runtime's resources tells the host to do.
const RECOMPILE: &str = "compile the rule again under this runtime's configuration, or load \
                         it under the configuration it was compiled with";

/// How a missing resource of `kind` and a differing one are named in a load error, as
/// Quarry names them.
fn resource_words(kind: &str) -> (&'static str, &'static str) {
    match kind {
        "texts" => ("text resources", "text resources differ"),
        "models" => ("models", "model configuration differs"),
        "transforms" => ("transforms", "transform configuration differs"),
        "inputs" => ("inputs", "input declarations differ"),
        _ => ("extensions", "extensions differ"),
    }
}

/// The fingerprint of each adapter of `adapters` that fills what a rule reads (S-F-39), by
/// conversation key: an adapter that fills one of the input `sections` it reads, the chat
/// when it reads the chat, or the tools when it reads the tools, as Quarry's
/// `adapter_fingerprints`. Each is the SHA-256 of the adapter's name and version.
#[must_use]
pub fn adapter_fingerprints<'a>(
    adapters: impl IntoIterator<Item = AdapterIdentity<'a>>,
    reads: ChatReads,
    sections: &BTreeSet<String>,
) -> Map<String, J> {
    adapters
        .into_iter()
        .filter(|adapter| {
            adapter
                .sections
                .iter()
                .any(|section| match section.as_str() {
                    "messages" => reads.chat,
                    "tools" => reads.tools,
                    _ => sections.contains(section),
                })
        })
        .map(|adapter| {
            let identity = json!({"adapter": adapter.name, "version": adapter.version});
            (
                adapter.key.to_owned(),
                J::String(sha256_hex(canonical_json(&identity).as_bytes())),
            )
        })
        .collect()
}

/// Step 6 of S-F-38 for the adapters: the adapters `recorded` filled what the rule reads when
/// it was compiled, and the runtime's adapters that fill it, `runtime`, must be the same, at
/// the same versions, both ways: an adapter the runtime adds for a surface the rule reads was
/// never part of its identity.
///
/// # Errors
///
/// `recompile_required` with reason `adapters`, naming the conversation keys that differ.
pub fn check_adapters(
    recorded: &Map<String, J>,
    runtime: &Map<String, J>,
) -> Result<(), ArchiveError> {
    check_registrations("adapters", recorded, runtime)
}

pub(crate) fn check_registrations(
    kind: &'static str,
    recorded: &Map<String, J>,
    runtime: &Map<String, J>,
) -> Result<(), ArchiveError> {
    let differ: Vec<String> = recorded
        .keys()
        .chain(runtime.keys())
        .filter(|key| recorded.get(*key) != runtime.get(*key))
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if differ.is_empty() {
        return Ok(());
    }
    Err(ArchiveError::recompile(
        kind,
        differ.clone(),
        format!(
            "runtime {kind} differ from the compiled policy for: {}; {RECOMPILE}",
            differ.join(", ")
        ),
    ))
}

/// The error of a runtime whose input adapters do not load (`problem`, S-A-36), which the
/// loader reports at step 6 of S-F-38, naming the runtime's adapter keys.
#[must_use]
pub fn adapters_unavailable(config: &Configuration, problem: &str) -> ArchiveError {
    ArchiveError::recompile(
        "adapters",
        config.adapters.keys().cloned().collect(),
        format!(
            "runtime input configuration: {problem}; fix the runtime's adapters: entries, or \
             pass the host's adapters as input_adapters"
        ),
    )
}

/// The fingerprints of S-F-39 of `names` under `config`: a name `config` lacks has none.
fn fingerprints(
    config: &Configuration,
    declared: &IndexMap<String, InputDeclaration>,
    names: &Names,
) -> J {
    let hash = |value: &Exact| sha256_hex(exact_json(value, false).as_bytes());
    let mut out = Map::new();
    for kind in RESOURCES {
        let mut entries = Map::new();
        for name in &names[kind] {
            let fingerprint = match kind {
                "texts" => config
                    .texts
                    .get(name)
                    .map(|text| sha256_hex(text.as_bytes())),
                "models" => config
                    .models
                    .get(name)
                    .map(|model| hash(&model_json(model))),
                "transforms" => config
                    .transforms
                    .get(name)
                    .map(|transform| hash(&transform_json(config, transform))),
                "inputs" => config
                    .inputs
                    .get(name)
                    .or_else(|| declared.get(name))
                    .map(|input| hash(&input_json(input))),
                // Callbacks are fingerprinted from the registrations that supply their reads.
                _ => None,
            };
            if let Some(fingerprint) = fingerprint {
                entries.insert(name.clone(), J::String(fingerprint));
            }
        }
        out.insert(kind.to_owned(), J::Object(entries));
    }
    J::Object(out)
}

/// A model's configuration as its fingerprint reads it, with no alias `revision`.
/// The fingerprint is the same in every build ([`portable_model_json`]).
fn model_json(model: &ModelConfig) -> Exact {
    edit_fields(&model.fingerprint_json(), |name, value| match name {
        "revision" => Some(Exact::Null),
        "score" => Some(edit_fields(value, |name, value| {
            (!value.is_null()
                || !crate::extension::installed()
                    .builders
                    .iter()
                    .any(|builder| builder.sample_template && builder.name == name))
            .then(|| value.clone())
        })),
        _ => Some(value.clone()),
    })
}

/// A transform's identity as Quarry's `transform_hashes` writes it.
fn transform_json(config: &Configuration, transform: &crate::config::Transform) -> Exact {
    match transform {
        crate::config::Transform::Local { .. } | crate::config::Transform::Operations(_) => {
            transform.to_json()
        }
        crate::config::Transform::Model { model, parts } => json!({
            "model": model,
            "model_sha256": config.models.get(model)
                .map(|found| sha256_hex(exact_json(&model_json(found), false).as_bytes())),
            "parts": parts,
        })
        .into(),
    }
}

/// An input section's declaration without its descriptions.
fn input_json(input: &InputDeclaration) -> Exact {
    fn fact(value: &Exact) -> Exact {
        edit_fields(value, |name, value| match name {
            "description" => None,
            "fields" => Some(edit_fields(value, |_, value| Some(fact(value)))),
            _ => Some(value.clone()),
        })
    }
    edit_fields(&input.to_json(), |name, value| match name {
        "description" => None,
        "content" => Some(Exact::Array(
            value
                .as_array()
                .expect("input content is an array")
                .iter()
                .map(|field| {
                    edit_fields(field, |name, value| {
                        (name != "description").then(|| value.clone())
                    })
                })
                .collect(),
        )),
        "facts" => Some(edit_fields(value, |_, value| Some(fact(value)))),
        _ => Some(value.clone()),
    })
}

fn edit_fields(value: &Exact, edit: impl Fn(&str, &Exact) -> Option<Exact>) -> Exact {
    value.as_object().map_or_else(
        || value.clone(),
        |fields| {
            Exact::object(fields.iter().filter_map(|(name, value)| {
                edit(&name.text, value).map(|value| (name.clone(), value))
            }))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const PYTHON_HEADER: &str = r#""kind":"quarry.compiled-policy","format_version":9"#;

    fn nested_archive(header: &str, depth: usize, leaf: &str) -> String {
        let arrays = depth - 1;
        format!(
            r#"{{{header},"rule":{}{leaf}{}}}"#,
            "[".repeat(arrays),
            "]".repeat(arrays),
        )
    }

    #[test]
    fn a_python_quarry_archive_requires_recompilation() {
        for depth in [1, PYTHON_ARCHIVE_MAX_DEPTH] {
            let archive = nested_archive(PYTHON_HEADER, depth, "null");
            let Err(error) = parse(archive.as_bytes()) else {
                panic!("an archive without the Rust engine marker must be recompiled");
            };
            assert_eq!(error.code(), "recompile_required");
            assert!(matches!(
                error,
                ArchiveError::Recompile {
                    reason: "other_engine",
                    ..
                }
            ));
        }
    }

    #[test]
    fn rejects_invalid_or_overly_nested_archives() {
        let native_header = r#""kind":"quarry.compiled-policy","engine":"rust","format":2"#;
        let ambiguous_header =
            r#""kind":"quarry.compiled-policy","format_version":9,"engine":null"#;
        let float_version = r#""kind":"quarry.compiled-policy","format_version":9.0"#;
        for (header, depth, leaf) in [
            (native_header, MAX_DEPTH + 1, "null"),
            (ambiguous_header, MAX_DEPTH + 1, "null"),
            (float_version, MAX_DEPTH + 1, "null"),
            (PYTHON_HEADER, PYTHON_ARCHIVE_MAX_DEPTH + 1, "null"),
            (PYTHON_HEADER, MAX_DEPTH + 1, r#"{"key":1,"key":2}"#),
            (PYTHON_HEADER, MAX_DEPTH + 1, "1e999"),
            (PYTHON_HEADER, MAX_DEPTH + 1, r#""\ud800""#),
        ] {
            let archive = nested_archive(header, depth, leaf);
            assert!(matches!(
                parse(archive.as_bytes()),
                Err(ArchiveError::Invalid {
                    reason: Some("malformed"),
                    ..
                })
            ));
        }
    }

    #[test]
    fn a_list_type_nests_in_the_archive_no_deeper_than_any_other() {
        // `[depth, item]`: a list type deeper than the reader's recursion limit reads back.
        let deep = (0..300).fold(crate::foundation::ir::Ty::Bool, |item, _| {
            crate::foundation::ir::Ty::List(Box::new(item))
        });
        let text = serde_json::to_string(&unit::TyIr(deep.clone())).expect("JSON");
        assert_eq!(text, r#"[300,"Bool"]"#);
        let read: unit::TyIr = serde_json::from_str(&text).expect("it reads");
        assert_eq!(read, unit::TyIr(deep));
        assert!(serde_json::from_str::<unit::TyIr>(r#"[2000,"Bool"]"#).is_err());
        assert!(serde_json::from_str::<unit::TyIr>(r#"[0,{"List":"Bool"}]"#).is_err());
    }
}
