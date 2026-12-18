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

//! The resource blocks: `texts` (S-G-65), `llm_rate_limits` (S-G-66), `model_cache`
//! (S-G-67), `transforms`, `inputs` and `adapters` (S-G-59).

use std::path::Path;

use indexmap::IndexMap;
use serde_json::json;

use crate::foundation::digests::sha256_hex;
use crate::foundation::numbers::Int;
use crate::services::json::Json as Exact;

use super::models::{ModelConfig, node_json};
use super::value::{Node, Value};
use super::{ConfigurationError, Result, get, mapping, required_string};
use crate::foundation::quoting::py_repr_str;

/// One `llm_rate_limits` entry (S-G-66).
#[derive(Clone, Debug, PartialEq)]
pub struct RateLimit {
    /// Requests per interval; None is no cap.
    pub requests_per_interval: Option<Int>,
    /// The interval, seconds.
    pub interval_seconds: f64,
    /// Calls at once; None is no cap.
    pub max_concurrent: Option<Int>,
}

impl RateLimit {
    pub(super) fn to_json(&self) -> Exact {
        let count = |value: &Option<Int>| value.clone().map_or(Exact::Null, Exact::Int);
        Exact::object([
            ("requests_per_minute", count(&self.requests_per_interval)),
            ("max_concurrent", count(&self.max_concurrent)),
        ])
    }
}

fn built_in_rate_limit() -> &'static RateLimit {
    static DEFAULT: crate::foundation::process::PerProcess<RateLimit> =
        crate::foundation::process::PerProcess::new();
    DEFAULT.get(|| {
        rate_limit_entry(
            super::shipped("rate_limits")
                .get("default")
                .expect("shipped rate limit"),
            "default",
        )
        .expect("valid shipped rate limit")
        .expect("shipped rate limit entry")
        .over(&RateLimit {
            requests_per_interval: None,
            interval_seconds: 60.0,
            max_concurrent: None,
        })
    })
}

pub(super) fn default_rate_limits() -> IndexMap<String, RateLimit> {
    IndexMap::from([("default".to_owned(), built_in_rate_limit().clone())])
}

/// The settings one entry writes. Omitted fields inherit. An explicit null removes a cap
/// or resets the interval to its built-in value.
#[derive(Default)]
#[expect(
    clippy::option_option,
    reason = "a field left out differs from one written as null"
)]
struct Written {
    requests: Option<Option<Int>>,
    concurrent: Option<Option<Int>>,
}

impl Written {
    fn over(self, base: &RateLimit) -> RateLimit {
        RateLimit {
            requests_per_interval: self
                .requests
                .unwrap_or_else(|| base.requests_per_interval.clone()),
            interval_seconds: 60.0,
            max_concurrent: self
                .concurrent
                .unwrap_or_else(|| base.max_concurrent.clone()),
        }
    }
}

/// The fields a rate-limit entry can name.
const RATE_FIELDS: &[&str] = &["requests_per_minute", "max_concurrent"];

fn optional_count(
    entries: &[(String, Node)],
    name: &str,
    owner: &str,
    path: &str,
) -> Result<Option<Int>> {
    let Some(node) = get(entries, name).filter(|node| !node.is_null()) else {
        return Ok(None);
    };
    let field = format!("{path}.{name}");
    let maximum = if name == "max_concurrent" {
        tokio::sync::Semaphore::MAX_PERMITS
    } else {
        usize::MAX
    };
    let count = match &node.value {
        Value::Int(digits) if !digits.starts_with('-') && digits != "0" => digits
            .parse::<usize>()
            .ok()
            .filter(|&count| count <= maximum)
            .ok_or_else(|| {
                ConfigurationError::at(&field, format!("{owner} {name} exceeds {maximum}"))
                    .with_reason(super::Reason::CountOverflow)
            })?,
        _ => {
            return Err(ConfigurationError::at(
                &field,
                format!("{owner} {name} must be a positive integer or null"),
            ));
        }
    };
    Ok(Int::parse(&count.to_string()))
}

/// One entry as written; None for a null entry, which has no caps.
fn rate_limit_entry(node: &Node, provider: &str) -> Result<Option<Written>> {
    if node.is_null() {
        return Ok(None);
    }
    let owner = format!("Rate limit '{provider}'");
    let path = format!("rate_limits.{provider}");
    let entries = mapping(node, &owner, &path, RATE_FIELDS)?;
    let mut written = Written::default();
    if get(entries, "requests_per_minute").is_some() {
        written.requests = Some(optional_count(
            entries,
            "requests_per_minute",
            &owner,
            &path,
        )?);
    }
    if get(entries, "max_concurrent").is_some() {
        written.concurrent = Some(optional_count(entries, "max_concurrent", &owner, &path)?);
    }
    Ok(Some(written))
}

/// `llm_rate_limits`: the built-in `default` completed by a written `default`, and each other
/// entry completed by the `default` entry (S-G-66).
pub(super) fn rate_limits(
    node: Option<&Node>,
    models: &IndexMap<String, ModelConfig>,
) -> Result<IndexMap<String, RateLimit>> {
    let mut limits = default_rate_limits();
    let Some(node) = node.filter(|n| !n.is_null()) else {
        return Ok(limits);
    };
    let Some(entries) = node.as_map() else {
        return Err(ConfigurationError::at(
            "rate_limits",
            "rate_limits must be a mapping",
        ));
    };
    let mut written: Vec<(String, Option<Written>)> = Vec::new();
    for (provider, entry) in entries {
        if provider != "default"
            && !models.values().any(|model| {
                let matches = |id: &str| {
                    id == provider
                        || id
                            .split_once('/')
                            .is_some_and(|(prefix, _)| prefix.to_lowercase() == *provider)
                };
                matches(&model.model)
                    || model.tokens.as_ref().is_some_and(|tokens| {
                        tokens.adapter != "hf_tokenizer"
                            && tokens.model.as_deref().is_some_and(matches)
                    })
            })
        {
            let field = format!("rate_limits.{provider}");
            return Err(ConfigurationError::at(
                &field,
                format!("Rate limit '{provider}' matches no configured model or provider prefix"),
            )
            .with_reason(super::Reason::UnknownRateLimitTarget));
        }
        written.push((provider.clone(), rate_limit_entry(entry, provider)?));
    }
    let mut written = written.into_iter().collect::<IndexMap<_, _>>();
    let default = match written.shift_remove("default") {
        Some(None) => RateLimit {
            requests_per_interval: None,
            interval_seconds: 60.0,
            max_concurrent: None,
        },
        Some(Some(entry)) => entry.over(built_in_rate_limit()),
        None => built_in_rate_limit().clone(),
    };
    limits.insert("default".to_owned(), default.clone());
    for (provider, entry) in written {
        let limit = match entry {
            None => RateLimit {
                requests_per_interval: None,
                interval_seconds: 60.0,
                max_concurrent: None,
            },
            Some(entry) => entry.over(&default),
        };
        limits.insert(provider, limit);
    }
    Ok(limits)
}

/// Whether `name` matches `^[A-Za-z0-9_.-]+$`.
pub(super) fn text_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

#[derive(Default)]
pub(super) struct ResolvedTexts {
    pub(super) values: IndexMap<String, String>,
    /// For a file whose line endings changed, the SHA-256 of the read and of the resolved text.
    pub(super) before_line_normalization: IndexMap<String, (String, String)>,
}

/// The resolved `texts` resources (S-G-65).
pub(super) fn texts(document: &Node, config_dir: &Path) -> Result<ResolvedTexts> {
    let mut resolved = ResolvedTexts::default();
    let Some(node) = document.get("texts").filter(|n| !n.is_null()) else {
        return Ok(resolved);
    };
    let Some(entries) = node.as_map() else {
        return Err(ConfigurationError::at(
            "texts",
            "'texts' must be a mapping of name to the text or {file: path}",
        ));
    };
    for (name, entry) in entries {
        let field = format!("texts.{name}");
        if !text_name(name) {
            return Err(ConfigurationError::at(
                field,
                format!(
                    "Invalid text resource name {}: names may contain only letters, digits, \
                     '_', '.' and '-', so that references to them stay unambiguous",
                    py_repr_str(name)
                ),
            ));
        }
        let text = match &entry.value {
            Value::Str(text) => text.clone(),
            Value::Map(fields) => {
                let mut unknown: Vec<&str> = fields
                    .iter()
                    .map(|(k, _)| k.as_str())
                    .filter(|k| *k != "file")
                    .collect();
                unknown.sort_unstable();
                if !unknown.is_empty() {
                    return Err(ConfigurationError::at(
                        field,
                        format!(
                            "Text resource '{name}' has unsupported keys: {}. Use the text \
                             directly, or a mapping with only 'file'",
                            unknown.join(", ")
                        ),
                    ));
                }
                let Some(file) = get(fields, "file") else {
                    return Err(ConfigurationError::at(
                        field,
                        format!(
                            "Text resource '{name}' must be the text, or a mapping with 'file'"
                        ),
                    ));
                };
                let written = match &file.value {
                    Value::Str(text) => text.clone(),
                    _ => file.repr(),
                };
                let mut path = super::expand_user(&written);
                if !path.is_absolute() {
                    path = super::python_path(&config_dir.join(path).to_string_lossy());
                }
                if !path.is_file() {
                    return Err(ConfigurationError::at(
                        format!("{field}.file"),
                        format!("Text resource '{name}' file not found: {}", path.display()),
                    ));
                }
                let text = std::fs::read_to_string(&path).map_err(|_| {
                    ConfigurationError::at(
                        format!("{field}.file"),
                        format!("Text resource '{name}' file unreadable: {}", path.display()),
                    )
                })?;
                if text.contains('\r') {
                    let raw = sha256_hex(text.as_bytes());
                    let text = crate::foundation::files::universal_newlines(text);
                    let normalized = sha256_hex(text.as_bytes());
                    resolved
                        .before_line_normalization
                        .insert(name.clone(), (raw, normalized));
                    text
                } else {
                    text
                }
            }
            _ => {
                return Err(ConfigurationError::at(
                    field,
                    format!("Text resource '{name}' must be the text, or a mapping with 'file'"),
                ));
            }
        };
        if crate::template::pyjinja::py_strip(&text, None, true, true).is_empty() {
            return Err(ConfigurationError::at(
                field,
                format!("Text resource '{name}' is empty"),
            ));
        }
        resolved.values.insert(name.clone(), text);
    }
    Ok(resolved)
}

/// `model_cache.dynamodb`'s `columns`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynamoDbColumns {
    /// The partition key.
    pub key: String,
    /// `B` or `S`.
    pub key_type: String,
    /// A numeric sort key, or none.
    pub sort_key: Option<String>,
    /// The value column.
    pub value: String,
    /// The expiry column.
    pub expires: String,
}

/// `model_cache.dynamodb` (S-G-67).
#[derive(Clone, Debug, PartialEq)]
pub struct DynamoDbTier {
    /// `table`.
    pub table: String,
    /// `region`.
    pub region: Option<String>,
    /// `endpoint`.
    pub endpoint: Option<String>,
    /// `aws_profile`.
    pub aws_profile: Option<String>,
    /// `ttl_seconds`, default 90 days.
    pub ttl_seconds: f64,
    /// `read_timeout_seconds`.
    pub read_timeout_seconds: f64,
    /// `write_timeout_seconds`.
    pub write_timeout_seconds: f64,
    /// `connect_timeout_seconds`.
    pub connect_timeout_seconds: f64,
    /// `columns`.
    pub columns: DynamoDbColumns,
}

/// `model_cache` (S-G-67). The tiers themselves are the cache's; this is their settings.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelCacheConfig {
    /// `ttl_seconds`.
    pub ttl_seconds: f64,
    /// `max_entries`.
    pub max_entries: u64,
    /// `max_bytes`.
    pub max_bytes: u64,
    /// The tier block, when one is written.
    pub tier: Option<Tier>,
}

/// A `model_cache` tier block: the built-in `dynamodb` tier (S-G-67).
#[derive(Clone, Debug, PartialEq)]
pub enum Tier {
    /// `dynamodb`.
    DynamoDb(DynamoDbTier),
    /// A shared store whose host owns validation and execution.
    Registered {
        /// The configured tier name.
        name: String,
        /// The configuration passed to its parser.
        settings: Exact,
    },
}

impl Default for ModelCacheConfig {
    fn default() -> ModelCacheConfig {
        let shipped = super::shipped("cache");
        let count = |name| {
            shipped
                .get(name)
                .and_then(Node::as_i64)
                .and_then(|value| u64::try_from(value).ok())
                .expect("shipped cache field is a positive integer")
        };
        ModelCacheConfig {
            ttl_seconds: match &shipped
                .get("ttl_seconds")
                .expect("shipped cache lifetime")
                .value
            {
                Value::Int(value) => value.parse().expect("numeric shipped cache lifetime"),
                Value::Float(value) => *value,
                _ => unreachable!("shipped cache lifetime is numeric"),
            },
            max_entries: count("max_entries"),
            max_bytes: count("max_bytes"),
            tier: None,
        }
    }
}

impl ModelCacheConfig {
    pub(super) fn to_json(&self) -> Exact {
        Exact::from(json!({
            "ttl_seconds": self.ttl_seconds,
            "max_bytes": self.max_bytes,
        }))
    }
}

/// The local result-cache settings.
pub(super) fn model_cache(node: Option<&Node>) -> Result<ModelCacheConfig> {
    let mut cache = ModelCacheConfig::default();
    let Some(node) = node else {
        return Ok(cache);
    };
    mapping(node, "Cache", "cache", &["ttl_seconds", "max_bytes"])?;
    if let Some(value) = node.get("ttl_seconds") {
        cache.ttl_seconds = match &value.value {
            Value::Int(digits) => digits.parse::<f64>().ok(),
            Value::Float(seconds) => Some(*seconds),
            _ => None,
        }
        .filter(|&seconds| super::limits::positive_duration(seconds))
        .ok_or_else(|| {
            ConfigurationError::at(
                "cache.ttl_seconds",
                "Cache ttl_seconds must be a representable positive duration in seconds",
            )
            .with_reason(super::Reason::InvalidDuration)
        })?;
    }
    if let Some(value) = node.get("max_bytes") {
        cache.max_bytes = match &value.value {
            Value::Int(digits) => digits.parse::<u64>().ok().filter(|&count| count > 0),
            _ => None,
        }
        .ok_or_else(|| {
            ConfigurationError::at(
                "cache.max_bytes",
                "Cache max_bytes must be a positive integer within the 64-bit range",
            )
        })?;
    }
    Ok(cache)
}

/// A declared transform.
#[derive(Clone, Debug, PartialEq)]
pub enum Transform {
    /// Performed in the process by a registered adapter.
    Local {
        /// The adapter's name.
        adapter: String,
        /// Its settings.
        settings: Node,
        /// The parts it reads, or every part.
        parts: Option<Vec<String>>,
    },
    /// A bounded sequence of declared operations on each text part.
    Operations(Vec<crate::transform::operations::Operation>),
    /// Performed by a configured model.
    Model {
        /// The `models` alias.
        model: String,
        /// The parts it reads, or every part.
        parts: Option<Vec<String>>,
    },
}

impl Transform {
    /// The entry as JSON, as `QuarryConfig.to_dict()` writes it.
    pub(crate) fn to_json(&self) -> Exact {
        match self {
            Transform::Local {
                adapter,
                settings,
                parts,
            } => super::with_exact_fields(
                json!({"adapter": adapter, "parts": parts}),
                [("settings", node_json(settings))],
            ),
            Transform::Operations(operations) => json!({"operations": operations}).into(),
            Transform::Model { model, parts } => json!({"model": model, "parts": parts}).into(),
        }
    }
}

const TRANSFORM_PARTS: [&str; 3] = ["text", "image_url", "input_audio"];

/// `_frozen_setting`: a setting holds only mappings, lists, text, numbers and booleans.
fn check_setting(node: &Node, owner: &str) -> Result<()> {
    match &node.value {
        Value::Map(entries) => entries
            .iter()
            .try_for_each(|(key, item)| check_setting(item, &format!("{owner}.{key}"))),
        Value::Seq(items) => items.iter().try_for_each(|item| check_setting(item, owner)),
        Value::Float(number) if !number.is_finite() => Err(ConfigurationError::at(
            "transforms",
            format!("{owner} must hold only mappings, lists, text, numbers and booleans"),
        )),
        _ => Ok(()),
    }
}

pub(super) fn transforms(node: Option<&Node>) -> Result<IndexMap<String, Transform>> {
    let mut out = IndexMap::new();
    let Some(node) = node.filter(|n| !n.is_null()) else {
        return Ok(out);
    };
    let Some(entries) = node.as_map() else {
        return Err(ConfigurationError::at(
            "transforms",
            "'transforms' must be a mapping of name to transform settings",
        ));
    };
    if entries.len() > 64
        && entries.iter().any(|(_, entry)| {
            entry
                .as_map()
                .is_some_and(|fields| get(fields, "operations").is_some())
        })
    {
        return Err(ConfigurationError::at(
            "transforms",
            "declarative transforms require a registry of at most 64 entries",
        ));
    }
    for (name, entry) in entries {
        let path = format!("transforms.{name}");
        if !text_name(name) {
            return Err(ConfigurationError::at(
                path,
                format!(
                    "Invalid transform name {}: names may contain only letters, digits, '_', \
                     '.' and '-'",
                    py_repr_str(name)
                ),
            ));
        }
        let owner = format!("Transform '{name}'");
        let fields = mapping(
            entry,
            &owner,
            &path,
            &["adapter", "model", "settings", "parts", "operations"],
        )?;
        if let Some(node) = get(fields, "operations") {
            if name.len() > 128 {
                return Err(ConfigurationError::at(
                    &path,
                    "declarative transform names may contain at most 128 characters",
                ));
            }
            if fields.len() != 1 {
                return Err(ConfigurationError::at(
                    &path,
                    format!("{owner} operations cannot be combined with adapter or model settings"),
                ));
            }
            let operations = transform_operations(node, &path, &owner)?;
            out.insert(name.clone(), Transform::Operations(operations));
            continue;
        }
        out.insert(name.clone(), adapter_transform(fields, &owner, &path)?);
    }
    Ok(out)
}

fn adapter_transform(fields: &[(String, Node)], owner: &str, path: &str) -> Result<Transform> {
    if get(fields, "adapter").is_some() == get(fields, "model").is_some() {
        return Err(ConfigurationError::at(
            path,
            format!(
                "{owner} names either 'adapter', for a transform performed in the process, \
                 or 'model', for one a configured model performs"
            ),
        ));
    }
    let parts = get(fields, "parts")
        .map(|node| transform_parts(node, owner, path))
        .transpose()?;
    if get(fields, "model").is_some() {
        if get(fields, "settings").is_some() {
            return Err(ConfigurationError::at(
                format!("{path}.settings"),
                format!(
                    "{owner} is performed by its model, whose own settings it uses; remove \
                     'settings'"
                ),
            ));
        }
        return Ok(Transform::Model {
            model: required_string(fields, "model", owner, path)?,
            parts,
        });
    }

    let adapter = required_string(fields, "adapter", owner, path)?;
    let settings = get(fields, "settings")
        .cloned()
        .unwrap_or_else(|| Node::new(Value::Map(Vec::new())));
    if settings.as_map().is_none() {
        return Err(ConfigurationError::at(
            format!("{path}.settings"),
            format!("{owner} settings must be a mapping"),
        ));
    }
    check_setting(&settings, &format!("{owner} settings"))?;
    Ok(Transform::Local {
        adapter,
        settings,
        parts,
    })
}

fn transform_operations(
    node: &Node,
    path: &str,
    owner: &str,
) -> Result<Vec<crate::transform::operations::Operation>> {
    use crate::transform::operations::Operation;

    let path = format!("{path}.operations");
    let Value::Seq(items) = &node.value else {
        return Err(ConfigurationError::at(
            path,
            format!("{owner} requires 1 to 16 operations"),
        ));
    };
    if !(1..=16).contains(&items.len()) {
        return Err(ConfigurationError::at(
            path,
            format!("{owner} requires 1 to 16 operations"),
        ));
    }
    let mut operations = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let path = format!("{path}.{index}");
        let fields = mapping(item, owner, &path, &["op", "text", "old", "new"])?;
        let name = required_string(fields, "op", owner, &path)?;
        let literal = |key: &str| -> Result<String> {
            let value = get(fields, key).and_then(Node::as_str).ok_or_else(|| {
                ConfigurationError::at(
                    format!("{path}.{key}"),
                    "transform literal must be a string",
                )
            })?;
            if value.chars().count() > 4096 {
                return Err(ConfigurationError::at(
                    format!("{path}.{key}"),
                    "transform literal exceeds 4096 characters",
                ));
            }
            Ok(value.to_owned())
        };
        let operation = match (name.as_str(), fields.len()) {
            ("strip", 1) => Operation::Strip,
            ("casefold", 1) => Operation::Casefold,
            ("prefix", 2) => Operation::Prefix {
                text: literal("text")?,
            },
            ("suffix", 2) => Operation::Suffix {
                text: literal("text")?,
            },
            ("replace", 3) => {
                let old = literal("old")?;
                let new = literal("new")?;
                if old.is_empty() {
                    return Err(ConfigurationError::at(
                        format!("{path}.old"),
                        "replace requires a non-empty literal match",
                    ));
                }
                Operation::Replace { old, new }
            }
            _ => {
                return Err(ConfigurationError::at(
                    path,
                    format!("unsupported transform operation or fields for {name:?}"),
                ));
            }
        };
        operations.push(operation);
    }
    if serde_json::to_vec(&operations)
        .expect("literal operations are JSON")
        .len()
        > 140_000
    {
        return Err(ConfigurationError::at(
            path,
            "transform exceeds 140,000 canonical JSON bytes",
        ));
    }
    Ok(operations)
}

fn transform_parts(node: &Node, owner: &str, path: &str) -> Result<Vec<String>> {
    let parts: Option<Vec<String>> = match &node.value {
        Value::Seq(items) if !items.is_empty() => items
            .iter()
            .map(|item| {
                item.as_str()
                    .filter(|p| TRANSFORM_PARTS.contains(p))
                    .map(str::to_owned)
            })
            .collect(),
        _ => None,
    };
    match parts {
        Some(parts)
            if {
                let mut unique = parts.clone();
                unique.sort();
                unique.dedup();
                unique.len() == parts.len()
            } =>
        {
            Ok(parts)
        }
        _ => Err(ConfigurationError::at(
            format!("{path}.parts"),
            format!(
                "{owner} parts must be a non-empty list of distinct part types: {}",
                TRANSFORM_PARTS.join(", ")
            ),
        )),
    }
}

/// A declared fact of an input section (`FactType`).
#[derive(Clone, Debug, PartialEq)]
pub struct FactType {
    /// `string`, `integer`, `number`, `boolean`, `list` or `object`.
    pub ty: String,
    /// The values a scalar fact may hold.
    pub values: Option<Vec<Node>>,
    /// Whether it may be absent or null.
    pub optional: bool,
    /// A list's item type.
    pub items: Option<String>,
    /// An object's fields.
    pub fields: Option<IndexMap<String, FactType>>,
    /// Its description.
    pub description: Option<String>,
}

/// A content field of an input section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContentField {
    /// Its name.
    pub name: String,
    /// Whether an item may leave it out.
    pub optional: bool,
    /// Its description.
    pub description: Option<String>,
}

/// An `inputs` declaration (`InputDeclaration`).
#[derive(Clone, Debug, PartialEq)]
pub struct InputDeclaration {
    /// `namespace.name`.
    pub section: String,
    /// One item rather than a list.
    pub single: bool,
    /// The role its content is read as.
    pub role: String,
    /// Its content fields.
    pub content: Vec<ContentField>,
    /// Its facts.
    pub facts: IndexMap<String, FactType>,
    /// Its description.
    pub description: Option<String>,
}

fn fact_json(fact: &FactType) -> Exact {
    super::with_exact_fields(
        json!({"type": fact.ty, "optional": fact.optional, "items": fact.items, "description": fact.description}),
        [
            (
                "values",
                fact.values
                    .as_ref()
                    .map(|values| Exact::Array(values.iter().map(node_json).collect()))
                    .into(),
            ),
            (
                "fields",
                fact.fields
                    .as_ref()
                    .map(|fields| super::exact_mapping(fields, fact_json))
                    .into(),
            ),
        ],
    )
}

impl InputDeclaration {
    /// The normalized declaration, including its documentation.
    #[must_use]
    pub fn to_json(&self) -> Exact {
        super::with_exact_fields(
            json!({"section": self.section, "single": self.single, "role": self.role,
                   "content": self.content.iter().map(|c| json!({"name": c.name, "optional": c.optional, "description": c.description})).collect::<Vec<_>>(),
                   "description": self.description}),
            [("facts", super::exact_mapping(&self.facts, fact_json))],
        )
    }
}

/// An `adapters` entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterConfig {
    /// The native conversation key.
    pub key: String,
    /// The input adapter's name.
    pub adapter: String,
}

const MAX_DESCRIPTION_LENGTH: usize = 500;

/// `check_description`.
pub(super) fn check_description(node: &Node, owner: &str, field: &str) -> Result<String> {
    let Some(text) = node
        .as_str()
        .filter(|t| !crate::template::pyjinja::py_strip(t, None, true, true).is_empty())
    else {
        return Err(ConfigurationError::at(
            field,
            format!("{owner} description must be a non-empty string"),
        ));
    };
    if text.chars().count() > MAX_DESCRIPTION_LENGTH {
        return Err(ConfigurationError::at(
            field,
            format!("{owner} description exceeds {MAX_DESCRIPTION_LENGTH} characters"),
        ));
    }
    Ok(text.to_owned())
}

/// `inputs.py`'s `_mapping`: unknown keys listed sorted, unquoted.
fn input_mapping<'a>(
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
        .map(|(k, _)| k.as_str())
        .filter(|k| !allowed.contains(k))
        .collect();
    unknown.sort_unstable();
    if !unknown.is_empty() {
        return Err(ConfigurationError::at(
            format!("{path}.{}", unknown[0]),
            format!("{owner} has unknown keys: {}", unknown.join(", ")),
        ));
    }
    Ok(entries)
}

/// `_name`: lowercase letters, digits and `_`, starting with a letter, and not
/// `right_after`.
fn input_name(value: Option<&Node>, owner: &str, path: &str) -> Result<String> {
    let text = value.and_then(Node::as_str);
    let valid = text.is_some_and(|t| {
        let mut chars = t.chars();
        chars.next().is_some_and(|c| c.is_ascii_lowercase())
            && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
    });
    if !valid {
        let written = value.map_or_else(|| "None".to_owned(), Node::repr);
        return Err(ConfigurationError::at(
            path,
            format!(
                "{owner} name {written} must be lowercase letters, digits and '_', starting \
                 with a letter"
            ),
        ));
    }
    let text = text.unwrap_or_default();
    if text == "right_after" {
        return Err(ConfigurationError::at(
            path,
            format!(
                "{owner} name {} is a word the rule language reserves",
                py_repr_str(text)
            ),
        ));
    }
    Ok(text.to_owned())
}

fn optional_flag(fields: &[(String, Node)], owner: &str, path: &str) -> Result<bool> {
    match get(fields, "optional") {
        None => Ok(false),
        Some(Node {
            value: Value::Bool(flag),
            ..
        }) => Ok(*flag),
        Some(_) => Err(ConfigurationError::at(
            format!("{path}.optional"),
            format!("{owner} optional must be true or false"),
        )),
    }
}

fn description(fields: &[(String, Node)], owner: &str, path: &str) -> Result<Option<String>> {
    match get(fields, "description").filter(|n| !n.is_null()) {
        None => Ok(None),
        Some(node) => Ok(Some(check_description(
            node,
            owner,
            &format!("{path}.description"),
        )?)),
    }
}

const SCALAR_TYPES: [&str; 4] = ["string", "integer", "number", "boolean"];
const FACT_TYPES: [&str; 6] = ["string", "integer", "number", "boolean", "list", "object"];

fn matches_scalar(kind: &str, node: &Node) -> bool {
    matches!(
        (kind, &node.value),
        ("string", Value::Str(_))
            | ("boolean", Value::Bool(_))
            | ("integer", Value::Int(_))
            | ("number", Value::Int(_) | Value::Float(_))
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "validation order determines the first error"
)]
fn parse_fact(node: &Node, owner: &str, path: &str) -> Result<FactType> {
    let fields = input_mapping(
        node,
        owner,
        path,
        &[
            "type",
            "values",
            "optional",
            "items",
            "fields",
            "description",
        ],
    )?;
    let kind = get(fields, "type")
        .and_then(Node::as_str)
        .filter(|k| FACT_TYPES.contains(k))
        .ok_or_else(|| {
            ConfigurationError::at(
                format!("{path}.type"),
                format!("{owner} type must be one of {}", FACT_TYPES.join(", ")),
            )
        })?
        .to_owned();
    let optional = optional_flag(fields, owner, path)?;
    let values = match get(fields, "values").filter(|n| !n.is_null()) {
        None => None,
        Some(node) => {
            let at = format!("{path}.values");
            if !SCALAR_TYPES.contains(&kind.as_str()) {
                return Err(ConfigurationError::at(
                    at,
                    format!("{owner} values apply only to a scalar type"),
                ));
            }
            let Value::Seq(items) = &node.value else {
                return Err(ConfigurationError::at(
                    at,
                    format!("{owner} values must be a non-empty list"),
                ));
            };
            if items.is_empty() {
                return Err(ConfigurationError::at(
                    at,
                    format!("{owner} values must be a non-empty list"),
                ));
            }
            for (index, item) in items.iter().enumerate() {
                if !matches_scalar(&kind, item) {
                    return Err(ConfigurationError::at(
                        at,
                        format!("{owner} value {} is not a {kind}", item.repr()),
                    ));
                }
                if matches!(item.value, Value::Float(number) if !number.is_finite()) {
                    return Err(ConfigurationError::at(
                        at,
                        format!("{owner} value {} is not a finite number", item.repr()),
                    ));
                }
                super::finite_numbers(item, &format!("{at}.{index}"))?;
            }
            let mut written: Vec<String> = items.iter().map(Node::repr).collect();
            written.sort();
            written.dedup();
            if written.len() != items.len() {
                return Err(ConfigurationError::at(at, format!("{owner} values repeat")));
            }
            Some(items.clone())
        }
    };
    let items = get(fields, "items").filter(|n| !n.is_null());
    if (kind == "list") != items.is_some() {
        return Err(ConfigurationError::at(
            format!("{path}.items"),
            format!("{owner} 'items' names a list's item type, and only a list's"),
        ));
    }
    let items = match items {
        None => None,
        Some(node) => Some(
            node.as_str()
                .filter(|i| SCALAR_TYPES.contains(i))
                .ok_or_else(|| {
                    ConfigurationError::at(
                        format!("{path}.items"),
                        format!("{owner} items must be one of {}", SCALAR_TYPES.join(", ")),
                    )
                })?
                .to_owned(),
        ),
    };
    let nested = get(fields, "fields").filter(|n| !n.is_null());
    if (kind == "object") != nested.is_some() {
        return Err(ConfigurationError::at(
            format!("{path}.fields"),
            format!("{owner} 'fields' declares an object's fields, and only its"),
        ));
    }
    let parsed_fields = match nested {
        None => None,
        Some(node) => {
            let entries = node.as_map().filter(|e| !e.is_empty()).ok_or_else(|| {
                ConfigurationError::at(
                    format!("{path}.fields"),
                    format!("{owner} fields must be a non-empty mapping"),
                )
            })?;
            let mut out = IndexMap::new();
            for (name, item) in entries {
                let field_path = format!("{path}.fields.{name}");
                let name = input_name(
                    Some(&Node::new(Value::Str(name.clone()))),
                    &format!("{owner} field"),
                    &field_path,
                )?;
                let fact = parse_fact(item, &format!("{owner}.{name}"), &field_path)?;
                out.insert(name, fact);
            }
            Some(out)
        }
    };
    Ok(FactType {
        ty: kind,
        values,
        optional,
        items,
        fields: parsed_fields,
        description: description(fields, owner, path)?,
    })
}

/// The names besides `messages` and `tools` the conversation, the language or an `OpenAI` Chat
/// Completions request uses at the top level, which a namespace cannot take: a host that
/// forwards a request body would carry them, and a namespace of one would read what the client
/// sent as declared input (Quarry's `_RESERVED` and `_REQUEST_KEYS`).
const RESERVED_NAMESPACES: [&str; 35] = [
    "conversation",
    "true",
    "false",
    "null",
    "params",
    "timeline",
    "functions",
    "audio",
    "frequency_penalty",
    "function_call",
    "logit_bias",
    "logprobs",
    "max_completion_tokens",
    "max_tokens",
    "metadata",
    "modalities",
    "model",
    "n",
    "parallel_tool_calls",
    "prediction",
    "presence_penalty",
    "reasoning_effort",
    "response_format",
    "seed",
    "service_tier",
    "stop",
    "store",
    "stream",
    "stream_options",
    "temperature",
    "tool_choice",
    "top_logprobs",
    "top_p",
    "user",
    "web_search_options",
];

/// Whether `namespace` is a name the conversation, a chat request or the language uses: a
/// reserved name, a surface or a reserved variable name (S-A-32).
fn reserved_namespace(namespace: &str) -> bool {
    let catalog = crate::foundation::catalog::catalog();
    RESERVED_NAMESPACES.contains(&namespace)
        || catalog.surfaces().any(|surface| surface.name == namespace)
        || catalog
            .reserved_variable_names
            .iter()
            .any(|reserved| reserved == namespace)
}

#[expect(
    clippy::too_many_lines,
    reason = "validation order determines the first error"
)]
fn parse_declaration(section: &str, node: &Node) -> Result<InputDeclaration> {
    let path = format!("inputs.{section}");
    if section.matches('.').count() != 1 {
        return Err(ConfigurationError::at(
            path,
            format!(
                "Input {} must be named '<namespace>.<name>', such as 'memory.writes'",
                py_repr_str(section)
            ),
        ));
    }
    let owner = format!("Input '{section}'");
    let (namespace, name) = section.split_once('.').unwrap_or_default();
    input_name(
        Some(&Node::new(Value::Str(namespace.into()))),
        &format!("{owner} namespace"),
        &path,
    )?;
    input_name(Some(&Node::new(Value::Str(name.into()))), &owner, &path)?;
    if reserved_namespace(namespace) {
        return Err(ConfigurationError::at(
            path,
            format!(
                "Input namespace {} is a name the conversation, a chat request or the language uses",
                py_repr_str(namespace)
            ),
        ));
    }
    let fields = input_mapping(
        node,
        &owner,
        &path,
        &["single", "role", "content", "facts", "description"],
    )?;
    let single = match get(fields, "single") {
        None => false,
        Some(Node {
            value: Value::Bool(flag),
            ..
        }) => *flag,
        Some(_) => {
            return Err(ConfigurationError::at(
                format!("{path}.single"),
                format!("{owner} single must be true or false"),
            ));
        }
    };
    let mut content = Vec::new();
    match get(fields, "content").map(|n| &n.value) {
        None => {}
        Some(Value::Seq(entries)) => {
            let field_owner = format!("{owner} content field");
            for (index, entry) in entries.iter().enumerate() {
                let at = format!("{path}.content.{index}");
                if entry.as_str().is_some() {
                    content.push(ContentField {
                        name: input_name(Some(entry), &field_owner, &at)?,
                        optional: false,
                        description: None,
                    });
                } else {
                    let entry_fields = input_mapping(
                        entry,
                        &field_owner,
                        &at,
                        &["name", "optional", "description"],
                    )?;
                    content.push(ContentField {
                        name: input_name(get(entry_fields, "name"), &field_owner, &at)?,
                        optional: optional_flag(entry_fields, &field_owner, &at)?,
                        description: description(entry_fields, &field_owner, &at)?,
                    });
                }
            }
        }
        Some(_) => {
            return Err(ConfigurationError::at(
                format!("{path}.content"),
                format!("{owner} content must be a list of field names"),
            ));
        }
    }
    if get(fields, "role").is_some() && content.is_empty() {
        return Err(ConfigurationError::at(
            format!("{path}.role"),
            format!("{owner} role applies only to a section with content"),
        ));
    }
    let role = match get(fields, "role") {
        None => "user".to_owned(),
        Some(node) => node
            .as_str()
            .filter(|r| ["user", "system", "developer", "assistant"].contains(r))
            .ok_or_else(|| {
                ConfigurationError::at(
                    format!("{path}.role"),
                    format!("{owner} role must be one of user, system, developer, assistant"),
                )
            })?
            .to_owned(),
    };
    let mut facts = IndexMap::new();
    match get(fields, "facts") {
        None => {}
        Some(node) => {
            let Some(entries) = node.as_map() else {
                return Err(ConfigurationError::at(
                    format!("{path}.facts"),
                    format!("{owner} facts must be a mapping of name to type"),
                ));
            };
            for (fact_name, value) in entries {
                let at = format!("{path}.facts.{fact_name}");
                let fact_name = input_name(
                    Some(&Node::new(Value::Str(fact_name.clone()))),
                    &format!("{owner} fact"),
                    &at,
                )?;
                let fact = parse_fact(value, &format!("{owner} fact '{fact_name}'"), &at)?;
                facts.insert(fact_name, fact);
            }
        }
    }
    let mut names: Vec<&str> = content.iter().map(|c| c.name.as_str()).collect();
    names.extend(facts.keys().map(String::as_str));
    if !single {
        names.push("id");
    }
    let mut repeated: Vec<&str> = names
        .iter()
        .copied()
        .filter(|n| names.iter().filter(|m| *m == n).count() > 1)
        .collect();
    repeated.sort_unstable();
    repeated.dedup();
    if !repeated.is_empty() {
        return Err(ConfigurationError::at(
            path,
            format!(
                "{owner} names {} more than once (an item's 'id' is reserved)",
                repeated.join(", ")
            ),
        ));
    }
    if names.is_empty() || names == ["id"] {
        return Err(ConfigurationError::at(
            path,
            format!("{owner} declares no content and no facts"),
        ));
    }
    Ok(InputDeclaration {
        section: section.to_owned(),
        single,
        role,
        content,
        facts,
        description: description(fields, &owner, &path)?,
    })
}

/// One `inputs:` declaration of `section`, as `node` writes it, held to the declaration
/// grammar: how the sections an input adapter declares itself are read
/// ([`crate::input_adapters`]).
///
/// # Errors
///
/// The first fault of the declaration, as the `inputs:` section reports it.
pub fn input_declaration(section: &str, node: &Node) -> Result<InputDeclaration> {
    parse_declaration(section, node)
}

pub(super) fn inputs(node: Option<&Node>) -> Result<IndexMap<String, InputDeclaration>> {
    let mut out = IndexMap::new();
    let Some(node) = node.filter(|n| !n.is_null()) else {
        return Ok(out);
    };
    let Some(entries) = node.as_map() else {
        return Err(ConfigurationError::at(
            "inputs",
            "'inputs' must be a mapping of section name to declaration",
        ));
    };
    for (section, value) in entries {
        out.insert(section.clone(), parse_declaration(section, value)?);
    }
    Ok(out)
}

pub(super) fn adapters(node: Option<&Node>) -> Result<IndexMap<String, AdapterConfig>> {
    let mut out = IndexMap::new();
    let Some(node) = node.filter(|n| !n.is_null()) else {
        return Ok(out);
    };
    let Some(entries) = node.as_map() else {
        return Err(ConfigurationError::at(
            "adapters",
            "'adapters' must be a mapping of conversation key to adapter",
        ));
    };
    for (key, value) in entries {
        let owner = format!("Adapter key '{key}'");
        let path = format!("adapters.{key}");
        input_name(Some(&Node::new(Value::Str(key.clone()))), &owner, &path)?;
        let fields = input_mapping(value, &owner, &path, &["adapter"])?;
        let adapter = get(fields, "adapter")
            .and_then(Node::as_str)
            .filter(|a| !a.is_empty())
            .ok_or_else(|| {
                ConfigurationError::at(
                    format!("{path}.adapter"),
                    format!("{owner} needs 'adapter', the name of an input adapter"),
                )
            })?;
        out.insert(
            key.clone(),
            AdapterConfig {
                key: key.clone(),
                adapter: adapter.to_owned(),
            },
        );
    }
    Ok(out)
}
