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

//! `limits` (S-G-61, S-G-62): `SafetyLimits` with its defaults, the match budget, and the five
//! optional input bounds, which apply only when set (C-131).

use serde_json::{Value as Json, json};

use crate::foundation::process::PerProcess;

use super::value::{Node, Value};
use super::{ConfigurationError, Result, get, mapping};

/// The keys of `limits`: `SafetyLimits`' fields, then the five input bounds S-G-62 restores.
pub const LIMIT_KEYS: [&str; 13] = [
    "rule_timeout_seconds",
    "explore_timeout_seconds",
    "max_total_bytes",
    "max_nesting_depth",
    "max_comprehension_items",
    "max_model_calls",
    "match_work",
    "enforce",
    "max_message_items",
    "max_message_bytes",
    "max_tool_call_items",
    "max_tool_argument_bytes",
    "max_timeline_items",
];

/// Optional input bounds (S-G-62, C-131).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct InputBounds {
    /// Messages in a conversation or a messages value a rule builds (S-A-21).
    pub max_messages: Option<u64>,
    /// Bytes of one message.
    pub max_message_size: Option<u64>,
    /// Tool calls in a conversation.
    pub max_tool_calls: Option<u64>,
    /// Bytes of one call's arguments.
    pub max_tool_argument_size: Option<u64>,
    /// Timeline entries.
    pub max_timeline_items: Option<u64>,
}

/// `MatchWork` (S-G-61).
#[derive(Clone, Debug, PartialEq)]
pub struct MatchWork {
    /// `base_bytes`.
    pub base_bytes: u64,
    /// `bytes_per_char`.
    pub bytes_per_char: u64,
    /// `cap_bytes`.
    pub cap_bytes: u64,
}

/// `SafetyLimits` (S-G-61).
#[derive(Clone, Debug, PartialEq)]
pub struct SafetyLimits {
    /// `rule_timeout_seconds`, seconds; None only when a host builds it so.
    pub rule_timeout: Option<f64>,
    /// `explore_timeout_seconds`, seconds.
    pub explore_timeout: f64,
    /// `max_total_bytes`, bytes.
    pub max_total_size: u64,
    /// `max_nesting_depth`, 1 to 100.
    pub max_nesting_depth: u32,
    /// `max_comprehension_items`.
    pub max_comprehension_size: u64,
    /// `max_model_calls`, default 256.
    pub max_model_calls: u64,
    /// `match_work`.
    pub match_work: Option<MatchWork>,
    /// `enforce`.
    pub enforce_limits: bool,
    /// The restored input bounds.
    pub input_bounds: InputBounds,
}

impl SafetyLimits {
    /// The defaults: one rule timeout of 60.0 s that covers local work and model calls
    /// (S-G-60, S-G-61).
    ///
    /// # Panics
    /// If the packaged configuration contains invalid scan-limit defaults.
    #[must_use]
    pub fn defaults() -> SafetyLimits {
        static DEFAULTS: PerProcess<SafetyLimits> = PerProcess::new();
        DEFAULTS
            .get(|| {
                let empty = SafetyLimits {
                    rule_timeout: None,
                    explore_timeout: 0.0,
                    max_total_size: 0,
                    max_nesting_depth: 0,
                    max_comprehension_size: 0,
                    max_model_calls: 0,
                    match_work: None,
                    enforce_limits: false,
                    input_bounds: InputBounds::default(),
                };
                let entries = mapping(super::shipped("limits"), "limits", "limits", &LIMIT_KEYS)
                    .expect("shipped limits mapping");
                empty.over(entries).expect("valid shipped limits")
            })
            .clone()
    }

    /// Loads a limits mapping with the same validation as the full configuration.
    ///
    /// # Errors
    ///
    /// The first invalid limit, with its configuration field.
    pub fn from_node(node: &Node) -> Result<Self> {
        Self::from_entries(limit_entries(node)?)
    }

    /// The limits `entries` set over the defaults, each checked as `_limit_value` checks it,
    /// then the ranges `SafetyLimits` checks.
    pub(super) fn from_entries(entries: &[(String, Node)]) -> Result<SafetyLimits> {
        Self::defaults().over(entries)
    }

    fn over(mut self, entries: &[(String, Node)]) -> Result<SafetyLimits> {
        let limits = &mut self;
        for (name, node) in entries {
            let field = format!("limits.{name}");
            let bad_int = || {
                ConfigurationError::at(
                    field.clone(),
                    format!("{name} must be a non-negative integer, got {}", node.repr()),
                )
            };
            let int = || -> Result<u64> {
                match &node.value {
                    Value::Int(digits) if !digits.starts_with('-') => {
                        digits.parse().map_err(|_| {
                            ConfigurationError::at(
                                &field,
                                format!("{field} exceeds the maximum integer"),
                            )
                            .with_reason(super::Reason::CountOverflow)
                        })
                    }
                    _ => Err(bad_int()),
                }
            };
            let number = || -> Result<f64> {
                match &node.value {
                    Value::Int(digits) => Ok(digits.parse::<f64>().unwrap_or(f64::INFINITY)),
                    Value::Float(value) => Ok(*value),
                    _ => Err(ConfigurationError::at(
                        field.clone(),
                        format!("{name} must be a number, got {}", node.repr()),
                    )),
                }
            };
            let flag = || super::flag(name, &field, node);
            match name.as_str() {
                "rule_timeout_seconds" => {
                    limits.rule_timeout = Some(
                        number()
                            .map_err(|error| error.with_reason(super::Reason::InvalidDuration))?,
                    );
                }
                "explore_timeout_seconds" => limits.explore_timeout = number()?,
                "max_total_bytes" => limits.max_total_size = int()?,
                "max_nesting_depth" => {
                    limits.max_nesting_depth = u32::try_from(int()?).map_err(|_| {
                        ConfigurationError::at(
                            &field,
                            "Maximum nesting depth must be from 1 to 100",
                        )
                        .with_reason(super::Reason::CountOverflow)
                    })?;
                }
                "max_comprehension_items" => limits.max_comprehension_size = int()?,
                "max_model_calls" => limits.max_model_calls = int()?,
                "match_work" => limits.match_work = Some(match_work(node)?),
                "enforce" => limits.enforce_limits = flag()?,
                "max_message_items" => limits.input_bounds.max_messages = Some(int()?),
                "max_message_bytes" => limits.input_bounds.max_message_size = Some(int()?),
                "max_tool_call_items" => limits.input_bounds.max_tool_calls = Some(int()?),
                "max_tool_argument_bytes" => {
                    limits.input_bounds.max_tool_argument_size = Some(int()?);
                }
                _ => limits.input_bounds.max_timeline_items = Some(int()?),
            }
        }
        limits.check()?;
        Ok(self)
    }

    /// The limits, checked as `SafetyLimits.__post_init__` checks a constructed or replaced
    /// value (S-G-69), so the wrapper's `replace` never builds limits the loader refuses.
    ///
    /// # Errors
    ///
    /// The first range check that fails.
    pub fn validated(self) -> Result<SafetyLimits> {
        self.check()?;
        Ok(self)
    }

    fn check(&self) -> Result<()> {
        Self::check_ranges(
            self.rule_timeout,
            Some(self.explore_timeout),
            u64::from(self.max_nesting_depth),
            Some(self.max_model_calls),
            Some(self.max_comprehension_size),
        )
    }

    /// `SafetyLimits.__post_init__`'s range checks, in its order. Direct scans may
    /// disable optional limits that YAML requires to have a configured value.
    pub(crate) fn check_ranges(
        rule_timeout: Option<f64>,
        explore_timeout: Option<f64>,
        max_nesting_depth: u64,
        max_model_calls: Option<u64>,
        max_comprehension_size: Option<u64>,
    ) -> Result<()> {
        for (name, value) in [
            ("rule_timeout_seconds", rule_timeout),
            ("explore_timeout_seconds", explore_timeout),
        ] {
            if let Some(value) = value
                && !positive_duration(value)
            {
                return Err(ConfigurationError::at(
                    format!("limits.{name}"),
                    format!("{name} must be a representable positive duration in seconds"),
                )
                .with_reason(super::Reason::InvalidDuration));
            }
        }
        if !(1..=100).contains(&max_nesting_depth) {
            return Err(ConfigurationError::at(
                "limits.max_nesting_depth",
                "max_nesting_depth must be an integer from 1 to 100",
            ));
        }
        for (name, value) in [
            ("max_model_calls", max_model_calls),
            ("max_comprehension_items", max_comprehension_size),
        ] {
            if value == Some(0) {
                return Err(ConfigurationError::at(
                    format!("limits.{name}"),
                    format!("{name} must be a positive integer"),
                ));
            }
        }
        Ok(())
    }

    /// The limits as JSON in `SafetyLimits`' field names, the input bounds as their own keys.
    #[must_use]
    pub fn to_json(&self) -> Json {
        json!({
            "rule_timeout_seconds": self.rule_timeout,
            "explore_timeout_seconds": self.explore_timeout,
            "max_total_bytes": self.max_total_size,
            "max_nesting_depth": self.max_nesting_depth,
            "max_comprehension_items": self.max_comprehension_size,
            "max_model_calls": self.max_model_calls,
            "match_work": self.match_work.as_ref().map(|budget| json!({
                "base_bytes": budget.base_bytes,
                "bytes_per_char": budget.bytes_per_char,
                "cap_bytes": budget.cap_bytes,
            })),
            "enforce": self.enforce_limits,
            "max_message_items": self.input_bounds.max_messages,
            "max_message_bytes": self.input_bounds.max_message_size,
            "max_tool_call_items": self.input_bounds.max_tool_calls,
            "max_tool_argument_bytes": self.input_bounds.max_tool_argument_size,
            "max_timeline_items": self.input_bounds.max_timeline_items,
        })
    }
}

fn limit_entries(node: &Node) -> Result<&[(String, Node)]> {
    if node.get("match_budget").is_some() {
        return Err(ConfigurationError::at(
            "limits.match_budget",
            "limits.match_budget was removed. Use limits.match_work with base_bytes, bytes_per_char and cap_bytes",
        ).with_reason(super::Reason::MigrationRequired));
    }
    mapping(node, "limits", "limits", &LIMIT_KEYS)
}

/// The limits block's entries, checked for unknown fields.
pub(super) fn limit_document(document: &Node) -> Result<&[(String, Node)]> {
    document.get("limits").map_or(Ok(&[]), limit_entries)
}

pub(super) fn positive_duration(seconds: f64) -> bool {
    seconds > 0.0 && representable_duration(seconds)
}

fn representable_duration(seconds: f64) -> bool {
    std::time::Duration::try_from_secs_f64(seconds)
        .is_ok_and(|duration| std::time::Instant::now().checked_add(duration).is_some())
}

/// `MatchWork`'s fields, in its constructor's order.
const BUDGET_FIELDS: [&str; 3] = ["base_bytes", "bytes_per_char", "cap_bytes"];

/// `MatchWork(**value)`: every key is bound before any value is checked, and the values are
/// checked in the constructor's field order, whatever the document's order.
fn match_work(node: &Node) -> Result<MatchWork> {
    let field = "limits.match_work";
    let entries = mapping(node, "Match budget", field, &BUDGET_FIELDS)?;
    let defaults = super::shipped("match_work");
    let mut numbers = [0; BUDGET_FIELDS.len()];
    for (key, number) in BUDGET_FIELDS.into_iter().zip(&mut numbers) {
        let value = &get(entries, key)
            .or_else(|| defaults.get(key))
            .expect("shipped budget field")
            .value;
        *number = match value {
            Value::Int(digits) => digits.parse::<u64>().ok(),
            _ => None,
        }
        .ok_or_else(|| {
            ConfigurationError::at(
                format!("{field}.{key}"),
                format!("{key} must be a non-negative integer in bytes"),
            )
        })?;
    }
    let [base_bytes, bytes_per_char, cap_bytes] = numbers;
    Ok(MatchWork {
        base_bytes,
        bytes_per_char,
        cap_bytes,
    })
}
