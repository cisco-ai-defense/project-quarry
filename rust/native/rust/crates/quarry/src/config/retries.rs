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

//! Resolution and validation of the default and named retry policies.

use crate::foundation::process::PerProcess;
use std::num::NonZeroU32;
use std::time::Duration;

use indexmap::IndexMap;
use quarry_retry::{BudgetPolicy, RetryPolicy};

use super::{ConfigurationError, ModelConfig, Node, Result, Value, mapping, shipped};

const FIELDS: &[&str] = &[
    "max_attempts",
    "min_delay_seconds",
    "max_delay_seconds",
    "budget_window_seconds",
    "budget_min_per_second",
    "budget_retry_ratio",
];

/// The retry policy shipped in the configuration defaults.
///
/// # Panics
/// If the packaged configuration contains an invalid retry policy.
#[must_use]
pub fn default_retry_policy() -> RetryPolicy {
    static POLICY: PerProcess<RetryPolicy> = PerProcess::new();
    *POLICY.get(|| {
        resolve(
            shipped("retries")
                .get("default")
                .expect("shipped retry policy"),
            "retries.default",
            None,
        )
        .expect("valid shipped retry policy")
    })
}

pub(super) fn default_policies() -> IndexMap<String, RetryPolicy> {
    IndexMap::from([("default".to_owned(), default_retry_policy())])
}

pub(super) fn retries(
    node: Option<&Node>,
    models: &IndexMap<String, ModelConfig>,
) -> Result<IndexMap<String, RetryPolicy>> {
    let mut policies = default_policies();
    let Some(node) = node else {
        return Ok(policies);
    };
    let entries = node
        .as_map()
        .ok_or_else(|| ConfigurationError::at("retries", "retries must be a mapping"))?;
    let mut default = default_retry_policy();
    if let Some(written) = node.get("default") {
        default = resolve(written, "retries.default", Some(default))?;
        policies.insert("default".to_owned(), default);
    }
    for (alias, written) in entries.iter().filter(|(alias, _)| alias != "default") {
        let path = format!("retries.{alias}");
        if !models.contains_key(alias) {
            return Err(ConfigurationError::at(
                &path,
                format!("Retry policy '{alias}' names no configured model alias"),
            ));
        }
        policies.insert(alias.clone(), resolve(written, &path, Some(default))?);
    }
    Ok(policies)
}

fn resolve(node: &Node, path: &str, base: Option<RetryPolicy>) -> Result<RetryPolicy> {
    mapping(node, path, path, FIELDS)?;
    let invalid = |name, requirement| {
        let field = format!("{path}.{name}");
        ConfigurationError::at(&field, format!("{field} {requirement}"))
    };
    let integer = |name, default, min, max: u32| {
        let value = match node.get(name) {
            Some(value) => match &value.value {
                Value::Int(digits) if !digits.starts_with('-') => {
                    let value = digits.parse::<u32>().ok().filter(|value| *value <= max);
                    Some(value.ok_or_else(|| {
                        invalid(name, "exceeds the maximum supported count")
                            .with_reason(super::Reason::CountOverflow)
                    })?)
                }
                _ => None,
            },
            None => default,
        };
        value
            .filter(|value| *value >= min)
            .ok_or_else(|| invalid(name, "must be an integer within the supported range"))
    };
    let number = |name, default| match node.get(name) {
        Some(value) => match &value.value {
            Value::Int(digits) => digits.parse::<f64>().ok(),
            Value::Float(value) => Some(*value),
            _ => None,
        },
        None => default,
    };
    let duration = |name, default: Option<Duration>| {
        let value = if node.get(name).is_some() {
            number(name, None).and_then(|value| Duration::try_from_secs_f64(value).ok())
        } else {
            default
        };
        value.filter(|value| !value.is_zero()).ok_or_else(|| {
            invalid(name, "must be a positive representable duration")
                .with_reason(super::Reason::InvalidDuration)
        })
    };
    let max_attempts = integer(
        "max_attempts",
        base.map(|p| p.max_attempts.get()),
        1,
        u32::MAX,
    )?;
    let min_delay = duration("min_delay_seconds", base.map(|p| p.min_delay))?;
    let max_delay = duration("max_delay_seconds", base.map(|p| p.max_delay))?;
    if min_delay > max_delay {
        let field = if node.get("min_delay_seconds").is_some() {
            "min_delay_seconds"
        } else {
            "max_delay_seconds"
        };
        return Err(invalid(
            field,
            "must keep min_delay_seconds at or below max_delay_seconds",
        ));
    }
    let window = duration("budget_window_seconds", base.map(|p| p.budget.window()))?;
    if !(Duration::from_secs(1)..=Duration::from_secs(60)).contains(&window) {
        return Err(invalid(
            "budget_window_seconds",
            "must be between 1 and 60 seconds",
        ));
    }
    let minimum = integer(
        "budget_min_per_second",
        base.map(|p| p.budget.min_per_second()),
        0,
        i32::MAX.cast_unsigned() - 1,
    )?;
    let ratio = number("budget_retry_ratio", base.map(|p| p.budget.ratio()))
        .filter(|ratio| (0.0..=1.0).contains(ratio))
        .ok_or_else(|| invalid("budget_retry_ratio", "must be a number between 0 and 1"))?;
    Ok(RetryPolicy {
        max_attempts: NonZeroU32::new(max_attempts).expect("positive attempts"),
        min_delay,
        max_delay,
        budget: BudgetPolicy::new(window, minimum, ratio).expect("validated budget"),
    })
}

pub(super) fn policy_json(policy: &RetryPolicy) -> serde_json::Value {
    serde_json::json!({
        "max_attempts": policy.max_attempts.get(),
        "min_delay_seconds": policy.min_delay.as_secs_f64(),
        "max_delay_seconds": policy.max_delay.as_secs_f64(),
        "budget_window_seconds": policy.budget.window().as_secs_f64(),
        "budget_min_per_second": policy.budget.min_per_second(),
        "budget_retry_ratio": policy.budget.ratio(),
    })
}
