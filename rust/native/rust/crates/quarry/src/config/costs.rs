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

//! Runtime cost coefficients in milliseconds per 100,000 operation-input tokens.

use std::collections::BTreeMap;

use indexmap::IndexMap;

use super::{ConfigurationError, ModelConfig, Node, Result, Transform, Value, mapping};
use crate::transform::{Adapter, Transform as ResolvedTransform};

pub(crate) const MAX_COST: f64 = 1e9;

/// The estimates the scanner configuration overrides.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Overrides {
    finder_pass_rate: Option<f64>,
    default_cpu_ms: Option<f64>,
    default_model_ms: Option<f64>,
    operations: BTreeMap<String, f64>,
    models: BTreeMap<String, f64>,
    pass_rates: BTreeMap<String, f64>,
}

/// One immutable table for the loaded evaluator. Model alias entries take precedence over
/// operation entries, then the model default. CPU operations use their entry or the CPU default.
#[derive(Clone, Debug)]
pub(crate) struct Costs {
    default_cpu_ms: f64,
    default_model_ms: f64,
    finder_pass_rate: f64,
    operations: BTreeMap<String, f64>,
    models: BTreeMap<String, f64>,
    pass_rates: BTreeMap<String, f64>,
}

fn registered() -> impl Iterator<Item = &'static str> {
    crate::providers::request::COSTS
        .iter()
        .chain(crate::tokens::COSTS)
        .chain(crate::pii::COSTS)
        .copied()
}

fn defaults() -> &'static Node {
    super::shipped("schedule")
        .get("costs")
        .expect("shipped cost estimates")
}

fn probability(value: &Node, key: &str) -> Result<f64> {
    number(value)
        .filter(|value| *value > 0.0 && *value < 1.0)
        .ok_or_else(|| ConfigurationError::at(key, format!("{key} must be between 0 and 1")))
}

impl Overrides {
    pub(super) fn to_json(&self) -> serde_json::Value {
        let mut fields = serde_json::json!({"operations": self.operations, "models": self.models});
        if let Some(value) = self.default_cpu_ms {
            fields["default_cpu_ms"] = serde_json::json!(value);
        }
        if let Some(value) = self.default_model_ms {
            fields["default_model_ms"] = serde_json::json!(value);
        }
        if let Some(value) = self.finder_pass_rate {
            fields["finder_pass_rate"] = serde_json::json!(value);
        }
        if !self.pass_rates.is_empty() {
            fields["pass_rates"] = serde_json::json!(self.pass_rates);
        }
        fields
    }

    #[cfg(test)]
    pub(crate) fn with_alias_costs<'a>(aliases: impl Iterator<Item = (&'a str, f64)>) -> Self {
        Self {
            models: aliases
                .map(|(alias, cost)| (alias.to_owned(), cost))
                .collect(),
            ..Self::default()
        }
    }

    pub(super) fn parse(
        node: Option<&Node>,
        models: &IndexMap<String, ModelConfig>,
        transforms: &IndexMap<String, Transform>,
    ) -> Result<Self> {
        let mut costs = Self::default();
        let Some(node) = node else {
            return Ok(costs);
        };
        let path = "schedule.costs";
        mapping(
            node,
            path,
            path,
            &[
                "operations",
                "models",
                "default_cpu_ms",
                "default_model_ms",
                "pass_rates",
                "finder_pass_rate",
            ],
        )?;
        costs.finder_pass_rate = node
            .get("finder_pass_rate")
            .map(|value| probability(value, "schedule.costs.finder_pass_rate"))
            .transpose()?;
        costs.default_cpu_ms = node
            .get("default_cpu_ms")
            .map(|value| cost(value, "schedule.costs.default_cpu_ms"))
            .transpose()?;
        costs.default_model_ms = node
            .get("default_model_ms")
            .map(|value| cost(value, "schedule.costs.default_model_ms"))
            .transpose()?;
        if let Some(operations) = node.get("operations") {
            let path = "schedule.costs.operations";
            for (name, value) in entries(operations, path)? {
                let key = format!("{path}.{name}");
                if !transforms.contains_key(name)
                    && !crate::extension::costs().is_some_and(|prices| prices.contains_key(name))
                    && !registered().any(|known| known == name)
                {
                    return Err(unknown_key(&key));
                }
                costs.operations.insert(name.clone(), cost(value, &key)?);
            }
        }
        if let Some(aliases) = node.get("models") {
            let path = "schedule.costs.models";
            for (name, fields) in entries(aliases, path)? {
                let key = format!("{path}.{name}");
                if !models.contains_key(name) {
                    return Err(unknown_key(&key));
                }
                costs.models.insert(name.clone(), cost(fields, &key)?);
            }
        }
        if let Some(rates) = node.get("pass_rates") {
            let path = "schedule.costs.pass_rates";
            for (name, value) in entries(rates, path)? {
                let key = format!("{path}.{name}");
                if !models.contains_key(name) {
                    return Err(unknown_key(&key));
                }
                let rate = probability(value, &key)?;
                costs.pass_rates.insert(name.clone(), rate);
            }
        }
        Ok(costs)
    }
}

impl Costs {
    pub(crate) fn resolve<'a>(
        overrides: &Overrides,
        aliases: impl Iterator<Item = &'a str>,
        transforms: impl Iterator<Item = &'a ResolvedTransform>,
    ) -> Self {
        let shipped = defaults()
            .get("operations")
            .expect("shipped operation estimates");
        let shipped_number = |name| {
            number(defaults().get(name).expect("shipped cost estimate"))
                .expect("numeric shipped cost estimate")
        };
        let mut operations: BTreeMap<_, _> = registered()
            .filter_map(|name| Some((name.to_owned(), number(shipped.get(name)?)?)))
            .collect();
        if let Some(prices) = crate::extension::costs() {
            operations.extend(prices.clone());
        }
        operations.extend(overrides.operations.clone());
        let inherited: Vec<_> = transforms
            .filter(|transform| !operations.contains_key(&transform.name))
            .filter_map(|transform| {
                let name = match transform.adapter().ok()? {
                    Adapter::Part(adapter) => adapter.name(),
                    Adapter::ToolResults => crate::extension::TOOL_RESULTS_ADAPTER,
                    Adapter::Plan | Adapter::Application => return None,
                };
                Some((transform.name.clone(), *operations.get(name)?))
            })
            .collect();
        operations.extend(inherited);
        let models = aliases
            .filter_map(|alias| {
                overrides
                    .models
                    .get(alias)
                    .map(|fields| (alias.to_owned(), *fields))
            })
            .collect();
        Self {
            operations,
            models,
            pass_rates: overrides.pass_rates.clone(),
            finder_pass_rate: overrides.finder_pass_rate.unwrap_or_else(|| {
                probability(
                    defaults()
                        .get("finder_pass_rate")
                        .expect("shipped finder rate"),
                    "schedule.costs.finder_pass_rate",
                )
                .expect("valid shipped finder rate")
            }),
            default_cpu_ms: overrides
                .default_cpu_ms
                .unwrap_or_else(|| shipped_number("default_cpu_ms")),
            default_model_ms: overrides
                .default_model_ms
                .unwrap_or_else(|| shipped_number("default_model_ms")),
        }
    }

    pub(crate) fn inference(&self, alias: &str, operation: &str) -> (f64, Option<f64>) {
        let model = self.models.get(alias).copied();
        let operation = operation
            .strip_prefix("compiler_form:")
            .unwrap_or(operation);
        // The window-classification transport also carries the privacy span operation.
        let operation = match operation {
            "score" => "model.score",
            "classify" | "classify_windows" | "classify_messages" => "model.classify",
            "spans" | "window_spans" => "model.spans",
            "complete" => "model.complete",
            operation => operation,
        };
        let cost = model
            .or_else(|| self.operations.get(operation).copied())
            .unwrap_or(self.default_model_ms);
        let pass_rate = self
            .pass_rates
            .get(alias)
            .copied()
            .or_else(|| (operation == "finder.native").then_some(self.finder_pass_rate));
        (cost, pass_rate)
    }

    pub(crate) fn operation(&self, name: &str) -> f64 {
        self.operations
            .get(name)
            .copied()
            .unwrap_or(self.default_cpu_ms)
    }
}

fn entries<'a>(node: &'a Node, path: &str) -> Result<&'a [(String, Node)]> {
    node.as_map()
        .ok_or_else(|| ConfigurationError::at(path, format!("{path} must be a mapping")))
}

fn unknown_key(key: &str) -> ConfigurationError {
    ConfigurationError::at(key, format!("Unknown cost key '{key}'"))
}

fn number(node: &Node) -> Option<f64> {
    match &node.value {
        Value::Int(digits) => digits.parse().ok(),
        Value::Float(value) => Some(*value),
        _ => None,
    }
}

fn invalid_cost(path: &str) -> ConfigurationError {
    ConfigurationError::at(
        path,
        format!("{path} must be a finite number from 0 to 1e9 ms"),
    )
}

pub(super) fn cost(node: &Node, path: &str) -> Result<f64> {
    number(node)
        .filter(|value| (0.0..=MAX_COST).contains(value))
        .ok_or_else(|| invalid_cost(path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "estimates are selected without arithmetic"
    )]
    fn estimates_resolve_by_operation_and_by_alias_field() {
        let configuration = crate::config::yaml::read_bytes(
            br"
config_version: 3
models:
  priced: {model: p}
  rated: {model: r}
  both: {model: b}
transforms:
  fold: {adapter: quarry_tool_results}
  renamed: {adapter: quarry_tool_results}
  quarry_tool_results: {adapter: quarry_tool_results}
schedule:
  costs:
    default_cpu_ms: 0.625
    default_model_ms: 600
    operations: {model.classify: 125, model.spans: 250, fold: 0.25, quarry_tool_results: 0.375}
    models: {priced: 50, both: 75}
    pass_rates: {rated: 0.25, both: 0.5}
",
        )
        .expect("valid YAML")
        .expect("configuration");
        let config = crate::config::Configuration::from_mapping(
            &configuration,
            std::path::Path::new("."),
            false,
        )
        .expect("valid configuration");
        let transforms: Vec<_> = config
            .transforms
            .iter()
            .map(|(name, transform)| ResolvedTransform::new(name, transform))
            .collect();
        let costs = Costs::resolve(
            &config.operation_costs,
            config.models.keys().map(String::as_str),
            transforms.iter(),
        );

        // A cost override leaves the probability unset. A probability override leaves the
        // estimate to the operation row or the model default.
        assert_eq!(costs.inference("priced", "model.classify"), (50.0, None));
        assert_eq!(
            costs.inference("rated", "model.classify"),
            (125.0, Some(0.25))
        );
        assert_eq!(costs.inference("rated", "model.other"), (600.0, Some(0.25)));
        assert_eq!(costs.inference("both", "model.classify"), (75.0, Some(0.5)));
        for (operation, expected) in [
            ("classify", 125.0),
            ("classify_windows", 125.0),
            ("classify_messages", 125.0),
            ("spans", 250.0),
            ("window_spans", 250.0),
            ("score", 4000.0),
            ("complete", 8000.0),
        ] {
            assert_eq!(costs.inference("rated", operation), (expected, Some(0.25)));
            assert_eq!(costs.inference("priced", operation), (50.0, None));
        }
        assert_eq!(costs.operation("fold"), 0.25);
        assert_eq!(costs.operation("renamed"), 0.375);
        assert_eq!(costs.operation("unpriced"), 0.625);
    }
}
