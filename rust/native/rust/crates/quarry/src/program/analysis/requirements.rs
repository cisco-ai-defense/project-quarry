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

//! What a rule text needs from the runtime, read from its syntax, so a rule that fails to
//! load still reports it (the MCP plugin's `required_capabilities`): the functions and
//! methods it calls, each model operation as `model("alias").operation(...)` writes it, the
//! aliases it names, and the configured texts `text_ref("name")` reads. Aliases and text
//! names are the decoded values of their string literals, as the engine reads them.

use std::collections::BTreeSet;

use crate::check::{decode_text, walk};
use crate::syntax::ast::{Argument, Declaration, Expr, ExprKind, LiteralKind, PostfixKind};

/// A rule text's requirements, each sorted.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Requirements {
    /// The functions and methods it calls, by name, `model` excepted.
    pub functions: BTreeSet<String>,
    /// Each `(alias, operation)` it calls a model method with.
    pub model_operations: BTreeSet<(String, String)>,
    /// The model aliases it names.
    pub models: BTreeSet<String>,
    /// The configured texts it reads.
    pub texts: BTreeSet<String>,
}

impl super::Authored {
    /// All model, function and text references, even if linking will fail.
    #[must_use]
    pub fn requirements(&self) -> Requirements {
        let mut found = Requirements::default();
        for (_, _, declaration) in &self.declarations {
            let expressions: Vec<&Expr> = match declaration {
                Declaration::Rule(rule) => rule
                    .conversation
                    .iter()
                    .chain(rule.variables.iter().map(|binding| &binding.value))
                    .chain(std::iter::once(&rule.condition))
                    .chain(rule.collect.iter())
                    .collect(),
                Declaration::Value(value) => vec![&value.value],
            };
            for expression in expressions {
                walk(expression, &mut |expr, _| found.read(expr));
            }
        }
        found
    }
}

impl Requirements {
    fn read(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Call { name, arguments } => match name.text.as_str() {
                "model" => {
                    if let Some(alias) = literal_text(arguments) {
                        self.models.insert(alias);
                    }
                }
                "text_ref" => {
                    self.functions.insert("text_ref".to_owned());
                    if let Some(text) = literal_text(arguments) {
                        self.texts.insert(text);
                    }
                }
                other => {
                    self.functions.insert(other.to_owned());
                }
            },
            ExprKind::Postfix { base, steps } => {
                let alias = match &base.kind {
                    ExprKind::Call { name, arguments } if name.text == "model" => {
                        literal_text(arguments)
                    }
                    _ => None,
                };
                for (at, step) in steps.iter().enumerate() {
                    let PostfixKind::Method { name, .. } = &step.kind else {
                        continue;
                    };
                    match (&alias, at) {
                        (Some(alias), 0) => {
                            self.model_operations
                                .insert((alias.clone(), name.text.clone()));
                        }
                        _ => {
                            self.functions.insert(name.text.clone());
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

/// The decoded value of a call's one positional string literal argument.
fn literal_text(arguments: &[Argument]) -> Option<String> {
    match arguments {
        [
            Argument::Positional(Expr {
                kind: ExprKind::Literal(literal),
                ..
            }),
        ] => match &literal.kind {
            LiteralKind::String(raw) => decode_text(raw).ok(),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `text_ref` is a catalogued function, so it is listed with the texts it reads, and a
    /// literal's escapes are decoded, as the engine reads the alias it names.
    #[test]
    fn text_ref_is_a_function_and_names_are_decoded() {
        let text = concat!(
            "rule \"r\"\ncondition:\n",
            "  model(\"jud\\u0067e\").score(text_ref(\"pol\\u0069cy\")) > 0.5\n"
        );
        let found = crate::program::Authored::parse(&[crate::load::Source {
            name: "inline:0".into(),
            text: text.into(),
        }])
        .expect("the rule parses")
        .requirements();
        assert_eq!(found.functions, BTreeSet::from(["text_ref".to_owned()]));
        assert_eq!(found.models, BTreeSet::from(["judge".to_owned()]));
        assert_eq!(found.texts, BTreeSet::from(["policy".to_owned()]));
        assert_eq!(
            found.model_operations,
            BTreeSet::from([("judge".to_owned(), "score".to_owned())])
        );
    }
}
