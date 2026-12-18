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

//! A declaration's `strings:` as IR patterns (S-D-1 to S-D-3), after [`super::well_formed`]
//! has checked their form.

use std::collections::{BTreeMap, BTreeSet};

use super::literal::{decode_text, raw_text};
use crate::foundation::ir::Pattern;
use crate::syntax::ast::{LiteralKind, Modifier, StringDef};

/// The declared strings, by name without the `$`.
#[derive(Debug, Default)]
pub struct Strings {
    by_name: BTreeMap<String, Pattern>,
    /// The names declared with an array, `["a", "b"]`, even of one pattern (S-D-25).
    arrays: BTreeSet<String>,
}

impl Strings {
    /// The strings `definitions` declare.
    #[must_use]
    pub fn new(definitions: &[StringDef]) -> Strings {
        let by_name = definitions
            .iter()
            .map(|definition| {
                let name = definition.name.text.trim_start_matches('$').to_owned();
                (name, pattern(definition))
            })
            .collect();
        let arrays = definitions
            .iter()
            .filter(|definition| matches!(definition.value.kind, LiteralKind::Array(_)))
            .map(|definition| definition.name.text.trim_start_matches('$').to_owned())
            .collect();
        Strings { by_name, arrays }
    }

    /// Whether `$name` is declared with an array.
    #[must_use]
    pub fn is_array(&self, name: &str) -> bool {
        self.arrays
            .contains(name.trim_start_matches(['$', '#', '@']))
    }

    /// The string `$name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Pattern> {
        self.by_name.get(name.trim_start_matches('$'))
    }

    /// Every string whose name starts with `prefix`, by name.
    #[must_use]
    pub fn prefixed(&self, prefix: &str) -> Vec<(&str, &Pattern)> {
        let prefix = prefix.trim_start_matches('$');
        self.by_name
            .iter()
            .filter(|(name, _)| name.starts_with(prefix))
            .map(|(name, pattern)| (name.as_str(), pattern))
            .collect()
    }

    /// The declared names, sorted.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.by_name.keys().map(|name| format!("${name}")).collect()
    }
}

fn pattern(definition: &StringDef) -> Pattern {
    let mut pattern = Pattern {
        patterns: Vec::new(),
        nocase: false,
        fullword: false,
        base64: false,
        regex: false,
        valid: None,
        before: None,
        after: None,
    };
    for modifier in &definition.modifiers {
        match modifier {
            Modifier::Flag(flag) => match flag.text.as_str() {
                "nocase" => pattern.nocase = true,
                "fullword" => pattern.fullword = true,
                "base64" => pattern.base64 = true,
                _ => pattern.regex = true,
            },
            Modifier::Valid(text) => pattern.valid = decode_text(&text.raw).ok(),
            Modifier::Before(text) => pattern.before = Some(raw_text(&text.raw).to_owned()),
            Modifier::After(text) => pattern.after = Some(raw_text(&text.raw).to_owned()),
        }
    }
    let literals = match &definition.value.kind {
        LiteralKind::Array(items) => items.iter().collect(),
        _ => vec![&definition.value],
    };
    for literal in literals {
        if let LiteralKind::String(raw) = &literal.kind {
            pattern.patterns.push(if pattern.regex {
                raw_text(raw).to_owned()
            } else {
                decode_text(raw).unwrap_or_default()
            });
        }
    }
    pattern
}

/// A pattern for one literal needle, as the deprecated literal count
/// declares it (C-59).
#[must_use]
pub fn literal_pattern(text: String) -> Pattern {
    Pattern {
        patterns: vec![text],
        nocase: false,
        fullword: false,
        base64: false,
        regex: false,
        valid: None,
        before: None,
        after: None,
    }
}
