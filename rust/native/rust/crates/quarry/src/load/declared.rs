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

//! A declaration as a loaded policy holds it: what scans, reports and archives read of it,
//! without its syntax, so a policy loaded from an archive (S-F-36) holds the same, and the
//! source identities of S-F-37.

use std::collections::BTreeSet;

use super::link::{self, GroupKind, ParameterSpec};
use crate::foundation::digests::sha256_hex;
use crate::syntax::ast;

/// What a declaration declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A public rule, which runs and reports.
    Rule,
    /// A private rule, which runs inside the rules that link it.
    PrivateRule,
    /// A private value (S-F-19).
    Value,
}

/// An import group of a declaration, resolved (S-F-15).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Import {
    /// The group's name.
    pub name: String,
    /// What it imports.
    pub kind: GroupKind,
}

/// A rule's source identities (S-F-37).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hashes {
    /// The SHA-256 of the text of the module it is written in.
    pub source_sha256: String,
    /// `source_sha256`, combined with the hashes of the rules it links or calls and the
    /// values it reads.
    pub rule_sha256: String,
}

/// A declaration of a loaded policy.
#[derive(Clone, Debug)]
pub struct Declared {
    /// Its name.
    pub name: String,
    /// Its source's name.
    pub source: String,
    /// What it declares.
    pub kind: Kind,
    /// Its metadata, values decoded, in written order; a linked rule's `requires_quarry` is
    /// the intersection of S-F-5.
    pub metadata: Vec<(String, String)>,
    /// Its import groups, resolved, in written order.
    pub groups: Vec<Import>,
    /// Its parameter schema (S-F-18, S-F-25).
    pub parameters: Vec<ParameterSpec>,
    /// Its source identities: every declaration's when the policy loads from rule sources,
    /// and only the archived rule's when it loads from an archive, which records no other.
    pub hashes: Option<Hashes>,
    /// Whether it is listed: a public rule that runs and reports on its own. A public rule
    /// an archived rule calls is held to be called, and is not listed (S-F-36).
    pub listed: bool,
}

impl Declared {
    /// Whether this is a public rule, which runs and reports on its own.
    #[must_use]
    pub fn is_public_rule(&self) -> bool {
        self.kind == Kind::Rule
    }

    /// Whether this is a private rule.
    #[must_use]
    pub fn is_private_rule(&self) -> bool {
        self.kind == Kind::PrivateRule
    }

    /// Whether this is a composed owner: a public rule with a one-rule group or a pack
    /// (S-F-18).
    #[must_use]
    pub fn is_owner(&self) -> bool {
        self.is_public_rule()
            && self.groups.iter().any(|group| {
                matches!(
                    group.kind,
                    GroupKind::Rule(_) | GroupKind::Pack(_) | GroupKind::Undefined
                )
            })
    }

    /// The metadata value of `key`.
    #[must_use]
    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.metadata
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
    }

    /// The linked children of a composed owner, in member order: each group's children,
    /// groups in written order and a pack's children in its order (S-F-27).
    #[must_use]
    pub fn members(&self) -> Vec<usize> {
        if !self.is_owner() {
            return Vec::new();
        }
        self.groups
            .iter()
            .flat_map(|group| match &group.kind {
                GroupKind::Rule(index) => vec![*index],
                GroupKind::Pack(indices) => indices.clone(),
                GroupKind::Value(_) | GroupKind::Call(_) | GroupKind::Undefined => Vec::new(),
            })
            .collect()
    }

    /// The public rules it calls, in link order (S-F-25).
    #[must_use]
    pub fn called(&self) -> Vec<usize> {
        self.groups
            .iter()
            .filter_map(|group| match group.kind {
                GroupKind::Call(index) => Some(index),
                _ => None,
            })
            .collect()
    }

    /// The values it reads through its own groups.
    fn own_values(&self) -> impl Iterator<Item = usize> + '_ {
        self.groups.iter().filter_map(|group| match group.kind {
            GroupKind::Value(index) => Some(index),
            _ => None,
        })
    }
}

/// The values `declaration` reads, its values' own included.
#[must_use]
pub fn values_read(declarations: &[Declared], declaration: usize) -> BTreeSet<usize> {
    let mut read = BTreeSet::new();
    let mut stack: Vec<usize> = declarations[declaration].own_values().collect();
    while let Some(value) = stack.pop() {
        if read.insert(value) {
            stack.extend(declarations[value].own_values());
        }
    }
    read
}

/// The values a rule's hash and archive list (S-F-36, S-F-37): those it reads and, for a
/// composed owner, those its members read.
#[must_use]
pub fn linked_values(declarations: &[Declared], rule: usize) -> BTreeSet<usize> {
    let mut values = values_read(declarations, rule);
    for member in declarations[rule].members() {
        values.extend(values_read(declarations, member));
    }
    values
}

/// The declarations of a load as its policy holds them, with every declaration's source
/// identities.
pub(super) fn declared(linked: &[link::Declaration]) -> Vec<Declared> {
    let mut declared: Vec<Declared> = linked
        .iter()
        .map(|declaration| Declared {
            name: declaration.name.clone(),
            source: declaration.source.clone(),
            kind: match &declaration.syntax {
                ast::Declaration::Rule(rule) if rule.private.is_some() => Kind::PrivateRule,
                ast::Declaration::Rule(_) => Kind::Rule,
                ast::Declaration::Value(_) => Kind::Value,
            },
            metadata: declaration.metadata.clone(),
            groups: declaration
                .groups
                .iter()
                .map(|group| Import {
                    name: group.name.clone(),
                    kind: group.kind.clone(),
                })
                .collect(),
            parameters: declaration.parameters.clone(),
            hashes: None,
            listed: matches!(&declaration.syntax, ast::Declaration::Rule(rule) if rule.private.is_none()),
        })
        .collect();
    let modules: Vec<String> = linked
        .iter()
        .map(|declaration| sha256_hex(declaration.text.as_bytes()))
        .collect();
    let mut rules: Vec<Option<String>> = vec![None; declared.len()];
    for index in 0..declared.len() {
        rule_sha256(&declared, &modules, index, &mut rules);
    }
    for ((declaration, module), rule) in declared.iter_mut().zip(modules).zip(rules) {
        declaration.hashes = Some(Hashes {
            rule_sha256: rule.unwrap_or_else(|| module.clone()),
            source_sha256: module,
        });
    }
    declared
}

/// The `rule_sha256` of declaration `index` (S-F-37), as Quarry's composition sets a
/// rule's `source_sha256`: a composed owner's combines its module's hash with each member's
/// and each value it or a member reads, by name; another public rule's with the values it
/// reads; and a rule that calls others combines that hash with each called rule's, in link
/// order. A private rule and a value keep their module's hash.
fn rule_sha256(
    declared: &[Declared],
    modules: &[String],
    index: usize,
    rules: &mut Vec<Option<String>>,
) -> String {
    if let Some(done) = &rules[index] {
        return done.clone();
    }
    let declaration = &declared[index];
    let mut hash = modules[index].clone();
    if declaration.is_public_rule() {
        let mut imports: Vec<(String, String)> = declaration
            .members()
            .into_iter()
            .map(|member| (declared[member].name.clone(), modules[member].clone()))
            .collect();
        let values: BTreeSet<(String, String)> = linked_values(declared, index)
            .into_iter()
            .map(|value| (declared[value].name.clone(), modules[value].clone()))
            .collect();
        imports.extend(values);
        if !imports.is_empty() {
            hash = composed_sha256(&hash, &imports);
        }
        let called = declaration.called();
        if !called.is_empty() {
            let calls: Vec<(String, String)> = called
                .into_iter()
                .map(|callee| {
                    (
                        declared[callee].name.clone(),
                        rule_sha256(declared, modules, callee, rules),
                    )
                })
                .collect();
            hash = composed_sha256(&hash, &calls);
        }
    }
    rules[index] = Some(hash.clone());
    hash
}

/// The SHA-256 of `{"imports": [[name, sha256], ...], "rule": own}` written as Python's
/// `json.dumps(..., sort_keys=True, separators=(",", ":"))` writes it (S-F-37).
fn composed_sha256(own: &str, imports: &[(String, String)]) -> String {
    let document = serde_json::json!({
        "imports": imports
            .iter()
            .map(|(name, sha)| serde_json::json!([name, sha]))
            .collect::<Vec<_>>(),
        "rule": own,
    });
    sha256_hex(crate::load::canonical::python_json(&document).as_bytes())
}
