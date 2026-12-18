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

//! Linking (S-F-2 to S-F-5, S-F-15 to S-F-27, S-F-33): names, requirements, import groups,
//! packs, private rules, values, rule calls and the composition limits.
//!
//! The checks run in the order Python's `plan_signature_compositions` runs them, so the
//! first failure is the one Python reports: every requirement first (S-F-4), then the limit
//! on composition declarations, then each rule's and value's own imports, then values, then
//! groups, private rules and calls.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::Arc;

use super::error::{ErrorClass, LoadError};
use super::version::{REQUIREMENT_KEY, Requirement, Version, check_requirement};
use crate::check::{DecodeError, MAX_EXPANSION, children, decode_text, printed, walk};
use crate::foundation::ir::AtLeast;
use crate::foundation::ir::Surface;
use crate::syntax::Span;
use crate::syntax::ast::{self, Expr, ExprKind, ImportSource, SetMember};

/// At most this many private rules, owners and values per load (S-F-33).
const MAX_COMPOSITION_RULES: usize = 256;
/// At most this many private rules linked into one owner (S-F-33).
const MAX_IMPORTS_PER_RULE: usize = 128;
/// The longest name, group name and category, in code points (S-F-2, S-F-33).
const MAX_NAME: usize = 256;

/// The declarations of a load, linked.
#[derive(Debug)]
pub struct Linked {
    /// Every declaration, in source order.
    pub declarations: Vec<Declaration>,
}

/// One declaration and what linking found for it.
#[derive(Debug)]
pub struct Declaration {
    /// Its name.
    pub name: String,
    /// Its source's name.
    pub source: String,
    /// The declaration as written.
    pub syntax: ast::Declaration,
    /// The text of the source it is written in, which spans index.
    pub text: Arc<str>,
    /// Its metadata, values decoded, in written order.
    pub metadata: Vec<(String, String)>,
    /// Its import groups, resolved, in written order.
    pub groups: Vec<Group>,
    /// Its requirement joined with those of every rule it links or calls (S-F-5).
    pub requirement: Option<Requirement>,
    /// Its parameter schema: its own slots, then its children's in member order and those
    /// of the rules it calls in import order, each name once (S-F-18, S-F-25).
    pub parameters: Vec<ParameterSpec>,
}

/// A parameter slot (S-F-6, S-F-7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParameterSpec {
    /// Its name.
    pub name: String,
    /// `boolean`, `number` or `text`.
    pub kind: String,
    /// `scan`, `policy` or `load`.
    pub binding: &'static str,
}

impl Declaration {
    /// The rule, when the declaration is one.
    #[must_use]
    pub fn rule(&self) -> Option<&ast::Rule> {
        match &self.syntax {
            ast::Declaration::Rule(rule) => Some(rule),
            ast::Declaration::Value(_) => None,
        }
    }

    /// Whether this is a public rule, which runs and reports on its own.
    #[must_use]
    pub fn is_public_rule(&self) -> bool {
        self.rule().is_some_and(|rule| rule.private.is_none())
    }

    /// Whether this is a private rule.
    #[must_use]
    pub fn is_private_rule(&self) -> bool {
        self.rule().is_some_and(|rule| rule.private.is_some())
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

    /// The group named `name`.
    #[must_use]
    pub fn group(&self, name: &str) -> Option<&Group> {
        self.groups.iter().find(|group| group.name == name)
    }

    /// Resolve an authored fold in group order and validate its threshold (S-F-20).
    pub(crate) fn resolve_fold(
        &self,
        quantifier: &ast::Quantifier,
        groups: &[&ast::Name],
    ) -> Result<(AtLeast, Vec<usize>), LoadError> {
        let members = self.fold_members(groups)?;
        let threshold = self.fold_threshold(quantifier, groups, members.len())?;
        Ok((threshold, members))
    }

    fn fold_members(&self, groups: &[&ast::Name]) -> Result<Vec<usize>, LoadError> {
        if let Some(name) = groups.iter().find(|name| {
            matches!(
                self.group(&name.text).map(|group| &group.kind),
                Some(GroupKind::Value(_))
            )
        }) {
            return Err(self.error(
                "value_as_verdict",
                format!("value group '{0}' is messages, not a verdict: read it where messages fit, as in `count({0}) > 0` or `conversation: {0}`", name.text),
            ));
        }
        let mut seen = BTreeSet::new();
        let unknown: Vec<_> = groups
            .iter()
            .map(|name| name.text.as_str())
            .filter(|name| self.group(name).is_none() && seen.insert(*name))
            .collect();
        if !unknown.is_empty() {
            return Err(self.error(
                "unknown_group",
                format!("the condition names no import group {}", unknown.join(", ")),
            ));
        }
        let mut members: Vec<usize> = Vec::new();
        for name in groups {
            let group = self.group(&name.text).expect("checked group name");
            match &group.kind {
                GroupKind::Rule(member) => {
                    if !members.contains(member) {
                        members.push(*member);
                    }
                }
                GroupKind::Pack(pack) => {
                    for member in pack {
                        if !members.contains(member) {
                            members.push(*member);
                        }
                    }
                }
                GroupKind::Value(_) => unreachable!("checked value groups"),
                GroupKind::Call(_) => {
                    return Err(self.error(
                        "call_reference",
                        "a public rule import is read as a call of messages, not in `any of (...)`",
                    ));
                }
                GroupKind::Undefined => unreachable!("linking rejects an undefined import"),
            }
        }
        Ok(members)
    }

    fn fold_threshold(
        &self,
        quantifier: &ast::Quantifier,
        groups: &[&ast::Name],
        size: usize,
    ) -> Result<AtLeast, LoadError> {
        Ok(match quantifier {
            ast::Quantifier::Any => AtLeast::Count(1),
            ast::Quantifier::All => AtLeast::All,
            ast::Quantifier::Count(number) => {
                let count: u64 = number.raw.parse().unwrap_or(0);
                if !(1..=size as u64).contains(&count) {
                    let names = groups
                        .iter()
                        .map(|name| name.text.as_str())
                        .collect::<Vec<_>>();
                    let digits = number.raw.trim_start_matches('0');
                    let written = if digits.is_empty() { "0" } else { digits };
                    return Err(self.error(
                        "group_count",
                        format!(
                            "`{written} of ({})` needs 1 to {size} of its {size} rules",
                            names.join(", ")
                        ),
                    ));
                }
                AtLeast::Count(count)
            }
        })
    }

    fn imports(&self) -> &[ast::ImportGroup] {
        match &self.syntax {
            ast::Declaration::Rule(rule) => &rule.imports,
            ast::Declaration::Value(value) => &value.imports,
        }
    }

    /// A composition error of this declaration.
    #[must_use]
    pub fn error(&self, reason: &'static str, detail: impl Into<String>) -> LoadError {
        let error = LoadError::composition(&self.name, &self.source, reason, detail);
        if self.rule().is_none() {
            error.of_value()
        } else {
            error
        }
    }

    /// The source text `span` covers.
    #[must_use]
    pub fn text_of(&self, span: Span) -> &str {
        self.text
            .get(span.start.offset..span.end.offset)
            .unwrap_or("")
    }
}

/// An import group, resolved (S-F-15).
#[derive(Clone, Debug)]
pub struct Group {
    /// The group's name.
    pub name: String,
    /// What it imports.
    pub kind: GroupKind,
    /// The import line.
    pub span: Span,
}

/// What a group imports, by declaration index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GroupKind {
    /// One private rule, read as its verdict.
    Rule(usize),
    /// Every private rule of a category, ordered by name, read by `any of`, `all of` and
    /// `N of`.
    Pack(Vec<usize>),
    /// A private value, read as its messages.
    Value(usize),
    /// A public rule, called over one messages value (S-F-25).
    Call(usize),
    /// A target no declaration names. Its rule is an owner, as Python plans it, and fails
    /// to link with `invalid_import` (S-F-15).
    Undefined,
}

/// Links `declarations`, checking requirements against `version`.
///
/// # Errors
///
/// A [`LoadError`]: a `RuleCompatibilityError` with every requirement conflict, or the
/// first composition error.
pub fn link(
    declarations: Vec<(String, Arc<str>, ast::Declaration)>,
    version: &Version,
) -> Result<Linked, LoadError> {
    let mut linked = link_structure(declarations, version)?;
    finish_link(&mut linked)?;
    Ok(linked)
}

/// Resolve declaration dependencies before any private predicate is lowered.
pub(super) fn link_structure(
    declarations: Vec<(String, Arc<str>, ast::Declaration)>,
    version: &Version,
) -> Result<Linked, LoadError> {
    for (source, _, declaration) in &declarations {
        decodable_names(source, declaration)?;
    }
    let mut linked: Vec<Declaration> = declarations
        .into_iter()
        .map(|(source, text, syntax)| {
            let (name, metadata) = match &syntax {
                ast::Declaration::Rule(rule) => (decoded(&rule.name), metadata(rule)),
                ast::Declaration::Value(value) => (decoded(&value.name), Vec::new()),
            };
            Declaration {
                name,
                source,
                syntax,
                text,
                metadata,
                groups: Vec::new(),
                requirement: None,
                parameters: Vec::new(),
            }
        })
        .collect();
    unique_names(&linked)?;
    requirements(&mut linked, version)?;
    removed_hints(&linked)?;
    let index: BTreeMap<String, usize> = linked
        .iter()
        .enumerate()
        .map(|(position, declaration)| (declaration.name.clone(), position))
        .collect();
    resolve_groups(&mut linked, &index);
    composition(&linked)?;
    Ok(Linked {
        declarations: linked,
    })
}

/// Link owner conditions before merging each owner's inherited parameters.
pub(crate) fn finish_link(linked: &mut Linked) -> Result<(), LoadError> {
    let schemas = parameters(&linked.declarations)?;
    for (declaration, schema) in linked.declarations.iter_mut().zip(schemas) {
        declaration.parameters = schema;
    }
    join_requirements(&mut linked.declarations);
    Ok(())
}

/// S-F-2, S-F-33: a declaration's name, its import targets and categories are valid
/// Unicode, so an escape that decodes to a lone surrogate fails as an invalid name; a
/// `\N{...}` escape fails as unsupported.
fn decodable_names(source: &str, declaration: &ast::Declaration) -> Result<(), LoadError> {
    let (name, imports, what) = match declaration {
        ast::Declaration::Rule(rule) => (&rule.name, &rule.imports, "rule names"),
        ast::Declaration::Value(value) => (&value.name, &value.imports, "value names"),
    };
    let names = std::iter::once((name, "invalid_name", what)).chain(imports.iter().map(|import| {
        match &import.source {
            ImportSource::Rule(target) => (target, "invalid_import_name", "import names"),
            ImportSource::Category(category) => {
                (category, "invalid_import_name", "import categories")
            }
        }
    }));
    // The declaration as its decoded name names it; a name that does not decode is named as
    // written, since its own error is what is reported.
    let declared = decode_text(&name.raw).unwrap_or_else(|_| name.raw.clone());
    for (text, reason, what) in names {
        match decode_text(&text.raw) {
            Ok(_) => {}
            Err(DecodeError::Invalid) => {
                return Err(LoadError::parse(
                    &declared,
                    source,
                    text.span.start,
                    format!("Invalid escaped string literal: {}", text.raw),
                ));
            }
            // A lone surrogate, which Quarry's composition check refuses as text that
            // UTF-8 cannot encode.
            Err(DecodeError::Surrogate | DecodeError::Malformed) => {
                return Err(LoadError::composition(
                    &declared,
                    source,
                    reason,
                    format!("{what} must be valid UTF-8 text"),
                ));
            }
        }
    }
    Ok(())
}

/// The text a name, target or category writes; [`decodable_names`] and the metadata check
/// have decoded every one before linking.
fn decoded(text: &ast::Text) -> String {
    decode_text(&text.raw).expect("names, targets, categories and metadata decode")
}

fn metadata(rule: &ast::Rule) -> Vec<(String, String)> {
    rule.metadata
        .iter()
        .map(|item| (item.key.text.clone(), decoded(&item.value)))
        .collect()
}

/// S-F-15: `start early` parses but fails validation, so an import
/// line that writes it fails to load, naming the declaration and where the hint is. It is the
/// first composition error, after the requirement checks, and the first hint in source order
/// is reported.
fn removed_hints(declarations: &[Declaration]) -> Result<(), LoadError> {
    for declaration in declarations {
        let hint = declaration
            .imports()
            .iter()
            .find_map(|import| Some((import, *import.start_early.first()?)));
        if let Some((import, hint)) = hint {
            return Err(declaration
                .error(
                    "start_early_removed",
                    format!(
                        "`start early` on the import of group '{}' was removed on 2026-12-02; \
                         delete it from the import line",
                        import.name.text
                    ),
                )
                .at(hint.start));
        }
    }
    Ok(())
}

/// S-F-2: one namespace for rules and values across every source.
fn unique_names(declarations: &[Declaration]) -> Result<(), LoadError> {
    let mut seen: BTreeMap<&str, &str> = BTreeMap::new();
    for declaration in declarations {
        if let Some(first) = seen.insert(&declaration.name, &declaration.source) {
            // The second declaration's name, where the duplicate is written.
            let name = match &declaration.syntax {
                ast::Declaration::Rule(rule) => &rule.name,
                ast::Declaration::Value(value) => &value.name,
            };
            return Err(LoadError::validation(
                &declaration.name,
                &declaration.source,
                format!(
                    "Duplicate rule name '{}' in {}; already defined in {first}",
                    declaration.name, declaration.source
                ),
            )
            .at(name.span.start)
            .with_first_source(first)
            .with_reason("duplicate_name")
            .with_deprecated_error_type("duplicate_rule_name"));
        }
    }
    Ok(())
}

/// S-F-4: every rule's requirement against the running version, all conflicts together.
fn requirements(declarations: &mut [Declaration], version: &Version) -> Result<(), LoadError> {
    let mut issues = Vec::new();
    for declaration in declarations.iter_mut() {
        match check_requirement(
            &declaration.source,
            &declaration.name,
            declaration.metadata(REQUIREMENT_KEY),
            version,
        )? {
            Ok(requirement) => declaration.requirement = requirement,
            Err(issue) => issues.push(issue),
        }
    }
    if issues.is_empty() {
        return Ok(());
    }
    Err(LoadError::new(ErrorClass::Compatibility, String::new()).with_issues(issues))
}

fn resolve_groups(declarations: &mut [Declaration], index: &BTreeMap<String, usize>) {
    let resolved: Vec<Vec<Group>> = declarations
        .iter()
        .map(|declaration| {
            declaration
                .imports()
                .iter()
                .map(|import| {
                    let kind = match &import.source {
                        ImportSource::Category(category) => {
                            let category = decoded(category);
                            let mut members: Vec<usize> = declarations
                                .iter()
                                .enumerate()
                                .filter(|(_, other)| {
                                    other.is_private_rule()
                                        && other.metadata("category") == Some(category.as_str())
                                })
                                .map(|(position, _)| position)
                                .collect();
                            members
                                .sort_by(|a, b| declarations[*a].name.cmp(&declarations[*b].name));
                            GroupKind::Pack(members)
                        }
                        ImportSource::Rule(target) => match index.get(&decoded(target)) {
                            None => GroupKind::Undefined,
                            Some(target) => match &declarations[*target].syntax {
                                ast::Declaration::Value(_) => GroupKind::Value(*target),
                                ast::Declaration::Rule(rule) if rule.private.is_none() => {
                                    GroupKind::Call(*target)
                                }
                                ast::Declaration::Rule(_) => GroupKind::Rule(*target),
                            },
                        },
                    };
                    Group {
                        name: import.name.text.clone(),
                        kind,
                        span: import.span,
                    }
                })
                .collect()
        })
        .collect();
    for (declaration, groups) in declarations.iter_mut().zip(resolved) {
        declaration.groups = groups;
    }
}

/// Valid text of 1 to 256 code points with a character that is not whitespace.
fn valid_name(text: &str) -> bool {
    !text
        .trim_matches(crate::syntax::python_whitespace)
        .is_empty()
        && text.chars().count() <= MAX_NAME
}

#[expect(
    clippy::too_many_lines,
    reason = "the composition checks in the order Python runs them"
)]
fn composition(declarations: &[Declaration]) -> Result<(), LoadError> {
    let counted = declarations
        .iter()
        .filter(|declaration| {
            declaration.rule().is_none() || declaration.is_private_rule() || declaration.is_owner()
        })
        .count();
    if counted > MAX_COMPOSITION_RULES {
        let first = declarations
            .iter()
            .find(|declaration| {
                declaration.rule().is_none()
                    || declaration.is_private_rule()
                    || declaration.is_owner()
            })
            .expect("a counted declaration");
        return Err(first.error(
            "rule_limit",
            format!("a generation may contain at most {MAX_COMPOSITION_RULES} composition rules"),
        ));
    }
    // Rules first, then values, as Python walks them.
    let order = declarations
        .iter()
        .filter(|declaration| declaration.rule().is_some())
        .chain(
            declarations
                .iter()
                .filter(|declaration| declaration.rule().is_none()),
        );
    for declaration in order {
        // C-67, S-F-2: every name is checked, a public rule's too.
        if !valid_name(&declaration.name) {
            let what = if declaration.rule().is_some() {
                "rule names"
            } else {
                "value names"
            };
            return Err(declaration.error(
                "invalid_name",
                format!("{what} must contain 1..{MAX_NAME} characters"),
            ));
        }
        imports(declaration, declarations)?;
        let Some(rule) = declaration.rule() else {
            continue;
        };
        if rule.conversation.is_some() && rule.collect.is_some() {
            return Err(declaration.error(
                "conversation_collect",
                "a rule with conversation: cannot declare collect:, which would report spans \
                 outside its conversation",
            ));
        }
        if rule.private.is_some() {
            private_rule(declaration, rule)?;
        } else if declaration.is_owner() {
            category(declaration)?;
            if !rule.parameters.is_empty() {
                return Err(declaration.error(
                    "owner_parameters",
                    "composed owners cannot declare parameters; declare them on the children \
                     that read them",
                ));
            }
            if !rule.strings.is_empty() {
                return Err(declaration.error(
                    "owner_strings",
                    "composed owners cannot declare strings; declare them on private children",
                ));
            }
        }
    }
    values(declarations)?;
    for declaration in declarations
        .iter()
        .filter(|declaration| declaration.is_owner())
    {
        owner_groups(declaration, declarations)?;
    }
    for (position, declaration) in declarations.iter().enumerate() {
        if declaration.is_private_rule()
            && !declarations.iter().any(|owner| {
                owner.is_owner()
                    && owner.groups.iter().any(|group| match &group.kind {
                        GroupKind::Rule(member) => *member == position,
                        GroupKind::Pack(members) => members.contains(&position),
                        _ => false,
                    })
            })
        {
            return Err(declaration.error(
                "unowned_private_rule",
                "private rules must be imported by a public owner",
            ));
        }
    }
    for declaration in declarations
        .iter()
        .filter(|declaration| declaration.is_public_rule())
    {
        calls(declaration)?;
    }
    call_cycles(declarations)
}

/// S-F-15 and the name checks of S-F-33, for any declaration's imports.
fn imports(declaration: &Declaration, declarations: &[Declaration]) -> Result<(), LoadError> {
    let names: Vec<&str> = declaration
        .imports()
        .iter()
        .map(|import| import.name.text.as_str())
        .collect();
    let unique: BTreeSet<&str> = names.iter().copied().collect();
    if unique.len() != names.len() {
        return Err(declaration.error("duplicate_import", "imports names a group twice"));
    }
    let taken: Vec<&str> = unique
        .iter()
        .copied()
        .filter(|name| {
            Surface::named(name).is_some() || ["params", "true", "false", "null"].contains(name)
        })
        .collect();
    if !taken.is_empty() {
        return Err(declaration.error(
            "reserved_group_name",
            format!(
                "import groups cannot take a name the condition already reads: {}",
                taken.join(", ")
            ),
        ));
    }
    let (read, called) = read_names(declaration);
    let callable: BTreeSet<&str> = declaration
        .imports()
        .iter()
        .filter(|import| match &import.source {
            ImportSource::Rule(target) => declarations
                .iter()
                .any(|other| other.name == decoded(target) && other.is_public_rule()),
            ImportSource::Category(_) => false,
        })
        .map(|import| import.name.text.as_str())
        .collect();
    // S-F-25: a private rule or a value is read by its name; a call of one is not a read.
    for import in declaration.imports() {
        let name = import.name.text.as_str();
        if read.contains(name) || !called.contains(name) || callable.contains(name) {
            continue;
        }
        let ImportSource::Rule(target) = &import.source else {
            continue;
        };
        let target = decoded(target);
        let what = match declarations.iter().find(|other| other.name == target) {
            Some(other) if other.is_private_rule() => "a private rule",
            Some(other) if other.rule().is_none() => "a value",
            _ => continue,
        };
        return Err(declaration.error(
            "call_reference",
            format!("`{name}` names {what}, which is read as `{name}`, not called"),
        ));
    }
    let unread: Vec<&str> = unique
        .iter()
        .copied()
        .filter(|name| {
            !read.contains(*name) && (!called.contains(*name) || !callable.contains(name))
        })
        .collect();
    if !unread.is_empty() {
        return Err(declaration.error(
            "unused_import",
            format!("imports groups it never reads: {}", unread.join(", ")),
        ));
    }
    for import in declaration.imports() {
        if !valid_name(&import.name.text) {
            return Err(declaration.error(
                "invalid_import_name",
                format!("import group names must contain 1..{MAX_NAME} characters"),
            ));
        }
        let (target, what) = match &import.source {
            ImportSource::Rule(target) => (decoded(target), "import names"),
            ImportSource::Category(category) => (decoded(category), "import categories"),
        };
        if !valid_name(&target) {
            return Err(declaration.error(
                "invalid_import_name",
                format!("{what} must contain 1..{MAX_NAME} characters"),
            ));
        }
    }
    Ok(())
}

/// The names `declaration` reads that no comprehension item binds, through the variables it
/// reads, with the groups `any of (...)` names; and apart from them the names it calls.
fn read_names(declaration: &Declaration) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut read = BTreeSet::new();
    let mut called = BTreeSet::new();
    let (roots, variables): (Vec<&Expr>, &[ast::Binding]) = match &declaration.syntax {
        ast::Declaration::Rule(rule) => (
            std::iter::once(&rule.condition)
                .chain(rule.collect.as_ref())
                .chain(rule.conversation.as_ref())
                .collect(),
            &rule.variables,
        ),
        ast::Declaration::Value(value) => (vec![&value.value], &[]),
    };
    let mut seen_variables = BTreeSet::new();
    let mut pending: Vec<&Expr> = roots;
    while let Some(root) = pending.pop() {
        walk(root, &mut |expr, bound| match &expr.kind {
            ExprKind::Name(name) if !bound.contains(&name.text.as_str()) => {
                if let Some(variable) = variables.iter().find(|v| v.name.text == name.text)
                    && seen_variables.insert(name.text.clone())
                {
                    pending.push(&variable.value);
                }
                read.insert(name.text.clone());
            }
            ExprKind::Call { name, .. } if !bound.contains(&name.text.as_str()) => {
                called.insert(name.text.clone());
            }
            ExprKind::StringSet { members, .. } => {
                for member in members {
                    if let SetMember::Group(name) = member {
                        read.insert(name.text.clone());
                    }
                }
            }
            _ => {}
        });
    }
    (read, called)
}

fn category(declaration: &Declaration) -> Result<(), LoadError> {
    match declaration.metadata("category") {
        Some(category) if !valid_name(category) => Err(declaration.error(
            "invalid_category",
            format!("metadata.category must contain 1..{MAX_NAME} characters"),
        )),
        _ => Ok(()),
    }
}

/// S-F-16.
fn private_rule(declaration: &Declaration, rule: &ast::Rule) -> Result<(), LoadError> {
    if declaration
        .groups
        .iter()
        .any(|group| !matches!(group.kind, GroupKind::Value(_)))
    {
        return Err(declaration.error(
            "nested_composition",
            "private rules cannot import other rules; they may import values",
        ));
    }
    if rule.collect.is_some() {
        return Err(declaration.error(
            "private_collect",
            "private rules cannot declare collect output in composition version 1",
        ));
    }
    category(declaration)?;
    let reporting: Vec<&str> = crate::extension::installed()
        .reporting_key
        .into_iter()
        .chain(["severity"])
        .filter(|key| declaration.metadata(key).is_some())
        .collect();
    if !reporting.is_empty() {
        return Err(declaration.error(
            "private_reporting_metadata",
            format!(
                "private rules cannot declare the owner's reporting metadata; move to the \
                 owner: {}",
                reporting.join(", ")
            ),
        ));
    }
    let mut condition = &rule.condition;
    while let ExprKind::Group(inner) = &condition.kind {
        condition = inner;
    }
    if matches!(
        condition.kind,
        ExprKind::Literal(ast::Literal {
            kind: ast::LiteralKind::True | ast::LiteralKind::False,
            ..
        })
    ) {
        return Err(declaration.error(
            "constant_private_rule",
            "private rules must retain at least one executable predicate",
        ));
    }
    Ok(())
}

/// S-F-19's link checks: values import only values, in no cycle, and read only surfaces;
/// every value is imported.
fn values(declarations: &[Declaration]) -> Result<(), LoadError> {
    let mut done = BTreeSet::new();
    for (position, declaration) in declarations.iter().enumerate() {
        let ast::Declaration::Value(value) = &declaration.syntax else {
            continue;
        };
        value_cycle(declarations, position, &mut Vec::new(), &mut done)?;
        for import in &value.imports {
            let is_value = matches!(&import.source, ImportSource::Rule(target)
                if declarations.iter().any(|other| other.name == decoded(target) && other.rule().is_none()));
            if !is_value {
                let target = match &import.source {
                    ImportSource::Rule(target) => decoded(target),
                    ImportSource::Category(category) => format!("category {}", decoded(category)),
                };
                return Err(declaration.error(
                    "value_import",
                    format!("import '{target}' is not a value; a value imports only values"),
                ));
            }
        }
        let groups: BTreeSet<&str> = value
            .imports
            .iter()
            .map(|import| import.name.text.as_str())
            .collect();
        let mut failure = None;
        walk(&value.value, &mut |expr, bound| {
            if failure.is_some() {
                return;
            }
            match &expr.kind {
                ExprKind::Postfix { base, .. } if matches!(&base.kind, ExprKind::Name(name) if name.text == "params" && !bound.contains(&"params")) =>
                {
                    failure = Some("a value reads messages only, not params".to_owned());
                }
                ExprKind::Name(name)
                    if !bound.contains(&name.text.as_str())
                        && Surface::named(&name.text).is_none()
                        && !groups.contains(name.text.as_str()) =>
                {
                    failure = Some(format!(
                        "reads `{}`, which is neither a conversation surface nor an import",
                        name.text
                    ));
                }
                _ => {}
            }
        });
        if let Some(detail) = failure {
            return Err(declaration.error("value_reads", detail));
        }
    }
    for (position, declaration) in declarations.iter().enumerate() {
        if declaration.rule().is_none()
            && !declarations.iter().any(|reader| {
                reader
                    .groups
                    .iter()
                    .any(|group| group.kind == GroupKind::Value(position))
            })
        {
            return Err(declaration.error(
                "unused_value",
                "private values must be imported by a rule or a value",
            ));
        }
    }
    value_sizes(declarations)
}

fn value_cycle(
    declarations: &[Declaration],
    position: usize,
    linking: &mut Vec<usize>,
    done: &mut BTreeSet<usize>,
) -> Result<(), LoadError> {
    if let Some(start) = linking.iter().position(|open| *open == position) {
        let mut cycle: Vec<&str> = linking[start..]
            .iter()
            .map(|index| declarations[*index].name.as_str())
            .collect();
        cycle.push(&declarations[position].name);
        return Err(declarations[position].error(
            "value_cycle",
            format!("values import each other: {}", cycle.join(" -> ")),
        ));
    }
    // A value whose imports were all walked is in no cycle; walking it again from another
    // reader would revisit every shared import on every path.
    if done.contains(&position) {
        return Ok(());
    }
    linking.push(position);
    for group in &declarations[position].groups {
        if let GroupKind::Value(target) = group.kind {
            value_cycle(declarations, target, linking, done)?;
        }
    }
    linking.pop();
    done.insert(position);
    Ok(())
}

/// S-F-41: every read of a private value, with each value's expression in place, holds at
/// most [`MAX_EXPANSION`] expression nodes. Each value's size is counted once, bottom-up over
/// the values it reads, which [`values`] has checked form no cycle.
fn value_sizes(declarations: &[Declaration]) -> Result<(), LoadError> {
    fn size(
        declarations: &[Declaration],
        position: usize,
        sizes: &mut BTreeMap<usize, usize>,
    ) -> usize {
        if let Some(size) = sizes.get(&position) {
            return *size;
        }
        let mut total = 0usize;
        for (read, count) in value_reads(&declarations[position]) {
            total = total.saturating_add(count.saturating_mul(size(declarations, read, sizes)));
        }
        let ast::Declaration::Value(value) = &declarations[position].syntax else {
            unreachable!("a value group names a value");
        };
        let mut own = 0usize;
        walk(&value.value, &mut |_, _| own += 1);
        // Each read's name is replaced by the value's expression.
        let reads: usize = value_reads(&declarations[position]).values().sum();
        let size = (own - reads).saturating_add(total);
        sizes.insert(position, size);
        size
    }
    let mut sizes = BTreeMap::new();
    for declaration in declarations {
        for (value, _) in value_reads(declaration) {
            let expanded = size(declarations, value, &mut sizes);
            if expanded > MAX_EXPANSION {
                return Err(declaration.error(
                    "value_size",
                    format!(
                        "value '{}' expands to {expanded} expression nodes, over the \
                         {MAX_EXPANSION}-node limit",
                        declarations[value].name
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// The values `declaration` reads by a group's name, each with how many times.
fn value_reads(declaration: &Declaration) -> BTreeMap<usize, usize> {
    let groups: BTreeMap<&str, usize> = declaration
        .groups
        .iter()
        .filter_map(|group| match group.kind {
            GroupKind::Value(value) => Some((group.name.as_str(), value)),
            _ => None,
        })
        .collect();
    let mut reads = BTreeMap::new();
    if groups.is_empty() {
        return reads;
    }
    let roots: Vec<&Expr> = match &declaration.syntax {
        ast::Declaration::Rule(rule) => std::iter::once(&rule.condition)
            .chain(rule.collect.as_ref())
            .chain(rule.conversation.as_ref())
            .chain(rule.variables.iter().map(|binding| &binding.value))
            .collect(),
        ast::Declaration::Value(value) => vec![&value.value],
    };
    for root in roots {
        walk(root, &mut |expr, bound| {
            if let ExprKind::Name(name) = &expr.kind
                && !bound.contains(&name.text.as_str())
                && let Some(value) = groups.get(name.text.as_str())
            {
                *reads.entry(*value).or_default() += 1;
            }
        });
    }
    reads
}

/// S-F-15, S-F-17 and S-F-33 for an owner's rule groups.
fn owner_groups(owner: &Declaration, declarations: &[Declaration]) -> Result<(), LoadError> {
    let mut linked: Vec<usize> = Vec::new();
    for import in owner.imports() {
        match &import.source {
            ImportSource::Rule(target) => {
                let target = decoded(target);
                match declarations.iter().position(|other| other.name == target) {
                    Some(member) if declarations[member].rule().is_none() => {}
                    Some(member) if declarations[member].is_public_rule() => {}
                    Some(member) => linked.push(member),
                    None => {
                        return Err(owner.error(
                            "invalid_import",
                            format!("import '{target}' is not defined"),
                        ));
                    }
                }
            }
            ImportSource::Category(category) => {
                let members = match owner.group(&import.name.text).map(|group| &group.kind) {
                    Some(GroupKind::Pack(members)) => members.clone(),
                    _ => Vec::new(),
                };
                if members.is_empty() {
                    return Err(owner.error(
                        "empty_category_import",
                        format!(
                            "imports category '{}' matches no private rules",
                            decoded(category)
                        ),
                    ));
                }
                linked.extend(members);
            }
        }
    }
    let mut repeated: Vec<&str> = linked
        .iter()
        .filter(|member| linked.iter().filter(|other| other == member).count() > 1)
        .map(|member| declarations[*member].name.as_str())
        .collect();
    repeated.sort_unstable();
    repeated.dedup();
    if !repeated.is_empty() {
        return Err(owner.error(
            "duplicate_member",
            format!(
                "imports a private rule in more than one group: {}",
                repeated.join(", ")
            ),
        ));
    }
    if linked.len() > MAX_IMPORTS_PER_RULE {
        return Err(owner.error(
            "import_limit",
            format!("imports exceeds the {MAX_IMPORTS_PER_RULE}-rule limit"),
        ));
    }
    Ok(())
}

/// S-F-25: a public rule's import is read only as a call of one messages value, in
/// `condition:`.
fn calls(declaration: &Declaration) -> Result<(), LoadError> {
    let rule = declaration.rule().expect("a public rule");
    let called: BTreeSet<&str> = declaration
        .groups
        .iter()
        .filter(|group| matches!(group.kind, GroupKind::Call(_)))
        .map(|group| group.name.as_str())
        .collect();
    if called.is_empty() {
        return Ok(());
    }
    let mut failure: Option<(&'static str, String)> = None;
    let mut note = |reason: &'static str, detail: String| {
        if failure.is_none() {
            failure = Some((reason, detail));
        }
    };
    for root in rule.collect.iter().chain(rule.conversation.as_ref()) {
        walk(root, &mut |expr, bound| {
            if let ExprKind::Call { name, .. } = &expr.kind
                && called.contains(name.text.as_str())
                && !bound.contains(&name.text.as_str())
            {
                note(
                    "call_placement",
                    format!(
                        "`{}(...)` reads a public rule; call it in `condition:`",
                        name.text
                    ),
                );
            }
        });
    }
    walk(&rule.condition, &mut |expr, bound| {
        match &expr.kind {
        ExprKind::Name(name) if called.contains(name.text.as_str()) && !bound.contains(&name.text.as_str()) => {
            note(
                "call_reference",
                format!(
                    "import '{0}' is a public rule, read as a call of messages, as in `{0}(messages)`",
                    name.text
                ),
            );
        }
        ExprKind::StringSet { members, .. }
            if members
                .iter()
                .any(|member| matches!(member, SetMember::Group(group) if called.contains(group.text.as_str()))) =>
        {
            note(
                "call_reference",
                "a public rule import is read as a call of messages, not in `any of (...)`".to_owned(),
            );
        }
        ExprKind::Call { name, arguments }
            if called.contains(name.text.as_str())
                && !bound.contains(&name.text.as_str())
                && (arguments.len() != 1 || !matches!(arguments[0], ast::Argument::Positional(_))) =>
        {
            note(
                "call_arguments",
                format!("`{0}(...)` takes one messages value, such as `{0}(messages)`", name.text),
            );
        }
        _ => {}
    }
    });
    match failure {
        Some((reason, detail)) => Err(declaration.error(reason, detail)),
        None => Ok(()),
    }
}

/// S-F-25: no rule calls itself, directly or through others.
fn call_cycles(declarations: &[Declaration]) -> Result<(), LoadError> {
    fn visit(
        declarations: &[Declaration],
        position: usize,
        path: &mut Vec<usize>,
        done: &mut BTreeSet<usize>,
    ) -> Result<(), LoadError> {
        if done.contains(&position) {
            return Ok(());
        }
        if let Some(start) = path.iter().position(|open| *open == position) {
            let mut cycle: Vec<&str> = path[start..]
                .iter()
                .map(|index| declarations[*index].name.as_str())
                .collect();
            cycle.push(&declarations[position].name);
            let last = declarations[*path.last().expect("a path")].error(
                "cycle",
                format!("rule calls form a cycle: {}", cycle.join(" -> ")),
            );
            return Err(last);
        }
        path.push(position);
        for group in &declarations[position].groups {
            if let GroupKind::Call(target) = group.kind {
                visit(declarations, target, path, done)?;
            }
        }
        path.pop();
        done.insert(position);
        Ok(())
    }
    let mut done = BTreeSet::new();
    for position in 0..declarations.len() {
        visit(declarations, position, &mut Vec::new(), &mut done)?;
    }
    Ok(())
}

/// The folds an owner's condition reads must be valid before its parameter schema is merged.
fn check_owner_condition(
    owner: &Declaration,
    declarations: &[Declaration],
) -> Result<(), LoadError> {
    let rule = owner.rule().expect("an owner is a rule");
    check_folds(owner, rule, &rule.condition, None, &mut Vec::new())?;
    if owner
        .groups
        .iter()
        .flat_map(|group| rule_members(&group.kind))
        .filter(|&&member| {
            declarations[member]
                .rule()
                .is_some_and(|rule| rule.conversation.is_some())
        })
        .take(2)
        .count()
        < 2
    {
        return Ok(());
    }
    let mut selected = Vec::new();
    let mut seen = BTreeSet::new();
    walk_inlined(rule, &mut |expr| {
        let names = match &expr.kind {
            ExprKind::Name(name) => vec![name],
            ExprKind::StringSet { members, .. } => fold_groups(members).unwrap_or_default(),
            _ => return,
        };
        for name in names {
            if let Some(group) = owner.group(&name.text) {
                selected.extend(
                    rule_members(&group.kind)
                        .iter()
                        .copied()
                        .filter(|member| seen.insert(*member)),
                );
            }
        }
    });
    check_child_bindings(owner, declarations, &selected)
}

fn rule_members(kind: &GroupKind) -> &[usize] {
    match kind {
        GroupKind::Rule(member) => std::slice::from_ref(member),
        GroupKind::Pack(members) => members,
        _ => &[],
    }
}

fn fold_groups(members: &[SetMember]) -> Option<Vec<&ast::Name>> {
    members
        .iter()
        .map(|member| match member {
            SetMember::Group(name) => Some(name),
            SetMember::String { .. } => None,
        })
        .collect()
}

#[derive(Clone, Copy)]
enum FoldScope<'a> {
    Comprehension,
    Where {
        quantifier: ast::Every,
        binder: &'a ast::Name,
        collection: &'a Expr,
    },
}

fn check_folds<'a>(
    owner: &Declaration,
    rule: &'a ast::Rule,
    expr: &'a Expr,
    scope: Option<FoldScope<'a>>,
    bound: &mut Vec<&'a str>,
) -> Result<(), LoadError> {
    if let ExprKind::Name(name) = &expr.kind
        && !bound.contains(&name.text.as_str())
        && let Some(variable) = rule
            .variables
            .iter()
            .find(|binding| binding.name.text == name.text)
    {
        return check_folds(owner, rule, &variable.value, scope, bound);
    }
    if let ExprKind::StringSet {
        quantifier,
        members,
    } = &expr.kind
        && let Some(groups) = fold_groups(members)
    {
        let members = owner.fold_members(&groups);
        // C-72 admits a one-rule group wherever a non-event Bool fits.
        if let Some(comprehension) = scope
            && match &members {
                Ok(members) => members.len() > 1,
                Err(error) => error.reason == Some("unknown_group"),
            }
        {
            return Err(group_placement(owner, comprehension));
        }
        owner.fold_threshold(quantifier, &groups, members?.len())?;
    }
    for (index, child) in children(expr).into_iter().enumerate() {
        let inner = match &expr.kind {
            ExprKind::Quantified {
                quantifier,
                binder,
                collection,
                ..
            } if index == 1 && !matches!(scope, Some(FoldScope::Where { .. })) => {
                Some(FoldScope::Where {
                    quantifier: *quantifier,
                    binder,
                    collection,
                })
            }
            ExprKind::Quantified { .. } | ExprKind::Filter { .. } | ExprKind::Map { .. } => {
                scope.or(Some(FoldScope::Comprehension))
            }
            _ => scope,
        };
        let binder = match &expr.kind {
            ExprKind::Quantified { binder, .. }
            | ExprKind::Filter { binder, .. }
            | ExprKind::Map { binder, .. }
                if index > 0 =>
            {
                Some(binder.text.as_str())
            }
            _ => None,
        };
        if let Some(binder) = binder {
            bound.push(binder);
        }
        check_folds(owner, rule, child, inner, bound)?;
        if binder.is_some() {
            bound.pop();
        }
    }
    Ok(())
}

fn group_placement(owner: &Declaration, scope: FoldScope<'_>) -> LoadError {
    let mut detail = "a group is a verdict: read it only under `and`, `or` and `not`, as in \
        `not any of (allow_rules) and pi_model`"
        .to_owned();
    if let FoldScope::Where {
        quantifier,
        binder,
        collection,
    } = scope
    {
        let quantifier = match quantifier {
            ast::Every::Any => "any",
            ast::Every::All => "all",
        };
        let collection = printed(collection, &owner.text);
        let head = format!("{quantifier} {} in {collection} where ...", binder.text);
        let _ = write!(
            detail,
            "; this group is inside the `where` condition of `{head}`, which runs to the end of the expression, so a group written after the comprehension belongs to it unless the comprehension is parenthesized: `({head})`"
        );
    }
    owner.error("group_placement", detail)
}

/// Python keeps each selected child's `conversation:` predicate in a separate test.
/// An assignment in one such test cannot supply a free read in another.
fn check_child_bindings(
    owner: &Declaration,
    declarations: &[Declaration],
    selected: &[usize],
) -> Result<(), LoadError> {
    let frames: Vec<_> = selected
        .iter()
        .filter_map(|&member| declarations[member].rule())
        .filter(|rule| rule.conversation.is_some())
        .collect();
    if frames.len() < 2 {
        return Ok(());
    }
    let names: Vec<_> = frames.into_iter().map(frame_names).collect();
    let assigned: BTreeSet<_> = names
        .iter()
        .flat_map(|(own, _)| own.iter().copied())
        .collect();
    for (own, reads) in names {
        if let Some(name) = reads
            .into_iter()
            .find(|name| !own.contains(name) && assigned.contains(name))
        {
            return Err(owner.error(
                "owner_binding",
                format!("`{name}` is bound by `as` in a test that a group separates from the test that reads it; with `conversation:`, write the binding and its readers beside each other under one `and` or `or`"),
            ));
        }
    }
    Ok(())
}

fn frame_names(rule: &ast::Rule) -> (BTreeSet<&str>, Vec<&str>) {
    let mut assigned = BTreeSet::new();
    let mut reads = Vec::new();
    walk_inlined(rule, &mut |expr| match &expr.kind {
        ExprKind::Bind { name, .. }
        | ExprKind::In {
            capture: Some(name),
            ..
        } => {
            assigned.insert(name.text.as_str());
        }
        ExprKind::Name(name) => reads.push(name.text.as_str()),
        _ => {}
    });
    (assigned, reads)
}

/// Visit a condition's expressions with named variables substituted in the scope of each read.
/// Identifiers bound by an enclosing comprehension are local to that test.
fn walk_inlined<'a>(rule: &'a ast::Rule, visit: &mut impl FnMut(&'a Expr)) {
    fn expand<'a>(
        rule: &'a ast::Rule,
        expr: &'a Expr,
        inherited: &[&'a str],
        visit: &mut impl FnMut(&'a Expr),
    ) {
        walk(expr, &mut |expr, bound| {
            if let ExprKind::Name(name) = &expr.kind {
                let name_text = name.text.as_str();
                if bound.contains(&name_text) || inherited.contains(&name_text) {
                    return;
                }
                if let Some(variable) = rule.variables.iter().find(|v| v.name.text == name.text) {
                    let mut scope = inherited.to_vec();
                    scope.extend_from_slice(bound);
                    expand(rule, &variable.value, &scope, visit);
                    return;
                }
            }
            visit(expr);
        });
    }
    expand(rule, &rule.condition, &[], visit);
}

/// S-F-18, S-F-25: each declaration's parameter schema. An owner's has its children's
/// parameters in member order, a caller's then those of each rule it calls, by the order of
/// its imports; two that declare one name with another type or binding conflict. Owners are
/// linked first, then calls with each called rule before its callers, as Python links them,
/// so the first conflict is the one Python reports.
fn parameters(declarations: &[Declaration]) -> Result<Vec<Vec<ParameterSpec>>, LoadError> {
    fn own(declaration: &Declaration) -> Vec<(ParameterSpec, &str)> {
        declaration.rule().map_or_else(Vec::new, |rule| {
            rule.parameters
                .iter()
                .map(|parameter| {
                    (
                        ParameterSpec {
                            name: parameter.name.text.clone(),
                            kind: parameter.kind.text.clone(),
                            binding: binding_name(parameter.binding),
                        },
                        declaration.name.as_str(),
                    )
                })
                .collect()
        })
    }
    fn merge<'d>(
        declaration: &Declaration,
        schema: &mut Vec<(ParameterSpec, &'d str)>,
        added: impl IntoIterator<Item = (ParameterSpec, &'d str)>,
    ) -> Result<(), LoadError> {
        for (parameter, by) in added {
            match schema
                .iter()
                .find(|(known, _)| known.name == parameter.name)
            {
                Some((known, first)) if known != &parameter => {
                    return Err(declaration.error(
                        "parameter_conflict",
                        format!(
                            "parameter '{}' is declared as {} {} by '{first}' and as {} {} by \
                             '{by}'; children that share a parameter declare it alike",
                            parameter.name,
                            known.kind,
                            known.binding,
                            parameter.kind,
                            parameter.binding
                        ),
                    ));
                }
                Some(_) => {}
                None => schema.push((parameter, by)),
            }
        }
        Ok(())
    }
    fn linked<'d>(
        declarations: &'d [Declaration],
        position: usize,
        owners: &mut BTreeMap<usize, Vec<(ParameterSpec, &'d str)>>,
        called: &mut BTreeMap<usize, Vec<(ParameterSpec, &'d str)>>,
    ) -> Result<Vec<(ParameterSpec, &'d str)>, LoadError> {
        if let Some(schema) = called.get(&position) {
            return Ok(schema.clone());
        }
        let declaration = &declarations[position];
        let mut schema = owners
            .get(&position)
            .cloned()
            .unwrap_or_else(|| own(declaration));
        for group in &declaration.groups {
            if let GroupKind::Call(callee) = group.kind {
                let callee_schema = linked(declarations, callee, owners, called)?;
                let name = declarations[callee].name.as_str();
                merge(
                    declaration,
                    &mut schema,
                    callee_schema
                        .into_iter()
                        .map(|(parameter, _)| (parameter, name)),
                )?;
            }
        }
        called.insert(position, schema.clone());
        Ok(schema)
    }
    let mut owners: BTreeMap<usize, Vec<(ParameterSpec, &str)>> = BTreeMap::new();
    for (position, declaration) in declarations.iter().enumerate() {
        if !declaration.is_owner() {
            continue;
        }
        check_owner_condition(declaration, declarations)?;
        let mut schema = own(declaration);
        for group in &declaration.groups {
            for member in rule_members(&group.kind) {
                merge(declaration, &mut schema, own(&declarations[*member]))?;
            }
        }
        owners.insert(position, schema);
    }
    let mut called = BTreeMap::new();
    (0..declarations.len())
        .map(|position| {
            linked(declarations, position, &mut owners, &mut called)
                .map(|schema| schema.into_iter().map(|(parameter, _)| parameter).collect())
        })
        .collect()
}

fn binding_name(binding: ast::ParameterBinding) -> &'static str {
    match binding {
        ast::ParameterBinding::Scan => "scan",
        ast::ParameterBinding::Policy(_) => "policy",
        ast::ParameterBinding::Load(_) => "load",
    }
}

/// S-F-5: each rule's requirement joined with those of every rule it links or calls.
fn join_requirements(declarations: &mut [Declaration]) {
    fn joined(
        declarations: &[Declaration],
        position: usize,
        seen: &mut BTreeSet<usize>,
    ) -> Option<Requirement> {
        if !seen.insert(position) {
            return None;
        }
        let mut requirement = declarations[position].requirement.clone();
        for group in &declarations[position].groups {
            let members: Vec<usize> = match &group.kind {
                GroupKind::Rule(member) | GroupKind::Call(member) | GroupKind::Value(member) => {
                    vec![*member]
                }
                GroupKind::Pack(members) => members.clone(),
                GroupKind::Undefined => Vec::new(),
            };
            for member in members {
                if let Some(other) = joined(declarations, member, seen) {
                    requirement = Some(match requirement {
                        Some(own) => own.intersect(&other),
                        None => other,
                    });
                }
            }
        }
        requirement
    }
    let requirements: Vec<Option<Requirement>> = (0..declarations.len())
        .map(|position| joined(declarations, position, &mut BTreeSet::new()))
        .collect();
    for (declaration, requirement) in declarations.iter_mut().zip(requirements) {
        let links = declaration.groups.iter().any(|group| {
            matches!(
                group.kind,
                GroupKind::Rule(_) | GroupKind::Pack(_) | GroupKind::Call(_)
            )
        });
        // A linked rule records the intersection as its metadata, as Python's linked rule
        // does, with each bound written as `packaging` writes a version.
        if links && let Some(requirement) = &requirement {
            let joined = requirement.normalized();
            match declaration
                .metadata
                .iter_mut()
                .find(|(key, _)| key == REQUIREMENT_KEY)
            {
                Some((_, value)) => *value = joined,
                None => declaration
                    .metadata
                    .push((REQUIREMENT_KEY.to_owned(), joined)),
            }
        }
        declaration.requirement = requirement;
    }
}
