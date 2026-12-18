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

//! Load errors and deprecation warnings (S-G-24 to S-G-26, S-F-43).

use crate::foundation::failure_type::FailureType;
use crate::foundation::quoting::python_repr;
use std::collections::BTreeSet;

use std::fmt;

use crate::foundation::catalog::RejectedSpelling;
use crate::syntax::{ErrorKind, ParseError, Position, Start};

/// The class of a load error: the Python exception a host raises for it (S-G-24).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorClass {
    /// `RuleParseError`: the text is not a well-formed rule.
    Parse,
    /// `RuleValidationError`: a rule is well formed but does not type-check or link.
    Validation,
    /// `RuleCompatibilityError`: a `requires_quarry` excludes the running version (S-F-4).
    Compatibility,
    /// A valid version's numeric component exceeds the decimal digit limit.
    VersionDigits,
    /// `ResourcePreparationError`, a `ConfigurationError` with the code `configuration`: a
    /// model, text or transform the rules name is not configured, or a model that cannot
    /// serve what the rules read of it (S-F-14, S-E-1).
    Resource,
    /// `ConfigurationError`: the configuration cannot serve the rules, such as an unknown
    /// input section.
    Configuration,
    /// A feature the engine does not support.
    Unsupported,
}

impl ErrorClass {
    /// The default registry entry for a load error of this class.
    #[must_use]
    pub const fn failure_type(self) -> FailureType {
        match self {
            Self::Parse => FailureType::Syntax,
            Self::Validation => FailureType::Compile,
            Self::Compatibility => FailureType::RuleCompatibility,
            Self::VersionDigits => FailureType::VersionDigits,
            Self::Resource | Self::Configuration => FailureType::Configuration,
            Self::Unsupported => FailureType::Unsupported,
        }
    }

    /// The Python exception class.
    #[must_use]
    pub fn python_name(self) -> &'static str {
        match self {
            Self::Resource => "ResourcePreparationError",
            other => other.failure_type().metadata().python_class,
        }
    }
}

/// One `requires_quarry` conflict (S-F-4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Issue {
    /// The rule's source.
    pub source: String,
    /// The rule.
    pub rule: String,
    /// The declaration as written.
    pub declaration: String,
    /// The running version.
    pub running_version: String,
    /// The version conflict.
    pub reason: &'static str,
}

impl fmt::Display for Issue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let declaration = python_repr(&self.declaration);
        write!(f, "{}: rule {}: ", self.source, python_repr(&self.rule))?;
        match self.reason {
            "invalid_requirement" => write!(
                f,
                "invalid requires_quarry declaration {declaration}; expected '>=VERSION' or \
                 '>=VERSION,<VERSION' with lower < upper"
            ),
            "runtime_below_minimum" => write!(
                f,
                "requires_quarry {declaration} does not admit Quarry {} (below minimum)",
                self.running_version
            ),
            _ => write!(
                f,
                "requires_quarry {declaration} does not admit Quarry {} (at or above upper \
                 bound)",
                self.running_version
            ),
        }
    }
}

/// A rule set that does not load. It holds its [`Details`] behind one box, so a `Result`
/// carrying it stays small; the details read through `Deref`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadError(Box<Details>);

/// What a [`LoadError`] reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Details {
    /// Its class.
    pub class: ErrorClass,
    /// Its kind, `details["code"]` (S-G-24): `signature_composition` for a composition error,
    /// a patterns-section code such as `string_declaration`, the reason itself for another
    /// error of the program section, `unknown_function`, and otherwise `syntax` for a
    /// `RuleParseError` and `compile` for a `RuleValidationError`. String-set count conversion
    /// and compile-budget errors carry none, as in Python. Errors of the other classes carry none.
    pub code: Option<&'static str>,
    /// The deprecated `details["error_type"]`, with the value Python gives it on the errors
    /// Python sets it on (S-G-24): `signature_composition`, `duplicate_rule_name`,
    /// `unknown_function`, `regex` for a pattern error, `compile` for another validation
    /// error, and `rule_compatibility`.
    pub deprecated_error_type: Option<&'static str>,
    /// Its reason, `details["reason"]`, such as `unused_import`.
    pub reason: Option<&'static str>,
    /// The rule or value it is about.
    pub rule: Option<String>,
    /// Whether [`Details::rule`] names a private value rather than a rule.
    pub of_value: bool,
    /// The rule's source.
    pub source: Option<String>,
    /// The first declaration's source when the name is duplicated.
    pub first_source: Option<String>,
    /// The line it is at, from 1.
    pub line: Option<u32>,
    /// The column it is at, from 1, in characters.
    pub column: Option<u32>,
    /// The configuration key at fault, such as `inputs.memory.writes`, `details["field"]`.
    pub field: Option<String>,
    /// The unresolved call's name, `details["function"]`.
    pub function: Option<String>,
    /// The fix it offers, beside the sentence its detail holds.
    pub guidance: Option<Guidance>,
    /// The syntax errors found after this one, in source order (S-G-24 `following`).
    pub following: Vec<LoadError>,
    /// What the rules require, by kind, for a [`ErrorClass::Resource`] error.
    pub requirements: Option<Requirements>,
    /// What is wrong, without the class's prefix.
    pub detail: String,
    /// The requirement conflicts of a [`ErrorClass::Compatibility`] error, all of them.
    pub issues: Vec<Issue>,
}

/// The structured fix of a load error, `details` keys a caller reads without parsing the
/// message: a documented spelling Quarry rejects, an operator keyword written as a call, or
/// the nearest names to a misspelled one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Guidance {
    /// `details["rejected_spellings"]`: the catalog's rows for the spelling, each an example.
    RejectedSpellings(Vec<Rejection>),
    /// `details["operator_keyword"]`: an operator keyword written as a function.
    OperatorKeyword(String),
    /// `details["suggestions"]`: the names spelled closest to the one written, nearest first.
    Suggestions(Vec<String>),
}

/// One documented rejected spelling, as `details["rejected_spellings"]` lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rejection {
    /// The documented rejected text.
    pub documented_form: String,
    /// What the catalog writes instead, when it names a replacement.
    pub documented_replacement: Option<String>,
}

impl Guidance {
    /// The guidance of the catalog's rows `records`.
    #[must_use]
    pub fn rejected(records: &[&RejectedSpelling]) -> Guidance {
        Guidance::RejectedSpellings(
            records
                .iter()
                .map(|record| Rejection {
                    documented_form: record.source_form.clone(),
                    documented_replacement: record.replacement.clone(),
                })
                .collect(),
        )
    }
}

/// The models, texts and transforms the loaded rules name, as a `ResourcePreparationError`
/// carries them in `requirements` (S-G-79's kinds).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Requirements {
    /// `llm_models`: every model alias the rules call.
    pub models: BTreeSet<String>,
    /// `text_resources`: every text the rules read.
    pub texts: BTreeSet<String>,
    /// `transforms`: every transform the rules apply.
    pub transforms: BTreeSet<String>,
}

impl std::ops::Deref for LoadError {
    type Target = Details;

    fn deref(&self) -> &Details {
        &self.0
    }
}

impl LoadError {
    /// An error of `class` with `detail`, with its class's default kind.
    #[must_use]
    pub fn new(class: ErrorClass, detail: impl Into<String>) -> LoadError {
        let (code, deprecated_error_type) = match class {
            ErrorClass::Parse => (Some(SYNTAX), None),
            ErrorClass::Validation => (Some(COMPILE), Some(COMPILE)),
            ErrorClass::Compatibility => (Some("rule_compatibility"), Some("rule_compatibility")),
            ErrorClass::VersionDigits => (Some("version_digits"), None),
            ErrorClass::Resource | ErrorClass::Configuration => (Some("configuration"), None),
            ErrorClass::Unsupported => (Some("unsupported"), None),
        };
        LoadError(Box::new(Details {
            class,
            code,
            deprecated_error_type,
            reason: None,
            rule: None,
            of_value: false,
            source: None,
            first_source: None,
            line: None,
            column: None,
            field: None,
            function: None,
            guidance: None,
            following: Vec::new(),
            requirements: None,
            detail: detail.into(),
            issues: Vec::new(),
        }))
    }

    /// An error of `class` about `rule`, written in `source`, at `position`: every error a
    /// rule's text is at fault for is built so, whatever its class.
    #[must_use]
    pub fn located(
        class: ErrorClass,
        rule: &str,
        source: &str,
        position: Position,
        detail: impl Into<String>,
    ) -> LoadError {
        LoadError::new(class, detail)
            .about(rule, Some(source))
            .at(position)
    }

    /// A `RuleParseError` of `rule` at `position`.
    #[must_use]
    pub fn parse(
        rule: &str,
        source: &str,
        position: Position,
        detail: impl Into<String>,
    ) -> LoadError {
        LoadError::located(ErrorClass::Parse, rule, source, position, detail)
    }

    /// A `RuleValidationError` of `rule`.
    #[must_use]
    pub fn validation(rule: &str, source: &str, detail: impl Into<String>) -> LoadError {
        LoadError::new(ErrorClass::Validation, detail).about(rule, Some(source))
    }

    /// A composition error of `rule` with its reason (S-F-15 to S-F-33).
    #[must_use]
    pub fn composition(
        rule: &str,
        source: &str,
        reason: &'static str,
        detail: impl Into<String>,
    ) -> LoadError {
        let mut error = LoadError::validation(rule, source, detail)
            .with_code("signature_composition")
            .with_reason(reason);
        error.0.deprecated_error_type = Some("signature_composition");
        error
    }

    /// A text that does not parse: each syntax error the reporter recovers from, up to ten,
    /// the first carrying the rest as [`Details::following`], each with its fix
    /// ([`crate::syntax::report`]).
    #[must_use]
    pub fn syntax(source: &str, text: &str, error: &ParseError) -> LoadError {
        if let ErrorKind::Transform(reason) = &error.kind {
            // The transform error carries the reason and source in Python.
            return LoadError::new(ErrorClass::Parse, reason.clone())
                .about("<unknown>", Some(source))
                .without_code();
        }
        let reportable = matches!(
            error.kind,
            ErrorKind::UnexpectedCharacter(_)
                | ErrorKind::UnexpectedToken { .. }
                | ErrorKind::UnexpectedEnd
        );
        if !reportable {
            return LoadError::parse("<unknown>", source, error.position, error.message(text));
        }
        let mut errors = crate::syntax::report::report(text, Start::Module, error)
            .into_iter()
            .map(|reported| {
                let mut error =
                    LoadError::parse("<unknown>", source, reported.position, reported.message);
                error.0.guidance = reported.guidance;
                error
            });
        // The reporter always reports the error it starts from.
        let mut first = errors
            .next()
            .unwrap_or_else(|| unreachable!("the reporter reports the error it starts from"));
        first.0.following = errors.collect();
        first
    }

    pub(crate) fn without_code(mut self) -> LoadError {
        self.0.code = None;
        self
    }

    /// With `details["code"]`, and the deprecated `error_type` Python gives such an error:
    /// `regex` for a validation error of the patterns section.
    #[must_use]
    pub fn with_code(mut self, code: &'static str) -> LoadError {
        self.0.code = Some(code);
        if self.class == ErrorClass::Validation {
            self.0.deprecated_error_type = Some(match code {
                code if PATTERN_CODES.contains(&code) => "regex",
                "unknown_function" => "unknown_function",
                SEMANTIC => SEMANTIC,
                _ => self.0.deprecated_error_type.unwrap_or(COMPILE),
            });
        }
        self
    }

    /// With the deprecated `details["error_type"]`, for an error Python gives one of its own.
    #[must_use]
    pub fn with_deprecated_error_type(mut self, error_type: &'static str) -> LoadError {
        self.0.deprecated_error_type = Some(error_type);
        self
    }

    /// About `rule`, written in `source`.
    #[must_use]
    pub fn about(mut self, rule: &str, source: Option<&str>) -> LoadError {
        self.0.rule = Some(rule.to_owned());
        self.0.source = source.map(str::to_owned);
        self
    }

    /// With the original source of a duplicate declaration.
    #[must_use]
    pub fn with_first_source(mut self, source: &str) -> LoadError {
        self.0.first_source = Some(source.to_owned());
        self
    }

    /// About a private value rather than a rule.
    #[must_use]
    pub fn of_value(mut self) -> LoadError {
        self.0.of_value = true;
        self
    }

    /// With `details["field"]`, the configuration key at fault.
    #[must_use]
    pub fn with_field(mut self, field: impl Into<String>) -> LoadError {
        self.0.field = Some(field.into());
        self
    }

    /// With the kind and name of an unresolved call.
    #[must_use]
    pub fn with_unknown_function(self, name: &str) -> LoadError {
        let mut error = self.with_code("unknown_function");
        error.0.function = Some(name.to_owned());
        error
    }

    /// With the structured fix `guidance`.
    #[must_use]
    pub fn with_guidance(mut self, guidance: Guidance) -> LoadError {
        self.0.guidance = Some(guidance);
        self
    }

    /// With what the rules require, for a resource error.
    #[must_use]
    pub fn with_requirements(mut self, requirements: Requirements) -> LoadError {
        self.0.requirements = Some(requirements);
        self
    }

    /// With the requirement conflicts of a compatibility error.
    #[must_use]
    pub fn with_issues(mut self, issues: Vec<Issue>) -> LoadError {
        self.0.issues = issues;
        self
    }

    /// With `details["reason"]`; an error of the program section that has no other kind
    /// carries its reason as its code (S-G-24).
    #[must_use]
    pub fn with_reason(mut self, reason: &'static str) -> LoadError {
        self.0.reason = Some(reason);
        if matches!(self.code, Some(SYNTAX | COMPILE)) {
            self.0.code = Some(reason);
        }
        self
    }

    /// At `position`'s line and column.
    #[must_use]
    pub fn at(mut self, position: Position) -> LoadError {
        self.0.line = Some(position.line);
        self.0.column = Some(position.column);
        self
    }

    /// The failure type a host reads (S-G-25): the code, and `internal` for an error without
    /// one, such as a `RuleCompatibilityError`.
    #[must_use]
    pub fn error_type(&self) -> &'static str {
        self.code
            .map_or(self.class.failure_type(), FailureType::public_code)
            .as_str()
    }

    /// `Rule 'R' (<file>, line L, column C)`, or `Value 'V' (...)`, with the parts that are
    /// known; `None` for an error about no rule.
    fn subject(&self) -> Option<String> {
        let rule = self.rule.as_deref()?;
        let mut parts: Vec<String> = Vec::new();
        parts.extend(self.source.clone());
        parts.extend(self.line.map(|line| format!("line {line}")));
        parts.extend(self.column.map(|column| format!("column {column}")));
        let kind = if self.of_value { "Value" } else { "Rule" };
        Some(if parts.is_empty() {
            format!("{kind} '{rule}'")
        } else {
            format!("{kind} '{rule}' ({})", parts.join(", "))
        })
    }
}

/// The kind of a `RuleParseError` no rule names another kind for.
const SYNTAX: &str = "syntax";
/// The kind of a `RuleValidationError` no rule names another kind for: a type error, as
/// Python's `error_type` names a rule that does not compile.
const COMPILE: &str = "compile";
/// The kind of a `RuleValidationError` Python's validator reports as a semantic error: an
/// unknown field or string, or a call with the wrong number of arguments.
const SEMANTIC: &str = "semantic";
/// The load-error codes of the patterns section (`D-patterns.md`, Load errors), whose
/// validation errors Python marks `regex`.
const PATTERN_CODES: [&str; 5] = [
    "string_declaration",
    "pattern_operand",
    "regex_syntax",
    "regex_repetition",
    "regex_size",
];

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.class == ErrorClass::Parse {
            // S-G-24's `RuleParseError` text; the detail says where, by line and column.
            let rule = self.rule.as_deref().unwrap_or("<unknown>");
            let source = self.source.as_deref().unwrap_or("<programmatic>");
            return write!(
                f,
                "Failed to parse rule '{rule}' from '{source}': {}",
                self.detail
            );
        }
        if let ErrorClass::Compatibility = self.class {
            let count = self.issues.len();
            let noun = if count == 1 { "issue" } else { "issues" };
            let running = self
                .issues
                .first()
                .map_or("", |issue| issue.running_version.as_str());
            let summary: Vec<String> = self.issues.iter().map(ToString::to_string).collect();
            return write!(
                f,
                "{count} rule compatibility {noun} for Quarry {running}: {}",
                summary.join("; ")
            );
        }
        if self.class == ErrorClass::Resource {
            return write!(
                f,
                "Cannot proceed - required resources unavailable:\n  - {}",
                self.detail
            );
        }
        // A duplicate name names both of its places in its detail.
        let Some(subject) = self
            .subject()
            .filter(|_| self.code != Some("duplicate_name"))
        else {
            return f.write_str(&self.detail);
        };
        match (self.class, self.code) {
            (ErrorClass::Validation, Some("signature_composition")) => write!(
                f,
                "{subject} has invalid signature composition: {}",
                self.detail
            ),
            (ErrorClass::Validation, Some("regex_syntax" | "regex_repetition" | "regex_size")) => {
                write!(
                    f,
                    "{subject} has invalid regex pattern(s):\n{}",
                    self.detail
                )
            }
            (ErrorClass::Validation, Some("unknown_function")) => {
                write!(f, "{subject} {}", self.detail)
            }
            (ErrorClass::Validation, _) if self.deprecated_error_type == Some(SEMANTIC) => {
                write!(f, "{subject} has semantic error(s):\n  {}", self.detail)
            }
            (ErrorClass::Validation, _) => write!(f, "{subject} does not compile: {}", self.detail),
            _ => write!(f, "{subject}: {}", self.detail),
        }
    }
}

impl std::error::Error for LoadError {}

/// One occurrence of a deprecated spelling (S-F-43).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Warning {
    /// The rule that holds it.
    pub rule: String,
    /// Its line, from 1.
    pub line: u32,
    /// The occurrence's source text.
    pub written: String,
    /// The canonical spelling, written with the rule's own operands.
    pub canonical: String,
    /// The catalog's id of the deprecated spelling.
    pub item: &'static str,
}

impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Rule '{}' line {}: {} is deprecated; write {}",
            self.rule, self.line, self.written, self.canonical
        )
    }
}
