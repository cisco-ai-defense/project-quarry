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

//! Loading rule sources into a policy:
//! parse every source, check requirements, link the declarations, type-check and lower every
//! rule into one hash-consed IR, then check that the configuration provides what the rules
//! name.
//!
//! The phases run in that order over every source, and a load stops at the first phase that
//! fails, so an error is the one Python reports first for the same sources: a parse error of
//! any rule before a requirement conflict, a requirement before a composition error, a
//! composition error before a rule's type error, and a type error before a missing resource.

pub mod canonical;
pub mod compiled;
pub mod decision;
mod declared;
mod error;
mod identity;
mod link;
pub mod reads;
pub(crate) mod render;
mod version;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

pub use declared::{Declared, Hashes, Import, Kind, linked_values, values_read};
pub use error::{
    Details, ErrorClass, Guidance, Issue, LoadError, Rejection, Requirements, Warning,
};
pub use identity::rule_sha256;
pub(crate) use link::finish_link;
pub use link::{Declaration, Group, GroupKind, Linked, ParameterSpec};
pub use version::Requirement;
pub use version::Version;
pub(crate) use version::{REQUIREMENT_KEY, check_requirement};

use crate::check;
use crate::foundation::ir::Ir;
use crate::foundation::ir::NodeId;
use crate::syntax::{self, ast};

/// One rule source: a file or an inline text.
#[derive(Clone, Debug)]
pub struct Source {
    /// Its name in messages, such as `inline:0` or a path.
    pub name: String,
    /// Its text.
    pub text: String,
}

/// Which scans a program serves: any host's, or a request-backed host's profile
/// (`DSLScanner(skip_external=True)`), where a model operation the request cannot ground,
/// `complete()`, fails the load (`check::request_backed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Profile {
    /// Every operation the configuration serves.
    #[default]
    Any,
    /// The request-backed profile.
    RequestBacked,
}

/// What the configuration and host provide to the rules being loaded.
#[derive(Clone, Debug)]
pub struct Environment {
    /// The running package version, against which `requires_quarry` is checked (S-F-4).
    pub version: Version,
    /// The configured model aliases.
    pub models: BTreeMap<String, Model>,
    /// Checked response schemas, indexed by completion alias.
    pub completion_schemas: BTreeMap<String, serde_json::Value>,
    /// The configured texts (S-F-14).
    pub texts: BTreeMap<String, String>,
    /// The configured transforms, by name.
    pub transforms: BTreeMap<String, crate::config::Transform>,
    /// Program-owned transforms by configured transform name.
    pub part_transforms: BTreeMap<String, Arc<dyn crate::extension::ApplicationTransform>>,
    /// Configured transforms requiring a host implementation.
    pub not_built_in: BTreeMap<String, String>,
    /// The declared input sections, by `namespace.section`.
    pub inputs: BTreeMap<String, Section>,
    /// The scans the rules load for; the request-backed profile refuses a model operation
    /// the request cannot ground (`check::request_backed`).
    pub profile: Profile,
    /// Per alias, the operations its configuration names but its provider adapter cannot
    /// serve, each with the reason (S-E-1).
    pub lacking: BTreeMap<String, BTreeMap<String, String>>,
    /// The aliases that name a PII finder (`crate::pii::is_finder`).
    pub finders: BTreeMap<String, Finder>,
}

/// A configured alias that names a PII finder (`crate::pii::is_finder`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Finder {
    /// Whether a rule reads its spans one at a time, with no item limit
    /// (`crate::pii::reads_one_at_a_time`).
    pub one_at_a_time: bool,
    /// Whether a privacy signature whose first check reads it has Quarry's gate (PM-5,
    /// `crate::program::Program::privacy_signature_gates`): its host runs it
    /// (`crate::pii::runs_on_host`) and its spans have no input limit.
    pub gates: bool,
}

impl Environment {
    /// The transforms `config` provides: every configured transform, checked as Quarry's
    /// backend loads it ([`crate::transform::configured`]), and those no built-in adapter
    /// performs.
    ///
    /// # Errors
    ///
    /// The first transform entry that fails to load.
    pub fn provide(
        &mut self,
        config: &crate::config::Configuration,
    ) -> Result<(), crate::config::ConfigurationError> {
        self.completion_schemas = config
            .models
            .iter()
            .filter_map(|(alias, model)| {
                let text = model.complete.as_ref()?.response_schema.as_deref()?;
                Some(
                    serde_json::from_str(text)
                        .map(|schema| (alias.clone(), schema))
                        .map_err(|error| {
                            crate::config::ConfigurationError::at(
                                format!("models.{alias}.complete.output.response_schema"),
                                error.to_string(),
                            )
                        }),
                )
            })
            .collect::<std::result::Result<_, _>>()?;
        self.transforms = crate::transform::configured(config)?;
        self.not_built_in = self
            .transforms
            .iter()
            .filter_map(|(name, configured)| {
                crate::transform::not_built_in(configured, config)
                    .map(|through| (name.clone(), through))
            })
            .collect();
        Ok(())
    }

    /// Check the same suffix contract for source and archived policies.
    pub(crate) fn check_span_cuts(&self, ir: &Ir) -> Result<(), LoadError> {
        use crate::foundation::ir::{Op, Ty};

        for (_, node) in ir.nodes() {
            let Op::Model {
                alias,
                operation: "compiler_form:model.spans",
            } = &node.op
            else {
                continue;
            };
            let Some(&cut) = node.children.get(2) else {
                continue;
            };
            let tokens = self.models.get(alias).and_then(|m| m.tokens.as_ref());
            let input = &ir.node(node.children[0]).ty;
            let problem = if !matches!(&ir.node(cut).op, Op::Int(n) if n.parse::<usize>().is_ok_and(|n| n > 0))
            {
                "last_chars requires a positive integer literal"
            } else if matches!(input, Ty::TokenWindow)
                || matches!(input, Ty::List(items) if **items == Ty::TokenWindow)
                || tokens.is_none_or(|t| t.spans_builder.is_none())
            {
                "last_chars requires messages rendered by spans.input.builder"
            } else if self.finders.contains_key(alias)
                && tokens.is_some_and(|t| quarry_pii::pattern_finder(&t.request.model).is_some())
            {
                "a pattern finder searches each message whole"
            } else {
                continue;
            };
            return Err(LoadError::new(
                ErrorClass::Configuration,
                format!("Inference model '{alias}' cannot use spans(last_chars=N): {problem}"),
            ));
        }
        Ok(())
    }

    /// No models, texts, transforms or sections, at `version`.
    #[must_use]
    pub fn empty(version: Version) -> Environment {
        Environment {
            version,
            models: BTreeMap::new(),
            completion_schemas: BTreeMap::new(),
            texts: BTreeMap::new(),
            transforms: BTreeMap::new(),
            not_built_in: BTreeMap::new(),
            part_transforms: BTreeMap::new(),
            inputs: BTreeMap::new(),
            profile: Profile::Any,
            lacking: BTreeMap::new(),
            finders: BTreeMap::new(),
        }
    }
}

/// A configured model alias: the operations its configuration serves.
#[derive(Clone, Debug, Default)]
pub struct Model {
    /// The operations, by the catalog's short names: `score`, `classify`, `complete`,
    /// `spans`, `input_tokens`, `split`, `token_windows`, `char_windows`.
    pub operations: BTreeSet<String>,
    /// Whether `complete` declares a response schema, so its reply reads as `.json`.
    pub response_schema: bool,
    /// What makes its windows its own (the model, its tokenizer, the builder its windows are
    /// rendered by and its `windows` settings), or `None` without windows.
    pub windowing: Option<String>,
    /// Its tokens, windows and split measure, which the engine cuts and splits with; `None`
    /// for an alias whose environment was not read from a configuration.
    pub tokens: Option<Arc<crate::tokens::alias::AliasTokens>>,
}

impl Model {
    pub(crate) fn has_paid_token_counter(&self) -> bool {
        self.tokens
            .as_ref()
            .is_some_and(|tokens| tokens.counts_by_call())
    }
}

/// A declared input section.
#[derive(Clone, Debug, Default)]
pub struct Section {
    /// Whether it holds one item rather than a list.
    pub single: bool,
    /// Its facts, by name.
    pub facts: BTreeMap<String, Fact>,
    /// The fields that hold content text.
    pub content: Vec<ContentField>,
    /// The role an item is read as when a rule call reads it as one message (S-F-25).
    pub role: String,
}

/// A content field of a section item: a string the rules read as text.
#[derive(Clone, Debug, Default)]
pub struct ContentField {
    /// Its name.
    pub name: String,
    /// Whether an item may leave it out.
    pub optional: bool,
}

/// A declared fact of a section item (S-A-33).
#[derive(Clone, Debug, Default)]
pub struct Fact {
    /// Its type: `string`, `integer`, `number`, `boolean`, `list` or `object`.
    pub ty: String,
    /// Whether it may be absent or null, which reads as null.
    pub optional: bool,
    /// The values a scalar fact may hold, when the declaration lists them, each of the fact's
    /// type.
    pub values: Option<Vec<crate::services::json::Json>>,
    /// A `list` fact's item type: `string`, `integer`, `number` or `boolean`.
    pub items: Option<String>,
    /// An `object` fact's declared fields, when the declaration lists them.
    pub fields: BTreeMap<String, Fact>,
}

/// A loaded policy: every declaration linked, every rule typed and lowered into one IR.
///
/// Build a new policy to change its arena or declarations. Each policy derives read facts
/// from its own verified inputs.
///
/// ```compile_fail,E0616
/// use quarry::eval::Plan;
/// use quarry::foundation::ir::{Op, Ty};
/// use quarry::load::Policy;
///
/// fn edit_after_preparing(mut policy: Policy) {
///     let _first = Plan::new(&policy);
///     policy.ir.intern(Op::Bool(true), Vec::new(), Ty::Bool);
///     let _second = Plan::new(&policy);
/// }
/// ```
///
/// The public arena accessor also gives only a shared reference.
///
/// ```compile_fail,E0596
/// use quarry::foundation::ir::{Op, Ty};
/// use quarry::load::Policy;
///
/// fn edit_arena(policy: &mut Policy) {
///     policy.ir().intern(Op::Bool(true), Vec::new(), Ty::Bool);
/// }
/// ```
#[derive(Debug)]
pub struct Policy {
    pub(crate) profile: Profile,
    read_facts: OnceLock<reads::ReadFacts>,
    ir: Ir,
    declarations: Vec<Declared>,
    lowered: Vec<check::Lowered>,
    warnings: Vec<Warning>,
    texts: BTreeMap<String, String>,
    bank: crate::pattern::Bank,
    transforms: BTreeMap<String, Arc<crate::transform::Transform>>,
    tokens: BTreeMap<String, Arc<crate::tokens::alias::AliasTokens>>,
    finders: BTreeMap<String, Finder>,
}

impl Policy {
    /// The arena every rule's nodes live in.
    #[must_use]
    pub fn ir(&self) -> &Ir {
        &self.ir
    }

    /// The declarations, in source order.
    #[must_use]
    pub fn declarations(&self) -> &[Declared] {
        &self.declarations
    }

    /// Each declaration's lowered parts, by the same index.
    #[must_use]
    pub fn lowered(&self) -> &[check::Lowered] {
        &self.lowered
    }

    /// The deprecation warnings, one per occurrence of a deprecated spelling (S-F-43).
    #[must_use]
    pub fn warnings(&self) -> &[Warning] {
        &self.warnings
    }

    /// Each configured text a rule names (`text_ref`), resolved when the rules load: an
    /// [`Op::TextRef`](crate::foundation::ir::Op::TextRef) reads its text here, by its name, which a
    /// compiled policy fingerprints (S-F-14, S-F-39).
    #[must_use]
    pub fn texts(&self) -> &BTreeMap<String, String> {
        &self.texts
    }

    /// The pattern bank of every declared string, `~` regex and `contains` literal.
    #[must_use]
    pub fn bank(&self) -> &crate::pattern::Bank {
        &self.bank
    }

    /// Each configured transform a rule applies, by name, resolved when the rules load.
    #[must_use]
    pub fn transforms(&self) -> &BTreeMap<String, Arc<crate::transform::Transform>> {
        &self.transforms
    }

    /// Each alias's tokens, windows and split measure, by alias.
    #[must_use]
    pub fn tokens(&self) -> &BTreeMap<String, Arc<crate::tokens::alias::AliasTokens>> {
        &self.tokens
    }

    /// The aliases that name a PII finder, as [`Environment::finders`] lists them: their
    /// model operations are of the finder class, between local and paid (S-B-9, S-B-10), and
    /// their replies are placed at the conversation's events.
    #[must_use]
    pub fn finders(&self) -> &BTreeMap<String, Finder> {
        &self.finders
    }

    /// Combines independently verified archive units. Each unit keeps its own declarations
    /// and references, including private declarations that share names with other units.
    pub(crate) fn from_archives(policies: &[Policy], environment: &Environment) -> Policy {
        let mut ir = Ir::default();
        ir.set_finders(environment.finders.keys().cloned());
        ir.set_paid_token_aliases(
            environment
                .models
                .iter()
                .filter(|(_, model)| model.has_paid_token_counter())
                .map(|(alias, _)| alias.clone()),
        );
        let mut declarations = Vec::new();
        let mut lowered = Vec::new();
        for policy in policies {
            let base = declarations.len();
            let nodes = ir.append_archive(&policy.ir, base);
            let node = |id: NodeId| nodes[id.index()];
            for mut declaration in policy.declarations.iter().cloned() {
                for group in &mut declaration.groups {
                    match &mut group.kind {
                        GroupKind::Rule(index)
                        | GroupKind::Value(index)
                        | GroupKind::Call(index) => {
                            *index += base;
                        }
                        GroupKind::Pack(indices) => {
                            for index in indices {
                                *index += base;
                            }
                        }
                        GroupKind::Undefined => unreachable!("a verified archive resolves imports"),
                    }
                }
                declarations.push(declaration);
            }
            for mut root in policy.lowered.iter().cloned() {
                root.condition = node(root.condition);
                root.conversation = root.conversation.map(node);
                root.collect = root.collect.map(node);
                root.producers = root
                    .producers
                    .into_iter()
                    .map(|(id, value)| (node(id), value))
                    .collect();
                root.authored.labels = root
                    .authored
                    .labels
                    .into_iter()
                    .map(|(id, value)| (node(id), value))
                    .collect();
                root.authored.source_nodes = root
                    .authored
                    .source_nodes
                    .into_iter()
                    .map(|(id, value)| (node(id), value))
                    .collect();
                lowered.push(root);
            }
        }
        // The original banks still hold their compiled patterns while the combined one builds.
        Policy::new(ir, declarations, lowered, Vec::new(), environment)
    }

    /// The policy of `declarations`, lowered into `ir` as `lowered`, with the texts and
    /// transforms they name from `environment`, which the resource check found there
    /// ([`check::resources`]), and the pattern bank of the arena's strings.
    ///
    /// # Panics
    ///
    /// When `environment` lacks a text or transform `lowered` names, or a string of `ir` does
    /// not compile: the resource check and the checker rule both out first.
    #[must_use]
    pub fn new(
        ir: Ir,
        declarations: Vec<Declared>,
        lowered: Vec<check::Lowered>,
        warnings: Vec<Warning>,
        environment: &Environment,
    ) -> Policy {
        let bank = crate::pattern::Bank::new(&ir)
            .expect("the checker compiled every string and regex of the policy");
        Policy::build(ir, bank, declarations, lowered, warnings, environment)
    }

    /// [`Policy::new`] with the pattern bank `bank` of `ir` built already, as an archive's
    /// load builds it while it checks the archive (S-F-36, S-F-38 step 3).
    ///
    /// # Panics
    ///
    /// When `environment` lacks a text or transform `lowered` names: the caller checks first.
    #[must_use]
    pub fn build(
        ir: Ir,
        bank: crate::pattern::Bank,
        declarations: Vec<Declared>,
        lowered: Vec<check::Lowered>,
        warnings: Vec<Warning>,
        environment: &Environment,
    ) -> Policy {
        let texts = lowered
            .iter()
            .flat_map(|item| &item.texts)
            .map(|name| {
                let text = environment
                    .texts
                    .get(name)
                    .expect("the resource check found every text the rules name");
                (name.clone(), text.clone())
            })
            .collect();
        let transforms = lowered
            .iter()
            .flat_map(|item| &item.transforms)
            .map(|name| {
                let configured = environment
                    .transforms
                    .get(name)
                    .expect("the resource check found every transform the rules apply");
                (
                    name.clone(),
                    Arc::new(crate::transform::Transform::bound(
                        name,
                        configured,
                        environment.part_transforms.get(name).cloned(),
                    )),
                )
            })
            .collect();
        let tokens = environment
            .models
            .iter()
            .filter_map(|(alias, model)| Some((alias.clone(), Arc::clone(model.tokens.as_ref()?))))
            .collect();
        Policy {
            profile: environment.profile,
            read_facts: OnceLock::new(),
            ir,
            declarations,
            lowered,
            warnings,
            texts,
            bank,
            transforms,
            finders: environment.finders.clone(),
            tokens,
        }
    }

    fn read_facts(&self) -> &reads::ReadFacts {
        self.read_facts
            .get_or_init(|| reads::ReadFacts::new(&self.ir, &self.lowered))
    }

    /// What each declaration reads, indexed in declaration order.
    #[must_use]
    pub fn rule_reads(&self) -> &[reads::RuleReads] {
        &self.read_facts().rules
    }

    pub(crate) fn replacement_sources(&self) -> &[bool] {
        &self.read_facts().replacement_sources
    }

    /// The public rules, which run and report.
    pub fn public_rules(&self) -> impl Iterator<Item = (&Declared, &check::Lowered)> {
        self.declarations
            .iter()
            .zip(&self.lowered)
            .filter(|(declaration, _)| declaration.listed)
    }

    /// The condition of the declaration named `name`.
    #[must_use]
    pub fn condition(&self, name: &str) -> Option<NodeId> {
        self.declarations
            .iter()
            .position(|declaration| declaration.name == name)
            .map(|index| self.lowered[index].condition)
    }

    /// Whether declaration `rule` calls a PII finder: its condition, or its `conversation:`,
    /// through the members it reads included ([`crate::foundation::ir::Ir::link`]). Such a rule orders its
    /// work by cost at every nesting level (S-B-10); any other keeps the order it had before
    /// the finder class (KI-369).
    #[must_use]
    pub fn calls_finder(&self, rule: usize) -> bool {
        let lowered = &self.lowered[rule];
        std::iter::once(lowered.condition)
            .chain(lowered.conversation)
            .any(|root| self.ir.facts(root).finder)
    }
}

/// Loads `sources` against `environment`.
///
/// # Errors
///
/// The first [`LoadError`] of the first phase that fails: parse, requirements, linking,
/// checking, then resources. A loader thread the operating system refuses, as under an
/// address-space or thread limit, is a `configuration` error with reason `startup` (S-H-39).
///
/// # Panics
///
/// When a defect of the loader panics on its thread.
pub fn load(sources: &[Source], environment: &Environment) -> Result<Policy, LoadError> {
    prepare(Input::Sources(sources), environment)?.finish(environment)
}

/// Parsed declarations in source order, before linking or resource checks.
pub struct Authored {
    pub(crate) declarations: Vec<(String, Arc<str>, ast::Declaration)>,
}

impl Authored {
    /// Parse each source once.
    ///
    /// # Errors
    /// The first invalid source, including recovered diagnostics.
    pub fn parse(sources: &[Source]) -> Result<Self, LoadError> {
        let mut declarations = Vec::new();
        for source in sources {
            let module = syntax::parse_module(&source.text)
                .map_err(|error| LoadError::syntax(&source.name, &source.text, &error))?;
            let text: Arc<str> = Arc::from(source.text.as_str());
            for declaration in module.declarations {
                declarations.push((source.name.clone(), Arc::clone(&text), declaration));
            }
        }
        Ok(Self { declarations })
    }

    /// Compile against a caller-supplied environment.
    ///
    /// # Errors
    /// The same checks as [`load`].
    pub fn compile(self, environment: &Environment) -> Result<Policy, LoadError> {
        prepare(Input::Parsed(self), environment)?.finish(environment)
    }
}

/// The source of a program load.
pub enum Input<'a> {
    /// Parse on the loader thread and discard syntax after lowering.
    Sources(&'a [Source]),
    /// Parse on the loader thread and retain syntax for checks and graphs.
    Check(&'a [Source]),
    /// A host inspected requirements before load. Report any syntax error at
    /// the normal parse stage, after validating the runtime configuration.
    Authored(Result<Authored, LoadError>),
    /// Lower a previously parsed pack without retaining syntax.
    Parsed(Authored),
}

impl<'a, T: AsRef<[Source]> + ?Sized> From<&'a T> for Input<'a> {
    fn from(sources: &'a T) -> Self {
        Self::Sources(sources.as_ref())
    }
}

pub(crate) struct PreparedPolicy {
    pub(crate) authored: Option<Authored>,
    ir: Ir,
    declarations: Vec<Declared>,
    pub(crate) lowered: Vec<check::Lowered>,
    warnings: Vec<Warning>,
    bank: crate::pattern::Bank,
}

impl PreparedPolicy {
    pub(crate) fn finish(self, environment: &Environment) -> Result<Policy, LoadError> {
        check::request_backed(&self.declarations, &self.lowered, environment)?;
        check::resources(&self.lowered, environment)?;
        environment.check_span_cuts(&self.ir)?;
        Ok(Policy::build(
            self.ir,
            self.bank,
            self.declarations,
            self.lowered,
            self.warnings,
            environment,
        ))
    }
}

pub(crate) fn prepare(
    input: Input<'_>,
    environment: &Environment,
) -> Result<PreparedPolicy, LoadError> {
    // The checker types a variable at each read site, so its recursion follows the expanded
    // condition, which well-formedness bounds at `MAX_EXPANDED_DEPTH` levels (S-F-41). It runs
    // on a thread whose stack holds that depth, whatever the stack of the caller's thread.
    std::thread::scope(|scope| {
        let loader = std::thread::Builder::new()
            .name("quarry-load".to_owned())
            .stack_size(LOAD_STACK)
            .spawn_scoped(scope, || load_here(input, environment))
            .map_err(|error| {
                LoadError::new(
                    ErrorClass::Configuration,
                    format!("Quarry's loader thread did not start: {error}"),
                )
                .with_code("startup")
                .with_reason("startup")
            })?;
        loader
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

/// The loader thread's stack: the expansion bound's 600 levels take about 8 MiB in a debug
/// build and far less in a release build, so this leaves room to spare.
const LOAD_STACK: usize = 64 * 1024 * 1024;

fn load_here(input: Input<'_>, environment: &Environment) -> Result<PreparedPolicy, LoadError> {
    let retain = matches!(input, Input::Check(_) | Input::Authored(_));
    let declarations = match input {
        Input::Sources(sources) | Input::Check(sources) => Authored::parse(sources)?,
        Input::Parsed(parsed) => parsed,
        Input::Authored(parsed) => parsed?,
    }
    .declarations;
    check::well_formed(&declarations)?;
    check::sections(&declarations, environment)?;
    let mut linked = link::link_structure(declarations, &environment.version)?;
    let mut ir = Ir::default();
    // A call of a PII finder alias is of the finder class (S-B-10).
    ir.set_finders(environment.finders.keys().cloned());
    ir.set_paid_token_aliases(
        environment
            .models
            .iter()
            .filter(|(_, model)| model.has_paid_token_counter())
            .map(|(alias, _)| alias.clone()),
    );
    let mut warnings = Vec::new();
    // The searches the check compiles, held until the bank is built, so the bank shares them
    // and the load compiles each pattern once.
    let mut searches = Vec::new();
    let checked = check::check_for_load(
        &mut linked,
        environment,
        &mut ir,
        &mut warnings,
        &mut searches,
    )?;
    let declarations = declared::declared(&linked.declarations);
    let authored = retain.then(move || Authored {
        declarations: linked
            .declarations
            .into_iter()
            .map(|decl| (decl.source, decl.text, decl.syntax))
            .collect(),
    });
    let bank = crate::pattern::Bank::new(&ir)
        .expect("the checker compiled every string and regex of the policy");
    drop(searches);
    Ok(PreparedPolicy {
        authored,
        ir,
        declarations,
        lowered: checked,
        warnings,
        bank,
    })
}
