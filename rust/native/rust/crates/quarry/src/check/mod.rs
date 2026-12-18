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

//! The type checker and lowering.
//!
//! One bidirectional checker, reading the language catalog, decides what loads: each
//! expression is typed against what its position expects (a condition is a `Bool`) and
//! lowered into the policy's hash-consed IR in the same pass. Besides types it enforces the
//! invariants types alone miss: where captures and `as` names are in scope, where effects
//! may stand (S-F-31, S-F-32), what a group or value is read as (S-F-19 to S-F-21, S-F-25),
//! and that every variable, parameter and import is read (S-F-6, S-F-12). Each occurrence
//! of a deprecated spelling lowers to its canonical spelling's IR and records a warning
//! (S-F-34, S-F-43).
//!
//! [`well_formed`] runs first, over every declaration, with the checks Python's parser
//! makes. Private predicates are typed before owner conditions and parameter schemas are
//! linked, then public predicates are typed. [`request_backed`] refuses
//! what the request-backed profile cannot ground, and [`resources`] then checks that the
//! configuration provides what the rules name.

mod authored;
mod expr;
mod form;
pub(crate) mod literal;
pub(crate) mod proof;
mod strings;
mod walk;

pub(crate) use form::close_matches_within;

use std::collections::BTreeSet;

pub use authored::{Authored, preorder, printed};
pub use form::{MAX_EXPANSION, well_formed};
pub use literal::{DecodeError, decode_text, raw_text};
pub use walk::{children, walk};

use crate::foundation::ir::Ir;
use crate::foundation::ir::NodeId;
use crate::foundation::quoting::python_repr;
use crate::load::{
    Declared, Environment, ErrorClass, GroupKind, Linked, LoadError, ParameterSpec, Requirements,
    Warning,
};
use crate::pattern::Search;

/// What a declaration lowered to, and the resources it names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lowered {
    /// The `conversation:` value (S-F-23).
    pub conversation: Option<NodeId>,
    /// The rule's condition, or a value's `Messages` expression.
    pub condition: NodeId,
    /// The `collect:` value.
    pub collect: Option<NodeId>,
    /// Each `.spans()` of declared strings it reads, by node, with its receiver as written
    /// (`$k`, `any of ($p*)`), which names a collection's producer (S-G-19).
    pub producers: std::collections::BTreeMap<NodeId, String>,
    /// The rule's parameter schema: its own slots in declaration order, then those of its
    /// children in member order and of the rules it calls in import order, each name once
    /// (S-F-18, S-F-25).
    pub parameters: Vec<ParameterSpec>,
    /// The model aliases it calls.
    pub models: BTreeSet<String>,
    /// Each `(alias, operation)` it calls a model method with.
    pub model_calls: BTreeSet<(String, String)>,
    /// Direct and binder-mediated window reads: alias `reader` classifies, or reads spans of,
    /// windows that `source` cut.
    pub window_reads: crate::ir::usage::WindowReads,
    /// Authored inference operations (`complete`, `score`, `split`, `input_tokens`) recorded
    /// before `as` substitution eliminates unused bindings, checked under
    /// `Profile::RequestBacked` for Python 484d94b9 source-load parity. Empty for archive loads.
    pub authored_model_ops: BTreeSet<String>,
    /// The configured texts it names (S-F-14).
    pub texts: BTreeSet<String>,
    /// The transforms it applies.
    pub transforms: BTreeSet<String>,
    /// What its explanations and decision tree read of its authored condition (S-G-37,
    /// S-G-42).
    pub authored: Authored,
}

/// Checks that every input section a declaration reads as a collection is declared (S-A-32);
/// Python resolves sections while it reads the rules, before requirements and linking.
///
/// # Errors
///
/// A `ConfigurationError` naming the first unknown section.
pub fn sections(
    declarations: &[(String, std::sync::Arc<str>, crate::syntax::ast::Declaration)],
    environment: &Environment,
) -> Result<(), LoadError> {
    for (source, _, declaration) in declarations {
        let name = match declaration {
            crate::syntax::ast::Declaration::Rule(rule) => &rule.name,
            crate::syntax::ast::Declaration::Value(value) => &value.name,
        };
        // A name that does not decode is reported by linking (S-F-2); here it names the
        // error as written, as the form checks do.
        let name = literal::decode_text(&name.raw).unwrap_or_else(|_| name.raw.clone());
        expr::sections(declaration, &name, source, environment)?;
    }
    Ok(())
}

/// Private predicates are checked before owners are linked and their parameters are merged.
pub(crate) fn check_for_load(
    linked: &mut Linked,
    environment: &Environment,
    ir: &mut Ir,
    warnings: &mut Vec<Warning>,
    searches: &mut Vec<Search>,
) -> Result<Vec<Lowered>, LoadError> {
    let (public, private): (Vec<_>, _) = dependency_order(linked)
        .into_iter()
        .partition(|&index| linked.declarations[index].is_public_rule());
    let mut results = vec![None; linked.declarations.len()];
    lower(linked, private, environment, ir, searches, &mut results);
    if let Some(error) = results
        .iter()
        .flatten()
        .find_map(|result| result.as_ref().err())
    {
        return Err(error.clone());
    }
    crate::load::finish_link(linked)?;
    lower(linked, public, environment, ir, searches, &mut results);
    checked(linked, ir, results, warnings)
}

fn lower(
    linked: &Linked,
    indices: Vec<usize>,
    environment: &Environment,
    ir: &mut Ir,
    searches: &mut Vec<Search>,
    results: &mut [Option<Checked>],
) {
    for index in indices {
        let mut own = Vec::new();
        let result = expr::declaration(linked, index, environment, ir, &mut own, searches);
        if let Ok(lowered) = &result {
            ir.link(index, lowered.condition, lowered.conversation);
        }
        results[index] = Some(result.map(|lowered| (lowered, own)));
    }
}

fn checked(
    linked: &Linked,
    ir: &Ir,
    results: Vec<Option<Checked>>,
    warnings: &mut Vec<Warning>,
) -> Result<Vec<Lowered>, LoadError> {
    let mut lowered = Vec::with_capacity(results.len());
    for (result, declaration) in results.into_iter().zip(&linked.declarations) {
        let (mut item, own) = result.expect("every declaration is lowered")?;
        item.parameters.clone_from(&declaration.parameters);
        warnings.extend(own);
        lowered.push(item);
    }
    crate::ir::usage::collect(ir, None, &mut lowered);
    Ok(lowered)
}

/// One declaration checked: what it lowered to, with its warnings, or its first error.
type Checked = Result<(Lowered, Vec<Warning>), LoadError>;

/// The declarations in an order where each comes after those its groups name: children,
/// values and called rules. Linking has rejected cycles of values and of calls, and a child
/// imports no rule, so the graph is acyclic; among independent declarations, source order.
fn dependency_order(linked: &Linked) -> Vec<usize> {
    let count = linked.declarations.len();
    let mut order = Vec::with_capacity(count);
    let mut placed = vec![false; count];
    let mut opened = vec![false; count];
    for start in 0..count {
        let mut stack = vec![(start, false)];
        while let Some((index, expanded)) = stack.pop() {
            if placed[index] {
                continue;
            }
            if expanded {
                placed[index] = true;
                order.push(index);
                continue;
            }
            // Pushed again by another reader before it was placed: it is already open.
            if opened[index] {
                continue;
            }
            opened[index] = true;
            stack.push((index, true));
            for group in linked.declarations[index].groups.iter().rev() {
                let members: &[usize] = match &group.kind {
                    GroupKind::Rule(member)
                    | GroupKind::Value(member)
                    | GroupKind::Call(member) => std::slice::from_ref(member),
                    GroupKind::Pack(members) => members,
                    GroupKind::Undefined => &[],
                };
                for member in members.iter().rev() {
                    if !placed[*member] {
                        stack.push((*member, false));
                    }
                }
            }
        }
    }
    order
}

/// Checks that `environment` provides every model, text and transform the declarations name,
/// reporting every missing one in one error, in the order Python's resource manager lists
/// them: models, transforms, then texts. An unbound transform fails first ([`check_adapters`]).
///
/// # Errors
///
/// An `UnsupportedError` from [`check_adapters`], else a `ResourcePreparationError` naming
/// what is missing.
pub fn resources(lowered: &[Lowered], environment: &Environment) -> Result<(), LoadError> {
    check_adapters(lowered, environment)?;
    let mut errors: Vec<String> = Vec::new();
    let missing_models: BTreeSet<&str> = lowered
        .iter()
        .flat_map(|item| &item.models)
        .filter(|alias| !environment.models.contains_key(*alias))
        .map(String::as_str)
        .collect();
    if !missing_models.is_empty() {
        let missing = missing_models.into_iter().collect::<Vec<_>>().join(", ");
        let configured: Vec<&str> = environment.models.keys().map(String::as_str).collect();
        errors.push(if configured.is_empty() {
            format!(
                "Rules require inference models not configured: {missing}. No model is \
                 configured, so a rule cannot call a model here; write the condition with \
                 string, pattern and tool-call checks instead, or configure a model alias"
            )
        } else {
            format!(
                "Rules require inference models not configured: {missing}. Available models: {}",
                configured.join(", ")
            )
        });
    }
    errors.extend(unserved(lowered, environment));
    let missing_transforms: BTreeSet<&str> = lowered
        .iter()
        .flat_map(|item| &item.transforms)
        .filter(|name| !environment.transforms.contains_key(*name))
        .map(String::as_str)
        .collect();
    if !missing_transforms.is_empty() {
        let available: Vec<&str> = environment.transforms.keys().map(String::as_str).collect();
        errors.push(format!(
            "Rules apply transforms not configured: {}. Available transforms: {}",
            missing_transforms
                .into_iter()
                .collect::<Vec<_>>()
                .join(", "),
            none_or(&available)
        ));
    }
    let missing_texts: BTreeSet<&str> = lowered
        .iter()
        .flat_map(|item| &item.texts)
        .filter(|text| !environment.texts.contains_key(*text))
        .map(String::as_str)
        .collect();
    if !missing_texts.is_empty() {
        let available: Vec<&str> = environment.texts.keys().map(String::as_str).collect();
        errors.push(format!(
            "Rules reference text resources not configured: {}. Available text resources: {}",
            missing_texts.into_iter().collect::<Vec<_>>().join(", "),
            none_or(&available)
        ));
    }
    if errors.is_empty() {
        return Ok(());
    }
    let requirements = Requirements {
        models: lowered
            .iter()
            .flat_map(|item| item.models.iter().cloned())
            .collect(),
        texts: lowered
            .iter()
            .flat_map(|item| item.texts.iter().cloned())
            .collect(),
        transforms: lowered
            .iter()
            .flat_map(|item| item.transforms.iter().cloned())
            .collect(),
    };
    Err(LoadError::new(ErrorClass::Resource, errors.join("\n  - ")).with_requirements(requirements))
}

/// The operation as the rule wrote it: `trim` for a trim of any operation's input, and for
/// the room a trim with its size left out is cut to (`room_<op>`).
fn written(operation: &str) -> &str {
    if operation.starts_with("trim_") || operation.starts_with("room_") {
        "trim"
    } else {
        operation
    }
}

fn check_adapters(lowered: &[Lowered], environment: &Environment) -> Result<(), LoadError> {
    for item in lowered {
        for name in &item.transforms {
            if environment.part_transforms.contains_key(name)
                && let Some(
                    crate::config::Transform::Local {
                        parts: Some(parts), ..
                    }
                    | crate::config::Transform::Model {
                        parts: Some(parts), ..
                    },
                ) = environment.transforms.get(name)
                && parts.iter().any(|part| part != "text")
            {
                return Err(LoadError::new(
                    ErrorClass::Configuration,
                    format!("Transform '{name}' application adapter only reads text parts"),
                )
                .with_field(format!("transforms.{name}.parts")));
            }
            if let Some(through) = environment.not_built_in.get(name)
                && !environment.part_transforms.contains_key(name)
            {
                return Err(LoadError::new(
                    ErrorClass::Unsupported,
                    format!("Transform '{name}' needs {through} with an apply method"),
                ));
            }
        }
    }
    Ok(())
}

/// S-E-1: the load error for each operation called on a configured alias that lacks the
/// section it needs, in Python's operation order; `input_tokens`, `split` and a trim share
/// one.
fn unserved(lowered: &[Lowered], environment: &Environment) -> Vec<String> {
    let mut errors = Vec::new();
    let calls = || {
        lowered
            .iter()
            .flat_map(|item| &item.model_calls)
            .map(|(alias, called)| (alias, written(called), called.as_str()))
    };
    // An operation the alias's configuration names but its provider adapter cannot serve,
    // with the adapter's reason.
    let mut lacking = BTreeSet::new();
    for (alias, called, served) in calls() {
        if let Some(reason) = environment
            .lacking
            .get(alias)
            .and_then(|lacking| lacking.get(served))
        {
            lacking.insert(format!(
                "Inference model '{alias}' cannot serve {called}(): {reason}"
            ));
        }
    }
    let mut unserved: Vec<(&str, BTreeSet<&str>)> = Vec::new();
    for (operation, message) in UNSERVED {
        let aliases = calls()
            .filter(|(alias, _, served)| {
                *served == operation
                    && environment.models.get(*alias).is_some_and(|model| {
                        !model.operations.contains(*served)
                            && !environment
                                .lacking
                                .get(*alias)
                                .is_some_and(|lacking| lacking.contains_key(*served))
                    })
            })
            .map(|(alias, _, _)| alias.as_str());
        match unserved.iter_mut().find(|(listed, _)| *listed == message) {
            Some((_, listed)) => listed.extend(aliases),
            None => unserved.push((message, aliases.collect())),
        }
    }
    for (message, aliases) in unserved {
        if !aliases.is_empty() {
            let aliases: Vec<&str> = aliases.into_iter().collect();
            let suffix = if message.starts_with(ROOM_UNSERVED) {
                ". Set it, or write the size: trim(messages, N)"
            } else {
                ""
            };
            errors.push(format!("{message}: {}{suffix}", aliases.join(", ")));
        }
    }
    errors.extend(lacking);
    let unrendered: BTreeSet<String> = calls()
        .filter_map(|(alias, _, operation)| {
            let method = operation.strip_prefix("derived_")?;
            let tokens = environment.models.get(alias)?.tokens.as_ref()?;
            (method == "complete"
                || (tokens.classify_builder.is_none() && !tokens.request.indexed_messages))
                .then(|| format!("model(\"{alias}\").{method}()"))
        })
        .collect();
    if !unrendered.is_empty() {
        errors.push(format!(
            "Rules send messages derived with `.transform()`, `.replace()`, `.strip()` \
             or `+` where no input builder renders them (complete(), or classify() without \
             classify.input.builder): {}",
            unrendered.into_iter().collect::<Vec<_>>().join(", ")
        ));
    }
    // A model reads only windows its own windowing cuts.
    let mut mismatches: BTreeSet<(&str, &str)> = BTreeSet::new();
    for item in lowered {
        item.window_reads
            .collect_mismatches(&environment.models, &mut mismatches);
    }
    for (source, reader) in mismatches {
        errors.push(format!(
            "Inference model '{reader}' classifies windows of '{source}', which its own \
             windowing (model, tokenizer, input builder and windows) does not cut"
        ));
    }
    errors
}

const TOKENS_UNSERVED: &str = "Rules require input-token configuration with output.count, such \
     as tokens: {adapter: hf_tokenizer, model: <the model's Hugging Face repository>, output: \
     {count: count}}, for inference models";

/// How the load error of a trim with its size left out on an operation without
/// `input.max_input_tokens` starts (`room_<op>`, S-E-53).
const ROOM_UNSERVED: &str = "Rules trim() the messages of ";

/// Each model operation an alias may not serve and the load error naming the aliases that do
/// not, in the order Python's resource manager lists them (`MODEL_OPERATIONS`, then the
/// trims it cannot size, then its trimmed inputs).
const UNSERVED: [(&str, &str); 16] = [
    (
        "score",
        "Rules require score configuration for inference models",
    ),
    ("input_tokens", TOKENS_UNSERVED),
    ("split", TOKENS_UNSERVED),
    (
        "token_windows",
        "Rules call token_windows() with inference models that declare no windows in unit tokens",
    ),
    (
        "char_windows",
        "Rules call char_windows() with inference models that declare no windows in unit chars",
    ),
    (
        "classify",
        "Rules require classify configuration for inference models",
    ),
    (
        "spans",
        "Rules require spans configuration for inference models",
    ),
    (
        "room_score",
        "Rules trim() the messages of score() without a size on inference models that set no \
         score.input.max_input_tokens",
    ),
    (
        "room_classify",
        "Rules trim() the messages of classify() without a size on inference models that set \
         no classify.input.max_input_tokens",
    ),
    (
        "room_spans",
        "Rules trim() the messages of spans() without a size on inference models that set no \
         spans.input.max_input_tokens",
    ),
    (
        "room_complete",
        "Rules trim() the messages of complete() without a size on inference models that set \
         no complete.input.max_input_tokens",
    ),
    ("trim_score", TOKENS_UNSERVED),
    ("trim_classify", TOKENS_UNSERVED),
    ("trim_spans", TOKENS_UNSERVED),
    ("trim_complete", TOKENS_UNSERVED),
    (
        "spans_unthresholded",
        "Rules call spans() without a threshold on inference models configured with \
         spans.output.class_index",
    ),
];

/// Under the request-backed profile (`Profile::RequestBacked`), fails the load of the
/// first public rule that calls a model operation the request cannot ground: `complete()`,
/// plus `score()`, `split()` and `input_tokens()` when no models are configured, as in
/// Python 484d94b9's request-backed profile.
///
/// # Errors
///
/// A `ConfigurationError` naming the public rule and the refused calls, as Python words it.
pub fn request_backed(
    declarations: &[Declared],
    lowered: &[Lowered],
    environment: &Environment,
) -> Result<(), LoadError> {
    if environment.profile != crate::load::Profile::RequestBacked {
        return Ok(());
    }
    let disallowed = |operation: &str| {
        operation == "complete"
            || (environment.models.is_empty()
                && matches!(operation, "score" | "split" | "input_tokens"))
    };
    for (index, declaration) in declarations.iter().enumerate() {
        if !(declaration.is_public_rule() && declaration.listed) {
            continue;
        }
        let mut refused: BTreeSet<String> = BTreeSet::new();
        let mut visited = vec![false; declarations.len()];
        let mut stack = vec![index];
        while let Some(at) = stack.pop() {
            if visited[at] {
                continue;
            }
            visited[at] = true;
            let item = &lowered[at];
            for operation in &item.authored_model_ops {
                if disallowed(operation) {
                    refused.insert(format!("model.{operation}"));
                }
            }
            for (_, operation) in &item.model_calls {
                if disallowed(operation) {
                    refused.insert(format!("model.{operation}"));
                }
            }
            for group in &declarations[at].groups {
                match &group.kind {
                    GroupKind::Rule(member)
                    | GroupKind::Value(member)
                    | GroupKind::Call(member) => stack.push(*member),
                    GroupKind::Pack(members) => stack.extend(members.iter().copied()),
                    GroupKind::Undefined => {}
                }
            }
        }
        if refused.is_empty() {
            continue;
        }
        let context = crate::extension::installed()
            .reporting_key
            .map_or_else(String::new, |key| {
                let value = declaration
                    .metadata
                    .iter()
                    .find(|(name, _)| name == key)
                    .map_or_else(|| "None".to_owned(), |(_, value)| python_repr(value));
                format!(" ({key}={value})")
            });
        return Err(LoadError::new(
            ErrorClass::Configuration,
            format!(
                "calls {}, which the request-backed profile does not serve{context}",
                refused.into_iter().collect::<Vec<_>>().join(", ")
            ),
        )
        .about(&declaration.name, Some(&declaration.source)));
    }
    Ok(())
}

fn none_or(names: &[&str]) -> String {
    if names.is_empty() {
        "none".to_owned()
    } else {
        names.join(", ")
    }
}
