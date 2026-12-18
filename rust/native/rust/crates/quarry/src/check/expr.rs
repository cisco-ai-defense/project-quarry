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

//! Typing and lowering one declaration's expressions.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;

#[cfg(kani)]
mod kani_proofs;

use super::form::{
    Target, call_target, close_matches, close_matches_within, method_target, place, within_distance,
};
use super::literal::{DecodeError, Number, decode_text, number, number_literal, raw_text};
use super::proof::{Node as ProofNode, Operand, Proof};
use super::strings::{Strings, literal_pattern};
use super::walk::walk;
use super::{Authored, Lowered};
use crate::foundation::catalog::Callable;
use crate::foundation::catalog::Parameter;
use crate::foundation::catalog::RejectedSpelling;
use crate::foundation::catalog::TypeName;
use crate::foundation::catalog::catalog;
use crate::foundation::catalog::parse_type;
use crate::foundation::catalog::rejection_guidance;
use crate::foundation::ir::Arith;
use crate::foundation::ir::AtLeast;
use crate::foundation::ir::Compare;
use crate::foundation::ir::Every;
use crate::foundation::ir::Flow;
use crate::foundation::ir::Ir;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::Pattern;
use crate::foundation::ir::PatternId;
use crate::foundation::ir::PatternRead;
use crate::foundation::ir::Surface;
use crate::foundation::ir::SurfaceSet;
use crate::foundation::ir::TRIM;
use crate::foundation::ir::Ty;
use crate::foundation::ir::View;
use crate::foundation::quoting::python_repr;
use crate::load::{
    Declaration, Environment, ErrorClass, Fact, GroupKind, Guidance, Linked, LoadError, Warning,
};
use crate::pattern::Search;
use crate::syntax::Span;
use crate::syntax::ast::{
    self, Argument, ArithOp, CompareOp, Equality, Expr, ExprKind, FlowOp, Literal, LiteralKind,
    Needles, PatternOp, PostfixKind, Quantifier, SetMember, Subject,
};

const COMPILE_WORK_LIMIT: u64 = 5_000_000;

/// The version 1 model functions, rejected at load naming their `model(alias)` replacement
/// (C-128, S-F-34).
const VERSION_1_FUNCTIONS: [&str; 8] = [
    "llm_score",
    "llm_complete",
    "llm_input_tokens",
    "model_score",
    "model_scan",
    "llm_split_conversation",
    "model_split",
    "conversation",
];

/// Where a `trim()` may stand, the one place its size and measure are known (S-F-32); the
/// text is Quarry's `_TRIM_PLACEMENT`.
const TRIM_PLACEMENT: &str = "trim() is the messages argument of a model call that sends them: \
    model(\"alias\").score(trim(messages), policy), .classify(trim(messages)), \
    .complete(trim(messages)) or .spans(trim(messages))";

/// A typed, lowered expression.
#[derive(Clone, Debug)]
struct Typed {
    node: NodeId,
    ty: Ty,
    proof: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinderKind {
    /// A comprehension's item.
    Item,
    /// A value named with `as` (S-F-42).
    As,
    /// The rule's captured value (S-C-33).
    Capture,
}

enum SpanSourceError {
    SectionField,
    NoPlace,
}

#[derive(Clone, Debug)]
/// The receiver of an `.extract()` whose arguments are checked: what a diagnostic of an
/// argument names, and what the rewrite that cuts its one text around its own spans in place
/// of the call reads (`own_cut`), which is built only when a diagnostic shows it.
struct ExtractReceiver<'a> {
    /// The receiver as written.
    text: String,
    /// Whether it is messages.
    model_input: bool,
    /// Whether it is a list.
    list: bool,
    ty: Ty,
    node: NodeId,
    /// The call's written arguments, which the rewrite drops.
    arguments: &'a [Argument],
}

struct CaptureSite {
    span: Span,
    needle: Span,
    operand: Span,
    name: String,
    built: bool,
    source: NodeId,
    in_filter: bool,
    guarded: bool,
}

/// The enclosing forms and bind sites used to validate a rule's referenced capture.
#[derive(Default)]
struct CaptureChecks {
    in_filter: bool,
    in_count: bool,
    lower_as_test: bool,
    sites: Vec<CaptureSite>,
}

#[derive(Clone)]
struct Binder {
    name: String,
    ty: Result<Ty>,
    kind: BinderKind,
    /// For a comprehension's item, the collection it ranges over: where it is written, and
    /// its node.
    collection: Option<(Span, NodeId)>,
    /// The value an `as` name reads, in the scope before the binder was pushed.
    value: Option<NodeId>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextUse {
    Source,
    Span,
    Position,
}

/// Where selected messages can lie in their source list.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
struct MessageSelection {
    /// The minimum number of leading messages outside the selection.
    skip: u64,
    /// The maximum number of trailing messages that can contain the selection, if known.
    tail: Option<u64>,
    /// The single role kept by a role-filtered view, if any.
    role: Option<&'static str>,
}

struct RequestTextMemo {
    usage: TextUse,
    frame: Option<NodeId>,
    text: HashMap<(NodeId, usize, MessageSelection, bool, bool), bool>,
    bound: HashMap<(NodeId, usize, Option<&'static str>), Option<u64>>,
}

impl MessageSelection {
    fn indexed(index: i64) -> Self {
        Self {
            skip: index.max(0).unsigned_abs(),
            tail: (index < 0).then_some(index.unsigned_abs()),
            role: None,
        }
    }

    fn with_role(self, role: &'static str) -> Option<Self> {
        if self.role.is_some_and(|existing| existing != role) {
            return None;
        }
        Some(Self {
            role: Some(role),
            ..self
        })
    }

    /// A flat selection cannot skip that many messages within every input chunk.
    fn before_flattening(self, ty: &Ty) -> Self {
        if matches!(ty, Ty::List(item) if matches!(**item, Ty::List(_))) {
            Self {
                role: self.role,
                ..Self::default()
            }
        } else {
            self
        }
    }

    fn sliced(self, from: Option<i64>, to: Option<i64>) -> Option<Self> {
        let from = from.unwrap_or(0);
        if to.is_some_and(|to| {
            to == 0
                || (from < 0) == (to < 0) && from >= to
                || (to > 0 && self.skip >= to.unsigned_abs())
        }) {
            return None;
        }
        let mut tail = match to {
            None => self.tail,
            Some(to) if to < 0 => self.tail.map(|n| n.saturating_add(to.unsigned_abs())),
            Some(_) => None,
        };
        if from < 0 {
            let n = from.unsigned_abs();
            tail = Some(tail.map_or(n, |tail| tail.min(n)));
        }
        Some(Self {
            skip: self.skip.saturating_add(from.max(0).unsigned_abs()),
            tail,
            role: self.role,
        })
    }
}

fn role_view(name: &str) -> Option<&'static str> {
    match name {
        "system_messages" | "system_prompt" => Some("system"),
        "developer_messages" => Some("developer"),
        "user_messages" => Some("user"),
        "assistant_messages" => Some("assistant"),
        "tool_responses" => Some("tool"),
        _ => None,
    }
}

/// A field access of a declared input item, including indexes into scalar lists.
struct InputPath<'p> {
    section: &'p str,
    root_name: Option<&'p str>,
    steps: Vec<InputStep<'p>>,
}

#[derive(Clone, Copy)]
enum InputStep<'p> {
    Field(&'p str),
    Index(i64),
}

impl InputPath<'_> {
    fn label(&self) -> String {
        let mut label = self.root_name.unwrap_or(self.section).to_owned();
        for step in &self.steps {
            match step {
                InputStep::Field(name) => {
                    label.push('.');
                    label.push_str(name);
                }
                InputStep::Index(index) => {
                    let _ = write!(label, "[{index}]");
                }
            }
        }
        label
    }

    fn configuration_field(&self) -> String {
        let mut field = format!("inputs.{}", self.section);
        for (index, name) in self
            .steps
            .iter()
            .filter_map(|step| match step {
                InputStep::Field(name) => Some(*name),
                InputStep::Index(_) => None,
            })
            .enumerate()
        {
            field.push_str(if index == 0 { ".facts." } else { ".fields." });
            field.push_str(name);
        }
        field
    }
}

/// Where the expression being checked stands, for the placement rules.
#[derive(Clone, Copy, Debug, Default)]
struct Place {
    /// Under `not`.
    negated: bool,
    /// Inside `all`.
    universal: bool,
    /// On the sustained side of `until`.
    sustained: bool,
    /// What `inside` tests, while lowering the source on its right.
    inside_source: Option<Span>,
}

/// Checks that every input section the declaration reads as a collection is declared
/// (S-A-32): a comprehension's collection, the first argument of `count()`, and an index or
/// slice of it, as Python's input registry finds them.
pub(super) fn sections(
    declaration: &ast::Declaration,
    rule: &str,
    source: &str,
    environment: &Environment,
) -> Result<()> {
    let groups: Vec<&str> = match declaration {
        ast::Declaration::Rule(rule) => &rule.imports,
        ast::Declaration::Value(value) => &value.imports,
    }
    .iter()
    .map(|import| import.name.text.as_str())
    .collect();
    let namespaces: BTreeSet<&str> = environment
        .inputs
        .keys()
        .filter_map(|name| name.split_once('.').map(|(namespace, _)| namespace))
        .collect();
    for root in roots(declaration) {
        namespace_binders(root, &namespaces)
            .map_err(|(span, detail)| configuration(rule, source, span, detail))?;
        let mut unknown = None;
        walk(root, &mut |expr, bound| {
            let collection: Option<&Expr> = match &expr.kind {
                ExprKind::Quantified { collection, .. }
                | ExprKind::Filter { collection, .. }
                | ExprKind::Map { collection, .. } => Some(collection),
                ExprKind::Call { name, arguments } if name.text == "count" => {
                    match arguments.first() {
                        Some(Argument::Positional(value)) => Some(value),
                        _ => None,
                    }
                }
                ExprKind::Postfix { steps, .. }
                    if matches!(
                        steps.get(1).map(|step| &step.kind),
                        Some(
                            PostfixKind::IntegerIndex(_)
                                | PostfixKind::Index(_)
                                | PostfixKind::Slice { .. }
                        )
                    ) =>
                {
                    Some(expr)
                }
                _ => None,
            };
            let Some((name, span)) = collection
                .and_then(|collection| Some((section_name(collection)?, collection.span)))
            else {
                return;
            };
            let namespace = name.split('.').next().unwrap_or_default();
            if unknown.is_none()
                && !environment.inputs.contains_key(&name)
                && namespace != "conversation"
                && !bound.contains(&namespace)
                && Surface::named(namespace).is_none()
                && !groups.contains(&namespace)
                && !catalog()
                    .reserved_variable_names
                    .iter()
                    .any(|reserved| reserved == namespace)
            {
                unknown = Some((name, span));
            }
        });
        if let Some((name, span)) = unknown {
            let configured: Vec<&str> = environment.inputs.keys().map(String::as_str).collect();
            let detail = format!(
                "Unknown input {name}; configured inputs: {}",
                if configured.is_empty() {
                    "none".to_owned()
                } else {
                    configured.join(", ")
                }
            );
            return Err(
                configuration(rule, source, span, detail).with_field(format!("inputs.{name}"))
            );
        }
    }
    Ok(())
}

/// The `ConfigurationError` of rule `rule`, written in `source`, at `span`.
fn configuration(rule: &str, source: &str, span: Span, detail: String) -> LoadError {
    LoadError::located(ErrorClass::Configuration, rule, source, span.start, detail)
}

/// Checks that no comprehension item or `as` name under `root` takes the name of an input
/// namespace: a field of it would read as the section (S-A-32), as Quarry reports it.
fn namespace_binders(
    root: &Expr,
    namespaces: &BTreeSet<&str>,
) -> std::result::Result<(), (Span, String)> {
    let mut found = None;
    walk(root, &mut |expr, _| {
        let (ExprKind::Quantified { binder, .. }
        | ExprKind::Filter { binder, .. }
        | ExprKind::Map { binder, .. }
        | ExprKind::Bind { name: binder, .. }) = &expr.kind
        else {
            return;
        };
        if found.is_none() && namespaces.contains(binder.text.as_str()) {
            found = Some((binder.span, binder.text.clone()));
        }
    });
    match found {
        Some((span, name)) => Err((
            span,
            format!("`{name}` names an input namespace; give the item or the value another name"),
        )),
        None => Ok(()),
    }
}

/// `namespace.section`, when `expr` is a bare name with a field.
fn section_name(expr: &Expr) -> Option<String> {
    let ExprKind::Postfix { base, steps } = &expr.kind else {
        return None;
    };
    let (ExprKind::Name(namespace), Some(PostfixKind::Field(section))) =
        (&base.kind, steps.first().map(|step| &step.kind))
    else {
        return None;
    };
    Some(format!("{}.{}", namespace.text, section.text))
}

/// The root expressions of a declaration in authored order.
fn roots(declaration: &ast::Declaration) -> Vec<&Expr> {
    let mut roots: Vec<_> = match declaration {
        ast::Declaration::Rule(rule) => std::iter::once(&rule.condition)
            .chain(rule.collect.as_ref())
            .chain(rule.conversation.as_ref())
            .chain(rule.variables.iter().map(|binding| &binding.value))
            .collect(),
        ast::Declaration::Value(value) => vec![&value.value],
    };
    roots.sort_by_key(|expr| expr.span.start.offset);
    roots
}

/// Types and lowers declaration `index` of `linked`.
pub(super) fn declaration(
    linked: &Linked,
    index: usize,
    environment: &Environment,
    ir: &mut Ir,
    warnings: &mut Vec<Warning>,
    searches: &mut Vec<Search>,
) -> Result<Lowered> {
    let declaration = &linked.declarations[index];
    let (strings, variables, parameters): (&[ast::StringDef], &[ast::Binding], &[ast::Parameter]) =
        match &declaration.syntax {
            ast::Declaration::Rule(rule) => (&rule.strings, &rule.variables, &rule.parameters),
            ast::Declaration::Value(value) => (&value.strings, &[], &[]),
        };
    let mut checker = Checker {
        linked,
        declaration,
        environment,
        ir,
        warnings: Vec::new(),
        warned: BTreeSet::new(),
        strings: Strings::new(strings),
        variables: variables
            .iter()
            .map(|binding| (binding.name.text.as_str(), &binding.value))
            .collect(),
        read_variables: BTreeSet::new(),
        expanding: Vec::new(),
        parameters: parameters
            .iter()
            .map(|parameter| {
                let ty = match parameter.kind.text.as_str() {
                    "boolean" => Ty::Bool,
                    "number" => Ty::Number,
                    "text" => Ty::Text,
                    _ => unreachable!("PARAM_TYPE admits only boolean, number and text"),
                };
                (parameter.name.text.clone(), ty)
            })
            .collect(),
        read_parameters: BTreeSet::new(),
        scope: Vec::new(),
        place: Place::default(),
        compared: None,
        standing_in: None,
        message_content: false,
        argument_context: ArgumentContext::Ordinary,
        extract_receiver: None,
        span_filter: false,
        refusal_guard: None,
        captures: CaptureChecks::default(),
        collect_root: None,
        in_condition: false,
        built_conversation: None,
        conversation: None,
        collect: None,
        producers: std::collections::BTreeMap::new(),
        authored_model_ops: BTreeSet::new(),
        texts: BTreeSet::new(),
        transforms: BTreeSet::new(),
        sources: BTreeMap::new(),
        proof: Vec::new(),
        proof_ids: HashMap::new(),
    };
    checker.compile_patterns(strings, searches)?;
    let condition = match &declaration.syntax {
        ast::Declaration::Rule(rule) => checker.rule(rule)?,
        ast::Declaration::Value(value) => {
            let typed = checker.value(&value.value)?;
            if !typed.ty.is_model_input() {
                return Err(declaration.error(
                    "value_type",
                    format!(
                        "a value is messages, and `{}` is {}",
                        checker.text(value.value.span),
                        typed.ty.describe()
                    ),
                ));
            }
            typed
        }
    };
    // S-F-43: one warning per occurrence, in source order.
    checker.warnings.sort_by_key(|(offset, _)| *offset);
    warnings.extend(checker.warnings.drain(..).map(|(_, warning)| warning));
    let mut authored = Authored::of(
        &declaration.syntax,
        &declaration.text,
        &checker.sources,
        checker.ir,
        condition.node,
    );
    authored.proof = condition.proof.map(|root| Proof::of(&checker.proof, root));
    Ok(Lowered {
        conversation: checker.conversation,
        condition: condition.node,
        collect: checker.collect,
        producers: checker.producers,
        parameters: Vec::new(),
        models: BTreeSet::new(),
        model_calls: BTreeSet::new(),
        window_reads: crate::ir::usage::WindowReads::default(),
        authored_model_ops: checker.authored_model_ops,
        texts: checker.texts,
        transforms: checker.transforms,
        authored,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArgumentContext {
    Ordinary,
    ModelMethod,
}

struct Checker<'a> {
    linked: &'a Linked,
    declaration: &'a Declaration,
    environment: &'a Environment,
    ir: &'a mut Ir,
    /// This declaration's warnings, by the offset of the occurrence.
    warnings: Vec<(usize, Warning)>,
    /// Deprecated spellings already reported, by source offset and spelling.
    warned: BTreeSet<(usize, &'static str)>,
    strings: Strings,
    variables: BTreeMap<&'a str, &'a Expr>,
    read_variables: BTreeSet<String>,
    expanding: Vec<String>,
    parameters: BTreeMap<String, Ty>,
    read_parameters: BTreeSet<String>,
    scope: Vec<Binder>,
    place: Place,
    /// While an operand of a comparison is checked: the comparison, and its other operand,
    /// which a hint's rewrite of the comparison keeps (`rewrite_loads`).
    compared: Option<(&'a Expr, &'a Expr)>,
    /// While a hint's rewrite is checked (`rewrite_loads`): where the text it replaces is
    /// written, and the one text the rewrite reads in its place.
    standing_in: Option<(Span, Typed)>,
    refusal_guard: Option<Span>,
    /// Whether the expression is the content argument of `message()`, where a map
    /// comprehension may be joined (S-C-8).
    message_content: bool,
    argument_context: ArgumentContext,
    /// The receiver of the `.extract()` whose arguments are being checked.
    extract_receiver: Option<ExtractReceiver<'a>>,
    /// Whether the condition being checked is the test of a filter of spans.
    span_filter: bool,
    /// The `collect:` value, whose filter of spans Quarry names as `collect:`.
    collect_root: Option<&'a Expr>,
    captures: CaptureChecks,
    /// Whether the expression is in `condition:`, the one block a rule call is read in
    /// (S-F-25), including through the variables it reads.
    in_condition: bool,
    /// The span of `conversation:` when it can hold a built message, which has no place (S-F-24).
    built_conversation: Option<Span>,
    conversation: Option<NodeId>,
    collect: Option<NodeId>,
    /// Each `.spans()` of declared strings, by node, with its receiver as written.
    producers: std::collections::BTreeMap<NodeId, String>,
    /// Authored inference operations recorded before `as` substitution eliminates unused
    /// bindings, for `Profile::RequestBacked` checks.
    authored_model_ops: BTreeSet<String>,
    texts: BTreeSet<String>,
    transforms: BTreeSet<String>,
    /// Each lowered expression's node, by its span's byte offsets; the outermost of equal
    /// spans, which is lowered last, is kept.
    sources: BTreeMap<(usize, usize), NodeId>,
    proof: Vec<ProofNode>,
    proof_ids: HashMap<(NodeId, ProofNode), usize>,
}

type Result<T> = std::result::Result<T, LoadError>;

/// Children can be visited in dependency order or expand variables written earlier.
/// Compare only independent results, preserving the first error on ties or without locations.
fn independent<A, B>(first: Result<A>, second: Result<B>) -> Result<(A, B)> {
    match (first, second) {
        (Ok(a), Ok(b)) => Ok((a, b)),
        (Err(a), Err(b))
            if a.line.is_some() && b.line.is_some() && (b.line, b.column) < (a.line, a.column) =>
        {
            Err(b)
        }
        (Err(error), _) | (_, Err(error)) => Err(error),
    }
}

impl<'a> Checker<'a> {
    fn text(&self, span: Span) -> &str {
        self.declaration.text_of(span)
    }

    /// The error of `class` this declaration's text at `span` is at fault for.
    fn error(&self, class: ErrorClass, span: Span, detail: impl Into<String>) -> LoadError {
        LoadError::located(
            class,
            &self.declaration.name,
            &self.declaration.source,
            span.start,
            detail,
        )
    }

    fn fail(&self, span: Span, detail: impl Into<String>) -> LoadError {
        self.error(ErrorClass::Validation, span, detail)
    }

    fn fail_parse(&self, span: Span, detail: impl Into<String>) -> LoadError {
        self.error(ErrorClass::Parse, span, detail)
    }

    /// S-D-14 to S-D-21: every declared string compiles in the regex dialect, a `fullword`
    /// string's wrapped search included, and so does every regex written after `~` (S-D-28);
    /// one error lists each failing pattern in authored order. Each successful search
    /// joins `searches`.
    fn compile_patterns(
        &self,
        definitions: &[ast::StringDef],
        searches: &mut Vec<Search>,
    ) -> Result<()> {
        let mut errors = Vec::new();
        for definition in definitions {
            let Some(string) = self.strings.get(&definition.name.text) else {
                continue;
            };
            match crate::pattern::Compiled::new(string) {
                Ok(compiled) => searches.extend(compiled.searches),
                Err(failures) => {
                    for error in failures {
                        errors.push((
                            definition.span.start.offset,
                            error.code,
                            format!("  {}: {}", definition.name.text, error.message),
                        ));
                    }
                }
            }
        }
        let mut removed_capture = None;
        for root in roots(&self.declaration.syntax) {
            walk(root, &mut |expr, _| {
                if let ExprKind::Regex { pattern, .. } = &expr.kind
                    && let Some(Literal {
                        kind: LiteralKind::String(raw),
                        ..
                    }) = literal_of(pattern)
                {
                    match crate::pattern::compiled::tilde(raw_text(raw), false) {
                        Ok(search) => searches.push(search),
                        Err(error) => errors.push((
                            pattern.span.start.offset,
                            error.code,
                            format!("  ~ operand: {}", error.message),
                        )),
                    }
                } else if removed_capture.is_none() {
                    // Captures are visible across the condition, including before the bind.
                    // Reject a removed bind before its earlier reader can report it unbound.
                    removed_capture = self.removed_literal_capture(expr);
                }
            });
        }
        errors.sort_by_key(|(offset, _, _)| *offset);
        let Some(&(_, code, _)) = errors.first() else {
            return removed_capture.map_or(Ok(()), Err);
        };
        let lines: Vec<_> = errors.into_iter().map(|(_, _, line)| line).collect();
        Err(LoadError::validation(
            &self.declaration.name,
            &self.declaration.source,
            lines.join("\n"),
        )
        .with_code(code))
    }

    fn removed_literal_capture(&self, expr: &Expr) -> Option<LoadError> {
        let ExprKind::In {
            needle,
            haystack,
            capture: Some(name),
        } = &expr.kind
        else {
            return None;
        };
        let literal = literal_of(needle)?;
        if !matches!(literal.kind, LiteralKind::String(_))
            || matches!(
                literal_of(haystack).map(|literal| &literal.kind),
                Some(LiteralKind::Array(_))
            )
        {
            return None;
        }
        let pattern = self.text(literal.span);
        let text = self.text(haystack.span);
        let declared = if self.strings.get("p").is_none() {
            "$p".to_owned()
        } else {
            (1..=self.strings.names().len())
                .map(|n| format!("$p{n}"))
                .find(|name| self.strings.get(name).is_none())
                .expect("the finite set of declarations leaves a name available")
        };
        Some(self.fail(
            expr.span,
            format!(
                "substring capture with `in` was removed; declare `{declared} = {pattern}` under strings:, then write `{declared} in {text} as {}`",
                name.text
            ),
        ).with_code("pattern_operand"))
    }

    /// The arena's ids of `strings`.
    fn pattern_ids(&mut self, strings: Vec<Pattern>) -> Box<[PatternId]> {
        strings
            .into_iter()
            .map(|pattern| self.ir.intern_pattern(pattern))
            .collect()
    }

    /// A test of `strings` reading `read` of their matches in `children`.
    fn pattern_test(
        &mut self,
        strings: Vec<Pattern>,
        read: PatternRead,
        at_least: Option<AtLeast>,
        children: Vec<NodeId>,
        ty: Ty,
    ) -> Typed {
        let strings = self.pattern_ids(strings);
        self.intern(
            Op::Pattern {
                strings,
                read,
                at_least,
            },
            children,
            ty,
        )
    }

    fn intern(&mut self, op: Op, children: Vec<NodeId>, ty: Ty) -> Typed {
        let node = self.ir.intern(op, children, ty.clone());
        Typed {
            node,
            ty,
            proof: None,
        }
    }

    fn mark_proof(&mut self, mut typed: Typed, proof: ProofNode) -> Typed {
        let id = self
            .proof_ids
            .entry((typed.node, proof))
            .or_insert_with_key(|(_, proof)| {
                let at = self.proof.len();
                self.proof.push(proof.clone());
                at
            });
        typed.proof = Some(*id);
        typed
    }

    /// Preserve only authored edges where a grouped literal changes the abstract proof.
    fn intern_authored(&mut self, op: &Op, children: &[Typed], ty: Ty) -> Typed {
        let typed = self.intern(
            op.clone(),
            children.iter().map(|child| child.node).collect(),
            ty,
        );
        if children.iter().all(|child| child.proof.is_none()) {
            return typed;
        }
        let proof = if matches!(op, Op::And | Op::Or) {
            self.authored_fold(op, typed.node, children)
        } else {
            ProofNode::Fixed(
                children
                    .iter()
                    .enumerate()
                    .filter_map(|(edge, child)| Some((edge, child.proof?)))
                    .collect(),
            )
        };
        self.mark_proof(typed, proof)
    }

    fn authored_fold(&self, op: &Op, node: NodeId, children: &[Typed]) -> ProofNode {
        let edges: BTreeMap<_, _> = self
            .ir
            .node(node)
            .children
            .iter()
            .copied()
            .enumerate()
            .map(|(edge, id)| (id, edge))
            .collect();
        let mut operands = Vec::new();
        for child in children {
            let nested = self.ir.node(child.node);
            if &nested.op != op {
                operands.push(Operand::Child(edges[&child.node], child.proof));
                continue;
            }
            let edge = |position: usize| edges[&nested.children[position]];
            match child.proof.map(|at| &self.proof[at]) {
                Some(ProofNode::Fold(group)) => {
                    operands.extend(group.iter().map(|operand| match operand {
                        Operand::Child(position, proof) => Operand::Child(edge(*position), *proof),
                        Operand::Group(positions) => {
                            Operand::Group(positions.iter().map(|&pos| edge(pos)).collect())
                        }
                    }));
                }
                None => operands.extend(
                    nested
                        .children
                        .iter()
                        .map(|id| Operand::Child(edges[id], None)),
                ),
                Some(_) => return ProofNode::Binding,
            }
        }
        let mut unique = HashSet::new();
        operands.retain(|operand| unique.insert(operand.clone()));
        ProofNode::Fold(operands)
    }

    /// Records one warning per occurrence of a deprecated spelling (S-F-43): an occurrence
    /// read twice, such as a variable's at each of its reads, warns once.
    fn warn(&mut self, item: &'static str, span: Span, canonical: String) {
        assert!(
            catalog().has_deprecated_spelling(item),
            "the catalog lists the deprecated spelling {item}"
        );
        if !self.warned.insert((span.start.offset, item)) {
            return;
        }
        self.warnings.push((
            span.start.offset,
            Warning {
                rule: self.declaration.name.clone(),
                line: span.start.line,
                written: self.text(span).to_owned(),
                canonical,
                item,
            },
        ));
    }

    /// S-F-23, S-F-24: `conversation:` is messages, and the children read it, so one that
    /// reads a place needs one there.
    fn owner_conversation(&mut self, conversation: &Expr, typed: &Typed) -> Result<()> {
        if !typed.ty.is_model_input() {
            return Err(self.fail(
                conversation.span,
                format!(
                    "`{}` is {}, which a rule cannot read as its conversation. Write messages, \
                     such as a filter of `messages`",
                    self.text(conversation.span),
                    match typed.ty {
                        Ty::Bool => "a boolean".to_owned(),
                        Ty::Int | Ty::Number => "a number".to_owned(),
                        Ty::Text => "text".to_owned(),
                        ref other => other.describe(),
                    }
                ),
            ));
        }
        if contains_built(&typed.ty) {
            if let Some(child) = self
                .declaration
                .groups
                .iter()
                .flat_map(|group| match &group.kind {
                    GroupKind::Rule(member) => std::slice::from_ref(member),
                    GroupKind::Pack(members) => members.as_slice(),
                    _ => &[],
                })
                .find(|member| self.needs_place(**member))
            {
                return Err(self.fail(
                    conversation.span,
                    format!(
                        "`{}` is not text of the conversation, and '{}' reads a place in it, such as a span",
                        self.text(conversation.span),
                        self.linked.declarations[*child].name
                    ),
                ));
            }
            // The owner's own tests read the same frame.
            if let Some(rule) = self.declaration.rule()
                && reads_place(
                    std::iter::once(&rule.condition)
                        .chain(rule.variables.iter().map(|binding| &binding.value)),
                )
            {
                return Err(self.fail(
                    conversation.span,
                    not_conversation_text(self.text(conversation.span), "$name"),
                ));
            }
            self.built_conversation = Some(conversation.span);
        }
        Ok(())
    }

    fn rule_condition(&mut self, rule: &'a ast::Rule) -> Result<Typed> {
        let capture = self.capture_name(rule)?;
        if let Some(name) = capture {
            self.scope.push(Binder {
                name: name.to_owned(),
                ty: Ok(Ty::Text),
                kind: BinderKind::Capture,
                collection: None,
                value: None,
            });
        }
        self.in_condition = true;
        let condition = self.condition(&rule.condition);
        self.in_condition = false;
        if capture.is_some() {
            self.scope.pop();
        }
        let mut condition = condition?;
        if capture.is_some() {
            let used = self.ir.facts(condition.node).free.contains(&0);
            if used {
                self.check_capture_sites()?;
            }
            if !used
                && self
                    .captures
                    .sites
                    .iter()
                    .any(|site| self.is_text_slice(site.source))
            {
                // The typed condition establishes whether a read resolves to the capture,
                // including through `as` bindings. Lower the ordinary tests in their own
                // scope so their authored proof and decision nodes need no capture frame.
                self.captures.lower_as_test = true;
                self.in_condition = true;
                let lowered = self.condition(&rule.condition);
                self.in_condition = false;
                self.captures.lower_as_test = false;
                condition = lowered?;
            } else {
                condition = self.intern_authored(&Op::Exists, &[condition], Ty::Bool);
            }
        }
        Ok(condition)
    }

    fn rule_collect(&mut self, rule: &'a ast::Rule) -> Result<()> {
        if let Some(collect) = &rule.collect {
            self.collect_root = Some(collect);
            let typed = self.value(collect)?;
            if !matches!(typed.ty, Ty::List(_)) && !stands_for_places(&typed.ty) {
                // Quarry's wording.
                return Err(self.fail(
                    collect.span,
                    format!(
                        "`{}` is not a list of spans. Write `[c for c in <spans> if ...]`, or a \
                         list of spans such as `$name.spans(messages)`, `outermost(...)` or a \
                         view such as `user_messages`",
                        self.text(collect.span),
                    ),
                ));
            }
            self.collect = Some(typed.node);
        }
        Ok(())
    }

    fn rule(&mut self, rule: &'a ast::Rule) -> Result<Typed> {
        let conversation = rule.conversation.as_ref().map_or(Ok(()), |conversation| {
            let typed = self.value(conversation)?;
            self.owner_conversation(conversation, &typed)?;
            self.conversation = Some(typed.node);
            Ok(())
        });
        let ((), (condition, ())) = independent(
            conversation,
            independent(self.rule_condition(rule), self.rule_collect(rule)),
        )?;
        if let Some(span) = self.refusal_guard {
            self.check_refusal_reads(condition.node, span)?;
        }
        let unread: Vec<&str> = rule
            .parameters
            .iter()
            .map(|parameter| parameter.name.text.as_str())
            .filter(|name| !self.read_parameters.contains(*name))
            .collect();
        if !unread.is_empty() {
            return Err(self
                .fail(
                    rule.span,
                    format!("declared parameters are not used: {}", unread.join(", ")),
                )
                .with_reason("unused_parameter"));
        }
        if let Some(binding) = rule
            .variables
            .iter()
            .find(|binding| !self.read_variables.contains(&binding.name.text))
        {
            // C-71, S-F-12: a variable no expression reads fails to load.
            return Err(self
                .fail(
                    binding.span,
                    format!(
                        "variables: '{}' is declared but no expression reads it; read it or remove it",
                        binding.name.text
                    ),
                )
                .with_reason("unused_variable"));
        }
        Ok(condition)
    }

    fn check_capture_sites(&self) -> Result<()> {
        if let Some(site) = self.captures.sites.iter().find(|site| site.guarded) {
            return Err(self.fail(
                site.span,
                format!(
                    "value capture `{}` under `not` or inside `all` is not supported",
                    site.name
                ),
            ));
        }
        if let Some(site) = self.captures.sites.iter().find(|site| site.in_filter) {
            return Err(self.fail(
                site.span,
                "captures a value the rule tests later from more than one item, or in a filter",
            ));
        }
        if let Some(site) = self.captures.sites.iter().find(|site| site.built) {
            let needle = self.text(site.needle);
            let (written, hint) = if self.is_text_slice(site.source) {
                (
                    format!("({needle} in {}) as {}", self.text(site.operand), site.name),
                    "; each item of a list is searched on its own",
                )
            } else {
                (self.text(site.span).to_owned(), "")
            };
            return Err(self.fail(
                site.span,
                format!(
                    "`{written}` binds a value from text a rule builds. Bind from a field of the item, such as `{needle} in c.arguments.command as {}`{hint}",
                    site.name,
                ),
            ));
        }
        Ok(())
    }

    fn capture(
        &mut self,
        span: Span,
        needle: Span,
        operand: Span,
        name: &str,
        pattern: Pattern,
        source: NodeId,
    ) -> Typed {
        let pattern = self.ir.intern_pattern(pattern);
        if self.captures.lower_as_test {
            return self.intern(
                Op::Pattern {
                    strings: Box::new([pattern]),
                    read: PatternRead::Test,
                    at_least: None,
                },
                vec![source],
                Ty::Bool,
            );
        }
        if self.standing_in.is_none() {
            let original = self.capture_slice(source, &self.scope).unwrap_or(source);
            self.captures.sites.push(CaptureSite {
                span,
                needle,
                operand,
                name: name.to_owned(),
                built: !self.of_request(source),
                source: original,
                in_filter: self.captures.in_filter,
                guarded: self.place.negated || self.place.universal,
            });
        }
        self.intern(Op::Capture(pattern), vec![source], Ty::Bool)
    }

    /// A rule has one capture name, which it may bind at several sites (S-C-37).
    fn capture_name(&self, rule: &'a ast::Rule) -> Result<Option<&'a str>> {
        let mut binds = Vec::new();
        for root in roots_of(rule) {
            walk(root, &mut |expr, _| {
                if let ExprKind::In {
                    capture: Some(name),
                    needle,
                    ..
                } = &expr.kind
                    && matches!(needle.kind, ExprKind::StringVar(_))
                {
                    binds.push(name);
                }
            });
        }
        binds.sort_by_key(|name| name.span.start.offset);
        let Some(&first) = binds.first() else {
            return Ok(None);
        };
        if let Some(later) = binds.iter().find(|name| name.text != first.text) {
            return Err(self.fail(
                later.span,
                format!(
                    "a rule captures one value: `as {}` declares a second name after `as {}`. Use the same name or bind it in another rule",
                    later.text, first.text
                ),
            ));
        }
        Ok(Some(&first.text))
    }

    /// `expr` as a condition: a `Bool`.
    fn condition(&mut self, expr: &'a Expr) -> Result<Typed> {
        let typed = self.value(expr)?;
        self.require_bool(expr, typed)
    }

    fn require_bool(&self, expr: &Expr, typed: Typed) -> Result<Typed> {
        match &typed.ty {
            Ty::Bool => Ok(typed),
            ty if self.is_value_group(expr) => {
                let name = self.text(expr.span).to_owned();
                let _ = ty;
                Err(self.declaration.error(
                    "value_as_verdict",
                    format!(
                        "value group '{name}' is messages, not a verdict: read it where messages fit, as in `count({name}) > 0` or `conversation: {name}`"
                    ),
                ))
            }
            Ty::Int if is_len_call(expr) => Err(self.fail(
                expr.span,
                "len() returns integer and cannot be used as a bare condition",
            )),
            _ if self.span_filter => Err(self.fail(
                expr.span,
                format!(
                    "`{}` is not a test, so a filter of spans cannot keep or drop an item by it. \
                     Write a test such as `c inside S` or `$p in messages.extract(c)`",
                    self.text(expr.span)
                ),
            )),
            _ if self.ir.facts(typed.node).effect => Err(self.fail(
                expr.span,
                "a model expression must produce a boolean rule condition",
            )),
            ty => Err(self.fail(
                expr.span,
                format!(
                    "`{}` is {}, not a condition",
                    self.text(expr.span),
                    ty.describe()
                ),
            )),
        }
    }

    fn logical_operands(
        &mut self,
        operands: impl Iterator<Item = &'a Expr>,
        operator: &str,
    ) -> Result<Vec<Typed>> {
        let mut nodes = Vec::new();
        let mut result = Ok(());
        for operand in operands {
            let checked = self.logical_operand(operand, operator);
            result = independent(result, checked).map(|((), node)| nodes.push(node));
        }
        result.map(|()| nodes)
    }

    fn logical_operand(&mut self, expr: &'a Expr, operator: &str) -> Result<Typed> {
        let typed = self.value(expr)?;
        if self.argument_context == ArgumentContext::ModelMethod
            && self.message_content
            && typed.ty != Ty::Bool
        {
            return Err(self.fail(
                expr.span,
                if operator == "not" {
                    "not requires a boolean model expression".to_owned()
                } else {
                    format!("{operator} requires boolean model expressions")
                },
            ));
        }
        self.require_bool(expr, typed)
    }

    fn is_value_group(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Name(name) => {
                !self.bound(&name.text)
                    && matches!(
                        self.declaration.group(&name.text).map(|group| &group.kind),
                        Some(GroupKind::Value(_))
                    )
            }
            ExprKind::Group(inner) => self.is_value_group(inner),
            _ => false,
        }
    }

    fn bound(&self, name: &str) -> bool {
        self.scope.iter().any(|binder| binder.name == name)
    }

    /// `expr`, typed, with the node it lowered to recorded by its span.
    fn value(&mut self, expr: &'a Expr) -> Result<Typed> {
        if let Some((at, one)) = &self.standing_in
            && *at == expr.span
        {
            return Ok(one.clone());
        }
        let typed = self.lower(expr)?;
        self.sources
            .insert((expr.span.start.offset, expr.span.end.offset), typed.node);
        Ok(typed)
    }

    /// Whether `node` is a role view of the conversation (`user_messages`, ...,
    /// `tool_responses`) or a slice of one. Quarry types these as a collection of
    /// messages, not a `Messages` value: no view or conversation function is read from them.
    fn is_role_view(&self, node: NodeId) -> bool {
        let node = self.ir.node(node);
        match &node.op {
            Op::Surface(surface) => matches!(
                surface,
                Surface::UserMessages
                    | Surface::AssistantMessages
                    | Surface::SystemMessages
                    | Surface::DeveloperMessages
                    | Surface::ToolResponses
            ),
            Op::Slice(..) => self.is_role_view(node.children[0]),
            _ => false,
        }
    }

    /// Quarry reads the test of a quantifier over a messages value the rule builds,
    /// such as `(messages + messages)`, with that value as its conversation: a quantifier
    /// over a surface of the conversation inside it fails to load.
    fn conversation_inside_value(&self, collection: &Expr, source: NodeId) -> Result<()> {
        // `tools` stays the request's in every frame (S-F-24).
        let Some(surface) = self
            .surface_root(source)
            .filter(|surface| *surface != Surface::Tools)
        else {
            return Ok(());
        };
        let Some((span, value)) = self
            .scope
            .iter()
            .rev()
            .filter(|binder| matches!(binder.kind, BinderKind::Item))
            .find_map(|binder| {
                binder
                    .collection
                    .filter(|(_, node)| self.built_messages(*node))
            })
        else {
            return Ok(());
        };
        let written = self.rendered(span, value);
        Err(self.fail(
            collection.span,
            format!(
                "a condition on `{written}` reads that value as its conversation, but `{}` reads the conversation; read the value through `{written}`, or test the conversation beside it",
                surface.name()
            ),
        ))
    }

    /// The surface `node` reads, through indexes and slices.
    fn surface_root(&self, node: NodeId) -> Option<Surface> {
        let found = self.ir.node(node);
        match &found.op {
            Op::Surface(surface) => Some(*surface),
            Op::Slice(..) | Op::Index(_) => self.surface_root(found.children[0]),
            _ => None,
        }
    }

    /// Whether `node` is a messages value the rule builds by joining messages values, or a
    /// view, slice or item of one.
    fn built_messages(&self, node: NodeId) -> bool {
        let found = self.ir.node(node);
        match &found.op {
            Op::Arith(Arith::Add) => found.ty.is_model_input(),
            Op::Slice(..) | Op::Index(_) | Op::Field(_) => self.built_messages(found.children[0]),
            _ => false,
        }
    }

    /// The load error for conversation function `method` called on a value that is not
    /// `Messages`, as Quarry words it; `call` is the written call.
    fn not_messages(&self, span: Span, call: &str, method: &str) -> LoadError {
        self.fail(
            span,
            format!(
                "`{call}` calls {method}() on a value that is not Messages; call it on a split chunk, or write `{method}(...)` for the conversation"
            ),
        )
    }

    /// Whether `conversation` names no binding, variable or group, so that it is the
    /// receiver of the scanned conversation.
    fn conversation_free(&self) -> bool {
        !self.bound("conversation")
            && !self.variables.contains_key("conversation")
            && self.declaration.group("conversation").is_none()
            && !self
                .environment
                .inputs
                .keys()
                .any(|section| section.starts_with("conversation."))
    }

    /// `expr`, typed.
    #[expect(
        clippy::too_many_lines,
        reason = "one match over the forms this checks"
    )]
    fn lower(&mut self, expr: &'a Expr) -> Result<Typed> {
        match &expr.kind {
            ExprKind::Group(inner) => self.value(inner),
            ExprKind::Literal(literal) => self.literal(literal),
            ExprKind::Name(name) => self.name(expr, &name.text),
            ExprKind::Not(inner) => {
                let saved = self.place;
                self.place.negated = true;
                let operand = self.logical_operand(inner, "not");
                self.place = saved;
                Ok(self.intern_authored(&Op::Not, &[operand?], Ty::Bool))
            }
            ExprKind::And(_) => self.and(expr),
            ExprKind::Or(operands) => {
                let nodes = self.logical_operands(operands.iter(), "or")?;
                Ok(self.intern_authored(&Op::Or, &nodes, Ty::Bool))
            }
            ExprKind::Bind { value, .. } => self.value(value),
            ExprKind::Conditional {
                then,
                test,
                otherwise,
            } => self.conditional(then, test, otherwise),
            ExprKind::Compare { op, left, right } => self.compare(expr, *op, left, right),
            ExprKind::Arith { op, left, right } => self.arith(expr, *op, left, right),
            ExprKind::Flow {
                op,
                within,
                left,
                right,
            } => self.flow(*op, within.as_ref(), left, right),
            ExprKind::Contains { text, needle } => self.contains(expr, text, needle),
            ExprKind::ContainsAny { text, needles } => self.contains_any(expr, text, needles),
            ExprKind::Regex { text, pattern } => self.regex(expr, text, pattern),
            ExprKind::Matches { value, tests } => self.matches(expr, value, tests),
            ExprKind::In {
                needle,
                haystack,
                capture,
            } => self.in_(expr, needle, haystack, capture.as_ref()),
            ExprKind::Inside { inner, outer } => {
                let inner_typed = self.value(inner)?;
                let saved = self.place;
                self.place.inside_source = Some(inner.span);
                let outer_typed = self.value(outer);
                self.place = saved;
                let outer_typed = outer_typed?;
                let spans = Ty::List(Box::new(Ty::Span));
                let outer_place = outer_typed.ty == spans || stands_for_places(&outer_typed.ty);
                let ty = match &inner_typed.ty {
                    // A message or a call stands for its place, as in Quarry.
                    Ty::Span | Ty::Message(_) | Ty::ToolCall => Ty::Bool,
                    ty if *ty == spans => spans.clone(),
                    other => {
                        if !outer_place {
                            return Err(self.fail(
                                inner.span,
                                format!(
                                    "`inside` tests a span, a list of spans, a message or a call, and `{}` is {}",
                                    self.text(inner.span), other.describe()
                                ),
                            ));
                        }
                        // A field of a message or a call: the item it belongs to stands for
                        // its place, as Quarry's reason says.
                        let owner = match self.owner_of_field(inner, inner_typed.node) {
                            Some(owner) => format!(
                                ". Write the message or call it belongs to, `{} inside {}`",
                                self.text(owner),
                                self.text(outer.span)
                            ),
                            None => String::new(),
                        };
                        return Err(self.fail(
                            inner.span,
                            format!(
                                "`{}` is not a span. Write `c inside ...` where `c` is a span, a list of spans, a message or a call{owner}",
                                self.text(inner.span),
                            ),
                        ));
                    }
                };
                if !outer_place {
                    return Err(self.fail(
                        outer.span,
                        format!("`{}` is not a list of spans. Write `{} inside model(\"<alias>\").spans(messages)` or use a place of the conversation on the right", self.text(outer.span), self.text(inner.span)),
                    ));
                }
                if outer_typed.ty != spans {
                    self.require_place(outer.span, outer_typed.node, None)?;
                }
                if matches!(inner_typed.ty, Ty::Message(_) | Ty::ToolCall) {
                    self.require_place(inner.span, inner_typed.node, None)?;
                }
                Ok(self.intern(Op::Inside, vec![inner_typed.node, outer_typed.node], ty))
            }
            ExprKind::Call { name, arguments } => self.call(expr, &name.text, arguments),
            ExprKind::Postfix { base, steps } => self.postfix(expr, base, steps),
            ExprKind::StringVar(name) => Err(self.fail(
                expr.span,
                format!(
                    "`{}` alone is not a condition; test it on a text, as in `{} in m.content`",
                    name.text, name.text
                ),
            )),
            ExprKind::StringCount { name, wildcard } => {
                let strings = self.string_list(expr.span, &name.text, *wildcard)?;
                let item = self.implicit_content(expr.span)?;
                Ok(self.pattern_test(strings, PatternRead::Count, None, vec![item], Ty::Int))
            }
            ExprKind::StringPosition { name, wildcard } => {
                let strings = self.string_list(expr.span, &name.text, *wildcard)?;
                self.positions(expr.span, &name.text, *wildcard, &strings)?;
                let item = self.implicit_content(expr.span)?;
                Ok(self.pattern_test(strings, PatternRead::Position, None, vec![item], Ty::Int))
            }
            ExprKind::StringSet {
                quantifier,
                members,
            } => self.string_set(expr, quantifier, members, None),
            ExprKind::Quantified {
                quantifier,
                binder,
                collection,
                test,
            } => self.quantified(*quantifier, &binder.text, collection, test),
            ExprKind::Filter {
                item,
                binder,
                collection,
                test,
            } => {
                if item.text == binder.text {
                    self.filter(&binder.text, collection, test)
                } else {
                    let typed = self.map(expr, false)?;
                    if !typed.ty.is_model_input() {
                        return Err(self.fail(
                            expr.span,
                            "a map comprehension is a list of values: write it as the first argument of join(), or, when its values are messages, where messages go, such as a model input",
                        ));
                    }
                    Ok(typed)
                }
            }
            ExprKind::Map { .. } => {
                let typed = self.map(expr, false)?;
                if !typed.ty.is_model_input() {
                    return Err(self.fail(
                        expr.span,
                        "a map comprehension is a list of values: write it as the first argument of join(), or, when its values are messages, where messages go, such as a model input",
                    ));
                }
                Ok(typed)
            }
        }
    }

    fn literal(&mut self, literal: &Literal) -> Result<Typed> {
        match &literal.kind {
            LiteralKind::String(raw) => {
                let text =
                    decode_text(raw).map_err(|error| self.decode_error(literal.span, &error))?;
                Ok(self.intern(Op::Text(text), Vec::new(), Ty::Text))
            }
            LiteralKind::Number { raw, negative } => match number(raw, *negative) {
                Some(Number::Integer(digits)) => {
                    Ok(self.intern(Op::Int(digits), Vec::new(), Ty::Int))
                }
                Some(Number::Float(value)) => {
                    Ok(self.intern(Op::Float(value.to_bits()), Vec::new(), Ty::Number))
                }
                None => Err(self.fail_parse(literal.span, "Numeric literals must be finite")),
            },
            LiteralKind::True => Ok(self.intern(Op::Bool(true), Vec::new(), Ty::Bool)),
            LiteralKind::False => Ok(self.intern(Op::Bool(false), Vec::new(), Ty::Bool)),
            LiteralKind::Null => Ok(self.intern(Op::Null, Vec::new(), Ty::Null)),
            LiteralKind::Array(_) => {
                Err(self.fail_parse(literal.span, "a list literal is not supported here"))
            }
        }
    }

    fn decode_error(&self, span: Span, error: &DecodeError) -> LoadError {
        match error {
            DecodeError::Invalid => self.fail_parse(
                span,
                format!("Invalid escaped string literal: {}", self.text(span)),
            ),
            _ => self
                .fail(span, format!("`{}` {error}", self.text(span)))
                .with_code("pattern_operand"),
        }
    }

    fn name(&mut self, expr: &'a Expr, name: &str) -> Result<Typed> {
        if let Some(position) = self.scope.iter().rposition(|binder| binder.name == name) {
            let depth =
                u32::try_from(self.scope.len() - 1 - position).expect("binder depth fits u32");
            let ty = self.scope[position].ty.clone()?;
            return Ok(self.intern(Op::Var(depth), Vec::new(), ty));
        }
        if let Some(variable) = self.variables.get(name).copied() {
            if self.expanding.iter().any(|open| open == name) {
                return Err(self.fail_parse(
                    expr.span,
                    format!("variables: cyclic reference involving '{name}'"),
                ));
            }
            self.read_variables.insert(name.to_owned());
            self.expanding.push(name.to_owned());
            let typed = self.value(variable);
            self.expanding.pop();
            return typed;
        }
        if let Some(group) = self.declaration.group(name) {
            return match &group.kind {
                GroupKind::Rule(member) => Ok(self.intern(Op::Child(*member), Vec::new(), Ty::Bool)),
                GroupKind::Pack(_) => Err(self.declaration.error(
                    "pack_reference",
                    format!("group '{name}' imports a category, so it is several rules; write `any of ({name})` or `all of ({name})`"),
                )),
                GroupKind::Value(value) => {
                    self.value_capture(name, *value)?;
                    if self.in_condition
                        && let Some(conversation) = self.built_conversation
                        && self.needs_place(*value)
                    {
                        return Err(self.fail(
                            conversation,
                            format!(
                                "`{}` is not text of the conversation, and '{}' reads a place in it, such as a span",
                                self.text(conversation),
                                self.linked.declarations[*value].name
                            ),
                        ));
                    }
                    let view = if self.value_is_built(*value) {
                        View::Built
                    } else {
                        View::All
                    };
                    Ok(self.intern(Op::Value(*value), Vec::new(), Ty::messages(view)))
                }
                GroupKind::Call(_) => Err(self.declaration.error(
                    "call_reference",
                    format!("import '{name}' is a public rule, read as a call of messages, as in `{name}(messages)`"),
                )),
                GroupKind::Undefined => unreachable!("linking rejects an undefined import"),
            };
        }
        if let Some(surface) = Surface::named(name) {
            return Ok(self.intern(Op::Surface(surface), Vec::new(), surface.ty()));
        }
        Err(self.fail(expr.span, self.undefined_reference(name)))
    }

    fn undefined_reference(&self, name: &str) -> String {
        if self.argument_context == ArgumentContext::ModelMethod {
            format!("unsupported model-expression reference '{name}'")
        } else {
            format!("undefined reference '{name}' (not a field, element, or declared variable)")
        }
    }

    /// S-F-19: a value read where a comprehension item takes the name of a surface the value
    /// reads would read the item instead.
    fn value_capture(&self, name: &str, value: usize) -> Result<()> {
        let ast::Declaration::Value(declaration) = &self.linked.declarations[value].syntax else {
            return Ok(());
        };
        let mut captured: BTreeSet<String> = BTreeSet::new();
        walk(&declaration.value, &mut |expr, bound| {
            if let ExprKind::Name(read) = &expr.kind
                && Surface::named(&read.text).is_some()
                && !bound.contains(&read.text.as_str())
                && self
                    .scope
                    .iter()
                    .any(|binder| binder.kind == BinderKind::Item && binder.name == read.text)
            {
                captured.insert(format!("'{}'", read.text));
            }
        });
        if captured.is_empty() {
            return Ok(());
        }
        Err(self.declaration.error(
            "group_capture",
            format!(
                "reads value group '{name}' where a comprehension item named {} rebinds what the value reads; rename the item",
                captured.into_iter().collect::<Vec<_>>().join(", ")
            ),
        ))
    }

    fn and(&mut self, expr: &'a Expr) -> Result<Typed> {
        let mut flat: Vec<&'a Expr> = Vec::new();
        flatten_and(expr, &mut flat);
        // S-F-42: a name bound with `as` is in scope in every other operand of the `and`,
        // wherever it stands, so the bindings are gathered first and typed in the order
        // their values read each other.
        let mut binds: Vec<(&'a ast::Name, &'a Expr, &'a Expr)> = Vec::new();
        for operand in &flat {
            let ExprKind::Bind { value, name } = &operand.kind else {
                continue;
            };
            if binds.iter().any(|(known, _, _)| known.text == name.text) {
                return Err(self.fail(
                    operand.span,
                    format!(
                        "`as {}` names two values in one `and`; give each its own name",
                        name.text
                    ),
                ));
            }
            // A value group names messages, never a verdict, so `v as n` fails as the bare
            // `v` does, as Quarry reports it (S-F-19).
            if self.is_value_group(value) {
                let group = self.text(value.span).to_owned();
                return Err(self.declaration.error(
                    "value_as_verdict",
                    format!(
                        "value group '{group}' is messages, not a verdict: read it where messages fit, as in `count({group}) > 0` or `conversation: {group}`"
                    ),
                ));
            }
            if self.declaration.group(&name.text).is_some() {
                return Err(self.declaration.error(
                    "group_capture",
                    format!(
                        "`as {}` takes the name of an import group; rename one",
                        name.text
                    ),
                ));
            }
            binds.push((name, value, operand));
        }
        let order = self.bind_order(&binds, &flat)?;
        let scope_len = self.scope.len();
        let mut lets = Vec::new();
        let mut result = Ok(());
        for index in order {
            let (name, value, _) = binds[index];
            let typed = self.value(value);
            // A failed binding still shadows outer names. Reads propagate its real
            // diagnostic, while independent siblings retain their own scopes.
            self.scope.push(Binder {
                name: name.text.clone(),
                ty: typed
                    .as_ref()
                    .map(|value| value.ty.clone())
                    .map_err(Clone::clone),
                kind: BinderKind::As,
                collection: None,
                value: typed.as_ref().ok().map(|value| value.node),
            });
            result = independent(result, typed).map(|((), value)| lets.push(value));
        }
        let tests = flat
            .into_iter()
            .filter(|operand| !matches!(operand.kind, ExprKind::Bind { .. }));
        let operands = self.logical_operands(tests, "and");
        self.scope.truncate(scope_len);
        let ((), operands) = independent(result, operands)?;
        let mut body = match operands.as_slice() {
            [] => self.intern(Op::Bool(true), Vec::new(), Ty::Bool),
            [one] => one.clone(),
            _ => self.intern_authored(&Op::And, &operands, Ty::Bool),
        };
        // S-F-42: each read of a name is its value, innermost binding first.
        let proof_binds = !lets.is_empty()
            && (body.proof.is_some() || lets.iter().any(|value| value.proof.is_some()));
        for value in lets.into_iter().rev() {
            body.node = self.ir.instantiate(body.node, value.node);
        }
        if proof_binds {
            body = self.mark_proof(body, ProofNode::Binding);
        }
        Ok(body)
    }

    /// The order in which the values of `binds` are typed: each after the bindings its
    /// value reads, directly or through the variables it reads, in written order otherwise.
    fn bind_order(
        &self,
        binds: &[(&'a ast::Name, &'a Expr, &'a Expr)],
        operands: &[&'a Expr],
    ) -> Result<Vec<usize>> {
        let names: Vec<&str> = binds
            .iter()
            .map(|(name, _, _)| name.text.as_str())
            .collect();
        let reads: Vec<BTreeSet<usize>> = binds
            .iter()
            .map(|(_, value, _)| {
                let mut found = BTreeSet::new();
                let mut seen = BTreeSet::new();
                let mut pending = vec![(*value, BTreeSet::new())];
                while let Some((root, inherited)) = pending.pop() {
                    walk(root, &mut |expr, bound| {
                        if let ExprKind::Name(read) = &expr.kind
                            && !bound.contains(&read.text.as_str())
                            && !inherited.contains(read.text.as_str())
                        {
                            if let Some(index) = names.iter().position(|name| *name == read.text) {
                                found.insert(index);
                            } else if let Some(variable) = self.variables.get(read.text.as_str()) {
                                // A variable's free names resolve where it is read (S-F-11).
                                let mut scope = inherited.clone();
                                scope.extend(bound.iter().copied());
                                if seen.insert((read.text.as_str(), scope.clone())) {
                                    pending.push((variable, scope));
                                }
                            }
                        }
                    });
                }
                found
            })
            .collect();
        let mut order = Vec::with_capacity(binds.len());
        let mut placed = vec![false; binds.len()];
        while order.len() < binds.len() {
            let Some(next) = (0..binds.len())
                .find(|index| !placed[*index] && reads[*index].iter().all(|read| placed[*read]))
            else {
                let blocked = (0..binds.len())
                    .find(|index| !placed[*index])
                    .expect("an unplaced binding");
                let reference = reads[blocked]
                    .iter()
                    .find(|read| !placed[**read])
                    .expect("an unplaced dependency");
                let reference = python_repr(names[*reference]);
                let message = if operands
                    .iter()
                    .any(|operand| self.cycle_in_model_expression(operand, binds, &placed))
                {
                    format!("unsupported model-expression reference {reference}")
                } else {
                    format!(
                        "undefined reference {reference} (not a field, element, or declared variable)"
                    )
                };
                return Err(self.fail(binds[blocked].1.span, message));
            };
            placed[next] = true;
            order.push(next);
        }
        Ok(order)
    }

    /// On a cycle, follow aliases into each test that uses them. The oracle chooses the
    /// diagnostic when it lowers the test, so a model in another Boolean operand is irrelevant.
    fn cycle_in_model_expression(
        &self,
        expr: &'a Expr,
        binds: &[(&'a ast::Name, &'a Expr, &'a Expr)],
        placed: &[bool],
    ) -> bool {
        match &expr.kind {
            ExprKind::Group(inner) | ExprKind::Not(inner) => {
                return self.cycle_in_model_expression(inner, binds, placed);
            }
            ExprKind::And(operands) | ExprKind::Or(operands) => {
                return operands
                    .iter()
                    .any(|operand| self.cycle_in_model_expression(operand, binds, placed));
            }
            ExprKind::Flow { left, right, .. } => {
                return self.cycle_in_model_expression(left, binds, placed)
                    || self.cycle_in_model_expression(right, binds, placed);
            }
            ExprKind::Bind { .. } => return false,
            _ => {}
        }
        let mut pending = vec![expr];
        let mut seen = BTreeSet::new();
        let mut reads_cycle = false;
        let mut model_expression = false;
        while let Some(root) = pending.pop() {
            walk(root, &mut |node, bound| match &node.kind {
                ExprKind::Name(name) if !bound.contains(&name.text.as_str()) => {
                    if let Some(index) = binds
                        .iter()
                        .position(|(alias, _, _)| alias.text == name.text)
                    {
                        reads_cycle |= !placed[index];
                        if seen.insert(name.text.as_str()) {
                            pending.push(binds[index].1);
                        }
                    } else if let Some(variable) = self.variables.get(name.text.as_str())
                        && seen.insert(name.text.as_str())
                    {
                        pending.push(variable);
                    }
                }
                ExprKind::Call { name, .. } => {
                    model_expression |= matches!(
                        name.text.as_str(),
                        "model"
                            | "refused"
                            | "if_refused"
                            | "join"
                            | "union"
                            | "outermost"
                            | "extract"
                    ) || matches!(
                        self.declaration.group(&name.text).map(|group| &group.kind),
                        Some(GroupKind::Call(_))
                    );
                }
                ExprKind::Postfix { steps, .. } => {
                    model_expression |= steps.iter().any(|step| matches!(&step.kind, PostfixKind::Method { name, .. }
                        if matches!(name.text.as_str(), "spans" | "extract" | "replace" | "strip" | "transform")));
                }
                ExprKind::Conditional { .. } | ExprKind::Inside { .. } => model_expression = true,
                _ => {}
            });
            if reads_cycle && model_expression {
                return true;
            }
        }
        false
    }

    fn conditional(
        &mut self,
        then: &'a Expr,
        test: &'a Expr,
        otherwise: &'a Expr,
    ) -> Result<Typed> {
        let predicate = test;
        let (test, (then_typed, otherwise_typed)) = independent(
            self.condition(test),
            independent(self.value(then), self.value(otherwise)),
        )?;
        let ty = join(&then_typed.ty, &otherwise_typed.ty).ok_or_else(|| {
            let describe = |ty: &Ty| match ty {
                ty if ty.is_model_input() && !matches!(ty, Ty::Text) => "messages".to_owned(),
                Ty::Text => "text".to_owned(),
                ty => ty.describe(),
            };
            let yes = self.text(then.span);
            let no = self.text(otherwise.span);
            let predicate = self.text(predicate.span);
            self.fail(
                then.span,
                format!(
                    "`({yes} if ({predicate}) else {no})` is {} when `({predicate})` holds and {} otherwise. Both branches of `if ... else` have one type",
                    describe(&then_typed.ty),
                    describe(&otherwise_typed.ty)
                ),
            )
        })?;
        Ok(self.intern_authored(&Op::Cond, &[test, then_typed, otherwise_typed], ty))
    }

    fn compare(
        &mut self,
        expr: &'a Expr,
        op: CompareOp,
        left: &'a Expr,
        right: &'a Expr,
    ) -> Result<Typed> {
        if let Some(member) = self.capture_is_listed(op, left, right)? {
            return Ok(member);
        }
        let outer = self.compared.replace((expr, right));
        let a = self.value(left);
        self.compared = Some((expr, left));
        let b = self.value(right);
        self.compared = outer;
        let (a, b) = independent(a, b)?;
        if op == CompareOp::Eq(Equality::Deprecated) {
            let canonical = format!("{} == {}", self.text(left.span), self.text(right.span));
            self.warn("equality", expr.span, canonical);
        }
        let written = self.text(expr.span).to_owned();
        let left = Side {
            text: self.text(left.span).to_owned(),
            literal: literal_of(left),
            reads_variable: self.reads_variable(left),
        };
        let right = Side {
            text: self.text(right.span).to_owned(),
            literal: literal_of(right),
            reads_variable: self.reads_variable(right),
        };
        self.compare_typed(expr.span, &written, op, (&left, a), (&right, b))
    }

    /// `v == $s`, a captured value compared with a declared string, as Quarry reads it:
    /// the value equals one of the string's patterns as written, case-sensitively, whatever
    /// its modifiers. The contract is silent on it.
    fn capture_is_listed(
        &mut self,
        op: CompareOp,
        left: &'a Expr,
        right: &'a Expr,
    ) -> Result<Option<Typed>> {
        if !matches!(op, CompareOp::Eq(_)) {
            return Ok(None);
        }
        for (value, string) in [(left, right), (right, left)] {
            let ExprKind::StringVar(name) = &string.kind else {
                continue;
            };
            let ExprKind::Name(read) = &value.kind else {
                continue;
            };
            if !self
                .scope
                .iter()
                .rev()
                .find(|binder| binder.name == read.text)
                .is_some_and(|binder| binder.kind == BinderKind::Capture)
            {
                continue;
            }
            if op == CompareOp::Eq(Equality::Deprecated) {
                let canonical = format!("{} == {}", self.text(left.span), self.text(right.span));
                self.warn("equality", left.span, canonical);
            }
            let captured = self.value(value)?;
            let texts: Vec<String> = self
                .string_list(string.span, &name.text, false)?
                .into_iter()
                .flat_map(|pattern| pattern.patterns)
                .collect();
            let elements = texts
                .into_iter()
                .map(|text| self.intern(Op::Text(text), Vec::new(), Ty::Text).node)
                .collect();
            let array = self.intern(Op::Array, elements, Ty::List(Box::new(Ty::Json)));
            return Ok(Some(self.intern(
                Op::Member,
                vec![captured.node, array.node],
                Ty::Bool,
            )));
        }
        Ok(None)
    }

    /// A comparison of two typed operands, checked as S-A-9 to S-A-11 check every
    /// comparison, whatever spelling wrote it (`==`, `=` or a `matches { }` test, S-F-34);
    /// `written` is the comparison as an error quotes it.
    #[expect(
        clippy::too_many_lines,
        reason = "one match over the forms this checks"
    )]
    fn compare_typed(
        &mut self,
        span: Span,
        written: &str,
        op: CompareOp,
        (left, a): (&Side<'_>, Typed),
        (right, b): (&Side<'_>, Typed),
    ) -> Result<Typed> {
        let (ir_op, equality) = match op {
            CompareOp::Eq(_) => (Compare::Eq, true),
            CompareOp::Ne => (Compare::Ne, true),
            CompareOp::Gt => (Compare::Gt, false),
            CompareOp::Lt => (Compare::Lt, false),
            CompareOp::Ge => (Compare::Ge, false),
            CompareOp::Le => (Compare::Le, false),
        };
        if !equality
            && [&a, &b].iter().any(|operand| {
                self.completion_schema(operand.node).is_some()
                    && !matches!(operand.ty, Ty::Number | Ty::Int)
            })
        {
            return Err(self.fail(span, "ordered model comparisons require numeric operands"));
        }
        let null_test = equality && (a.ty == Ty::Null || b.ty == Ty::Null);
        for (side, typed, other, other_typed) in [(left, &a, right, &b), (right, &b, left, &a)] {
            if matches!(
                self.ir.node(typed.node).op,
                Op::Model {
                    operation: "compiler_form:model.split",
                    ..
                }
            ) {
                return Err(self.fail(
                    span,
                    format!(
                        "`{}` is a list of chunks. Check them with `any c in model(...).split(...) where ...`, `all` or `count()`, or count them with `len()`",
                        side.text
                    ),
                ));
            }
            match &typed.ty {
                Ty::Message(_)
                | Ty::ToolCall
                | Ty::ToolResponse
                | Ty::ToolDefinition
                | Ty::SectionItem(_)
                    if null_test => {}
                Ty::Message(_)
                | Ty::ToolCall
                | Ty::ToolResponse
                | Ty::ToolDefinition
                | Ty::SectionItem(_) => {
                    let detail = self.whole_item_comparison(
                        written,
                        op,
                        (side, &typed.ty),
                        (other, other_typed),
                    );
                    return Err(self.fail(span, detail));
                }
                Ty::List(item) if **item == Ty::Span => {
                    return Err(self.fail(
                        span,
                        format!(
                            "`{}` is a list of spans. Write it as `collect:`, after `inside`, or as the collection of a comprehension",
                            side.text
                        ),
                    ));
                }
                Ty::TextReference => {
                    return Err(self.fail(
                        span,
                        format!("`{written}` compares a configured text, which is read only by a model operation"),
                    ));
                }
                ty if comparable(ty) => {}
                other => {
                    return Err(self.fail(
                        span,
                        format!(
                            "`{written}` compares `{}`, which is {}",
                            side.text,
                            other.describe()
                        ),
                    ));
                }
            }
        }
        if left.literal.is_some() && right.literal.is_some() {
            return Err(self.fail(
                span,
                format!("`{written}` compares two literals, so it is constant"),
            ));
        }
        if equality {
            if let (Some(x), Some(y)) = (kind(&a.ty), kind(&b.ty))
                && x != y
                && x != Kind::Null
                && y != Kind::Null
            {
                // C-1, S-A-9: a comparison that can never hold fails to load.
                let fix = [(right, x, left), (left, y, right)].into_iter().find_map(
                    |(literal, other, field)| {
                        literal
                            .literal
                            .and_then(|literal| rewrite_literal(literal, other))
                            .map(|shown| (field.text.clone(), other, shown))
                    },
                );
                let detail = match fix {
                    Some((field, other, shown)) => format!(
                        "`{written}` can never hold: `{field}` is {}, so compare it with {}, as in `{field} == {shown}`",
                        other.describe(),
                        other.describe(),
                    ),
                    None => format!(
                        "`{written}` can never hold: it compares {} with {}",
                        a.ty.describe(),
                        b.ty.describe()
                    ),
                };
                return Err(self.fail(span, detail));
            }
            if let Some((field, capture)) = match (self.is_capture(&a), self.is_capture(&b)) {
                (false, true) if self.reads_input(&a) => Some((left, right)),
                (true, false) if self.reads_input(&b) => Some((right, left)),
                _ => None,
            } {
                // S-C-36: a capture compared with a field is a use, spelled `contains`.
                if self.captures.in_count {
                    return Err(self.fail(
                        span,
                        "a value capture inside count([...]) is not supported; use `contains` in an `any` comprehension",
                    ));
                }
                return Err(self.fail(
                    span,
                    format!(
                        "`{written}` tests a field against a value captured earlier, which only `contains` can do. Test whether the field holds it: `{} contains {}`",
                        field.text, capture.text
                    ),
                ));
            }
            if self.reads_input(&a) && self.reads_input(&b) {
                return Err(self.fail(
                    span,
                    format!(
                        "`{written}` compares two values of the request. Compare a field with a literal, or test whether one contains the other: `{} contains {}`",
                        left.text, right.text
                    ),
                ));
            }
        } else {
            for (side, typed, other) in [(left, &a, &b), (right, &b, &a)] {
                if let Some((false, field)) = self.ordered_input(typed) {
                    // An input fact's declaration is configuration (S-A-33), as Quarry
                    // reports it: decided from the declared type, so a list of strings or an
                    // object, which the checker types as JSON, is refused too.
                    let operator = match op {
                        CompareOp::Gt => ">",
                        CompareOp::Lt => "<",
                        CompareOp::Ge => ">=",
                        _ => "<=",
                    };
                    return Err(self
                        .error(
                            ErrorClass::Configuration,
                            span,
                            format!(
                                "An input fact ordered with {operator} must be declared integer or number, or a list of them; `{}` reads {field}",
                                side.text
                            ),
                        )
                        .with_field(field));
                }
                if typed.ty == Ty::Text && matches!(other.ty, Ty::Int | Ty::Number) {
                    return Err(self.fail(
                        span,
                        format!("`({written})` orders a string field against a number"),
                    ));
                }
                if !matches!(typed.ty, Ty::Int | Ty::Number | Ty::Json) {
                    return Err(self.fail(
                        span,
                        format!(
                            "`{written}` orders `{}`, which is {}; only a number, or JSON under an object field such as `c.arguments.size`, is ordered",
                            side.text,
                            typed.ty.describe()
                        ),
                    ));
                }
            }
        }
        Ok(self.intern(Op::Compare(ir_op), vec![a.node, b.node], Ty::Bool))
    }

    /// Why `written` cannot compare the whole item `side`, of type `ty`, with `other`. Under
    /// `==` or `!=` the reason ends with the comparison of the item's one text (`item_text`),
    /// the item first, when that comparison loads: `other` must be a value a comparison
    /// takes, and is kept unless it is a value of the request or a capture, which no field
    /// compares with, and is then shown as `"rm"`, as Quarry's `_whole_item_comparison`
    /// shows every value that is no literal. A value of the request that also reads a
    /// declared variable or a parameter gets none, since `"rm"` would leave that read out and
    /// the rule's only read of it may be this one (C-71). An ordered comparison gets none,
    /// since no item text is ordered.
    fn whole_item_comparison(
        &self,
        written: &str,
        op: CompareOp,
        (side, ty): (&Side<'_>, &Ty),
        (other, other_typed): (&Side<'_>, &Typed),
    ) -> String {
        let what = whole_item(ty);
        if !matches!(op, CompareOp::Eq(_) | CompareOp::Ne) {
            return format!(
                "`{written}` orders `{}`, which is {what}; only a number, or JSON under an object field such as `c.arguments.size`, is ordered",
                side.text
            );
        }
        let reads_request = self.value_reads_input(other_typed.node);
        let value = if !comparable(&other_typed.ty)
            || (reads_request && (other.reads_variable || self.reads_parameter(other_typed.node)))
        {
            // No rewrite loads: `"rm"` would leave the variable or parameter unread (C-71).
            None
        } else if reads_request || self.is_capture(other_typed) {
            Some(("\"rm\"", Some(Kind::Text)))
        } else {
            Some((other.text.as_str(), kind(&other_typed.ty)))
        };
        // A tool call's command is JSON, which equals a value of any kind.
        let rewrite = value
            .zip(self.item_text(ty))
            .filter(|((_, value_kind), (_, text_ty))| {
                *text_ty == Ty::Json || kind(text_ty) == *value_kind
            });
        match rewrite {
            Some(((value, _), (text, _))) => format!(
                "`{written}` compares {what}. Write `{}.{text} {} {value}`",
                side.text,
                pattern_op(PatternOp::Compare(op)),
            ),
            None => format!("`{written}` compares {what}. Compare one of its fields"),
        }
    }

    /// Where `expr`, lowered to `node`, writes the message or tool call whose fields it
    /// reads, such as `m` in `m.content` or `c` in `c.arguments.cmd`; `None` when `expr` is
    /// no chain of fields of one.
    fn owner_of_field(&self, expr: &Expr, node: NodeId) -> Option<Span> {
        let ExprKind::Postfix { base, steps } = &expr.kind else {
            return None;
        };
        let mut fields = 0;
        let mut id = node;
        while !matches!(self.ir.node(id).ty, Ty::Message(_) | Ty::ToolCall) {
            let found = self.ir.node(id);
            let (Op::Field(_), [child]) = (&found.op, &found.children[..]) else {
                return None;
            };
            fields += 1;
            id = *child;
        }
        let kept = steps.len().checked_sub(fields)?;
        if fields == 0
            || !steps[kept..]
                .iter()
                .all(|step| matches!(step.kind, PostfixKind::Field(_)))
        {
            return None;
        }
        Some(match kept {
            0 => base.span,
            kept => base.span.to(steps[kept - 1].span),
        })
    }

    /// The field that holds the one text of a whole item of type `ty`, which every hint that
    /// names a field of a whole item names, and the type it reads, as Quarry's
    /// `_one_text_of` chooses it: a tool call's text is its command, JSON; a message's or a
    /// tool response's its content; a tool definition's its description; and a section
    /// item's the first content field its configuration declares, which may be none. `None`
    /// for any other type.
    fn item_text(&self, ty: &Ty) -> Option<(&str, Ty)> {
        match ty {
            Ty::ToolCall => Some(("arguments.command", Ty::Json)),
            Ty::Message(_) | Ty::ToolResponse => Some(("content", Ty::Text)),
            Ty::ToolDefinition => Some(("description", Ty::Text)),
            Ty::SectionItem(section) => self
                .environment
                .inputs
                .get(section)
                .and_then(|spec| spec.content.first())
                .map(|field| (field.name.as_str(), Ty::Text)),
            _ => None,
        }
    }

    /// The one text a rewrite that cuts `written`, of type `ty` lowered to `node`, around its
    /// own spans cuts: `written` itself when it is text with a place, the one text of the
    /// whole item it is (`item_text`), or that of its last item for a list of them. `None`
    /// when no span can locate that text, as in text a rule builds, and for the tools the
    /// request offers, which no rule reads by position (KI-500).
    fn one_text(&self, written: &str, ty: &Ty, node: NodeId) -> Option<String> {
        match ty {
            Ty::Text | Ty::Json | Ty::CharWindow => {
                self.span_source(node).is_ok().then(|| written.to_owned())
            }
            Ty::List(item) if **item == Ty::ToolDefinition => None,
            Ty::List(item) => {
                let (field, _) = self.item_text(item)?;
                self.of_request(node)
                    .then(|| format!("{written}[-1].{field}"))
            }
            ty => {
                let (field, _) = self.item_text(ty)?;
                self.of_request(node).then(|| format!("{written}.{field}"))
            }
        }
    }

    /// The declared strings a hint's rewrite names as a receiver of `.spans()`: the first
    /// declared string `written` names, a string set's members included, as `$name`, or
    /// `any of ($prefix*)` for a wildcard that matches a declared string; else the first the
    /// rule declares. A name the rule does not declare is never copied, since `written` may
    /// not have been checked yet. `None` in a rule that declares none, where no rewrite of a
    /// string's spans loads.
    fn hint_string(&self, written: &[&Expr]) -> Option<String> {
        let mut found = None;
        for expr in written {
            walk(expr, &mut |inner, _| {
                if found.is_some() {
                    return;
                }
                let name = match &inner.kind {
                    ExprKind::StringVar(name) => Some((name, false)),
                    ExprKind::StringCount { name, wildcard }
                    | ExprKind::StringPosition { name, wildcard } => Some((name, *wildcard)),
                    ExprKind::StringSet { members, .. } => {
                        members.iter().find_map(|member| match member {
                            SetMember::String { name, wildcard } => Some((name, *wildcard)),
                            SetMember::Group(_) => None,
                        })
                    }
                    _ => None,
                };
                found = name.and_then(|(name, wildcard)| {
                    let bare = name.text.trim_start_matches(['$', '#', '@']);
                    if wildcard {
                        (!self.strings.prefixed(bare).is_empty())
                            .then(|| format!("any of (${bare}*)"))
                    } else {
                        self.strings.get(bare).map(|_| format!("${bare}"))
                    }
                });
            });
        }
        found.or_else(|| self.strings.names().into_iter().next())
    }

    /// The rewrite that cuts `written`, of type `ty` lowered to `node`, around its own spans
    /// in place of its `.extract()`, whose arguments `dropped` the rewrite drops
    /// (`one_text`, `hint_string`, `own_spans_cut`). `None` when no span locates its one text,
    /// the rule declares no string, or an argument holds a parameter's or a variable's only
    /// read (`keeps_reads`).
    fn own_cut(&self, written: &str, ty: &Ty, node: NodeId, dropped: &[&Expr]) -> Option<String> {
        let one = self.one_text(written, ty, node)?;
        let string = self.hint_string(dropped)?;
        let spans: Vec<Span> = dropped.iter().map(|argument| argument.span).collect();
        self.keeps_reads(&spans)
            .then(|| own_spans_cut(&one, &string))
    }

    /// `own_cut` of the `.extract()` whose arguments are being checked.
    fn extract_cut(&self) -> Option<String> {
        let receiver = self.extract_receiver.as_ref()?;
        let written: Vec<&Expr> = receiver.arguments.iter().map(argument_value).collect();
        self.own_cut(&receiver.text, &receiver.ty, receiver.node, &written)
    }

    /// The condition a hint writes over one item's text, `one`, written `written`, in place of
    /// `text`, which holds several: `form` itself when it is a test, else the comparison it
    /// stands in, such as an offset's, a count's or `len()` of spans; `None` when that
    /// condition does not load with `one` in place of `text` (`rewrite_loads`).
    fn condition_over(
        &mut self,
        form: &'a Expr,
        text: &Expr,
        written: &str,
        one: Typed,
    ) -> Option<String> {
        let around = self.rewrite_loads(form, text.span, one)?.span;
        let source = self.text(around);
        let start = text.span.start.offset - around.start.offset;
        let end = text.span.end.offset - around.start.offset;
        Some(format!("{}{written}{}", &source[..start], &source[end..]))
    }

    /// What a hint rewrites when it reads `one`, one item's text, in place of the text written
    /// at `text`, if that rewrite loads where it stands: `form`, the test of that text, when it
    /// checks as a condition with `one` in place, else the comparison `form` stands in, checked
    /// whole, so its other operand, the operators around `form` and every other read keep their
    /// checks. The one check of every rewrite of a searched text (C-490); `None` when neither
    /// loads, and while another rewrite is checked.
    fn rewrite_loads(&mut self, form: &'a Expr, text: Span, one: Typed) -> Option<&'a Expr> {
        if self.standing_in.is_some() {
            return None;
        }
        let comparison = self
            .compared
            .map(|(comparison, _)| comparison)
            .filter(|comparison| encloses(comparison.span, form.span));
        self.standing_in = Some((text, one));
        let around = match self.value(form) {
            Ok(typed) if typed.ty == Ty::Bool => Some(form),
            Ok(_) => comparison.filter(|comparison| {
                self.value(comparison)
                    .is_ok_and(|typed| typed.ty == Ty::Bool)
            }),
            Err(_) => None,
        };
        self.standing_in = None;
        around
    }

    /// The one text of an item of `items`, a whole item or a list of them, that a hint reads
    /// in place of the text written at `at` (`item_text`, `rewrite_loads`): the item's, or for
    /// a list its last item's, which a comprehension over the list reads of each item.
    fn one_item_text(&mut self, items: &Typed, at: Span) -> Option<Typed> {
        let mut current = match &items.ty {
            Ty::List(item) => self.intern(Op::Index(-1), vec![items.node], (**item).clone()),
            _ => items.clone(),
        };
        let (field, _) = self.item_text(&current.ty)?;
        let parts: Vec<String> = field.split('.').map(str::to_owned).collect();
        for part in &parts {
            current = self.field(at, at, &current, part, part).ok()?;
        }
        Some(current)
    }

    /// Whether a rewrite that drops all the texts written at `dropped` keeps a read of every
    /// parameter and variable they read, each of which a rule must read (C-71,
    /// `unused_parameter`): a read is kept only by an occurrence outside every dropped text.
    fn keeps_reads(&self, dropped: &[Span]) -> bool {
        let roots: Vec<&Expr> = match &self.declaration.syntax {
            ast::Declaration::Rule(rule) => rule
                .conversation
                .iter()
                .chain(rule.variables.iter().map(|binding| &binding.value))
                .chain([&rule.condition])
                .chain(rule.collect.iter())
                .collect(),
            ast::Declaration::Value(value) => vec![&value.value],
        };
        // Each read: what it reads, and whether a dropped text holds it.
        let mut reads: Vec<(String, bool)> = Vec::new();
        for root in roots {
            walk(root, &mut |expr, bound| {
                let read = match &expr.kind {
                    ExprKind::Postfix { base, steps } => match (&base.kind, &steps[0].kind) {
                        (ExprKind::Name(name), PostfixKind::Field(field))
                            if name.text == "params" && !bound.contains(&"params") =>
                        {
                            Some(format!("params.{}", field.text))
                        }
                        _ => None,
                    },
                    ExprKind::Name(name)
                        if self.variables.contains_key(name.text.as_str())
                            && !bound.contains(&name.text.as_str()) =>
                    {
                        Some(name.text.clone())
                    }
                    _ => None,
                };
                if let Some(read) = read {
                    let held = dropped.iter().any(|span| encloses(*span, expr.span));
                    reads.push((read, held));
                }
            });
        }
        reads
            .iter()
            .filter(|(_, held)| *held)
            .all(|(read, _)| reads.iter().any(|(other, held)| other == read && !held))
    }

    /// Whether the declared input value `typed` reads can be ordered, as Quarry's
    /// `check_ordering` decides it: a fact declared integer or number, or a list of them,
    /// read through object fields and list indexes; an item's content field or id is text.
    /// Beside it, the configuration key that declares the value read
    /// (`inputs.<section>.facts.<fact>`, with `.fields.<name>` for an object's field). `None`
    /// when `typed` reads no section item's declared value.
    fn ordered_input(&self, typed: &Typed) -> Option<(bool, String)> {
        let path = self.input_path(typed.node)?;
        let InputStep::Field(first) = *path.steps.first()? else {
            return None;
        };
        let spec = self.environment.inputs.get(path.section)?;
        if let Some(fact) = self.declared_fact(&path) {
            // A list is ordered by its items, read whole or at an index.
            let numeric = |ty: &str| matches!(ty, "integer" | "number");
            let ordered = if fact.ty == "list" {
                fact.items.as_deref().is_some_and(numeric)
            } else {
                numeric(&fact.ty)
            };
            return Some((ordered, path.configuration_field()));
        }
        if path.steps.len() != 1 {
            return None;
        }
        if first == "id" {
            Some((false, format!("inputs.{}", path.section)))
        } else if spec.content.iter().any(|field| field.name == first) {
            Some((false, format!("inputs.{}.content", path.section)))
        } else {
            None
        }
    }

    /// Check guarded reads in the lowered graph, with collection scope distinguishing calls
    /// of different items and duplicate operands visited once (S-E-22).
    fn check_refusal_reads(&self, condition: NodeId, span: Span) -> Result<()> {
        let mut seen = BTreeSet::new();
        let mut pending: Vec<_> = std::iter::once(condition)
            .chain(self.conversation)
            .chain(self.collect)
            .map(|root| (root, Vec::new(), false))
            .collect();
        while let Some((id, scope, guarded)) = pending.pop() {
            if !seen.insert((id, scope.clone(), guarded)) {
                continue;
            }
            let node = self.ir.node(id);
            if is_refusable(&node.op) && seen.contains(&(id, scope.clone(), !guarded)) {
                return Err(self.fail(
                    span,
                    "a model call read inside refused() or if_refused() is also read outside one; wrap every read of it in if_refused()",
                ));
            }
            let guard = matches!(
                node.op,
                Op::Call("compiler_form:refused" | "compiler_form:if_refused")
            );
            let binds = node.op.binds_from();
            for (index, child) in node.children.iter().enumerate() {
                let mut scope = scope.clone();
                if let Some(from) = binds.filter(|from| index >= *from) {
                    // A collection binds its items. Exists binds a witness with no collection.
                    scope.push((from > 0).then(|| node.children[0]));
                }
                pending.push((*child, scope, guarded || guard && index == 0));
            }
        }
        Ok(())
    }

    /// Whether a guard reads a score or completion, possibly through an `as` name.
    fn reads_refusable(&self, id: NodeId) -> bool {
        let mut pending = vec![(id, self.scope.len())];
        let mut seen = BTreeSet::new();
        while let Some((id, scope)) = pending.pop() {
            if !seen.insert((id, scope)) {
                continue;
            }
            let node = self.ir.node(id);
            if is_refusable(&node.op) {
                return true;
            }
            if matches!(
                node.op,
                Op::Call("compiler_form:refused" | "compiler_form:if_refused")
            ) {
                continue;
            }
            if let Op::Var(depth) = node.op {
                if let Some(index) = scope.checked_sub(depth as usize + 1)
                    && let Some(value) = self.scope[index].value
                {
                    pending.push((value, index));
                }
            } else {
                pending.extend(node.children.iter().map(|child| (*child, scope)));
            }
        }
        false
    }

    /// The configured response schema for this completion or one of its fields/items.
    fn completion_schema(&self, mut id: NodeId) -> Option<&serde_json::Value> {
        let mut path = Vec::new();
        let mut scope = self.scope.len();
        loop {
            let node = self.ir.node(id);
            match &node.op {
                Op::Var(depth) => {
                    scope = scope.checked_sub(*depth as usize + 1)?;
                    let binder = &self.scope[scope];
                    if let Some(value) = binder.value {
                        id = value;
                    } else {
                        path.push(None);
                        id = binder.collection?.1;
                    }
                }
                Op::Field(name) if name == "json" => {
                    let owner = self.ir.node(node.children[0]);
                    if let Op::Model {
                        alias,
                        operation: "compiler_form:model.complete",
                    } = &owner.op
                    {
                        let mut schema = self.environment.completion_schemas.get(alias)?;
                        for property in path.into_iter().rev() {
                            schema = match property {
                                Some(name) => schema.get("properties")?.get(name)?,
                                None => schema.get("items")?,
                            };
                        }
                        return Some(schema);
                    }
                    path.push(Some(name.as_str()));
                    id = node.children[0];
                }
                Op::Field(name) => {
                    path.push(Some(name.as_str()));
                    id = node.children[0];
                }
                Op::Index(_) => {
                    path.push(None);
                    id = node.children[0];
                }
                Op::Slice(..) | Op::Filter => id = node.children[0],
                _ => return None,
            }
        }
    }

    /// Follows field and index operations back to the declared item, through any `as` names.
    fn input_path(&self, mut id: NodeId) -> Option<InputPath<'_>> {
        let mut steps = Vec::new();
        let mut scope_end = self.scope.len();
        loop {
            let node = self.ir.node(id);
            let binder = match node.op {
                Op::Var(depth) => Some(scope_end.checked_sub(depth as usize + 1)?),
                _ => None,
            };
            if let Some(index) = binder
                && let Some(value) = self.scope[index].value
            {
                scope_end = index;
                id = value;
                continue;
            }
            if let Ty::SectionItem(section) = &node.ty {
                steps.reverse();
                return Some(InputPath {
                    section,
                    root_name: binder.map(|index| self.scope[index].name.as_str()),
                    steps,
                });
            }
            match &node.op {
                Op::Field(name) => steps.push(InputStep::Field(name)),
                Op::Index(index) => steps.push(InputStep::Index(*index)),
                _ => return None,
            }
            id = node.children[0];
        }
    }

    fn declared_fact(&self, path: &InputPath<'_>) -> Option<&Fact> {
        let spec = self.environment.inputs.get(path.section)?;
        let (InputStep::Field(first), steps) = path.steps.split_first()? else {
            return None;
        };
        let first = *first;
        let mut fact = spec.facts.get(first)?;
        for (index, step) in steps.iter().enumerate() {
            match step {
                InputStep::Field(name) => fact = fact.fields.get(*name)?,
                InputStep::Index(_) => {
                    return (fact.ty == "list" && index + 1 == steps.len()).then_some(fact);
                }
            }
        }
        Some(fact)
    }

    /// Whether `expr` reads a variable the rule declares: a name that no comprehension
    /// around it, in it or in scope binds.
    fn reads_variable(&self, expr: &Expr) -> bool {
        let mut found = false;
        walk(expr, &mut |inner, bound| {
            if let ExprKind::Name(read) = &inner.kind
                && !bound.contains(&read.text.as_str())
                && !self.scope.iter().any(|binder| binder.name == read.text)
                && self.variables.contains_key(read.text.as_str())
            {
                found = true;
            }
        });
        found
    }

    /// Whether `typed` reads the rule's captured value itself (S-C-33).
    fn is_capture(&self, typed: &Typed) -> bool {
        let Op::Var(depth) = self.ir.node(typed.node).op else {
            return false;
        };
        let depth = depth as usize;
        depth < self.scope.len()
            && self.scope[self.scope.len() - 1 - depth].kind == BinderKind::Capture
    }

    /// Whether `typed` is text or JSON that reads the conversation, a binder or a capture.
    fn reads_input(&self, typed: &Typed) -> bool {
        matches!(typed.ty, Ty::Text | Ty::Json) && self.value_reads_input(typed.node)
    }

    /// Whether the value of `node` comes from the input: a conditional's is one of its
    /// branches', whatever its test reads, so `("x" if m.role = "tool" else "y")` is a
    /// literal.
    fn value_reads_input(&self, node: NodeId) -> bool {
        let mut stack = vec![node];
        let mut seen = HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            let found = self.ir.node(id);
            if matches!(found.op, Op::Cond) {
                stack.extend(found.children[1..].iter().copied());
                continue;
            }
            let facts = self.ir.facts(id);
            if !facts.surfaces.is_empty() || !facts.free.is_empty() {
                return true;
            }
        }
        false
    }

    fn arith(
        &mut self,
        expr: &'a Expr,
        op: ArithOp,
        left: &'a Expr,
        right: &'a Expr,
    ) -> Result<Typed> {
        let (a, b) = independent(self.value(left), self.value(right))?;
        let ir_op = match op {
            ArithOp::Add => Arith::Add,
            ArithOp::Sub => Arith::Sub,
            ArithOp::Mul => Arith::Mul,
        };
        let ty = match (&a.ty, &b.ty) {
            (Ty::Int, Ty::Int) => Ty::Int,
            (Ty::Int | Ty::Number | Ty::Json, Ty::Int | Ty::Number | Ty::Json) => Ty::Number,
            (x, y) if op == ArithOp::Add && x.is_model_input() && y.is_model_input() => {
                joined_messages(x, y)
            }
            _ => {
                if op == ArithOp::Add
                    && self.argument_context == ArgumentContext::ModelMethod
                    && let Some(name) =
                        [(&a, &b), (&b, &a)]
                            .into_iter()
                            .find_map(|(text, messages)| match &self.ir.node(text.node).op {
                                Op::TextRef(name) if messages.ty.is_model_input() => Some(name),
                                _ => None,
                            })
                {
                    return Err(self.fail(
                        expr.span,
                        format!(
                            "`text_ref({})` is TextRef. Write messages on both sides of `+`",
                            serde_json::Value::String(name.clone())
                        ),
                    ));
                }
                if [a.node, b.node]
                    .iter()
                    .any(|node| self.ir.facts(*node).effect)
                {
                    return Err(self.fail(expr.span, "model arithmetic requires numeric operands"));
                }
                return Err(self.fail(
                    expr.span,
                    format!(
                        "`{}` adds {} and {}: arithmetic takes numbers, and `+` also joins two model inputs",
                        self.text(expr.span),
                        a.ty.describe(),
                        b.ty.describe()
                    ),
                ));
            }
        };
        Ok(self.intern(Op::Arith(ir_op), vec![a.node, b.node], ty))
    }

    fn flow(
        &mut self,
        op: FlowOp,
        within: Option<&ast::Number>,
        left: &'a Expr,
        right: &'a Expr,
    ) -> Result<Typed> {
        let distance = match op {
            FlowOp::RightBefore | FlowOp::RightAfter => Some(1),
            _ => within.map(|number| {
                within_distance(&number.raw).expect("the form check validates every flow bound")
            }),
        };
        let saved = self.place;
        let (first, second) = match op {
            FlowOp::Until => {
                self.place.sustained = true;
                let sustained = self.condition(left);
                self.place.sustained = saved.sustained;
                let release = self.condition(right);
                self.place = saved;
                let (sustained, release) = independent(sustained, release)?;
                self.operand(left, sustained.node, true)?;
                self.operand(right, release.node, false)?;
                return Ok(self.intern_authored(
                    &Op::Flow(Flow::Until),
                    &[sustained, release],
                    Ty::Bool,
                ));
            }
            FlowOp::Before | FlowOp::RightBefore => (left, right),
            FlowOp::After | FlowOp::RightAfter => (right, left),
        };
        if let Some(operand) = [left, right]
            .into_iter()
            .find(|operand| is_called_tools_operand(operand))
        {
            return Err(self.unknown_function_with_note(
                operand.span,
                "called_tools",
                " Write one flow per name pair and join the flows with `and`.",
            ));
        }
        let (earlier, later) = independent(self.condition(first), self.condition(second))?;
        let after = matches!(op, FlowOp::After | FlowOp::RightAfter);
        let flow = Op::Flow(Flow::Before {
            within: distance,
            written_after: after,
        });
        // A conversation function written on a messages value orders that value's events
        // (S-F-23): the flow is read in the value's frame, as Quarry reads it.
        let framed = self.flow_frame(first, &earlier, second, &later)?;
        let (earlier_node, later_node) = match framed {
            Some((_, earlier_node, later_node)) => (earlier_node, later_node),
            None => (earlier.node, later.node),
        };
        self.operand(first, earlier_node, false)?;
        self.operand(second, later_node, false)?;
        if self.same_element(earlier_node, later_node) {
            return Err(self.fail(
                first.span,
                "a flow cannot relate an element to itself: both operands read the same element; use a second comprehension variable for the other event",
            ));
        }
        Ok(if let Some((receiver, _, _)) = framed {
            let ordered = self.intern(flow, vec![earlier_node, later_node], Ty::Bool);
            self.intern(Op::Frame, vec![receiver, ordered.node], Ty::Bool)
        } else {
            self.intern_authored(&flow, &[earlier, later], Ty::Bool)
        })
    }

    fn compile_work_error(&self) -> LoadError {
        LoadError::new(
            ErrorClass::Validation,
            "compiling the rule exceeded its work budget of 5,000,000 formula-node visits: \
             the string-set count expands into too many combinations. Use fewer strings or split the rule.",
        )
        .about(&self.declaration.name, None)
        .without_code()
    }

    /// The messages value a flow's operands order, when an operand is a conversation
    /// function written on one, such as `(V).called_tool("a")`, with each operand read in
    /// that value's frame. Two values, or a value beside an operand that reads the
    /// conversation, fail to load as Quarry words it.
    fn flow_frame(
        &self,
        first: &Expr,
        earlier: &Typed,
        second: &Expr,
        later: &Typed,
    ) -> Result<Option<(NodeId, NodeId, NodeId)>> {
        let receiver = |node: NodeId| {
            let found = self.ir.node(node);
            matches!(found.op, Op::Frame).then(|| (found.children[0], found.children[1]))
        };
        let (left, right) = (receiver(earlier.node), receiver(later.node));
        let value_text = |side: &Expr| match &side.kind {
            ExprKind::Postfix { base, .. } => {
                let written = self.text(base.span);
                if matches!(base.kind, ExprKind::Arith { .. }) && !written.starts_with('(') {
                    format!("({written})")
                } else {
                    written.to_owned()
                }
            }
            _ => self.text(side.span).to_owned(),
        };
        match (left, right) {
            (None, None) => Ok(None),
            (Some((a, inner_a)), Some((b, inner_b))) => {
                if a != b {
                    let (opening, closing) = if first.span.start.offset <= second.span.start.offset
                    {
                        (first.span, second.span)
                    } else {
                        (second.span, first.span)
                    };
                    let whole = self.text(Span {
                        start: opening.start,
                        end: closing.end,
                    });
                    let (written_a, written_b) =
                        if first.span.start.offset <= second.span.start.offset {
                            (value_text(second), value_text(first))
                        } else {
                            (value_text(first), value_text(second))
                        };
                    return Err(self.fail(
                        first.span,
                        format!(
                            "`({whole})` orders events of `{written_a}` and `{written_b}`; a flow orders the events of one conversation or one messages value"
                        ),
                    ));
                }
                Ok(Some((a, inner_a, inner_b)))
            }
            (Some((value, inner)), None) | (None, Some((value, inner))) => {
                let (framed_side, other_side, other) = if left.is_some() {
                    (first, second, later)
                } else {
                    (second, first, earlier)
                };
                let reads = self.ir.facts(other.node).surfaces;
                if !reads.is_empty() && reads != SurfaceSet::of(Surface::Tools) {
                    let read = match &other_side.kind {
                        ExprKind::Call { name, .. } => format!("{}()", name.text),
                        _ => self.text(other_side.span).to_owned(),
                    };
                    let written = value_text(framed_side);
                    return Err(self.fail(
                        framed_side.span,
                        format!(
                            "a condition on `{written}` reads that value as its conversation, but `{read}` reads the conversation; read the value through `{written}`, or test the conversation beside it"
                        ),
                    ));
                }
                Ok(Some(if left.is_some() {
                    (value, inner, other.node)
                } else {
                    (value, other.node, inner)
                }))
            }
        }
    }

    /// S-C-18: a flow operand is an `or` of alternatives, each an `any` comprehension, a
    /// condition on an enclosing element, `called_tool`, `user_said` or `assistant_said`, a
    /// `tools` quantifier, or a flow; `all` only on the sustained side of `until`.
    fn operand(&self, expr: &Expr, node: NodeId, sustained: bool) -> Result<()> {
        let found = self.ir.node(node);
        let facts = self.ir.facts(node);
        let fail = |detail: &str| Err(self.fail(expr.span, detail.to_owned()));
        match &found.op {
            Op::Or => {
                for child in &found.children {
                    self.operand(expr, *child, sustained)?;
                }
                Ok(())
            }
            Op::Quantifier(Every::Any) | Op::Flow(_) | Op::Exists => Ok(()),
            Op::Call("function:called_tool" | "function:user_said" | "function:assistant_said") => {
                Ok(())
            }
            Op::Quantifier(Every::All) if sustained => Ok(()),
            Op::Quantifier(Every::All) => fail(
                "`all` cannot be a flow operand except on the sustained side of `until`; use `any` for one event",
            ),
            Op::Child(_) | Op::CallRule(_) if facts.free.is_empty() => {
                fail("a rule's verdict belongs to no event, so it is not a flow operand")
            }
            _ if !facts.free.is_empty() => {
                // A condition on an enclosing element reads it and no other event (S-C-18).
                if matches!(found.op, Op::And)
                    && found.children.iter().any(|child| self.is_event(*child))
                {
                    return fail(
                        "a flow operand is one event: an `and` of two events, such as `user_said(\"a\") and called_tool(\"b\")`, is two flows joined by `and`",
                    );
                }
                if self.holds_event(node) {
                    let element = facts
                        .free
                        .first()
                        .and_then(|depth| self.scope.len().checked_sub(1 + *depth as usize))
                        .map_or("the element", |index| self.scope[index].name.as_str());
                    return Err(self.fail(
                        expr.span,
                        format!("a boolean flow operand can only test the element `{element}`: a fact such as called_tool(...) or a comprehension inside it is an event of its own; write it as an operand alternative or beside the flow"),
                    ));
                }
                Ok(())
            }
            Op::And => fail(
                "a flow operand is one event: an `and` of two events, such as `user_said(\"a\") and called_tool(\"b\")`, is two flows joined by `and`",
            ),
            _ => fail(
                "a flow operand is one event: a condition on the enclosing element, an `any` comprehension, a fact such as called_tool(...), or a flow; a closed test belongs beside the flow",
            ),
        }
    }

    /// Whether `node` is an event alternative of its own (S-C-18): an `any` comprehension
    /// over the conversation, a flow, or a fact of the stream such as `called_tool(...)`.
    fn is_event(&self, node: NodeId) -> bool {
        let found = self.ir.node(node);
        match &found.op {
            Op::Quantifier(_) => !self.is_static(found.children[0]),
            Op::Flow(_)
            | Op::Exists
            | Op::Call("function:called_tool" | "function:user_said" | "function:assistant_said") => {
                true
            }
            _ => false,
        }
    }

    /// Whether `node`, or a part of it, is an event alternative of its own.
    fn holds_event(&self, node: NodeId) -> bool {
        let mut stack = vec![node];
        let mut seen = HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if self.is_event(id) {
                return true;
            }
            stack.extend(self.ir.node(id).children.iter().copied());
        }
        false
    }

    /// Whether `collection` is `tools`, which belongs to no event (S-C-11).
    fn is_static(&self, collection: NodeId) -> bool {
        let facts = self.ir.facts(collection);
        facts.free.is_empty()
            && !facts.surfaces.is_empty()
            && facts.surfaces == SurfaceSet::of(Surface::Tools)
    }

    /// Whether both operands are conditions on one enclosing element and nothing else.
    fn same_element(&self, a: NodeId, b: NodeId) -> bool {
        let condition = |node: NodeId| {
            let op = &self.ir.node(node).op;
            !matches!(op, Op::Quantifier(_) | Op::Flow(_) | Op::Or | Op::Call(_))
                && !self.ir.facts(node).free.is_empty()
        };
        condition(a) && condition(b) && self.ir.facts(a).free == self.ir.facts(b).free
    }

    /// The text a string test searches: a text-holding value of the conversation.
    fn searched(&mut self, form: &'a Expr, text: &'a Expr) -> Result<Typed> {
        let typed = self.value(text)?;
        self.holds_text(form, text, typed)
    }

    /// `typed`, the value of `text`, when a string test can search it.
    fn holds_text(&mut self, form: &'a Expr, text: &'a Expr, typed: Typed) -> Result<Typed> {
        if self.ir.is_tool_function_object(typed.node) {
            return Err(self.fail(
                text.span,
                format!(
                    "`{}` is not text. Search a field that holds text, such as `c.name` or `c.arguments.command`",
                    self.text(text.span),
                ),
            ));
        }
        // S-A-13: a number's or a boolean's text is searched as well.
        let holds_text = match &typed.ty {
            Ty::Text
            | Ty::Int
            | Ty::Number
            | Ty::Bool
            | Ty::Json
            | Ty::CharWindow
            | Ty::Message(_)
            | Ty::ToolCall
            | Ty::ToolResponse
            | Ty::SectionItem(_) => true,
            Ty::List(item) => matches!(
                **item,
                Ty::Message(_) | Ty::ToolCall | Ty::ToolResponse | Ty::Text | Ty::CharWindow
            ),
            _ => false,
        };
        if typed.ty == Ty::List(Box::new(Ty::ToolDefinition)) {
            return Err(self.tools_text_error(form, text, &typed));
        }
        if typed.ty == Ty::TokenWindow {
            let operand = self.text(text.span);
            return Err(self.fail(
                form.span,
                format!(
                    "a text test reads text, and `{operand}` is token IDs: test the text its tokens cover as `{operand}.chars`",
                ),
            ));
        }
        if !holds_text {
            return Err(self.fail(
                form.span,
                format!(
                    "`{}` tests `{}`, which is {}, not text",
                    self.text(form.span),
                    self.text(text.span),
                    typed.ty.describe()
                ),
            ));
        }
        let facts = self.ir.facts(typed.node);
        if facts.surfaces.is_empty() && facts.free.is_empty() && !self.reads_parameter(typed.node) {
            return Err(self.fail(
                form.span,
                format!("`({})` reads no text of the conversation. Test a field, such as `$name in messages[-1].content`", self.text(form.span)),
            ).with_code("pattern_operand"));
        }
        Ok(typed)
    }

    /// `form` searches `text`, the tools the request offers, `tools`, which hold a text each.
    /// The reason tests each tool on its own: the condition `form` stands in, written over one
    /// tool's text (`item_text`, `condition_over`), under a name no binder or variable in scope
    /// has; no rewrite when that condition does not load.
    fn tools_text_error(&mut self, form: &'a Expr, text: &Expr, tools: &Typed) -> LoadError {
        let (field, _) = self
            .item_text(&Ty::ToolDefinition)
            .expect("a tool definition has one text");
        let field = field.to_owned();
        let name = self.unbound_name(item_binder(&Ty::ToolDefinition), form);
        let condition = self
            .one_item_text(tools, text.span)
            .and_then(|one| self.condition_over(form, text, &format!("{name}.{field}"), one));
        let tools = self.text(text.span).to_owned();
        let rewrite = match condition {
            Some(condition) => format!(
                "Test each tool on its own, as in `any {name} in {tools} where {condition}`"
            ),
            None => format!("Test each tool's `{field}` on its own"),
        };
        self.fail(
            form.span,
            format!(
                "`{tools}` reads the tools the request offers as one value, which has several \
                 texts. {rewrite}"
            ),
        )
    }

    fn reads_parameter(&self, node: NodeId) -> bool {
        let mut stack = vec![node];
        let mut seen = HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            let found = self.ir.node(id);
            if matches!(found.op, Op::Param(_) | Op::Value(_) | Op::Model { .. }) {
                return true;
            }
            stack.extend(found.children.iter().copied());
        }
        false
    }

    fn contains(&mut self, expr: &'a Expr, text: &'a Expr, needle: &'a Expr) -> Result<Typed> {
        if let ExprKind::StringVar(name) = &needle.kind {
            // C-64: `T contains $s` is the deprecated spelling of `$s in T`.
            let canonical = format!("{} in {}", name.text, self.text(text.span));
            self.warn("contains-string", expr.span, canonical);
            let strings = self.string_list(needle.span, &name.text, false)?;
            let searched = self.searched(expr, text)?;
            return Ok(self.pattern_test(
                strings,
                PatternRead::Test,
                None,
                vec![searched.node],
                Ty::Bool,
            ));
        }
        // The needle first, so a hint about the text keeps a needle that loads.
        let (needle_typed, searched) = independent(self.needle(needle), self.searched(expr, text))?;
        Ok(self.intern(
            Op::Contains,
            vec![searched.node, needle_typed.node],
            Ty::Bool,
        ))
    }

    fn needle(&mut self, needle: &'a Expr) -> Result<Typed> {
        let typed = self.value(needle)?;
        match &typed.ty {
            Ty::Text | Ty::Json | Ty::Int | Ty::Number | Ty::Bool | Ty::Null | Ty::CharWindow => {
                Ok(typed)
            }
            other => Err(self.fail(
                needle.span,
                format!(
                    "`{}` is {}, and a needle is text",
                    self.text(needle.span),
                    other.describe()
                ),
            )),
        }
    }

    fn contains_any(
        &mut self,
        expr: &'a Expr,
        text: &'a Expr,
        needles: &'a Needles,
    ) -> Result<Typed> {
        match needles {
            Needles::String(name) => {
                let canonical = format!("{} in {}", name.text, self.text(text.span));
                self.warn("contains-string", expr.span, canonical);
                let strings = self.string_list(name.span, &name.text, false)?;
                let searched = self.searched(expr, text)?;
                Ok(self.pattern_test(
                    strings,
                    PatternRead::Test,
                    None,
                    vec![searched.node],
                    Ty::Bool,
                ))
            }
            Needles::Array(array) => {
                let LiteralKind::Array(items) = &array.kind else {
                    return Err(self.fail_parse(array.span, "contains_any takes a list of strings"));
                };
                // S-D-31: a literal needle list has at most 1,000 strings.
                if items.len() > 1_000 {
                    return Err(self
                        .fail(
                            array.span,
                            format!(
                                "contains_any list too large ({} items). Maximum allowed is 1000. Use a string variable instead.",
                                items.len()
                            ),
                        )
                        .with_code("pattern_operand"));
                }
                // The needles first, so a hint about the text keeps needles that load.
                let mut needles = Vec::with_capacity(items.len());
                for item in items {
                    let LiteralKind::String(raw) = &item.kind else {
                        // C-46: every needle is a string literal.
                        return Err(self
                            .fail(item.span, format!("contains_any lists `{}`, which is not a string literal; write it in quotes", self.text(item.span)))
                            .with_code("pattern_operand"));
                    };
                    needles.push(
                        decode_text(raw).map_err(|error| self.decode_error(item.span, &error))?,
                    );
                }
                let searched = self.searched(expr, text)?;
                if needles.is_empty() {
                    return Ok(self.intern(Op::Bool(false), Vec::new(), Ty::Bool));
                }
                let mut tests = Vec::with_capacity(needles.len());
                for decoded in needles {
                    let needle = self.intern(Op::Text(decoded), Vec::new(), Ty::Text);
                    tests.push(
                        self.intern(Op::Contains, vec![searched.node, needle.node], Ty::Bool)
                            .node,
                    );
                }
                Ok(if tests.len() == 1 {
                    Typed {
                        node: tests[0],
                        proof: None,
                        ty: Ty::Bool,
                    }
                } else {
                    let typed = self.intern(Op::Or, tests.clone(), Ty::Bool);
                    let children = &self.ir.node(typed.node).children;
                    let indices = tests
                        .iter()
                        .map(|id| {
                            children
                                .iter()
                                .position(|child| child == id)
                                .expect("every literal remains in the evaluator fold")
                        })
                        .collect();
                    self.mark_proof(typed, ProofNode::Fold(vec![Operand::Group(indices)]))
                })
            }
        }
    }

    fn regex(&mut self, expr: &'a Expr, text: &'a Expr, pattern: &'a Expr) -> Result<Typed> {
        // S-D-28: the operand is written in the rule, inside parentheses or not.
        let mut pattern = pattern;
        while let ExprKind::Group(inner) = &pattern.kind {
            pattern = inner;
        }
        // The patterns first, so a hint about the text keeps a pattern that loads; each with
        // its `nocase`.
        let patterns: Vec<(String, bool)> = match &pattern.kind {
            // The regex compiled with the declaration's strings (S-D-14 to S-D-21, S-D-38).
            ExprKind::Literal(Literal {
                kind: LiteralKind::String(raw),
                ..
            }) => vec![(raw_text(raw).to_owned(), false)],
            ExprKind::StringVar(name) => {
                let strings = self.string_list(pattern.span, &name.text, false)?;
                if !strings.iter().all(|string| {
                    string.regex && !string.fullword && !string.base64 && string.valid.is_none()
                }) {
                    // S-D-28: `~` takes a regex string, of which it keeps only `nocase`.
                    return Err(self
                        .fail(
                            expr.span,
                            format!("`~` reads {}'s pattern as a regex and keeps only its `nocase`. Write `{} in text`", name.text, name.text),
                        )
                        .with_code("pattern_operand"));
                }
                // `~` reads each pattern as a regex, an empty match included, with only the
                // string's `nocase` (S-D-28); the strings compiled when the rule loaded.
                strings
                    .iter()
                    .flat_map(|string| {
                        string
                            .patterns
                            .iter()
                            .map(|pattern| (pattern.clone(), string.nocase))
                    })
                    .collect()
            }
            _ => {
                return Err(self
                    .fail(
                        pattern.span,
                        format!(
                            "the right side of `~` is a regex written in the rule; `{}` is computed",
                            self.text(pattern.span)
                        ),
                    )
                    .with_code("pattern_operand"));
            }
        };
        let searched = self.searched(expr, text)?;
        let tests: Vec<NodeId> = patterns
            .into_iter()
            .map(|(pattern, nocase)| {
                self.intern(Op::Regex { pattern, nocase }, vec![searched.node], Ty::Bool)
                    .node
            })
            .collect();
        Ok(if let [test] = tests.as_slice() {
            Typed {
                node: *test,
                proof: None,
                ty: Ty::Bool,
            }
        } else {
            self.intern(Op::Or, tests, Ty::Bool)
        })
    }

    fn matches(
        &mut self,
        expr: &'a Expr,
        value: &'a Expr,
        tests: &'a [ast::PatternTest],
    ) -> Result<Typed> {
        let subject = self.value(value)?;
        let mut alternatives = Vec::with_capacity(tests.len());
        let mut canonical = Vec::with_capacity(tests.len());
        for test in tests {
            let (field, read) = match &test.subject {
                Subject::Field(name) => {
                    let written = self.text(value.span).to_owned();
                    let read = format!("{written}.{}", name.text);
                    (
                        self.field(test.span, test.span, &subject, &written, &name.text)?,
                        Side {
                            text: read,
                            literal: None,
                            reads_variable: self.reads_variable(value),
                        },
                    )
                }
                Subject::Value(inner) => (
                    self.value(inner)?,
                    Side {
                        text: self.text(inner.span).to_owned(),
                        literal: literal_of(inner),
                        reads_variable: self.reads_variable(inner),
                    },
                ),
            };
            let test_written = format!(
                "{} {} {}",
                read.text,
                pattern_op(test.op),
                self.text(test.value.span)
            );
            canonical.push(test_written.clone());
            let literal = self.literal(&test.value)?;
            // S-F-34: a deprecated `matches { }` test is checked as the comparison or
            // `contains` it stands for.
            let node = match test.op {
                PatternOp::Contains => {
                    if self.ir.is_tool_function_object(field.node) {
                        return Err(self.fail(test.span, format!("`{}` is not text. Search a field that holds text, such as `c.name` or `c.arguments.command`", read.text)));
                    }
                    self.intern(Op::Contains, vec![field.node, literal.node], Ty::Bool)
                }
                PatternOp::Compare(op) => {
                    let value = Side {
                        text: self.text(test.value.span).to_owned(),
                        literal: Some(&test.value),
                        reads_variable: false,
                    };
                    self.compare_typed(
                        test.span,
                        &test_written,
                        op,
                        (&read, field),
                        (&value, literal),
                    )?
                }
            };
            alternatives.push(node.node);
        }
        // C-62: a `matches { }` block is the item's field tests joined by `or`.
        self.warn(
            "matches-block",
            expr.span,
            format!("({})", canonical.join(" or ")),
        );
        Ok(if alternatives.len() == 1 {
            Typed {
                node: alternatives[0],
                proof: None,
                ty: Ty::Bool,
            }
        } else {
            self.intern(Op::Or, alternatives, Ty::Bool)
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one match over the operand kinds `in` reads"
    )]
    fn in_(
        &mut self,
        expr: &'a Expr,
        needle: &'a Expr,
        haystack: &'a Expr,
        capture: Option<&'a ast::Name>,
    ) -> Result<Typed> {
        if let Some(name) = capture
            && (self.place.sustained
                || ((self.place.negated || self.place.universal)
                    && !self.capture_reads_slice(haystack)))
        {
            // S-C-37: a bind reads one value for the rule. Quarry's messages.
            let detail = if self.place.sustained {
                format!(
                    "value capture `{}` on the sustained side of `until` is not supported; move the capture outside the sustained operand",
                    name.text
                )
            } else {
                format!(
                    "value capture `{}` under `not` or inside `all` is not supported",
                    name.text
                )
            };
            return Err(self.fail(expr.span, detail));
        }
        match &needle.kind {
            ExprKind::StringVar(name) => {
                let strings = self.string_list(needle.span, &name.text, false)?;
                if let Some(capture) = capture {
                    let [string] = strings.as_slice() else {
                        return Err(self.fail(expr.span, "a capture names one string"));
                    };
                    let string = string.clone();
                    let searched = self.searched(expr, haystack)?;
                    return Ok(self.capture(
                        expr.span,
                        needle.span,
                        haystack.span,
                        &capture.text,
                        string,
                        searched.node,
                    ));
                }
                let searched = self.searched(expr, haystack)?;
                return Ok(self.pattern_test(
                    strings,
                    PatternRead::Test,
                    None,
                    vec![searched.node],
                    Ty::Bool,
                ));
            }
            ExprKind::StringCount { name, wildcard }
            | ExprKind::StringPosition { name, wildcard } => {
                let read = if matches!(needle.kind, ExprKind::StringCount { .. }) {
                    PatternRead::Count
                } else {
                    PatternRead::Position
                };
                let strings = self.string_list(needle.span, &name.text, *wildcard)?;
                if read == PatternRead::Position {
                    self.positions(needle.span, &name.text, *wildcard, &strings)?;
                }
                let searched = self.searched(expr, haystack)?;
                // S-D-25: `@` reads an offset in one text, relative to the field or slice.
                if read == PatternRead::Position
                    && !self.request_text(searched.node, TextUse::Position)
                {
                    let bare = name.text.trim_start_matches(['$', '@']);
                    let star = if *wildcard { "*" } else { "" };
                    let (reads, which) = match self.ir.node(searched.node).op {
                        Op::Param(_) => ("a parameter", "a parameter"),
                        _ => ("text a rule builds", "built text"),
                    };
                    // The one text of an item in scope (`item_text`) whose offset loads
                    // there (`rewrite_loads`), so not an item of messages a rule builds: of
                    // the items the built text reads, innermost first, then of the others.
                    // A binder an inner one shadows is skipped, since its name reads the inner
                    // one there. None outside a comprehension of items, or when the text
                    // replaced holds a parameter's or a variable's only read.
                    let keeps_reads = self.keeps_reads(&[haystack.span]);
                    let scope_len = self.scope.len();
                    let depth_of = move |position: usize| scope_len - 1 - position;
                    let free = &self.ir.facts(searched.node).free;
                    let (read, other): (Vec<usize>, Vec<usize>) = (0..self.scope.len())
                        .rev()
                        .filter(|_| keeps_reads)
                        .filter(|position| {
                            let binder = &self.scope[*position];
                            binder.kind == BinderKind::Item
                                && !self.scope[position + 1..]
                                    .iter()
                                    .any(|inner| inner.name == binder.name)
                        })
                        .partition(|position| {
                            u32::try_from(depth_of(*position))
                                .is_ok_and(|depth| free.contains(&depth))
                        });
                    let such_as = read
                        .into_iter()
                        .chain(other)
                        .find_map(|position| {
                            let binder = &self.scope[position];
                            let (name, ty) = (binder.name.clone(), binder.ty.clone().ok()?);
                            let (field, _) = self.item_text(&ty)?;
                            let field = field.to_owned();
                            let depth = u32::try_from(depth_of(position)).ok()?;
                            let item = self.intern(Op::Var(depth), Vec::new(), ty);
                            let one = self.one_item_text(&item, haystack.span)?;
                            self.rewrite_loads(expr, haystack.span, one)
                                .map(|_| format!(", such as `{name}.{field}`"))
                        })
                        .unwrap_or_default();
                    return Err(self
                        .fail(
                            expr.span,
                            format!(
                                "`({})` reads {reads}. `@` is an offset in one text of the \
                                 request, which {which} is not: write `@{bare}{star} in` one \
                                 field that holds one text{such_as}",
                                self.text(expr.span)
                            ),
                        )
                        .with_code("pattern_operand"));
                }
                if read == PatternRead::Position && several_texts(&searched.ty) {
                    return Err(self.several_texts_error(expr, needle, haystack, &searched));
                }
                return Ok(self.pattern_test(strings, read, None, vec![searched.node], Ty::Int));
            }
            ExprKind::StringSet {
                quantifier,
                members,
            } => {
                return self.string_set(expr, quantifier, members, Some(haystack));
            }
            _ => {}
        }
        if matches!(haystack.kind, ExprKind::StringVar(_)) {
            return Err(self.fail(
                expr.span,
                format!(
                    "`{}` searches for text in a declared string. Write `{} in {}`",
                    self.text(expr.span),
                    self.text(haystack.span),
                    self.text(needle.span),
                ),
            ));
        }
        if let ExprKind::Literal(Literal {
            kind: LiteralKind::Array(items),
            ..
        }) = &haystack.kind
        {
            let value = self.value(needle)?;
            let mut elements = Vec::with_capacity(items.len());
            for item in items {
                if matches!(item.kind, LiteralKind::Array(_)) {
                    return Err(
                        self.fail(item.span, "the list after `in` nests a list inside a list")
                    );
                }
                elements.push(self.literal(item)?.node);
            }
            let array = self.intern(Op::Array, elements, Ty::List(Box::new(Ty::Json)));
            return Ok(self.intern(Op::Member, vec![value.node, array.node], Ty::Bool));
        }
        if let Some(name) = capture {
            return Err(self.fail(
                expr.span,
                format!(
                    "`as {}` captures a declared string's match: write `$s in T as {}`",
                    name.text, name.text
                ),
            ));
        }
        Err(self
            .fail(
                expr.span,
                format!(
                    "substring testing with `in` was removed; write `{} contains {}`",
                    self.text(haystack.span),
                    self.text(needle.span)
                ),
            )
            .with_code("pattern_operand"))
    }

    /// S-D-25: a position reads one pattern, or strings with the same modifiers.
    fn positions(&self, span: Span, name: &str, wildcard: bool, strings: &[Pattern]) -> Result<()> {
        let written = self.text(span).to_owned();
        let named = self.named_strings(span, name, wildcard)?;
        if wildcard
            && let Some((member, _)) = named
                .iter()
                .find(|(_, pattern)| pattern.patterns.len() != 1)
        {
            return Err(self
                .fail(
                    span,
                    format!("{written}: wildcard member ${member} is multi-pattern (unsupported)"),
                )
                .with_code("pattern_operand"));
        }
        let arrays = named.iter().any(|(name, _)| self.strings.is_array(name));
        if arrays || (matches!(strings, [string] if string.patterns.len() != 1)) {
            return Err(self
                .fail(span, format!("{written} needs a single-pattern string set"))
                .with_code("pattern_operand"));
        }
        let modifiers = |p: &Pattern| {
            (
                p.nocase,
                p.fullword,
                p.base64,
                p.regex,
                p.valid.clone(),
                p.before.clone(),
                p.after.clone(),
            )
        };
        if strings
            .windows(2)
            .any(|pair| modifiers(&pair[0]) != modifiers(&pair[1]))
        {
            return Err(self
                .fail(
                    span,
                    "match positions of strings with different modifiers cannot be compared",
                )
                .with_code("pattern_operand"));
        }
        Ok(())
    }

    /// S-D-25: `@s in v` of a whole item of the request or a list of them, `searched`, which
    /// holds several texts. The reason writes the comparison the offset stands in over the
    /// item's one text (`item_text`, `condition_over`): of the item as written, or of each item
    /// of the list, as in `any c in m.tool_calls where @s in c.arguments.command >= 0`; with
    /// no such comparison it names no field.
    fn several_texts_error(
        &mut self,
        expr: &'a Expr,
        needle: &Expr,
        haystack: &Expr,
        searched: &Typed,
    ) -> LoadError {
        let needle = self.text(needle.span).to_owned();
        let written = self.text(haystack.span).to_owned();
        let item = match &searched.ty {
            Ty::List(item) => (**item).clone(),
            ty => ty.clone(),
        };
        let write = self
            .item_text(&item)
            .map(|(field, _)| field.to_owned())
            .zip(self.one_item_text(searched, haystack.span))
            .and_then(|(field, one)| match &searched.ty {
                Ty::List(_) => {
                    let name = self.unbound_name(item_binder(&item), expr);
                    self.condition_over(expr, haystack, &format!("{name}.{field}"), one)
                        .map(|condition| format!("`any {name} in {written} where {condition}`"))
                }
                _ => self
                    .condition_over(expr, haystack, &format!("{written}.{field}"), one)
                    .map(|condition| format!("`{condition}`")),
            })
            .unwrap_or_else(|| format!("`{needle} in` one of its fields"));
        self.fail(
            expr.span,
            format!(
                "`{}` is an offset in one text, and a whole message or tool call has several. \
                 Write {write}",
                self.text(expr.span)
            ),
        )
        .with_code("pattern_operand")
    }

    /// `base`, or `base` with the first number from 2 that makes it a name no binder in scope,
    /// no declared variable and no name `form`'s condition writes has, for a comprehension a
    /// hint writes around that condition (`condition_over`).
    fn unbound_name(&self, base: &str, form: &Expr) -> String {
        let around = match self.compared {
            Some((comparison, _)) if encloses(comparison.span, form.span) => comparison.span,
            _ => form.span,
        };
        let written: BTreeSet<&str> = self
            .text(around)
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .collect();
        let taken = |name: &str| {
            written.contains(name)
                || self.variables.contains_key(name)
                || self.scope.iter().any(|binder| binder.name == name)
        };
        if !taken(base) {
            return base.to_owned();
        }
        // One more candidate than there are names taken, so one is free.
        let names = self.scope.len() + self.variables.len() + written.len();
        (2..=names + 2)
            .map(|index| format!("{base}{index}"))
            .find(|name| !taken(name))
            .expect("more candidates than names taken")
    }

    /// Whether `node` is text of the conversation, with a place a span can locate (S-F-24,
    /// S-F-32): text of the request (`of_request`) in a field a span names (S-D-27).
    fn has_place(&self, node: NodeId) -> bool {
        self.request_text(node, TextUse::Span)
    }

    /// Whether `node` is text of the request, not text a rule builds (S-D-25): not a literal,
    /// a parameter, a built message, a joined or cut text, or a text's slice.
    fn of_request(&self, node: NodeId) -> bool {
        self.request_text(node, TextUse::Source)
    }

    fn is_text_slice(&self, node: NodeId) -> bool {
        let node = self.ir.node(node);
        matches!(node.op, Op::Slice(..)) && matches!(node.ty, Ty::Text | Ty::Json)
    }

    fn capture_slice(&self, mut node: NodeId, mut scope: &[Binder]) -> Option<NodeId> {
        while let Op::Var(depth) = self.ir.node(node).op {
            let binder = scope.len().checked_sub(1 + depth as usize)?;
            node = scope[binder].value?;
            scope = &scope[..binder];
        }
        self.is_text_slice(node).then_some(node)
    }

    fn capture_reads_slice(&self, mut expr: &Expr) -> bool {
        while let ExprKind::Group(inner) = &expr.kind {
            expr = inner;
        }
        match &expr.kind {
            ExprKind::Postfix { steps, .. } => steps
                .last()
                .is_some_and(|step| matches!(step.kind, PostfixKind::Slice { .. })),
            ExprKind::Name(name) => self
                .scope
                .iter()
                .rposition(|binder| binder.name == name.text)
                .is_some_and(|at| {
                    self.scope[at]
                        .value
                        .is_some_and(|node| self.capture_slice(node, &self.scope[..at]).is_some())
                }),
            _ => false,
        }
    }

    /// A span needs a placed source field. A position can also read a scalar slice.
    fn request_text(&self, node: NodeId, usage: TextUse) -> bool {
        let mut memo = RequestTextMemo {
            usage,
            frame: self.conversation,
            text: HashMap::new(),
            bound: HashMap::new(),
        };
        self.selected_request_text(
            node,
            &self.scope,
            MessageSelection::default(),
            false,
            &mut memo,
        )
    }

    /// Whether private value `value` can yield a message without a conversation place (S-F-24).
    fn value_is_built(&self, value: usize) -> bool {
        let Some(root) = self.ir.declaration_root(value) else {
            return false;
        };
        let mut memo = RequestTextMemo {
            usage: TextUse::Span,
            frame: None,
            text: HashMap::new(),
            bound: HashMap::new(),
        };
        !self.selected_request_text(root, &[], MessageSelection::default(), false, &mut memo)
    }

    /// Checks the selected messages, within each selected chunk if the value holds chunks.
    #[expect(
        clippy::too_many_lines,
        reason = "one match over request-text IR operations"
    )]
    fn selected_request_text(
        &self,
        node: NodeId,
        scope: &[Binder],
        selection: MessageSelection,
        json_child: bool,
        memo: &mut RequestTextMemo,
    ) -> bool {
        let key = (
            node,
            scope.len(),
            selection,
            json_child,
            memo.frame.is_some(),
        );
        if let Some(&known) = memo.text.get(&key) {
            return known;
        }
        let found = self.ir.node(node);
        let parent = found.children.first().map(|child| &self.ir.node(*child).ty);
        let flat = matches!(parent, Some(Ty::List(item)) if matches!(**item, Ty::Message(_) | Ty::ToolResponse));
        let all = MessageSelection::default();
        let usage = memo.usage;
        let result = match &found.op {
            // A window's rendered text has no offset or span in the conversation (S-E-55).
            _ if found.ty == Ty::CharWindow || found.ty.item() == Some(&Ty::CharWindow) => false,
            Op::Surface(Surface::Tools | Surface::ToolCalls) => true,
            Op::Surface(surface) => match memo.frame {
                Some(conv) => {
                    let sel = match role_view(surface.name()) {
                        Some(role) => selection.with_role(role),
                        None => Some(selection),
                    };
                    sel.is_none_or(|sel| {
                        let saved = memo.frame.take();
                        let ok = self.selected_request_text(conv, &[], sel, json_child, memo);
                        memo.frame = saved;
                        ok
                    })
                }
                None => !contains_built(&found.ty),
            },
            Op::Array => found
                .children
                .iter()
                .all(|&child| self.selected_request_text(child, scope, all, json_child, memo)),
            Op::Model {
                operation: "compiler_form:model.trim",
                ..
            } => self.selected_request_text(
                found.children[0],
                scope,
                MessageSelection {
                    role: selection.role,
                    ..all
                },
                json_child,
                memo,
            ),
            Op::Map if found.children.len() >= 2 => {
                let mut inner = scope.to_vec();
                inner.push(Binder {
                    name: String::new(),
                    ty: Ok(Ty::Json),
                    kind: BinderKind::Item,
                    collection: None,
                    value: Some(found.children[0]),
                });
                let mut inner_memo = RequestTextMemo {
                    usage,
                    frame: memo.frame,
                    text: HashMap::new(),
                    bound: HashMap::new(),
                };
                self.selected_request_text(
                    found.children[1],
                    &inner,
                    all,
                    json_child,
                    &mut inner_memo,
                )
            }
            Op::Text(_)
            | Op::Param(_)
            | Op::Call(
                "compiler_form:join"
                | "compiler_form:sha256"
                | "compiler_form:text.extract"
                | "function:extract",
            ) => false,
            // message() supplies at most one message, with its literal role.
            Op::Call("compiler_form:message") => {
                selection.skip > 0
                    || selection.role.is_some_and(|wanted| {
                        found.children.first().is_some_and(|&role| {
                            matches!(&self.ir.node(role).op, Op::Text(name) if name != wanted)
                        })
                    })
            }
            Op::Var(depth) => {
                let Some(position) = scope.len().checked_sub(1 + *depth as usize) else {
                    return !contains_built(&found.ty);
                };
                let binder = &scope[position];
                // A captured value is the text of a match, which no span locates, as
                // Quarry's span-source checker says; it is still the request's text.
                if binder.kind == BinderKind::Capture {
                    usage != TextUse::Span
                } else if let Some(source) =
                    binder.value.or(binder.collection.map(|(_, node)| node))
                {
                    // A bound value and a quantifier's source are both written before its binder.
                    self.selected_request_text(
                        source,
                        &scope[..position],
                        selection,
                        json_child,
                        memo,
                    )
                } else {
                    !contains_built(&found.ty)
                }
            }
            // A scalar message field has local offsets even when the message was built.
            Op::Field(_)
                if usage == TextUse::Position
                    && found.ty == Ty::Text
                    && matches!(parent, Some(Ty::Message(_))) =>
            {
                true
            }
            Op::Field(name) if usage == TextUse::Span && matches!(parent, Some(Ty::Message(_))) => {
                matches!(name.as_str(), "content" | "tool_calls")
                    && self.selected_request_text(found.children[0], scope, all, json_child, memo)
            }
            Op::Field(name) if usage == TextUse::Span && matches!(parent, Some(Ty::ToolCall)) => {
                matches!(name.as_str(), "arguments" | "raw_arguments" | "response")
                    && self.selected_request_text(found.children[0], scope, all, json_child, memo)
            }
            Op::Arith(Arith::Add) if found.ty.is_model_input() => {
                let (left, other) = (found.children[0], found.children[1]);
                let mut right = selection;
                right.skip = self
                    .message_count_bound(left, scope, selection.role, &mut memo.bound)
                    .map_or(0, |size| selection.skip.saturating_sub(size));
                let lsel = selection.before_flattening(&self.ir.node(left).ty);
                let rsel = right.before_flattening(&self.ir.node(other).ty);
                self.selected_request_text(left, scope, lsel, json_child, memo)
                    && self.selected_request_text(other, scope, rsel, json_child, memo)
            }
            Op::Cond if found.ty.is_model_input() => {
                // The common type can be flat even though a branch returns a list of chunks.
                let chunks = matches!(&found.ty, Ty::List(item) if matches!(**item, Ty::List(_)));
                found.children[1..].iter().all(|&child| {
                    let branch = if chunks {
                        selection
                    } else {
                        selection.before_flattening(&self.ir.node(child).ty)
                    };
                    self.selected_request_text(child, scope, branch, json_child, memo)
                })
            }
            // S-E-48: each chunk starts with the full context. A message slice can remove
            // that prefix without changing the origins of any pieces of the input.
            Op::Model {
                operation: "compiler_form:model.split",
                ..
            } => {
                self.selected_request_text(
                    found.children[0],
                    scope,
                    MessageSelection {
                        role: selection.role,
                        ..all
                    },
                    json_child,
                    memo,
                )
                    // A chunk always has at least one input message after its context.
                    && (selection.tail == Some(1) && selection.role.is_none()
                        || found.children.get(3).is_none_or(|&child| {
                            let ctx = selection.before_flattening(&self.ir.node(child).ty);
                            self.selected_request_text(child, scope, ctx, json_child, memo)
                        }))
            }
            // A text's slice or character is a new text (S-D-27), as Quarry's checker
            // says.
            Op::Index(_) if matches!(found.ty, Ty::Text) => false,
            Op::Slice(..) if self.is_text_slice(node) => {
                usage == TextUse::Position
                    || (json_child
                        && found.ty == Ty::Json
                        && self.selected_request_text(
                            found.children[0],
                            scope,
                            selection,
                            json_child,
                            memo,
                        ))
            }
            // C-32 preserves field and index reads through a JSON array slice. The
            // selected field or element keeps its original place.
            Op::Field(_) | Op::Index(_) if parent == Some(&Ty::Json) => {
                self.selected_request_text(found.children[0], scope, selection, true, memo)
            }
            Op::Index(index) if flat => self.selected_request_text(
                found.children[0],
                scope,
                MessageSelection::indexed(*index),
                json_child,
                memo,
            ),
            Op::Slice(from, to) if flat => {
                if selection.role.is_some() {
                    MessageSelection::default()
                        .sliced(*from, *to)
                        .is_none_or(|unfiltered| {
                            self.selected_request_text(
                                found.children[0],
                                scope,
                                unfiltered,
                                json_child,
                                memo,
                            ) || self.selected_request_text(
                                found.children[0],
                                scope,
                                MessageSelection {
                                    tail: to.is_none().then_some(selection.tail).flatten(),
                                    ..selection
                                },
                                json_child,
                                memo,
                            )
                        })
                } else {
                    selection.sliced(*from, *to).is_none_or(|selected| {
                        self.selected_request_text(
                            found.children[0],
                            scope,
                            selected,
                            json_child,
                            memo,
                        )
                    })
                }
            }
            // A filter's last message can be anywhere in its source.
            Op::Filter if flat => self.selected_request_text(
                found.children[0],
                scope,
                MessageSelection {
                    tail: None,
                    ..selection
                },
                json_child,
                memo,
            ),
            Op::Transform(_)
            | Op::Call("compiler_form:messages.strip" | "compiler_form:messages.replace") => {
                let sel = selection.before_flattening(parent.expect("a receiver"));
                self.selected_request_text(found.children[0], scope, sel, json_child, memo)
            }
            Op::Field(name) if flat => {
                if name == "tool_calls" {
                    true
                } else if let Some(role) = role_view(name) {
                    selection.with_role(role).is_none_or(|sel| {
                        self.selected_request_text(found.children[0], scope, sel, json_child, memo)
                    })
                } else {
                    self.selected_request_text(
                        found.children[0],
                        scope,
                        selection,
                        json_child,
                        memo,
                    )
                }
            }
            Op::Value(value) => self.ir.declaration_root(*value).map_or_else(
                || !contains_built(&found.ty),
                |root| self.selected_request_text(root, &[], selection, json_child, memo),
            ),
            Op::Field(_) | Op::Index(_) | Op::Slice(..) | Op::Expand | Op::Filter => {
                found.children.first().is_none_or(|&child| {
                    self.selected_request_text(child, scope, selection, json_child, memo)
                })
            }
            _ => !contains_built(&found.ty),
        };
        memo.text.insert(key, result);
        result
    }

    /// Upper bound on the size of a message prefix when its construction makes one known.
    fn message_count_bound(
        &self,
        node: NodeId,
        scope: &[Binder],
        role: Option<&'static str>,
        memo: &mut HashMap<(NodeId, usize, Option<&'static str>), Option<u64>>,
    ) -> Option<u64> {
        let key = (node, scope.len(), role);
        if let Some(&known) = memo.get(&key) {
            return known;
        }
        let found = self.ir.node(node);
        let result = match found.op {
            Op::Null => Some(0),
            Op::Call("compiler_form:message") => {
                if let Some(wanted) = role
                    && found.children.first().is_some_and(
                        |&r| matches!(&self.ir.node(r).op, Op::Text(name) if name != wanted),
                    )
                {
                    Some(0)
                } else {
                    Some(1)
                }
            }
            Op::Arith(Arith::Add) if found.ty.is_model_input() => self
                .message_count_bound(found.children[0], scope, role, memo)
                .and_then(|left| {
                    self.message_count_bound(found.children[1], scope, role, memo)
                        .and_then(|right| left.checked_add(right))
                }),
            Op::Slice(..) | Op::Filter | Op::Transform(_) => {
                self.message_count_bound(found.children[0], scope, role, memo)
            }
            Op::Value(value) => self
                .ir
                .declaration_root(value)
                .and_then(|root| self.message_count_bound(root, &[], role, memo)),
            Op::Var(depth) => scope
                .len()
                .checked_sub(1 + depth as usize)
                .and_then(|position| {
                    self.message_count_bound(scope[position].value?, &scope[..position], role, memo)
                }),
            _ => None,
        };
        memo.insert(key, result);
        result
    }

    /// Whether a span can locate `node`, for both written span sources and rewrite hints.
    fn span_source(&self, node: NodeId) -> std::result::Result<(), SpanSourceError> {
        // A field of an item is text a span locates only when it is a content field or a
        // string fact (S-A-33, S-D-27), as Quarry's checker says.
        let found = self.ir.node(node);
        if let Op::Field(name) = &found.op
            && let Ty::SectionItem(section) = &self.ir.node(found.children[0]).ty
            && let Some(declared) = self.environment.inputs.get(section)
            && !declared.content.iter().any(|field| field.name == *name)
            && declared
                .facts
                .get(name)
                .is_none_or(|fact| fact.ty != "string")
        {
            return Err(SpanSourceError::SectionField);
        }
        // A span names a field of a section item (S-D-27, S-G-18).
        let item = match &found.ty {
            Ty::SectionItem(_) => true,
            Ty::List(inner) => matches!(**inner, Ty::SectionItem(_)),
            _ => false,
        };
        if !item && self.has_place(node) {
            Ok(())
        } else {
            Err(SpanSourceError::NoPlace)
        }
    }

    /// That `node`, written at `span`, has a place; `string` is the string whose spans it
    /// is read for, which the message names.
    fn require_place(&self, span: Span, node: NodeId, string: Option<&str>) -> Result<()> {
        self.span_source(node).map_err(|error| match error {
            SpanSourceError::SectionField => self.fail(
                span,
                format!(
                    "`{}` is not text: a span locates text of a content field or a string fact",
                    self.text(span)
                ),
            ),
            SpanSourceError::NoPlace => self
                .fail(
                    span,
                    not_conversation_text(&self.unplaced(span, node), string.unwrap_or("$name")),
                )
                .with_code("pattern_operand"),
        })
    }

    /// The text without a place that `node`, written at `span`, reads, as Quarry's
    /// message names it: the collection a comprehension's item comes from, or the text itself.
    fn unplaced(&self, span: Span, node: NodeId) -> String {
        let mut root = node;
        loop {
            let found = self.ir.node(root);
            match found.op {
                Op::Field(_) | Op::Index(_) | Op::Slice(..) | Op::Expand => {
                    root = found.children[0];
                }
                Op::Var(depth) => {
                    let binder = self
                        .scope
                        .len()
                        .checked_sub(1 + depth as usize)
                        .map(|index| &self.scope[index]);
                    if let Some((collection, source)) = binder.and_then(|binder| binder.collection)
                    {
                        return self.rendered(collection, source);
                    }
                    break;
                }
                _ => break,
            }
        }
        self.rendered(span, node)
    }

    /// `node`, written at `span`, as Quarry renders it: a binary operation in
    /// parentheses.
    fn rendered(&self, span: Span, node: NodeId) -> String {
        let written = self.text(span);
        if matches!(self.ir.node(node).op, Op::Arith(_)) && !written.starts_with('(') {
            format!("({written})")
        } else {
            written.to_owned()
        }
    }

    /// `$name`, or every `$name...` string for a wildcard, as declared.
    fn string_list(&self, span: Span, name: &str, wildcard: bool) -> Result<Vec<Pattern>> {
        Ok(self
            .named_strings(span, name, wildcard)?
            .into_iter()
            .map(|(_, pattern)| pattern)
            .collect())
    }

    /// The strings `$name` or `$name*` names, each with its name.
    fn named_strings(
        &self,
        span: Span,
        name: &str,
        wildcard: bool,
    ) -> Result<Vec<(String, Pattern)>> {
        let name = name.trim_start_matches(['$', '#', '@']);
        if wildcard {
            let found = self.strings.prefixed(name);
            if found.is_empty() {
                let names: Vec<String> = self
                    .strings
                    .names()
                    .iter()
                    .map(|name| python_repr(name))
                    .collect();
                return Err(self
                    .fail(
                        span,
                        format!(
                            "No variables match wildcard pattern '${name}*'. Defined variables: [{}]",
                            names.join(", ")
                        ),
                    )
                    .with_code("pattern_operand")
                    .with_deprecated_error_type("semantic"));
            }
            return Ok(found
                .into_iter()
                .map(|(name, pattern)| (name.to_owned(), pattern.clone()))
                .collect());
        }
        self.strings
            .get(name)
            .map(|pattern| vec![(name.to_owned(), pattern.clone())])
            .ok_or_else(|| {
                let names = self.strings.names();
                self.fail(
                    span,
                    format!(
                        "Undefined variable '${name}'. Defined variables: {}",
                        if names.is_empty() {
                            "none".to_owned()
                        } else {
                            names.join(", ")
                        }
                    ),
                )
                .with_code("semantic")
            })
    }

    /// The content of the innermost comprehension item, which `#s` and `@s` written alone
    /// read (S-D-24, S-D-25).
    fn implicit_content(&mut self, span: Span) -> Result<NodeId> {
        let position = self
            .scope
            .iter()
            .rposition(|binder| binder.kind == BinderKind::Item)
            .ok_or_else(|| {
                self.fail(
                    span,
                    format!(
                        "`{}` alone reads a comprehension item's content; write `{} in <text>`",
                        self.text(span),
                        self.text(span)
                    ),
                )
            })?;
        let ty = self.scope[position].ty.clone()?;
        let (field, field_ty) = match ty {
            // A tool call or a tool definition has no `content`, so it has no count or
            // position, and every comparison of one is false (S-D-24, S-D-25), as in
            // Quarry; the evaluator reads the item's missing `content` as no count.
            Ty::Message(_)
            | Ty::ToolResponse
            | Ty::SectionItem(_)
            | Ty::ToolCall
            | Ty::ToolDefinition => ("content", Ty::Text),
            _ => {
                return Err(self.fail(
                    span,
                    format!(
                        "`{}` alone reads an item's content, and a {} has none",
                        self.text(span),
                        ty.describe()
                    ),
                ));
            }
        };
        let depth = u32::try_from(self.scope.len() - 1 - position).expect("binder depth fits u32");
        let item = self.intern(Op::Var(depth), Vec::new(), ty);
        Ok(self
            .intern(Op::Field(field.into()), vec![item.node], field_ty)
            .node)
    }

    fn string_set(
        &mut self,
        expr: &'a Expr,
        quantifier: &Quantifier,
        members: &'a [SetMember],
        haystack: Option<&'a Expr>,
    ) -> Result<Typed> {
        let groups: Vec<&ast::Name> = members
            .iter()
            .filter_map(|member| match member {
                SetMember::Group(name) => Some(name),
                SetMember::String { .. } => None,
            })
            .collect();
        if !groups.is_empty() && groups.len() == members.len() && haystack.is_none() {
            return self.group_fold(quantifier, &groups);
        }
        // Each declared name counts once, even when two names declare equal strings (S-D-29).
        let mut strings = Vec::new();
        let mut seen = Vec::new();
        for member in members {
            match member {
                SetMember::String { name, wildcard } => {
                    for (name, pattern) in self.named_strings(expr.span, &name.text, *wildcard)? {
                        if !seen.contains(&name) {
                            seen.push(name);
                            strings.push(pattern);
                        }
                    }
                }
                SetMember::Group(name) => {
                    return Err(self.fail(
                        expr.span,
                        format!(
                            "`{}` names a group among strings; a string set lists `$strings`",
                            name.text
                        ),
                    ));
                }
            }
        }
        // Written alone in a comprehension, the set tests the item's content, as bare `#name`
        // and `@name` read it (S-D-24, S-D-25), as Quarry reads it.
        let searched = match haystack {
            Some(haystack) => self.searched(expr, haystack)?.node,
            None if self
                .scope
                .iter()
                .any(|binder| binder.kind == BinderKind::Item) =>
            {
                self.implicit_content(expr.span)?
            }
            None => {
                return Err(self.fail(
                    expr.span,
                    format!(
                        "`{}` tests its strings on a text: write `{} in <text>`",
                        self.text(expr.span),
                        self.text(expr.span)
                    ),
                ));
            }
        };
        let at_least = match quantifier {
            Quantifier::Any => AtLeast::Count(1),
            Quantifier::All => AtLeast::All,
            Quantifier::Count(number) => {
                // S-D-29: counts above the size of the set never match, including those
                // that exceed u64.
                let count = number.raw.parse().unwrap_or(u64::MAX);
                if count == 0 && !self.string_set_step_operand(searched) {
                    // Computed text must exist before Python compares the count. No
                    // patterns need to be searched once the text has been read.
                    let null = self.intern(Op::Null, Vec::new(), Ty::Null);
                    return Ok(self.intern(
                        Op::Compare(Compare::Ne),
                        vec![searched, null.node],
                        Ty::Bool,
                    ));
                }
                if exceeds_string_set_budget(strings.len(), count)
                    && self.string_set_step_operand(searched)
                {
                    return Err(self.compile_work_error());
                }
                AtLeast::Count(count)
            }
        };
        Ok(self.pattern_test(
            strings,
            PatternRead::Test,
            Some(at_least),
            vec![searched],
            Ty::Bool,
        ))
    }

    /// A rule step reads the item it binds, a field of that item, or a direct conversation
    /// field. Whole messages outside an item binder and expressions that compute text use
    /// Python's expression evaluator, which reads the operand before testing the threshold.
    fn string_set_step_operand(&self, node: NodeId) -> bool {
        // A window quantifier evaluates its whole condition as an expression.
        if self.scope.iter().any(|binder| {
            binder.kind == BinderKind::Item
                && matches!(binder.ty, Ok(Ty::CharWindow | Ty::TokenWindow))
        }) {
            return false;
        }
        let ty = &self.ir.node(node).ty;
        let mut root = self.ir.node(node);
        while matches!(root.op, Op::Field(_) | Op::Index(_) | Op::Expand) {
            root = self.ir.node(root.children[0]);
        }
        match root.op {
            Op::Var(depth) => {
                self.scope[self.scope.len() - 1 - depth as usize].kind == BinderKind::Item
                    && self.of_request(node)
            }
            Op::Surface(surface) => {
                surface != Surface::Tools
                    && !ty.is_model_input()
                    && !matches!(ty, Ty::ToolCall)
                    && !matches!(ty.item(), Some(Ty::ToolCall))
                    && self.of_request(node)
            }
            Op::Section(_) => matches!(root.ty, Ty::SectionItem(_)),
            _ => false,
        }
    }

    /// S-F-20: `any of`, `all of` and `N of` over groups are folds over the members' verdicts.
    fn group_fold(&mut self, quantifier: &Quantifier, groups: &[&ast::Name]) -> Result<Typed> {
        let (at_least, members) = self.declaration.resolve_fold(quantifier, groups)?;
        let verdicts: Vec<NodeId> = members
            .into_iter()
            .map(|member| self.intern(Op::Child(member), Vec::new(), Ty::Bool).node)
            .collect();
        let op = match at_least {
            AtLeast::Count(1) => Op::Or,
            AtLeast::All => Op::And,
            count @ AtLeast::Count(_) => Op::AtLeast(count),
        };
        Ok(if verdicts.len() == 1 && matches!(op, Op::Or | Op::And) {
            Typed {
                node: verdicts[0],
                proof: None,
                ty: Ty::Bool,
            }
        } else {
            self.intern(op, verdicts, Ty::Bool)
        })
    }

    fn collection(&mut self, collection: &'a Expr) -> Result<(Typed, Ty)> {
        let mut source = collection;
        while let ExprKind::Group(inner) = &source.kind {
            source = inner;
        }
        if self.conversation_free()
            && let ExprKind::Postfix { base, steps } = &source.kind
            && matches!(&base.kind, ExprKind::Name(name) if name.text == "conversation")
            && matches!(steps.as_slice(), [ast::Postfix { kind: PostfixKind::Field(field), .. }] if field.text == "messages")
        {
            return Err(self.not_a_collection(source));
        }
        if let ExprKind::Name(name) = &collection.kind
            && !self.scope.iter().any(|binder| binder.name == name.text)
            && !self.variables.contains_key(name.text.as_str())
            && self.declaration.group(&name.text).is_none()
            && Surface::named(&name.text).is_none()
        {
            return Err(self.not_a_collection(collection));
        }
        let typed = self.value(collection)?;
        match &typed.ty {
            Ty::List(item) => {
                let item = (**item).clone();
                Ok((typed, item))
            }
            Ty::Message(_) | Ty::ToolResponse | Ty::SectionItem(_) => {
                let item = typed.ty.clone();
                Ok((typed, item))
            }
            _ => Err(self.not_a_collection(collection)),
        }
    }

    /// Quarry's message for a quantifier over what is not a collection, naming the
    /// surface the author most likely meant: for `x.f`, `x_f` or `f` when it is a surface,
    /// otherwise the surface closest to a bare name.
    fn not_a_collection(&self, collection: &Expr) -> LoadError {
        if self.collect_root.is_some() {
            return self.fail(
                collection.span,
                format!("`{}` is not a list of spans", self.text(collection.span)),
            );
        }
        let surfaces = || Surface::ALL.into_iter().map(Surface::name);
        let surface = match &collection.kind {
            ExprKind::Name(name) => close_matches_within(&name.text, surfaces(), 6)
                .first()
                .copied(),
            ExprKind::Postfix { base, steps } => {
                match (&base.kind, steps.last().map(|step| &step.kind)) {
                    (ExprKind::Name(base), Some(PostfixKind::Field(field))) => {
                        [format!("{}_{}", base.text, field.text), field.text.clone()]
                            .into_iter()
                            .find_map(|candidate| Surface::named(&candidate).map(Surface::name))
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        self.fail(
            collection.span,
            format!(
                "`{}` is not a collection a quantifier can range over. Write `any m in {} where ...`; a quantifier ranges over a conversation surface such as `messages`, `user_messages`, `assistant_messages` or `tool_calls`",
                self.text(collection.span),
                surface.unwrap_or("<surface>")
            ),
        )
    }

    fn quantified(
        &mut self,
        quantifier: ast::Every,
        binder: &str,
        collection: &'a Expr,
        test: &'a Expr,
    ) -> Result<Typed> {
        let (source, item) = self.collection(collection)?;
        self.conversation_inside_value(collection, source.node)?;
        self.scope.push(Binder {
            name: binder.to_owned(),
            ty: Ok(item),
            kind: BinderKind::Item,
            collection: Some((collection.span, source.node)),
            value: None,
        });
        let saved = self.place;
        let span_filter = std::mem::replace(&mut self.span_filter, false);
        if quantifier == ast::Every::All {
            self.place.universal = true;
        }
        let body = self.condition(test);
        self.place = saved;
        self.span_filter = span_filter;
        self.scope.pop();
        let body = body?;
        let every = match quantifier {
            ast::Every::Any => Every::Any,
            ast::Every::All => Every::All,
        };
        Ok(self.intern_authored(&Op::Quantifier(every), &[source, body], Ty::Bool))
    }

    fn filter(&mut self, binder: &str, collection: &'a Expr, test: &'a Expr) -> Result<Typed> {
        let (source, item) = self.collection(collection)?;
        let span_filter = std::mem::replace(&mut self.span_filter, item == Ty::Span);
        self.scope.push(Binder {
            name: binder.to_owned(),
            ty: Ok(item),
            kind: BinderKind::Item,
            collection: Some((collection.span, source.node)),
            value: None,
        });
        let in_filter = std::mem::replace(&mut self.captures.in_filter, true);
        let body = self.condition(test);
        self.captures.in_filter = in_filter;
        self.scope.pop();
        self.span_filter = span_filter;
        let body = body?;
        let ty = source.ty.clone();
        Ok(self.intern_authored(&Op::Filter, &[source, body], ty))
    }

    /// `[value for binder in collection if filter]`, read where a list of its values fits:
    /// the first argument of `join()`.
    fn map(&mut self, expr: &'a Expr, model_text: bool) -> Result<Typed> {
        let (value, binder, collection, filter) = match &expr.kind {
            ExprKind::Map {
                value,
                binder,
                collection,
                filter,
            } => (&**value, &binder.text, &**collection, filter.as_deref()),
            ExprKind::Filter {
                item,
                binder,
                collection,
                test,
            } => {
                return self.map_named(expr, &item.text, &binder.text, collection, test);
            }
            _ => return self.value(expr),
        };
        let (source, item) = self.collection(collection)?;
        self.scope.push(Binder {
            name: binder.clone(),
            ty: Ok(item),
            kind: BinderKind::Item,
            collection: Some((collection.span, source.node)),
            value: None,
        });
        let span_filter = std::mem::replace(&mut self.span_filter, false);
        let value = self.value(value).map(|typed| {
            if model_text {
                self.whole_argument_text(typed)
            } else {
                typed
            }
        });
        let test = match filter {
            Some(filter) => self.map_condition(filter),
            None => Ok(self.intern(Op::Bool(true), Vec::new(), Ty::Bool)),
        };
        let result = independent(value, test);
        self.span_filter = span_filter;
        self.scope.pop();
        let (typed, test) = result?;
        Ok(self.intern(
            Op::Map,
            vec![source.node, typed.node, test.node],
            map_type(&typed.ty),
        ))
    }

    /// A message reads all of a call's arguments as written. Field access still decodes them.
    fn whole_argument_text(&mut self, typed: Typed) -> Typed {
        let field = self.ir.node(typed.node);
        if matches!(&field.op, Op::Field(name) if name == "arguments")
            && let Some(&call) = field.children.first()
            && self.ir.node(call).ty == Ty::ToolCall
        {
            return self.intern(Op::Field("raw_arguments".to_owned()), vec![call], Ty::Text);
        }
        typed
    }

    fn map_named(
        &mut self,
        expr: &'a Expr,
        item: &str,
        binder: &str,
        collection: &'a Expr,
        test: &'a Expr,
    ) -> Result<Typed> {
        let (source, element) = self.collection(collection)?;
        if element == Ty::Span {
            let place = if self
                .collect_root
                .is_some_and(|root| std::ptr::eq(root, expr))
            {
                "collect:"
            } else {
                "a filter of spans"
            };
            return Err(self.fail(
                expr.span,
                format!(
                    "{place} must use the same item name before and after 'for': \
                     `[{item} for {binder} in ...]` builds new items, and a filter keeps its \
                     items. Write `[{binder} for {binder} in ... if ...]`"
                ),
            ));
        }
        self.scope.push(Binder {
            name: binder.to_owned(),
            ty: Ok(element),
            kind: BinderKind::Item,
            collection: Some((collection.span, source.node)),
            value: None,
        });
        let result = (|| {
            let value = self.name(collection, item)?;
            let test = self.map_condition(test)?;
            Ok::<_, LoadError>((value, test))
        })();
        self.scope.pop();
        let (value, test) = result?;
        Ok(self.intern(
            Op::Map,
            vec![source.node, value.node, test.node],
            map_type(&value.ty),
        ))
    }

    fn map_condition(&mut self, expr: &'a Expr) -> Result<Typed> {
        let typed = self.value(expr)?;
        if typed.ty == Ty::Bool {
            Ok(typed)
        } else {
            Err(self.fail(expr.span, "a map comprehension filter must be a condition"))
        }
    }

    fn call(&mut self, expr: &'a Expr, name: &str, arguments: &'a [Argument]) -> Result<Typed> {
        if !self.bound(name)
            && let Some(group) = self.declaration.group(name)
        {
            return self.rule_call(expr, name, &group.kind.clone(), arguments);
        }
        if VERSION_1_FUNCTIONS.contains(&name)
            || (catalog().function(name).is_none() && catalog().rejected_call(name).is_some())
        {
            return Err(self.unknown_function(expr.span, name));
        }
        let Some(item) = call_target(name) else {
            return Err(self.unknown_function(expr.span, name));
        };
        if item.id == "compiler_form:trim" {
            // `argument` checks a trim written where it may stand; one reached here is not
            // (S-F-32).
            return Err(self.fail(expr.span, TRIM_PLACEMENT));
        }
        self.callable(expr, item, None, arguments)
    }

    /// An unknown call, with Python's guidance (`_unknown_function_guidance`): the catalog's
    /// rejected spellings of the name, an operator keyword written as a call, or the names
    /// spelled close to it.
    fn unknown_function(&self, span: Span, name: &str) -> LoadError {
        self.unknown_function_with_note(span, name, "")
    }

    fn unknown_function_with_note(&self, span: Span, name: &str, note: &str) -> LoadError {
        let rejected: Vec<&RejectedSpelling> = catalog().rejected_calls(name).collect();
        let (hint, guidance) = if !rejected.is_empty() {
            let mut sentence = rejection_guidance(&rejected);
            let operations: BTreeSet<&str> = rejected
                .iter()
                .filter_map(|record| record.replacement.as_deref())
                .flat_map(model_operations)
                .collect();
            if !operations.is_empty() {
                sentence.push_str(&self.model_alias_clause(&operations));
            }
            (
                format!(". {sentence}."),
                Some(Guidance::rejected(&rejected)),
            )
        } else if catalog().is_token(name) {
            (
                format!(
                    ". `{name}` is an operator keyword, not a function; write it without \
                     parentheses."
                ),
                Some(Guidance::OperatorKeyword(name.to_owned())),
            )
        } else {
            let close = close_matches(name, catalog().callable_and_surface_names());
            if close.is_empty() {
                (String::new(), None)
            } else {
                let names: Vec<String> = close.iter().map(|known| format!("`{known}`")).collect();
                (
                    format!(". Did you mean {}?", names.join(" or ")),
                    Some(Guidance::Suggestions(
                        close.iter().map(|known| (*known).to_owned()).collect(),
                    )),
                )
            }
        };
        let error = self
            .fail(span, format!("uses unknown function '{name}'{hint}{note}"))
            .with_unknown_function(name);
        match guidance {
            Some(guidance) => error.with_guidance(guidance),
            None => error,
        }
    }

    /// The clause naming the configured aliases that serve every one of `operations`, or
    /// where to configure one (Python's `_model_alias_clause`).
    fn model_alias_clause(&self, operations: &BTreeSet<&str>) -> String {
        let calls: Vec<String> = operations
            .iter()
            .map(|operation| format!("`.{operation}()`"))
            .collect();
        let calls = calls.join(" and ");
        let aliases: Vec<String> = self
            .environment
            .models
            .iter()
            .filter(|(_, model)| {
                operations
                    .iter()
                    .all(|operation| model.operations.contains(*operation))
            })
            .map(|(alias, _)| format!("`{alias}`"))
            .collect();
        if aliases.is_empty() {
            format!(", with a model alias that serves {calls} configured under `models:`")
        } else {
            format!(
                ", with a configured model alias that serves {calls} ({})",
                aliases.join(", ")
            )
        }
    }

    /// S-F-25: `group(x)` calls a public rule over one messages value.
    fn rule_call(
        &mut self,
        _expr: &'a Expr,
        name: &str,
        kind: &GroupKind,
        arguments: &'a [Argument],
    ) -> Result<Typed> {
        if matches!(kind, GroupKind::Call(_)) && !self.in_condition {
            return Err(self.declaration.error(
                "call_placement",
                format!("`{name}(...)` reads a public rule; call it in `condition:`"),
            ));
        }
        let GroupKind::Call(target) = kind else {
            let what = if matches!(kind, GroupKind::Value(_)) {
                "a value"
            } else {
                "a private rule"
            };
            return Err(self.declaration.error(
                "call_reference",
                format!("`{name}` names {what}, which is read as `{name}`, not called"),
            ));
        };
        let [Argument::Positional(argument)] = arguments else {
            return Err(self.declaration.error(
                "call_arguments",
                format!("`{name}(...)` takes one messages value, such as `{name}(messages)`"),
            ));
        };
        let typed = self.value(argument)?;
        if !typed.ty.is_model_input() {
            return Err(self.declaration.error(
                "call_arguments",
                format!(
                    "`{name}(...)` takes one messages value, and `{}` is {}",
                    self.text(argument.span),
                    typed.ty.describe()
                ),
            ));
        }
        let item = match &typed.ty {
            Ty::List(item) => &**item,
            ty => ty,
        };
        if let Ty::SectionItem(section) = item
            && self
                .environment
                .inputs
                .get(section)
                .is_some_and(|declared| declared.content.is_empty())
        {
            return Err(self
                .error(
                    ErrorClass::Configuration,
                    argument.span,
                    format!("{section} has no content fields, so an item of it is no messages"),
                )
                .with_field(format!("inputs.{section}")));
        }
        if !self.has_place(typed.node) && self.needs_place(*target) {
            return Err(self.fail(
                argument.span,
                not_conversation_text(self.text(argument.span), "$name"),
            ));
        }
        Ok(self.intern(Op::CallRule(*target), vec![typed.node], Ty::Bool))
    }

    /// Whether lowered IR `node` reads a surface of its conversation frame (any surface other
    /// than `tools`, which stays the request's per S-F-24), directly or through an enclosing
    /// binder in `env`.
    fn ir_reads_conversation_frame(&self, node: NodeId, env: &[bool]) -> bool {
        let facts = self.ir.facts(node);
        facts
            .surfaces
            .surfaces()
            .any(|surface| surface != Surface::Tools)
            || facts.free.iter().any(|&depth| {
                env.len()
                    .checked_sub(1 + depth as usize)
                    .is_some_and(|at| env[at])
            })
    }

    /// Whether the rule or value at `target` reads a place of its conversation frame (S-F-24):
    /// spans, extracts or `inside` over a conversation-frame surface (not `tools`), in its
    /// condition or `conversation:` (excluding `collect:`), or in a child, private value or
    /// called rule referenced from them.
    fn needs_place(&self, target: usize) -> bool {
        let mut seen_decls = HashSet::new();
        let mut decl_stack = vec![target];
        let mut seen_nodes: HashSet<(NodeId, Vec<bool>)> = HashSet::new();
        while let Some(current) = decl_stack.pop() {
            if !seen_decls.insert(current) {
                continue;
            }
            let Some((root, conversation)) = self.ir.declaration_roots(current) else {
                continue;
            };
            let mut node_stack: Vec<(NodeId, Vec<bool>)> = vec![(root, Vec::new())];
            if let Some(conv) = conversation {
                node_stack.push((conv, Vec::new()));
            }
            while let Some((id, env)) = node_stack.pop() {
                let key_env = if self.ir.facts(id).free.is_empty() {
                    Vec::new()
                } else {
                    env.clone()
                };
                if !seen_nodes.insert((id, key_env)) {
                    continue;
                }
                let node = self.ir.node(id);
                match &node.op {
                    Op::Pattern {
                        read: PatternRead::Spans,
                        ..
                    }
                    | Op::Model {
                        operation: "compiler_form:model.spans",
                        ..
                    }
                    | Op::Call("compiler_form:text.extract" | "function:extract") => {
                        if node
                            .children
                            .first()
                            .is_some_and(|&arg| self.ir_reads_conversation_frame(arg, &env))
                        {
                            return true;
                        }
                    }
                    Op::Inside => {
                        if node
                            .children
                            .iter()
                            .any(|&arg| self.ir_reads_conversation_frame(arg, &env))
                        {
                            return true;
                        }
                    }
                    Op::Child(member) | Op::Value(member) => decl_stack.push(*member),
                    Op::CallRule(callee)
                        if node
                            .children
                            .first()
                            .is_some_and(|&arg| self.ir_reads_conversation_frame(arg, &env)) =>
                    {
                        decl_stack.push(*callee);
                    }
                    _ => {}
                }
                match node.op {
                    Op::Quantifier(_) | Op::Filter | Op::Map => {
                        if let Some(&source) = node.children.first() {
                            let reads = self.ir_reads_conversation_frame(source, &env);
                            node_stack.push((source, env.clone()));
                            let mut inner = env;
                            inner.push(reads);
                            for &child in &node.children[1..] {
                                node_stack.push((child, inner.clone()));
                            }
                        }
                    }
                    Op::Exists => {
                        let mut inner = env;
                        inner.push(false);
                        for &child in &node.children {
                            node_stack.push((child, inner.clone()));
                        }
                    }
                    _ => {
                        for &child in &node.children {
                            node_stack.push((child, env.clone()));
                        }
                    }
                }
            }
        }
        false
    }

    /// A catalog callable with its receiver, if any, and its written arguments.
    /// `text.extract(spans)` cuts one text around spans found in it: every list the spans
    /// are kept from must be a string's spans of that text, so no span can lie outside it.
    fn own_spans_only(
        &self,
        typed: &Typed,
        text: NodeId,
        written: &str,
        arguments: &[Argument],
    ) -> Result<()> {
        let node = self.ir.node(typed.node);
        let Some(&spans) = node.children.get(1) else {
            return Ok(());
        };
        if self.spans_of(spans, text) {
            return Ok(());
        }
        let Some(value) = arguments.first().map(argument_value) else {
            return Ok(());
        };
        let dropped: Vec<&Expr> = arguments.iter().map(argument_value).collect();
        let write = match self.own_cut(written, &self.ir.node(text).ty, text, &dropped) {
            Some(cut) => format!(
                "Write `{cut}`; a filter of those spans can still test them against others with \
                 `inside`"
            ),
            None => "Cut a text of the conversation around its own spans".to_owned(),
        };
        Err(self.fail(
            value.span,
            format!(
                "`{}` can hold spans outside `{written}`, the text `extract()` cuts, and a span \
                 outside it fails the rule. {write}",
                self.text(value.span)
            ),
        ))
    }

    /// Whether every list `spans` keeps spans of is a string's spans of `text`: itself, or
    /// what a filter, `outermost()` or `union()` reads.
    fn spans_of(&self, spans: NodeId, text: NodeId) -> bool {
        let mut stack = vec![spans];
        let mut seen = HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            let node = self.ir.node(id);
            match &node.op {
                Op::Pattern {
                    read: PatternRead::Spans,
                    ..
                } if node.children.first() == Some(&text) => {}
                Op::Filter => stack.push(node.children[0]),
                Op::Call("compiler_form:union" | "compiler_form:outermost") => {
                    stack.extend(node.children.iter().copied());
                }
                _ => return false,
            }
        }
        true
    }

    /// Whether the span `node` reads can be the place of a view, a message or a call: an item
    /// of a `union()` or `outermost()` of such a value, or of a filter of one.
    fn can_be_place(&self, node: NodeId) -> bool {
        let mut stack = vec![node];
        let mut seen = HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            let node = self.ir.node(id);
            match &node.op {
                Op::Var(depth) => {
                    if let Some((_, collection)) = self
                        .scope
                        .len()
                        .checked_sub(*depth as usize + 1)
                        .and_then(|index| self.scope.get(index))
                        .filter(|binder| matches!(binder.ty, Ok(Ty::Span)))
                        .and_then(|binder| binder.collection)
                    {
                        stack.push(collection);
                    }
                }
                Op::Filter | Op::Index(_) | Op::Slice(..) => {
                    if let Some(&child) = node.children.first() {
                        stack.push(child);
                    }
                }
                Op::Call("compiler_form:union" | "compiler_form:outermost") => {
                    for &child in &node.children {
                        if stands_for_places(&self.ir.node(child).ty) {
                            return true;
                        }
                        stack.push(child);
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn callable(
        &mut self,
        expr: &'a Expr,
        item: &'static Callable,
        receiver: Option<&Typed>,
        arguments: &'a [Argument],
    ) -> Result<Typed> {
        let placed = place(item, arguments).map_err(|detail| self.fail_parse(expr.span, detail))?;
        let required = item
            .parameters
            .iter()
            .filter(|parameter| parameter.required)
            .count();
        let variadic = item.parameters.iter().any(|parameter| parameter.variadic);
        let given = placed
            .arguments
            .iter()
            .take_while(|argument| argument.is_some())
            .count();
        let model_method = item.receiver() == Some("model");
        if model_method && (given < required || placed.arguments.len() > item.parameters.len()) {
            return Err(self.fail(
                expr.span,
                format!(
                    "model().{}() received the wrong number of arguments",
                    item.short_name()
                ),
            ));
        }
        if given < required.max(usize::from(variadic)) {
            return Err(self
                .fail(
                    expr.span,
                    format!(
                        "Function '{}' requires at least {} argument(s), but was called with {given}",
                        item.name,
                        required.max(1)
                    ),
                )
                .with_code("semantic"));
        }
        if !variadic && placed.arguments.len() > item.parameters.len() {
            return Err(self
                .fail(
                    expr.span,
                    format!(
                        "Function '{}' accepts at most {} argument(s), but was called with {}",
                        item.name,
                        item.parameters.len(),
                        placed.arguments.len()
                    ),
                )
                .with_code("semantic"));
        }
        if placed.positional_options {
            self.positional_options(expr, item, &placed.arguments);
        }
        let mut lowered: Vec<NodeId> = receiver.iter().map(|typed| typed.node).collect();
        let mut types: Vec<Option<Typed>> = Vec::new();
        let mut result = Ok(());
        for (index, argument) in placed.arguments.iter().enumerate() {
            let parameter = &item.parameters[index.min(item.parameters.len() - 1)];
            let Some(argument) = argument else {
                types.push(None);
                lowered.push(self.intern(Op::Null, Vec::new(), Ty::Null).node);
                continue;
            };
            let checked = if !model_method && parameter.literal_only && !is_literal(argument) {
                let why = if item.id == "compiler_form:text_ref" {
                    "\n  text_ref() requires a literal resource name, so that a missing name is \
                     reported when rules load rather than per scan on live traffic"
                } else {
                    ""
                };
                Err(self
                    .fail(
                        argument.span,
                        format!(
                            "Function '{}' argument '{}' must be written as a literal value{why}",
                            item.short_name(),
                            parameter.name
                        ),
                    )
                    .with_code("semantic"))
            } else {
                let in_count = self.captures.in_count;
                self.captures.in_count |= item.id == "compiler_form:count"
                    && matches!(argument.kind, ExprKind::Filter { .. });
                let checked = self.argument(item, parameter, index, argument);
                self.captures.in_count = in_count;
                checked
            };
            result = independent(result, checked).map(|((), checked)| {
                lowered.push(checked.node);
                types.push(Some(checked));
            });
        }
        result?;
        self.result(expr, item, receiver, &types, lowered)
    }

    /// C-125: optional arguments written by position, as open-source 0.1.1 writes them.
    fn positional_options(&mut self, expr: &Expr, item: &Callable, arguments: &[Option<&Expr>]) {
        let by_position = item
            .parameters
            .iter()
            .filter(|parameter| parameter.by_position())
            .count();
        let mut written: Vec<String> = Vec::new();
        for (index, argument) in arguments.iter().enumerate() {
            let Some(argument) = argument else { continue };
            let text = self.text(argument.span).to_owned();
            if index < by_position {
                written.push(text);
            } else {
                written.push(format!("{}={text}", item.parameters[index].name));
            }
        }
        let (id, canonical) = match item.id.as_str() {
            "compiler_form:count" => (
                "count-pattern",
                format!(
                    "#p in {}, with $p = {} under strings:",
                    written[0],
                    arguments[1].map_or("", |argument| self.text(argument.span))
                ),
            ),
            "function:user_said" | "function:assistant_said" => (
                "said-positional",
                format!("{}({})", item.name, written.join(", ")),
            ),
            "function:extract" => (
                "extract-positional",
                format!("{}({})", item.name, written.join(", ")),
            ),
            _ => (
                "model-positional",
                format!(".{}({})", item.short_name(), written.join(", ")),
            ),
        };
        self.warn(id, expr.span, canonical);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one match over the forms this checks"
    )]
    fn argument(
        &mut self,
        item: &Callable,
        parameter: &Parameter,
        index: usize,
        argument: &'a Expr,
    ) -> Result<Typed> {
        // A trim stands only as the messages argument of a model call (S-F-32).
        let trim_here = parameter.name == "messages"
            && matches!(
                item.id.as_str(),
                "compiler_form:model.score"
                    | "compiler_form:model.classify"
                    | "compiler_form:model.complete"
                    | "compiler_form:model.spans"
            );
        let typed = match &argument.kind {
            ExprKind::Call { name, arguments }
                if name.text == "trim" && trim_here && !self.bound("trim") =>
            {
                let trim = catalog().function("trim").expect("trim is a catalog form");
                self.callable(argument, trim, None, arguments)?
            }
            ExprKind::Call { name, .. }
                if name.text == "text_ref"
                    && parameter
                        .accepted_types
                        .iter()
                        .any(|ty| ty == "text_reference")
                    && item.receiver() == Some("model") =>
            {
                let typed = self.value(argument)?;
                let canonical = format!(
                    "policy = {} under variables:, then policy",
                    self.text(argument.span)
                );
                self.warn("text-ref-inline", argument.span, canonical);
                typed
            }
            ExprKind::Map { .. } | ExprKind::Filter { .. }
                if item.id == "compiler_form:join" && parameter.name == "values" =>
            {
                self.map(argument, self.message_content)?
            }
            _ if item.id == "compiler_form:message" && parameter.name == "content" => {
                let saved = self.message_content;
                self.message_content = true;
                let typed = match argument.kind {
                    ExprKind::Map { .. } => self.map(argument, true),
                    _ => self.value(argument),
                };
                self.message_content = saved;
                let typed = self.whole_argument_text(typed?);
                let node = self.ir.node(typed.node);
                if matches!(node.op, Op::Expand)
                    || !matches!(
                        typed.ty,
                        Ty::Text | Ty::TextReference | Ty::Json | Ty::CharWindow
                    )
                {
                    let kind = if matches!(node.op, Op::Expand) {
                        "object[]".to_owned()
                    } else {
                        expression_type(&typed.ty)
                    };
                    let hint = if kind.ends_with("[]") {
                        "; join the values of a list with `join([...], \"\\n\")`"
                    } else {
                        ""
                    };
                    return Err(self.fail(
                        argument.span,
                        format!(
                            "message content must resolve to a string or text_ref, not {kind}{hint}"
                        ),
                    ));
                }
                typed
            }
            ExprKind::StringVar(name)
                if parameter
                    .accepted_types
                    .iter()
                    .any(|ty| ty == "string_variable") =>
            {
                let strings = self.string_list(argument.span, &name.text, false)?;
                let strings = self.pattern_ids(strings);
                return Ok(self.intern(Op::Strings(strings), Vec::new(), Ty::Strings));
            }
            _ => self.value(argument)?,
        };
        let accepted: Vec<TypeName> = parameter
            .accepted_types
            .iter()
            .filter_map(|name| parse_type(name))
            .collect();
        if item.id == "compiler_form:join"
            && parameter.name == "values"
            && !matches!(self.ir.node(typed.node).op, Op::Map)
            && typed.ty.item().is_some_and(|item| {
                matches!(
                    item,
                    Ty::Message(_)
                        | Ty::ToolCall
                        | Ty::ToolResponse
                        | Ty::ToolDefinition
                        | Ty::SectionItem(_)
                )
            })
        {
            return Err(self.fail(
                argument.span,
                "join() joins the items of one field, such as `join(c.arguments.argv, \" \")`, \
                 or the values of a map comprehension",
            ));
        }
        // S-A-14: `len()` of a number or a boolean counts the code points of its text.
        let scalar_length =
            item.id == "compiler_form:len" && matches!(typed.ty, Ty::Int | Ty::Number | Ty::Bool);
        // A view of the conversation, a message or a call stands for the places it occupies
        // as a list of spans, as in Quarry.
        let places = matches!(
            item.id.as_str(),
            "compiler_form:union" | "compiler_form:outermost"
        ) && stands_for_places(&typed.ty);
        // A value the rule builds has no place to stand for (S-F-24, S-F-32).
        if places && !self.has_place(typed.node) {
            return Err(self.fail(
                argument.span,
                format!(
                    "`{}` is not a list of spans. Write `{}($name.spans(messages))`, a filter or \
                     `{}()` of a list of spans, or a view of the conversation",
                    self.text(argument.span),
                    item.short_name(),
                    item.short_name()
                ),
            ));
        }
        if matches!(
            item.id.as_str(),
            "function:extract" | "compiler_form:text.extract"
        ) && matches!(parameter.name.as_str(), "span" | "spans")
            && let Some(ExtractReceiver {
                text: receiver,
                model_input,
                list,
                ..
            }) = &self.extract_receiver
        {
            let spans = typed.ty == Ty::List(Box::new(Ty::Span));
            if *model_input && !spans && self.can_be_place(typed.node) {
                return Err(self.fail(
                    argument.span,
                    format!(
                        "`{}` can be the place of a view or a tool call, which covers several \
                         texts and has no single text, so `{receiver}.extract()` cannot read it. \
                         Write `{receiver}.extract()` of a string's or a model's spans, or test \
                         the place with `inside`",
                        self.text(argument.span)
                    ),
                ));
            }
            if *model_input && !spans && stands_for_places(&typed.ty) {
                // A message, a call or a view has several texts, so no one span.
                let example = match self.item_text(&typed.ty) {
                    Some((text, _)) => format!("`{}.{text}`", self.text(argument.span)),
                    None => "`m.content` or `c.arguments.command`".to_owned(),
                };
                return Err(self.fail(
                    argument.span,
                    format!(
                        "`{}` is a message, a tool call or a view, which has several texts, and \
                         `{receiver}.extract()` cuts one span. Write a field such as {example} \
                         to read its text, or `{receiver}.extract()` of a string's or a \
                         model's spans",
                        self.text(argument.span)
                    ),
                ));
            }
            if *model_input && spans {
                // Its one text is cut around spans found in it (`own_spans_only`).
                let cut = self.extract_cut();
                return Err(self.fail(
                    argument.span,
                    several_texts_cut(receiver, *list, cut.as_deref()),
                ));
            }
            if !*model_input && !spans {
                let write = match self.extract_cut() {
                    Some(cut) => format!(" Write `{cut}`"),
                    None => String::new(),
                };
                return Err(self.fail(
                    argument.span,
                    format!(
                        "`{}` is not a list of spans.{write}",
                        self.text(argument.span)
                    ),
                ));
            }
        }
        if !scalar_length && !places && !accepted.iter().any(|ty| fits(&typed.ty, ty)) {
            if item.id == "function:extract" && matches!(parameter.name.as_str(), "left" | "right")
            {
                return Err(self.fail(argument.span,
                    "The bounds of `messages.extract(span, left=N, right=N)` must be non-negative integers"));
            }
            // `len()` of a whole item measures its one text, as Quarry's reason says.
            if item.id == "compiler_form:len"
                && let Some((field, _)) = self.item_text(&typed.ty)
            {
                let written = self.text(argument.span);
                return Err(self.fail(
                    argument.span,
                    format!(
                        "`{name}({written})` measures {}. Write `{name}({written}.{field})`",
                        whole_item(&typed.ty),
                        name = item.short_name(),
                    ),
                ));
            }
            if item.receiver() == Some("model") {
                let alternatives = parameter.accepted_types.iter().cloned().chain(
                    catalog()
                        .type_conversions
                        .iter()
                        .filter(|conversion| parameter.accepted_types.contains(&conversion.to))
                        .map(|conversion| format!("a {} of the conversation", conversion.from)),
                );
                return Err(self.fail(
                    argument.span,
                    format!(
                        "model().{}() argument {} must be {}",
                        item.short_name(),
                        index + 1,
                        alternatives.collect::<Vec<_>>().join(" or ")
                    ),
                ));
            }
            let mut expected = parameter.accepted_types.clone();
            expected.sort_unstable();
            expected.dedup();
            let expected = expected
                .iter()
                .map(|name| python_repr(name))
                .collect::<Vec<_>>();
            let error = self.fail(
                argument.span,
                format!(
                    "Function '{}' argument '{}' accepts [{}], got {}",
                    item.short_name(),
                    parameter.name,
                    expected.join(", "),
                    typed.ty.describe()
                ),
            );
            return Err(if is_literal(argument) {
                error.with_code("semantic")
            } else {
                error
            });
        }
        self.argument_constraints(item, parameter, argument, typed.node)?;
        if parameter.field_only && !matches!(self.ir.node(typed.node).op, Op::Field(_)) {
            return Err(self.fail(
                argument.span,
                format!(
                    "`{}({})` reads a field of an item, such as `m.content`",
                    item.name,
                    self.text(argument.span)
                ),
            ));
        }
        Ok(typed)
    }

    /// The catalog's value constraints, checked after the argument fits its type.
    fn argument_constraints(
        &self,
        item: &Callable,
        parameter: &Parameter,
        argument: &Expr,
        node: NodeId,
    ) -> Result<()> {
        let model_method = item.receiver() == Some("model");
        let fail = |detail: &str| {
            let callee = item.short_name();
            let name = &parameter.name;
            let message = if model_method {
                format!("model().{callee}() {name} {detail}")
            } else {
                format!("Function '{callee}' argument '{name}' {detail}")
            };
            self.fail(argument.span, message)
        };
        let op = &self.ir.node(node).op;
        if model_method && parameter.name == "tools" {
            let mut written = argument;
            while let ExprKind::Group(inner) = &written.kind {
                written = inner;
            }
            if !matches!(&written.kind, ExprKind::Name(name) if name.text == "tools")
                || !matches!(op, Op::Surface(Surface::Tools))
            {
                return Err(self.fail(
                    argument.span,
                    "optional model tools argument must be root tools",
                ));
            }
        }
        if model_method && !is_literal(argument) {
            return if parameter.literal_only {
                Err(fail("must be written directly"))
            } else {
                Ok(())
            };
        }
        if !parameter.allowed_values.is_empty()
            && let Op::Text(text) = op
            && !parameter
                .allowed_values
                .iter()
                .any(|value| value.as_str() == Some(text))
        {
            let allowed = parameter
                .allowed_values
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let actual = if model_method {
                format!(", not {}", serde_json::Value::String(text.clone()))
            } else {
                String::new()
            };
            return Err(fail(&format!("must be one of {allowed}{actual}")));
        }
        if parameter.minimum.is_none() && parameter.maximum.is_none() {
            return Ok(());
        }
        let number = match op {
            Op::Int(digits) => digits.parse::<f64>().expect("a decimal integer"),
            Op::Float(bits) if model_method => f64::from_bits(*bits),
            _ => return Ok(()),
        };
        if let Some(minimum) = &parameter.minimum
            && number < minimum.as_f64().expect("a numeric catalog minimum")
        {
            return Err(fail(&format!("must be at least {minimum}")));
        }
        if let Some(maximum) = &parameter.maximum
            && number > maximum.as_f64().expect("a numeric catalog maximum")
        {
            return Err(fail(&format!("must be at most {maximum}")));
        }
        Ok(())
    }

    /// A callable's lowered node and result type.
    #[expect(
        clippy::too_many_lines,
        reason = "one match over the forms this checks"
    )]
    fn result(
        &mut self,
        expr: &'a Expr,
        item: &'static Callable,
        receiver: Option<&Typed>,
        arguments: &[Option<Typed>],
        lowered: Vec<NodeId>,
    ) -> Result<Typed> {
        let first = arguments.first().and_then(Option::as_ref);
        let id = item.id.as_str();
        let ty = match id {
            "compiler_form:count" => {
                let value = first.expect("count has a value");
                if let Some(pattern) = arguments.get(1).and_then(Option::as_ref) {
                    if matches!(&value.ty, Ty::List(item) if **item == Ty::ToolDefinition) {
                        return Err(self.fail(
                            expr.span,
                            format!(
                                "`{}` reads the tools the request offers as one value. Count matches in a field of one tool",
                                self.text_of_argument(expr, 0)
                            ),
                        ));
                    }
                    // C-59: `count(T, pattern=)` counts a literal, as `#p in T` does.
                    let canonical = format!(
                        "#p in {}, with $p = {} under strings:",
                        self.text_of_argument(expr, 0),
                        self.text_of_argument(expr, 1)
                    );
                    self.warn("count-pattern", expr.span, canonical);
                    let Op::Text(text) = self.ir.node(pattern.node).op.clone() else {
                        return Err(self.fail(expr.span, "count()'s pattern is a string literal"));
                    };
                    return Ok(self.pattern_test(
                        vec![literal_pattern(text)],
                        PatternRead::Count,
                        None,
                        vec![value.node],
                        Ty::Int,
                    ));
                }
                // C-58: `count(x)` is `len(x)`.
                let canonical = format!("len({})", self.text_of_argument(expr, 0));
                self.warn("count-size", expr.span, canonical);
                return Ok(self.intern(Op::Call("compiler_form:len"), vec![value.node], Ty::Int));
            }
            "function:count_tool_calls" => {
                let prefix = self.call_receiver_prefix(expr);
                let canonical = format!(
                    "len({prefix}get_tool_calls({}))",
                    self.text_of_argument(expr, 0)
                );
                self.warn("count-tool-calls", expr.span, canonical);
                let calls = self.intern(
                    Op::Call("function:get_tool_calls"),
                    lowered,
                    Ty::List(Box::new(Ty::ToolCall)),
                );
                return Ok(self.intern(Op::Call("compiler_form:len"), vec![calls.node], Ty::Int));
            }
            "function:has_tools" => {
                let single = "function:has_tool";
                let prefix = self.call_receiver_prefix(expr);
                let names: Vec<String> = (0..lowered.len())
                    .map(|index| {
                        format!("{prefix}has_tool({})", self.text_of_argument(expr, index))
                    })
                    .collect();
                let canonical = names.join(" and ");
                let canonical = if names.len() > 1 {
                    format!("({canonical})")
                } else {
                    canonical
                };
                self.warn("has-tools", expr.span, canonical);
                let tests: Vec<NodeId> = lowered
                    .into_iter()
                    .map(|name| self.intern(Op::Call(single), vec![name], Ty::Bool).node)
                    .collect();
                return Ok(if tests.len() == 1 {
                    Typed {
                        node: tests[0],
                        proof: None,
                        ty: Ty::Bool,
                    }
                } else {
                    self.intern(Op::And, tests, Ty::Bool)
                });
            }
            "compiler_form:join" => {
                let values = first.expect("join has values");
                if !matches!(&values.ty, Ty::Json)
                    && !matches!(&values.ty, Ty::List(item) if matches!(**item, Ty::Text | Ty::Json | Ty::Int | Ty::Number))
                {
                    return Err(self.fail(
                        expr.span,
                        "join() joins a list of texts, such as `[c.name for c in tool_calls]`",
                    ));
                }
                if matches!(self.ir.node(values.node).op, Op::Map) && !self.message_content {
                    // S-C-8: a map is read as the first argument of join() in message() content.
                    return Err(self.fail(
                        expr.span,
                        "join() of a map comprehension is supported only as message() content in a model input, e.g. message(\"user\", join([c.name for c in messages[-1].tool_calls], \"\\n\")). In a test, join the items of one value: `$p in join(c.arguments.argv, \" \")`",
                    ));
                }
                Ty::Text
            }
            "compiler_form:text_ref" => {
                let Some(Op::Text(name)) = first.map(|typed| self.ir.node(typed.node).op.clone())
                else {
                    return Err(self.fail(
                        expr.span,
                        "Function 'text_ref' argument 'name' must be written as a literal value",
                    ));
                };
                // Quarry's `_check_text_ref_name` takes a name `str.strip()` leaves
                // nothing of for a computed one.
                if name
                    .trim_matches(crate::template::pyjinja::py_isspace)
                    .is_empty()
                {
                    return Err(self
                        .fail(
                            expr.span,
                            "text_ref() requires a literal resource name, so that a missing \
                             name is reported when rules load rather than per scan on live \
                             traffic",
                        )
                        .with_code("semantic"));
                }
                self.texts.insert(name.clone());
                return Ok(self.intern(Op::TextRef(name), Vec::new(), Ty::TextReference));
            }
            "compiler_form:model" => {
                let Some(Op::Text(alias)) = first.map(|typed| self.ir.node(typed.node).op.clone())
                else {
                    return Err(
                        self.fail_parse(expr.span, "model() requires one non-empty literal alias")
                    );
                };
                if alias.is_empty() {
                    return Err(
                        self.fail_parse(expr.span, "model() requires one non-empty literal alias")
                    );
                }
                return Ok(self.intern(Op::Alias(alias.clone()), Vec::new(), Ty::Model(alias)));
            }
            "compiler_form:refused" | "compiler_form:if_refused" => {
                self.refusal_guard.get_or_insert(expr.span);
                let value = first.expect("a value");
                if !self.reads_refusable(value.node) {
                    return Err(self.fail(
                        expr.span,
                        format!(
                            "{}() must read a model().score() or model().complete() call",
                            item.name
                        ),
                    ));
                }
                if id == "compiler_form:refused" {
                    Ty::Bool
                } else {
                    let fallback = arguments
                        .get(1)
                        .and_then(Option::as_ref)
                        .expect("a fallback");
                    if !matches!(
                        self.ir.node(fallback.node).op,
                        Op::Param(_)
                            | Op::Bool(_)
                            | Op::Int(_)
                            | Op::Float(_)
                            | Op::Text(_)
                            | Op::Null
                    ) {
                        return Err(self.fail(
                            expr.span,
                            "if_refused() fallback must be a literal or a parameter",
                        ));
                    }
                    let value_kind = kind(&value.ty);
                    if matches!(value_kind, None | Some(Kind::Null))
                        || value_kind != kind(&fallback.ty)
                    {
                        return Err(self.fail(
                            expr.span,
                            "if_refused() fallback does not match the value's type",
                        ));
                    }
                    join(&value.ty, &fallback.ty).ok_or_else(|| {
                        self.fail(
                            expr.span,
                            "if_refused() fallback does not match the value's type",
                        )
                    })?
                }
            }
            // A derived value is a messages value, a one-message one's included (S-A-21).
            "compiler_form:message" => Ty::messages(View::Built),
            // A trimmed part is a view of what it trims, as a split chunk is (S-E-52, S-F-24).
            "compiler_form:trim" => first.map_or(Ty::messages(View::All), |x| derived_ty(&x.ty)),
            "compiler_form:messages.replace" | "compiler_form:messages.strip" => {
                receiver.map_or(Ty::messages(View::All), |typed| derived_ty(&typed.ty))
            }
            "compiler_form:messages.transform" => {
                let Some(Op::Text(name)) = first.map(|typed| self.ir.node(typed.node).op.clone())
                else {
                    return Err(self.fail_parse(
                        expr.span,
                        "`.transform()` takes one transform name, a string literal",
                    ));
                };
                if let Some(receiver) = receiver {
                    let mut node = self.ir.node(receiver.node);
                    for depth in 1..=16 {
                        if !matches!(node.op, Op::Transform(_)) {
                            break;
                        }
                        if depth == 16 {
                            return Err(
                                self.fail(expr.span, "a transform chain supports at most 16 calls")
                            );
                        }
                        node = self.ir.node(node.children[0]);
                    }
                }
                self.transforms.insert(name.clone());
                let ty = receiver.map_or(Ty::messages(View::All), |typed| derived_ty(&typed.ty));
                return Ok(self.intern(Op::Transform(name), lowered, ty));
            }
            "compiler_form:string.spans" | "compiler_form:text.extract" | "function:extract" => {
                if let Some(receiver) = receiver {
                    self.require_place(expr.span, receiver.node, None)?;
                }
                if id == "compiler_form:string.spans" {
                    Ty::List(Box::new(Ty::Span))
                } else {
                    Ty::Text
                }
            }
            _ => return_type(&item.return_type),
        };
        if id == "compiler_form:trim" {
            // `[x, N, context, from, cut_keep]`, each left out as null (S-E-52).
            let written = |at: usize| {
                lowered
                    .get(at)
                    .map(|node| &self.ir.node(*node).op)
                    .filter(|op| !matches!(op, Op::Null))
            };
            if matches!(written(3), Some(Op::Text(from)) if from == "start") && written(4).is_some()
            {
                return Err(self.fail(
                    expr.span,
                    "trim() cut_keep applies to the newest part: leave from=\"start\" out",
                ));
            }
        }
        if id == "compiler_form:model.spans"
            && let Some(input) = first
            && matches!(&input.ty, Ty::List(item) if **item == Ty::TokenWindow)
            && !matches!(
                self.ir.node(input.node).op,
                Op::Model {
                    operation: crate::foundation::ir::TOKEN_WINDOWS,
                    ..
                }
            )
        {
            return Err(self.fail(
                expr.span,
                "collection-valued model operations are supported only as comprehension sources",
            ));
        }
        if id == "compiler_form:model.spans"
            && let Some(messages) = first
                .filter(|messages| contains_built(&messages.ty) && !self.has_place(messages.node))
        {
            // S-F-24: a model's spans locate conversation text.
            if let Some(tested) = self.place.inside_source
                && let Some(&binding) = self.ir.facts(messages.node).free.first()
                && let Some(item) = self.scope.iter().rev().nth(binding as usize)
            {
                return Err(self.fail(
                    expr.span,
                    format!(
                        "The spans after `inside` read the item `{}`. Write spans of the conversation, such as `{} inside model(\"<alias>\").spans(messages)`",
                        item.name, self.text(tested)
                    ),
                ));
            }
            return Err(self.fail(
                expr.span,
                "model().spans() input must be a view of the original conversation",
            ));
        }
        if id == "compiler_form:model.split"
            && arguments.get(5).is_some_and(Option::is_some)
            && !matches!(lowered.get(5).map(|&node| &self.ir.node(node).op), Some(Op::Text(anchor)) if anchor == "end")
        {
            return Err(self.fail(
                expr.span,
                "model().split() cut_keep applies to the newest chunk of a split from the end: set from=\"end\"",
            ));
        }
        if id == "compiler_form:model.split" && !self.split_size(lowered[2]) {
            return Err(self.fail(
                expr.span,
                "model().split() max_input_tokens must be an integer expression of literals and counts of written texts, or a conditional of such sizes",
            ));
        }
        if id == "compiler_form:model.classify"
            && first.is_some_and(|input| matches!(input.ty, Ty::TokenWindow | Ty::CharWindow))
            && arguments.get(1).is_some_and(Option::is_some)
        {
            return Err(self.fail(expr.span, "model().classify() of a window takes no tools"));
        }
        if let Some(alias) = receiver.and_then(|typed| match &typed.ty {
            Ty::Model(alias) => Some(alias.clone()),
            _ => None,
        }) {
            let mut children = lowered[1..].to_vec();
            // Preserve the two-operand IR and provider contract of uncut reads.
            if id == "compiler_form:model.spans" && arguments[2].is_none() {
                children.pop();
            }
            self.lower_trim(&alias, item.id.as_str(), &mut children, expr.span)?;
            let node = self.ir.intern(
                Op::Model {
                    alias,
                    operation: item.id.as_str(),
                },
                children,
                ty.clone(),
            );
            return Ok(Typed {
                node,
                ty,
                proof: None,
            });
        }
        Ok(self.intern(Op::Call(item.id.as_str()), lowered, ty))
    }

    /// Sizes can reserve room for written text or choose a budget using its token count.
    fn split_size(&self, id: NodeId) -> bool {
        let number = |id| {
            matches!(
                self.ir.node(id).op,
                Op::Int(_) | Op::Float(_) | Op::Param(_)
            )
        };
        let written_tokens = |id| {
            let count = self.ir.node(id);
            matches!(
                count.op,
                Op::Model {
                    operation: "compiler_form:model.input_tokens",
                    ..
                }
            ) && matches!(
                self.ir.node(count.children[0]).op,
                Op::Text(_) | Op::TextRef(_) | Op::Param(_)
            ) && matches!(self.ir.node(count.children[1]).op, Op::Null)
        };
        let mut stack = vec![id];
        let mut seen = HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            let node = self.ir.node(id);
            match node.op {
                Op::Arith(_) => stack.extend(node.children.iter().copied()),
                Op::Cond => {
                    let test = self.ir.node(node.children[0]);
                    if !matches!(test.op, Op::Compare(_)) {
                        return false;
                    }
                    stack.extend(test.children.iter().copied());
                    stack.push(node.children[1]);
                    stack.push(node.children[2]);
                }
                _ => {
                    if !(number(id) || written_tokens(id)) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// S-E-52: a `trim()` written as the messages argument of `model(alias).<op>(...)`
    /// becomes a token operation of that alias, `[Alias, x, N | Null, context, from,
    /// cut_keep, Text(op)]`, measured as `op` sends its input. A trim with its size left out
    /// is cut to the room the call leaves (S-E-53), so it also holds what the call sends
    /// beside its messages, `[..., tools | Null, policy | Null]`: a score's policy only as
    /// written (a literal, a `text_ref()` or a parameter), a count no input changes.
    fn lower_trim(
        &mut self,
        alias: &str,
        operation: &'static str,
        children: &mut [NodeId],
        span: Span,
    ) -> Result<()> {
        let Some(&first) = children.first() else {
            return Ok(());
        };
        let node = self.ir.node(first);
        if node.op != Op::Call("compiler_form:trim") {
            return Ok(());
        }
        let (trimmed, ty) = (node.children.to_vec(), node.ty.clone());
        // A trim measures by the alias's tokenizer as `operation` sends its input, which the
        // load checks (`ModelConfig::serves` via `ir::usage::collect`).
        let called = operation
            .strip_prefix("compiler_form:model.")
            .unwrap_or(operation);
        let op = self
            .intern(Op::Text(operation.to_owned()), Vec::new(), Ty::Text)
            .node;
        let sized = trimmed
            .get(1)
            .is_some_and(|size| self.ir.node(*size).op != Op::Null);
        let mut operands = Vec::with_capacity(trimmed.len() + 3);
        operands.extend(trimmed);
        operands.push(op);
        if !sized {
            // The room is the operation's `input.max_input_tokens` less the rest of the call, which
            // the load checks the alias sets.
            let null = self.intern(Op::Null, Vec::new(), Ty::Null).node;
            let tools = crate::providers::request::tools_position(called)
                .and_then(|at| children.get(1 + at).copied())
                .unwrap_or(null);
            let policy = if called == "score" {
                let policy = children.get(1).copied().unwrap_or(null);
                if !matches!(
                    self.ir.node(policy).op,
                    Op::Text(_) | Op::TextRef(_) | Op::Param(_) | Op::Null
                ) {
                    return Err(self.fail(
                        span,
                        format!(
                            "trim() leaves room for the policy model().{called}() sends only \
                             when it is written: a literal, a text_ref() variable or a \
                             parameter. Write the size, trim(messages, N)"
                        ),
                    ));
                }
                policy
            } else {
                null
            };
            operands.extend([tools, policy]);
        } else if matches!(called, "score" | "classify")
            && self
                .environment
                .models
                .get(alias)
                .and_then(|model| model.tokens.as_ref())
                .is_some_and(|tokens| tokens.request.hosts(called))
        {
            // A registered builder measures a written trim with the final call's arguments.
            let null = self.intern(Op::Null, Vec::new(), Ty::Null).node;
            let tools = crate::providers::request::tools_position(called)
                .and_then(|at| children.get(1 + at).copied())
                .unwrap_or(null);
            let policy = if called == "score" {
                children.get(1).copied().unwrap_or(null)
            } else {
                null
            };
            operands.extend([tools, policy]);
        }
        children[0] = self.ir.intern(
            Op::Model {
                alias: alias.to_owned(),
                operation: TRIM,
            },
            operands,
            ty,
        );
        Ok(())
    }

    /// Keep a deprecated conversation method's receiver in its replacement.
    fn call_receiver_prefix(&self, expr: &Expr) -> String {
        let ExprKind::Postfix { steps, .. } = &expr.kind else {
            return String::new();
        };
        let method = steps.last().expect("a postfix expression has a step");
        let receiver = self.text(Span {
            start: expr.span.start,
            end: method.span.start,
        });
        format!("{receiver}.")
    }

    fn text_of_argument(&self, expr: &Expr, index: usize) -> String {
        let arguments = match &expr.kind {
            ExprKind::Call { arguments, .. } => arguments.as_slice(),
            ExprKind::Postfix { steps, .. } => match steps.last().map(|step| &step.kind) {
                Some(PostfixKind::Method { arguments, .. }) => arguments.as_slice(),
                _ => &[],
            },
            _ => &[],
        };
        arguments.get(index).map_or_else(String::new, |argument| {
            let (Argument::Positional(value) | Argument::Named { value, .. }) = argument;
            self.text(value.span).to_owned()
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one match over the forms this checks"
    )]
    fn postfix(
        &mut self,
        expr: &'a Expr,
        base: &'a Expr,
        steps: &'a [ast::Postfix],
    ) -> Result<Typed> {
        if let Some(ast::Postfix {
            kind: PostfixKind::Method { name, arguments },
            span,
        }) = steps.first()
            && name.text == "spans"
        {
            let strings = match &base.kind {
                ExprKind::StringVar(string) => {
                    Some(self.string_list(base.span, &string.text, false)?)
                }
                ExprKind::StringSet {
                    quantifier,
                    members,
                } => {
                    if !matches!(quantifier, ast::Quantifier::Any) {
                        return Err(self.fail(
                            base.span,
                            format!(
                                "`{}` has no spans. Write `any of (...).spans(text)`; the spans \
                                 are where any of the strings matches",
                                self.text(base.span)
                            ),
                        ));
                    }
                    let mut strings = Vec::new();
                    let mut seen = Vec::new();
                    for member in members {
                        let SetMember::String { name, wildcard } = member else {
                            return Err(
                                self.fail(base.span, "`.spans()` of a string set lists `$strings`")
                            );
                        };
                        for (name, pattern) in
                            self.named_strings(base.span, &name.text, *wildcard)?
                        {
                            if !seen.contains(&name) {
                                seen.push(name);
                                strings.push(pattern);
                            }
                        }
                    }
                    Some(strings)
                }
                _ => None,
            };
            if let Some(strings) = strings {
                let item = catalog()
                    .method("string", "spans")
                    .expect("string.spans is a catalog form");
                let placed =
                    place(item, arguments).map_err(|detail| self.fail_parse(*span, detail))?;
                let [Some(text)] = placed.arguments.as_slice() else {
                    // A wrong number of arguments, each in its place, is semantic (F-program's
                    // load-code table), as a function's is.
                    return Err(self
                        .fail(
                            *span,
                            "`.spans()` takes one text, such as `$s.spans(messages)`",
                        )
                        .with_code("semantic"));
                };
                // S-F-24: spans locate conversation text, so the place is checked first; a
                // joined text has no place, whatever it joins (S-D-27).
                if matches!(&text.kind, ExprKind::Call { name, .. } if name.text == "join") {
                    let string = match &base.kind {
                        ExprKind::StringVar(string) => string.text.as_str(),
                        _ => "$name",
                    };
                    return Err(self
                        .fail(
                            text.span,
                            not_conversation_text(self.text(text.span), string),
                        )
                        .with_code("pattern_operand"));
                }
                let string = match &base.kind {
                    ExprKind::StringVar(string) => Some(string.text.as_str()),
                    _ => None,
                };
                let typed = self.value(text)?;
                let source = self.ir.node(typed.node);
                if self.message_content
                    && matches!(&source.op, Op::Field(name) if name == "arguments")
                    && self.ir.node(source.children[0]).ty == Ty::ToolCall
                {
                    return Err(self.fail(
                        text.span,
                        format!(
                            "`{}` is the decoded argument object. Write its values, `c.arguments.*`, or name one argument",
                            self.text(text.span)
                        ),
                    ));
                }
                self.require_place(text.span, typed.node, string)?;
                let searched = self.holds_text(expr, text, typed)?;
                let mut current = self.pattern_test(
                    strings,
                    PatternRead::Spans,
                    None,
                    vec![searched.node],
                    Ty::List(Box::new(Ty::Span)),
                );
                self.producers
                    .insert(current.node, self.text(base.span).to_owned());
                for step in &steps[1..] {
                    current = self.step(expr, None, &current, step)?;
                }
                return Ok(current);
            }
        }
        let mut steps = steps.iter().peekable();
        let mut current = match &base.kind {
            ExprKind::Name(name) if name.text == "params" && !self.bound("params") => {
                let Some(ast::Postfix {
                    kind: PostfixKind::Field(field),
                    span,
                }) = steps.next()
                else {
                    return Err(
                        self.fail(base.span, "`params` is read by slot, as in `params.limit`")
                    );
                };
                if let Some(next) = steps.peek()
                    && matches!(next.kind, PostfixKind::Field(_))
                {
                    return Err(self.fail_parse(next.span, "chained field access on a parameter"));
                }
                let Some(ty) = self.parameters.get(&field.text).cloned() else {
                    return Err(self.fail(*span, format!("undeclared parameter '{}'", field.text)));
                };
                self.read_parameters.insert(field.text.clone());
                self.intern(Op::Param(field.text.clone()), Vec::new(), ty)
            }
            // `conversation.x` reads `x` of the frame and `conversation.f(...)` is
            // `messages.f(...)`, as Quarry reads them; `conversation` alone names nothing.
            ExprKind::Name(name) if name.text == "conversation" && self.conversation_free() => {
                match steps.peek().map(|step| &step.kind) {
                    Some(PostfixKind::Field(field)) => {
                        let Some(surface) = Surface::named(&field.text) else {
                            return Err(self.fail(
                                expr.span,
                                format!("`conversation` has no view '{}'", field.text),
                            ));
                        };
                        steps.next();
                        self.intern(Op::Surface(surface), Vec::new(), surface.ty())
                    }
                    Some(PostfixKind::Method { .. }) => self.intern(
                        Op::Surface(Surface::Messages),
                        Vec::new(),
                        Surface::Messages.ty(),
                    ),
                    _ => self.value(base)?,
                }
            }
            ExprKind::Name(namespace)
                if !self.bound(&namespace.text)
                    && !self.variables.contains_key(namespace.text.as_str())
                    && self.declaration.group(&namespace.text).is_none()
                    && Surface::named(&namespace.text).is_none() =>
            {
                let section = match steps.peek().map(|step| &step.kind) {
                    Some(PostfixKind::Field(field)) => format!("{}.{}", namespace.text, field.text),
                    _ => String::new(),
                };
                let Some(spec) = self.environment.inputs.get(&section) else {
                    if let Some(PostfixKind::Method { name: method, .. }) =
                        steps.peek().map(|step| &step.kind)
                        && catalog()
                            .function(&method.text)
                            .is_some_and(|item| item.implicit_receiver_count == 0)
                    {
                        return Err(self.not_messages(
                            expr.span,
                            self.text(expr.span),
                            &method.text,
                        ));
                    }
                    return Err(self.fail(base.span, self.undefined_reference(&namespace.text)));
                };
                steps.next();
                let item = Ty::SectionItem(section.clone());
                let ty = if spec.single {
                    item
                } else {
                    Ty::List(Box::new(item))
                };
                self.intern(Op::Section(section), Vec::new(), ty)
            }
            _ => self.value(base)?,
        };
        let mut receiver_expr: Option<&'a Expr> = Some(base);
        for step in steps {
            current = self.step(expr, receiver_expr, &current, step)?;
            receiver_expr = None;
        }
        Ok(current)
    }

    /// One postfix step applied to `current`; `receiver_expr` is the written receiver of the
    /// first step.
    fn step(
        &mut self,
        expr: &'a Expr,
        receiver_expr: Option<&'a Expr>,
        current: &Typed,
        step: &'a ast::Postfix,
    ) -> Result<Typed> {
        match &step.kind {
            PostfixKind::Field(field) => {
                let written = self
                    .text(Span {
                        start: expr.span.start,
                        end: step.span.start,
                    })
                    .to_owned();
                let whole = Span {
                    start: expr.span.start,
                    end: step.span.end,
                };
                self.field(step.span, whole, current, &written, &field.text)
            }
            PostfixKind::IntegerIndex(integer) => {
                let index = clamped(&integer.raw);
                self.index(step.span, current, Op::Index(index))
            }
            PostfixKind::Index(index) => {
                let typed = self.value(index)?;
                let Op::Int(digits) = &self.ir.node(typed.node).op else {
                    return Err(self.fail(
                        step.span,
                        "indexed field access needs a literal integer index",
                    ));
                };
                let index = clamped(digits);
                self.index(step.span, current, Op::Index(index))
            }
            PostfixKind::Slice { from, to } => {
                let bound = |integer: &Option<ast::Integer>| {
                    integer.as_ref().map(|integer| clamped(&integer.raw))
                };
                self.index(step.span, current, Op::Slice(bound(from), bound(to)))
            }
            PostfixKind::Expand => {
                if current.ty != Ty::Json {
                    return Err(self.fail(
                        step.span,
                        format!(
                            "`.*` reads the values of JSON, and this is {}",
                            current.ty.describe()
                        ),
                    ));
                }
                Ok(self.intern(Op::Expand, vec![current.node], Ty::Json))
            }
            PostfixKind::Method { name, arguments } => {
                let receiver_text = self
                    .text(Span {
                        start: expr.span.start,
                        end: step.span.start,
                    })
                    .to_owned();
                self.method(
                    expr,
                    receiver_expr,
                    &receiver_text,
                    current,
                    &name.text,
                    arguments,
                )
            }
        }
    }

    /// `.method(arguments)` on `receiver`, written `receiver_text`; `receiver_expr` is
    /// the written receiver when the method is the first step.
    #[expect(clippy::too_many_lines, reason = "one match over the method targets")]
    fn method(
        &mut self,
        expr: &'a Expr,
        receiver_expr: Option<&'a Expr>,
        receiver_text: &str,
        receiver: &Typed,
        method: &str,
        arguments: &'a [Argument],
    ) -> Result<Typed> {
        if matches!(receiver.ty, Ty::Model(_)) {
            let item = catalog().method("model", method).ok_or_else(|| {
                self.fail_parse(
                    expr.span,
                    format!("model references do not support '.{method}()'"),
                )
            })?;
            let saved = std::mem::replace(&mut self.argument_context, ArgumentContext::ModelMethod);
            let typed = self.callable(expr, item, Some(receiver), arguments);
            self.argument_context = saved;
            if typed.is_ok() && matches!(method, "complete" | "score" | "split" | "input_tokens") {
                self.authored_model_ops.insert(method.to_owned());
            }
            return typed;
        }
        match method_target(receiver_expr, method)
            .map_err(|detail| self.fail_parse(expr.span, detail))?
        {
            Target::Transform => {
                let item = catalog()
                    .method("messages", "transform")
                    .expect("messages.transform is a catalog form");
                if !receiver.ty.is_model_input() {
                    return Err(self.fail(
                        expr.span,
                        format!(
                            "`.transform()` reads messages, and this is {}",
                            receiver.ty.describe()
                        ),
                    ));
                }
                self.callable(expr, item, Some(receiver), arguments)
            }
            Target::Rejected if method == "add_message" => {
                // C-127: `.add_message(r, c)` is `+ message(r, c)`.
                let item = catalog()
                    .function("message")
                    .expect("message is a catalog form");
                let added = self.callable(expr, item, None, arguments)?;
                let canonical = format!(
                    "{} + message({})",
                    self.text(receiver_expr.map_or(expr.span, |base| base.span)),
                    self.text_of_argument(expr, 0) + ", " + &self.text_of_argument(expr, 1)
                );
                self.warn("add-message", expr.span, canonical);
                Ok(self.intern(
                    Op::Arith(Arith::Add),
                    vec![receiver.node, added.node],
                    Ty::messages(View::Built),
                ))
            }
            Target::Rejected => Err(self.unknown_function(expr.span, method)),
            Target::Callable(_item) if method == "extract" => {
                let item = match &receiver.ty {
                    ty if ty.is_model_input() => catalog()
                        .callable("function:extract")
                        .expect("extract is a catalog function"),
                    Ty::Text | Ty::Json | Ty::CharWindow => catalog()
                        .method("text", "extract")
                        .expect("text.extract is a catalog form"),
                    ty => {
                        let written: Vec<&Expr> = arguments.iter().map(argument_value).collect();
                        let cut =
                            self.own_cut(receiver_text, &receiver.ty, receiver.node, &written);
                        // Not messages, so no one span is its text's.
                        let detail = if matches!(ty, Ty::List(_)) || self.item_text(ty).is_some() {
                            several_texts_cut(receiver_text, false, cut.as_deref())
                        } else {
                            format!(
                                "`{receiver_text}` is {}, not text, and `extract()` cuts a text",
                                ty.describe()
                            )
                        };
                        return Err(self.fail(expr.span, detail));
                    }
                };
                let model_input = receiver.ty.is_model_input();
                if !model_input && arguments.is_empty() {
                    let write = match self.own_cut(receiver_text, &receiver.ty, receiver.node, &[])
                    {
                        Some(cut) => {
                            format!(". Write `{cut}`, with `left=`, `right=` or `head=` as needed")
                        }
                        None => String::new(),
                    };
                    return Err(self.fail(
                        expr.span,
                        format!(
                            "`{receiver_text}.extract()` takes spans and up to three bounds \
                             (`left=`, `right=` and `head=`){write}"
                        ),
                    ));
                }
                let context = ExtractReceiver {
                    text: receiver_text.to_owned(),
                    model_input,
                    list: matches!(receiver.ty, Ty::List(_)),
                    ty: receiver.ty.clone(),
                    node: receiver.node,
                    arguments,
                };
                let saved = self.extract_receiver.replace(context);
                let typed = self.callable(expr, item, Some(receiver), arguments);
                self.extract_receiver = saved;
                let typed = typed?;
                if !model_input {
                    self.own_spans_only(&typed, receiver.node, receiver_text, arguments)?;
                }
                Ok(typed)
            }
            Target::Callable(item) => {
                if item.implicit_receiver_count == 0 {
                    // `messages.f(...)` and `conversation.f(...)` read the frame itself.
                    if let Some(ExprKind::Name(name)) = receiver_expr.map(|base| &base.kind)
                        && matches!(
                            self.ir.node(receiver.node).op,
                            Op::Surface(Surface::Messages)
                        )
                        && (name.text == "messages" || name.text == "conversation")
                    {
                        return self.callable(expr, item, None, arguments);
                    }
                    // A conversation function on messages, such as `chunk.called_tool("x")`.
                    if !receiver.ty.is_model_input() || self.is_role_view(receiver.node) {
                        return Err(self.not_messages(expr.span, self.text(expr.span), method));
                    }
                    let typed = self.callable(expr, item, None, arguments)?;
                    return Ok(self.intern(Op::Frame, vec![receiver.node, typed.node], typed.ty));
                }
                self.callable(expr, item, Some(receiver), arguments)
            }
        }
    }
    #[expect(
        clippy::too_many_lines,
        reason = "one match over the forms this checks"
    )]
    /// `.field` of `current`, written `written` before the field; `whole` covers the read
    /// with its field, for a deprecation warning.
    fn field(
        &mut self,
        span: Span,
        whole: Span,
        current: &Typed,
        written: &str,
        field: &str,
    ) -> Result<Typed> {
        if let Some(schema) = self.completion_schema(current.node) {
            let member = schema
                .get("properties")
                .and_then(|properties| properties.get(field))
                .ok_or_else(|| {
                    self.fail(span, format!("response schema has no field '{field}'"))
                })?;
            return Ok(self.intern(
                Op::Field(field.to_owned()),
                vec![current.node],
                completion_schema_type(member),
            ));
        }
        if matches!(
            current.ty,
            Ty::Json | Ty::Text | Ty::Int | Ty::Number | Ty::Bool
        ) && let Some(ty) = self.declared_field(span, current.node, field)?
        {
            return Ok(self.intern(Op::Field(field.to_owned()), vec![current.node], ty));
        }
        let surface = |name: &str| catalog().surface(name).expect("a catalog surface");
        let (owner, ty): (&str, Option<Ty>) = match &current.ty {
            Ty::Json => ("JSON", Some(Ty::Json)),
            Ty::Message(view) => {
                let name = match view {
                    View::All => "messages",
                    View::User => "user_messages",
                    View::Assistant => "assistant_messages",
                    View::System => "system_messages",
                    View::Developer => "developer_messages",
                    View::Built | View::Completion => "message",
                };
                if *view == View::Completion && field == "json" {
                    let alias = match &self.ir.node(current.node).op {
                        Op::Model { alias, .. } => Some(alias.clone()),
                        _ => None,
                    };
                    let schema = alias
                        .as_ref()
                        .and_then(|alias| self.environment.models.get(alias))
                        .is_some_and(|model| model.response_schema);
                    if !schema {
                        return Err(self.fail(
                            span,
                            ".json requires a model alias with complete.output.response_schema",
                        ));
                    }
                }
                if field == "result" {
                    return Err(self.fail(whole, not_conversation_text(self.text(whole), "$name")));
                }
                let ty = match (view, field) {
                    (View::Built | View::Completion, "content" | "role") => Some(Ty::Text),
                    (View::Completion, "json") => Some(Ty::Json),
                    // A completion is an assistant message with no place (S-E).
                    (View::Completion, "refusal" | "tool_calls") => surface("assistant_messages")
                        .field(field)
                        .map(|found| field_type(&found.ty, View::Completion)),
                    (View::Built | View::Completion, _) => None,
                    _ => surface(name)
                        .field(field)
                        .map(|found| field_type(&found.ty, *view)),
                };
                (name, ty)
            }
            Ty::ToolCall => (
                "tool_calls",
                surface("tool_calls")
                    .field(field)
                    .map(|found| field_type(&found.ty, View::All)),
            ),
            Ty::ToolResponse => {
                if let Some(found) = surface("tool_responses").field(field)
                    && found.deprecated == Some(true)
                {
                    let replacement = found.replacement.clone().unwrap_or_default();
                    let id = if field == "result" {
                        "response-result"
                    } else {
                        "response-id"
                    };
                    self.warn(id, whole, format!("{written}.{replacement}"));
                    let ty = field_type(&found.ty, View::All);
                    return Ok(self.intern(Op::Field(replacement), vec![current.node], ty));
                }
                (
                    "tool_responses",
                    surface("tool_responses")
                        .field(field)
                        .map(|found| field_type(&found.ty, View::All)),
                )
            }
            Ty::ToolDefinition => (
                "tools",
                surface("tools")
                    .field(field)
                    .map(|found| field_type(&found.ty, View::All)),
            ),
            Ty::Span => (
                "span",
                match field {
                    "position" | "start" | "end" => Some(Ty::Int),
                    "field" => Some(Ty::Text),
                    // A model's span carries its score (S-E).
                    "score" => Some(Ty::Json),
                    _ => None,
                },
            ),
            Ty::TokenWindow => (
                "token_window",
                match field {
                    "ids" => Some(Ty::List(Box::new(Ty::Int))),
                    // A token window's characters are a character window (S-E-55).
                    "chars" => Some(Ty::CharWindow),
                    _ => None,
                },
            ),
            Ty::SectionItem(section) => {
                let spec = self.environment.inputs.get(section);
                let ty = spec.and_then(|spec| {
                    spec.facts.get(field).map(input_fact_type).or_else(|| {
                        (spec.content.iter().any(|content| content.name == *field) || field == "id")
                            .then_some(Ty::Text)
                    })
                });
                ("section", ty)
            }
            Ty::List(item) if matches!(**item, Ty::Message(_) | Ty::ToolResponse) => {
                if self.is_role_view(current.node)
                    && matches!(
                        field,
                        "system_prompt"
                            | "tool_calls"
                            | "tool_responses"
                            | "user_messages"
                            | "assistant_messages"
                            | "system_messages"
                            | "developer_messages"
                    )
                {
                    return Err(self.fail(
                        span,
                        // A role view is a list of messages, not Messages, as Quarry says.
                        format!("Field '{field}' cannot be read from collection<message>"),
                    ));
                }
                let ty = match field {
                    "system_prompt" => Some(Ty::Text),
                    "tool_calls" => Some(Ty::List(Box::new(Ty::ToolCall))),
                    "tool_responses" => Some(Ty::List(Box::new(Ty::ToolResponse))),
                    "user_messages" => Some(Ty::messages(View::User)),
                    "assistant_messages" => Some(Ty::messages(View::Assistant)),
                    "system_messages" => Some(Ty::messages(View::System)),
                    "developer_messages" => Some(Ty::messages(View::Developer)),
                    _ => None,
                };
                ("Messages", ty)
            }
            other => {
                return Err(self.fail(
                    span,
                    format!("Field '{field}' cannot be read from {}", other.describe()),
                ));
            }
        };
        let Some(ty) = ty else {
            // A section item's fields are its declaration's (S-A-33), configuration as
            // Quarry reports it.
            if let Ty::SectionItem(section) = &current.ty {
                // The item's own fields, as its declaration names them: its id, its content
                // fields and its facts.
                let declared: Vec<&str> =
                    self.environment.inputs.get(section).map_or_default(|spec| {
                        (!spec.single)
                            .then_some("id")
                            .into_iter()
                            .chain(spec.content.iter().map(|field| field.name.as_str()))
                            .chain(spec.facts.keys().map(String::as_str))
                            .collect()
                    });
                // At most ten names, then how many more.
                let shown = declared[..declared.len().min(10)].join(", ");
                let listed = match declared.len() {
                    0 => "none".to_owned(),
                    1..=10 => shown,
                    count => format!("{shown} and {} more", count - 10),
                };
                return Err(self
                    .error(
                        ErrorClass::Configuration,
                        span,
                        format!(
                            "Unknown input field {written}.{field}; {section} declares: {listed}"
                        ),
                    )
                    .with_field(format!("inputs.{section}.facts.{field}")));
            }
            let available: Vec<String> = match &current.ty {
                Ty::Message(View::Built) => vec!["content".into(), "role".into()],
                Ty::Message(View::Completion) => vec![
                    "content".into(),
                    "json".into(),
                    "refusal".into(),
                    "role".into(),
                    "tool_calls".into(),
                ],
                Ty::Message(_) | Ty::ToolCall | Ty::ToolResponse | Ty::ToolDefinition => catalog()
                    .surface(owner)
                    .map_or_default(|found| found.fields.clone()),
                Ty::List(_) => vec![
                    "assistant_messages".into(),
                    "developer_messages".into(),
                    "system_messages".into(),
                    "system_prompt".into(),
                    "tool_calls".into(),
                    "tool_responses".into(),
                    "user_messages".into(),
                ],
                _ => Vec::new(),
            };
            let what = if owner == "Messages" {
                "Messages".to_owned()
            } else {
                format!("{owner} item")
            };
            if self.argument_context == ArgumentContext::ModelMethod && current.ty == Ty::ToolCall {
                return Err(self
                    .fail(
                        span,
                        format!(
                            "'{field}' is not a field of ToolCall. Available fields: {}",
                            available.join(", ")
                        ),
                    )
                    .with_code("semantic"));
            }
            return Err(self
                .fail(
                    span,
                    format!(
                        "Unknown field '{field}' on {what}. Available fields: {}",
                        available.join(", ")
                    ),
                )
                .with_code("semantic"));
        };
        Ok(self.intern(Op::Field(field.to_owned()), vec![current.node], ty))
    }

    /// Checks a field of a declared fact, including a read through an alias.
    /// Other JSON values, such as tool arguments, have no load-time field schema.
    fn declared_field(&self, span: Span, node: NodeId, field: &str) -> Result<Option<Ty>> {
        let Some(mut path) = self.input_path(node) else {
            return Ok(None);
        };
        let Some(fact) = self.declared_fact(&path) else {
            return Ok(None);
        };
        let message = if fact.ty == "object" {
            if let Some(member) = fact.fields.get(field) {
                return Ok(Some(input_fact_type(member)));
            }
            path.steps.push(InputStep::Field(field));
            format!("Unknown input field {}", path.label())
        } else {
            let kind =
                if fact.ty == "list" && !matches!(path.steps.last(), Some(InputStep::Index(_))) {
                    "list"
                } else {
                    "scalar"
                };
            format!(
                "Cannot read {} from {kind} {}",
                python_repr(field),
                path.label()
            )
        };
        Err(self
            .error(ErrorClass::Configuration, span, message)
            .with_field(path.configuration_field()))
    }

    fn index(&mut self, span: Span, current: &Typed, op: Op) -> Result<Typed> {
        if self.argument_context == ArgumentContext::ModelMethod
            && current.ty.item() == Some(&Ty::ToolDefinition)
        {
            let verb = if matches!(op, Op::Slice(..)) {
                "slices"
            } else {
                "indexes"
            };
            return Err(self.fail(span, format!(
                "This expression {verb} Tools. Slice `messages`, a view such as `user_messages`, or `tool_calls`"
            )));
        }
        if matches!(op, Op::Index(_))
            && let Some(item) = self
                .completion_schema(current.node)
                .and_then(|s| s.get("items"))
        {
            return Ok(self.intern(op, vec![current.node], completion_schema_type(item)));
        }
        let ty = match (&current.ty, &op) {
            (Ty::List(item), Op::Index(_)) => (**item).clone(),
            (Ty::List(_) | Ty::Text | Ty::Json, Op::Slice(..)) => current.ty.clone(),
            (Ty::Json, Op::Index(_)) => Ty::Json,
            (_, Op::Index(_)) if self.argument_context == ArgumentContext::ModelMethod => {
                return Err(self.fail(
                    span,
                    "only Messages or structured collection values can be indexed for a model",
                ));
            }
            (other, _) => {
                return Err(self.fail(
                    span,
                    format!(
                        "`[...]` reads an item of a list, and this is {}",
                        other.describe()
                    ),
                ));
            }
        };
        Ok(self.intern(op, vec![current.node], ty))
    }
}

fn input_fact_type(fact: &Fact) -> Ty {
    match fact.ty.as_str() {
        "integer" => Ty::Int,
        "number" => Ty::Number,
        "boolean" => Ty::Bool,
        "string" => Ty::Text,
        _ => Ty::Json,
    }
}

/// The type of a map whose values have type `value`: the messages they hold when they are
/// messages, read wherever messages fit (S-C-8), else the list of the values; a bare name
/// and a parenthesized one map alike (S-F-11).
fn map_type(value: &Ty) -> Ty {
    match value {
        Ty::List(item) if matches!(**item, Ty::Message(_) | Ty::ToolResponse) => value.clone(),
        other => Ty::List(Box::new(other.clone())),
    }
}

/// Whether one of `roots` reads a place: `.spans()`, `.extract()` or `inside`.
fn reads_place<'e>(roots: impl Iterator<Item = &'e Expr>) -> bool {
    let mut found = false;
    for root in roots {
        walk(root, &mut |expr, _| {
            if let ExprKind::Postfix { steps, .. } = &expr.kind {
                found |= steps.iter().any(|step| matches!(&step.kind, PostfixKind::Method { name, .. } if name.text == "spans" || name.text == "extract"));
            }
            found |= matches!(expr.kind, ExprKind::Inside { .. });
        });
    }
    found
}

/// Whether a value of `ty` stands for the places it occupies where a list of spans fits: a
/// messages value, a message or a call, or a list of calls (the span concept).
fn completion_schema_type(schema: &serde_json::Value) -> Ty {
    let kind = schema.get("type");
    if kind.is_some_and(serde_json::Value::is_array) {
        return Ty::Text; // The validated schema's only union is string or null.
    }
    match kind.and_then(serde_json::Value::as_str) {
        Some("string") => Ty::Text,
        Some("integer") => Ty::Int,
        Some("number") => Ty::Number,
        Some("boolean") => Ty::Bool,
        Some("array") => Ty::List(Box::new(
            schema.get("items").map_or(Ty::Json, completion_schema_type),
        )),
        _ => Ty::Json,
    }
}

fn is_refusable(op: &Op) -> bool {
    matches!(
        op,
        Op::Model {
            operation: "compiler_form:model.score" | "compiler_form:model.complete",
            ..
        }
    )
}

fn stands_for_places(ty: &Ty) -> bool {
    ty.is_model_input() || matches!(ty, Ty::ToolCall) || *ty == Ty::List(Box::new(Ty::ToolCall))
}

/// An index or slice bound as written, clamped to `i64`: no list is that long, so a larger
/// index reads past the end as any index out of range does, and a larger bound stops at the
/// end it points past, keeping its sign (S-A-17).
fn clamped(raw: &str) -> i64 {
    raw.parse::<i64>()
        .unwrap_or(if raw.trim_start().starts_with('-') {
            i64::MIN
        } else {
            i64::MAX
        })
}

/// The message for `written`, which has no place, where a read needs one (S-F-24); it
/// suggests the spans of `string`.
fn not_conversation_text(written: &str, string: &str) -> String {
    format!(
        "`{written}` is not text of the conversation. Write `{string}.spans(messages)`, or a field such as `m.content` or `c.arguments.command`; a span locates text in the conversation"
    )
}

/// Whether `expr` is a `len(...)` call, through parentheses and an `as` name.
fn is_len_call(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Call { name, .. } => name.text == "len",
        ExprKind::Group(inner) | ExprKind::Bind { value: inner, .. } => is_len_call(inner),
        _ => false,
    }
}

/// The removed call as a whole flow operand, through parentheses.
fn is_called_tools_operand(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Group(inner) => is_called_tools_operand(inner),
        ExprKind::Call { name, .. } => name.text == "called_tools",
        ExprKind::Postfix { steps, .. } => matches!(
            steps.last().map(|step| &step.kind),
            Some(PostfixKind::Method { name, .. }) if name.text == "called_tools"
        ),
        _ => false,
    }
}

/// The operands of an `and`, through parentheses and the `and`s directly inside it.
fn flatten_and<'e>(expr: &'e Expr, out: &mut Vec<&'e Expr>) {
    match &expr.kind {
        ExprKind::And(operands) => {
            for operand in operands {
                flatten_and(operand, out);
            }
        }
        ExprKind::Group(inner)
            if matches!(inner.kind, ExprKind::And(_) | ExprKind::Bind { .. }) =>
        {
            flatten_and(inner, out);
        }
        _ => out.push(expr),
    }
}

/// One operand of a comparison, as its errors quote it.
struct Side<'e> {
    /// Its text.
    text: String,
    /// The literal it is, when it is one.
    literal: Option<&'e Literal>,
    /// Whether it reads a variable the rule declares, whose only read a rewrite that drops
    /// it may be (C-71).
    reads_variable: bool,
}

/// The value of a written argument, by position or by name.
fn argument_value(argument: &Argument) -> &Expr {
    match argument {
        Argument::Positional(value) | Argument::Named { value, .. } => value,
    }
}

/// `text` cut around `string`'s spans of it, which can lie nowhere else.
fn own_spans_cut(text: &str, string: &str) -> String {
    format!("{text}.extract({string}.spans({text}))")
}

/// Why `receiver`, a whole item or a list of them, cannot be cut around a list of spans,
/// with the rewrite that cuts its one text around a declared string's spans, `cut`
/// (`own_cut`), when there is one. A list of messages also gives one span's text, which
/// `messages` says.
fn several_texts_cut(receiver: &str, messages: bool, cut: Option<&str>) -> String {
    let such_as = cut.map_or_else(String::new, |cut| format!(", such as `{cut}`"));
    let one_span = if messages {
        format!(", or `{receiver}.extract()` of one span for that span's text")
    } else {
        String::new()
    };
    format!(
        "`{receiver}` holds more than one text. Write the text of one message or argument, cut \
         around its own spans{such_as}{one_span}"
    )
}

/// The literal `expr` writes, through parentheses.
fn literal_of(expr: &Expr) -> Option<&Literal> {
    match &expr.kind {
        ExprKind::Literal(literal) => Some(literal),
        ExprKind::Group(inner) => literal_of(inner),
        _ => None,
    }
}

fn is_literal(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Literal(_) => true,
        ExprKind::Group(inner) => is_literal(inner),
        _ => false,
    }
}

fn pattern_op(op: PatternOp) -> &'static str {
    match op {
        PatternOp::Contains => "contains",
        PatternOp::Compare(CompareOp::Eq(_)) => "==",
        PatternOp::Compare(CompareOp::Ne) => "!=",
        PatternOp::Compare(CompareOp::Gt) => ">",
        PatternOp::Compare(CompareOp::Lt) => "<",
        PatternOp::Compare(CompareOp::Ge) => ">=",
        PatternOp::Compare(CompareOp::Le) => "<=",
    }
}

/// Whether a comparison takes a value of type `ty` as an operand.
fn comparable(ty: &Ty) -> bool {
    matches!(
        ty,
        Ty::Bool | Ty::Int | Ty::Number | Ty::Text | Ty::Null | Ty::Json | Ty::CharWindow
    )
}

/// What a whole item of type `ty` is, for a reason that says why a test of it fails.
fn whole_item(ty: &Ty) -> &'static str {
    match ty {
        Ty::ToolResponse => {
            "a whole tool response, the message that holds the tool's output, not its text"
        }
        Ty::ToolDefinition => "a whole tool definition, which has several texts",
        Ty::SectionItem(_) => "a whole input item, which has several values",
        _ => "a whole message or tool call, which has several texts",
    }
}

/// Whether the text written at `outer` holds that written at `inner`.
fn encloses(outer: Span, inner: Span) -> bool {
    outer.start.offset <= inner.start.offset && inner.end.offset <= outer.end.offset
}

/// The name a hint's comprehension over items of type `ty` binds, before `unbound_name`
/// makes it free.
fn item_binder(ty: &Ty) -> &'static str {
    match ty {
        Ty::ToolCall => "c",
        Ty::ToolResponse => "r",
        Ty::ToolDefinition => "t",
        Ty::SectionItem(_) => "i",
        _ => "m",
    }
}

/// Whether a value of `ty` is a whole message, call or messages value, which holds several
/// texts (S-D-25).
fn several_texts(ty: &Ty) -> bool {
    match ty {
        Ty::Message(_) | Ty::ToolCall | Ty::ToolResponse => true,
        Ty::List(item) => several_texts(item),
        _ => false,
    }
}

/// A type both branches of `if ... else` fit.
fn join(a: &Ty, b: &Ty) -> Option<Ty> {
    match (a, b) {
        _ if a == b => Some(a.clone()),
        (Ty::Int | Ty::Number, Ty::Int | Ty::Number) => Some(Ty::Number),
        (Ty::Null, other) | (other, Ty::Null) => Some(other.clone()),
        (Ty::Json, other) | (other, Ty::Json)
            if matches!(other, Ty::Text | Ty::Int | Ty::Number | Ty::Bool) =>
        {
            Some(Ty::Json)
        }
        _ if a.is_model_input() && b.is_model_input() => Some(joined_messages(a, b)),
        _ => None,
    }
}

/// Model expression types as named in diagnostics about text content.
fn expression_type(ty: &Ty) -> String {
    match ty {
        Ty::List(item) => format!("{}[]", expression_type(item)),
        Ty::ToolCall => "ToolCall".into(),
        Ty::Int => "int".into(),
        other => other.describe(),
    }
}

/// Two model inputs as one: messages of the conversation keep their origins (S-F-24), so
/// they are read as `messages` is; a message the rule built has no place, and nor does any
/// list that holds one.
fn joined_messages(a: &Ty, b: &Ty) -> Ty {
    if contains_built(a) || contains_built(b) {
        Ty::messages(View::Built)
    } else {
        Ty::messages(View::All)
    }
}

/// Whether a value holds a message the rule built, which has no place (S-F-24).
fn contains_built(ty: &Ty) -> bool {
    match ty {
        Ty::Message(View::Built) => true,
        Ty::List(item) => contains_built(item),
        _ => false,
    }
}

/// The static kind of a scalar type, for S-A-9's load check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Bool,
    Number,
    Text,
    Null,
}

impl Kind {
    fn describe(self) -> &'static str {
        match self {
            Kind::Bool => "a boolean",
            Kind::Number => "a number",
            Kind::Text => "text",
            Kind::Null => "null",
        }
    }
}

fn kind(ty: &Ty) -> Option<Kind> {
    match ty {
        Ty::Bool => Some(Kind::Bool),
        Ty::Int | Ty::Number => Some(Kind::Number),
        Ty::Text | Ty::CharWindow => Some(Kind::Text),
        Ty::Null => Some(Kind::Null),
        _ => None,
    }
}

/// `literal` written in the kind `to`, as the load error shows it: `1` as `"1"`.
fn rewrite_literal(literal: &Literal, to: Kind) -> Option<String> {
    let text = match &literal.kind {
        LiteralKind::Number { raw, negative } => {
            format!("{}{raw}", if *negative { "-" } else { "" })
        }
        LiteralKind::True => "true".into(),
        LiteralKind::False => "false".into(),
        LiteralKind::String(raw) => decode_text(raw).ok()?,
        _ => return None,
    };
    match to {
        Kind::Text => Some(format!("\"{text}\"")),
        // Only a number a rule can write, so the comparison shown loads.
        Kind::Number if number_literal(&text).is_some() => Some(text),
        Kind::Bool if text == "true" || text == "false" => Some(text),
        _ => None,
    }
}

/// Whether a value of type `ty` fits a parameter that accepts `accepted`.
fn fits(ty: &Ty, accepted: &TypeName) -> bool {
    match accepted {
        TypeName::Union(alternatives) => {
            alternatives.iter().any(|alternative| fits(ty, alternative))
        }
        TypeName::Boolean => matches!(ty, Ty::Bool),
        TypeName::Integer => matches!(ty, Ty::Int | Ty::Json),
        TypeName::Number => matches!(ty, Ty::Int | Ty::Number | Ty::Json),
        TypeName::String => matches!(ty, Ty::Text | Ty::Json | Ty::CharWindow),
        TypeName::Null => matches!(ty, Ty::Null),
        TypeName::Object => matches!(ty, Ty::Json),
        TypeName::Collection(None) => matches!(ty, Ty::List(_) | Ty::Text | Ty::Json),
        TypeName::Collection(Some(item)) => match ty {
            Ty::List(element) => fits(element, item),
            Ty::Json => **item == TypeName::String,
            _ => false,
        },
        TypeName::ModelInput => ty.is_model_input(),
        TypeName::ModelReference => matches!(ty, Ty::Model(_)),
        TypeName::TextReference => matches!(ty, Ty::TextReference),
        TypeName::StringVariable => matches!(ty, Ty::Strings),
        TypeName::Record(record) => match *record {
            "message" => matches!(ty, Ty::Message(_) | Ty::ToolResponse),
            "tool_call" => matches!(ty, Ty::ToolCall),
            "tool_response" => matches!(ty, Ty::ToolResponse),
            "tool_definition" => matches!(ty, Ty::ToolDefinition),
            "span" => matches!(ty, Ty::Span),
            "token_window" => matches!(ty, Ty::TokenWindow),
            "char_window" => matches!(ty, Ty::CharWindow),
            _ => false,
        },
    }
}

/// The type a catalog return type names.
fn return_type(name: &str) -> Ty {
    match parse_type(name) {
        Some(TypeName::Boolean) => Ty::Bool,
        Some(TypeName::Integer) => Ty::Int,
        Some(TypeName::Number) => Ty::Number,
        Some(TypeName::String) => Ty::Text,
        Some(TypeName::Record("message")) => Ty::Message(View::Completion),
        Some(TypeName::ModelInput) => Ty::messages(View::Built),
        Some(TypeName::Collection(Some(item))) => Ty::List(Box::new(match *item {
            TypeName::Record("tool_call") => Ty::ToolCall,
            TypeName::Record("tool_response") => Ty::ToolResponse,
            TypeName::Record("span") => Ty::Span,
            TypeName::Record("token_window") => Ty::TokenWindow,
            TypeName::Record("char_window") => Ty::CharWindow,
            TypeName::ModelInput => Ty::messages(View::All),
            _ => Ty::Text,
        })),
        _ => Ty::Json,
    }
}

/// The type of a surface field, as the catalog names it.
fn field_type(name: &str, view: View) -> Ty {
    match parse_type(name) {
        Some(TypeName::Union(alternatives)) => alternatives
            .iter()
            .find(|alternative| **alternative != TypeName::Null)
            .map_or(Ty::Null, |alternative| field_type_of(alternative, view)),
        Some(ty) => field_type_of(&ty, view),
        None => Ty::Json,
    }
}

fn field_type_of(ty: &TypeName, view: View) -> Ty {
    match ty {
        TypeName::String => Ty::Text,
        TypeName::Integer => Ty::Int,
        TypeName::Number => Ty::Number,
        TypeName::Boolean => Ty::Bool,
        TypeName::Record("tool_call") => Ty::ToolCall,
        TypeName::Record("tool_response") => Ty::ToolResponse,
        TypeName::Record("message") => Ty::Message(view),
        TypeName::Collection(Some(item)) => Ty::List(Box::new(field_type_of(item, view))),
        _ => Ty::Json,
    }
}

/// The operations a replacement calls on a model, `model("...").op(`.
fn model_operations(replacement: &str) -> Vec<&str> {
    let mut found = Vec::new();
    let mut rest = replacement;
    while let Some(start) = rest.find("model(\"") {
        let preceded_by_word = rest[..start]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_alphanumeric() || c == '_');
        let after = &rest[start + "model(\"".len()..];
        rest = after;
        if preceded_by_word {
            continue;
        }
        let Some(close) = after.find('"') else { break };
        let Some(method) = after[close + 1..].strip_prefix(").") else {
            continue;
        };
        let end = method
            .find(|c: char| !(c.is_alphanumeric() || c == '_'))
            .unwrap_or(method.len());
        if end > 0 && method[end..].starts_with('(') {
            found.push(&method[..end]);
        }
    }
    found
}

/// The type of a messages value derived from one of `receiver`'s type: a single message
/// gives a messages value of its view (S-A-21).
fn derived_ty(receiver: &Ty) -> Ty {
    match receiver {
        Ty::Message(view) => Ty::messages(*view),
        other => other.clone(),
    }
}

/// Python charges one conjunction of `count` nodes per subset before expanding a direct
/// string-set predicate. Check that work without constructing the subsets.
fn exceeds_string_set_budget(size: usize, count: u64) -> bool {
    let Ok(count) = usize::try_from(count) else {
        return false;
    };
    if count <= 1 || count >= size {
        return false;
    }
    let limit = u128::from(COMPILE_WORK_LIMIT) / count as u128;
    let mut subsets = 1;
    for i in 1..=count.min(size - count) {
        subsets = subsets * (size - i + 1) as u128 / i as u128;
        if subsets > limit {
            return true;
        }
    }
    false
}

/// The expressions of `rule` a capture's bind or read can stand in: its condition, then its
/// variables.
fn roots_of(rule: &ast::Rule) -> impl Iterator<Item = &Expr> {
    std::iter::once(&rule.condition).chain(rule.variables.iter().map(|binding| &binding.value))
}
