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

//! The well-formedness checks of a declaration, which `RuleParseError` reports before any
//! rule is linked or typed (S-F-1, S-F-3, S-F-6, S-F-11, S-F-13, S-F-23, S-F-41, S-C-21, S-D-1
//! to S-D-3, S-D-10, S-D-12): blocks, metadata, string declarations, variables, parameters,
//! call arguments and the positions that take one written value.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::literal::{DecodeError, decode_text, raw_text};
use super::walk::{children, walk, walk_with_depth};
use crate::foundation::catalog::Callable;
use crate::foundation::catalog::catalog;
use crate::foundation::ir::Pattern;
use crate::load::{ErrorClass, LoadError};
use crate::pattern::compiled::{StringFormError, modifiers};
use crate::syntax::Span;
use crate::syntax::ast::{
    self, Argument, Declaration, Expr, ExprKind, Literal, LiteralKind, Modifier, PostfixKind,
};

/// The most expression nodes one variable's expansion, or a declaration's value reads, may
/// hold (S-F-41).
pub const MAX_EXPANSION: usize = 50_000;

/// The most patterns one string declares (S-D-1).
const MAX_STRING_ARRAY: usize = 1_000;

/// Checks every declaration's form.
///
/// # Errors
///
/// The first `RuleParseError`, in declaration order.
pub fn well_formed(declarations: &[(String, Arc<str>, Declaration)]) -> Result<(), LoadError> {
    for (source, _, declaration) in declarations {
        let name = match declaration {
            Declaration::Rule(rule) => &rule.name,
            Declaration::Value(value) => &value.name,
        };
        // A name that does not decode is reported by linking (S-F-2); here it names the
        // error as written.
        let name = decode_text(&name.raw).unwrap_or_else(|_| name.raw.clone());
        let fail = |(at, detail): Failure| LoadError::parse(&name, source, at.start, detail);
        // S-D-1 to S-D-3, S-D-10, S-D-12: a malformed `strings:` entry is `string_declaration`.
        let declaration_fail = |error: FormError| match error {
            FormError::Form(failure) => fail(failure).with_code("string_declaration"),
            FormError::Validation((at, detail)) => {
                LoadError::located(ErrorClass::Validation, &name, source, at.start, detail)
                    .with_code("string_declaration")
            }
        };
        match declaration {
            Declaration::Rule(rule) => {
                metadata_form(rule).map_err(|error| match error {
                    FormError::Form(failure) => fail(failure),
                    // Quarry reads a private rule's category as Python text and refuses
                    // one that is not UTF-8 when it validates the composition.
                    FormError::Validation(_) => LoadError::composition(
                        &name,
                        source,
                        "invalid_category",
                        "metadata.category must be valid UTF-8 text",
                    ),
                })?;
                strings(&rule.strings).map_err(declaration_fail)?;
                rule_form(rule).map_err(fail)?;
            }
            Declaration::Value(value) => {
                strings(&value.strings).map_err(declaration_fail)?;
                expression_form(&value.value).map_err(fail)?;
                text_refs(&value.value, false).map_err(fail)?;
            }
        }
    }
    Ok(())
}

type Failure = (Span, String);

/// A failure of a check that can also meet a feature the engine does not run yet.
enum FormError {
    /// The text is not well formed.
    Form(Failure),
    /// Well formed text the declaration cannot hold, which Quarry reports at
    /// validation.
    Validation(Failure),
}

impl From<Failure> for FormError {
    fn from(failure: Failure) -> FormError {
        FormError::Form(failure)
    }
}

/// S-F-3: each key once, each value text.
fn metadata_form(rule: &ast::Rule) -> Result<(), FormError> {
    let mut keys = BTreeSet::new();
    for item in &rule.metadata {
        if !keys.insert(item.key.text.as_str()) {
            // C-68: a repeated metadata key fails to load.
            return Err(FormError::Form((
                item.span,
                format!("metadata key '{}' declared twice", item.key.text),
            )));
        }
        decode_text(&item.value.raw).map_err(|error| {
            let detail = format!("metadata {} {error}", item.key.text);
            match error {
                DecodeError::Surrogate if rule.private.is_some() && item.key.text == "category" => {
                    FormError::Validation((item.span, detail))
                }
                _ => FormError::Form((item.span, detail)),
            }
        })?;
    }
    Ok(())
}

fn rule_form(rule: &ast::Rule) -> Result<(), Failure> {
    for binding in &rule.variables {
        expression_form(&binding.value)?;
    }
    let mut parameters = BTreeSet::new();
    for parameter in &rule.parameters {
        if !parameters.insert(parameter.name.text.as_str()) {
            return Err((
                parameter.span,
                format!(
                    "parameters: duplicate definition of '{}'",
                    parameter.name.text
                ),
            ));
        }
    }
    if let Some(conversation) = &rule.conversation {
        expression_form(conversation)?;
    }
    expression_form(&rule.condition)?;
    if let Some(collect) = &rule.collect {
        expression_form(collect)?;
    }
    // The checks of the whole rule, after its blocks.
    for root in rule_roots(rule) {
        text_refs(root, false)?;
    }
    for binding in &rule.variables {
        text_refs(&binding.value, true)?;
    }
    variables(rule)?;
    if rule.conversation.is_some() && rule.imports.is_empty() {
        return Err((
            rule.span,
            "only a rule with imports: declares conversation:".to_owned(),
        ));
    }
    Ok(())
}

fn rule_roots(rule: &ast::Rule) -> impl Iterator<Item = &Expr> {
    std::iter::once(&rule.condition)
        .chain(rule.collect.as_ref())
        .chain(rule.conversation.as_ref())
}

/// S-D-1 to S-D-3, S-D-10 and S-D-12.
fn strings(strings: &[ast::StringDef]) -> Result<(), FormError> {
    let mut names = BTreeSet::new();
    for string in strings {
        let name = &string.name.text;
        let fail = |detail: String| FormError::Form((string.span, detail));
        let mut seen = BTreeSet::new();
        let (mut nocase, mut fullword, mut base64, mut regex) = (false, false, false, false);
        let (mut valid, mut before, mut after) = (None, None, None);
        for modifier in &string.modifiers {
            let word = match modifier {
                Modifier::Flag(flag) => flag.text.as_str(),
                Modifier::Valid(_) => "valid",
                Modifier::Before(_) => "before",
                Modifier::After(_) => "after",
            };
            if !seen.insert(word) {
                // C-47: every modifier is written once.
                return Err(fail(format!("A string names `{word}` twice")));
            }
            match modifier {
                Modifier::Flag(flag) => match flag.text.as_str() {
                    "nocase" => nocase = true,
                    "fullword" => fullword = true,
                    "base64" => base64 = true,
                    _ => regex = true,
                },
                Modifier::Valid(text) => valid = Some(decode_text(&text.raw).unwrap_or_default()),
                Modifier::Before(text) => before = Some(raw_text(&text.raw).to_owned()),
                Modifier::After(text) => after = Some(raw_text(&text.raw).to_owned()),
            }
        }
        let patterns = match &string.value.kind {
            LiteralKind::Array(items) => items.as_slice(),
            _ => std::slice::from_ref(&string.value),
        };
        // Both source and archive loads check the modifiers and require at least one pattern.
        modifiers(
            &Pattern {
                patterns: patterns
                    .iter()
                    .map(|pattern| match &pattern.kind {
                        LiteralKind::String(raw) => raw_text(raw).to_owned(),
                        _ => String::new(), // Non-text patterns get their own diagnostic below.
                    })
                    .collect(),
                nocase,
                fullword,
                base64,
                regex,
                valid,
                before,
                after,
            },
            name,
        )
        .map_err(|error| match error {
            StringFormError::Modifier(message) => fail(message),
            StringFormError::EmptyPatterns(message) => fail(format!(
                "strings: {message}, as in `{name} = [\"...\"]`, or remove {name}"
            )),
        })?;
        if !names.insert(name.as_str()) {
            return Err(fail(format!(
                "strings: duplicate definition of '{name}'; give each string its own name, or \
                 list its patterns in one array: `{name} = [...]`"
            )));
        }
        if patterns.len() > MAX_STRING_ARRAY {
            return Err(fail(format!(
                "String array too large: {} items. Maximum allowed is {MAX_STRING_ARRAY}.",
                patterns.len()
            )));
        }
        for pattern in patterns {
            if matches!(pattern.kind, LiteralKind::Array(_)) {
                return Err(FormError::Validation((
                    string.span,
                    format!("String '{name}' nests an array inside an array"),
                )));
            }
            let LiteralKind::String(raw) = &pattern.kind else {
                // C-46: a pattern is text.
                return Err(fail(format!(
                    "strings: {name} lists `{}`, which is not a string literal; write it in quotes",
                    literal_text(pattern)
                )));
            };
            if !regex {
                decode_text(raw)
                    .map_err(|error| fail(format!("strings: {name}'s pattern {error}")))?;
            }
        }
    }
    Ok(())
}

/// The source text of a literal, as an error quotes it.
fn literal_text(literal: &Literal) -> String {
    match &literal.kind {
        LiteralKind::String(raw) => raw.clone(),
        LiteralKind::Number { raw, negative } => {
            format!("{}{raw}", if *negative { "-" } else { "" })
        }
        LiteralKind::True => "true".into(),
        LiteralKind::False => "false".into(),
        LiteralKind::Null => "null".into(),
        LiteralKind::Array(items) => format!(
            "[{}]",
            items
                .iter()
                .map(literal_text)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// S-F-11, S-F-41, and the `as` names a variable may not take.
fn variables(rule: &ast::Rule) -> Result<(), Failure> {
    let reserved: BTreeSet<&str> = catalog()
        .reserved_variable_names
        .iter()
        .map(String::as_str)
        .collect();
    let groups: BTreeSet<&str> = rule.imports.iter().map(|g| g.name.text.as_str()).collect();
    let mut declared: BTreeMap<&str, &ast::Binding> = BTreeMap::new();
    for binding in &rule.variables {
        let name = binding.name.text.as_str();
        if declared.insert(name, binding).is_some() {
            return Err((
                binding.span,
                format!("variables: duplicate definition of '{name}'"),
            ));
        }
    }
    let as_roots = rule
        .variables
        .iter()
        .map(|binding| &binding.value)
        .chain(rule_roots(rule));
    for root in as_roots {
        let mut collision = None;
        walk(root, &mut |expr, _| {
            let bound = match &expr.kind {
                ExprKind::Bind { name, .. }
                | ExprKind::In {
                    capture: Some(name),
                    ..
                } => Some(name),
                _ => None,
            };
            if let Some(name) = bound
                && collision.is_none()
                && declared.contains_key(name.text.as_str())
            {
                collision = Some((expr.span, name.text.clone()));
            }
        });
        if let Some((span, name)) = collision {
            return Err((
                span,
                format!(
                    "variables: '{name}' conflicts with `as {name}`; rename the declaration or the `as` binding"
                ),
            ));
        }
    }
    for binding in &rule.variables {
        let name = binding.name.text.as_str();
        if reserved.contains(name) {
            return Err((
                binding.span,
                format!("variables: '{name}' shadows a reserved DSL name"),
            ));
        }
        if groups.contains(name) {
            return Err((
                binding.span,
                format!("variables: '{name}' is the name of an import group"),
            ));
        }
    }
    let order: Vec<&str> = rule
        .variables
        .iter()
        .map(|binding| binding.name.text.as_str())
        .collect();
    let expanded = expansions(&order, &declared)?;
    // The checker types a variable at each read site (S-F-11), so a condition reading
    // variables nests as deep as its expansion; the bound keeps that recursion as deep as one
    // text's own nesting may be.
    for root in rule_roots(rule) {
        let (size, depth) = expanded_form(root, &declared, &expanded);
        if depth > MAX_EXPANDED_DEPTH {
            return Err((root.span, NESTED_TOO_DEEPLY.to_owned()));
        }
        // S-F-41: the bound holds for the condition, `collect:` and `conversation:` with their
        // variables in place too, as Python's budget for each substituted expression does.
        let subject = if std::ptr::eq(root, &raw const rule.condition) {
            "the resolved condition"
        } else if rule
            .collect
            .as_ref()
            .is_some_and(|collect| std::ptr::eq(root, collect))
        {
            "the resolved collect expression"
        } else {
            "the resolved conversation expression"
        };
        if !rule.variables.is_empty() && size > MAX_EXPANSION {
            return Err((
                root.span,
                format!("variables: {subject} exceeds {MAX_EXPANSION} expression nodes"),
            ));
        }
    }
    Ok(())
}

/// The deepest an expression may nest with every variable it reads in place, in expression
/// levels: as deep as one rule text may nest without variables (`MAX_DEPTH` tree levels hold
/// at most about 590 expression levels), and above the depth Python's parser accepts.
const MAX_EXPANDED_DEPTH: usize = 600;

const NESTED_TOO_DEEPLY: &str = "the rule is nested too deeply to parse, with its variables in \
    place; split it into several rules";

/// Each variable's expanded node count and depth (S-F-41), bottom-up in an explicit stack, so
/// a long chain of variables neither recurses nor is counted twice, in declaration order.
fn expansions<'r>(
    order: &[&'r str],
    declared: &BTreeMap<&'r str, &'r ast::Binding>,
) -> Result<BTreeMap<&'r str, (usize, usize)>, Failure> {
    let mut done: BTreeMap<&'r str, (usize, usize)> = BTreeMap::new();
    for start in order {
        let mut stack: Vec<&'r str> = vec![start];
        let mut open: BTreeSet<&'r str> = BTreeSet::new();
        while let Some(&name) = stack.last() {
            if done.contains_key(name) {
                stack.pop();
                continue;
            }
            let binding = declared[name];
            let pending: Vec<&'r str> = variable_reads(&binding.value, declared)
                .into_iter()
                .map(|(read, _)| read)
                .filter(|read| !done.contains_key(read))
                .collect();
            if pending.is_empty() {
                let (size, depth) = expanded_form(&binding.value, declared, &done);
                if size > MAX_EXPANSION {
                    return Err((
                        binding.span,
                        format!(
                            "variables: expansion of '{name}' exceeds {MAX_EXPANSION} expression \
                             nodes"
                        ),
                    ));
                }
                if depth > MAX_EXPANDED_DEPTH {
                    return Err((binding.span, NESTED_TOO_DEEPLY.to_owned()));
                }
                done.insert(name, (size, depth));
                open.remove(name);
                stack.pop();
                continue;
            }
            if !open.insert(name) {
                return Err((
                    binding.span,
                    format!("variables: cyclic reference involving '{name}'"),
                ));
            }
            for read in pending {
                if open.contains(read) {
                    return Err((
                        declared[read].span,
                        format!("variables: cyclic reference involving '{read}'"),
                    ));
                }
                stack.push(read);
            }
        }
    }
    Ok(done)
}

/// The variables `expr` reads that no comprehension around the read binds, each with the
/// depth of the read.
fn variable_reads<'r>(
    expr: &'r Expr,
    declared: &BTreeMap<&'r str, &'r ast::Binding>,
) -> Vec<(&'r str, usize)> {
    let mut reads = Vec::new();
    walk_with_depth(expr, &mut |expr, bound, depth| {
        if let ExprKind::Name(read) = &expr.kind
            && let Some((name, _)) = declared.get_key_value(read.text.as_str())
            && !bound.contains(&read.text.as_str())
        {
            reads.push((*name, depth));
        }
    });
    reads
}

/// The nodes of a `matches { }` block's tests beyond the values the walk visits: each test's
/// operator and literal, and its field when it names one, as Python counts them (S-F-41).
fn block_tests_size(expr: &Expr) -> usize {
    match &expr.kind {
        ExprKind::Matches { tests, .. } => tests
            .iter()
            .map(|test| 2 + usize::from(matches!(test.subject, ast::Subject::Field(_))))
            .sum(),
        _ => 0,
    }
}

/// The node count and depth of `expr` with each variable it reads replaced by its expansion,
/// from the expansions in `done`, which hold every variable `expr` reads.
fn expanded_form<'r>(
    expr: &'r Expr,
    declared: &BTreeMap<&'r str, &'r ast::Binding>,
    done: &BTreeMap<&'r str, (usize, usize)>,
) -> (usize, usize) {
    let mut size = 0usize;
    let mut depth = 0usize;
    walk_with_depth(expr, &mut |expr, _, at| {
        size += 1 + block_tests_size(expr);
        depth = depth.max(at);
    });
    for (read, at) in variable_reads(expr, declared) {
        let (read_size, read_depth) = done[read];
        size = size - 1 + read_size;
        // A read counts as a level of its own, as the checker recurses through it, so a
        // chain of aliases nests as deep as it is long.
        depth = depth.max(at + read_depth);
    }
    (size, depth)
}

/// An authored window distance must fit a positive unsigned 64-bit integer (S-C-21).
pub(super) fn within_distance(raw: &str) -> Result<u64, &'static str> {
    let bound = raw
        .parse::<u64>()
        .map_err(|_| "oversized integer literal for within: maximum is 18446744073709551615")?;
    if bound == 0 {
        return Err("within: 0 can never match; the distance must be at least 1");
    }
    Ok(bound)
}

/// The expression-level checks: `within:` distances, list literals, call arguments and
/// method receivers.
fn expression_form(root: &Expr) -> Result<(), Failure> {
    let mut failure: Option<Failure> = None;
    walk(root, &mut |expr, _| {
        if failure.is_some() {
            return;
        }
        if let Err(detail) = expression(expr) {
            failure = Some((expr.span, detail));
        }
    });
    failure.map_or(Ok(()), Err)
}

fn expression(expr: &Expr) -> Result<(), String> {
    match &expr.kind {
        ExprKind::Bind { name, .. }
        | ExprKind::In {
            capture: Some(name),
            ..
        } if name.text == "params" => {
            return Err("'params' is reserved for declared rule parameters".to_owned());
        }
        ExprKind::Flow {
            within: Some(within),
            ..
        } => {
            within_distance(&within.raw).map_err(str::to_owned)?;
        }
        ExprKind::Call { name, arguments } => {
            if let Some(item) = call_target(&name.text) {
                place(item, arguments)?;
            }
        }
        ExprKind::Postfix { base, steps } => {
            for (index, step) in steps.iter().enumerate() {
                if let PostfixKind::Method { name, arguments } = &step.kind {
                    let receiver = (index == 0).then_some(&**base);
                    match method_target(receiver, &name.text)? {
                        Target::Callable(item) => {
                            place(item, arguments)?;
                        }
                        Target::Transform => transform_argument(arguments)?,
                        Target::Rejected => {}
                    }
                }
            }
        }
        ExprKind::Conditional {
            then, otherwise, ..
        } => {
            for branch in [then, otherwise] {
                if matches!(
                    &branch.kind,
                    ExprKind::Literal(Literal {
                        kind: LiteralKind::Array(_),
                        ..
                    })
                ) {
                    return Err("a list literal is not supported in `if ... else`".to_owned());
                }
            }
        }
        _ => {}
    }
    for child in children(expr) {
        let allowed = matches!(
            (&expr.kind, child),
            (ExprKind::In { haystack, .. }, _) if std::ptr::eq(&raw const **haystack, child)
        );
        if !allowed
            && let ExprKind::Literal(Literal {
                kind: LiteralKind::Array(_),
                ..
            }) = &child.kind
        {
            return Err(format!(
                "a list literal is not supported {}",
                list_site(expr, child)
            ));
        }
    }
    Ok(())
}

fn list_site(parent: &Expr, child: &Expr) -> String {
    match &parent.kind {
        ExprKind::Compare { op, left, .. } => {
            let side = if std::ptr::eq(&raw const **left, child) { "left" } else { "right" };
            let spelled = match op {
                ast::CompareOp::Eq(ast::Equality::Canonical) => "==",
                ast::CompareOp::Eq(_) => "=",
                ast::CompareOp::Ne => "!=",
                ast::CompareOp::Gt => ">",
                ast::CompareOp::Lt => "<",
                ast::CompareOp::Ge => ">=",
                ast::CompareOp::Le => "<=",
            };
            format!("as the {side} operand of `{spelled}`")
        }
        ExprKind::Call { name, .. } => format!("as an argument to {}()", name.text),
        ExprKind::Flow { .. } => "as an operand of a flow operator".to_owned(),
        ExprKind::Contains { .. } => "as the right operand of `contains`; use `contains_any [...]` to match any of several strings".to_owned(),
        ExprKind::Conditional { .. } => "in `if ... else`".to_owned(),
        ExprKind::Bind { .. } => "before `as`".to_owned(),
        ExprKind::Not(_) => "as the operand of `not`".to_owned(),
        _ => "here".to_owned(),
    }
}

fn transform_argument(arguments: &[Argument]) -> Result<(), String> {
    match arguments {
        [Argument::Positional(Expr {
            kind: ExprKind::Literal(Literal {
                kind: LiteralKind::String(_),
                ..
            }),
            ..
        })] => Ok(()),
        _ => Err("`.transform()` takes one transform name, a string literal: write `messages.transform(\"decoder\")`".to_owned()),
    }
}

/// S-F-13: `text_ref` stands alone as a `variables:` value, or, deprecated (C-126), as the
/// whole argument of a model operation. A legacy score's policy reference passes this check
/// so validation can reject the removed call with its migration guidance (C-128).
fn text_refs(root: &Expr, variable: bool) -> Result<(), Failure> {
    let mut allowed: Vec<*const Expr> = Vec::new();
    if variable && is_text_ref(root) {
        allowed.push(root);
    }
    walk(root, &mut |expr, _| {
        // Let the linker give the migration diagnostic for the version 1 score call (C-128).
        if let ExprKind::Call { name, arguments } = &expr.kind
            && name.text == "llm_score"
            && let [_, Argument::Positional(policy), _] = arguments.as_slice()
            && is_text_ref(policy)
        {
            allowed.push(policy);
        }
        if let ExprKind::Postfix { base, steps } = &expr.kind
            && matches!(&base.kind, ExprKind::Call { name, .. } if name.text == "model")
        {
            for step in steps {
                if let PostfixKind::Method { arguments, .. } = &step.kind {
                    for argument in arguments {
                        let (Argument::Positional(value) | Argument::Named { value, .. }) =
                            argument;
                        if is_text_ref(value) {
                            allowed.push(value);
                        }
                    }
                }
            }
        }
    });
    let mut failure = None;
    walk(root, &mut |expr, _| {
        let ExprKind::Call { arguments, .. } = &expr.kind else {
            return;
        };
        if failure.is_some() || !is_text_ref(expr) || allowed.contains(&std::ptr::from_ref(expr)) {
            return;
        }
        let text = match arguments.as_slice() {
            [
                Argument::Positional(Expr {
                    kind:
                        ExprKind::Literal(Literal {
                            kind: LiteralKind::String(raw),
                            ..
                        }),
                    ..
                }),
            ] => decode_text(raw).unwrap_or_else(|_| "<name>".to_owned()),
            _ => "<name>".to_owned(),
        };
        failure = Some((
            expr.span,
            format!(
                "text_ref(\"{text}\") must stand alone as a `variables:` value: declare the text \
                 once, as `policy = text_ref(\"{text}\")` under `variables:`, and read it by that name"
            ),
        ));
    });
    failure.map_or(Ok(()), Err)
}

fn is_text_ref(expr: &Expr) -> bool {
    matches!(&expr.kind, ExprKind::Call { name, .. } if name.text == "text_ref")
}

/// The catalog callable a call of `name` without a receiver is checked against.
#[must_use]
pub fn call_target(name: &str) -> Option<&'static Callable> {
    catalog().function(name)
}

/// What a method call is checked against.
#[derive(Debug)]
pub enum Target {
    /// A catalog callable.
    Callable(&'static Callable),
    /// `messages.transform("name")`.
    Transform,
    /// A method the catalog's rejected spellings name, such as `.lower()`.
    Rejected,
}

/// The surfaces a conversation method may be written on.
const METHOD_RECEIVERS: [&str; 2] = ["messages", "conversation"];

/// The catalog callable `.method(...)` on `receiver` is checked against, as Python's
/// transformer finds it; `receiver` is `None` for a value computed by an earlier step.
///
/// # Errors
///
/// The `RuleParseError` detail for a method no receiver of this kind has.
pub fn method_target(receiver: Option<&Expr>, method: &str) -> Result<Target, String> {
    let catalog = catalog();
    let kind = receiver.map(|receiver| &receiver.kind);
    if let Some(ExprKind::Call { name, .. }) = kind
        && name.text == "model"
    {
        return catalog
            .method("model", method)
            .map(Target::Callable)
            .ok_or_else(|| format!("model references do not support '.{method}()'"));
    }
    let on_conversation = matches!(kind, Some(ExprKind::Name(name)) if METHOD_RECEIVERS.contains(&name.text.as_str()));
    if catalog.method("model", method).is_some()
        && catalog.function(method).is_none()
        && (method == "score" || on_conversation)
    {
        let arguments = if method == "score" {
            "messages, \"<criteria>\""
        } else {
            "messages, ..."
        };
        return Err(format!(
            "`.{method}(...)` is an operation of a configured model. Write \
             `model(\"<alias>\").{method}({arguments})`; quarry_reference lists the configured \
             aliases under `model_aliases`"
        ));
    }
    match method {
        "transform" => return Ok(Target::Transform),
        "replace" | "strip" => {
            return Ok(Target::Callable(
                catalog
                    .method("messages", method)
                    .expect("messages.replace and .strip are catalog forms"),
            ));
        }
        _ => {}
    }
    if on_conversation {
        if method == "extract" {
            return Ok(Target::Callable(
                catalog
                    .callable("function:extract")
                    .expect("extract is a catalog function"),
            ));
        }
        if let Some(item) = catalog.function(method) {
            return Ok(Target::Callable(item));
        }
    }
    if let Some(item) = catalog
        .function(method)
        .filter(|item| item.messages_method == Some(true))
    {
        return Ok(Target::Callable(item));
    }
    if method == "extract" {
        return Ok(Target::Callable(
            catalog
                .method("text", "extract")
                .expect("text.extract is a catalog form"),
        ));
    }
    let is_string = matches!(
        kind,
        Some(ExprKind::StringVar(_) | ExprKind::StringSet { .. })
    );
    if method == "spans" && is_string {
        return Ok(Target::Callable(
            catalog
                .method("string", "spans")
                .expect("string.spans is a catalog form"),
        ));
    }
    if method == "add_message" || catalog.rejected_call(method).is_some() {
        return Ok(Target::Rejected);
    }
    Err(format!(
        "method call '.{method}(...)' is only supported on a Messages value, such as `messages` or a split chunk"
    ))
}

/// A call's arguments in parameter order (Python's `_place_arguments`): the parameters
/// written by position, then each optional one written by name, an omitted one as `None`.
#[derive(Debug)]
pub struct Placed<'e> {
    /// One entry per parameter, in order; a variadic parameter's extra values follow.
    pub arguments: Vec<Option<&'e Expr>>,
    /// Whether optional parameters were written by position, the deprecated spelling of
    /// C-125.
    pub positional_options: bool,
}

/// The callables whose optional parameters open-source 0.1.1 writes by position (C-125).
fn takes_positional_options(item: &Callable) -> bool {
    matches!(
        item.id.as_str(),
        "function:user_said"
            | "function:assistant_said"
            | "compiler_form:count"
            | "function:extract"
            | "compiler_form:model.score"
            | "compiler_form:model.classify"
            | "compiler_form:model.complete"
            | "compiler_form:model.input_tokens"
            | "compiler_form:model.spans"
    )
}

/// Places `arguments` against `item`'s parameters.
///
/// # Errors
///
/// The `RuleParseError` detail for arguments in the wrong places.
#[expect(
    clippy::too_many_lines,
    reason = "one pass over the checks Python makes, in its order"
)]
pub fn place<'e>(item: &Callable, arguments: &'e [Argument]) -> Result<Placed<'e>, String> {
    let callee = match item.receiver() {
        Some("model") => format!("model().{}()", item.short_name()),
        _ => format!("{}()", item.name),
    };
    let mut positional: Vec<&Expr> = Vec::new();
    let mut named: Vec<(&str, &Expr)> = Vec::new();
    for argument in arguments {
        match argument {
            Argument::Positional(value) => {
                if !named.is_empty() {
                    // A literal is named as written, as Quarry names it.
                    let written = match &value.kind {
                        ExprKind::Literal(literal) => format!("`{}`", literal_text(literal)),
                        _ => format!(
                            "the argument at line {}, column {}",
                            value.span.start.line, value.span.start.column
                        ),
                    };
                    return Err(format!(
                        "positional arguments come before named ones: {written} follows a named argument"
                    ));
                }
                positional.push(value);
            }
            Argument::Named { name, value } => {
                if named.iter().any(|(written, _)| *written == name.text) {
                    return Err(format!("argument `{}` is written twice", name.text));
                }
                named.push((&name.text, value));
            }
        }
    }
    let variadic = item.parameters.iter().any(|parameter| parameter.variadic);
    let by_position = item
        .parameters
        .iter()
        .filter(|p| p.by_position() && !p.variadic)
        .count();
    let optional: Vec<&str> = if variadic {
        Vec::new()
    } else {
        item.parameters
            .iter()
            .filter(|p| !p.required && !p.positional)
            .map(|p| p.name.as_str())
            .collect()
    };
    let mut positional_options = false;
    if !variadic && !optional.is_empty() && positional.len() > by_position {
        if takes_positional_options(item)
            && (item.id != "compiler_form:model.spans" || positional.len() <= 2)
            && positional.len() <= item.parameters.len()
            && named.is_empty()
        {
            positional_options = true;
        } else {
            let spelled: Vec<String> = item.parameters[by_position..]
                .iter()
                .map(|parameter| format!("`{}=`", parameter.name))
                .collect();
            return Err(format!(
                "{callee} takes {by_position} argument{} by position; write optional ones by name: {}",
                if by_position == 1 { "" } else { "s" },
                spelled.join(", ")
            ));
        }
    }
    for (name, value) in &named {
        if !optional.contains(name) {
            if let Some(parameter) = item.parameter(name) {
                let kind = if parameter.required {
                    "required"
                } else {
                    "optional"
                };
                return Err(format!(
                    "{callee} argument `{name}` is {kind}; write it by position"
                ));
            }
            let close: Vec<&&str> = optional
                .iter()
                .filter(|known| similar(name, known))
                .collect();
            let hint = match close.as_slice() {
                [] => String::new(),
                [one] => format!(" Did you mean `{one}`?"),
                many => format!(
                    " Did you mean one of {}?",
                    many.iter()
                        .map(|n| format!("`{n}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            };
            return Err(format!(
                "{callee} has no argument `{name}`.{hint} A comparison passed as an argument is \
                 written in parentheses: `({name} = ...)`"
            ));
        }
        let _ = value;
    }
    let required = item.parameters.iter().filter(|p| p.required).count();
    if !variadic && !named.is_empty() && positional.len() < required {
        return Err(format!(
            "{callee} takes {required} argument{} by position before its named ones",
            if required == 1 { "" } else { "s" }
        ));
    }
    let mut placed: Vec<Option<&Expr>> = positional.iter().map(|value| Some(*value)).collect();
    if !variadic {
        placed.resize(placed.len().max(item.parameters.len()), None);
        for (name, value) in named {
            let index = item
                .parameters
                .iter()
                .position(|parameter| parameter.name == name)
                .expect("a named parameter");
            let parameter = &item.parameters[index];
            if placed[index].is_some() {
                return Err(format!("{callee} argument `{name}` is written twice"));
            }
            if is_default(value, &parameter.default) {
                return Err(format!(
                    "{callee} `{name}={}` is the default: leave `{name}` out",
                    literal_source(value)
                ));
            }
            placed[index] = Some(value);
        }
    }
    Ok(Placed {
        arguments: placed,
        positional_options,
    })
}

/// Whether `value` writes `default`, or `null`, as Python compares a literal with it.
fn is_default(value: &Expr, default: &serde_json::Value) -> bool {
    let ExprKind::Literal(literal) = &value.kind else {
        return false;
    };
    match (&literal.kind, default) {
        (LiteralKind::Null, _)
        | (LiteralKind::True, serde_json::Value::Bool(true))
        | (LiteralKind::False, serde_json::Value::Bool(false)) => true,
        (LiteralKind::String(raw), serde_json::Value::String(text)) => {
            decode_text(raw).is_ok_and(|decoded| decoded == *text)
        }
        (LiteralKind::Number { raw, negative }, serde_json::Value::Number(number)) => {
            let written = format!("{}{raw}", if *negative { "-" } else { "" });
            number.is_i64() && written == number.to_string()
        }
        _ => false,
    }
}

fn literal_source(value: &Expr) -> String {
    match &value.kind {
        ExprKind::Literal(literal) => literal_text(literal),
        _ => "...".to_owned(),
    }
}

/// Whether `a` is close to `b`, as `difflib.get_close_matches` with cutoff 0.6 finds names.
#[must_use]
pub fn similar(a: &str, b: &str) -> bool {
    let (matched, total) = ratio(a, b);
    // A ratio of at least 0.6, compared in integers.
    total > 0 && 10 * 2 * matched >= 6 * total
}

/// The at most three `candidates` closest to `name`, nearest first, as
/// `difflib.get_close_matches(name, sorted(candidates), n=3, cutoff=0.7)` returns them.
#[must_use]
pub fn close_matches<'c>(name: &str, candidates: impl Iterator<Item = &'c str>) -> Vec<&'c str> {
    close_matches_within(name, candidates, 7)
}

/// [`close_matches`] with `difflib`'s cutoff as `tenths` of a ratio, such as 6 for its
/// default cutoff of 0.6.
#[must_use]
pub fn close_matches_within<'c>(
    name: &str,
    candidates: impl Iterator<Item = &'c str>,
    tenths: usize,
) -> Vec<&'c str> {
    let mut candidates: Vec<&str> = candidates.collect();
    candidates.sort_unstable();
    candidates.dedup();
    let mut scored: Vec<(usize, usize, &str)> = candidates
        .into_iter()
        .filter_map(|candidate| {
            let (matched, total) = ratio(candidate, name);
            // A ratio of at least `tenths` / 10, compared in integers.
            (total > 0 && 10 * 2 * matched >= tenths * total).then_some((matched, total, candidate))
        })
        .collect();
    // `heapq.nlargest` over `(ratio, candidate)`: the higher ratio first, then the greater
    // name; ratios compare as fractions.
    scored.sort_by(|a, b| (b.0 * a.1).cmp(&(a.0 * b.1)).then_with(|| b.2.cmp(a.2)));
    scored
        .into_iter()
        .take(3)
        .map(|(_, _, name)| name)
        .collect()
}

/// The characters `SequenceMatcher(None, a, b)` matches, and the length of both texts.
fn ratio(a: &str, b: &str) -> (usize, usize) {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    (matching_characters(&a, &b), a.len() + b.len())
}

/// The characters of the longest common blocks, as `difflib.SequenceMatcher` counts them.
fn matching_characters(a: &[char], b: &[char]) -> usize {
    let (mut best, mut best_a, mut best_b) = (0, 0, 0);
    for i in 0..a.len() {
        for j in 0..b.len() {
            let mut k = 0;
            while i + k < a.len() && j + k < b.len() && a[i + k] == b[j + k] {
                k += 1;
            }
            if k > best {
                (best, best_a, best_b) = (k, i, j);
            }
        }
    }
    if best == 0 {
        return 0;
    }
    best + matching_characters(&a[..best_a], &b[..best_b])
        + matching_characters(&a[best_a + best..], &b[best_b + best..])
}
