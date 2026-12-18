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

//! A walk over an expression's syntax, for the checks that read names before types.

use crate::syntax::ast::{Argument, Expr, ExprKind, PostfixKind, Subject};

/// Calls `visit` on `expr` and every expression inside it, parents first, with the names
/// the comprehensions around each one bind.
pub fn walk<'e>(expr: &'e Expr, visit: &mut impl FnMut(&'e Expr, &[&'e str])) {
    let mut bound = Vec::new();
    go(expr, 1, &mut bound, &mut |expr, bound, _| {
        visit(expr, bound);
    });
}

/// [`walk`], also passing each expression's depth: 1 for `expr`, one more per level.
pub fn walk_with_depth<'e>(expr: &'e Expr, visit: &mut impl FnMut(&'e Expr, &[&'e str], usize)) {
    let mut bound = Vec::new();
    go(expr, 1, &mut bound, visit);
}

fn go<'e>(
    expr: &'e Expr,
    depth: usize,
    bound: &mut Vec<&'e str>,
    visit: &mut impl FnMut(&'e Expr, &[&'e str], usize),
) {
    visit(expr, bound, depth);
    let depth = depth + 1;
    match &expr.kind {
        ExprKind::Quantified {
            binder,
            collection,
            test,
            ..
        }
        | ExprKind::Filter {
            binder,
            collection,
            test,
            ..
        } => {
            go(collection, depth, bound, visit);
            bound.push(&binder.text);
            go(test, depth, bound, visit);
            bound.pop();
        }
        ExprKind::Map {
            value,
            binder,
            collection,
            filter,
        } => {
            go(collection, depth, bound, visit);
            bound.push(&binder.text);
            go(value, depth, bound, visit);
            if let Some(filter) = filter {
                go(filter, depth, bound, visit);
            }
            bound.pop();
        }
        _ => {
            for child in children(expr) {
                go(child, depth, bound, visit);
            }
        }
    }
}

/// The expressions directly inside `expr`, in source order.
#[must_use]
pub fn children(expr: &Expr) -> Vec<&Expr> {
    match &expr.kind {
        ExprKind::Conditional {
            then,
            test,
            otherwise,
        } => vec![then, test, otherwise],
        ExprKind::Or(operands) | ExprKind::And(operands) => operands.iter().collect(),
        ExprKind::Not(inner) | ExprKind::Group(inner) => vec![inner],
        ExprKind::Flow { left, right, .. }
        | ExprKind::Compare { left, right, .. }
        | ExprKind::Arith { left, right, .. } => vec![left, right],
        ExprKind::Contains { text, needle } => vec![text, needle],
        ExprKind::ContainsAny { text, .. } => vec![text],
        ExprKind::Regex { text, pattern } => vec![text, pattern],
        ExprKind::Matches { value, tests } => std::iter::once(&**value)
            .chain(tests.iter().filter_map(|test| match &test.subject {
                Subject::Value(value) => Some(value),
                Subject::Field(_) => None,
            }))
            .collect(),
        ExprKind::In {
            needle, haystack, ..
        } => vec![needle, haystack],
        ExprKind::Inside { inner, outer } => vec![inner, outer],
        ExprKind::Bind { value, .. } => vec![value],
        ExprKind::Call { arguments, .. } => arguments.iter().map(argument).collect(),
        ExprKind::Postfix { base, steps } => std::iter::once(&**base)
            .chain(steps.iter().flat_map(|step| match &step.kind {
                PostfixKind::Method { arguments, .. } => arguments.iter().map(argument).collect(),
                PostfixKind::Index(index) => vec![index],
                _ => Vec::new(),
            }))
            .collect(),
        ExprKind::Quantified {
            collection, test, ..
        }
        | ExprKind::Filter {
            collection, test, ..
        } => vec![collection, test],
        ExprKind::Map {
            value,
            collection,
            filter,
            ..
        } => std::iter::once(&**collection)
            .chain(std::iter::once(&**value))
            .chain(filter.as_deref())
            .collect(),
        ExprKind::StringPosition { .. }
        | ExprKind::StringCount { .. }
        | ExprKind::StringSet { .. }
        | ExprKind::StringVar(_)
        | ExprKind::Name(_)
        | ExprKind::Literal(_) => Vec::new(),
    }
}

fn argument(argument: &Argument) -> &Expr {
    match argument {
        Argument::Positional(value) | Argument::Named { value, .. } => value,
    }
}
