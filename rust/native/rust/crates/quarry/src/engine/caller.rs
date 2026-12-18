// Copyright 2026 Cisco Systems, Inc. and its affiliates
// SPDX-License-Identifier: Apache-2.0

//! Bounds on the work that can start during the caller's first scan poll.

use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::PatternRead;
use crate::foundation::ir::Surface;
use crate::foundation::numbers::Int;
use crate::load::Policy;
use crate::services::json::Json;
use crate::services::value::Value;

use super::scan::ScanOptions;

pub(super) const MAX_CALLER_VISITS: u8 = 128;

pub(super) struct Plan(Vec<RuleWork>);

#[derive(Clone, Copy)]
struct RuleWork {
    opportunistic_poll: bool,
    stack_visits: Option<u8>,
}

impl Plan {
    pub(super) fn new(policy: &Policy) -> Self {
        let mut stack = vec![StackUse::default(); policy.ir().len()];
        Self(
            policy
                .declarations()
                .iter()
                .zip(policy.lowered())
                .map(|(declaration, rule)| {
                    let mut work = 48;
                    let opportunistic_poll = declaration.is_public_rule()
                        && rule.conversation.is_none()
                        && rule.model_calls.is_empty()
                        && bounded(policy, rule.condition, &mut work, false)
                        && rule
                            .collect
                            .is_none_or(|id| bounded(policy, id, &mut work, false));
                    let stack_visits = [Some(rule.condition), rule.collect, rule.conversation]
                        .into_iter()
                        .flatten()
                        .try_fold(0_u8, |visits, id| {
                            let use_of_stack = stack_use(policy, id, 24, &mut stack)?;
                            Some(visits.saturating_add(use_of_stack.visits))
                        });
                    RuleWork {
                        opportunistic_poll,
                        stack_visits,
                    }
                })
                .collect(),
        )
    }

    /// Rules with short evaluation stacks can run on a host thread. The scheduled
    /// driver has the full evaluation stack for compiled policies outside this bound.
    pub(super) fn fits_driver_stack(
        &self,
        policy: &Policy,
        selected: Option<&[usize]>,
        max_visits: u8,
    ) -> bool {
        let fits = |index: usize| {
            self.0
                .get(index)
                .and_then(|rule| rule.stack_visits)
                .is_some_and(|visits| visits <= max_visits)
        };
        if let Some(selected) = selected {
            selected.iter().copied().all(fits)
        } else {
            policy
                .declarations()
                .iter()
                .enumerate()
                .filter(|(_, declaration)| declaration.is_public_rule())
                .all(|(index, _)| fits(index))
        }
    }

    pub(super) fn permits(&self, policy: &Policy, input: &Json, options: &ScanOptions) -> bool {
        if options.explain.is_some()
            || options.explore
            || options.traces
            || options.before_evidence.is_some()
            || options.limits.match_work.is_some()
            || !options.unconverted.is_empty()
            || !options.params.is_empty()
            || !options.named_rules.is_empty()
            || options
                .params_by_rule
                .values()
                .any(|bound| !bound.is_empty())
        {
            return false;
        }
        let index = match options.rules.as_deref() {
            Some([only]) => *only,
            Some(_) => return false,
            None => {
                let mut rules = policy
                    .declarations()
                    .iter()
                    .enumerate()
                    .filter_map(|(i, d)| d.is_public_rule().then_some(i));
                let (Some(only), None) = (rules.next(), rules.next()) else {
                    return false;
                };
                only
            }
        };
        self.0
            .get(index)
            .is_some_and(|rule| rule.opportunistic_poll)
            && policy.ir().patterns().next().is_none()
            && small_input(input)
    }
}

#[derive(Clone, Copy, Default)]
struct StackUse {
    depth: u8,
    visits: u8,
}

/// Nesting bounds the evaluator's stack. Expanded visits bound the work of a private
/// Python caller when the input cannot use the short-scan callback batches.
fn stack_use(
    policy: &Policy,
    id: NodeId,
    remaining: u8,
    memo: &mut [StackUse],
) -> Option<StackUse> {
    if remaining == 0 {
        return None;
    }
    let cached = memo[id.index()];
    if cached.depth != 0 {
        return (cached.depth <= remaining).then_some(cached);
    }
    let node = policy.ir().node(id);
    let linked = match node.op {
        Op::Child(index) | Op::Value(index) | Op::CallRule(index) => {
            let rule = &policy.lowered()[index];
            [Some(rule.condition), rule.collect, rule.conversation]
        }
        _ => [None; 3],
    };
    let used = node
        .children
        .iter()
        .copied()
        .chain(linked.into_iter().flatten())
        .try_fold(
            StackUse {
                depth: 1,
                visits: 1,
            },
            |used, child| {
                let child = stack_use(policy, child, remaining - 1, memo)?;
                Some(StackUse {
                    depth: used.depth.max(child.depth + 1),
                    visits: used.visits.saturating_add(child.visits),
                })
            },
        )?;
    memo[id.index()] = used;
    Some(used)
}

fn bounded(policy: &Policy, id: NodeId, work: &mut usize, iterating: bool) -> bool {
    if *work == 0 {
        return false;
    }
    *work -= 1;
    let node = policy.ir().node(id);
    let loops = matches!(node.op, Op::Quantifier(_) | Op::Filter | Op::Map);
    let supported = match &node.op {
        Op::Bool(_)
        | Op::Float(_)
        | Op::Null
        | Op::Array
        | Op::Var(_)
        | Op::Field(_)
        | Op::Index(_)
        | Op::Slice(..)
        | Op::And
        | Op::Or
        | Op::Not
        | Op::Compare(_)
        | Op::Inside
        | Op::Call("compiler_form:len" | "compiler_form:outermost" | "compiler_form:union")
        | Op::Surface(Surface::Messages | Surface::UserMessages | Surface::Tools) => true,
        Op::Quantifier(_) | Op::Filter | Op::Map => !iterating,
        Op::Int(text) | Op::Text(text) => text.len() <= 128,
        Op::Pattern {
            strings,
            read: PatternRead::Test,
            ..
        } if strings.len() == 1 => {
            let pattern = policy.ir().pattern(strings[0]);
            pattern.patterns.len() == 1
                && pattern.patterns[0].len() <= 64
                && !pattern.base64
                && pattern.valid.is_none()
                && pattern.before.is_none()
                && pattern.after.is_none()
        }
        _ => false,
    };
    supported
        && node
            .children
            .iter()
            .all(|&child| bounded(policy, child, work, iterating || loops))
}

fn spend(remaining: &mut usize, amount: usize) -> bool {
    let Some(left) = remaining.checked_sub(amount) else {
        return false;
    };
    *remaining = left;
    true
}

pub(super) fn small_input(input: &Json) -> bool {
    input_fits(input, &mut 64, &mut 1024)
}

pub(super) fn caller_visit_limit(input: &Json, options: &ScanOptions) -> u8 {
    if small_input(input) && small_parameters(options) {
        u8::MAX
    } else {
        MAX_CALLER_VISITS
    }
}

/// Each binding has its own parameter set. Independent small bindings may share a host turn.
pub(super) fn small_parameters(options: &ScanOptions) -> bool {
    fn fits<'a>(mut values: impl ExactSizeIterator<Item = &'a Value>) -> bool {
        let mut bytes = 1024;
        values.len() <= 64
            && values.all(|value| match value {
                Value::Null | Value::Bool(_) | Value::Int(Int::Small(_)) | Value::Float(_) => true,
                Value::Text(text) => spend(&mut bytes, text.text.len()),
                _ => false,
            })
    }
    fits(options.params.values())
        && options
            .named_rules
            .values()
            .all(|binding| fits(binding.parameters.values()))
        && options
            .params_by_rule
            .values()
            .all(|params| fits(params.values()))
}

fn input_fits(value: &Json, items: &mut usize, bytes: &mut usize) -> bool {
    spend(items, 1)
        && match value {
            Json::Null | Json::Bool(_) | Json::Int(Int::Small(_)) | Json::Float(_) => true,
            Json::String(value) => spend(bytes, value.text.len()),
            Json::Array(values) => values.iter().all(|value| input_fits(value, items, bytes)),
            Json::Object(entries) => entries.iter().all(|(key, value)| {
                spend(bytes, key.text.len()) && input_fits(value, items, bytes)
            }),
            _ => false,
        }
}
