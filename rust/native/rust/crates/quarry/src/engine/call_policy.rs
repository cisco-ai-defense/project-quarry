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

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use super::dispatch::{AdmissionKind, AdmittedCall};
use crate::eval::plan::OperationPrices;
use crate::foundation::fault::Fault;
use crate::foundation::scheduling::{Score, Speculation};
use crate::services::call::{Call, Payload};
use crate::services::effect::{Alias, Mode, ModelCalls, Services};

pub(super) struct CallPolicy {
    names: BTreeMap<Arc<str>, NonZeroUsize>,
    aliases: Vec<AliasPolicy>,
    widest: u32,
    reference_widest: u32,
}

pub(super) struct AliasPolicy {
    pub(super) index: NonZeroUsize,
    pub(super) service: Arc<Alias>,
    window: NonZeroUsize,
    pub(super) mode: Mode,
    classify: OperationPolicy,
    score: OperationPolicy,
    spans: OperationPolicy,
    complete: OperationPolicy,
    tokenizer: OperationPolicy,
    other: OperationPolicy,
}

#[derive(Clone, Copy)]
pub(super) struct OperationPolicy {
    reference_window: NonZeroUsize,
    pub(super) rate: f64,
    pub(super) kind: AdmissionKind,
}

fn width(window: usize) -> NonZeroUsize {
    NonZeroUsize::new(window).unwrap_or(NonZeroUsize::MIN)
}

fn admission_window(schedule: ModelCalls) -> NonZeroUsize {
    if schedule.mode == Mode::Cost {
        NonZeroUsize::MIN
    } else {
        width(schedule.window)
    }
}

fn reference_window(schedule: ModelCalls, rate: f64) -> NonZeroUsize {
    let width = if schedule.mode == Mode::Aggressive
        || (schedule.mode == Mode::Balanced && rate <= schedule.balanced_cutoff_ms)
    {
        schedule.window.max(1)
    } else {
        1
    };
    NonZeroUsize::new(width).expect("a scheduling window is positive")
}

/// Charge model work at its reference-size estimate. Finder work has latency and no GPU spend.
/// An unpriced prefix keeps the existing window.
pub(super) fn admits_reference(prefix: Speculation, uses_gpu: bool, estimate_ms: f64) -> bool {
    if !prefix.is_priced() {
        return true;
    }
    let (needed, overlap_ms) = prefix.continuation();
    let gpu_ms = if uses_gpu { estimate_ms } else { 0.0 };
    let wasted = gpu_ms * (1.0 - needed);
    let saved = estimate_ms.min(overlap_ms) * needed;
    wasted <= saved
}

/// Value the overlap only on paths where the read will be used. A balanced offer
/// values one millisecond of expected GPU work as one millisecond of saved latency.
pub(super) fn admits_speculation(
    mode: Mode,
    prefix: Option<Speculation>,
    uses_gpu: bool,
    duration_ms: impl FnOnce() -> f64,
) -> bool {
    match mode {
        Mode::Cost => return false,
        Mode::Aggressive => return true,
        Mode::Balanced => {}
    }
    let Some(prefix) = prefix.filter(|prefix| prefix.is_priced()) else {
        return true;
    };
    let duration_ms = duration_ms();
    let (needed, overlap_ms) = prefix.continuation();
    let saved_ms = needed * duration_ms.min(overlap_ms);
    let unused_gpu_ms = if uses_gpu {
        duration_ms * (1.0 - needed)
    } else {
        0.0
    };
    unused_gpu_ms <= saved_ms
}

impl CallPolicy {
    pub(super) fn new(prices: &OperationPrices<'_>, services: &Services) -> Self {
        let remote_tokens = prices.remote_tokens;
        let mut reference_widest = reference_window(services.schedule, remote_tokens).get();
        let mut widest = admission_window(services.schedule).get();
        let (names, aliases) = services
            .aliases
            .iter()
            .enumerate()
            .map(|(position, (name, service))| {
                let index = NonZeroUsize::new(position + 1).expect("alias indices start at one");
                let schedule = services.schedule;
                let window = admission_window(schedule);
                widest = widest.max(window.get());
                let setting = |rate, kind| OperationPolicy {
                    kind,
                    reference_window: reference_window(schedule, rate),
                    rate,
                };
                let price = &prices.aliases[name.as_str()];
                // A finder may expose both classifier and span projections of
                // one reply. Both carry the finder price and admission kind.
                let kind = if price.finder {
                    AdmissionKind::Finder
                } else {
                    AdmissionKind::Paid
                };
                let classify = setting(price.classify.0, kind);
                let score = setting(price.score.0, kind);
                let spans = setting(price.spans.0, kind);
                let complete = setting(price.complete.0, kind);
                let tokenizer = setting(remote_tokens, AdmissionKind::Tokenizer);
                let other = setting(price.other.0, kind);
                for operation in [classify, score, spans, complete, tokenizer, other] {
                    reference_widest = reference_widest.max(operation.reference_window.get());
                }
                (
                    (Arc::from(name.as_str()), index),
                    AliasPolicy {
                        index,
                        service: Arc::new(service.clone()),
                        window,
                        mode: schedule.mode,
                        classify,
                        score,
                        spans,
                        complete,
                        tokenizer,
                        other,
                    },
                )
            })
            .unzip();
        Self {
            names,
            aliases,
            widest: u32::try_from(widest).unwrap_or(u32::MAX),
            reference_widest: u32::try_from(reference_widest).unwrap_or(u32::MAX),
        }
    }

    // The caller uses this same lookup for the service when it first materializes a request.
    pub(super) fn alias(&self, name: &str) -> Option<(&Arc<str>, &AliasPolicy)> {
        let (name, &index) = self.names.get_key_value(name)?;
        Some((name, &self.aliases[index.get() - 1]))
    }

    pub(super) fn for_call(&self, call: &Call) -> &AliasPolicy {
        let index = call
            .built
            .scheduling_alias
            .expect("the dispatcher keyed the call");
        &self.aliases[index.get() - 1]
    }

    pub(super) fn widest(&self, capped: bool) -> u32 {
        if capped {
            self.reference_widest
        } else {
            self.widest
        }
    }

    pub(super) fn order_starts(&self, ready: &mut [AdmittedCall], following: &[Score]) {
        if ready.len() < 2 || ready.iter().any(|entry| entry.rank_site.is_none()) {
            return;
        }
        let mut physical = HashSet::with_capacity(ready.len());
        if ready
            .iter()
            .any(|entry| !physical.insert(&entry.keys.physical))
        {
            return;
        }
        ready.sort_by_cached_key(|entry| {
            let site = entry
                .rank_site
                .expect("the ready queue has known priorities");
            let rate = self.for_call(&entry.call).operation(entry.call.op).rate;
            Reverse(
                following[site.index()]
                    .plus(Score::new(estimate(&entry.call, rate).unwrap_or(rate))),
            )
        });
    }
}

impl AliasPolicy {
    pub(super) fn window(&self, operation: OperationPolicy, capped: bool) -> NonZeroUsize {
        if capped {
            operation.reference_window
        } else {
            self.window
        }
    }

    pub(super) fn deadline(
        &self,
        call: &Call,
        (at, fault): &(Instant, Fault),
    ) -> Option<StartDeadline> {
        let rate = self.operation(call.op).rate;
        Some(StartDeadline {
            at: *at,
            fault: fault.clone(),
            estimated_ms: estimate(call, rate)?,
        })
    }

    pub(super) fn operation(&self, operation: &str) -> OperationPolicy {
        match operation {
            "classify" | "classify_windows" | "classify_messages" => self.classify,
            "score" => self.score,
            "spans" | "window_spans" => self.spans,
            "complete" => self.complete,
            operation if is_tokenizer_op(operation) => self.tokenizer,
            _ => self.other,
        }
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "input sizes are scaled into a floating-point latency estimate"
)]
pub(super) fn estimate(call: &Call, rate: f64) -> Option<f64> {
    let tokens = call
        .built
        .measured_tokens()
        .or_else(|| call.packed_window_lengths().map(Iterator::sum))
        .map(|tokens| tokens as f64)
        .or_else(|| {
            let request = call.built.request()?.ok()?;
            request.text.as_ref().map(|text| text.len() as f64 / 4.0)
        })
        .or_else(|| {
            let bytes = std::iter::once(&call.input)
                .chain(&call.args)
                .try_fold(0usize, |total, arg| {
                    Some(total.saturating_add(input_bytes(arg)?))
                })?;
            Some(bytes as f64 / 4.0)
        })?;
    Some(rate * (tokens / 100_000.0))
}

#[derive(Clone)]
pub(super) struct StartDeadline {
    at: Instant,
    pub(super) fault: Fault,
    estimated_ms: f64,
}

impl StartDeadline {
    pub(super) fn permits(&self, now: Instant) -> bool {
        fits(self.estimated_ms, self.at, now)
    }
}

/// A new request starts only when its expected duration is strictly less than the time
/// left before the deadline (S-B-26).
/// Converts from whole nanoseconds, so a whole-millisecond remainder compares exactly.
#[expect(
    clippy::cast_precision_loss,
    reason = "nanosecond counts below 2^53 (104 days) convert exactly"
)]
pub(super) fn fits(estimated_ms: f64, at: Instant, now: Instant) -> bool {
    estimated_ms < at.saturating_duration_since(now).as_nanos() as f64 / 1_000_000.0
}

fn input_bytes(input: &Payload) -> Option<usize> {
    Some(match input {
        Payload::Null => 0,
        Payload::Bool(_) => 5,
        Payload::Int(value) => value.len(),
        Payload::Float(_) => 24,
        Payload::Text(content) | Payload::Message { content, .. } => content.len(),
        Payload::Item { contents, .. } => contents
            .iter()
            .fold(0usize, |bytes, text| bytes.saturating_add(text.len())),
        Payload::List(items) => items.iter().try_fold(0usize, |bytes, item| {
            Some(bytes.saturating_add(input_bytes(item)?))
        })?,
        Payload::Tool { .. } | Payload::Json(_) | Payload::Written(_) => return None,
    })
}

/// Tokenizer requests (`input_tokens`, `encode`, byte-bound probes, and built-request
/// counts) do not spend a binding's `max_model_calls` budget, matching Python `484d94b9`.
pub(super) fn is_tokenizer_op(op: &str) -> bool {
    matches!(
        op,
        "input_tokens"
            | "encode"
            | "encode_ids"
            | crate::services::call::BYTE_BOUND_PROBE
            | crate::services::call::COUNT_BUILT_REQUEST
    )
}
