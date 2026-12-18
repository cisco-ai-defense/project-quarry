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

//! A fake [`Provider`] for tests and benchmarks. It answers from
//! `fake_models` entries. Each alias maps to a list of
//! `{"op", "reply", "when_contains"?, "delay_ms"?, "usage"?}`. An entry with `when_contains`
//! answers a call whose message contents contain the text; the first entry without it
//! answers the others. A reply is a number (`score`), class probabilities (`classify`), or
//! `{"error": code}`. `model_refused` reads as a refusal. The codes of S-H-25 are retried.
//! The tokenizer calls the engine makes
//! for an alias whose counts and encodings are calls (S-E-38) read the oracle's entries:
//! `encode` and `count_texts` replying `"code_points"` (one token per code point), `tokens`
//! (a request's count: a number, or `"code_points"` of its contents), and `classify_windows`
//! (one row per window; without one, the `classify` row for every window).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::time::Duration;

use serde_json::Value as J;

use crate::foundation::fault::Refusal;
use crate::foundation::numbers::Int;
use crate::services::call::{Call, Payload};
use crate::services::effect::{Answering, Provider, Reply, Usage};
use crate::services::json::{Json, JsonString};
use crate::services::value::Place;
use crate::services::value::Value;

use crate::tokens::Encoding;

/// Replies by alias.
#[derive(Clone, Debug, Default)]
pub struct FakeModels {
    entries: BTreeMap<String, Vec<J>>,
    class_index: BTreeMap<String, usize>,
    whole: bool,
}

/// A text's encoding as an `encode` reply: `{"ids", "offsets"}` (S-E-39).
fn encoding_reply(encoding: &Encoding) -> Value {
    let int = |n: usize| Json::Int(Int::Small(i64::try_from(n).unwrap_or(i64::MAX)));
    let ids = encoding
        .ids
        .iter()
        .map(|id| Json::Int(Int::Small(i64::from(*id))))
        .collect();
    let offsets = encoding
        .offsets
        .iter()
        .map(|(start, end)| Json::Array(Arc::from([int(*start), int(*end)])))
        .collect();
    Value::Json(
        Json::Object(Arc::from([
            (JsonString::new("ids"), Json::Array(ids)),
            (JsonString::new("offsets"), Json::Array(offsets)),
        ])),
        Place::Built,
    )
}

/// A text encoded with one token per code point.
fn code_points(text: &str) -> Encoding {
    let count = text.chars().count();
    Encoding {
        ids: text.chars().map(u32::from).collect(),
        offsets: (0..count).map(|at| (at, at + 1)).collect(),
    }
}

fn count_reply(count: usize) -> Value {
    Value::Int(Int::Small(i64::try_from(count).unwrap_or(i64::MAX)))
}

/// A batch count's reply: one count per text, in order.
fn counts_reply(counts: impl IntoIterator<Item = usize>) -> Value {
    Value::Json(
        Json::Array(
            counts
                .into_iter()
                .map(|count| Json::Int(Int::Small(i64::try_from(count).unwrap_or(i64::MAX))))
                .collect(),
        ),
        Place::Built,
    )
}

/// The texts of a batch count (S-E-38): a list of texts only.
fn batch_texts(call: &Call) -> Option<Vec<&Arc<str>>> {
    let Payload::List(items) = &call.input else {
        return None;
    };
    if call.op != "input_tokens" || items.is_empty() {
        return None;
    }
    items
        .iter()
        .map(|item| match item {
            Payload::Text(text) => Some(text.as_arc()),
            _ => None,
        })
        .collect()
}

impl FakeModels {
    /// The entries of a `fake_models` object, and each alias's `classify.output.class_index`
    /// from a configuration's `models` object.
    #[must_use]
    pub fn new(fake_models: &J, models: &J) -> FakeModels {
        let entries = fake_models
            .as_object()
            .map_or_else(BTreeMap::new, |aliases| {
                aliases
                    .iter()
                    .map(|(alias, entries)| {
                        (
                            alias.clone(),
                            entries.as_array().cloned().unwrap_or_default(),
                        )
                    })
                    .collect()
            });
        let class_index = models.as_object().map_or_else(BTreeMap::new, |models| {
            models
                .iter()
                .map(|(alias, model)| {
                    let index = model
                        .pointer("/classify/output/class_index")
                        .and_then(J::as_u64)
                        .unwrap_or(0);
                    (alias.clone(), usize::try_from(index).unwrap_or(0))
                })
                .collect()
        });
        FakeModels {
            entries,
            class_index,
            whole: false,
        }
    }

    /// Return whole classification rows for aliases with a configured head.
    #[must_use]
    pub fn with_classification_rows(mut self) -> Self {
        self.whole = true;
        self
    }

    /// The fake entry for `op`, by its `when_contains` text, else the first without one.
    fn entry<'e>(&'e self, alias: &str, op: &str, contents: &[Arc<str>]) -> Option<&'e J> {
        let entries = self.entries.get(alias).map_or(&[][..], Vec::as_slice);
        let ours = |entry: &&J| entry["op"] == op;
        let matching = entries.iter().filter(ours).find(|entry| {
            entry
                .get("when_contains")
                .and_then(J::as_str)
                .is_some_and(|text| contents.iter().any(|content| content.contains(text)))
        });
        matching.or_else(|| {
            entries
                .iter()
                .filter(ours)
                .find(|entry| entry.get("when_contains").is_none())
        })
    }

    /// The entry a call reads: the oracle's names for the tokenizer operations (`encode`,
    /// `count_texts` for a text's count, `tokens` for a request's, `classify_windows`), else
    /// the operation's own, and for `classify_windows` the alias's `classify` reply, one row
    /// per window.
    fn entry_of<'e>(&'e self, call: &Call, contents: &[Arc<str>]) -> Option<(&'e J, &'static str)> {
        let alias = &*call.service;
        let named = match (call.op, &call.input) {
            ("input_tokens", Payload::Text(_)) => Some("count_texts"),
            ("input_tokens", _) if batch_texts(call).is_some() => Some("count_texts"),
            ("input_tokens", _) => Some("tokens"),
            _ => None,
        };
        if let Some(entry) = named.and_then(|op| self.entry(alias, op, contents)) {
            return Some((entry, named.expect("named")));
        }
        if let Some(entry) = self.entry(alias, call.op, contents) {
            return Some((entry, call.op));
        }
        (call.op == "classify_windows")
            .then(|| self.entry(alias, "classify", contents))
            .flatten()
            .map(|entry| (entry, "classify"))
    }

    fn usage(entry: &J) -> Usage {
        Usage {
            input_tokens: entry
                .pointer("/usage/input_tokens")
                .and_then(J::as_u64)
                .unwrap_or(0),
            output_tokens: entry
                .pointer("/usage/output_tokens")
                .and_then(J::as_u64)
                .unwrap_or(0),
            ..Usage::default()
        }
    }

    /// The reply to `call` and how long it takes.
    #[must_use]
    pub fn answer(&self, call: &Call) -> (Reply, Duration) {
        let alias = &*call.service;
        let contents = call.input.contents();
        let Some((entry, op)) = self.entry_of(call, &contents) else {
            return (
                Reply::model_failure(
                    "provider_error",
                    alias,
                    &format!("has no fake reply for {}", call.op),
                    false,
                ),
                Duration::ZERO,
            );
        };
        let delay = Duration::from_secs_f64(
            entry.get("delay_ms").and_then(J::as_f64).unwrap_or(0.0) / 1000.0,
        );
        let usage = Self::usage(entry);
        let reply = &entry["reply"];
        if let Some(code) = reply.get("error").and_then(J::as_str) {
            if code == "model_refused" {
                // The check that refused it, `refusal_field` when the reply names none
                // (S-E-21, S-E-23).
                let check = reply
                    .get("check")
                    .and_then(J::as_str)
                    .unwrap_or("refusal_field");
                return (Reply::value(Refusal::value(check), usage), delay);
            }
            return (
                Reply::model_failure(
                    code,
                    alias,
                    &format!("failed: {code}"),
                    crate::providers::error::retryable(code),
                ),
                delay,
            );
        }
        // A spans reply is the adapter's decoded ranges, `[message, start, end, score, label]`
        // rows of the messages sent, which the engine places (S-E-9).
        if call.op == "spans" {
            let reply = match Json::parse(&reply.to_string(), false) {
                Ok(json) => Reply::value(Value::Json(json, Place::Built), usage),
                Err(_) => Reply::failure(
                    "invalid_output",
                    format!("Inference model '{alias}' {UNREADABLE}"),
                    false,
                ),
            };
            return (reply, delay);
        }
        if self.whole && call.op == "classify" && self.class_index.contains_key(alias) {
            let rows = if reply.get(0).is_some_and(J::is_array) {
                serde_json::from_value::<Vec<Vec<f64>>>(reply.clone())
            } else {
                serde_json::from_value::<Vec<f64>>(reply.clone()).map(|row| vec![row])
            };
            return (
                match rows {
                    Ok(rows) => Reply::classification(&rows, usage),
                    Err(_) => Reply::model_failure("invalid_output", alias, UNREADABLE, false),
                },
                delay,
            );
        }
        let head = self.class_index.get(alias).copied().unwrap_or(0);
        if let Some(value) = FakeModels::tokens_value(call, op, reply) {
            let reply = match value {
                Ok(value) => Reply::value(value, usage),
                Err(cause) => Reply::failure(
                    "invalid_output",
                    format!("Inference model '{alias}' {cause}"),
                    false,
                ),
            };
            return (reply, delay);
        }
        let value = match call.op {
            "classify" => {
                let first = match reply {
                    J::Array(items) if items.first().is_some_and(J::is_array) => &items[0],
                    other => other,
                };
                first.get(head).and_then(J::as_f64).map(Value::Float)
            }
            _ => reply.as_f64().map(Value::Float),
        };
        let reply = match value {
            Some(value) => Reply::value(value, usage),
            None => Reply::model_failure("invalid_output", alias, UNREADABLE, false),
        };
        (reply, delay)
    }
}

/// The cause of a fake reply its reader cannot read.
const UNREADABLE: &str = "returned a reply its reader cannot read";

impl FakeModels {
    /// The value of a tokenizer operation's or a window classification's fake `reply`, read
    /// from the entry named `op`; `None` for another operation, the cause after the alias for
    /// a reply it cannot read.
    fn tokens_value(call: &Call, op: &str, reply: &J) -> Option<Result<Value, String>> {
        let text = match &call.input {
            Payload::Text(text) => Some(text.as_arc()),
            _ => None,
        };
        let number = |reply: &J| reply.as_u64().and_then(|n| usize::try_from(n).ok());
        let read = match (call.op, op) {
            ("encode", _) => match (reply.as_str(), text) {
                (Some("code_points"), Some(text)) => Some(encoding_reply(&code_points(text))),
                _ => None,
            },
            ("input_tokens", "count_texts") if text.is_none() => {
                let texts = batch_texts(call)?;
                match reply {
                    J::String(points) if points == "code_points" => {
                        Some(counts_reply(texts.iter().map(|text| text.chars().count())))
                    }
                    J::Array(counts) => counts
                        .get(..texts.len())
                        .and_then(|counts| counts.iter().map(number).collect::<Option<Vec<_>>>())
                        .map(counts_reply),
                    other => number(other).map(|count| counts_reply(vec![count; texts.len()])),
                }
            }
            ("input_tokens", "count_texts") => match (reply, text) {
                (J::String(points), Some(text)) if points == "code_points" => {
                    Some(count_reply(text.chars().count()))
                }
                (J::Array(counts), _) => counts.first().and_then(number).map(count_reply),
                (other, _) => number(other).map(count_reply),
            },
            ("input_tokens", _) => match reply {
                J::String(points) if points == "code_points" => {
                    let points: usize = call
                        .input
                        .contents()
                        .iter()
                        .map(|content| content.chars().count())
                        .sum();
                    Some(count_reply(points))
                }
                other => number(other).map(count_reply),
            },
            ("classify_windows", _) => {
                let Some(windows) = call.window_count() else {
                    return Some(Err(UNREADABLE.to_owned()));
                };
                // A probability that is not a number stays in its row, so the check fails it
                // rather than shift the heads after it.
                let number = |p: &J| p.as_f64().filter(|_| p.is_number()).unwrap_or(f64::NAN);
                let rows: Vec<Vec<f64>> = match reply {
                    // A `classify_windows` entry: one row per window.
                    J::Array(rows) if op == "classify_windows" => {
                        let read: Option<Vec<Vec<f64>>> = rows
                            .iter()
                            .map(|row| row.as_array().map(|row| row.iter().map(number).collect()))
                            .collect();
                        match read {
                            Some(rows) => rows,
                            None => return Some(Err(UNREADABLE.to_owned())),
                        }
                    }
                    // A `classify` entry: its first chunk's row for every window.
                    J::Array(items) => {
                        let row = match items.first() {
                            Some(J::Array(first)) => first,
                            _ => items,
                        };
                        vec![row.iter().map(number).collect(); windows]
                    }
                    _ => return Some(Err(UNREADABLE.to_owned())),
                };
                Some(crate::tokens::windows::window_rows_value(rows))
            }
            _ => return None,
        };
        Some(read.ok_or_else(|| UNREADABLE.to_owned()))
    }
}

/// A provider answering from [`FakeModels`], recording the requests it received.
pub struct FakeProvider {
    models: FakeModels,
    received: Option<Arc<Mutex<Vec<Call>>>>,
}

impl FakeProvider {
    /// A provider answering from `models`.
    #[must_use]
    pub fn new(models: FakeModels) -> FakeProvider {
        FakeProvider {
            models,
            received: Some(Arc::new(Mutex::new(Vec::new()))),
        }
    }

    /// Serve benchmark replies without retaining a copy of every measured input.
    #[must_use]
    pub fn unrecorded(models: FakeModels) -> Self {
        Self {
            models,
            received: None,
        }
    }

    /// The calls received, in order.
    ///
    /// # Panics
    /// Panics if this provider was constructed without request recording.
    #[must_use]
    pub fn received(&self) -> Vec<Call> {
        self.received
            .as_ref()
            .expect("request recording is disabled")
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Provider for FakeProvider {
    fn call(&self, call: &Call) -> Answering {
        if let Some(received) = &self.received {
            received
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(call.clone());
        }
        let (reply, delay) = self.models.answer(call);
        Box::pin(async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            reply
        })
    }
}
