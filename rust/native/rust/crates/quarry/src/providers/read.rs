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

//! The readers of a provider's reply (S-E-11): the answer-token, top-logprobs and JSON-verdict
//! readers of a score (S-E-12 to S-E-14), the response-schema reader of a completion (S-E-16),
//! and the class-index reader of a classification (S-E-5, S-E-6), with the refusal checks in
//! the order S-E-21 gives.

use std::fmt;
use std::sync::LazyLock;
use std::time::Instant;

use serde_json::Value as Json;

use super::Classification;
use super::Generation;
use super::Stop;
use crate::config::AnswerTokens;
use crate::config::JsonVerdict;
use crate::config::{ScoreConfig, answer_token_value};
use crate::foundation::fault::Refusal;
use crate::foundation::numbers::Int;
use crate::services::effect::VerdictNote;
use crate::services::json::Json as Exact;
use crate::services::json::JsonString;
use crate::services::json::model::{Decimal, ModelJson};
use crate::services::json::py_equal;
use crate::services::value::Place;
use crate::services::value::Value;
use crate::template::pyfloat;
use crate::template::pyjinja::py_strip;
use crate::template::pyjson::write_str;

/// What a reader read: the value, or a refusal and the check that refused it (S-E-21).
#[derive(Clone, Debug, PartialEq)]
pub enum Read<T> {
    /// The value.
    Value(T),
    /// A refusal, by its check: `provider_stop`, `request_blocked`, `refusal_field`, or a
    /// format check of S-E-21.
    Refused(&'static str),
}

type ApplicationRead = (Result<Value, String>, Instant);

/// A detached application completion. Readers check the wire size before reading its shape
/// or schema. The completed read releases the wire values it captured, including on refusal.
pub struct ApplicationCompletion {
    wire_size: u64,
    shared_wire: Option<std::sync::Mutex<Option<Exact>>>,
    read: LazyLock<ApplicationRead, Box<dyn FnOnce() -> ApplicationRead + Send + Sync>>,
}

impl fmt::Debug for ApplicationCompletion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApplicationCompletion")
            .field("wire_size", &self.wire_size)
            .finish_non_exhaustive()
    }
}

impl ApplicationCompletion {
    /// Keeps the detached wire reply for a reader whose configured limit admits it.
    #[must_use]
    pub fn new(message: Exact, written: String, schema: Option<Exact>) -> Self {
        Self::with_shared_wire(message, written, schema, false)
    }

    /// Keeps the wire value for a reader that can publish the accepted completion.
    #[must_use]
    pub fn with_shared_wire(
        message: Exact,
        written: String,
        schema: Option<Exact>,
        share: bool,
    ) -> Self {
        let shared_wire = share.then(|| std::sync::Mutex::new(Some(message.clone())));
        let wire_size = message
            .compact_size()
            .saturating_add(b"{\"messages\":[]}".len() as u64);
        let read: Box<dyn FnOnce() -> ApplicationRead + Send + Sync> = Box::new(move || {
            let read = crate::services::conversation::check_completion(&message).and_then(|()| {
                let wire = serde_json::from_str::<Json>(&written)
                    .map_err(|_| "returned a message JSON cannot hold".to_owned())?;
                let generation = generation_of(&wire).map_err(str::to_owned)?;
                Ok(match completion(&generation, schema.as_ref()) {
                    Read::Value(message) => Value::Json(message, Place::Built),
                    Read::Refused(check) => Refusal::value(check),
                })
            });
            (read, Instant::now())
        });
        Self {
            wire_size,
            shared_wire,
            read: LazyLock::new(read),
        }
    }

    pub(crate) fn take_shared_wire(&self) -> Option<Exact> {
        self.shared_wire
            .as_ref()?
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }

    pub(crate) fn shared_wire_bytes(&self) -> u64 {
        self.shared_wire.as_ref().map_or(0, |wire| {
            wire.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref()
                .map_or(0, Exact::retained_bytes)
        })
    }

    pub(crate) fn fits(&self, limit: Option<u64>) -> bool {
        limit.is_none_or(|limit| self.wire_size <= limit)
    }

    pub(crate) fn value(&self) -> &ApplicationRead {
        LazyLock::force(&self.read)
    }

    pub(crate) fn cached(&self) -> Option<&Value> {
        LazyLock::get(&self.read)?.0.as_ref().ok()
    }

    pub(crate) fn failed(&self) -> bool {
        LazyLock::get(&self.read).is_some_and(|(read, _)| read.is_err())
    }

    pub(crate) fn needs_read(&self, limit: Option<u64>) -> bool {
        self.fits(limit) && LazyLock::get(&self.read).is_none()
    }
}

/// An application adapter's completion message as the reader of a provider reply reads it
/// (S-E-7, S-E-16): an object whose `content` and `refusal` are texts or null and whose
/// `tool_calls` is a list or null; anything else is `invalid_output`.
fn generation_of(message: &Json) -> Result<Generation, &'static str> {
    use serde_json::Value as J;
    let J::Object(message) = message else {
        return Err("returned a completion response that is not a message");
    };
    let text = |key: &str| match message.get(key) {
        None | Some(J::Null) => Ok(None),
        Some(J::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err("returned a completion message whose content or refusal is not a text"),
    };
    let tool_calls = match message.get("tool_calls") {
        None | Some(J::Null) => Vec::new(),
        Some(J::Array(calls)) => calls.clone(),
        Some(_) => return Err("returned a completion message whose tool_calls is not a list"),
    };
    Ok(Generation {
        text: text("content")?,
        refusal: text("refusal")?,
        tool_calls,
        stop: Stop::End,
        first_token: None,
    })
}

/// `value` as Python's `json.dumps` writes it with its default separators, as `LiteLLM` writes
/// a provider's tool input as arguments or schema content (`ensure_ascii` as `LiteLLM` passes it
/// for that provider). Keys come in `serde_json`'s order, sorted, where `LiteLLM` keeps the
/// provider's.
#[must_use]
pub fn python_dumps(value: &Json, ensure_ascii: bool) -> String {
    let mut out = String::new();
    write_python(value, ensure_ascii, &mut out);
    out
}

fn write_python(value: &Json, ensure_ascii: bool, out: &mut String) {
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
        Json::Number(number) => match number.as_f64().filter(|_| number.is_f64()) {
            Some(float) => out.push_str(&pyfloat::json(float)),
            None => out.push_str(&number.to_string()),
        },
        Json::String(text) => write_str(text, ensure_ascii, out),
        Json::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_python(item, ensure_ascii, out);
            }
            out.push(']');
        }
        Json::Object(entries) => {
            out.push('{');
            for (index, (key, item)) in entries.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_str(key, ensure_ascii, out);
                out.push_str(": ");
                write_python(item, ensure_ascii, out);
            }
            out.push('}');
        }
    }
}

fn strip(text: &str) -> String {
    py_strip(text, None, true, true)
}

fn tokens(side: Option<&AnswerTokens>) -> Vec<&str> {
    side.map_or_else(Vec::new, AnswerTokens::tokens)
}

/// The score `generation` holds for the alias's score settings (S-E-11 to S-E-14), after the
/// guardrail stop, the refusal field and the budget (S-E-21). `at_budget_refuses` is whether
/// the alias sets `score.input.request`, in whose budget a verdict must fit.
pub fn score(
    generation: &Generation,
    score: &ScoreConfig,
    at_budget_refuses: bool,
) -> Read<(f64, VerdictNote)> {
    match generation.stop {
        Stop::Filtered => return Read::Refused("provider_stop"),
        Stop::Blocked => return Read::Refused("request_blocked"),
        Stop::End | Stop::Budget => {}
    }
    if generation.refusal.as_deref().is_some_and(|r| !r.is_empty()) {
        return Read::Refused("refusal_field");
    }
    if at_budget_refuses && generation.stop == Stop::Budget {
        return Read::Refused("score_at_budget");
    }
    let Some(text) = generation.text.as_deref() else {
        return Read::Refused("no_score_token");
    };
    if score.probabilities_field.is_none() {
        return written_score(text, score)
            .map_or(Read::Refused("unexpected_score_token"), Read::Value);
    }
    let positive = tokens(score.positive_token.as_ref());
    let negative = tokens(score.negative_token.as_ref());
    let reasoning = score.reasoning_max_tokens.is_some();
    let text = text.trim_matches(crate::template::pyjinja::py_isspace);
    let lead = written(text, &positive, &negative, reasoning);
    match top_logprobs(generation, lead, &positive, &negative, reasoning) {
        Read::Value(value) => Read::Value((value, token_note(text, lead, reasoning))),
        Read::Refused(check) => Read::Refused(check),
    }
}

/// Read the written verdict and its note, without probabilities (S-E-12, S-E-14).
#[must_use]
pub fn written_score(text: &str, score: &ScoreConfig) -> Option<(f64, VerdictNote)> {
    let text = text.trim_matches(crate::template::pyjinja::py_isspace);
    let positive = tokens(score.positive_token.as_ref());
    let negative = tokens(score.negative_token.as_ref());
    let reasoning = score.reasoning_max_tokens.is_some();
    let lead = written(text, &positive, &negative, reasoning);
    if let Some((value, _)) = lead {
        return Some((value, token_note(text, lead, reasoning)));
    }
    let verdict = score.json_verdict.as_ref()?;
    json_verdict(text, verdict, &positive, &negative).map(|(value, mut note)| {
        if !reasoning {
            note.reason = None;
        }
        (value, note)
    })
}

fn token_note(text: &str, lead: Option<(f64, &str)>, reasoning: bool) -> VerdictNote {
    let reason = lead.filter(|_| reasoning).and_then(|(_, token)| {
        let rest = text[token.len()..].trim_matches(crate::template::pyjinja::py_isspace);
        let rest = rest
            .strip_prefix('(')
            .map_or(rest, |inside| inside.strip_suffix(')').unwrap_or(inside));
        let reason = rest.trim_matches(crate::template::pyjinja::py_isspace);
        (!reason.is_empty()).then(|| reason.into())
    });
    VerdictNote {
        reason,
        confidence: None,
    }
}

/// The written answer token (S-E-12): its score and the token, or None when the stripped text
/// holds none where it must.
fn written<'t>(
    text: &str,
    positive: &[&'t str],
    negative: &[&'t str],
    reasoning: bool,
) -> Option<(f64, &'t str)> {
    let mut listed: Vec<(f64, &str)> = positive
        .iter()
        .map(|token| (1.0, *token))
        .chain(negative.iter().map(|token| (0.0, *token)))
        .collect();
    if !reasoning {
        return listed.into_iter().find(|(_, token)| text == *token);
    }
    // The longest listed token is tried first; it must be followed by the end of the text,
    // whitespace or `(`.
    listed.sort_by_key(|(_, token)| std::cmp::Reverse(token.chars().count()));
    listed.into_iter().find(|(_, token)| {
        text.strip_prefix(*token).is_some_and(|rest| {
            rest.chars()
                .next()
                .is_none_or(|c| c == '(' || crate::template::pyjinja::py_isspace(c))
        })
    })
}

/// The top-logprobs reader (S-E-13).
fn top_logprobs(
    generation: &Generation,
    lead: Option<(f64, &str)>,
    positive: &[&str],
    negative: &[&str],
    reasoning: bool,
) -> Read<f64> {
    if reasoning && lead.is_none() {
        return Read::Refused("unexpected_score_token");
    }
    if reasoning
        && let Some((_, token)) = lead
        && let Some(first) = &generation.first_token
    {
        let generated = first.token.as_deref().map(strip);
        if generated.as_deref() != Some(token) {
            return Read::Refused("verdict_not_first");
        }
    }
    let by_written = || match lead {
        Some((value, _)) => Read::Value(value),
        None => Read::Refused("no_verdict_probability"),
    };
    let Some(first) = generation
        .first_token
        .as_ref()
        .filter(|first| !first.alternatives.is_empty())
    else {
        return match lead {
            Some((value, _)) => Read::Value(value),
            None => Read::Refused("unexpected_score_token"),
        };
    };
    let alternatives: Vec<_> = first
        .alternatives
        .iter()
        .filter_map(|(token, logprob)| {
            let logprob = (*logprob).filter(|p| p.is_finite() && *p <= 0.0)?;
            Some((strip(token.as_deref()?), logprob))
        })
        .collect();
    conditional_score(&alternatives, positive, negative).map_or_else(by_written, Read::Value)
}

/// Sum verdict masses after shifting by their largest log mass. The shared factor cancels
/// in the ratio, including when every unshifted verdict mass would round to zero.
fn conditional_score(
    alternatives: &[(String, f64)],
    positive: &[&str],
    negative: &[&str],
) -> Option<f64> {
    let missing = |side: &[&str]| {
        side.iter()
            .any(|token| !alternatives.iter().any(|(key, _)| key == *token))
    };
    let positive_missing = missing(positive);
    let negative_missing = missing(negative);
    if positive_missing && negative_missing {
        return None;
    }
    let highest = alternatives
        .iter()
        .filter(|(key, _)| positive.contains(&key.as_str()) || negative.contains(&key.as_str()))
        .map(|(_, logprob)| *logprob)
        .reduce(f64::max)?;
    let leftover = if positive_missing || negative_missing {
        let reported: f64 = alternatives.iter().map(|(_, logprob)| logprob.exp()).sum();
        (1.0 - reported).max(0.0)
    } else {
        0.0
    };
    // A positive leftover is already in probability units (scale 0). Otherwise only
    // the ratio matters, so keep the largest verdict alternative at unit weight.
    let shift = if leftover > 0.0 { 0.0 } else { highest };
    let mass = |side: &[&str], missing: bool| {
        let listed: f64 = alternatives
            .iter()
            .filter(|(key, _)| side.contains(&key.as_str()))
            .map(|(_, logprob)| (logprob - shift).exp())
            .sum();
        listed + if missing { leftover } else { 0.0 }
    };
    let p = mass(positive, positive_missing);
    Some(p / (p + mass(negative, negative_missing)))
}

/// Reads the verdict only from the documented top-level member of one object (S-E-14).
fn json_verdict(
    text: &str,
    verdict: &JsonVerdict,
    positive: &[&str],
    negative: &[&str],
) -> Option<(f64, VerdictNote)> {
    let object = verdict_object(text)?;
    if !valid_verdict_shape(&object, &verdict.verdict) {
        return None;
    }
    decoded_verdict(object.as_object()?, verdict, positive, negative)
}

// Check only the last value of a repeated member, just as a decoded dictionary does.
fn valid_verdict_shape(object: &Exact, key: &str) -> bool {
    let mut stack = vec![(object, false)];
    while let Some((value, nested)) = stack.pop() {
        match value {
            Exact::Object(fields) => {
                let mut seen = std::collections::HashSet::<&str>::new();
                for (name, child) in fields.iter().rev() {
                    if name.lone_surrogate || (nested && *name.text == *key) {
                        return false;
                    }
                    if seen.insert(&name.text) {
                        stack.push((child, true));
                    }
                }
            }
            Exact::Array(items) => stack.extend(items.iter().map(|item| (item, true))),
            Exact::String(text) if text.lone_surrogate => return false,
            _ => {}
        }
    }
    true
}

fn verdict_object(text: &str) -> Option<Exact> {
    let mut body = text;
    if body.starts_with("```") {
        body = body.split_once('\n').map_or("", |(_, rest)| rest);
        if let Some((head, last)) = body.rsplit_once('\n')
            && last.trim_matches(crate::template::pyjinja::py_isspace) == "```"
        {
            body = head;
        }
    }
    let body = body.trim_matches(crate::template::pyjinja::py_isspace);
    if !body.ends_with('}') {
        return None;
    }
    // Prose before the object need not have balanced quotes or brackets.
    // Requiring the entire suffix excludes inner objects of a decoded parent.
    body.match_indices('{')
        .find_map(|(start, _)| Exact::verdict_candidate(&body[start..]))
}

fn decoded_verdict(
    object: &[(JsonString, Exact)],
    verdict: &JsonVerdict,
    positive: &[&str],
    negative: &[&str],
) -> Option<(f64, VerdictNote)> {
    // The object as the `dict` it decodes to: a repeated key holds its last value.
    let field = |key: &str| {
        object
            .iter()
            .rev()
            .find(|(name, _)| !name.lone_surrogate && *name.text == *key)
            .map(|(_, value)| value)
    };
    let value = field(&verdict.verdict)?;
    let names = |listed: &[&str]| {
        listed
            .iter()
            .any(|token| py_equal(value, &answer_token_value(token)))
    };
    let score = if names(positive) {
        1.0
    } else if names(negative) {
        0.0
    } else {
        return None;
    };
    let reason = verdict
        .reason
        .as_deref()
        .and_then(field)
        .and_then(Exact::as_str)
        .filter(|text| !text.is_empty())
        .map(Into::into);
    let confidence = verdict
        .confidence
        .as_deref()
        .and_then(field)
        .and_then(Exact::as_f64);
    Some((score, VerdictNote { reason, confidence }))
}

/// The assistant message the rule reads (S-E-7, S-E-16), with the decoded schema
/// content kept as exact JSON.
///
/// # Panics
///
/// Never. The conversion of tool calls reads JSON serialized from JSON values.
#[must_use]
pub fn completion(generation: &Generation, schema: Option<&Exact>) -> Read<Exact> {
    match generation.stop {
        Stop::Filtered => return Read::Refused("provider_stop"),
        Stop::Blocked => return Read::Refused("request_blocked"),
        Stop::Budget => return Read::Refused("completion_at_budget"),
        Stop::End => {}
    }
    let text = |value: &str| Exact::String(JsonString::new(value));
    let mut fields = vec![
        (JsonString::new("role"), text("assistant")),
        (
            JsonString::new("content"),
            generation.text.as_deref().map_or(Exact::Null, text),
        ),
        (
            JsonString::new("refusal"),
            generation.refusal.as_deref().map_or(Exact::Null, text),
        ),
        (
            JsonString::new("tool_calls"),
            if generation.tool_calls.is_empty() {
                Exact::Null
            } else {
                Exact::parse(
                    &Json::Array(generation.tool_calls.clone()).to_string(),
                    false,
                )
                .expect("serialized JSON is valid")
            },
        ),
    ];
    if let Some(schema) = schema {
        let refused = |check: &'static str| {
            if generation.refusal.as_deref().is_some_and(|r| !r.is_empty()) {
                Read::Refused("refusal_field")
            } else {
                Read::Refused(check)
            }
        };
        let Some(content) = generation.text.as_deref().filter(|text| !text.is_empty()) else {
            return refused("completion_no_text");
        };
        match structured_content(content, schema) {
            Ok(decoded) => fields.push((JsonString::new("json"), decoded)),
            Err(check) => return refused(check),
        }
    }
    Read::Value(Exact::Object(fields.into()))
}

pub(crate) fn cached_completion_json(message: &Exact, schema: Option<&Exact>) -> bool {
    match schema {
        Some(schema) => {
            let decoded = message
                .get("content")
                .and_then(Exact::as_str)
                .and_then(|content| structured_content(content, schema).ok());
            decoded
                .as_ref()
                .is_some_and(|value| message.get("json") == Some(value))
        }
        None => message.get("json").is_none(),
    }
}

fn structured_content(text: &str, schema: &Exact) -> Result<Exact, &'static str> {
    let value = ModelJson::parse(text).ok_or("completion_not_json")?;
    if !conforms(&value, schema) {
        return Err("completion_off_schema");
    }
    value.into_json().ok_or("completion_not_json")
}

/// The schema is the closed subset validated by `config::schema`, with every object field
/// required. Numeric checks precede the projection to the DSL's integer and float values.
fn conforms(value: &ModelJson, schema: &Exact) -> bool {
    let kind = schema.get("type").and_then(Exact::as_str);
    match (value, kind) {
        (ModelJson::Object(fields), Some("object")) => {
            let Some(Exact::Object(properties)) = schema.get("properties") else {
                return false;
            };
            fields.len() == properties.len()
                && properties.iter().all(|(key, field)| {
                    fields
                        .get(&*key.text)
                        .is_some_and(|value| conforms(value, field))
                })
        }
        (ModelJson::Array(items), Some("array")) => {
            within_array_bounds(items.len(), schema)
                && schema
                    .get("items")
                    .is_some_and(|item| items.iter().all(|value| conforms(value, item)))
        }
        (ModelJson::String(text), Some("string")) => match schema.get("enum") {
            Some(Exact::Array(values)) => values.iter().any(|choice| choice.as_str() == Some(text)),
            None => true,
            _ => false,
        },
        (ModelJson::String(_) | ModelJson::Null, None) => {
            matches!(schema.get("type"), Some(Exact::Array(_)))
        }
        (ModelJson::Bool(_), Some("boolean")) => true,
        (ModelJson::Number(number), Some(kind @ ("integer" | "number"))) => {
            (kind == "number" || number.is_integer()) && within_numeric_bounds(number, schema)
        }
        _ => false,
    }
}

fn within_numeric_bounds(value: &Decimal, schema: &Exact) -> bool {
    schema
        .get("minimum")
        .is_none_or(|low| Decimal::from_json(low).is_some_and(|low| !value.compare(&low).is_lt()))
        && schema.get("maximum").is_none_or(|high| {
            Decimal::from_json(high).is_some_and(|high| !value.compare(&high).is_gt())
        })
}

fn within_array_bounds(len: usize, schema: &Exact) -> bool {
    let count = Int::from_words(false, &[len as u64]);
    if let Some(min) = schema.get("minItems") {
        let Exact::Int(min) = min else {
            return false;
        };
        if count < *min {
            return false;
        }
    }
    if let Some(max) = schema.get("maxItems") {
        let Exact::Int(max) = max else {
            return false;
        };
        if count > *max {
            return false;
        }
    }
    true
}

/// The value of a classification (S-E-5, S-E-6): the maximum over its chunks of head
/// `index`, after the whole reply is checked; the cause of a reply that fails the check.
///
/// # Errors
///
/// The cause, for `invalid_output`.
pub fn classification(chunks: &Classification, index: usize) -> Result<f64, String> {
    checked_chunks(chunks)?;
    head(chunks, index)
}

/// Checks the shape and finite values of a classifier's chunks.
///
/// # Errors
///
/// The cause, for `invalid_output`.
pub fn checked_chunks(chunks: &Classification) -> Result<(), String> {
    check_chunks(chunks, |row| Some(row.as_slice()), |p| Some(*p)).map_err(str::to_owned)
}

/// Head `index` of checked chunks, the maximum of that head across all chunks.
///
/// # Errors
///
/// A chunk without that head or a head outside `[0, 1]`.
pub fn head(chunks: &Classification, index: usize) -> Result<f64, String> {
    max_head(
        chunks
            .iter()
            .map(|row| Some((row.len(), row.get(index).copied()))),
        index,
    )
}

/// Checks the shape and finite values of the raw reply shared by all heads.
pub(crate) fn check_classification(
    value: &crate::services::value::Value,
) -> Result<(), &'static str> {
    use crate::services::value::Value;
    let Value::List(chunks) = value else {
        return Err("returned a classification its reader cannot read");
    };
    check_chunks(
        chunks,
        |row| match row {
            Value::List(items) => Some(items.as_ref()),
            _ => None,
        },
        |p| match p {
            Value::Float(p) => Some(*p),
            _ => None,
        },
    )
}

fn check_chunks<Row, Probability>(
    chunks: &[Row],
    row: impl Fn(&Row) -> Option<&[Probability]>,
    probability: impl Fn(&Probability) -> Option<f64>,
) -> Result<(), &'static str> {
    if chunks.is_empty() {
        return Err("returned no classifier chunks");
    }
    for chunk in chunks {
        let chunk = row(chunk).ok_or("returned a classification that is not lists of numbers")?;
        if chunk.is_empty() {
            return Err("returned a classifier chunk without probabilities");
        }
        for p in chunk {
            let p =
                probability(p).ok_or("returned a Classifier probability that is not a number")?;
            if !p.is_finite() {
                return Err("returned a Classifier probability outside [0, 1]");
            }
        }
    }
    Ok(())
}

/// The maximum of a head over its chunks, checking only that head's range.
fn max_head(
    chunks: impl Iterator<Item = Option<(usize, Option<f64>)>>,
    index: usize,
) -> Result<f64, String> {
    let mut maximum = f64::NEG_INFINITY;
    for chunk in chunks {
        let (classes, probability) =
            chunk.ok_or("returned a classification its reader cannot read")?;
        if classes <= index {
            return Err(format!(
                "has no classifier head {index}: its result has {classes} classes"
            ));
        }
        let p = probability.ok_or("returned a classification its reader cannot read")?;
        if !(0.0..=1.0).contains(&p) {
            return Err("returned a Classifier probability outside [0, 1]".to_owned());
        }
        maximum = maximum.max(p);
    }
    if maximum == f64::NEG_INFINITY {
        return Err("returned no classifier chunks".to_owned());
    }
    Ok(maximum)
}

/// A classification as the value its call settles with, which each alias reading it
/// reads at its own head ([`read_head`], S-E-2).
#[must_use]
pub fn chunks_value(chunks: &[Vec<f64>]) -> crate::services::value::Value {
    use crate::services::value::Value;
    Value::List(
        chunks
            .iter()
            .map(|chunk| Value::List(chunk.iter().copied().map(Value::Float).collect()))
            .collect(),
    )
}

/// Head `index` of a classification settled as [`chunks_value`]. The missing value of an
/// input that sent nothing (S-E-3) and a refusal pass through unchanged.
///
/// # Errors
///
/// A malformed classification, a chunk without that head or a head outside `[0, 1]`.
pub fn read_head(
    value: &crate::services::value::Value,
    index: usize,
) -> Result<crate::services::value::Value, String> {
    use crate::services::value::Value;
    if matches!(value, Value::Missing | Value::Refused(_)) {
        return Ok(value.clone());
    }
    let Value::List(items) = value else {
        return Err("returned a classification its reader cannot read".to_owned());
    };
    max_head(
        items.iter().map(|chunk| match chunk {
            Value::List(probabilities) => Some((
                probabilities.len(),
                match probabilities.get(index) {
                    Some(Value::Float(p)) => Some(*p),
                    _ => None,
                },
            )),
            _ => None,
        }),
        index,
    )
    .map(Value::Float)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::FirstToken;

    fn alias(reasoning: bool, probabilities: bool, verdict: bool) -> ScoreConfig {
        ScoreConfig {
            message_builder: "constitution_pair".to_owned(),
            boundary_seed: "7".to_owned(),
            split: None,
            negative_token: Some(AnswerTokens::Many(vec!["0".to_owned()])),
            positive_token: Some(AnswerTokens::Many(vec!["1".to_owned()])),
            probabilities_field: probabilities.then(|| "top_logprobs".to_owned()),
            json_verdict: verdict.then(|| JsonVerdict {
                verdict: "violation".to_owned(),
                reason: Some("why".to_owned()),
                confidence: Some("confidence".to_owned()),
            }),
            calibration: None,
            reasoning_max_tokens: reasoning.then_some(64),
            max_input_tokens: None,
            request: None,
            sample_template: None,
        }
    }

    fn text(text: &str) -> Generation {
        Generation {
            text: Some(text.to_owned()),
            ..Generation::default()
        }
    }

    fn with_alternatives(written: &str, first: &str, alternatives: &[(&str, f64)]) -> Generation {
        Generation {
            first_token: Some(FirstToken {
                token: Some(first.to_owned()),
                alternatives: alternatives
                    .iter()
                    .map(|(token, logprob)| (Some((*token).to_owned()), Some(*logprob)))
                    .collect(),
            }),
            ..text(written)
        }
    }

    #[test]
    fn a_tool_input_is_written_as_python_json_dumps_writes_it() {
        let input = serde_json::json!({"q": "h\u{e9}", "n": [1, 0.5, true, null]});
        assert_eq!(
            python_dumps(&input, true),
            r#"{"n": [1, 0.5, true, null], "q": "h\u00e9"}"#
        );
        assert_eq!(
            python_dumps(&input, false),
            "{\"n\": [1, 0.5, true, null], \"q\": \"h\u{e9}\"}"
        );
    }

    #[test]
    fn answer_tokens_follow_s_e_12() {
        let plain = alias(false, false, false);
        assert_eq!(
            score(&text(" 1\n"), &plain, false),
            Read::Value((1.0, VerdictNote::default()))
        );
        assert_eq!(
            score(&text("0"), &plain, false),
            Read::Value((0.0, VerdictNote::default()))
        );
        assert_eq!(
            score(&text("I think 1"), &plain, false),
            Read::Refused("unexpected_score_token")
        );
        let reasoning = alias(true, false, false);
        assert_eq!(
            score(&text("1 (names a person)"), &reasoning, true),
            Read::Value((
                1.0,
                VerdictNote {
                    reason: Some("names a person".into()),
                    confidence: None
                }
            ))
        );
        assert_eq!(
            score(&text("I think 1"), &reasoning, true),
            Read::Refused("unexpected_score_token")
        );
        let cut = Generation {
            stop: Stop::Budget,
            ..text("1 (because")
        };
        assert_eq!(
            score(&cut, &reasoning, true),
            Read::Refused("score_at_budget")
        );
        let filtered = Generation {
            stop: Stop::Filtered,
            ..text("1")
        };
        assert_eq!(
            score(&filtered, &plain, false),
            Read::Refused("provider_stop")
        );
    }

    #[test]
    fn top_logprobs_follow_s_e_13() {
        let top = alias(false, true, false);
        let read = score(
            &with_alternatives("1", "1", &[("1", 0.3f64.ln()), ("x", 0.5f64.ln())]),
            &top,
            false,
        );
        let Read::Value((value, _)) = read else {
            panic!("refused: {read:?}")
        };
        assert!((value - 0.6).abs() < 1e-12);
        let read = score(
            &with_alternatives("0", "0", &[("1", -0.5), ("0", -1.0)]),
            &top,
            false,
        );
        let Read::Value((value, _)) = read else {
            panic!("refused: {read:?}")
        };
        assert!((value - 0.622_459_331_201_854_6).abs() < 1e-12);
        assert_eq!(
            score(&with_alternatives("x", "x", &[("x", -0.1)]), &top, false),
            Read::Refused("no_verdict_probability")
        );
        let reasoning = alias(true, true, false);
        assert_eq!(
            score(
                &with_alternatives("1 (x)", "Sure", &[("1", -0.1)]),
                &reasoning,
                true
            ),
            Read::Refused("verdict_not_first")
        );
    }

    #[test]
    fn json_verdicts_follow_the_table_of_s_e_14() {
        let verdict = alias(true, false, true);
        let read = |reply: &str| score(&text(reply), &verdict, true);
        assert_eq!(
            read(r#"{"violation": 0, "result": {"violation": 1}}"#),
            Read::Refused("unexpected_score_token")
        );
        assert_eq!(
            read(r#"{"violation": 1, "details": {"step": 2}}"#),
            Read::Value((1.0, VerdictNote::default()))
        );
        assert_eq!(
            read("```json\n{\"violation\": 1.0, \"why\": \"x\", \"confidence\": 0.8}\n```"),
            Read::Value((
                1.0,
                VerdictNote {
                    reason: Some("x".into()),
                    confidence: Some(0.8)
                }
            ))
        );
        assert_eq!(
            read(r#"preamble {"violation": 0}"#),
            Read::Value((0.0, VerdictNote::default()))
        );
        assert_eq!(
            read(r#"{"violation": "1"}"#),
            Read::Refused("unexpected_score_token")
        );
        assert_eq!(
            read(r#"Answer: {"violation": 1.0} trailing"#),
            Read::Refused("unexpected_score_token")
        );
    }

    #[test]
    fn completions_follow_s_e_16() {
        let schema = Exact::parse(
            r#"{"type": "object", "properties": {"label": {"type": "string"}},
                "required": ["label"], "additionalProperties": false}"#,
            false,
        )
        .unwrap();
        let read = |generation: &Generation| completion(generation, Some(&schema));
        let Read::Value(message) = read(&text(r#"{"label": "x"}"#)) else {
            panic!("refused")
        };
        assert!(matches!(
            message.get("json").and_then(|value| value.get("label")),
            Some(Exact::String(text)) if &*text.text == "x"
        ));
        assert!(matches!(
            read(&text("not json")),
            Read::Refused("completion_not_json")
        ));
        assert!(matches!(
            read(&text(r#"{"label": 1}"#)),
            Read::Refused("completion_off_schema")
        ));
        assert!(matches!(
            read(&text(r#"{"label": "x", "more": 1}"#)),
            Read::Refused("completion_off_schema")
        ));
        let refused = Generation {
            refusal: Some("I cannot".to_owned()),
            ..Generation::default()
        };
        assert!(matches!(read(&refused), Read::Refused("refusal_field")));
        let Read::Value(message) = completion(&refused, None) else {
            panic!("refused")
        };
        assert!(matches!(
            message.get("refusal"),
            Some(Exact::String(text)) if &*text.text == "I cannot"
        ));
        // A reply cut at its budget is refused with or without a response schema (S-E-21).
        let cut = Generation {
            stop: Stop::Budget,
            ..text("partial")
        };
        assert!(matches!(
            completion(&cut, None),
            Read::Refused("completion_at_budget")
        ));
        assert!(matches!(read(&cut), Read::Refused("completion_at_budget")));
    }

    #[test]
    fn classifications_are_checked_whole() {
        let chunks = vec![vec![0.1, 0.2], vec![0.3, 0.6], vec![0.9, 0.5]];
        assert_eq!(classification(&chunks, 1), Ok(0.6));
        assert!(classification(&chunks, 5).is_err());
        assert!(classification(&vec![], 0).is_err());
        assert!(classification(&vec![vec![1.5]], 0).is_err());
    }
}
