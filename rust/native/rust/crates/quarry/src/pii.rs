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

//! The `pii_finders` adapter runs the `quarry_pii` finder named by an alias's
//! `model` in the current process without calling a remote service.
//!
//! The finder searches the text prepared by the span reader. The phone and IBAN finders
//! search it whole. A pattern finder searches each message's part on its own with its
//! rule's strings (`quarry_pii::pattern_finder`). Results use the sent text's offsets so
//! the span reader can place them through the same rendering (S-E-36).
//!
//! The search runs in the process ([`service::Provider::in_process`]), on the thread that
//! starts the call, a round's pool thread, so its time is the round's; a waiter that starts it
//! again runs it on the CPU pool. It stops at the call's deadline or the scan's cancellation,
//! which it reads between candidates and, inside one search, once per 64 KiB (S-H-33).

use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use minijinja::value::Value as Template;

use crate::config::ModelConfig;
use crate::extension::python::Chars;
use crate::foundation::cancel::Cancel;
use crate::foundation::numbers::Int;
use crate::foundation::process::PerProcess;
use crate::foundation::span::Score;
use crate::pattern::Compiled;
use crate::pattern::Search;
use crate::pattern::code_points;
use crate::pattern::fold::Lowered;
use crate::pattern::interrupt;
use crate::services::call::Call;
use crate::services::call::Payload;
use crate::services::effect as service;
use crate::services::effect::Answering;
use crate::services::effect::Reply;
use crate::services::effect::Turn;
use crate::services::effect::Usage;
use crate::services::span::Span;
use crate::services::value::Value;
use crate::template::builders::Builders;
use crate::template::builders::Rendering;
use crate::template::segments::Place;
use crate::template::segments::SegmentKind;
use crate::template::segments::SegmentMap;

/// The adapter that runs a finder in the process.
pub const ADAPTER: &str = "pii_finders";

/// Reference milliseconds for finder routes.
pub(crate) const COSTS: &[&str] = &["finder.native"];

const IDENTITY_PREFIX: &str = "pii_finders/2 phonenumbers ";

/// Whether to send prepared finder text instead of original messages.
pub(crate) fn is_native_provider(provider: &dyn service::Provider) -> bool {
    provider.reads_finder_text()
}

/// Names accepted by the built-in finders.
#[must_use]
pub fn finder_names() -> Vec<&'static str> {
    quarry_pii::finder_names()
}

/// The failure of a range of only the text the builder added (S-E-36).
const BUILDER_TEXT_ONLY: &str = "returned a span of only the text the input builder added";

/// Whether alias config `config` names a PII finder: its adapter runs one (`pii_finders`, or
/// a registered finder provider) and its `model` is one of the
/// finders. Its model operation is of the finder class, between local and paid (S-B-9,
/// S-B-10).
#[must_use]
pub fn is_finder(config: &ModelConfig) -> bool {
    registered_finder(config)
        || config.adapter == ADAPTER && finder_names().contains(&config.model.as_str())
}

/// A compiled finder owns the model names its factory accepts.
pub(crate) fn registered_finder(config: &ModelConfig) -> bool {
    crate::extension::adapter(&config.adapter)
        .is_some_and(|adapter| adapter.finder && adapter.bind.is_some())
}

/// Why a finder adapter cannot serve an inference operation (S-E-1). Tokenizer operations
/// use the alias's tokenizer, and an unknown model of `pii_finders` has no built-in finder.
#[must_use]
pub fn lacks(config: &ModelConfig, operation: &str) -> Option<String> {
    if !is_finder(config) {
        return None;
    }
    match operation {
        "spans" | "spans_unthresholded" => validate(config).err(),
        "score" | "classify" | "complete" | "classify_windows" => Some(format!(
            "its {} adapter finds only spans, not {operation}",
            config.adapter
        )),
        _ => None,
    }
}

fn validate(config: &ModelConfig) -> Result<&str, String> {
    let Some(builder) = config
        .spans
        .as_ref()
        .filter(|s| s.class_index.is_none())
        .and_then(|s| s.input_builder.as_deref())
    else {
        return Err("finds spans in one text: configure spans, with spans.input.builder and no spans.output.class_index".to_owned());
    };
    if registered_finder(config) {
        return Ok(builder);
    }
    let name = config.model.as_str();
    if !finder_names().contains(&name) {
        let names = finder_names()
            .into_iter()
            .map(|name| format!("'{name}'"))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!("names no finder '{name}'; the finders are {names}"));
    }
    if quarry_pii::pattern_finder(name).is_some() && builder != quarry_pii::PATTERN_FINDER_BUILDER {
        return Err(format!(
            "finder '{name}' searches every message the rule passes: configure spans.input.builder: {}",
            quarry_pii::PATTERN_FINDER_BUILDER
        ));
    }
    Ok(builder)
}

/// Whether a rule reads finder `model`'s spans one at a time, with no item limit, as its
/// rule's strings' matches were read: each pattern finder's but the IP address finder's,
/// whose strings had filters (`pii_patterns.read_one_at_a_time`).
#[must_use]
pub fn reads_one_at_a_time(model: &str) -> bool {
    quarry_pii::pattern_finder(model)
        .is_some_and(|strings| strings.iter().all(|string| string.unless.is_empty()))
}

/// The phone and IBAN finders of this process.
fn finders() -> &'static quarry_pii::Finders {
    static FINDERS: PerProcess<quarry_pii::Finders> = PerProcess::new();
    FINDERS.get(quarry_pii::Finders::new)
}

/// One declared string of a pattern finder, compiled as a `regex fullword` string with its
/// neighbors and check, and its filters, each a regex searched in a window around a match.
struct PatternString {
    search: Search,
    valid: Option<fn(&str) -> bool>,
    unless: Vec<(Search, usize, usize)>,
}

/// What an alias's finder searches with.
enum Finder {
    /// A text finder (`phone_number`, `iban_code`), by name.
    Text(&'static str),
    /// A pattern finder's strings, in its rule's order.
    Pattern(Vec<PatternString>),
}

/// The `pii_finders` transport of one alias.
pub(crate) struct PiiFinder {
    alias: String,
    builder: String,
    finder: Finder,
    identity: String,
}

/// The transport of `pii_finders` alias `alias`, whose `model` names a finder
/// ([`is_finder`]), checked when the rules load.
///
/// # Errors
///
/// The alias is not a span model of one text, or is a pattern finder's alias that reads
/// another builder's text.
pub(crate) fn build(alias: &str, config: &ModelConfig) -> Result<PiiFinder, String> {
    let builder = validate(config).map_err(|cause| format!("Inference model '{alias}' {cause}"))?;
    let model = config.model.as_str();
    let finder = if let Some(name) = quarry_pii::TEXT_FINDERS.iter().find(|name| **name == model) {
        finders()
            .prepare(name)
            .expect("the alias names a text finder");
        // The first render uses the same process-local builder environment as later scans.
        let _ = Builders::shared();
        Finder::Text(name)
    } else {
        let strings = quarry_pii::pattern_finder(model).expect("the alias names a finder");
        Finder::Pattern(strings.iter().map(compiled).collect())
    };
    Ok(PiiFinder {
        alias: alias.to_owned(),
        builder: builder.to_owned(),
        finder,
        identity: format!("{IDENTITY_PREFIX}{}", quarry_pii::PHONENUMBERS_VERSION),
    })
}

/// A pattern finder's string, compiled once.
fn compiled(string: &quarry_pii::PatternString) -> PatternString {
    let search = |pattern: &str, fullword: bool, string: &quarry_pii::PatternString| {
        let declared = crate::foundation::ir::Pattern {
            patterns: vec![pattern.to_owned()],
            nocase: false,
            fullword,
            base64: false,
            regex: true,
            valid: string.check.filter(|_| fullword).map(str::to_owned),
            before: fullword.then(|| string.before.to_owned()),
            after: fullword.then(|| string.after.to_owned()),
        };
        let mut compiled =
            Compiled::new(&declared).expect("every finder's string compiles (quarry-pii tests)");
        (compiled.searches.remove(0), compiled.valid)
    };
    let (main, valid) = search(string.pattern, true, string);
    PatternString {
        search: main,
        valid,
        unless: string
            .unless
            .iter()
            .map(|filter| {
                (
                    search(filter.pattern, false, string).0,
                    filter.left,
                    filter.right,
                )
            })
            .collect(),
    }
}

/// Why a search ends without its ranges.
enum Ended {
    /// The call's deadline passed.
    Stopped,
    /// The call failed: its failure type and message.
    Failed(&'static str, String),
}

impl service::Provider for PiiFinder {
    fn reads_finder_text(&self) -> bool {
        true
    }

    fn sends_message_parts(&self, _operation: &str) -> bool {
        false
    }

    fn call(&self, call: &Call) -> Answering {
        self.call_until(call, None, Turn::default())
    }

    fn identity(&self) -> &str {
        &self.identity
    }

    /// A pattern finder's reply is kept for its scan alone, as its rule's strings' matches
    /// were; the phone and IBAN finders' replies are kept as any model's.
    fn scan_only(&self) -> bool {
        matches!(self.finder, Finder::Pattern(_))
    }

    fn in_process(&self) -> bool {
        true
    }

    fn call_until(&self, call: &Call, deadline: Option<Instant>, turn: Turn) -> Answering {
        let _ = turn;
        self.call_in_process(
            call,
            deadline,
            &Cancel::new(),
            &crate::services::effect::AttemptObserver::default(),
        )
    }

    fn call_in_process(
        &self,
        call: &Call,
        deadline: Option<Instant>,
        cancelled: &Cancel,
        attempts: &crate::services::effect::AttemptObserver,
    ) -> Answering {
        let _attempt = attempts.start();
        let cancelled = cancelled.clone();
        let stop: Rc<dyn Fn() -> bool> = Rc::new(move || {
            cancelled.is_cancelled() || deadline.is_some_and(|at| Instant::now() >= at)
        });
        let reply = match self.find(call, &stop, deadline) {
            Ok(value) => Reply::value(value, Usage::default()),
            Err(Ended::Stopped) => {
                Reply::past_deadline(format!("Inference model '{}' timed out", self.alias))
            }
            Err(Ended::Failed(code, message)) => Reply::failure(
                code,
                format!("Inference model '{}' {message}", self.alias),
                false,
            ),
        };
        Box::pin(std::future::ready(reply))
    }
}

impl PiiFinder {
    /// The reply to `call`: how many ranges the size limit counts and the spans found in the
    /// sent text. The search ends once `stop` returns true, which it does from `until` on.
    fn find(
        &self,
        call: &Call,
        stop: &Rc<dyn Fn() -> bool>,
        until: Option<Instant>,
    ) -> Result<Value, Ended> {
        if call.op != "spans" {
            return Err(Ended::Failed(
                "unsupported",
                format!("finds only spans, not {}", call.op),
            ));
        }
        if let Payload::Text(text) = &call.input {
            return self.find_prepared(call, text, stop, until);
        }
        // A provider can also be called directly with messages. Its reply then names
        // those messages, which are what that caller supplied.
        let mut messages = Vec::new();
        flatten(&call.input, &mut messages)?;
        let context = Template::from_pairs([("messages", Template::from(messages))]);
        let (text, map) = self.rendering(context)?;
        if text.is_empty() {
            return Ok(reply(0, Vec::new()));
        }
        let (ranges, listed) = self.search(&text, || Ok(parts(&map, &text)), stop, until)?;
        let placer = map.placer(&text);
        let spans = ranges
            .into_iter()
            .map(|(start, end)| {
                placed(&placer.place(start, end)).map(|span| Value::Span(Arc::new(span)))
            })
            .collect::<Result<_, _>>()?;
        Ok(reply(listed, spans))
    }

    fn find_prepared(
        &self,
        call: &Call,
        text: &str,
        stop: &Rc<dyn Fn() -> bool>,
        until: Option<Instant>,
    ) -> Result<Value, Ended> {
        let chars = matches!(self.finder, Finder::Pattern(_)).then(|| Chars::new(text));
        let message_parts = || {
            let chars = chars
                .as_ref()
                .expect("pattern finders have a character index");
            let parts = finder_parts(call)
                .filter(|parts| {
                    parts
                        .iter()
                        .all(|&(start, end)| start <= end && end <= chars.len())
                })
                .ok_or_else(|| {
                    Ended::Failed(
                        "invalid_input",
                        "received invalid rendered message ranges".to_owned(),
                    )
                })?;
            Ok(parts
                .into_iter()
                .map(|(start, end)| (chars.byte(start), chars.byte(end)))
                .collect())
        };
        let (ranges, listed) = self.search(text, message_parts, stop, until)?;
        let ranges = if let Some(chars) = chars {
            ranges
                .into_iter()
                .map(|(start, end)| (chars.point(start), chars.point(end)))
                .collect()
        } else {
            code_points(text, &ranges)
        };
        Ok(span_reply(listed, ranges))
    }

    fn search(
        &self,
        text: &str,
        parts: impl FnOnce() -> Result<Vec<(usize, usize)>, Ended>,
        stop: &Rc<dyn Fn() -> bool>,
        until: Option<Instant>,
    ) -> Result<(Vec<(usize, usize)>, usize), Ended> {
        match &self.finder {
            Finder::Text(name) => {
                let ranges = finders()
                    .find(name, text, &mut || stop())
                    .expect("a text finder's name")
                    .map_err(|quarry_pii::Stopped| Ended::Stopped)?;
                let listed = ranges.len();
                Ok((ranges, listed))
            }
            Finder::Pattern(strings) => {
                let parts = parts()?;
                let _scope = interrupt::enter(Rc::clone(stop), until);
                let found = patterns(strings, text, &parts, &**stop);
                if interrupt::take_interrupted() {
                    return Err(Ended::Stopped);
                }
                found
            }
        }
    }

    /// The alias's builder's rendering of `context`, as one text and its segment map.
    fn rendering(&self, context: Template) -> Result<(String, SegmentMap), Ended> {
        match Builders::shared().render(&self.builder, context) {
            Ok(Rendering::Text(text, map)) => Ok((text, map)),
            Ok(Rendering::Messages(_)) => Err(Ended::Failed(
                "configuration",
                format!(
                    "input builder '{}' renders messages, not a text",
                    self.builder
                ),
            )),
            Err(error) => Err(match error.split_once(": ") {
                Some(("configuration", rest)) => Ended::Failed("configuration", rest.to_owned()),
                Some(("invalid_input", rest)) => Ended::Failed("invalid_input", rest.to_owned()),
                _ => Ended::Failed("invalid_input", error),
            }),
        }
    }
}

/// The reply of a finder: the count the size limit holds and the spans.
fn reply(listed: usize, spans: Vec<Value>) -> Value {
    Value::List(Arc::from([
        Value::Int(Int::Small(i64::try_from(listed).unwrap_or(i64::MAX))),
        Value::List(spans.into()),
    ]))
}

/// Finder ranges in the supplied rendering, before source placement.
#[must_use]
pub fn span_reply(listed: usize, ranges: Vec<(usize, usize)>) -> Value {
    let score = finder_score();
    reply(
        listed,
        ranges
            .into_iter()
            .map(|(start, end)| {
                let mut span = Span::exact(0, Arc::from(""), 0, start, end);
                span.score = Some(score);
                Value::Span(Arc::new(span))
            })
            .collect(),
    )
}

fn finder_score() -> Score {
    Score::new(1.0).expect("1 is a score")
}

fn finder_parts(call: &Call) -> Option<Vec<(usize, usize)>> {
    let Payload::List(geometry) = call.args.get(1)? else {
        return None;
    };
    let [Payload::Bool(_), Payload::List(parts)] = geometry.as_slice() else {
        return None;
    };
    parts
        .iter()
        .map(|part| {
            let Payload::List(pair) = part else {
                return None;
            };
            let [Payload::Int(start), Payload::Int(end)] = pair.as_slice() else {
                return None;
            };
            Some((start.parse().ok()?, end.parse().ok()?))
        })
        .collect()
}

/// A finder's reply as the count its size limit holds and its spans in the text sent; `None` for a value that is no finder's reply.
#[must_use]
pub fn reply_spans(value: &Value) -> Option<(usize, &[Value])> {
    let Value::List(items) = value else {
        return None;
    };
    match &**items {
        [Value::Int(Int::Small(listed)), Value::List(spans)] => {
            Some((usize::try_from(*listed).ok()?, spans))
        }
        _ => None,
    }
}

/// The messages of a model input as the builder reads them, in order.
fn flatten(payload: &Payload, out: &mut Vec<Template>) -> Result<(), Ended> {
    match payload {
        Payload::Null => Ok(()),
        Payload::Message { role, content, .. } => {
            out.push(Template::from_pairs([
                ("role", Template::from(Arc::clone(role))),
                ("content", Template::from(Arc::clone(content.as_arc()))),
            ]));
            Ok(())
        }
        Payload::List(items) => items.iter().try_for_each(|item| flatten(item, out)),
        _ => Err(Ended::Failed(
            "unsupported",
            "finds spans only in messages".to_owned(),
        )),
    }
}

/// Each rendered message's byte range in `text`: from where it starts to the separator after
/// it, or the end. The messages and the segments are in text order, so one pass over the
/// segments finds every message's separator.
fn parts(map: &SegmentMap, text: &str) -> Vec<(usize, usize)> {
    let mut separators = map
        .segments
        .iter()
        .filter(|s| s.kind == SegmentKind::Synthetic("separator"))
        .map(|s| s.start)
        .peekable();
    map.messages
        .iter()
        .map(|&(_, start)| {
            while separators.next_if(|at| *at < start).is_some() {}
            (start, separators.peek().copied().unwrap_or(text.len()))
        })
        .collect()
}

/// A pattern finder's byte ranges of `text`, each message's part searched on its own, each
/// range once, sorted, and the count the size limit holds: the most matches one list of the
/// rule's strings held, each range once, before the list's filters (`find_patterns`).
fn patterns(
    strings: &[PatternString],
    text: &str,
    parts: &[(usize, usize)],
    stopped: &dyn Fn() -> bool,
) -> Result<(Vec<(usize, usize)>, usize), Ended> {
    let mut found = Vec::new();
    let mut together = std::collections::BTreeSet::new();
    let mut alone = vec![0usize; strings.len()];
    for &(begin, finish) in parts {
        if finish <= begin {
            continue;
        }
        let part = &text[begin..finish];
        let lowered = || Arc::new(Lowered::new(part));
        for (index, string) in strings.iter().enumerate() {
            if stopped() {
                return Err(Ended::Stopped);
            }
            let matches = string
                .search
                .matches(part, lowered, None, string.valid)
                .map_err(|crate::foundation::fault::Stopped| Ended::Stopped)?;
            for (start, end) in matches {
                let range = (begin + start, begin + end);
                if string.unless.is_empty() {
                    together.insert(range);
                    found.push(range);
                } else {
                    alone[index] += 1;
                    if !dropped(part, start, end, &string.unless)? {
                        found.push(range);
                    }
                }
            }
        }
    }
    found.sort_unstable();
    found.dedup();
    let listed = alone.into_iter().fold(together.len(), usize::max);
    Ok((found, listed))
}

/// Whether a filter drops the match `start..end` of a message's text `part`: its regex
/// matches the text from `left` characters before the match to `right` after it.
fn dropped(
    part: &str,
    start: usize,
    end: usize,
    unless: &[(Search, usize, usize)],
) -> Result<bool, Ended> {
    for (search, left, right) in unless {
        let from = if *left == 0 {
            start
        } else {
            part[..start]
                .char_indices()
                .rev()
                .nth(left - 1)
                .map_or(0, |(at, _)| at)
        };
        let to = part[end..]
            .char_indices()
            .nth(*right)
            .map_or(part.len(), |(at, _)| end + at);
        let window = &part[from..to];
        let found = search
            .matches(window, || Arc::new(Lowered::new(window)), Some(1), None)
            .map_err(|crate::foundation::fault::Stopped| Ended::Stopped)?;
        if !found.is_empty() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The span of a range's places in the input's messages: from the first place's start to the
/// last place's end, scored 1.0, its positions the indexes of the messages (S-E-36).
fn placed(places: &[Place]) -> Result<Span, Ended> {
    let text = |place: &Place| match place {
        Place::Text {
            message,
            start,
            end,
        } => Ok((*message, *start, *end)),
        Place::Part { .. } => Err(Ended::Failed(
            "unsupported",
            "returned a span of a media part, which a finder does not place".to_owned(),
        )),
    };
    let (Some(first), Some(last)) = (places.first(), places.last()) else {
        return Err(Ended::Failed(
            "invalid_output",
            BUILDER_TEXT_ONLY.to_owned(),
        ));
    };
    let (first, start, _) = text(first)?;
    let (last, _, end) = text(last)?;
    let field: Arc<str> = Arc::from("");
    let mut span = Span::exact(first, Arc::clone(&field), 0, start, end);
    span.end_position = last;
    span.score = Some(finder_score());
    Ok(span)
}
