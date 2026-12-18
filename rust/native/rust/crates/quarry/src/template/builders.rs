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

//! Built-in builders as minijinja templates, and the structured rendering they need.
//!
//! A builder that returns request messages writes markers: `msg(role, parts=false)` starts a
//! message, `text_part(p)` starts a text part (a copy of `p` whose `text` is the output that
//! follows), `part(p)` adds a non-text part, `copy(m)` adds a whole message. The formatter
//! records each marker at the output offset a counting writer has reached, so markers must be
//! written at the top level of the template (not inside a macro, `set` block or filter block,
//! whose output is captured before it is written).

#![expect(
    clippy::needless_pass_by_value,
    reason = "minijinja hands filters and functions owned values"
)]

use super::pyjson::{self, Dumps};
use super::pyunicode;
use super::segments::{Mark, Segment, SegmentKind, SegmentMap, Source, label};
use crate::eval::value::TextBytes;
use crate::foundation::once::OnceMap;
use crate::foundation::once::Unfilled;
use crate::foundation::process::PerProcess;
use minijinja::value::{Kwargs, Object, ObjectRepr, Rest, Value, ValueKind};
use minijinja::{Environment, Error, ErrorKind};
use std::cell::RefCell;
use std::io;
use std::sync::Arc;

/// What a marker function places at the offset the writer has reached.
#[derive(Debug, Clone)]
pub(crate) enum MarkerKind {
    Message { role: Value, parts: bool },
    TextPart(Value),
    Part(Value),
    Copy(Value),
    Segment(Mark),
}

/// A template value that writes source markers along with its output.
#[derive(Debug)]
pub(crate) enum Marker {
    Point(MarkerKind),
    TextLines(Value),
}

impl Object for Marker {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Plain
    }
}

thread_local! {
    static WRITTEN: RefCell<usize> = const { RefCell::new(0) };
    static EVENTS: RefCell<Vec<(usize, MarkerKind)>> = const { RefCell::new(Vec::new()) };
}

impl Marker {
    pub(crate) fn write(
        &self,
        write_value: impl FnMut(&Value) -> Result<(), Error>,
    ) -> Result<(), Error> {
        match self {
            Self::Point(kind) => {
                record(kind.clone());
                Ok(())
            }
            Self::TextLines(messages) => write_text_lines(messages, write_value),
        }
    }
}

fn record(kind: MarkerKind) {
    let at = WRITTEN.with(|w| *w.borrow());
    EVENTS.with(|e| e.borrow_mut().push((at, kind)));
}

/// Writes copied text directly to the segment-aware output, in message and part order.
fn write_text_lines(
    messages: &Value,
    mut write_value: impl FnMut(&Value) -> Result<(), Error>,
) -> Result<(), Error> {
    let mark = |mark| record(MarkerKind::Segment(mark));
    for (message, entry) in messages.try_iter()?.enumerate() {
        if message != 0 {
            mark(Mark::Synthetic("separator"));
            write_value(&Value::from("\n"))?;
        }
        mark(Mark::Message(message));
        let content = entry.get_attr("content")?;
        if content.kind() == ValueKind::String {
            mark(Mark::Copied { message, part: 0 });
            write_value(&content)?;
        } else if content.is_true() {
            for (part, value) in content.try_iter()?.enumerate() {
                if value.get_attr("type")?.as_str() == Some("text") {
                    mark(Mark::Copied { message, part });
                    let text = value.get_attr("text")?;
                    if text.is_true() {
                        write_value(&text)?;
                    }
                }
            }
        }
    }
    Ok(())
}

struct Counting(Vec<u8>);

impl io::Write for Counting {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.extend_from_slice(buf);
        WRITTEN.with(|w| *w.borrow_mut() += buf.len());
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Render `name` and return its text and markers.
/// Record segment marks at `offset` bytes past the output written so far: a filter whose
/// output is written next places marks inside it.
fn record_segments(marks: Vec<(usize, Mark)>) {
    let at = WRITTEN.with(|w| *w.borrow());
    EVENTS.with(|e| {
        e.borrow_mut().extend(
            marks
                .into_iter()
                .map(|(offset, mark)| (at + offset, MarkerKind::Segment(mark))),
        );
    });
}

fn render_structured(
    env: &Environment,
    name: &str,
    ctx: Value,
) -> Result<(String, Vec<(usize, MarkerKind)>), Error> {
    WRITTEN.with(|w| *w.borrow_mut() = 0);
    EVENTS.with(|e| e.borrow_mut().clear());
    let tmpl = env.get_template(name)?;
    let mut out = Counting(Vec::new());
    tmpl.render_captured_to(ctx, &mut out)?;
    let text = String::from_utf8(out.0)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    let events = EVENTS.with(|e| std::mem::take(&mut *e.borrow_mut()));
    Ok((text, events))
}

/// A mapping with `key` set to `value`: replaced in place, or appended.
fn with_key(map: &Value, key: &str, value: Value) -> Result<Value, String> {
    let mut pairs = Vec::new();
    let mut found = false;
    for k in map.try_iter().map_err(|e| e.to_string())? {
        let item = if k.as_str() == Some(key) {
            found = true;
            value.clone()
        } else {
            map.get_item(&k).map_err(|e| e.to_string())?
        };
        pairs.push((k, item));
    }
    if !found {
        pairs.push((Value::from(key), value));
    }
    Ok(Value::from_pairs(pairs))
}

/// One message under construction: its role, and its content as a text or as parts.
enum Building {
    Text(Value, String),
    Parts(Value, Vec<Value>),
    Copied(Value),
}

impl Building {
    fn finish(self) -> Value {
        match self {
            Building::Text(role, text) => {
                Value::from_pairs([("role", role), ("content", Value::from(text))])
            }
            Building::Parts(role, parts) => {
                Value::from_pairs([("role", role), ("content", Value::from(parts))])
            }
            Building::Copied(message) => message,
        }
    }
}

/// The request messages a marked rendering holds, key order as written.
fn messages(text: &str, events: &[(usize, MarkerKind)]) -> Result<Vec<Value>, String> {
    let first = events.first().map_or(text.len(), |e| e.0);
    if !text[..first].is_empty() {
        return Err(format!(
            "text before the first message: {:?}",
            &text[..first]
        ));
    }
    let mut out: Vec<Value> = Vec::new();
    let mut current: Option<Building> = None;
    for (n, (at, kind)) in events.iter().enumerate() {
        let end = events.get(n + 1).map_or(text.len(), |e| e.0);
        let chunk = &text[*at..end];
        match kind {
            MarkerKind::Message { role, parts } => {
                if let Some(done) = current.take() {
                    out.push(done.finish());
                }
                current = Some(if *parts {
                    if !chunk.is_empty() {
                        return Err(format!("text outside a part: {chunk:?}"));
                    }
                    Building::Parts(role.clone(), Vec::new())
                } else {
                    Building::Text(role.clone(), chunk.to_owned())
                });
            }
            MarkerKind::TextPart(p) | MarkerKind::Part(p) => {
                let Some(Building::Parts(_, parts)) = current.as_mut() else {
                    return Err("a part outside a message of parts".into());
                };
                let part = if p.is_undefined() || p.is_none() {
                    Value::from_pairs([("type", Value::from("text"))])
                } else {
                    p.clone()
                };
                if matches!(kind, MarkerKind::TextPart(_)) {
                    parts.push(with_key(&part, "text", Value::from(chunk))?);
                } else if chunk.is_empty() {
                    parts.push(part);
                } else {
                    return Err(format!("text after a non-text part: {chunk:?}"));
                }
            }
            MarkerKind::Segment(_) => unreachable!("segment marks are taken out first"),
            MarkerKind::Copy(m) => {
                if !chunk.is_empty() {
                    return Err(format!("text after a copied message: {chunk:?}"));
                }
                if let Some(done) = current.take() {
                    out.push(done.finish());
                }
                current = Some(Building::Copied(m.clone()));
            }
        }
    }
    if let Some(done) = current.take() {
        out.push(done.finish());
    }
    Ok(out)
}

/// `FenceTags(*tags)`: every tag in any letter case as Python's `re.IGNORECASE` matches it,
/// each tag character matching exactly the code points Python's table gives it (S-E-30), not
/// Rust's `(?i)`; `remove` runs in linear time.
pub struct Fence {
    any: regex::Regex,
    last: regex::Regex,
    longest: usize,
}

#[cfg(test)]
thread_local! {
    static FENCE_PROBE_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Fence {
    /// The fence of `tags`.
    ///
    /// # Errors
    ///
    /// The tags make a pattern too large to compile.
    pub fn new(tags: &[String]) -> Result<Fence, Error> {
        let alternatives: Vec<String> = tags
            .iter()
            .map(|tag| {
                tag.chars()
                    .map(
                        |c| match pyunicode::IGNORECASE.iter().find(|(k, _)| *k == c) {
                            Some((_, cps)) => {
                                let class: String = cps
                                    .iter()
                                    .filter_map(|&cp| char::from_u32(cp))
                                    .map(|ch| regex::escape(&ch.to_string()))
                                    .collect();
                                format!("[{class}]")
                            }
                            None => regex::escape(&c.to_string()),
                        },
                    )
                    .collect()
            })
            .collect();
        let pattern = alternatives.join("|");
        let compile = |pattern: &str| {
            regex::Regex::new(pattern)
                .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))
        };
        Ok(Fence {
            any: compile(&pattern)?,
            last: compile(&format!("(?:{pattern})\\z"))?,
            longest: tags.iter().map(|t| t.chars().count()).max().unwrap_or(0),
        })
    }

    /// The fence of `tags`, compiled once per process and tag list.
    ///
    /// # Errors
    ///
    /// As [`Fence::new`].
    pub fn cached(tags: &[String]) -> Result<Arc<Fence>, Error> {
        static FENCES: PerProcess<OnceMap<Vec<String>, Arc<Fence>>> = PerProcess::new();
        // A compile is CPU on a live thread, so a wait for another thread's needs no deadline.
        FENCES
            .get(OnceMap::default)
            .get_or_try_init(tags, None, || Fence::new(tags).map(Arc::new))
            .map_err(Unfilled::failure)
    }

    /// Whether `text` holds a tag.
    #[must_use]
    pub fn found(&self, text: &str) -> bool {
        self.any.is_match(text)
    }

    /// `text` with every tag removed until none is left. A tag holds `<` only at its start
    /// and `>` only at its end, so removing one forms a new tag only from the text kept before
    /// it and the text after it up to the next `>`: after each removal only that end is read
    /// again, and the rest of the text is searched once.
    #[must_use]
    pub fn remove(&self, text: &str) -> String {
        self.without_tags(text).unwrap_or_else(|| text.to_owned())
    }

    /// Remove tags from an owned rendering, keeping its allocation if it has no tag.
    #[must_use]
    pub(crate) fn remove_owned(&self, text: String) -> String {
        self.without_tags(&text).unwrap_or(text)
    }

    fn without_tags(&self, text: &str) -> Option<String> {
        #[cfg(test)]
        record_fence_probe(text.len());
        let mut found = self.any.find(text)?;
        let mut kept = String::with_capacity(text.len());
        let mut position = 0;
        loop {
            kept.push_str(&text[position..found.start()]);
            position = found.end();
            // A tag the removal formed ends at the first `>` after it, and may form another.
            while let Some(offset) = text[position..].find('>') {
                let close = position + offset + 1;
                let after = &text[back_chars(text, close, self.longest).max(position)..close];
                let mut end = String::from(&kept[back_chars(&kept, kept.len(), self.longest)..]);
                end.push_str(after);
                let end = &end[back_chars(&end, end.len(), self.longest)..];
                #[cfg(test)]
                record_fence_probe(end.len());
                let Some(formed) = self.last.find(end) else {
                    break;
                };
                let formed_chars = end[formed.start()..].chars().count();
                let after_chars = text[position..close].chars().count();
                if formed_chars > after_chars {
                    let cut = back_chars(&kept, kept.len(), formed_chars - after_chars);
                    kept.truncate(cut);
                } else {
                    kept.push_str(&text[position..back_chars(text, close, formed_chars)]);
                }
                position = close;
            }
            #[cfg(test)]
            record_fence_probe(text.len() - position);
            match self.any.find_at(text, position) {
                Some(next) => found = next,
                None => break,
            }
        }
        kept.push_str(&text[position..]);
        Some(kept)
    }
}

#[cfg(test)]
fn record_fence_probe(bytes: usize) {
    FENCE_PROBE_BYTES.set(FENCE_PROBE_BYTES.get() + bytes);
}

#[cfg(test)]
mod tests {
    use super::{FENCE_PROBE_BYTES, Fence};

    #[test]
    fn a_nest_of_fence_tags_probes_only_a_bounded_suffix_per_removal() {
        let fence = Fence::new(&["<CONVERSATION-X>".to_owned()]).unwrap();
        let text = format!(
            "left{}{}right",
            "<CONVERSATION-".repeat(64),
            "X>".repeat(64)
        );
        FENCE_PROBE_BYTES.set(0);
        assert_eq!(fence.remove(&text), "leftright");
        // One initial search, up to 63 full suffix probes, then a search of the remainder.
        let bound = text.len() + 63 * "<CONVERSATION-X>".len() + "right".len();
        assert!((1..=bound).contains(&FENCE_PROBE_BYTES.get()));
    }
}

/// The byte offset `count` characters before byte `end` of `text`, or 0.
fn back_chars(text: &str, end: usize, count: usize) -> usize {
    text[..end]
        .char_indices()
        .rev()
        .nth(count.saturating_sub(1))
        .map_or(0, |(at, _)| if count == 0 { end } else { at })
}

fn tags_of(v: &Value) -> Result<Vec<String>, Error> {
    v.try_iter()?
        .map(|t| {
            t.as_str()
                .map(str::to_string)
                .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "tag not a string"))
        })
        .collect()
}

fn fence(tags: &Value) -> Result<Arc<Fence>, Error> {
    Fence::cached(&tags_of(tags)?)
}

fn is_text_part(p: &Value) -> bool {
    p.get_attr("type")
        .ok()
        .and_then(|t| t.as_str().map(|s| s == "text"))
        .unwrap_or(false)
        && p.get_attr("text")
            .is_ok_and(|t| t.kind() == ValueKind::String)
}

fn with_text(part: &Value, text: &str) -> Result<Value, Error> {
    let mut pairs = Vec::new();
    for k in part.try_iter()? {
        let v = if k.as_str() == Some("text") {
            Value::from(text)
        } else {
            part.get_item(&k)?
        };
        pairs.push((k, v));
    }
    Ok(Value::from_pairs(pairs))
}

/// `_fenced_parts(parts, fences)`.
fn fenced_parts(parts: Value, tags: Value) -> Result<Value, Error> {
    let re = fence(&tags)?;
    let mut fenced: Vec<Value> = Vec::new();
    let mut run: Vec<Value> = Vec::new();
    let close_run = |run: &mut Vec<Value>, fenced: &mut Vec<Value>| -> Result<(), Error> {
        let mut cleaned: Vec<Value> = Vec::new();
        for part in run.iter() {
            let original = part.get_attr("text")?;
            let original = original.as_str().unwrap_or_default();
            let text = re.remove(original);
            if text == original {
                cleaned.push(part.clone());
            } else if !text.is_empty() {
                cleaned.push(with_text(part, &text)?);
            }
        }
        let joined: String = cleaned
            .iter()
            .map(|p| {
                p.get_attr("text")
                    .map(|t| t.as_str().unwrap_or_default().to_string())
            })
            .collect::<Result<_, _>>()?;
        let kept = re.remove(&joined);
        if kept == joined {
            fenced.extend(cleaned);
        } else if !kept.is_empty() {
            fenced.push(Value::from_pairs([
                ("type", Value::from("text")),
                ("text", Value::from(kept)),
            ]));
        }
        run.clear();
        Ok(())
    };
    for part in parts.try_iter()? {
        if is_text_part(&part) {
            run.push(part);
            continue;
        }
        close_run(&mut run, &mut fenced)?;
        fenced.push(part);
    }
    close_run(&mut run, &mut fenced)?;
    Ok(Value::from(fenced))
}

/// A wire content part cannot reference media hosted outside the request.
pub(crate) fn require_inline(v: &Value) -> Result<(), Error> {
    match v.kind() {
        ValueKind::Seq => v.try_iter()?.try_for_each(|x| require_inline(&x)),
        ValueKind::Map => {
            if let Ok(url) = v.get_item(&Value::from("url"))
                && !url.is_undefined()
                && !url.as_str().is_some_and(|u| u.starts_with("data:"))
            {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "invalid_input: the conversation has a media URL that is not inline",
                ));
            }
            for k in v.try_iter()? {
                require_inline(&v.get_item(&k)?)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Supported parts kept, others as text. The transport validates the rendered request.
pub(crate) fn inline_parts(content: Value) -> Result<Value, Error> {
    let mut out = Vec::new();
    for part in content.try_iter()? {
        if part.kind() != ValueKind::Map {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "invalid_output: Content parts must be objects",
            ));
        }
        let kind = part.get_attr("type")?;
        if matches!(kind.as_str(), Some("text" | "image_url" | "input_audio")) {
            out.push(part);
        } else {
            let wrapped =
                Value::from_pairs([("part", Value::from("unsupported")), ("value", part)]);
            out.push(Value::from_pairs([
                ("type", Value::from("text")),
                ("text", Value::from(Dumps::python(true).dumps(&wrapped)?)),
            ]));
        }
    }
    Ok(Value::from(out))
}

/// A mapping without the named keys, order kept.
fn omit(v: Value, keys: Rest<String>) -> Result<Value, Error> {
    let mut pairs = Vec::new();
    for k in v.try_iter()? {
        if k.as_str().is_some_and(|s| keys.iter().any(|x| x == s)) {
            continue;
        }
        let val = v.get_item(&k)?;
        pairs.push((k, val));
    }
    Ok(Value::from_pairs(pairs))
}

/// `_pair_join(values)`: values (texts, or lists of parts) joined by newlines, text runs merged
/// around media parts; a text when no media part is left, else a list of parts.
fn pair_join(values: Value) -> Result<Value, Error> {
    let mut content: Vec<Value> = Vec::new();
    let mut text = String::new();
    for (index, value) in values.try_iter()?.enumerate() {
        if index > 0 {
            text.push('\n');
        }
        if value.kind() == ValueKind::String {
            text.push_str(value.as_str().unwrap_or_default());
            continue;
        }
        for part in value.try_iter()? {
            if part.get_attr("type")?.as_str() == Some("text") {
                text.push_str(&super::pyjinja::py_str(&part.get_attr("text")?));
            } else {
                if !text.is_empty() {
                    content.push(Value::from_pairs([
                        ("type", Value::from("text")),
                        ("text", Value::from(std::mem::take(&mut text))),
                    ]));
                }
                content.push(part);
            }
        }
    }
    if content.is_empty() {
        return Ok(Value::from(text));
    }
    if !text.is_empty() {
        content.push(Value::from_pairs([
            ("type", Value::from("text")),
            ("text", Value::from(text)),
        ]));
    }
    Ok(Value::from(content))
}

/// `_encode_evidence(message).pair()`: a message's `constitution_pair` evidence record, its
/// role, content and other fields joined by line breaks (`_pair_join`); a list of parts when it
/// keeps a media part.
///
/// # Errors
///
/// A content part that is not an object, or a media part that is not inline.
pub fn pair_record(message: &Value) -> Result<Value, Error> {
    let get = |key: &str| {
        message
            .get_item(&Value::from(key))
            .unwrap_or(Value::UNDEFINED)
    };
    let text_part =
        |text: Value| Value::from_pairs([("type", Value::from("text")), ("text", text)]);
    let ascii = Dumps::python(true);
    let content = get("content");
    let parts: Vec<Value> = match content.kind() {
        ValueKind::String => vec![text_part(content)],
        ValueKind::Seq => inline_parts(content)?.try_iter()?.collect(),
        ValueKind::Undefined | ValueKind::None => Vec::new(),
        _ => vec![text_part(Value::from(ascii.dumps(&content)?))],
    };
    let values: Vec<Value> = parts
        .into_iter()
        .map(|part| {
            if part
                .get_attr("type")
                .ok()
                .and_then(|t| t.as_str().map(|t| t == "text"))
                == Some(true)
            {
                part.get_attr("text").unwrap_or(Value::UNDEFINED)
            } else {
                Value::from(vec![part])
            }
        })
        .collect();
    let joined = pair_join(Value::from(values))?;
    let role = Value::from_pairs([("original_role", get("role"))]);
    let mut fields = vec![Value::from(ascii.dumps(&role)?)];
    if joined.is_true() {
        fields.push(joined);
    }
    let extra = omit(
        message.clone(),
        Rest(vec!["role".to_owned(), "content".to_owned()]),
    )?;
    if extra.is_true() {
        fields.push(Value::from(ascii.dumps(&extra)?));
    }
    pair_join(Value::from(fields))
}

fn marker(kind: MarkerKind) -> Value {
    Value::from_object(Marker::Point(kind))
}

/// The template of the `constitution` builder's evidence messages alone, which a split of a
/// `constitution` alias measures each chunk by (S-E-44).
pub const EVIDENCE: &str = "_constitution_evidence.jinja";

/// The builder templates every build has, by built-in name; a build adds its own
/// ([`crate::extension::Builder`]).
pub const TEMPLATES: [(&str, &str); 5] = [
    (
        "content_join_ideographic_full_stop",
        include_str!("builders/content_join_ideographic_full_stop.jinja"),
    ),
    ("json_render", include_str!("builders/json_render.jinja")),
    ("constitution", include_str!("builders/constitution.jinja")),
    (
        "constitution_pair",
        include_str!("builders/constitution_pair.jinja"),
    ),
    ("system_one", include_str!("builders/system_one.jinja")),
];

/// Every builder template of this build: the built-in ones, then the extension's.
fn templates() -> impl Iterator<Item = (&'static str, &'static str)> {
    TEMPLATES.into_iter().chain(
        crate::extension::installed()
            .builders
            .iter()
            .map(|builder| (builder.name, builder.template)),
    )
}

/// Whether `name` is a builder of this build, built in or the extension's: one the engine
/// renders itself, which a host's builder cannot replace (S-E-30).
#[must_use]
pub fn is_built_in(name: &str) -> bool {
    templates().any(|(builder, _)| builder == name)
}

/// What a builder renders: one text (classify and span input builders) with its segment map
/// (S-E-35), or request messages (score builders), each as the request sends it.
#[derive(Clone, Debug, PartialEq)]
pub enum Rendering {
    /// One text and its segment map.
    Text(String, SegmentMap),
    /// Request messages, as template values in written key order.
    Messages(Vec<Value>),
}

/// The built-in builders (S-E-30), compiled once.
pub struct Builders {
    environment: Environment<'static>,
}

impl Default for Builders {
    fn default() -> Builders {
        Builders::new()
    }
}

/// A declared message join. Its texts already belong to the scan, so their lengths size
/// the output without copying them into template values or growing the output buffer.
pub(crate) fn joined_content(
    messages: &[(Arc<str>, TextBytes)],
    plain_separator: Option<&str>,
) -> (String, SegmentMap) {
    let separator = plain_separator.unwrap_or("\n");
    let role_prefixes = plain_separator.is_none();
    let bytes = messages.len().saturating_sub(1) * separator.len()
        + messages
            .iter()
            .map(|(role, text)| text.len() + if role_prefixes { role.len() + 2 } else { 0 })
            .sum::<usize>();
    let mut output = String::with_capacity(bytes);
    let mut map = SegmentMap {
        segments: Vec::with_capacity(messages.len().saturating_mul(3)),
        messages: Vec::with_capacity(messages.len()),
    };
    for (message, (role, text)) in messages.iter().enumerate() {
        if message != 0 && !separator.is_empty() {
            map.segments.push(Segment {
                start: output.len(),
                end: output.len() + separator.len(),
                kind: SegmentKind::Synthetic("separator"),
            });
            output.push_str(separator);
        }
        map.messages.push((message, output.len()));
        if role_prefixes {
            map.segments.push(Segment {
                start: output.len(),
                end: output.len() + role.len() + 2,
                kind: SegmentKind::Synthetic("role_prefix"),
            });
            output.push_str(role);
            output.push_str(": ");
        }
        if !text.is_empty() {
            map.segments.push(Segment {
                start: output.len(),
                end: output.len() + text.len(),
                kind: SegmentKind::Copied(Source {
                    message,
                    part: 0,
                    start: 0,
                    end: text.char_count(),
                    offset: 0,
                }),
            });
            output.push_str(text);
        }
    }
    (output, map)
}

impl Builders {
    /// Every built-in builder template, compiled, each checked for unknown filters and tests.
    ///
    /// # Panics
    ///
    /// A built-in template fails to compile, which its tests rule out.
    #[must_use]
    pub fn new() -> Builders {
        let environment = environment();
        for (name, _) in templates() {
            super::check_names(&environment, name).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
        Builders { environment }
    }

    /// The process generation's builders, compiled once (S-H-35): they hold no state between
    /// renders.
    #[must_use]
    pub fn shared() -> &'static Builders {
        static SHARED: PerProcess<Builders> = PerProcess::new();
        SHARED.get(Builders::new)
    }

    /// The rendering of the builder `name` (`constitution`, `system_one`, `json_render`, ...)
    /// with `context`: the messages, and a score
    /// builder's constitution, tools, boundary, answer tokens and settings.
    ///
    /// # Errors
    ///
    /// The builder refuses the input; the text says why, a `configuration:` or
    /// `invalid_input:` prefix naming the failure type where the builder gives one.
    pub fn render(&self, name: &str, context: Value) -> Result<Rendering, String> {
        self.render_output(name, context, true)
    }

    /// Render a provider request, which needs the output but does not read source offsets.
    pub(crate) fn render_without_segment_map(
        &self,
        name: &str,
        context: Value,
    ) -> Result<Rendering, String> {
        self.render_output(name, context, false)
    }

    fn render_output(
        &self,
        name: &str,
        context: Value,
        segment_map: bool,
    ) -> Result<Rendering, String> {
        let (text, mut events) =
            render_structured(&self.environment, name, context).map_err(|e| e.to_string())?;
        let mut marks = Vec::new();
        events.retain(|(at, kind)| match kind {
            MarkerKind::Segment(mark) => {
                if segment_map {
                    marks.push((*at, mark.clone()));
                }
                false
            }
            _ => true,
        });
        if events.is_empty() {
            let map = if segment_map {
                SegmentMap::from_marks(&text, &marks)
            } else {
                SegmentMap::default()
            };
            return Ok(Rendering::Text(text, map));
        }
        messages(&text, &events)
            .map(Rendering::Messages)
            .map_err(|e| format!("structure: {e}"))
    }
}

/// Builders share the chat templates' environment and add their filters and marker functions.
fn environment() -> Environment<'static> {
    let mut env = super::pyjinja::environment();
    env.add_function("text_lines", |messages: Value| {
        Value::from_object(Marker::TextLines(messages))
    });
    env.add_function(
        "reads_role",
        |state: &minijinja::State<'_, '_>, role: &str| reads_role(state.name(), role),
    );
    env.add_template("_text.jinja", include_str!("builders/_text.jinja"))
        .expect("macros");
    env.add_template(
        EVIDENCE,
        include_str!("builders/_constitution_evidence.jinja"),
    )
    .expect("the constitution evidence");
    for (name, text) in templates() {
        env.add_template(name, text)
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
    }
    env.add_filter(
        "fence_remove",
        |text: String, tags: Value| -> Result<String, Error> {
            Ok(fence(&tags)?.remove_owned(text))
        },
    );
    env.add_filter(
        "fence_found",
        |text: String, tags: Value| -> Result<bool, Error> { Ok(fence(&tags)?.found(&text)) },
    );
    env.add_filter("fenced_parts", fenced_parts);
    env.add_filter("inline_parts", inline_parts);
    env.add_filter("omit", omit);
    env.add_filter("pair_join", pair_join);
    env.add_filter("pair_record", |message: Value| pair_record(&message));
    env.add_filter("harmony_strip", |text: String| -> String {
        static HARMONY: PerProcess<regex::Regex> = PerProcess::new();
        if !text.contains("<|") {
            return text;
        }
        HARMONY
            .get(|| regex::Regex::new(r"<\|[^|>]*\|>").expect("a valid pattern"))
            .replace_all(&text, "")
            .into_owned()
    });
    env.add_function(
        "msg",
        |role: Value, kwargs: Kwargs| -> Result<Value, Error> {
            let parts = kwargs.get::<Option<bool>>("parts")?.unwrap_or(false);
            kwargs.assert_all_used()?;
            Ok(marker(MarkerKind::Message { role, parts }))
        },
    );
    env.add_function("text_part", |p: Option<Value>| {
        marker(MarkerKind::TextPart(p.unwrap_or(Value::UNDEFINED)))
    });
    env.add_function("part", |p: Value| marker(MarkerKind::Part(p)));
    env.add_function("copy", |m: Value| marker(MarkerKind::Copy(m)));
    add_segment_marks(&mut env);
    env
}

pub(crate) fn reads_role(builder: &str, role: &str) -> bool {
    crate::extension::builder(builder)
        .is_none_or(|spec| spec.input_roles.is_empty() || spec.input_roles.contains(&role))
}

/// An index a segment mark names.
fn index(value: &Value) -> Result<usize, Error> {
    value
        .as_usize()
        .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "an index of at least 0"))
}

/// The segment marks of S-E-35 and `orjson_mapped`, the JSON rendering of message `i` with its
/// text escaped segments and its media's data URLs media segments.
fn add_segment_marks(env: &mut Environment<'static>) {
    let mark = |m: Mark| marker(MarkerKind::Segment(m));
    env.add_function("seg_copied", move |message: Value, part: Value| {
        Ok::<_, Error>(mark(Mark::Copied {
            message: index(&message)?,
            part: index(&part)?,
        }))
    });
    env.add_function("seg_message", move |message: Value| {
        Ok::<_, Error>(mark(Mark::Message(index(&message)?)))
    });
    env.add_function("seg_synthetic", move |name: String| {
        label(&name)
            .map(|l| mark(Mark::Synthetic(l)))
            .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, format!("no label {name}")))
    });
    env.add_filter(
        "orjson_mapped",
        |message: Value, at: Value| -> Result<Value, Error> {
            let at = index(&at)?;
            let content = message
                .get_item(&Value::from("content"))
                .unwrap_or(Value::UNDEFINED);
            let mut marks = vec![(0, Mark::Synthetic("json_syntax"))];
            let text = pyjson::orjson_sorted_observed(&message, &mut |path, start, end| {
                let mark = match path {
                    [key] if key.as_str() == Some("content") => Some(Mark::Escaped {
                        message: at,
                        part: 0,
                    }),
                    [key, part, field, ..] if key.as_str() == Some("content") => {
                        let kind = part
                            .as_usize()
                            .and_then(|p| content.get_item_by_index(p).ok())
                            .and_then(|p| p.get_item(&Value::from("type")).ok())
                            .and_then(|t| t.as_str().map(str::to_owned));
                        let part = part.as_usize().unwrap_or_default();
                        match (kind.as_deref(), field.as_str(), &path[3..]) {
                            (Some("text"), Some("text"), []) => {
                                Some(Mark::Escaped { message: at, part })
                            }
                            (Some("image_url"), Some("image_url"), [url])
                                if url.as_str() == Some("url") =>
                            {
                                Some(Mark::Media { message: at, part })
                            }
                            (Some("input_audio"), Some("input_audio"), [data])
                                if data.as_str() == Some("data") =>
                            {
                                Some(Mark::Media { message: at, part })
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(mark) = mark {
                    marks.push((start, mark));
                    marks.push((end, Mark::Synthetic("json_syntax")));
                }
            })?;
            record_segments(marks);
            Ok(Value::from_safe_string(text))
        },
    );
}

/// `string.Formatter().parse(template)` for a template holding `{sample}` once and other braces
/// doubled (what config validation admits): the literal text before and after the field.
///
/// # Errors
///
/// The template holds another field, `{sample}` other than once, an unclosed field or a
/// single `}`.
pub fn split_sample(template: &str) -> Result<(String, String), String> {
    let mut literal = [String::new(), String::new()];
    let mut side = 0;
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                literal[side].push('{');
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                literal[side].push('}');
            }
            '{' => {
                let mut field = String::new();
                let mut closed = false;
                for c in chars.by_ref() {
                    if c == '}' {
                        closed = true;
                        break;
                    }
                    field.push(c);
                }
                if !closed {
                    return Err("expected '}' before end of string".into());
                }
                if field != "sample" || side == 1 {
                    return Err(format!(
                        "template must contain {{sample}} exactly once, found {{{field}}}"
                    ));
                }
                side = 1;
            }
            '}' => return Err("Single '}' encountered in format string".into()),
            c => literal[side].push(c),
        }
    }
    if side == 0 {
        return Err("template must contain {sample}".into());
    }
    let [a, b] = literal;
    Ok((a, b))
}
