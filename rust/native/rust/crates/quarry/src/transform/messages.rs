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

//! Derived message values are the messages a transform,
//! `strip`, `replace`, `+` or `message(...)` gives, each at its own index of the value, with
//! tool links of the value's own (S-A-28) and its text from its origin (S-F-24).
//!
//! A message's content is a write-once cell. A local edit opens it when its reader needs that
//! message (PM-73, S-G-61). A message whose parts the operation leaves as they are keeps its
//! text and its origin.

use crate::foundation::failure_type::FailureType;
use std::borrow::Borrow;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::sync::Weak;

use once_cell::sync::OnceCell;

use super::ScanResults;
use super::Transform;
use super::origin::At;
use super::origin::Derived;
use super::origin::Kind;
use super::origin::Origin;
use super::origin::Run;
use super::origin::excerpt;
use super::origin::joined;
use crate::eval::value::TextBytes;
use crate::extension::python::Chars;
use crate::extension::python::length;
use crate::foundation::fault::Fault;
use crate::foundation::ir::NodeId;
use crate::foundation::once;
use crate::foundation::scheduling::{Level, Wait};
use crate::pattern::interrupt;
use crate::services::conversation::Call;
use crate::services::conversation::Chat;
use crate::services::conversation::Message;
use crate::services::conversation::Role;
use crate::services::conversation::WaitingCalls;
use crate::services::conversation::potential_result;
use crate::services::conversation::uncertain_response;
use crate::services::json::Json;
use crate::services::value::Key;
use crate::services::value::Made as MadeText;
use crate::services::value::Place;
use crate::services::value::Text;
use crate::services::value::Value;
use crate::tokens::split::CutCall;

/// One content part of a message as an operation reads it.
#[derive(Clone, Debug)]
pub enum Part {
    /// A text part's text.
    Text(TextBytes),
    /// A separator added to the rule text between source text parts.
    Joiner(TextBytes),
    /// Any other part, as sent.
    Other(Json),
}

impl Part {
    pub(crate) fn text(&self) -> Option<&TextBytes> {
        match self {
            Part::Text(text) | Part::Joiner(text) => Some(text),
            Part::Other(_) => None,
        }
    }
}

/// A message's content: its text, its text parts concatenated, with its place, and its parts
/// (`None` for content sent as one text).
#[derive(Clone, Debug)]
pub struct Content {
    /// The text.
    pub text: Text,
    /// The parts.
    pub parts: Option<Arc<[Part]>>,
}

/// How a message's content is made from the message it derives from.
#[derive(Debug)]
enum Recipe {
    /// Made when the message was.
    Ready,
    /// The source's content as it is.
    Copy(Value),
    /// The source's text parts transformed.
    Transform {
        from: Value,
        transform: Arc<Transform>,
        keep: bool,
        scan: Arc<ScanResults>,
    },
    /// The source with surrounding whitespace stripped from each text unit.
    Strip(Value),
    /// A fold's replacement. The evaluator opens it at the reached item.
    Replace(Value, NodeId),
    /// The source's content as one text: a user message read as a tool message.
    ToolResult(Value),
}

/// A message's source and the operations that changed it, for matching split context.
#[derive(PartialEq, Eq, Hash)]
pub enum ContextTransform {
    /// A registered text transform by identity and the keep-original flag.
    Transform(usize, bool),
    /// Leading and trailing whitespace removed.
    Strip,
    /// A user message read as a tool result.
    ToolResult,
}

/// Identify a copied message without reading its content. The same transform of the same
/// source is also a copy. A message built independently, or a cut piece, has its own identity.
#[must_use]
pub fn context_key(mut message: &Value) -> (Key, Vec<ContextTransform>) {
    let mut steps = Vec::new();
    while let Value::Built(built) = message {
        message = match &built.recipe {
            Recipe::Ready | Recipe::Replace(..) => break,
            Recipe::Copy(from) => from,
            Recipe::Transform {
                from,
                transform,
                keep,
                ..
            } => {
                steps.push(ContextTransform::Transform(
                    Arc::as_ptr(transform) as usize,
                    *keep,
                ));
                from
            }
            Recipe::Strip(from) => {
                steps.push(ContextTransform::Strip);
                from
            }
            Recipe::ToolResult(from) => {
                steps.push(ContextTransform::ToolResult);
                from
            }
        };
    }
    (Key(message.clone()), steps)
}

/// A content made.
#[derive(Debug)]
struct Made {
    content: Content,
}

#[derive(Debug)]
enum ContentCell {
    Ready(Made),
    /// Only a lazy read allocates a cell with a waiter queue. Cut pieces keep their content inline.
    Lazy(OnceCell<Box<once::Cell<Result<Made, Fault>>>>),
    Replacement(OnceCell<Box<once::Cell<ReplacedContent>>>),
}

#[derive(Debug)]
struct ReplacedContent {
    content: Content,
    bytes: u64,
}

impl ContentCell {
    fn lazy() -> Self {
        Self::Lazy(OnceCell::new())
    }
}

/// What answers one call of a derived value's message.
#[derive(Clone, Debug)]
enum Responder {
    /// A later message of the value.
    Later(Arc<Built>),
    /// The message that holds the call.
    Owner,
}

/// One call's link in a derived value (S-A-28): whether its `id` is readable, and its
/// response, none, or why the link is broken or unknown.
#[derive(Clone, Debug)]
struct CallLink {
    id: Result<(), Arc<str>>,
    response: Result<Option<Responder>, Arc<str>>,
}

#[derive(Debug, Default)]
struct MessageLinks {
    calls: Box<[CallLink]>,
    answered: Option<AnsweredLink>,
}

#[derive(Debug)]
struct AnsweredLink {
    call: usize,
    cut: Option<Arc<CutCall>>,
    response: Result<(), Arc<str>>,
}

/// A tool call of a derived value's message, read with the link the value gives it: its
/// `id` and `response` follow the value's links, its other fields the call as sent.
#[derive(Debug)]
pub struct DerivedCall {
    /// The call's index in the scanned conversation.
    pub call: usize,
    /// Why its `id` fails, when the value breaks its link.
    pub id: Result<(), Arc<str>>,
    /// Its response in the value, none, or why its link is broken or unknown.
    pub response: Result<Option<Arc<Built>>, Arc<str>>,
    /// The raw argument range the split retained.
    pub cut: Option<Arc<CutCall>>,
}

impl PartialEq for DerivedCall {
    fn eq(&self, other: &DerivedCall) -> bool {
        self.call == other.call
            && self.id == other.id
            && self.cut == other.cut
            && match (&self.response, &other.response) {
                (Ok(Some(a)), Ok(Some(b))) => Arc::ptr_eq(a, b),
                (Ok(None), Ok(None)) => true,
                (Err(a), Err(b)) => a == b,
                _ => false,
            }
    }
}

impl CutCall {
    pub(crate) fn text(&self, message: usize) -> Text {
        let source = Origin::At(At {
            place: Place::CallField(self.call, Arc::from("raw_arguments")),
            start: self.start,
        });
        let length = self.end - self.start;
        let runs = (length > 0).then_some(Run {
            out_start: 0,
            out_end: length,
            source: 0,
            source_start: 0,
            source_end: length,
            kind: Kind::Linear,
        });
        let derived = Arc::new(Derived::with_text(
            self.raw.clone(),
            vec![source],
            runs.into_iter().collect(),
        ));
        Text {
            text: self.raw.clone(),
            place: Place::Made(MadeText { derived, message }),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CutOrigin {
    Whole,
    View,
    Derived,
}

/// A message of a derived value.
#[derive(Debug)]
pub struct Built {
    /// Its `message_index`: its index in the value it belongs to.
    pub ordinal: usize,
    /// Its role.
    pub role: Result<Arc<str>, Arc<str>>,
    /// The core roles whose views hold it.
    pub views: Vec<Role>,
    /// Why every field other than `role` and `message_index` fails, when it does.
    pub unreadable: Option<Arc<str>>,
    /// Why no model or transform can read a media part of its content.
    pub media: Option<Arc<str>>,
    /// `refusal`.
    pub refusal: Result<Option<Text>, Arc<str>>,
    /// `tool_call_id`.
    pub tool_call_id: Result<Option<Text>, Arc<str>>,
    /// The id an unreadable message might have answered. Read only by the linker.
    pub(crate) unreadable_link_id: Option<Arc<str>>,
    /// Whether the source message carried `content: null` (or omitted `content`).
    pub null_content: bool,
    /// Text edits read the source projection as one joined text unit.
    joined_text_edits: bool,
    /// Its calls, in the scanned conversation.
    pub calls: Range<usize>,
    /// Its own tool links, when made by the eager linker.
    links: MessageLinks,
    /// The place of the conversation its text reads first, which gives its event.
    pub home: Option<Place>,
    /// Whether a rule built it (`message(...)`), or it copies one a rule built: such a
    /// message has no place of its own, so an input holding it is constructed (S-G-37).
    pub constructed: bool,
    /// Whether it is a split's piece of one message (S-E-45), whose range of that message's
    /// text sits next to the messages around it.
    cut: CutOrigin,
    /// The calls retained by a measure that cut their argument texts, in order.
    pub(crate) cut_calls: Option<Arc<[Arc<CutCall>]>>,
    content: ContentCell,
    recipe: Recipe,
    projection: Option<Weak<Projection>>,
}

impl Built {
    /// Its content, made on the first read.
    ///
    /// # Errors
    ///
    /// The fault of reading its source, or of the operation that makes it.
    pub fn content(&self, chat: Option<&Chat>) -> Result<&Content, Fault> {
        let cell = match &self.content {
            ContentCell::Ready(made) => return Ok(&made.content),
            ContentCell::Lazy(cell) => cell.get_or_init(Box::default),
            ContentCell::Replacement(cell) => {
                return cell
                    .get()
                    .and_then(|cell| cell.get())
                    .map(|made| &made.content)
                    .ok_or_else(|| Fault::suspended(Wait::held(Level::Local)));
            }
        };
        let made = match cell.get() {
            Some(made) => made,
            None => interrupt::wait_for_binding(cell, || match self.make(chat) {
                Err(fault)
                    if fault.is_stop() || fault.is_pending() || fault.application.is_some() =>
                {
                    Err(fault)
                }
                made => Ok(made),
            })?,
        };
        made.as_ref()
            .map(|made| &made.content)
            .map_err(Clone::clone)
    }

    /// Whether its content is made.
    #[must_use]
    pub fn is_made(&self) -> bool {
        match &self.content {
            ContentCell::Ready(_) => true,
            ContentCell::Lazy(cell) => cell.get().is_some_and(|cell| cell.get().is_some()),
            ContentCell::Replacement(cell) => cell.get().is_some_and(|cell| cell.get().is_some()),
        }
    }

    /// The source of a part edit, and the replacement evaluator when this edit has one.
    pub(crate) fn edit_source(&self) -> Option<(&Value, Option<(NodeId, usize)>)> {
        match &self.recipe {
            Recipe::Ready => None,
            Recipe::Copy(from)
            | Recipe::Strip(from)
            | Recipe::ToolResult(from)
            | Recipe::Transform { from, .. } => Some((from, None)),
            Recipe::Replace(from, id) => Some((
                from,
                self.projection
                    .as_ref()
                    .map(|projection| (*id, projection.as_ptr().addr())),
            )),
        }
    }

    pub(crate) fn fill_replacement(
        &self,
        share: bool,
        read: impl FnOnce() -> Result<(Content, u64), Fault>,
    ) -> Result<u64, Fault> {
        let ContentCell::Replacement(cell) = &self.content else {
            unreachable!("only a deferred replacement can be filled by the evaluator");
        };
        let cell = cell.get_or_init(Box::default);
        let make = || read().map(|(content, bytes)| ReplacedContent { content, bytes });
        if !share {
            let replacement = make()?;
            return Ok(interrupt::wait_for_binding(cell, || Ok(replacement))?.bytes);
        }
        Ok(interrupt::wait_for_binding(cell, make)?.bytes)
    }

    pub(crate) fn replacement_content(
        &self,
        chat: Option<&Chat>,
        from: &Value,
        matches: Matches<'_>,
        replacement: &str,
        budget: &mut dyn FnMut(usize) -> Result<(), Fault>,
    ) -> Result<Content, Fault> {
        let content = content_of(chat, from)?;
        let made = apply(
            &content,
            self.ordinal,
            self.joined_text_edits,
            false,
            |text| {
                let ranges = matches(text.as_arc())?;
                Ok(replaced(text, &ranges, replacement, budget)?
                    .map(|(text, runs)| Edits::Single(text, runs)))
            },
        )?;
        Ok(made.unwrap_or_else(|| placed(content, self.ordinal)))
    }

    /// Whether this message is a projection made by a cut.
    #[must_use]
    pub fn is_cut(&self) -> bool {
        self.cut != CutOrigin::Whole
    }

    /// Whether an empty content range still has its own place in assembled messages.
    pub(crate) fn cut_from_derived(&self) -> bool {
        self.cut == CutOrigin::Derived
    }

    /// Its calls, each with the link its value gives it (S-A-28).
    pub fn call_values<'a>(
        self: &'a Arc<Built>,
        chat: Option<&'a Chat>,
    ) -> impl Iterator<Item = Value> + 'a {
        self.held_calls()
            .enumerate()
            .filter_map(move |(index, (call, cut))| self.linked_call(chat, index, call, cut))
    }

    /// The call at a rendered message's tool-call index, with its link (S-A-28).
    pub(crate) fn call_value(
        self: &Arc<Built>,
        chat: Option<&Chat>,
        index: usize,
    ) -> Option<Value> {
        let (call, cut) = self.held_calls().nth(index)?;
        self.linked_call(chat, index, call, cut)
    }

    fn linked_call(
        self: &Arc<Built>,
        chat: Option<&Chat>,
        index: usize,
        call: usize,
        cut: Option<&Arc<CutCall>>,
    ) -> Option<Value> {
        self.with_links(chat, |links| {
            let Some(link) = links.calls.get(index) else {
                return if let Some(cut) = cut {
                    Some(Value::DerivedCall(Arc::new(DerivedCall {
                        call,
                        id: Ok(()),
                        response: Ok(None),
                        cut: Some(Arc::clone(cut)),
                    })))
                } else {
                    self.is_cut().then_some(Value::Call(call))
                };
            };
            Some(Value::DerivedCall(Arc::new(DerivedCall {
                call,
                id: link.id.clone(),
                cut: cut.cloned(),
                response: link.response.clone().map(|responder| {
                    responder.map(|responder| match responder {
                        Responder::Later(message) => message,
                        Responder::Owner => Arc::clone(self),
                    })
                }),
            })))
        })
    }

    fn held_calls(&self) -> impl Iterator<Item = (usize, Option<&Arc<CutCall>>)> {
        self.calls.clone().map(|call| (call, None)).chain(
            self.cut_calls
                .iter()
                .flat_map(|calls| calls.iter())
                .map(|cut| (cut.call, Some(cut))),
        )
    }

    /// For a tool message linked to a call of its value, that call with its link.
    #[must_use]
    pub fn answered_call(self: &Arc<Built>, chat: Option<&Chat>) -> Option<Value> {
        self.with_links(chat, |links| {
            let answered = links.answered.as_ref()?;
            Some(Value::DerivedCall(Arc::new(DerivedCall {
                call: answered.call,
                id: Ok(()),
                response: answered.response.clone().map(|()| Some(Arc::clone(self))),
                cut: answered.cut.clone(),
            })))
        })
    }

    fn with_links<T>(&self, chat: Option<&Chat>, read: impl FnOnce(&MessageLinks) -> T) -> T {
        match &self.projection {
            None => read(&self.links),
            Some(projection) => {
                // ScanState retains every projection while the binding can read its messages.
                let projection = projection
                    .upgrade()
                    .expect("a live scan owns its projection");
                read(&projection.links(chat)[self.ordinal])
            }
        }
    }

    fn make(&self, chat: Option<&Chat>) -> Result<Made, Fault> {
        let ready = |content| Made { content };
        match &self.recipe {
            Recipe::Ready | Recipe::Replace(..) => unreachable!("this message has its own cell"),
            Recipe::Copy(from) => Ok(ready(placed(content_of(chat, from)?, self.ordinal))),
            Recipe::ToolResult(from) => {
                let content = content_of(chat, from)?;
                Ok(ready(placed(
                    Content {
                        text: content.text,
                        parts: None,
                    },
                    self.ordinal,
                )))
            }
            Recipe::Transform {
                from,
                transform,
                keep,
                scan,
            } => {
                let content = content_of(chat, from)?;
                let watch = interrupt::binding_watch();
                let inserts = transform.inserts_text() && !self.null_content;
                let made = apply(&content, self.ordinal, false, inserts, |text| {
                    if let Some(stop) = watch
                        .as_deref()
                        .and_then(crate::services::stop::StopView::stopped)
                    {
                        return Err(stop);
                    }
                    match &*transform.apply_text(text, *keep, scan)? {
                        super::Applied::Unchanged => Ok(None),
                        super::Applied::Changed { text, runs } => {
                            Ok(Some(Edits::Single(text.clone(), runs.to_vec())))
                        }
                        super::Applied::Chain(edits) => Ok(Some(Edits::Chain(Arc::clone(edits)))),
                    }
                })?;
                Ok(Made {
                    content: made.unwrap_or_else(|| placed(content, self.ordinal)),
                })
            }
            Recipe::Strip(from) => {
                let content = content_of(chat, from)?;
                let made = apply(
                    &content,
                    self.ordinal,
                    self.joined_text_edits,
                    false,
                    |text| Ok(stripped(text).map(|(text, runs)| Edits::Single(text, runs))),
                )?;
                Ok(Made {
                    content: made.unwrap_or_else(|| placed(content, self.ordinal)),
                })
            }
        }
    }
}

/// The content of a message value.
///
/// # Errors
///
/// `invalid_input` for an unreadable message.
pub fn content_of(chat: Option<&Chat>, value: &Value) -> Result<Content, Fault> {
    match value {
        Value::Message(index) => {
            let chat =
                chat.ok_or_else(|| Fault::invalid_input("the conversation is unreadable"))?;
            let message = &chat.messages[*index];
            if let Some(reason) = &message.unreadable {
                return Err(Fault::invalid_input(&**reason));
            }
            let text = message
                .content
                .as_ref()
                .map_err(|reason| Fault::invalid_input(&**reason))?;
            Ok(Content {
                text: text.clone(),
                parts: message
                    .parts
                    .as_ref()
                    .map(|parts| source_parts(message, parts)),
            })
        }
        Value::Built(built) => {
            if let Some(reason) = &built.unreadable {
                return Err(Fault::invalid_input(&**reason));
            }
            built.content(chat).cloned()
        }
        Value::Unreadable(reason) => Err(Fault::invalid_input(&**reason)),
        _ => Err(Fault::unsupported(
            "A messages transform of a value that is not messages",
            "apply it to the conversation or to a messages value",
        )),
    }
}

fn source_parts(message: &Message, parts: &[Json]) -> Arc<[Part]> {
    let mut projected = Vec::with_capacity(parts.len());
    let mut seen_text = false;
    for part in parts {
        if part.get("type").and_then(Json::as_str) == Some("text") {
            let text = match part.get("text") {
                Some(Json::String(text)) => text.text.clone(),
                _ => "".into(),
            };
            if !text.is_empty() {
                if message.space_text_parts && seen_text {
                    projected.push(Part::Joiner(" ".into()));
                }
                seen_text = true;
            }
            projected.push(Part::Text(text));
        } else {
            projected.push(Part::Other(part.clone()));
        }
    }
    projected.into()
}

/// `content` with a made text placed at message `ordinal` of its value.
fn placed(content: Content, ordinal: usize) -> Content {
    match &content.text.place {
        Place::Made(made) if made.message != ordinal => Content {
            text: Text {
                text: content.text.text.clone(),
                place: Place::Made(MadeText {
                    derived: Arc::clone(&made.derived),
                    message: ordinal,
                }),
            },
            parts: content.parts,
        },
        _ => content,
    }
}

/// Where a text came from, as an origin: a text of the conversation at its place, a made
/// text, or for text a rule wrote a made text that reads no source.
#[must_use]
pub fn origin_of(text: &Text) -> Origin {
    match &text.place {
        Place::Made(made) => Origin::Derived(Arc::clone(&made.derived)),
        Place::Built | Place::Slice(None) | Place::Tool(_) | Place::Call(_) => {
            Origin::Derived(Arc::new(Derived::with_text(
                text.text.clone(),
                Vec::new(),
                Vec::new(),
            )))
        }
        place => Origin::At(At {
            place: place.clone(),
            start: 0,
        }),
    }
}

enum Edits {
    Single(TextBytes, Vec<Run>),
    Chain(Arc<[super::operations::Edit]>),
}

impl Edits {
    fn derive(self, source: Origin) -> Arc<Derived> {
        match self {
            Self::Single(text, runs) => Arc::new(Derived::with_text(text, vec![source], runs)),
            Self::Chain(edits) => {
                let mut origin = source;
                for (text, runs) in edits.iter() {
                    origin = Origin::Derived(Arc::new(Derived::with_text(
                        text.clone(),
                        vec![origin],
                        runs.clone(),
                    )));
                }
                let Origin::Derived(derived) = origin else {
                    unreachable!("a changed transform holds at least one edit");
                };
                derived
            }
        }
    }
}

/// The content `operation` makes of `content` at message `ordinal`: each unit's new text and
/// its runs onto the unit, or `None` for a unit left as it is; `None` when no unit changes
/// (Python's `with_texts` and `texted`).
fn apply(
    content: &Content,
    ordinal: usize,
    joined_text: bool,
    insert: bool,
    mut operation: impl FnMut(&TextBytes) -> Result<Option<Edits>, Fault>,
) -> Result<Option<Content>, Fault> {
    let Some(parts) = content.parts.as_ref().filter(|_| !joined_text) else {
        let source = &content.text.text;
        if source.is_empty() && !insert {
            return Ok(None);
        }
        let Some(edits) = operation(source)? else {
            return Ok(None);
        };
        let derived = edits.derive(origin_of(&content.text));
        // An edit of joined text sends one text part alongside any untouched media.
        let parts = content.parts.as_ref().and_then(|parts| {
            let mut media = parts
                .iter()
                .filter(|part| matches!(part, Part::Other(_)))
                .peekable();
            media.peek()?;
            Some(
                std::iter::once(Part::Text(derived.text.clone()))
                    .chain(media.cloned())
                    .collect(),
            )
        });
        return Ok(Some(Content {
            text: made_text(derived, ordinal),
            parts,
        }));
    };
    let mut origin = None;
    let mut results = Vec::new();
    let mut start = 0;
    for (index, part) in parts.iter().enumerate() {
        let Some(source) = part.text() else {
            continue;
        };
        if source.is_empty() && !insert {
            continue;
        }
        let end = start + length(source);
        if let Some(edits) = operation(source)? {
            let origin = origin.get_or_insert_with(|| origin_of(&content.text));
            let source = excerpt(origin, source.as_arc(), start, end);
            results.push((index, edits.derive(source)));
        }
        start = end;
    }
    Ok(origin.map(|origin| texted(parts, &origin, results, ordinal)))
}

fn made_text(derived: Arc<Derived>, ordinal: usize) -> Text {
    Text {
        text: derived.text.clone(),
        place: Place::Made(MadeText {
            derived,
            message: ordinal,
        }),
    }
}

fn texted(
    parts: &[Part],
    origin: &Origin,
    results: Vec<(usize, Arc<Derived>)>,
    ordinal: usize,
) -> Content {
    let mut kept = Vec::with_capacity(parts.len());
    let mut pieces: Vec<(Arc<str>, Option<Origin>)> = Vec::new();
    let mut results = results.into_iter().peekable();
    let mut start = 0;
    for (index, part) in parts.iter().enumerate() {
        let Some(text) = part.text() else {
            kept.push(part.clone());
            continue;
        };
        let end = start + length(text);
        if let Some((_, result)) = results.next_if(|(at, _)| *at == index) {
            let changed = result.text.clone();
            let replacement =
                if matches!(part, Part::Joiner(_)) && (changed.is_empty() || &changed == text) {
                    Part::Joiner(changed)
                } else {
                    Part::Text(changed)
                };
            kept.push(replacement);
            pieces.push((
                Arc::clone(result.text.as_arc()),
                Some(Origin::Derived(result)),
            ));
        } else {
            pieces.push((
                Arc::clone(text.as_arc()),
                Some(excerpt(origin, text.as_arc(), start, end)),
            ));
            kept.push(part.clone());
        }
        start = end;
    }
    Content {
        text: made_text(Arc::new(joined(&pieces)), ordinal),
        parts: Some(kept.into()),
    }
}

/// Unicode trim of one unit, mapped to it, or `None` when it has nothing to trim.
fn stripped(text: &str) -> Rebuilt {
    let chars = Chars::new(text);
    let size = chars.len();
    let start = text.chars().take_while(|c| c.is_whitespace()).count();
    let end = if start < size {
        size - text.chars().rev().take_while(|c| c.is_whitespace()).count()
    } else {
        start
    };
    if (start, end) == (0, size) {
        return None;
    }
    let runs = if end > start {
        vec![Run {
            out_start: 0,
            out_end: end - start,
            source: 0,
            source_start: start,
            source_end: end,
            kind: Kind::Linear,
        }]
    } else {
        Vec::new()
    };
    Some((chars.slice(start, end).into(), runs))
}

/// A unit's new text and its runs onto the unit, or `None` for a unit left as it is.
type Rebuilt = Option<(TextBytes, Vec<Run>)>;

/// A text's match ranges, in code points.
pub(crate) type Matches<'a> = &'a mut dyn FnMut(&Arc<str>) -> Result<Vec<(usize, usize)>, Fault>;

/// The text `replace` makes of one unit (Python's `_replaced`): each of `stretches` (code
/// points, in order, each stretch of overlapping matches merged into one) replaced by one
/// copy of `replacement`, mapped as a whole to the range it replaced, every kept character
/// linearly; `None` when nothing matches. `budget` counts the UTF-8 bytes written.
fn replaced(
    text: &str,
    stretches: &[(usize, usize)],
    replacement: &str,
    budget: &mut dyn FnMut(usize) -> Result<(), Fault>,
) -> Result<Rebuilt, Fault> {
    if stretches.is_empty() {
        return Ok(None);
    }
    let chars = Chars::new(text);
    let replacement_length = length(replacement);
    let size = chars.len();
    let mut out = String::new();
    let mut runs = Vec::new();
    let mut written = 0;
    let mut kept = 0;
    let ends = stretches
        .iter()
        .copied()
        .map(Some)
        .chain(std::iter::once(None));
    for stretch in ends {
        let (start, end) = stretch.unwrap_or((size, size));
        if start > kept {
            let piece = chars.slice(kept, start);
            budget(piece.len())?;
            out.push_str(piece);
            runs.push(Run {
                out_start: written,
                out_end: written + start - kept,
                source: 0,
                source_start: kept,
                source_end: start,
                kind: Kind::Linear,
            });
            written += start - kept;
        }
        if stretch.is_some() && replacement_length > 0 {
            budget(replacement.len())?;
            out.push_str(replacement);
            runs.push(Run {
                out_start: written,
                out_end: written + replacement_length,
                source: 0,
                source_start: start,
                source_end: end,
                kind: Kind::Whole,
            });
            written += replacement_length;
        }
        kept = end;
    }
    Ok(Some((out.into(), runs)))
}

/// What a derived value is made by.
#[derive(Clone, Copy)]
pub enum Operation {
    /// The items as they are, renumbered: `+` and the messages a list gives.
    Copy,
    /// A message transform (`quarry_tool_results`).
    ToolResults,
}

/// The built-in and configured message edits that preserve role, ordinal and tool links.
pub(crate) enum MessageEdit {
    Part,
    Strip,
    Replace,
}

impl MessageEdit {
    pub(crate) fn builtin(form: &str) -> Option<Self> {
        match form {
            "compiler_form:messages.strip" => Some(Self::Strip),
            "compiler_form:messages.replace" => Some(Self::Replace),
            _ => None,
        }
    }
}

/// Edits that preserve the ordinal, role and tool-call metadata of each message. Collection
/// operations such as linking tool results and enforcing a replacement budget stay eager.
#[derive(Clone, Debug)]
pub(crate) enum LocalEdit {
    Part(Arc<Transform>, bool, Arc<ScanResults>),
    Strip,
    Replace(NodeId),
}

impl LocalEdit {
    fn recipe(&self, from: Value, message: &Built) -> Recipe {
        if message.unreadable.is_some() {
            return Recipe::Copy(from);
        }
        match self {
            Self::Part(transform, keep, scan) if transform.reads_text() => Recipe::Transform {
                from,
                transform: Arc::clone(transform),
                keep: *keep,
                scan: Arc::clone(scan),
            },
            Self::Part(..) => Recipe::Copy(from),
            Self::Strip => Recipe::Strip(from),
            Self::Replace(id) => Recipe::Replace(from, *id),
        }
    }

    pub(crate) fn key(&self) -> EditKey {
        match self {
            Self::Part(transform, ..) => EditKey::Part(Arc::as_ptr(transform).addr()),
            Self::Strip => EditKey::Strip,
            Self::Replace(id) => EditKey::Replace(*id),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum EditKey {
    Part(usize),
    Strip,
    Replace(NodeId),
}

/// A flat source of message projections. A projection of a projection retains the original
/// shape and does not require any intermediate list to be built.
#[derive(Debug)]
pub(crate) enum ProjectionInput {
    Single(Value),
    Flat(Arc<[Value]>),
    Edited(Arc<Projection>),
}

#[derive(PartialEq, Eq, Hash)]
pub(crate) enum ProjectionSource {
    Message(usize),
    Built(usize),
    List(usize),
    Members(Key),
    Edited(usize),
}

impl ProjectionInput {
    pub(crate) fn new(value: Value, limit: Option<u64>) -> Result<Self, Fault> {
        let check_count = |count: usize| {
            let first_over = limit
                .and_then(|limit| usize::try_from(limit).ok())
                .map_or(count, |limit| count.min(limit.saturating_add(1)));
            check_message_count(limit, first_over)
        };
        match value {
            Value::Projected(input) => {
                check_count(input.len())?;
                Ok(Self::Edited(input))
            }
            value @ (Value::Message(_) | Value::Built(_)) => {
                check_count(1)?;
                Ok(Self::Single(value))
            }
            Value::List(items)
                if items
                    .iter()
                    .all(|item| matches!(item, Value::Message(_) | Value::Built(_))) =>
            {
                check_count(items.len())?;
                Ok(Self::Flat(items))
            }
            value => Ok(Self::Flat(bounded_items_of(&value, limit)?.into())),
        }
    }

    pub(crate) fn key(&self, compare_members: bool) -> ProjectionSource {
        match self {
            Self::Single(Value::Message(index)) => ProjectionSource::Message(*index),
            Self::Single(Value::Built(built)) => ProjectionSource::Built(Arc::as_ptr(built).addr()),
            Self::Single(_) => unreachable!("a single projected source is a message"),
            Self::Flat(items) if compare_members => {
                ProjectionSource::Members(Key(Value::List(Arc::clone(items))))
            }
            Self::Flat(items) => ProjectionSource::List(items.as_ptr().addr()),
            Self::Edited(input) => ProjectionSource::Edited(Arc::as_ptr(input).addr()),
        }
    }
}

/// One cardinality-preserving edit of a list of messages. An index or a slice selects the
/// source shape before allocating its messages. The collection's tool links are resolved
/// on first use and refer to the same messages as every earlier selection.
#[derive(Debug)]
pub struct Projection {
    input: ProjectionInput,
    edit: LocalEdit,
    selected: Mutex<HashMap<usize, Arc<Built>>>,
    messages: OnceCell<Arc<[Value]>>,
    links: OnceCell<Vec<MessageLinks>>,
    calls: OnceCell<Arc<[Value]>>,
}

impl Projection {
    pub(crate) fn new(input: ProjectionInput, edit: LocalEdit) -> Self {
        Self {
            input,
            edit,
            selected: Mutex::default(),
            messages: OnceCell::new(),
            links: OnceCell::new(),
            calls: OnceCell::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        match &self.input {
            ProjectionInput::Single(_) => 1,
            ProjectionInput::Flat(items) => items.len(),
            ProjectionInput::Edited(input) => input.len(),
        }
    }

    pub(crate) fn visible_as(&self, chat: Option<&Chat>, ordinal: usize, role: Role) -> bool {
        match &self.input {
            ProjectionInput::Edited(input) => input.visible_as(chat, ordinal, role),
            ProjectionInput::Single(item) => visible_as(chat, item, role),
            ProjectionInput::Flat(items) => visible_as(chat, &items[ordinal], role),
        }
    }

    /// A source message whose role and index are exactly those of its edited ordinal.
    /// An index on a renumbered list still needs the edited message.
    pub(crate) fn metadata_source(&self, ordinal: usize) -> Option<&Value> {
        let item = match &self.input {
            ProjectionInput::Edited(input) => return input.metadata_source(ordinal),
            ProjectionInput::Single(item) => item,
            ProjectionInput::Flat(items) => &items[ordinal],
        };
        match item {
            Value::Message(index) if *index == ordinal => Some(item),
            Value::Built(built) if built.ordinal == ordinal => Some(item),
            _ => None,
        }
    }

    pub(crate) fn select(self: &Arc<Self>, chat: Option<&Chat>, ordinal: usize) -> Value {
        if let Some(messages) = self.messages.get() {
            return messages[ordinal].clone();
        }
        let mut selected = self.selected.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(messages) = self.messages.get() {
            return messages[ordinal].clone();
        }
        Value::Built(Arc::clone(
            selected
                .entry(ordinal)
                .or_insert_with(|| self.make_message(chat, ordinal)),
        ))
    }

    pub(crate) fn materialize(self: &Arc<Self>, chat: Option<&Chat>) -> &Arc<[Value]> {
        if let Some(messages) = self.messages.get() {
            return messages;
        }
        let mut selected = self.selected.lock().unwrap_or_else(PoisonError::into_inner);
        let messages = self.messages.get_or_init(|| {
            (0..self.len())
                .map(|ordinal| {
                    Value::Built(
                        selected
                            .get(&ordinal)
                            .map_or_else(|| self.make_message(chat, ordinal), Arc::clone),
                    )
                })
                .collect()
        });
        *selected = HashMap::new();
        messages
    }

    pub(crate) fn calls(self: &Arc<Self>, chat: Option<&Chat>) -> &Arc<[Value]> {
        self.calls.get_or_init(|| {
            crate::services::conversation::calls_of_messages(chat, self.materialize(chat))
        })
    }

    fn links(self: &Arc<Self>, chat: Option<&Chat>) -> &[MessageLinks] {
        self.links.get_or_init(|| {
            let messages = self.materialize(chat);
            let built: Vec<_> = messages
                .iter()
                .map(|item| match item {
                    Value::Built(built) => built.as_ref(),
                    _ => unreachable!("a message projection holds built messages"),
                })
                .collect();
            let mut states =
                chat.map_or_else(LinkStates::default, |chat| link_states(chat, &built));
            built
                .iter()
                .enumerate()
                .map(|(ordinal, message)| {
                    states.message(ordinal, message, |response| match &messages[response] {
                        Value::Built(built) => Arc::clone(built),
                        _ => unreachable!("a message projection holds built messages"),
                    })
                })
                .collect()
        })
    }

    fn make_message(self: &Arc<Self>, chat: Option<&Chat>, ordinal: usize) -> Arc<Built> {
        let item = match &self.input {
            ProjectionInput::Single(item) => item.clone(),
            ProjectionInput::Flat(items) => items[ordinal].clone(),
            ProjectionInput::Edited(input) => input.select(chat, ordinal),
        };
        let mut built = self.edit_message(chat, item, ordinal);
        built.projection = Some(Arc::downgrade(self));
        Arc::new(built)
    }

    fn edit_message(&self, chat: Option<&Chat>, item: Value, ordinal: usize) -> Built {
        let mut built =
            copied(chat, &item, ordinal).expect("a validated projection of the scan's messages");
        if built.is_cut() {
            built.cut = CutOrigin::Derived;
        }
        #[cfg(feature = "fakes")]
        if matches!(self.edit, LocalEdit::Replace(_)) {
            crate::services::work::record(crate::services::work::Work::DerivedMessage, 1);
        }
        built.recipe = self.edit.recipe(item, &built);
        if matches!(built.recipe, Recipe::Replace(..)) {
            built.content = ContentCell::Replacement(OnceCell::new());
        }
        built
    }
}

pub(crate) fn visible_as(chat: Option<&Chat>, item: &Value, role: Role) -> bool {
    match item {
        Value::Message(index) => {
            chat.is_some_and(|chat| chat.messages[*index].views.contains(&role))
        }
        Value::Built(built) => built.views.contains(&role),
        _ => false,
    }
}

/// The items of a messages value: a list's messages, one message alone.
///
/// # Errors
///
/// `invalid_input` for an unreadable item.
pub fn items_of(value: &Value) -> Result<Vec<Value>, Fault> {
    bounded_items_of(value, None)
}

/// Flatten a rule-built messages value, stopping at the first item past its bound.
pub(crate) fn bounded_items_of(value: &Value, limit: Option<u64>) -> Result<Vec<Value>, Fault> {
    let mut items = Vec::new();
    append_items(value, limit, &mut items)?;
    Ok(items)
}

fn append_items(value: &Value, limit: Option<u64>, out: &mut Vec<Value>) -> Result<(), Fault> {
    match value {
        Value::List(items) => {
            let capacity = limit
                .and_then(|limit| usize::try_from(limit).ok())
                .map_or(items.len(), |limit| {
                    items.len().min(limit.saturating_sub(out.len()))
                });
            out.reserve(capacity);
            for item in items.iter() {
                append_items(item, limit, out)?;
            }
            Ok(())
        }
        Value::Message(_) | Value::Built(_) => {
            check_message_count(limit, out.len().saturating_add(1))?;
            out.push(value.clone());
            Ok(())
        }
        Value::Null | Value::Missing => Ok(()),
        Value::Unreadable(reason) => Err(Fault::invalid_input(&**reason)),
        Value::Refused(refusal) => Err(Fault::refused(refusal)),
        _ => Err(Fault::unsupported(
            "A messages transform of a value that is not messages",
            "apply it to the conversation or to a messages value",
        )),
    }
}

/// Check a rule-built message count against the scan's effective input bound.
pub(crate) fn check_message_count(limit: Option<u64>, count: usize) -> Result<(), Fault> {
    if let Some(limit) = limit
        && count as u64 > limit
    {
        return Err(Fault::error(
            FailureType::SizeLimit,
            format!("rule-built messages: at least {count}, exceeding max_message_items={limit}"),
        )
        .with_reason(crate::foundation::fault::FaultReason::MaxMessages));
    }
    Ok(())
}

/// The derived value `operation` makes of `items`, messages in order: one message per item,
/// each at its index, linked by the value's own tool links. `chat` is the scanned
/// conversation, which only an item of it needs.
///
/// # Errors
///
/// A fault from reading an item or an interrupted binding.
pub fn derive(
    chat: Option<&Chat>,
    items: &[Value],
    operation: Operation,
) -> Result<Vec<Arc<Built>>, Fault> {
    let watch = interrupt::binding_watch();
    let mut built = Vec::with_capacity(items.len());
    for (ordinal, item) in items.iter().enumerate() {
        if let Some(stop) = watch
            .as_deref()
            .and_then(crate::services::stop::StopView::stopped)
        {
            return Err(stop);
        }
        let mut message = copied(chat, item, ordinal)?;
        if message.is_cut() {
            message.cut = CutOrigin::Derived;
        }
        match operation {
            Operation::Copy => message.recipe = Recipe::Copy(item.clone()),
            Operation::ToolResults => {
                let carries = matches!(&message.role, Ok(role) if &**role == "user")
                    && matches!(&message.tool_call_id, Ok(Some(id)) if !id.text.is_empty())
                    && message.unreadable.is_none()
                    && chat.is_some_and(|chat| {
                        message
                            .calls
                            .clone()
                            .all(|call| chat.calls[call].unreadable.is_none())
                    });
                if carries {
                    // The role is read now; the content when a rule reads it.
                    message.role = Ok(Arc::from("tool"));
                    message.views = vec![Role::Tool];
                    message.media = None;
                    message.refusal = Ok(None);
                    message.null_content = false;
                    message.calls = 0..0;
                    message.cut_calls = None;
                    message.recipe = Recipe::ToolResult(item.clone());
                } else {
                    message.recipe = Recipe::Copy(item.clone());
                }
            }
        }
        built.push(message);
    }
    Ok(link(chat, built))
}

/// A one-message value of `role` holding `text` (`message(role, content)`).
#[must_use]
pub fn message(role: &str, text: Text) -> Built {
    let home = match &text.place {
        place @ (Place::Message(_)
        | Place::Call(_)
        | Place::CallField(..)
        | Place::Item(..)
        | Place::ItemField(..)) => Some(place.clone()),
        _ => None,
    };
    Built {
        ordinal: 0,
        role: Ok(Arc::from(role)),
        views: Role::named(role).into_iter().collect(),
        unreadable: None,
        media: None,
        refusal: Ok(None),
        tool_call_id: Ok(None),
        unreadable_link_id: None,
        null_content: false,
        joined_text_edits: false,
        calls: 0..0,
        links: MessageLinks::default(),
        home,
        constructed: true,
        cut: CutOrigin::Whole,
        cut_calls: None,
        content: ContentCell::Ready(Made {
            content: placed(Content { text, parts: None }, 0),
        }),
        recipe: Recipe::Ready,
        projection: None,
    }
}

/// The piece of `item` a split cuts (S-E-45): the item's role, links and `message_index`,
/// its content the code points `start..end` of the item's text, placed in that text.
///
/// # Errors
///
/// The fault of reading the item's content.
pub fn piece(
    chat: Option<&Chat>,
    item: &Value,
    range: Range<usize>,
    text: Arc<str>,
    tail: bool,
    cut_calls: Option<Arc<[Arc<CutCall>]>>,
) -> Result<Built, Fault> {
    let ordinal = match item {
        Value::Message(index) => chat.map_or(0, |chat| chat.messages[*index].index),
        Value::Built(built) => built.ordinal,
        _ => unreachable!("a split holds messages only"),
    };
    let mut message = copied(chat, item, ordinal)?;
    message.cut = if matches!(item, Value::Built(built) if built.cut != CutOrigin::View) {
        CutOrigin::Derived
    } else {
        CutOrigin::View
    };
    message.null_content = false;
    if !tail {
        message.refusal = Ok(None);
        message.cut_calls = None;
    }
    if !tail || cut_calls.is_some() {
        message.calls = 0..0;
    } else if let Value::Built(built) = item
        && built.held_calls().next().is_some()
    {
        built.with_links(chat, |links| message.links.calls.clone_from(&links.calls));
    }
    if cut_calls.is_some() {
        message.cut_calls = cut_calls;
    }
    let whole = content_of(chat, item)?.text;
    let Range { start, end } = range;
    let runs = if end > start {
        vec![Run {
            out_start: 0,
            out_end: end - start,
            source: 0,
            source_start: start,
            source_end: end,
            kind: Kind::Linear,
        }]
    } else {
        Vec::new()
    };
    let derived = Arc::new(Derived::new(text, vec![origin_of(&whole)], runs));
    message.content = ContentCell::Ready(Made {
        content: Content {
            text: Text {
                text: derived.text.clone(),
                place: Place::Made(MadeText {
                    derived,
                    message: ordinal,
                }),
            },
            parts: None,
        },
    });
    Ok(message)
}

/// Item `index` of `section` read as one message of the section's `role` (S-F-25).
/// A single field is plain text. Multiple fields are text parts in declared order, each range
/// placed in its field. An item without fields yields no message.
#[must_use]
pub fn item_message(
    role: &str,
    section: &Arc<str>,
    index: usize,
    fields: &[(Arc<str>, Text)],
) -> Option<Built> {
    let (_, first) = fields.first()?;
    let text = if let [(field, only)] = fields {
        Text {
            text: only.text.clone(),
            place: Place::ItemField(Arc::clone(section), index, Arc::clone(field)),
        }
    } else {
        let pieces: Vec<(Arc<str>, Option<Origin>)> = fields
            .iter()
            .map(|(name, field)| {
                let place = Place::ItemField(Arc::clone(section), index, Arc::clone(name));
                (
                    Arc::clone(field.text.as_arc()),
                    Some(Origin::At(At { place, start: 0 })),
                )
            })
            .collect();
        let derived = Arc::new(joined(&pieces));
        Text {
            text: derived.text.clone(),
            place: Place::Made(MadeText {
                derived,
                message: 0,
            }),
        }
    };
    let parts = (fields.len() > 1).then(|| {
        fields
            .iter()
            .map(|(_, field)| Part::Text(field.text.clone()))
            .collect()
    });
    let mut built = message(role, text.clone());
    // An input item is a place of the scan, whatever reads it.
    built.constructed = false;
    built.home = Some(first.place.clone());
    built.content = ContentCell::Ready(Made {
        content: Content { text, parts },
    });
    Some(built)
}

/// `item` at `ordinal` of a value being made, its content still to be set.
fn copied(chat: Option<&Chat>, item: &Value, ordinal: usize) -> Result<Built, Fault> {
    let blank = |home, role| Built {
        ordinal,
        role,
        views: Vec::new(),
        unreadable: None,
        media: None,
        refusal: Ok(None),
        tool_call_id: Ok(None),
        unreadable_link_id: None,
        null_content: false,
        joined_text_edits: false,
        calls: 0..0,
        links: MessageLinks::default(),
        home,
        constructed: false,
        cut: CutOrigin::Whole,
        cut_calls: None,
        content: ContentCell::lazy(),
        recipe: Recipe::Ready,
        projection: None,
    };
    Ok(match item {
        Value::Message(index) => {
            let chat =
                chat.ok_or_else(|| Fault::invalid_input("the conversation is unreadable"))?;
            let message = &chat.messages[*index];
            Built {
                views: message.views.clone(),
                unreadable: message.unreadable.clone(),
                media: message.media.clone(),
                refusal: message.refusal.clone(),
                tool_call_id: message.tool_call_id.clone(),
                unreadable_link_id: message.unreadable_link_id.clone(),
                null_content: message.null_content,
                joined_text_edits: message.space_text_parts,
                calls: message.calls.clone(),
                ..blank(Some(Place::Message(*index)), message.role.clone())
            }
        }
        Value::Built(built) => Built {
            views: built.views.clone(),
            unreadable: built.unreadable.clone(),
            media: built.media.clone(),
            refusal: built.refusal.clone(),
            tool_call_id: built.tool_call_id.clone(),
            unreadable_link_id: built.unreadable_link_id.clone(),
            null_content: built.null_content,
            joined_text_edits: built.joined_text_edits,
            cut: built.cut,
            cut_calls: built.cut_calls.clone(),
            calls: built.calls.clone(),
            constructed: built.constructed,
            ..blank(built.home.clone(), built.role.clone())
        },
        _ => unreachable!("items_of gives messages only"),
    })
}

/// The value's own tool links (S-A-28), by the rule the scanned conversation's links follow
/// (`crate::eval::input`): a tool message answers the one call before it whose `id` its
/// `tool_call_id` names, when exactly one such call waits; a call without an `id`, or one
/// sharing its `id` with another waiting call, has a broken link; a call's response is
/// unknown when a later response that answers no call may answer it. The messages are made
/// last to first, so a call holds the response after it.
fn link(chat: Option<&Chat>, mut built: Vec<Built>) -> Vec<Arc<Built>> {
    // Without retained calls the copy has all the link state it needs.
    if built
        .iter()
        .all(|message| message.held_calls().next().is_none())
    {
        let mut made = Vec::with_capacity(built.len());
        made.extend(built.into_iter().map(Arc::new));
        return made;
    }
    let mut states = chat.map_or_else(LinkStates::default, |chat| link_states(chat, &built));
    let mut made: Vec<Option<Arc<Built>>> = vec![None; built.len()];
    while let Some(mut message) = built.pop() {
        let ordinal = built.len();
        message.links = states.message(ordinal, &message, |response| {
            Arc::clone(
                made[response]
                    .as_ref()
                    .expect("a response follows its call"),
            )
        });
        made[ordinal] = Some(Arc::new(message));
    }
    made.into_iter()
        .map(|message| message.expect("every message is made"))
        .collect()
}

/// Call states in occurrence order and responses by message ordinal. The same linker
/// serves eager messages and projections, so a link read never replaces a projected message.
#[derive(Default)]
struct LinkStates {
    call_starts: Vec<usize>,
    responses: Vec<Result<Option<usize>, Arc<str>>>,
    broken: BTreeSet<usize>,
    answered: HashMap<usize, AnsweredLink>,
}

impl LinkStates {
    fn message(
        &mut self,
        ordinal: usize,
        message: &Built,
        resolve: impl Fn(usize) -> Arc<Built>,
    ) -> MessageLinks {
        let start = self.call_starts.get(ordinal).copied().unwrap_or(0);
        let calls = message
            .held_calls()
            .zip(start..)
            .map(|(_, occurrence)| {
                let state = self
                    .responses
                    .get(occurrence)
                    .cloned()
                    .unwrap_or_else(|| Err(Arc::from("the conversation is unreadable")));
                CallLink {
                    id: if self.broken.contains(&occurrence) {
                        Err(Arc::from("the tool call's link is broken"))
                    } else {
                        Ok(())
                    },
                    response: state.map(|answered| {
                        answered.map(|by| {
                            if by == ordinal {
                                Responder::Owner
                            } else {
                                Responder::Later(resolve(by))
                            }
                        })
                    }),
                }
            })
            .collect();
        MessageLinks {
            calls,
            answered: self.answered.remove(&ordinal),
        }
    }
}

struct CallOccurrence {
    call: usize,
    owner: usize,
    response: Option<usize>,
    cut: Option<Arc<CutCall>>,
}

/// The states of the calls of `built`'s messages, by occurrence (their response by
/// ordinal, none, or why the link is broken or unknown), and the calls whose `id` breaks
/// their link; each tool message linked to a call records it.
fn link_states(chat: &Chat, built: &[impl Borrow<Built>]) -> LinkStates {
    let id_of = |call: usize| chat.calls[call].link_id();
    let mut states = LinkStates {
        call_starts: Vec::with_capacity(built.len()),
        ..LinkStates::default()
    };
    let all_ids: BTreeSet<Arc<str>> = built
        .iter()
        .flat_map(|message| message.borrow().held_calls().map(|(call, _)| call))
        .filter_map(&id_of)
        .collect();
    let mut waiting = WaitingCalls::default();
    let mut occurrences = Vec::new();
    let mut unlinked_any: Option<usize> = None;
    let mut unlinked_by_id: HashMap<Arc<str>, usize> = HashMap::new();
    for (ordinal, message) in built.iter().enumerate() {
        let message = message.borrow();
        states.call_starts.push(occurrences.len());
        for (call, cut) in message.held_calls() {
            let occurrence = occurrences.len();
            occurrences.push(CallOccurrence {
                call,
                owner: ordinal,
                response: None,
                cut: cut.cloned(),
            });
            match id_of(call) {
                None => {
                    states.broken.insert(occurrence);
                }
                Some(id) => {
                    if let Some(first) = waiting.push(id, occurrence) {
                        states.broken.insert(first);
                        states.broken.insert(occurrence);
                    }
                }
            }
        }
        let Some(target) = potential_result(
            &message.views,
            &message.tool_call_id,
            message.unreadable_link_id.as_ref(),
        ) else {
            continue;
        };
        let named = target.id();
        let linked = named.and_then(|id| waiting.answer(id));
        let linked = linked.filter(|_| message.unreadable.is_none());
        if let Some(at) = linked {
            let occurrence = &mut occurrences[at];
            occurrence.response = Some(ordinal);
        } else {
            match named {
                Some(id) if all_ids.contains(id) => {
                    unlinked_by_id.insert(Arc::clone(id), ordinal);
                }
                _ => unlinked_any = Some(ordinal),
            }
        }
    }
    for (ordinal, occurrence) in occurrences.into_iter().enumerate() {
        let CallOccurrence {
            call,
            owner,
            response,
            cut,
        } = occurrence;
        let found = &chat.calls[call];
        let state = call_response(
            built,
            found,
            states.broken.contains(&ordinal),
            owner,
            response,
            [
                unlinked_any,
                id_of(call).and_then(|id| unlinked_by_id.get(&id).copied()),
            ],
        );
        if let Some(at) = response {
            states.answered.insert(
                at,
                AnsweredLink {
                    call,
                    cut,
                    response: state.as_ref().map(|_| ()).map_err(Arc::clone),
                },
            );
        }
        states.responses.push(state);
    }
    states
}

fn call_response(
    built: &[impl Borrow<Built>],
    call: &Call,
    broken: bool,
    owner: usize,
    response: Option<usize>,
    unlinked: [Option<usize>; 2],
) -> Result<Option<usize>, Arc<str>> {
    if let Some(reason) = &call.unreadable {
        return Err(Arc::clone(reason));
    }
    if broken {
        return Err(Arc::from("the tool call's link is broken"));
    }
    if let Some(ordinal) = unlinked
        .into_iter()
        .flatten()
        .filter(|&at| at > owner)
        .max()
    {
        let message = built[ordinal].borrow();
        return Err(uncertain_response(
            call,
            ordinal,
            &message.tool_call_id,
            message.unreadable.as_deref(),
        ));
    }
    Ok(response)
}
