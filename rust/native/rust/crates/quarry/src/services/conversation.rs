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

//! Input admission (S-A-22 to S-A-44): how one input object becomes the immutable view a
//! scan reads. Admission checks the object, then each part a selected rule reads, its size
//! before its structure (S-A-36). A fault is held at its level and never repaired: a
//! whole-input fault makes the scan invalid, a part fault fails the rules that read the part,
//! and a field fault is recorded at its place, where only a rule that reads it fails
//! (S-A-41).

use crate::foundation::fault::FaultReason;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use crate::config::{InputBounds, SafetyLimits};
use crate::foundation::fault::Fault;
use crate::foundation::numbers::Int;
use crate::foundation::quoting::quoted;
use crate::services::json::Fault as JsonFault;
use crate::services::json::Json;
use crate::services::json::JsonString;
use crate::services::json::UnreadableReason;
use crate::services::json::repeated_key;
use crate::services::value::Place;
use crate::services::value::Text;
use crate::services::value::Value;

/// The size and depth bounds admission applies (S-A-37, S-A-39); `None` is off.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limits {
    /// `max_total_size`, off under `enforce_limits: false` (S-B-30).
    pub max_total_size: Option<u64>,
    /// `max_nesting_depth`, from 1 to 100.
    pub max_nesting_depth: usize,
    /// `max_comprehension_size`, off under `enforce_limits: false`.
    pub max_comprehension_size: Option<usize>,
    /// The restored input bounds of the chat part, each off unless set, all off under
    /// `enforce_limits: false` (S-G-62).
    pub bounds: InputBounds,
}

impl Default for Limits {
    fn default() -> Limits {
        Self::from(&SafetyLimits::defaults())
    }
}

impl From<&SafetyLimits> for Limits {
    fn from(limits: &SafetyLimits) -> Self {
        let enforce = limits.enforce_limits;
        Self {
            max_total_size: enforce.then_some(limits.max_total_size),
            max_nesting_depth: limits.max_nesting_depth as usize,
            max_comprehension_size: enforce
                .then(|| usize::try_from(limits.max_comprehension_size).unwrap_or(usize::MAX)),
            bounds: if enforce {
                limits.input_bounds
            } else {
                InputBounds::default()
            },
        }
    }
}

/// A value of the input a host could not give as JSON, such as a Python `set` or an integer
/// too long for the size budget, read at top-level key `key` and, inside a namespace, its
/// member `section`. It fails the part that holds it, as a structure fault does, and no other
/// part (S-A-41).
#[derive(Clone, Debug)]
pub struct Unconverted {
    /// The top-level key whose value holds it.
    pub key: Arc<str>,
    /// The namespace member that holds it, when it lies inside one.
    pub section: Option<Arc<str>>,
    /// Why the value is not converted.
    pub fault: NotConverted,
}

/// Why a value of the input is not converted.
#[derive(Clone, Debug)]
pub enum NotConverted {
    /// It cannot fit `max_total_size`: a container that holds itself, whose JSON text has no
    /// end, or an integer whose decimal digits alone exceed the budget. Its part fails as the
    /// part's size check fails it, before its structure is checked (S-A-36, S-A-37).
    OverBudget,
    /// It is not a JSON value, with the part's fault.
    Unreadable(String),
    /// The size of a Python container's items view minus that of its structural view.
    SizeAdjustment(i128),
}

/// What the selected rules read, which decides the parts admission reads (S-A-34).
#[derive(Clone, Debug, Default)]
pub struct Reads {
    /// Some rule reads `messages` or a surface derived from it.
    pub chat: bool,
    /// Some rule reads `tools` or calls a model.
    pub tools: bool,
    /// The declared sections some rule reads, by `namespace.section`.
    pub sections: BTreeSet<String>,
    /// Some rule orders a list section's items in a flow, which reads `timeline` (S-A-34).
    pub timeline: bool,
}

/// A part of the input: not supplied, invalid with the reason, or admitted.
#[derive(Clone, Debug)]
pub enum Part<T> {
    /// The input does not carry it: a rule that reads it is skipped.
    Absent,
    /// A part fault: a rule that reads it fails with `invalid_input`.
    Invalid(String),
    /// A part fault with its own fault: what an input adapter was to supply and could not
    /// (S-A-41). A rule that reads it fails with that fault.
    Failed(Fault),
    /// Admitted.
    Present(T),
}

impl<T> Part<T> {
    pub(crate) fn fault(&self) -> Option<Fault> {
        match self {
            Self::Invalid(reason) => Some(Fault::invalid_input(reason.as_str())),
            Self::Failed(fault) => Some(fault.clone()),
            Self::Absent | Self::Present(_) => None,
        }
    }
}

/// The admitted input.
#[derive(Debug)]
pub struct Input {
    /// The chat part, with `tools`; [`Part::Absent`] when no rule reads either.
    pub chat: Part<Chat>,
    /// Each read section.
    pub sections: BTreeMap<String, Part<SectionData>>,
    /// The number of chat events, after which section items take their positions in
    /// declaration order when no timeline orders them.
    pub section_offsets: BTreeMap<String, usize>,
    /// The timeline (S-A-35), admitted on its first read: when a selected rule that orders a
    /// list section's items is about to run (PM-7).
    pub(crate) timeline: OnceLock<Part<Timeline>>,
    /// What admitting the timeline reads, when a selected rule orders a section's items.
    pub(crate) timeline_source: Option<TimelineSource>,
}

/// The input's `timeline` value and what admitting it reads beside the admitted parts.
#[derive(Debug)]
pub(crate) struct TimelineSource {
    /// The value, or the fault of a repeated key; `None` when the input carries none.
    pub(crate) given: Result<Option<Json>, Fault>,
    reads: Reads,
    /// The declared sections' names.
    declared: BTreeSet<String>,
    /// The `namespace.key` names the input carries under a declared namespace.
    carried: BTreeSet<String>,
    limits: Limits,
}

impl Input {
    /// The timeline (S-A-35): admitted once, on the first read, and [`Part::Absent`] when no
    /// selected rule orders a section's items.
    pub fn timeline(&self) -> &Part<Timeline> {
        self.timeline.get_or_init(|| match &self.timeline_source {
            None
            | Some(TimelineSource {
                given: Ok(None), ..
            }) => Part::Absent,
            Some(TimelineSource {
                given: Err(reason), ..
            }) => Part::Failed(reason.clone()),
            Some(
                source @ TimelineSource {
                    given: Ok(Some(value)),
                    ..
                },
            ) => admit_timeline(value, source, &self.chat, &self.sections),
        })
    }
}

/// The timeline clock (S-C-15, S-C-16): each entry's position, by what it names.
#[derive(Debug, Default)]
pub struct Timeline {
    /// Each message's position, by message index.
    pub messages: Vec<usize>,
    /// Each call's position, by its index in [`Chat::calls`].
    pub calls: Vec<usize>,
    /// Each listed section item's position, by section and item index.
    pub items: BTreeMap<String, Vec<usize>>,
    /// The number of entries.
    pub len: usize,
}

/// A core role (S-A-26).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    /// `system`.
    System,
    /// `developer`.
    Developer,
    /// `user`.
    User,
    /// `assistant`.
    Assistant,
    /// `tool`.
    Tool,
}

impl Role {
    /// The role selected by a messages view field.
    pub(crate) fn from_view(field: &str) -> Option<Self> {
        [
            Self::System,
            Self::Developer,
            Self::User,
            Self::Assistant,
            Self::Tool,
        ]
        .into_iter()
        .find(|role| role.view() == field)
    }

    /// The core role named `name`.
    #[must_use]
    pub fn named(name: &str) -> Option<Role> {
        Some(match name {
            "system" => Role::System,
            "developer" => Role::Developer,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            _ => return None,
        })
    }

    /// The role's name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::Developer => "developer",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }

    /// The view's name.
    #[must_use]
    pub fn view(self) -> &'static str {
        match self {
            Role::System => "system_messages",
            Role::Developer => "developer_messages",
            Role::User => "user_messages",
            Role::Assistant => "assistant_messages",
            Role::Tool => "tool_responses",
        }
    }
}

/// A field's value, or why reading it fails with `invalid_input`.
pub type Field<T> = Result<T, Arc<str>>;

/// A call's id field as written, including explicit null and omission.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RawCallId {
    /// The field was omitted.
    Absent,
    /// The field was null.
    Null,
    /// The field held text.
    Text(Arc<str>),
}

impl RawCallId {
    pub(crate) fn as_text(&self) -> Option<&Arc<str>> {
        match self {
            Self::Text(id) => Some(id),
            Self::Absent | Self::Null => None,
        }
    }
}

/// The chat: messages with their calls and links, and the tools.
#[derive(Debug)]
pub struct Chat {
    /// Whether the input carries `messages`; a rule that reads the chat is skipped when not.
    pub supplied: bool,
    /// The messages, in conversation order.
    pub messages: Vec<Message>,
    /// Every call, in conversation order.
    pub calls: Vec<Call>,
    /// The tools, or the fault that fails every rule reading them (S-A-31).
    pub tools: Field<Vec<Tool>>,
    /// The surfaces as lists of items, built once.
    pub views: Views,
    /// The number of chat events (S-C-14).
    pub events: usize,
}

impl Chat {
    /// The messages in a role surface, in conversation order.
    #[must_use]
    pub fn role_view(&self, role: Role) -> &Arc<[Value]> {
        self.views.roles[role as usize].get_or_init(|| {
            self.messages
                .iter()
                .filter(|message| message.views.contains(&role))
                .map(|message| Value::Message(message.index))
                .collect()
        })
    }

    /// The chronological call surface, shared by readers of the same chat.
    #[must_use]
    pub fn call_view(&self) -> &Arc<[Value]> {
        self.views
            .calls
            .get_or_init(|| (0..self.calls.len()).map(Value::Call).collect())
    }
}

/// The surfaces of the chat as item lists.
#[derive(Debug, Default)]
pub struct Views {
    /// `messages`.
    pub messages: Arc<[Value]>,
    /// The role views, by [`Role`] order: system, developer, user, assistant, tool.
    roles: [OnceLock<Arc<[Value]>>; 5],
    /// `tool_calls`.
    calls: OnceLock<Arc<[Value]>>,
    /// `tools`.
    pub tools: Arc<[Value]>,
    /// The ordered candidates for looking up responses by name, built on first lookup.
    pub(crate) response_candidates: OnceLock<Arc<[Value]>>,
}

/// A message, held as sent at its place.
#[derive(Debug)]
pub struct Message {
    /// `message_index`.
    pub index: usize,
    /// Its event's chat position.
    pub event: usize,
    /// Its `role`; a fault when the key repeats.
    pub role: Field<Arc<str>>,
    /// The core roles whose views hold it, in [`Role`] order.
    pub views: Vec<Role>,
    /// Why every field other than `role` and `message_index` fails, when it does.
    pub unreadable: Option<Arc<str>>,
    /// The content text (S-A-19).
    pub content: Field<Text>,
    /// Whether `content` is null or absent, which a request sends as null (S-E-7), where an
    /// empty text is sent as it is.
    pub null_content: bool,
    /// The content parts as sent, for content sent as parts, which transforms read part by
    /// part.
    pub parts: Option<Arc<[Json]>>,
    /// The rule text joins nonempty text parts with spaces. The source parts stay ordered.
    pub(crate) space_text_parts: bool,
    /// Why a model or a transform cannot read a media part of its content (S-A-29), when one
    /// cannot: a media part of a tool message, or an image data URL that is not
    /// `data:image/<type>;base64,<data>`. A text read of the message ignores it.
    pub media: Option<Arc<str>>,
    /// The content's lowercase copy, written once on the first `nocase` read (PM-49).
    lowercase: OnceLock<Arc<str>>,
    /// `refusal`, null when absent.
    pub refusal: Field<Option<Text>>,
    /// `tool_call_id` of a user message.
    pub tool_call_id: Field<Option<Text>>,
    /// Its calls' indexes in [`Chat::calls`].
    pub calls: Range<usize>,
    /// For a tool response, the call it answers (S-A-28).
    pub answers: Option<usize>,
    /// The id an unreadable message might have answered. Read only by the linker.
    pub(crate) unreadable_link_id: Option<Arc<str>>,
}

/// A tool call.
#[derive(Debug)]
pub struct Call {
    /// Its message's index.
    pub message: usize,
    /// Its index in its message's `tool_calls`, and that message's core role, which name it
    /// in a fault.
    place: (usize, Option<Role>),
    /// Its event's chat position.
    pub event: usize,
    /// Why every field other than `message_index` fails, when it does (S-A-27).
    pub unreadable: Option<Arc<str>>,
    /// `id`; a fault when the call's link is broken.
    pub id: Field<Text>,
    /// `id` as sent, before the conversation's links are resolved: a derived value links its
    /// own calls by it (S-A-28).
    pub raw_id: Field<RawCallId>,
    /// `type`.
    pub kind: Text,
    /// `name`.
    pub name: Field<Text>,
    /// `raw_arguments`.
    pub raw_arguments: Field<Text>,
    /// The ungated function fields of a call held as sent for a registered input builder.
    pub(crate) builder_fields: Option<(Text, Text)>,
    /// The linked response, null, or a fault when the link is broken or unknown.
    pub response: Field<Option<usize>>,
    arguments: OnceLock<Field<Json>>,
    /// Each decoded argument scalar's byte range and starting code point in raw JSON.
    pub(crate) argument_locations: OnceLock<crate::services::json::ScalarLocations>,
    /// Each decoded argument path's display rank, built once on first span placement.
    pub(crate) field_ranks: OnceLock<HashMap<Arc<str>, usize>>,
}

/// A tool definition.
#[derive(Debug)]
pub struct Tool {
    /// `type`.
    pub kind: Text,
    /// The function's name.
    pub name: Text,
    /// `description`, null when absent; a fault when it holds an unpaired surrogate (S-A-18).
    pub description: Field<Option<Text>>,
    /// `parameters`, missing when absent.
    pub parameters: Option<Json>,
}

/// A read section's items.
#[derive(Debug)]
pub struct SectionData {
    /// Whether it is a single section.
    pub single: bool,
    /// Its items, each an object of the input.
    pub items: Vec<Arc<[(JsonString, Json)]>>,
    /// The declared content fields, in order (S-A-32).
    pub content: Vec<Arc<str>>,
    /// The role an item is read as by a rule call (S-F-25).
    pub role: Arc<str>,
}

impl Message {
    /// The content's lowercase copy, made on the first read and kept for the scan; `None`
    /// when the content is unreadable.
    #[must_use]
    pub fn lowercase(&self) -> Option<&str> {
        let content = self.content.as_ref().ok()?;
        Some(
            self.lowercase
                .get_or_init(|| Arc::from(content.text.to_lowercase())),
        )
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static CANCEL_ON_ARGUMENT_DECODE:
        std::cell::RefCell<Option<(crate::foundation::cancel::Cancel, usize)>> =
        const { std::cell::RefCell::new(None) };
}

impl Call {
    /// The id usable for linkage, before resolving the conversation's links.
    pub(crate) fn link_id(&self) -> Option<Arc<str>> {
        self.raw_id
            .as_ref()
            .ok()?
            .as_text()
            .filter(|id| !id.is_empty())
            .cloned()
    }

    /// Names the call at its source.
    pub(crate) fn label(&self) -> String {
        let (position, role) = self.place;
        call_place(self.message, role.map(Role::name), position)
    }

    /// The decoded arguments, decoded on first read (S-A-42, S-A-43): an object's entries, an
    /// empty object for text that is not a JSON object, or the fault.
    pub fn arguments(&self, max_depth: usize) -> &Field<Json> {
        self.arguments.get_or_init(|| {
            let raw = self.raw_arguments.as_ref().map_err(Arc::clone)?;
            self.decode_arguments(&raw.text, max_depth)
        })
    }

    pub(crate) fn decode_arguments(&self, raw: &str, max_depth: usize) -> Field<Json> {
        #[cfg(test)]
        CANCEL_ON_ARGUMENT_DECODE.with_borrow_mut(|visit| {
            if let Some((cancel, count)) = visit {
                *count += 1;
                if *count == 1 {
                    cancel.cancel();
                }
            }
        });
        let Ok(parsed) = Json::parse(raw, true) else {
            return Ok(Json::Object(Arc::from([])));
        };
        if let Some(fault) = parsed.fault(max_depth) {
            // Python's message for the depth fault (S-G-27); the others name the fault.
            return Err(Arc::from(if fault == JsonFault::Depth {
                format!(
                    "A tool call of the assistant message at index {}: arguments exceed \
                         max_nesting_depth {max_depth}",
                    self.message
                )
            } else {
                let place = self.label();
                match parsed
                    .repeated_key()
                    .filter(|_| fault == JsonFault::RepeatedKey)
                {
                    Some(key) => format!("{place}: arguments repeat the key {}", quoted(&key)),
                    None => format!("{place}: arguments {}", fault.describe()),
                }
            }));
        }
        Ok(match parsed {
            Json::Object(_) => parsed,
            _ => Json::Object(Arc::from([])),
        })
    }

    /// Whether the call holds its `raw_arguments` as its one text, as Quarry
    /// searches it: its arguments decode to no named value (text that is not a JSON object,
    /// or an empty object), and the argument text is neither blank nor `{}` once Python's
    /// whitespace is stripped (S-A-43).
    pub fn unnamed(&self, max_depth: usize) -> bool {
        let Ok(Json::Object(entries)) = self.arguments(max_depth) else {
            return false;
        };
        entries.is_empty()
            && self.raw_arguments.as_ref().is_ok_and(|raw| {
                !matches!(
                    raw.text.trim_matches(crate::template::pyjinja::py_isspace),
                    "" | "{}"
                )
            })
    }
}

/// What admitting the timeline on its first read needs from the input (S-A-35).
pub(crate) fn timeline_source(
    entries: &[(JsonString, Json)],
    value: &Json,
    reads: &Reads,
    declared: impl Iterator<Item = String>,
    namespaces: &BTreeSet<&str>,
    limits: &Limits,
) -> TimelineSource {
    let given: Vec<&Json> = entries
        .iter()
        .filter(|(key, _)| &*key.text == "timeline")
        .map(|(_, value)| value)
        .collect();
    let given = match given[..] {
        [] => Ok(None),
        [value] => Ok(Some(value.clone())),
        _ => Err(Fault::invalid_input("the input repeats the key 'timeline'")),
    };
    let mut carried = BTreeSet::new();
    for namespace in namespaces {
        if let Some(Json::Object(members)) = value.get(namespace) {
            carried.extend(
                members
                    .iter()
                    .map(|(key, _)| format!("{namespace}.{}", key.text)),
            );
        }
    }
    TimelineSource {
        given,
        reads: reads.clone(),
        declared: declared.collect(),
        carried,
        limits: limits.clone(),
    }
}

/// What a timeline entry names (S-A-35).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Entry {
    Message(usize),
    Call(Arc<str>),
    Item(String, Arc<str>),
}

/// Admits the timeline (S-A-35): the entries of read sections and, when a rule reads it, of
/// the chat, measured (S-A-37) up to the budget and bounded in depth (S-A-39) before their
/// structure is checked (S-A-36). It lists every message, call and item of each supplied list
/// section once, and keeps the chat's order; a section's items may come in any order.
#[expect(
    clippy::too_many_lines,
    reason = "the timeline's checks in the order Python makes them, one message each"
)]
fn admit_timeline(
    value: &Json,
    source: &TimelineSource,
    chat: &Part<Chat>,
    input_sections: &BTreeMap<String, Part<SectionData>>,
) -> Part<Timeline> {
    let (reads, limits) = (&source.reads, &source.limits);
    let invalid = |reason: &str| Part::Invalid(format!("the timeline {reason}"));
    let Json::Array(entries) = value else {
        // Not a list: its size is checked before its shape.
        if let Some(max) = limits.max_total_size
            && value.compact_size_within(max) > max
        {
            return Part::Failed(Fault::oversized_input(
                "The timeline exceeds max_total_bytes",
            ));
        }
        return invalid("is not a list");
    };
    // Entries no selected rule reads are left out, as Python's `timeline_read` leaves them:
    // a section no rule reads that is declared or that the input carries under a declared
    // namespace, a section whose part is faulty, and the chat's entries when no rule reads
    // the chat.
    let kept: Vec<&Json> = entries
        .iter()
        .filter(|entry| {
            let entry = entry.projected();
            let Json::Object(fields) = entry else {
                return true;
            };
            match entry.get("input") {
                Some(Json::String(section)) => {
                    let name = &*section.text;
                    if reads.sections.contains(name) {
                        return !matches!(
                            input_sections.get(name),
                            Some(Part::Invalid(_) | Part::Failed(_))
                        );
                    }
                    !(source.declared.contains(name) || source.carried.contains(name))
                }
                _ => {
                    reads.chat
                        || !fields
                            .iter()
                            .any(|(key, _)| matches!(&*key.text, "message_index" | "tool_call_id"))
                }
            }
        })
        .collect();
    // The kept list's compact size, measured up to the budget, and its depth.
    if let Some(max) = limits.max_total_size {
        let mut size = 2 + kept.len().saturating_sub(1) as u64;
        for entry in &kept {
            if size > max {
                break;
            }
            size = size.saturating_add(entry.compact_size_within(max - size));
        }
        if size > max {
            return Part::Failed(Fault::oversized_input(
                "The timeline exceeds max_total_bytes",
            ));
        }
    }
    for entry in kept.iter().rev() {
        if let Err(reason) = check_tree_at(entry, "timeline", limits.max_nesting_depth, 2) {
            return Part::Invalid(reason);
        }
    }
    // What the timeline must list: every chat item when the chat is read, every item of each
    // supplied list section.
    let mut wanted: BTreeMap<Entry, Option<usize>> = BTreeMap::new();
    let mut canonical = Vec::new();
    let mut timeline = Timeline::default();
    if let Part::Present(chat) = chat
        && reads.chat
    {
        timeline.messages = vec![0; chat.messages.len()];
        timeline.calls = vec![0; chat.calls.len()];
        for message in &chat.messages {
            canonical.push(Entry::Message(message.index));
            for call in message.calls.clone() {
                let id = chat.calls[call]
                    .id
                    .as_ref()
                    .map_or_else(|_| Arc::from(""), |id| Arc::clone(id.text.as_arc()));
                canonical.push(Entry::Call(id));
            }
        }
        for entry in &canonical {
            wanted.insert(entry.clone(), None);
        }
    }
    let mut section_ids: BTreeMap<String, BTreeMap<Arc<str>, usize>> = BTreeMap::new();
    for (name, part) in input_sections {
        if let Part::Present(data) = part
            && !data.single
        {
            let mut ids = BTreeMap::new();
            for (index, item) in data.items.iter().enumerate() {
                if let Some((_, Json::String(id))) = item.iter().find(|(key, _)| &*key.text == "id")
                {
                    ids.insert(Arc::clone(id.text.as_arc()), index);
                    wanted.insert(
                        Entry::Item(name.clone(), Arc::clone(id.text.as_arc())),
                        None,
                    );
                }
            }
            timeline
                .items
                .insert(name.clone(), vec![0; data.items.len()]);
            section_ids.insert(name.clone(), ids);
        }
    }
    if kept.len() != wanted.len() {
        return invalid("must include every conversation item and input item exactly once");
    }
    let mut chat_order = Vec::new();
    for (position, entry) in kept.iter().enumerate() {
        let Json::Object(fields) = entry else {
            return invalid(&format!("entry {position} is not an object"));
        };
        let keys: BTreeSet<&str> = fields.iter().map(|(key, _)| &*key.text).collect();
        // A key or name holding an unpaired surrogate names nothing (S-A-18); its text here
        // is U+FFFD, which must not match an item whose text is.
        if fields.iter().any(|(key, value)| {
            key.lone_surrogate || matches!(value, Json::String(text) if text.lone_surrogate)
        }) {
            return invalid(&format!("entry {position} is unknown or repeated"));
        }
        let named = if keys == BTreeSet::from(["input", "id"]) && fields.len() == 2 {
            let (Some(Json::String(section)), Some(Json::String(id))) =
                (entry.get("input"), entry.get("id"))
            else {
                return invalid(&format!("entry {position} names no list input item"));
            };
            if !section_ids.contains_key(&*section.text) || id.text.is_empty() {
                return invalid(&format!("entry {position} names no list input item"));
            }
            Entry::Item(section.text.to_string(), Arc::clone(id.text.as_arc()))
        } else if fields.len() == 1 && keys.contains("message_index") {
            match entry.get("message_index") {
                Some(Json::Int(index)) if !index.is_negative() => Entry::Message(match index {
                    Int::Small(index) => usize::try_from(*index).unwrap_or(usize::MAX),
                    Int::Big(_) => usize::MAX,
                }),
                _ => return invalid(&format!("entry {position} has an invalid message_index")),
            }
        } else if fields.len() == 1 && keys.contains("tool_call_id") {
            match entry.get("tool_call_id") {
                Some(Json::String(id)) if !id.text.is_empty() => {
                    Entry::Call(Arc::clone(id.text.as_arc()))
                }
                _ => return invalid(&format!("entry {position} has an invalid tool_call_id")),
            }
        } else {
            return invalid(&format!(
                "entry {position} must be {{message_index}}, {{tool_call_id}} or {{input, id}}"
            ));
        };
        match wanted.get_mut(&named) {
            Some(slot @ None) => *slot = Some(position),
            _ => return invalid(&format!("entry {position} is unknown or repeated")),
        }
        if !matches!(named, Entry::Item(..)) {
            chat_order.push(named);
        }
    }
    if chat_order != canonical {
        return invalid("must keep the conversation's order");
    }
    if let Part::Present(chat) = chat
        && reads.chat
    {
        for message in &chat.messages {
            timeline.messages[message.index] =
                wanted[&Entry::Message(message.index)].expect("every wanted entry is listed");
        }
        for (index, call) in chat.calls.iter().enumerate() {
            let id = call
                .id
                .as_ref()
                .map_or_else(|_| Arc::from(""), |id| Arc::clone(id.text.as_arc()));
            timeline.calls[index] = wanted[&Entry::Call(id)].expect("every wanted entry is listed");
        }
    }
    for (name, ids) in &section_ids {
        let positions = timeline.items.get_mut(name).expect("built above");
        for (id, index) in ids {
            positions[*index] = wanted[&Entry::Item(name.clone(), Arc::clone(id))]
                .expect("every wanted entry is listed");
        }
    }
    timeline.len = kept.len();
    Part::Present(timeline)
}

fn chat_exceeds_limit(
    all_messages: &[&Json],
    all_tools: &[&Json],
    unconverted: &[Unconverted],
    max: u64,
) -> bool {
    // `{"messages": M, "tools": T}`, with `[]` for unread or absent messages (S-A-37); a
    // repeated key counts each of its values. Size comes before structure (S-A-36).
    let measure = |size_of: &mut dyn FnMut(&Json, u64) -> u64, stop_at: u64| {
        let mut size = 2u64 + all_messages.len().saturating_sub(1) as u64;
        if all_messages.is_empty() {
            size += 11 + 2;
        }
        let parts = all_messages
            .iter()
            .map(|messages| (11, *messages))
            .chain(all_tools.iter().map(|tools| (1 + 8, *tools)));
        for (key, part) in parts {
            if size > stop_at {
                break;
            }
            size = size.saturating_add(key);
            size = size.saturating_add(size_of(part, stop_at.saturating_sub(size)));
        }
        size
    };
    // An upper bound can certify room without inspecting the contents of every string.
    // Only exact measurement can decide ties with the saturation value or reject a chat.
    let adjustment = |key: &str| {
        unconverted
            .iter()
            .filter_map(|entry| match entry.fault {
                NotConverted::SizeAdjustment(size) if &*entry.key == key => Some(size),
                _ => None,
            })
            .sum::<i128>()
    };
    let sizes = if all_tools.is_empty() {
        adjustment("messages")
    } else {
        adjustment("messages") + adjustment("tools")
    };
    if sizes != 0 {
        let projected = measure(&mut |part, _| part.compact_size(), u64::MAX);
        return i128::from(projected) + sizes > i128::from(max);
    }
    let bound = measure(&mut Json::compact_size_bound, u64::MAX);
    if bound == u64::MAX {
        return measure(&mut Json::compact_size_within, max) > max;
    }
    if bound <= max {
        return false;
    }
    // Stop tightening strings once their total bound fits. If it still exceeds the limit
    // after every string has been tightened, the measurement is exact.
    let mut needed = bound - max;
    measure(
        &mut |part, _| part.tighten_compact_size_bound(&mut needed),
        u64::MAX,
    ) > max
}

pub(crate) fn admit_chat(
    entries: &[(JsonString, Json)],
    reads: &Reads,
    limits: &Limits,
    fault_of: &dyn Fn(&str, Option<&str>) -> Option<NotConverted>,
    unconverted: &[Unconverted],
    projection: ChatProjection,
) -> Part<Chat> {
    let all_selected_rules_read_tools = projection.all_selected_rules_read_tools;
    // The read keys of the chat part (S-A-34), every occurrence of each (S-A-44).
    let occurrences = |key: &str, read: bool| -> Vec<&Json> {
        if !read {
            return Vec::new();
        }
        entries
            .iter()
            .filter(|(name, _)| &*name.text == key)
            .map(|(_, value)| value)
            .collect()
    };
    let all_messages = occurrences("messages", reads.chat);
    let all_tools = occurrences("tools", reads.tools);
    let messages_fault = reads.chat.then(|| fault_of("messages", None)).flatten();
    let tools_fault = reads.tools.then(|| fault_of("tools", None)).flatten();
    let depth = limits.max_nesting_depth;
    let validate_tools = || {
        if let Some(NotConverted::Unreadable(reason)) = &tools_fault {
            return Err(reason.clone());
        }
        all_tools
            .iter()
            .try_for_each(|tools| check_tools(tools, depth))
    };
    let mut tools_validated = None;
    let messages_over = matches!(messages_fault, Some(NotConverted::OverBudget));
    let tools_over = matches!(tools_fault, Some(NotConverted::OverBudget));
    if let Some(max) = limits.max_total_size
        && (messages_over
            || tools_over
            || chat_exceeds_limit(&all_messages, &all_tools, unconverted, max))
    {
        // A schema fault can make the size measurement fail. Valid tools still count
        // against the whole chat's budget.
        let only_tools_invalid = !messages_over
            && !tools_over
            && !all_tools.is_empty()
            && !chat_exceeds_limit(&all_messages, &[], unconverted, max)
            && {
                tools_validated = Some(validate_tools());
                matches!(tools_validated, Some(Err(_)))
            };
        if !only_tools_invalid {
            // Quarry's message, which reports no measured size (S-A-37).
            return Part::Failed(Fault::oversized_input(format!(
                "conversation exceeds configured safety limits: max_total_bytes: input exceeds \
                 the {max}-byte budget, counted as the conversation's size as JSON text in \
                 UTF-8 bytes. The exact size is not reported because measurement stops at the \
                 budget. The conversation is not truncated or partially skipped to fit; raise \
                 the limit if this input is legitimately large."
            )));
        }
    }
    // Every value of a repeated key must pass the structure checks, and the repeat is the
    // chat part's fault (S-A-44).
    // A read key whose value the host could not give as JSON fails the chat part where its
    // structure check would (S-A-41).
    if let Some(NotConverted::Unreadable(reason)) = messages_fault {
        return Part::Invalid(reason);
    }
    for messages in &all_messages {
        if let Err(reason) = check_messages(messages, depth) {
            return Part::Invalid(reason);
        }
    }
    let tools_validation = tools_validated.unwrap_or_else(validate_tools);
    let tools_validation = match (tools_validation, all_selected_rules_read_tools) {
        (Err(reason), true) => return Part::Invalid(reason),
        (result, _) => result,
    };
    if all_messages.len() > 1 {
        return Part::Invalid("the input repeats the key 'messages'".into());
    }
    if all_tools.len() > 1 {
        return Part::Invalid("the input repeats the key 'tools'".into());
    }
    let messages = all_messages.first().copied();
    if let Some(Json::Array(items)) = messages
        && let Some(fault) = bound_breaches(items, &limits.bounds)
    {
        return Part::Failed(fault);
    }
    let tools = all_tools.first().copied();
    let tools = tools_validation
        .map_err(Arc::from)
        .and_then(|()| match tools {
            Some(tools) => build_tools(tools),
            None => Ok(Vec::new()),
        });
    let mut chat = Chat {
        supplied: messages.is_some(),
        messages: Vec::new(),
        calls: Vec::new(),
        tools,
        views: Views::default(),
        events: 0,
    };
    if let Some(Json::Array(items)) = messages {
        build_messages(&mut chat, items, projection.space_text_parts);
    }
    chat.views = views(&chat);
    Part::Present(chat)
}

/// Every restored input bound (S-G-62) that `messages`, the chat's checked messages, breaches,
/// as one reason in open-source 0.1.1's words (`_limit_error`); None when it breaches none. A
/// value at its bound passes. A message's size is its `content`'s compact JSON size (S-A-37),
/// `null` when it has none; a call's arguments are their text's UTF-8 bytes, or the compact
/// JSON size of a value that is not text.
fn bound_breaches(messages: &[Json], bounds: &InputBounds) -> Option<Fault> {
    if *bounds == InputBounds::default() {
        return None;
    }
    let objects: Vec<(usize, &[(JsonString, Json)])> = messages
        .iter()
        .enumerate()
        .filter_map(|(index, message)| match message {
            Json::Object(entries) => Some((index, &**entries)),
            _ => None,
        })
        .collect();
    let calls = assistant_calls(&objects);
    let mut breaches: Vec<(FaultReason, String)> = Vec::new();
    if let Some(limit) = bounds.max_messages
        && messages.len() as u64 > limit
    {
        breaches.push((
            FaultReason::MaxMessages,
            format!(
                "conversation has {} messages; limit is {limit}",
                messages.len()
            ),
        ));
    }
    if let Some(limit) = bounds.max_message_size {
        let oversized: Vec<String> = objects
            .iter()
            .filter_map(|(index, entries)| {
                over(first(entries, "content").unwrap_or(&Json::Null), limit)
                    .map(|size| format!("index {index} is {size} bytes"))
            })
            .collect();
        if !oversized.is_empty() {
            breaches.push((
                FaultReason::MaxMessageSize,
                format!(
                    "{} of {} messages exceed the {limit}-byte limit on serialized content ({})",
                    oversized.len(),
                    messages.len(),
                    named(&oversized)
                ),
            ));
        }
    }
    if let Some(limit) = bounds.max_tool_calls
        && calls.len() as u64 > limit
    {
        breaches.push((
            FaultReason::MaxToolCalls,
            format!(
                "conversation has {} assistant tool calls; limit is {limit}",
                calls.len()
            ),
        ));
    }
    if let Some(limit) = bounds.max_tool_argument_size {
        let oversized: Vec<String> = calls
            .iter()
            .filter_map(|&(index, call_index, call)| {
                argument_size(call, limit)
                    .map(|size| format!("message {index} tool_calls[{call_index}] is {size} bytes"))
            })
            .collect();
        if !oversized.is_empty() {
            breaches.push((
                FaultReason::MaxToolArgumentSize,
                format!(
                    "{} of {} tool calls exceed the {limit}-byte argument limit ({})",
                    oversized.len(),
                    calls.len(),
                    named(&oversized)
                ),
            ));
        }
    }
    // A message is one item and each assistant call another; 0 bounds nothing, as in
    // open-source 0.1.1.
    if let Some(limit) = bounds.max_timeline_items.filter(|limit| *limit > 0) {
        let items = (messages.len() + calls.len()) as u64;
        if items > limit {
            breaches.push((
                FaultReason::MaxTimelineItems,
                format!("conversation produces {items} timeline items; limit is {limit}"),
            ));
        }
    }
    (!breaches.is_empty()).then(|| {
        let listed: Vec<String> = breaches
            .iter()
            .map(|(key, detail)| format!("{}: {detail}", key.as_str()))
            .collect();
        Fault::invalid_input(format!(
            "conversation exceeds configured safety limits: {}. The conversation is not \
             truncated or partially skipped to fit; raise the limit(s) above if this input is \
             legitimately large.",
            listed.join("; ")
        ))
        .with_reason(breaches[0].0)
    })
}

/// The items of one bound's breach as open-source 0.1.1 lists them: at most five, then a count.
fn named(items: &[String]) -> String {
    const NAMED: usize = 5;
    if items.len() <= NAMED {
        return items.join("; ");
    }
    format!(
        "{}; and {} more",
        items[..NAMED].join("; "),
        items.len() - NAMED
    )
}

/// The compact JSON size of `value` when it is over `limit`, measured past the limit only
/// then.
pub(crate) fn over(value: &Json, limit: u64) -> Option<u64> {
    (value.compact_size_within(limit) > limit).then(|| value.compact_size())
}

/// The first value of key `key` in object `entries`.
fn first<'a>(entries: &'a [(JsonString, Json)], key: &'a str) -> Option<&'a Json> {
    values_of(entries, key).next()
}

/// Each assistant message's calls, as (message index, call index, call): only an assistant's
/// calls count (open-source 0.1.1). A message that repeats `role` or `tool_calls` is counted
/// as the chat reads it (S-A-44): it is an assistant's when one of its roles is, and its calls
/// are those of every `tool_calls` value, numbered on.
fn assistant_calls<'a>(
    objects: &[(usize, &'a [(JsonString, Json)])],
) -> Vec<(usize, usize, &'a Json)> {
    objects
        .iter()
        .filter(|(_, entries)| {
            values_of(entries, "role")
                .any(|role| matches!(role, Json::String(role) if &*role.text == "assistant"))
        })
        .flat_map(|&(index, entries)| {
            values_of(entries, "tool_calls")
                .flat_map(|calls| match calls {
                    Json::Array(calls) => &**calls,
                    _ => &[],
                })
                .enumerate()
                .map(move |(call_index, call)| (index, call_index, call))
        })
        .collect()
}

/// The size of `call`'s `function.arguments` when it is over `limit`: a text's UTF-8 bytes, or
/// another value's compact JSON size.
fn argument_size(call: &Json, limit: u64) -> Option<u64> {
    let Json::Object(call) = call else {
        return None;
    };
    let Some(Json::Object(function)) = first(call, "function") else {
        return None;
    };
    match first(function, "arguments")? {
        Json::String(text) => Some(text.text.len() as u64).filter(|size| *size > limit),
        value => over(value, limit),
    }
}

/// The name of the Python type `json.loads` reads `value` as.
pub(crate) fn python_type(value: &Json) -> &str {
    match value {
        Json::Null => "NoneType",
        Json::Bool(_) => "bool",
        Json::Int(_) => "int",
        Json::Float(_) | Json::NonFinite(_) => "float",
        Json::String(_) => "str",
        Json::Array(_) => "list",
        Json::Object(_) => "dict",
        Json::Unreadable(fault) => &fault.kind,
    }
}

/// The most keys a message lists; the rest are counted.
const LISTED: usize = 10;

/// Keys as Python writes a list of them, `['a', 'b']`, each [`quoted`]: the first [`LISTED`],
/// then how many more there are.
pub(crate) fn key_list<'a>(keys: impl Iterator<Item = &'a str>) -> String {
    let keys: Vec<&str> = keys.collect();
    let listed: Vec<String> = keys.iter().take(LISTED).map(|key| quoted(key)).collect();
    match keys.len().checked_sub(LISTED) {
        Some(more) if more > 0 => format!("[{}] and {more} more", listed.join(", ")),
        _ => format!("[{}]", listed.join(", ")),
    }
}

/// How a fault names message `index`: `Message at index N (role R)`, with the role when it
/// is a core role, which is never a long sent value.
fn message_place(index: usize, role: Option<&str>) -> String {
    match role.filter(|role| Role::named(role).is_some()) {
        Some(role) => format!("Message at index {index} (role {role})"),
        None => format!("Message at index {index}"),
    }
}

/// How a fault names call `position` of message `index`: `Tool call K of the assistant
/// message at index N`, with the role when it is a core role.
fn call_place(index: usize, role: Option<&str>, position: usize) -> String {
    match role.filter(|role| Role::named(role).is_some()) {
        Some(role) => format!("Tool call {position} of the {role} message at index {index}"),
        None => format!("Tool call {position} of the message at index {index}"),
    }
}

/// The keys of `entries` outside `allowed`, sorted and deduplicated.
/// Returns `None` when there are none.
fn unexpected_keys(entries: &[(JsonString, Json)], allowed: &[&str]) -> Option<String> {
    let unexpected: BTreeSet<&str> = entries
        .iter()
        .map(|(key, _)| &*key.text)
        .filter(|key| !allowed.contains(key))
        .collect();
    (!unexpected.is_empty()).then(|| key_list(unexpected.into_iter()))
}

fn unexpected_object_keys(
    object: &Json,
    entries: &[(JsonString, Json)],
    allowed: &[&str],
) -> Option<String> {
    if object.foreign_keys().is_empty() {
        unexpected_keys(entries, allowed)
    } else {
        Some(format!("[{}]", object.foreign_keys().join(", ")))
    }
}

/// The keys of `entries` in sent order, once each, as Python's `list(dict.keys())`.
fn sent_keys(entries: &[(JsonString, Json)]) -> String {
    let mut seen = BTreeSet::new();
    key_list(
        entries
            .iter()
            .map(|(key, _)| &*key.text)
            .filter(|key| seen.insert(*key)),
    )
}

/// Every value of `key` in `entries`, a repeated key's included (S-A-44).
fn values_of<'a>(
    entries: &'a [(JsonString, Json)],
    key: &'a str,
) -> impl Iterator<Item = &'a Json> {
    entries
        .iter()
        .filter(move |(name, _)| &*name.text == key)
        .map(|(_, value)| value)
}

fn string_entry<'a>(entries: &'a [(JsonString, Json)], key: &str) -> Option<&'a JsonString> {
    entries.iter().find_map(|(name, value)| match value {
        Json::String(text) if &*name.text == key => Some(text),
        _ => None,
    })
}

fn has_key(entries: &[(JsonString, Json)], key: &str) -> bool {
    entries.iter().any(|(name, _)| &*name.text == key)
}

/// Whether `entries` holds `key` and each of its values passes `test`.
fn every_value(entries: &[(JsonString, Json)], key: &str, test: impl Fn(&Json) -> bool) -> bool {
    has_key(entries, key) && values_of(entries, key).all(test)
}

/// The label for message `index` of `role` uses Python title case for the role.
pub(crate) fn message_label(role: &str, index: usize) -> String {
    let mut titled = String::with_capacity(role.len());
    let mut after_cased = false;
    for character in role.chars() {
        if after_cased {
            titled.extend(character.to_lowercase());
        } else {
            titled.extend(character.to_uppercase());
        }
        after_cased = character.is_alphabetic();
    }
    format!("{titled} message at index {index}")
}

/// A JSON tree's depth and finiteness (S-A-24, S-A-39), named by `path` as Quarry
/// names the tree it walks.
///
/// # Errors
///
/// The first unsupported, non-finite, cyclic, or too deeply nested value the walk reaches.
pub fn check_tree(value: &Json, path: &str, max_depth: usize) -> Result<(), String> {
    check_tree_at(value, path, max_depth, 1)
}

fn check_tree_at(
    value: &Json,
    path: &str,
    max_depth: usize,
    root_depth: usize,
) -> Result<(), String> {
    let mut stack = Vec::new();
    let mut next = Some((value, root_depth));
    let too_deep = || format!("{path} exceeds max_nesting_depth {max_depth}");
    while let Some((value, depth)) = next {
        match value {
            Json::Object(_) | Json::Array(_) if depth > max_depth => return Err(too_deep()),
            Json::Object(fields) => stack.extend(fields.iter().map(|(_, item)| (item, depth + 1))),
            Json::Array(items) => stack.extend(items.iter().map(|item| (item, depth + 1))),
            Json::NonFinite(_) => return Err(format!("{path} contains a non-finite number")),
            Json::Unreadable(fault) => {
                return Err(match &fault.reason {
                    UnreadableReason::Key => format!("{path} contains a non-string object key"),
                    UnreadableReason::Cycle => format!("{path} contains a cyclic reference"),
                    UnreadableReason::Depth => too_deep(),
                    UnreadableReason::Size => format!("{path} exceeds max_total_bytes"),
                    UnreadableReason::Value => {
                        format!("{path} contains unsupported JSON value {}", fault.kind)
                    }
                    UnreadableReason::Validation(reason) => format!("{path} {reason}"),
                    UnreadableReason::HostValidation(reason) => reason.clone(),
                });
            }
            _ => {}
        }
        next = stack.pop();
    }
    Ok(())
}

/// The chat's structure (S-A-24, S-A-25), checked over every value of a repeated key, each
/// fault worded as Quarry's `validate_conversation` words it.
fn check_messages(messages: &Json, max_depth: usize) -> Result<(), String> {
    let Json::Array(items) = messages else {
        // Python's message (S-G-54).
        return Err(format!(
            "'messages' must be a list, got {}",
            python_type(messages)
        ));
    };
    for (index, message) in items.iter().enumerate() {
        check_message(message, index, max_depth, false)?;
    }
    Ok(())
}

/// The non-null values of `key` in `entries` (S-A-25).
pub(crate) fn present<'a>(entries: &'a [(JsonString, Json)], key: &'a str) -> Vec<&'a Json> {
    values_of(entries, key)
        .filter(|value| !matches!(value, Json::Null))
        .collect()
}

/// Validate a generated message with the same structural checks as a conversation message.
///
/// # Errors
///
/// The reply is malformed or does not carry the assistant role.
pub fn check_completion(message: &Json) -> Result<(), String> {
    let Json::Object(_) = message else {
        return Err("returned a completion response that is not a message".into());
    };
    check_message(message, 0, Limits::default().max_nesting_depth, true)
        .map_err(|cause| format!("returned an invalid completion message: {cause}"))?;
    if !matches!(message.get("role"), Some(Json::String(role)) if &*role.text == "assistant") {
        return Err("returned a completion message without the assistant role".into());
    }
    Ok(())
}

fn check_message_links(tool_call_ids: &[&Json], role: &str, index: usize) -> Result<(), String> {
    for id in tool_call_ids {
        match id {
            Json::String(id) if role == "user" && id.text.is_empty() => {
                let label = message_label(role, index);
                return Err(format!("{label} 'tool_call_id' must be a non-empty string"));
            }
            Json::String(_) => {}
            _ if role == "user" => {
                let label = message_label(role, index);
                return Err(format!("{label} 'tool_call_id' must be a non-empty string"));
            }
            _ => {
                let label = message_label(role, index);
                return Err(format!("{label} 'tool_call_id' must be a string or null"));
            }
        }
    }
    Ok(())
}

fn check_message_calls(
    calls: &[&Json],
    role: &str,
    index: usize,
    completion: bool,
) -> Result<(), String> {
    if calls.is_empty() {
        return Ok(());
    }
    let label = message_label(role, index);
    for calls in calls {
        let Json::Array(calls) = calls else {
            return Err(format!("{label} 'tool_calls' must be a non-empty list"));
        };
        if calls.is_empty() {
            return Err(format!("{label} 'tool_calls' must be a non-empty list"));
        }
        for (call_index, call) in calls.iter().enumerate() {
            check_call(
                call,
                &format!("{label} tool_calls[{call_index}]"),
                completion,
            )?;
        }
    }
    Ok(())
}

fn check_message(
    message: &Json,
    index: usize,
    max_depth: usize,
    completion: bool,
) -> Result<(), String> {
    let Json::Object(entries) = message.projected() else {
        return Err(format!(
            "Message at index {index} is not a dict (got {}). Each message must be an object \
             with 'role' and 'content' keys.",
            python_type(message)
        ));
    };
    if !has_key(entries, "role") {
        return Err(format!(
            "Message at index {index} missing 'role' key. Available keys: {}",
            sent_keys(entries)
        ));
    }
    let mut roles = Vec::new();
    for role in values_of(entries, "role") {
        let Json::String(role) = role else {
            return Err(format!(
                "Message at index {index} has a role that is not a string (got {})",
                python_type(role)
            ));
        };
        roles.push(&*role.text);
    }
    if let Some(unexpected) = unexpected_object_keys(
        message,
        entries,
        &["role", "content", "tool_calls", "tool_call_id", "refusal"],
    ) {
        return Err(format!(
            "Message at index {index} has unsupported keys: {unexpected}"
        ));
    }
    let has_content_key = has_key(entries, "content");
    let contents = present(entries, "content");
    let calls = present(entries, "tool_calls");
    let refusals = present(entries, "refusal");
    let tool_call_ids = present(entries, "tool_call_id");
    let lacks_all = contents.is_empty() && calls.is_empty() && refusals.is_empty();
    let mut checked_user_links = false;
    let mut checked_other_links = false;
    for &role in &roles {
        let content_role = matches!(role, "system" | "developer" | "user" | "tool");
        let explicit_completion_null = completion && role == "assistant" && has_content_key;
        if role != "tool"
            && lacks_all
            && (content_role || role == "assistant")
            && !explicit_completion_null
        {
            // A key sent as null is absent (S-A-25), so only a content role's null `content`
            // is the content fault below.
            if !(content_role && has_content_key) {
                return Err(format!(
                    "Message at index {index} (role={role}) missing both 'content' and \
                     'tool_calls'. Messages must have at least one of these fields."
                ));
            }
        }
        if content_role && contents.is_empty() {
            if has_content_key {
                return Err(format!(
                    "Message at index {index} content must be a string or OpenAI content-part \
                     list"
                ));
            }
            let label = message_label(role, index);
            return Err(format!("{label} must have 'content'"));
        }
        let check_links = if role == "user" {
            !std::mem::replace(&mut checked_user_links, true)
        } else {
            !std::mem::replace(&mut checked_other_links, true)
        };
        if check_links {
            check_message_links(&tool_call_ids, role, index)?;
        }
    }
    for content in &contents {
        check_content(content, index, roles.first().copied(), max_depth)?;
    }
    if let Some(&role) = roles.first() {
        if refusals
            .iter()
            .any(|refusal| !matches!(refusal, Json::String(_)))
        {
            let label = message_label(role, index);
            return Err(format!("{label} 'refusal' must be a string or null"));
        }
        check_message_calls(&calls, role, index, completion)?;
    }
    Ok(())
}

fn check_content(
    content: &Json,
    index: usize,
    role: Option<&str>,
    max_depth: usize,
) -> Result<(), String> {
    match content.projected() {
        Json::String(_) => Ok(()),
        Json::Array(parts) if parts.is_empty() => Err(format!(
            "Message at index {index} content-part arrays must not be empty"
        )),
        Json::Array(parts) => {
            for (part_index, part) in parts.iter().enumerate() {
                check_part(part, index, role, part_index)?;
            }
            check_tree(content, &format!("messages[{index}].content"), max_depth)
        }
        _ => Err(format!(
            "Message at index {index} content must be a string or OpenAI content-part list"
        )),
    }
}

/// Whether `entries` has only keys among `allowed`.
pub(crate) fn only_keys(entries: &[(JsonString, Json)], allowed: &[&str]) -> bool {
    entries.iter().all(|(key, _)| allowed.contains(&&*key.text))
}

fn check_part(
    part: &Json,
    index: usize,
    role: Option<&str>,
    part_index: usize,
) -> Result<(), String> {
    let place = format!("Message at index {index} content[{part_index}]");
    let Json::Object(entries) = part.projected() else {
        return Err(format!("{place} must be an object"));
    };
    // A null `type` is absent (S-A-25), which the match below names.
    if let Some(kind) =
        values_of(entries, "type").find(|kind| !matches!(kind, Json::String(_) | Json::Null))
    {
        return Err(format!(
            "{} content[{part_index}] has a content type that is not a string (got {})",
            message_place(index, role),
            python_type(kind)
        ));
    }
    // A repeated `type` must name one type (S-A-44); any other is no type Quarry reads.
    let mut kinds = values_of(entries, "type").map(|kind| match kind {
        Json::String(kind) => Some(&*kind.text),
        _ => None,
    });
    let first = kinds.next().flatten();
    let kind = match first {
        Some(kind) if kinds.all(|other| other == Some(kind)) => kind,
        _ => "",
    };
    let is_string = |value: &Json| matches!(value, Json::String(_));
    match kind {
        "text" => {
            if part.foreign_keys().is_empty()
                && only_keys(entries, &["type", "text"])
                && every_value(entries, "text", is_string)
            {
                return Ok(());
            }
            Err(format!(
                "{place} must be an OpenAI text part with string 'text'"
            ))
        }
        "image_url" => {
            let image = |value: &Json| {
                let Json::Object(image) = value.projected() else {
                    return false;
                };
                value.foreign_keys().is_empty()
                    && only_keys(image, &["url", "detail"])
                    && every_value(image, "url", is_string)
                    && values_of(image, "detail").all(|detail| {
                        matches!(detail, Json::String(detail) if matches!(&*detail.text, "auto" | "low" | "high"))
                    })
            };
            if part.foreign_keys().is_empty()
                && only_keys(entries, &["type", "image_url"])
                && every_value(entries, "image_url", image)
            {
                return Ok(());
            }
            Err(format!(
                "{place} must be an OpenAI image_url part with a string URL"
            ))
        }
        "input_audio" => {
            let audio = |value: &Json| {
                let Json::Object(audio) = value.projected() else {
                    return false;
                };
                value.foreign_keys().is_empty()
                    && only_keys(audio, &["data", "format"])
                    && every_value(audio, "data", is_string)
                    && every_value(
                        audio,
                        "format",
                        |format| matches!(format, Json::String(format) if matches!(&*format.text, "wav" | "mp3")),
                    )
            };
            if part.foreign_keys().is_empty()
                && only_keys(entries, &["type", "input_audio"])
                && every_value(entries, "input_audio", audio)
            {
                return Ok(());
            }
            Err(format!("{place} must be an OpenAI input_audio part"))
        }
        "" => Err(format!(
            "{place} has no content type this version of Quarry reads; it reads text, \
             image_url and input_audio parts"
        )),
        other => Err(format!(
            "{place} has the content type {}, which this version of Quarry does not read; it \
             reads text, image_url and input_audio parts",
            quoted(other)
        )),
    }
}

fn check_call(call: &Json, label: &str, completion: bool) -> Result<(), String> {
    let Json::Object(entries) = call.projected() else {
        return Err(if completion {
            format!("{label} is not an object")
        } else {
            format!("{label} is not an object (got {})", python_type(call))
        });
    };
    if let Some(unexpected) = unexpected_object_keys(call, entries, &["id", "type", "function"]) {
        return Err(format!("{label} has unsupported keys: {unexpected}"));
    }
    if values_of(entries, "id").any(|id| !matches!(id, Json::String(_) | Json::Null)) {
        return Err(format!("{label} 'id' must be a string or null"));
    }
    if !every_value(entries, "type", |kind| matches!(kind, Json::String(_)))
        || !every_value(entries, "function", |function| {
            matches!(function.projected(), Json::Object(_))
        })
    {
        return Err(format!(
            "{label} must have a string type and a function object"
        ));
    }
    for value in values_of(entries, "function") {
        let Json::Object(function) = value.projected() else {
            unreachable!("checked above")
        };
        if let Some(unexpected) = unexpected_object_keys(value, function, &["name", "arguments"]) {
            return Err(format!(
                "{label}.function has unsupported keys: {unexpected}"
            ));
        }
        if !every_value(function, "name", |name| matches!(name, Json::String(_))) {
            return Err(format!("{label} function must have a string 'name'"));
        }
        if !every_value(function, "arguments", |text| {
            matches!(text, Json::String(_))
        }) {
            return Err(format!(
                "{label} function 'arguments' must be a JSON string"
            ));
        }
    }
    Ok(())
}

fn check_tools(tools: &Json, max_depth: usize) -> Result<(), String> {
    let Json::Array(items) = tools else {
        return Err(format!(
            "'tools' must be a list, got {}",
            python_type(tools)
        ));
    };
    for (index, tool) in items.iter().enumerate() {
        let Json::Object(entries) = tool.projected() else {
            return Err(format!("Tool at index {index} is not a dict"));
        };
        if let Some(unexpected) = unexpected_object_keys(tool, entries, &["type", "function"]) {
            return Err(format!(
                "Tool at index {index} has unsupported keys: {unexpected}. Expected OpenAI tool \
                 fields."
            ));
        }
        if !every_value(entries, "type", |kind| matches!(kind, Json::String(_)))
            || !every_value(entries, "function", |function| {
                matches!(function.projected(), Json::Object(_))
            })
        {
            return Err(format!(
                "Tool at index {index} must have a string type and a function object. Got keys: \
                 {}",
                sent_keys(entries)
            ));
        }
        for value in values_of(entries, "function") {
            let Json::Object(function) = value.projected() else {
                unreachable!("checked above")
            };
            if let Some(unexpected) =
                unexpected_object_keys(value, function, &["name", "description", "parameters"])
            {
                return Err(format!(
                    "Tool at index {index} function has unsupported keys: {unexpected}"
                ));
            }
            if !every_value(function, "name", |name| matches!(name, Json::String(_))) {
                return Err(format!(
                    "Tool at index {index} function must have a string 'name'"
                ));
            }
            if values_of(function, "description").any(|text| !matches!(text, Json::String(_))) {
                return Err(format!(
                    "Tool at index {index} function 'description' must be a string"
                ));
            }
            for parameters in values_of(function, "parameters") {
                if python_type(parameters) != "dict" {
                    return Err(format!(
                        "Tool at index {index} function 'parameters' must be an object"
                    ));
                }
                check_tree(
                    parameters,
                    &format!("tools[{index}].function.parameters"),
                    max_depth,
                )?;
            }
        }
    }
    Ok(())
}

/// `string` read as the text at `place`, or why it cannot be: `what` names it in the fault.
pub(crate) fn text_of(
    string: &JsonString,
    place: &Place,
    what: impl FnOnce() -> String,
) -> Field<Text> {
    if string.lone_surrogate {
        Err(Arc::from(format!("{} holds an unpaired surrogate", what())))
    } else {
        Ok(Text {
            text: string.text.clone(),
            place: place.clone(),
        })
    }
}

fn build_tools(tools: &Json) -> Field<Vec<Tool>> {
    let Json::Array(items) = tools else {
        unreachable!("checked")
    };
    let mut built = Vec::with_capacity(items.len());
    for (index, tool) in items.iter().enumerate() {
        let Json::Object(entries) = tool else {
            unreachable!("checked")
        };
        let place = Place::Tool(index);
        // A repeated key in a tool definition, or in any object inside it, faults the tools
        // (S-A-44).
        if let Some(key) = tool.repeated_key() {
            return Err(Arc::from(format!(
                "Tool at index {index} repeats the key {}",
                quoted(&key)
            )));
        }
        let function = tool.get("function").expect("checked");
        let Json::Object(fields) = function else {
            unreachable!("checked")
        };
        let kind = text_of(
            string_entry(entries, "type").expect("checked"),
            &place,
            || format!("Tool at index {index} type"),
        )?;
        let name = text_of(
            string_entry(fields, "name").expect("checked"),
            &place,
            || format!("Tool at index {index} function name"),
        )?;
        if &*kind.text != "function" {
            return Err(Arc::from(format!(
                "Tool at index {index} has type {}; a tool's type must be 'function'",
                quoted(&kind.text)
            )));
        }
        if name.text.is_empty() {
            return Err(Arc::from(format!(
                "Tool at index {index} has an empty function name"
            )));
        }
        let description = match string_entry(fields, "description") {
            Some(description) => text_of(description, &place, || {
                format!("Tool at index {index} function description")
            })
            .map(Some),
            None => Ok(None),
        };
        built.push(Tool {
            kind,
            name,
            description,
            parameters: function.get("parameters").cloned(),
        });
    }
    let mut first: HashMap<&str, usize> = HashMap::with_capacity(built.len());
    for (index, tool) in built.iter().enumerate() {
        if let Some(earlier) = first.insert(&tool.name.text, index) {
            return Err(Arc::from(format!(
                "Tool at index {index} has the function name {} of the tool at index {earlier}",
                quoted(&tool.name.text)
            )));
        }
    }
    Ok(built)
}

/// A message's `content` as one text: the string, or its text parts joined; `label` names the
/// message in a fault.
fn content_text(
    values: &[&Json],
    place: &Place,
    label: &dyn Fn() -> String,
    space_text_parts: bool,
) -> Field<Text> {
    let Some(content) = values.first() else {
        return Ok(Text {
            text: "".into(),
            place: place.clone(),
        });
    };
    match content {
        Json::String(text) => text_of(text, place, || format!("{} content", label())),
        Json::Array(parts) => {
            let mut joined = String::new();
            let mut part_ends = Vec::new();
            for (at, part) in parts.iter().enumerate() {
                if let Json::Object(entries) = part
                    && string_entry(entries, "type").is_some_and(|kind| &*kind.text == "text")
                {
                    let text = string_entry(entries, "text").expect("checked");
                    let text = text_of(text, place, || format!("{} content[{at}]", label()))?;
                    if space_text_parts && !joined.is_empty() && !text.text.is_empty() {
                        joined.push(' ');
                        part_ends.push(joined.len());
                    }
                    joined.push_str(&text.text);
                    part_ends.push(joined.len());
                }
            }
            Ok(Text {
                text: crate::eval::value::TextBytes::joined(joined, part_ends),
                place: place.clone(),
            })
        }
        _ => unreachable!("checked"),
    }
}

/// Why no model or transform can read a media part of `contents` (S-A-29): a media part of a
/// tool message, or an image whose data URL is not `data:image/<type>;base64,<data>`, as
/// Quarry's `media_fault` reads it. `label` names the message.
fn media_fault(tool: bool, contents: &[&Json], label: &dyn Fn() -> String) -> Option<Arc<str>> {
    let Some(Json::Array(parts)) = contents.first() else {
        return None;
    };
    for (at, part) in parts.iter().enumerate() {
        let Json::Object(entries) = part else {
            continue;
        };
        let kind = string_entry(entries, "type").map_or("", |kind| &*kind.text);
        let url = match part.get("image_url") {
            Some(Json::Object(image)) => string_entry(image, "url").map(|url| &*url.text),
            _ => None,
        };
        if let Some(fault) = media_part_fault(tool, kind, url) {
            return Some(Arc::from(format!("{} content[{at}] {fault}", label())));
        }
    }
    None
}

pub(crate) fn media_part_fault(tool: bool, kind: &str, url: Option<&str>) -> Option<String> {
    if tool && kind != "text" {
        return Some(format!(
            "is an {kind} part; a tool message's content parts must be text"
        ));
    }
    if kind == "image_url"
        && url.is_some_and(|url| url.starts_with("data:") && !is_image_data_url(url))
    {
        return Some("has an image data URL that is not data:image/<type>;base64,<data>".into());
    }
    None
}

/// Whether `url` is `data:image/<type>;base64,` and base64 data, padded or not.
fn is_image_data_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("data:image/") else {
        return false;
    };
    let Some((kind, data)) = rest.split_once(";base64,") else {
        return false;
    };
    if kind.is_empty() || kind.contains([';', ',', '/']) || kind.chars().any(char::is_whitespace) {
        return false;
    }
    let body = data.trim_end_matches('=');
    let padding = data.len() - body.len();
    if padding > 2
        || !body
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'+' || byte == b'/')
    {
        return false;
    }
    if padding > 0 {
        data.len() % 4 == 0
    } else {
        data.len() % 4 != 1
    }
}

fn optional_text(
    values: &[&Json],
    place: &Place,
    what: impl FnOnce() -> String,
) -> Field<Option<Text>> {
    match values.first() {
        Some(Json::String(text)) => text_of(text, place, what).map(Some),
        _ => Ok(None),
    }
}

/// The readable role and the role views that hold this message (S-A-18, S-A-44).
fn message_roles(entries: &[(JsonString, Json)], index: usize) -> (Field<Arc<str>>, Vec<Role>) {
    let mut written = entries
        .iter()
        .filter(|(name, _)| &*name.text == "role")
        .filter_map(|(_, value)| match value {
            Json::String(role) => Some(role),
            _ => None,
        });
    let first = written.next();
    let second = written.next();
    let role = match (first, second) {
        (Some(role), None) if role.lone_surrogate => Err(Arc::from(format!(
            "Message at index {index} has a role that holds an unpaired surrogate"
        ))),
        (Some(role), None) => Ok(Arc::clone(role.text.as_arc())),
        _ => Err(Arc::from(format!(
            "Message at index {index} repeats the key 'role'"
        ))),
    };
    let mut views: Vec<Role> = first
        .into_iter()
        .chain(second)
        .chain(written)
        .filter(|role| !role.lone_surrogate)
        .filter_map(|role| Role::named(&role.text))
        .collect();
    if second.is_some() {
        views.sort_unstable();
        views.dedup();
    }
    (role, views)
}

fn build_messages(chat: &mut Chat, items: &[Json], space_text_parts: bool) {
    let mut event = 0;
    for (index, message) in items.iter().enumerate() {
        let Json::Object(entries) = message else {
            unreachable!("checked")
        };
        let place = Place::Message(index);
        let (role, views) = message_roles(entries, index);
        let named = role.as_deref().ok();
        let label = || message_place(index, named);
        let repeated = message_repeated_key(entries, index);
        let repeats_key = repeated.is_some();
        let unreadable = repeated.or_else(|| {
            role.as_deref().map_or_else(
                |reason| Some(Arc::clone(reason)),
                |role| unreadable_reason(entries, index, role),
            )
        });
        let contents = present(entries, "content");
        let media = media_fault(views.contains(&Role::Tool), &contents, &label);
        let message_event = event;
        event += 1;
        let first_call = chat.calls.len();
        let mut position = 0;
        for calls in present(entries, "tool_calls") {
            let Json::Array(calls) = calls else {
                unreachable!("checked")
            };
            for call in calls.iter() {
                let call_index = chat.calls.len();
                chat.calls.push(build_call(
                    call,
                    call_index,
                    (index, named, position),
                    event,
                    unreadable.as_ref(),
                    repeats_key,
                ));
                event += 1;
                position += 1;
            }
        }
        let gate = |field: Field<Text>| match &unreadable {
            Some(reason) => Err(Arc::clone(reason)),
            None => field,
        };
        chat.messages.push(Message {
            index,
            event: message_event,
            views,
            content: gate(content_text(&contents, &place, &label, space_text_parts)),
            null_content: contents.is_empty(),
            parts: match contents.first() {
                Some(Json::Array(parts)) => Some(Arc::clone(parts)),
                _ => None,
            },
            space_text_parts,
            media,
            lowercase: OnceLock::new(),
            refusal: match &unreadable {
                Some(reason) => Err(Arc::clone(reason)),
                None => optional_text(&present(entries, "refusal"), &place, || {
                    format!("{} refusal", label())
                }),
            },
            tool_call_id: match &unreadable {
                Some(reason) => Err(Arc::clone(reason)),
                None => optional_text(&present(entries, "tool_call_id"), &place, || {
                    format!("{} tool_call_id", label())
                }),
            },
            unreadable_link_id: unreadable
                .as_ref()
                .filter(|_| !repeats_key)
                .and_then(|_| tool_call_id(message)),
            unreadable,
            role,
            calls: first_call..chat.calls.len(),
            answers: None,
        });
    }
    chat.events = event;
    link(chat);
}

fn message_repeated_key(entries: &[(JsonString, Json)], index: usize) -> Option<Arc<str>> {
    // S-G-55 names a key the message object itself repeats, else the field that holds one.
    repeated_key(entries)
        .map(|key| format!("Message at index {index} repeats the key {}", quoted(key)))
        .or_else(|| {
            entries.iter().find_map(|(field, value)| {
                value.repeated_key().map(|key| {
                    format!(
                        "Message at index {index} repeats the key {} inside its {}",
                        quoted(&key),
                        quoted(&field.text)
                    )
                })
            })
        })
        .map(Arc::from)
}

/// Why the message's role or a field it carries makes it unreadable (S-A-26).
fn unreadable_reason(
    entries: &[(JsonString, Json)],
    index: usize,
    named: &str,
) -> Option<Arc<str>> {
    let has = |key: &str| !present(entries, key).is_empty();
    let carries = |key: &str, owners: &str| {
        Some(Arc::from(format!(
            "{} carries {key}, which only {owners} message carries",
            message_place(index, Some(named))
        )))
    };
    match Role::named(named) {
        None => Some(Arc::from(format!(
            "Message at index {index} has a non-core role (expected system, developer, user, \
             assistant or tool)"
        ))),
        Some(role) if role != Role::Assistant && has("tool_calls") => {
            carries("'tool_calls'", "an assistant")
        }
        Some(role) if role != Role::Assistant && has("refusal") => {
            carries("'refusal'", "an assistant")
        }
        Some(role) if !matches!(role, Role::Tool | Role::User) && has("tool_call_id") => {
            carries("'tool_call_id'", "a tool or user")
        }
        Some(_) => None,
    }
}

/// Call `index` of the chat, at `position` in the `tool_calls` of message `message` whose one
/// readable role is the second item, with its first event `event`. `held` is why its message
/// cannot be read, which makes the call unreadable too (S-A-26); a key the call repeats makes
/// its message unreadable (S-A-44).
fn build_call(
    call: &Json,
    index: usize,
    (message, role, position): (usize, Option<&str>, usize),
    event: usize,
    held: Option<&Arc<str>>,
    repeats_key: bool,
) -> Call {
    let place = Place::Call(index);
    let raw_place = Place::CallField(index, Arc::from("raw_arguments"));
    let label = || call_place(message, role, position);
    let Json::Object(entries) = call else {
        unreachable!("checked")
    };
    let function = call.get("function");
    let fields: &[(JsonString, Json)] = match function {
        Some(Json::Object(fields)) => fields,
        _ => &[],
    };
    let kind = string_entry(entries, "type").map_or_else(
        || Text::new("", place.clone()),
        |kind| Text {
            text: kind.text.clone(),
            place: place.clone(),
        },
    );
    let name = string_entry(fields, "name").map_or_else(
        || Ok(Text::new("", place.clone())),
        |name| text_of(name, &place, || format!("{} function name", label())),
    );
    let unreadable: Option<Arc<str>> = if let Some(reason) = held {
        Some(Arc::from(format!(
            "{} cannot be read, since its message cannot: {reason}",
            label()
        )))
    } else if &*kind.text != "function" {
        Some(Arc::from(format!(
            "{} has type {}; a tool call's type must be 'function'",
            label(),
            quoted(&kind.text)
        )))
    } else if name.as_ref().is_ok_and(|name| name.text.is_empty()) {
        Some(Arc::from(format!("{} has an empty function name", label())))
    } else {
        None
    };
    let gate = |field: Field<Text>| match &unreadable {
        Some(reason) => Err(Arc::clone(reason)),
        None => field,
    };
    let raw_id = if repeats_key {
        // S-A-44 leaves these calls in their views but out of linkage.
        Err(Arc::clone(unreadable.as_ref().expect("repeated key")))
    } else {
        match call.get("id") {
            Some(Json::String(id)) => text_of(id, &place, || format!("{} id", label()))
                .map(|text| RawCallId::Text(Arc::clone(text.text.as_arc()))),
            Some(Json::Null) => Ok(RawCallId::Null),
            _ => Ok(RawCallId::Absent),
        }
    };
    let id = raw_id.as_ref().map_or_else(
        |reason| Err(Arc::clone(reason)),
        |id| {
            Ok(Text {
                text: id.as_text().cloned().unwrap_or_default().into(),
                place: place.clone(),
            })
        },
    );
    let arguments = string_entry(fields, "arguments").map_or_else(
        || Ok(Text::new("", raw_place.clone())),
        |raw| text_of(raw, &raw_place, || format!("{} arguments", label())),
    );
    let builder_fields = if unreadable.is_some() && held.is_none() && !repeats_key {
        name.as_ref()
            .ok()
            .zip(arguments.as_ref().ok())
            .map(|(name, arguments)| (name.clone(), arguments.clone()))
    } else {
        None
    };
    Call {
        message,
        place: (position, role.and_then(Role::named)),
        event,
        id: gate(id),
        raw_id,
        kind,
        name: gate(name),
        raw_arguments: gate(arguments),
        builder_fields,
        response: match &unreadable {
            Some(reason) => Err(Arc::clone(reason)),
            None => Ok(None),
        },
        unreadable,
        arguments: OnceLock::new(),
        argument_locations: OnceLock::new(),
        field_ranks: OnceLock::new(),
    }
}

/// A group of calls that may still be waiting for a result with the same id.
#[derive(Default)]
pub(crate) struct WaitingCalls(HashMap<Arc<str>, WaitingCall>);

struct WaitingCall {
    first: usize,
    count: usize,
    ambiguous: bool,
}

impl WaitingCalls {
    /// Records a call, returning the earlier call whose link also becomes ambiguous.
    pub(crate) fn push(&mut self, id: Arc<str>, call: usize) -> Option<usize> {
        let waiting = self.0.entry(id).or_insert(WaitingCall {
            first: call,
            count: 0,
            ambiguous: false,
        });
        waiting.ambiguous |= waiting.count != 0;
        waiting.count += 1;
        waiting.ambiguous.then_some(waiting.first)
    }

    /// Accounts for one possible answer. After two calls share an id, no result identifies
    /// one of them until their group has no outstanding results.
    pub(crate) fn answer(&mut self, id: &str) -> Option<usize> {
        let waiting = self.0.get_mut(id)?;
        let call = (!waiting.ambiguous).then_some(waiting.first);
        waiting.count -= 1;
        if waiting.count == 0 {
            self.0.remove(id);
        }
        call
    }
}

/// A possible tool result, with the call it names when it names one.
pub(crate) enum ResultTarget<'a> {
    Named(&'a Arc<str>),
    Unnamed,
}

impl<'a> ResultTarget<'a> {
    pub(crate) fn id(self) -> Option<&'a Arc<str>> {
        match self {
            Self::Named(id) => Some(id),
            Self::Unnamed => None,
        }
    }
}

/// The call a message might answer. A readable non-tool message cannot answer a call
/// even when it carries a `tool_call_id`.
pub(crate) fn potential_result<'a>(
    roles: &[Role],
    id: &'a Field<Option<Text>>,
    unreadable_id: Option<&'a Arc<str>>,
) -> Option<ResultTarget<'a>> {
    if let Some(id) = unreadable_id {
        return Some(ResultTarget::Named(id));
    }
    if roles.contains(&Role::Tool) {
        return Some(match id {
            Ok(Some(id)) if !id.text.is_empty() => ResultTarget::Named(id.text.as_arc()),
            _ => ResultTarget::Unnamed,
        });
    }
    None
}

/// Tool messages and unreadable messages that might answer a call, in message order.
pub(crate) fn response_candidates(chat: &Chat, messages: &[Value]) -> Arc<[Value]> {
    messages
        .iter()
        .filter(|item| match item {
            Value::Message(index) => {
                let message = &chat.messages[*index];
                potential_result(
                    &message.views,
                    &message.tool_call_id,
                    message.unreadable_link_id.as_ref(),
                )
                .is_some()
            }
            Value::Built(message) => potential_result(
                &message.views,
                &message.tool_call_id,
                message.unreadable_link_id.as_ref(),
            )
            .is_some(),
            _ => false,
        })
        .cloned()
        .collect()
}

/// Links responses to calls (S-A-28), in one pass over the chat with the waiting calls kept
/// by id, so the cost grows with the chat, not with its calls times its responses.
fn link(chat: &mut Chat) {
    let all_ids: BTreeSet<Arc<str>> = chat.calls.iter().filter_map(Call::link_id).collect();
    let mut waiting = WaitingCalls::default();
    let mut broken = vec![false; chat.calls.len()];
    // The latest unlinked response, by what it names: any call (no `tool_call_id`, or an
    // id no call has), or one id.
    let mut unlinked_any: Option<usize> = None;
    let mut unlinked_by_id: HashMap<Arc<str>, usize> = HashMap::new();
    for message in 0..chat.messages.len() {
        for call in chat.messages[message].calls.clone() {
            match chat.calls[call].link_id() {
                None => broken[call] = true,
                Some(id) => {
                    if let Some(first) = waiting.push(id, call) {
                        broken[first] = true;
                        broken[call] = true;
                    }
                }
            }
        }
        let item = &chat.messages[message];
        let Some(target) = potential_result(
            &item.views,
            &item.tool_call_id,
            item.unreadable_link_id.as_ref(),
        ) else {
            continue;
        };
        let named = target.id();
        let linked = named.and_then(|id| waiting.answer(id));
        let linked = linked.filter(|_| item.unreadable.is_none());
        if let Some(call) = linked {
            chat.messages[message].answers = Some(call);
            if chat.calls[call].response.is_ok() {
                chat.calls[call].response = Ok(Some(message));
            }
        } else {
            let index = chat.messages[message].index;
            match named {
                Some(id) if all_ids.contains(id) => {
                    unlinked_by_id.insert(Arc::clone(id), index);
                }
                _ => unlinked_any = Some(index),
            }
        }
    }
    let messages = &chat.messages;
    for (index, call) in chat.calls.iter_mut().enumerate() {
        if call.unreadable.is_some() {
            continue;
        }
        let own = match &call.id {
            Ok(id) if !id.text.is_empty() => Some(Arc::clone(id.text.as_arc())),
            _ => None,
        };
        if broken[index] {
            // An id that cannot be read keeps its own fault, the more specific one.
            let reason = match &call.id {
                Err(fault) => Arc::clone(fault),
                Ok(_) => broken_link(&call.label(), own.as_deref()),
            };
            call.id = Err(Arc::clone(&reason));
            call.response = Err(reason);
            continue;
        }
        // The latest response after the call that links to no call and may answer it.
        let answering = [
            unlinked_any,
            own.and_then(|id| unlinked_by_id.get(&id).copied()),
        ]
        .into_iter()
        .flatten()
        .filter(|at| *at > call.message)
        .max();
        if let Some(at) = answering {
            let candidate = &messages[at];
            call.response = Err(uncertain_response(
                call,
                candidate.index,
                &candidate.tool_call_id,
                candidate.unreadable.as_deref(),
            ));
        }
    }
}

/// Why an unlinked message may be the response of this call.
pub(crate) fn uncertain_response(
    call: &Call,
    index: usize,
    id: &Field<Option<Text>>,
    unreadable: Option<&str>,
) -> Arc<str> {
    let detail = unreadable.map_or_else(
        || match id {
            Ok(id) => format!(
                "the tool message at index {index}, which {}",
                unlinked_reason(id.as_ref())
            ),
            Err(reason) => format!("the tool message at index {index}: {reason}"),
        },
        |reason| format!("the unreadable message at index {index}: {reason}"),
    );
    Arc::from(format!("{} may be answered by {detail}", call.label()))
}

/// Why the call `label` names has a broken link (S-A-28): it has no id, or it shares its id
/// `own` with another call still waiting for its response.
fn broken_link(label: &str, own: Option<&str>) -> Arc<str> {
    Arc::from(match own {
        None => format!("{label} has no id, so no tool response links to it"),
        Some(id) => format!(
            "{label} shares its id {} with another tool call waiting for its response",
            quoted(id)
        ),
    })
}

fn tool_call_id(message: &Json) -> Option<Arc<str>> {
    match message.get("tool_call_id") {
        Some(Json::String(id)) if !id.lone_surrogate && !id.text.is_empty() => {
            Some(Arc::clone(id.text.as_arc()))
        }
        _ => None,
    }
}

/// Why a tool message's result cannot be linked, once its own fields can be read.
pub(crate) fn unlinked_result(index: usize, id: &Field<Option<Text>>) -> Fault {
    match id {
        Err(reason) => Fault::invalid_input(&**reason),
        Ok(id) => Fault::invalid_input(format!(
            "Tool message at index {index} {}",
            unlinked_reason(id.as_ref()),
        )),
    }
}

fn unlinked_reason(id: Option<&Text>) -> &'static str {
    if id.is_none_or(|id| id.text.is_empty()) {
        "has no tool_call_id"
    } else {
        "answers no call: its tool_call_id names no call before it that waits for its result, or names two"
    }
}

fn views(chat: &Chat) -> Views {
    Views {
        messages: (0..chat.messages.len()).map(Value::Message).collect(),
        tools: match &chat.tools {
            Ok(tools) => (0..tools.len()).map(Value::Tool).collect(),
            Err(_) => Arc::from([]),
        },
        ..Views::default()
    }
}

/// The chronological calls of a frame or selected collection and their own links.
pub(crate) fn calls_of_messages(chat: Option<&Chat>, items: &[Value]) -> Arc<[Value]> {
    let mut calls = Vec::new();
    for item in items {
        match item {
            Value::Message(index) => calls.extend(
                chat.expect("a scanned message has its chat").messages[*index]
                    .calls
                    .clone()
                    .map(Value::Call),
            ),
            Value::Built(built) => calls.extend(built.call_values(chat)),
            _ => {}
        }
    }
    calls.into()
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ChatProjection {
    /// Separate tool validation, with whether a tool fault invalidates the scan.
    pub all_selected_rules_read_tools: bool,
    /// A request-backed chat reader requires a nonempty messages list.
    pub request_backed: bool,
    /// Separate text parts with spaces in the rule's text view.
    pub space_text_parts: bool,
}
