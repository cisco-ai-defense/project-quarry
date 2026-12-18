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

//! Admission of scan input over its declared sections.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::OnceLock;

use crate::extension::input::Adapted;
use crate::foundation::fault::Fault;
use crate::foundation::numbers::Number;
use crate::foundation::quoting::quoted;
use crate::load::Fact;
use crate::load::Section;
use crate::services::conversation::{
    ChatProjection, Input, Limits, NotConverted, Part, Reads, SectionData, Unconverted,
};
use crate::services::conversation::{
    admit_chat, check_tree, key_list, python_type, timeline_source,
};
use crate::services::json::Json;
use crate::services::json::JsonString;
use crate::services::json::repeated_key;

/// The outcome of admission.
#[derive(Debug)]
pub enum Admission {
    /// A whole-input fault: no rule runs (S-A-41).
    Invalid(String),
    /// The input, with its parts.
    Admitted(Box<Input>),
}

/// The whole-input fault of `value` (S-A-22, S-A-41), with the declared sections `sections`
/// and the input adapters' keys `adapter_keys`: not an object, an empty object, or an
/// unknown top-level key. Admission checks it first, and a host checks it before it calls an
/// input adapter (S-A-36).
///
/// # Panics
///
/// Never.
#[must_use]
pub fn whole_input_fault(
    value: &Json,
    sections: &BTreeMap<String, Section>,
    adapter_keys: &BTreeSet<String>,
) -> Option<String> {
    let Json::Object(entries) = value else {
        return Some("the input is not a JSON object".into());
    };
    if entries.is_empty() {
        return Some("the input is an empty object".into());
    }
    let namespaces: BTreeSet<&str> = sections
        .keys()
        .filter_map(|name| name.split_once('.').map(|(namespace, _)| namespace))
        .collect();
    let unknown: BTreeSet<&str> = entries
        .iter()
        .map(|(key, _)| &*key.text)
        .filter(|key| {
            !matches!(*key, "messages" | "tools" | "timeline")
                && !namespaces.contains(key)
                && !adapter_keys.contains(*key)
        })
        .collect();
    // Quarry's opening; the keys it expects are the ones admission accepts.
    (!unknown.is_empty()).then(|| {
        let mut expected: Vec<String> = ["'messages'", "'tools'", "'timeline'"]
            .map(str::to_owned)
            .into();
        if !namespaces.is_empty() {
            expected.push(format!(
                "the declared input namespaces {}",
                key_list(namespaces.into_iter())
            ));
        }
        if !adapter_keys.is_empty() {
            expected.push(format!(
                "the input adapter keys {}",
                key_list(adapter_keys.iter().map(String::as_str))
            ));
        }
        let last = expected.pop().expect("three entries at least");
        let expected = format!("{} and {last}", expected.join(", "));
        format!(
            "Conversation contains unsupported top-level keys: {}. Expected only {expected}.",
            key_list(unknown.into_iter())
        )
    })
}

/// Admits `value`, the whole input, for rules that read `reads`, with the declared sections
/// `sections` and what the input adapters gave, `adapted`: their keys, whose values admission
/// never reads, and the faults of the sections they were to supply (S-A-22, S-A-36, S-A-41).
///
/// # Panics
///
/// When a declared section's name is not `namespace.section`, which the loader guarantees.
#[must_use]
pub fn admit(
    value: &Json,
    reads: &Reads,
    sections: &BTreeMap<String, Section>,
    limits: &Limits,
    unconverted: &[Unconverted],
    adapted: &Adapted,
) -> Admission {
    admit_with_chat_projection(
        value,
        reads,
        sections,
        limits,
        unconverted,
        adapted,
        ChatProjection::default(),
    )
}

pub(super) fn admit_with_chat_projection(
    value: &Json,
    reads: &Reads,
    sections: &BTreeMap<String, Section>,
    limits: &Limits,
    unconverted: &[Unconverted],
    adapted: &Adapted,
    projection: ChatProjection,
) -> Admission {
    if let Some(reason) = whole_input_fault(value, sections, &adapted.keys) {
        return Admission::Invalid(reason);
    }
    let Json::Object(entries) = value else {
        unreachable!("an object passed the whole-input check");
    };
    let namespaces: BTreeSet<&str> = sections
        .keys()
        .filter_map(|name| name.split_once('.').map(|(namespace, _)| namespace))
        .collect();
    if entries.iter().any(|(key, value)| {
        &*key.text == "messages" && matches!(value, Json::Array(items) if items.is_empty())
    }) && (entries.len() == 1
        || (projection.request_backed
            && reads.chat
            && entries
                .iter()
                .all(|(key, _)| matches!(&*key.text, "messages" | "tools"))))
    {
        return Admission::Invalid("'messages' list is empty. Nothing to scan.".into());
    }
    let repeated = |key: &str| {
        entries
            .iter()
            .filter(|(name, _)| &*name.text == key)
            .count()
            > 1
    };
    let fault_of = |key: &str, section: Option<&str>| {
        unconverted
            .iter()
            .find(|found| {
                &*found.key == key
                    && !matches!(found.fault, NotConverted::SizeAdjustment(_))
                    && (section.is_none()
                        || found.section.is_none()
                        || found.section.as_deref() == section)
            })
            .map(|found| found.fault.clone())
    };
    let chat = if reads.chat || reads.tools {
        admit_chat(entries, reads, limits, &fault_of, unconverted, projection)
    } else {
        Part::Absent
    };
    let events = match &chat {
        Part::Present(chat) => chat.events,
        _ => 0,
    };
    let (input_sections, section_offsets) = admit_sections(
        value, reads, sections, limits, events, adapted, &repeated, &fault_of,
    );
    let timeline_source = reads.timeline.then(|| {
        let mut source = timeline_source(
            entries,
            value,
            reads,
            sections.keys().cloned(),
            &namespaces,
            limits,
        );
        match fault_of("timeline", None) {
            Some(NotConverted::OverBudget) => {
                source.given = Err(Fault::oversized_input(
                    "The timeline exceeds max_total_bytes",
                ));
            }
            Some(NotConverted::Unreadable(reason)) => {
                source.given = Err(Fault::invalid_input(reason));
            }
            Some(NotConverted::SizeAdjustment(_)) | None => {}
        }
        source
    });
    Admission::Admitted(Box::new(Input {
        chat,
        sections: input_sections,
        section_offsets,
        timeline: OnceLock::new(),
        timeline_source,
    }))
}

/// The declared sections a scan reads, admitted, and every section's first event offset,
/// counted from `events`, the chat's events.
#[expect(
    clippy::too_many_arguments,
    reason = "admission's parts: the input, its reads, sections, limits, offset and faults"
)]
fn admit_sections(
    value: &Json,
    reads: &Reads,
    sections: &BTreeMap<String, Section>,
    limits: &Limits,
    events: usize,
    adapted: &Adapted,
    repeated: &dyn Fn(&str) -> bool,
    fault_of: &dyn Fn(&str, Option<&str>) -> Option<NotConverted>,
) -> (BTreeMap<String, Part<SectionData>>, BTreeMap<String, usize>) {
    let mut input_sections = BTreeMap::new();
    let mut section_offsets = BTreeMap::new();
    let mut offset = events;
    for (name, declaration) in sections {
        section_offsets.insert(name.clone(), offset);
        if !reads.sections.contains(name) {
            continue;
        }
        let (namespace, key) = name
            .split_once('.')
            .expect("a section is namespace.section");
        let part = if let Some(fault) = adapted.section_fault(name) {
            Part::Failed(fault.clone())
        } else if repeated(namespace) {
            Part::Invalid(format!("the input repeats the key {}", quoted(namespace)))
        } else if let Some(fault) = fault_of(namespace, Some(key)) {
            match fault {
                NotConverted::OverBudget => section_over_budget(name),
                NotConverted::Unreadable(reason) => Part::Invalid(reason),
                NotConverted::SizeAdjustment(_) => unreachable!("the fault lookup excludes sizes"),
            }
        } else {
            match value.get(namespace) {
                None => Part::Absent,
                Some(Json::Object(members)) => match repeated_key(members) {
                    Some(repeat) => {
                        Part::Invalid(format!("{namespace} repeats the key {}", quoted(repeat)))
                    }
                    None => match value.get(namespace).and_then(|members| members.get(key)) {
                        None => Part::Absent,
                        Some(section) => admit_section(name, section, declaration, limits),
                    },
                },
                Some(other) => Part::Invalid(format!(
                    "{namespace} is not an object (got {})",
                    python_type(other)
                )),
            }
        };
        if let Part::Present(data) = &part {
            offset += data.items.len();
        }
        input_sections.insert(name.clone(), part);
    }
    (input_sections, section_offsets)
}

/// The fault of section `name` over `max_total_size`.
fn section_over_budget(name: &str) -> Part<SectionData> {
    Part::Failed(Fault::oversized_input(format!(
        "{name} exceeds max_total_bytes"
    )))
}

/// A section (S-A-32, S-A-33): validated whole.
fn admit_section(
    name: &str,
    value: &Json,
    declaration: &Section,
    limits: &Limits,
) -> Part<SectionData> {
    let invalid = |reason: &str| Part::Invalid(format!("{name}: {reason}"));
    // Size, nesting and finiteness are worded as Quarry's `prepare` and
    // `validate_json_tree` word them.
    if let Some(max) = limits.max_total_size
        && value.compact_size() > max
    {
        return section_over_budget(name);
    }
    if let Err(reason) = check_tree(value, name, limits.max_nesting_depth) {
        return Part::Invalid(reason);
    }
    let items: Vec<&Json> = if declaration.single {
        vec![value]
    } else {
        match value {
            Json::Array(items) => items.iter().collect(),
            other => return invalid(&format!("is not a list (got {})", python_type(other))),
        }
    };
    // A repeated key anywhere in an item names the item (S-A-44), before any item's other
    // faults, as the section's first fault.
    for (index, item) in items.iter().enumerate() {
        if let Some(key) = item.repeated_key() {
            let subject = if declaration.single {
                "the value".to_owned()
            } else {
                format!("item {index}")
            };
            return invalid(&format!("{subject} repeats the key {}", quoted(&key)));
        }
    }
    let mut ids: HashMap<Arc<str>, usize> = HashMap::with_capacity(items.len());
    let mut built = Vec::with_capacity(items.len());
    for (index, item) in items.into_iter().enumerate() {
        match check_item(index, item, declaration, &mut ids) {
            Ok(entries) => built.push(Arc::clone(entries)),
            Err(reason) => return invalid(&reason),
        }
    }
    Part::Present(SectionData {
        single: declaration.single,
        items: built,
        content: declaration
            .content
            .iter()
            .map(|field| Arc::from(field.name.as_str()))
            .collect(),
        role: Arc::from(declaration.role.as_str()),
    })
}

/// Item `index` of a section of `declaration`, checked (S-A-32, S-A-33), with the ids of the
/// items before it in `ids`: its fields, or why it fails, named by its index and key.
fn check_item<'a>(
    index: usize,
    item: &'a Json,
    declaration: &Section,
    ids: &mut HashMap<Arc<str>, usize>,
) -> Result<&'a Arc<[(JsonString, Json)]>, String> {
    // A single section's one value, or a list section's item by its index.
    let subject = if declaration.single {
        "the value".to_owned()
    } else {
        format!("item {index}")
    };
    let Json::Object(entries) = item else {
        return Err(format!(
            "{subject} is not an object (got {})",
            python_type(item)
        ));
    };
    for (key, field) in entries.iter() {
        let key = &*key.text;
        if key == "id" && !declaration.single {
            let Json::String(id) = field else {
                return Err(format!(
                    "{subject} has an id that is not a string (got {})",
                    python_type(field)
                ));
            };
            if id.text.is_empty() {
                return Err(format!("{subject} has an empty id"));
            }
            if let Some(earlier) = ids.insert(Arc::clone(id.text.as_arc()), index) {
                return Err(format!(
                    "{subject} has the id {} of item {earlier}",
                    quoted(&id.text)
                ));
            }
        } else if let Some(content) = declaration
            .content
            .iter()
            .find(|content| content.name == key)
        {
            if !(matches!(field, Json::String(_))
                || content.optional && matches!(field, Json::Null))
            {
                return Err(format!(
                    "{subject} content field {} is not a string (got {})",
                    quoted(key),
                    python_type(field)
                ));
            }
        } else if let Some(fact) = declaration.facts.get(key) {
            if let Some(fault) = fact_fault(fact, field) {
                return Err(format!("{subject} fact {} {fault}", quoted(key)));
            }
        } else {
            return Err(format!(
                "{subject} has the undeclared field {}",
                quoted(key)
            ));
        }
    }
    let has = |key: &str| {
        entries
            .iter()
            .any(|(name, value)| &*name.text == key && !matches!(value, Json::Null))
    };
    if !declaration.single && !has("id") {
        return Err(format!("{subject} has no id"));
    }
    if let Some(content) = declaration
        .content
        .iter()
        .find(|content| !content.optional && !has(&content.name))
    {
        return Err(format!(
            "{subject} lacks the content field {}",
            quoted(&content.name)
        ));
    }
    if let Some((key, _)) = declaration
        .facts
        .iter()
        .find(|(key, fact)| !fact.optional && !has(key))
    {
        return Err(format!("{subject} lacks the required fact {}", quoted(key)));
    }
    Ok(entries)
}

/// Why `value` does not hold `fact`'s declaration (S-A-33), naming the field or item at
/// fault and the type it has: its type, a list's item type, an object's fields (each declared,
/// each required one present) and the allowed values. `None` when it holds it.
fn fact_fault(fact: &Fact, value: &Json) -> Option<String> {
    if matches!(value, Json::Null) {
        return (!fact.optional).then(|| "is null, and the fact is required".to_owned());
    }
    let not = |kind: &str| Some(format!("is not {kind} (got {})", python_type(value)));
    match fact.ty.as_str() {
        "list" => {
            let Json::Array(items) = value else {
                return not("a list");
            };
            let item_type = fact.items.as_deref().unwrap_or("string");
            if let Some((index, item)) = items
                .iter()
                .enumerate()
                .find(|(_, item)| !scalar_of(item_type, item))
            {
                return Some(format!(
                    "item {index} is not {} (got {})",
                    scalar_name(item_type),
                    python_type(item)
                ));
            }
        }
        "object" => {
            let Json::Object(entries) = value else {
                return not("an object");
            };
            if !fact.fields.is_empty() {
                for (key, field) in entries.iter() {
                    let Some(inner) = fact.fields.get(&*key.text) else {
                        return Some(format!("has the undeclared field {}", quoted(&key.text)));
                    };
                    if let Some(fault) = fact_fault(inner, field) {
                        return Some(format!("field {} {fault}", quoted(&key.text)));
                    }
                }
                if let Some(name) = fact.fields.iter().find_map(|(name, inner)| {
                    let present = entries
                        .iter()
                        .any(|(key, field)| *key.text == **name && !matches!(field, Json::Null));
                    (!inner.optional && !present).then_some(name)
                }) {
                    return Some(format!("lacks the required field {}", quoted(name)));
                }
            }
        }
        scalar => {
            if !scalar_of(scalar, value) {
                return not(&scalar_name(scalar));
            }
        }
    }
    let allowed = fact
        .values
        .as_ref()
        .is_none_or(|values| values.iter().any(|allowed| allowed_equals(allowed, value)));
    (!allowed).then(|| "is not one of its declared values".to_owned())
}

/// A scalar type as a fault names it: `a string`, `an integer`, `a number`, `a boolean`.
fn scalar_name(kind: &str) -> String {
    if kind == "integer" {
        "an integer".to_owned()
    } else {
        format!("a {kind}")
    }
}

/// Whether `value` is a scalar of type `kind`: a bool is not an integer or a number.
fn scalar_of(kind: &str, value: &Json) -> bool {
    match kind {
        "string" => matches!(value, Json::String(_)),
        "integer" => matches!(value, Json::Int(_)),
        "number" => matches!(value, Json::Int(_) | Json::Float(_)),
        "boolean" => matches!(value, Json::Bool(_)),
        _ => false,
    }
}

/// Whether an input scalar equals an allowed value of the declaration, as Python's `==` does:
/// numbers by exact value, a bool only a bool.
fn allowed_equals(allowed: &Json, value: &Json) -> bool {
    match (allowed, value) {
        (Json::Int(int), Json::Float(float)) | (Json::Float(float), Json::Int(int)) => {
            Number::Int(int.clone())
                .compare(&Number::Float(*float))
                .is_eq()
        }
        _ => allowed == value,
    }
}
