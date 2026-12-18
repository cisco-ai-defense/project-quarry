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

//! Convert evaluator requests to service calls.

use crate::foundation::failure_type::FailureType;
use std::sync::Arc;

use crate::eval::effects::Effect;
use crate::eval::effects::Request;
use crate::eval::value::TextBytes;
use crate::foundation::fault::Fault;
use crate::providers::request::Built;
use crate::services::call::{Call, Payload, ToolLinks, WireCall};
use crate::services::conversation::Chat;
use crate::services::conversation::Input;
use crate::services::conversation::Part;
use crate::services::conversation::SectionData;
use crate::services::json::Json;
use crate::services::value::Place;
use crate::services::value::Value;
use crate::tokens::split::CutCall;

impl Call {
    pub(crate) fn of_indexed_messages(
        alias: &Arc<str>,
        arguments: &[Value],
        input: &Input,
    ) -> Result<Self, Fault> {
        let Some(value) = arguments.first() else {
            return Err(Fault::invalid_input("is missing its classifier messages"));
        };
        let tools = arguments.get(1);
        if !(matches!(tools, None | Some(Value::Missing | Value::Null))
            || matches!(tools, Some(Value::List(items)) if items.is_empty()))
        {
            return Err(Fault::error(
                FailureType::Configuration,
                format!("Inference model '{alias}' classifies messages without tools"),
            ));
        }
        let mut call = Self {
            service: Arc::clone(alias),
            op: "classify",
            input: payload_with_links(value, input, false)?,
            args: Vec::new(),
            built: Built::for_indexed_classifier(value, input)?,
        };
        call.input = Payload::Written(
            crate::providers::request::indexed_classifier_messages(&call).map_err(|error| {
                Fault::error(FailureType::registered(error.code), error.message(alias))
            })?,
        );
        // The written payload already keys every part and source position.
        call.built = Built::default();
        Ok(call)
    }

    /// The call a model request sends over `input`.
    ///
    /// # Errors
    ///
    /// The typed `unsupported` error for arguments that are not values a model reads;
    /// `invalid_input` for an unreadable message.
    pub fn of(request: &Request, input: &Input) -> Result<Call, Fault> {
        Self::of_provider(request, input, false, None, |_| false)
    }

    pub(crate) fn of_provider(
        request: &Request,
        input: &Input,
        classifier_positions: bool,
        interned: Option<&Arc<str>>,
        sends_parts: impl FnOnce(&str) -> bool,
    ) -> Result<Call, Fault> {
        let Effect::Model { alias, operation } = &request.effect;
        let op = operation
            .strip_prefix("compiler_form:model.")
            .unwrap_or(operation);
        let sends_parts = sends_parts(op);
        let mut values = request.arguments.iter();
        let (first, mut built) = match values.next() {
            Some(Value::WindowIds(windows)) => {
                (Payload::Null, Built::for_windows(Arc::clone(windows)))
            }
            Some(value) => (
                payload(value, input)?,
                if sends_parts {
                    Built::for_input(value, input, classifier_positions && op == "classify")?
                } else {
                    Built::default()
                },
            ),
            None => (Payload::Null, Built::default()),
        };
        let mut args = Vec::with_capacity(values.len());
        if op == "classify" && matches!(values.as_slice(), [_, Value::Bool(true)]) {
            values.next_back();
            built.message_head = true;
        }
        for (index, value) in values.enumerate() {
            if op == "window_spans"
                && index == 3
                && let Value::Window(window) = value
            {
                built.window_geometry = Some(Arc::clone(&window.cut));
                args.push(Payload::Null);
            } else {
                args.push(payload(value, input)?);
            }
        }
        Ok(Call {
            service: interned
                .cloned()
                .unwrap_or_else(|| Arc::from(alias.as_str())),
            op,
            input: first,
            args,
            built,
        })
    }
}

fn message_links(
    chat: Option<&Chat>,
    tool_call_id: &Result<Option<crate::services::value::Text>, Arc<str>>,
    call_range: std::ops::Range<usize>,
    null_content: bool,
    cut: Option<&[Arc<CutCall>]>,
) -> Option<Arc<ToolLinks>> {
    let mut unreadable: Option<Arc<str>> = None;
    let mut builder_unreadable: Option<Arc<str>> = None;
    let mut fault = |unreadable: &mut Option<Arc<str>>, reason: &Arc<str>| {
        unreadable.get_or_insert_with(|| Arc::clone(reason));
        builder_unreadable.get_or_insert_with(|| Arc::clone(reason));
    };
    let tool_call_id = match tool_call_id {
        Ok(id) => id.as_ref().map(|id| Arc::clone(id.text.as_arc())),
        Err(reason) => {
            fault(&mut unreadable, reason);
            None
        }
    };
    let mut calls = Vec::new();
    let mut missing_call_id = None;
    if !call_range.is_empty() || cut.is_some_and(|calls| !calls.is_empty()) {
        match chat {
            Some(chat) => {
                let selected = cut
                    .into_iter()
                    .flatten()
                    .map(|part| (part.call, Some(&part.raw)));
                for (index, kept) in call_range.map(|index| (index, None)).chain(selected) {
                    let call = &chat.calls[index];
                    let fields = if let Some(reason) = &call.unreadable {
                        let Some((name, arguments)) = &call.builder_fields else {
                            fault(&mut unreadable, reason);
                            continue;
                        };
                        unreadable.get_or_insert_with(|| Arc::clone(reason));
                        (Ok(name), Ok(arguments))
                    } else {
                        (call.name.as_ref(), call.raw_arguments.as_ref())
                    };
                    match (&call.raw_id, fields.0, fields.1) {
                        (Ok(id), Ok(name), Ok(arguments)) => {
                            if id.as_text().is_none_or(|id| id.is_empty())
                                && let Err(reason) = &call.id
                            {
                                missing_call_id.get_or_insert_with(|| Arc::clone(reason));
                            }
                            calls.push(WireCall {
                                id: id.clone(),
                                kind: Arc::clone(call.kind.text.as_arc()),
                                name: Arc::clone(name.text.as_arc()),
                                arguments: kept.unwrap_or(&arguments.text).clone(),
                            });
                        }
                        (Err(reason), _, _) | (_, Err(reason), _) | (_, _, Err(reason)) => {
                            fault(&mut unreadable, reason);
                        }
                    }
                }
            }
            None => fault(
                &mut unreadable,
                &Arc::from("the conversation is unreadable"),
            ),
        }
    }
    (tool_call_id.is_some() || !calls.is_empty() || null_content || unreadable.is_some()).then(
        || {
            Arc::new(ToolLinks {
                calls,
                tool_call_id,
                null_content,
                unreadable,
                builder_unreadable,
                missing_call_id,
            })
        },
    )
}

/// The payload a call sends for a derived message.
fn built_payload(
    built: &crate::transform::messages::Built,
    input: &Input,
    with_links: bool,
) -> Result<Payload, Fault> {
    // A derived value of `message(...)` alone reads no conversation.
    let chat = match &input.chat {
        Part::Present(chat) => Some(chat),
        _ => None,
    };
    if let Some(reason) = &built.unreadable {
        return Err(Fault::invalid_input(&**reason));
    }
    let role = built
        .role
        .as_ref()
        .map_err(|reason| Fault::invalid_input(&**reason))?;
    let made = built.content(chat)?;
    let content = made.text.text.clone();
    let call_range = built.calls.clone();
    let null_content = !built.is_cut() && built.null_content && content.is_empty();
    Ok(Payload::Message {
        role: Arc::clone(role),
        content,
        links: if with_links {
            message_links(
                chat,
                &built.tool_call_id,
                call_range,
                null_content,
                built.cut_calls.as_deref(),
            )
        } else {
            None
        },
    })
}

/// The payload a call sends for `value` over `input`.
///
/// # Errors
///
/// As [`Call::of`].
pub fn payload(value: &Value, input: &Input) -> Result<Payload, Fault> {
    payload_with_links(value, input, true)
}

pub(crate) fn payload_with_links(
    value: &Value,
    input: &Input,
    with_links: bool,
) -> Result<Payload, Fault> {
    Ok(match value {
        Value::Missing | Value::Null => Payload::Null,
        Value::Projected(view) => {
            let chat = match &input.chat {
                Part::Present(chat) => Some(chat),
                _ => None,
            };
            return payload_with_links(
                &Value::List(Arc::clone(view.materialize(chat))),
                input,
                with_links,
            );
        }
        Value::Bool(value) => Payload::Bool(*value),
        Value::Int(value) => Payload::Int(Arc::from(value.text())),
        Value::Float(value) => Payload::Float(*value),
        Value::PlacedScalar(scalar, _) => {
            return payload_with_links(&scalar.value(), input, with_links);
        }
        Value::Text(text) => Payload::Text(text.text.clone()),
        Value::Json(json, Place::Built) => Payload::Written(json.clone()),
        Value::Json(json, _) => Payload::Json(json.clone()),
        Value::Message(index) => {
            let Part::Present(chat) = &input.chat else {
                return Err(Fault::invalid_input("the conversation is unreadable"));
            };
            let message = &chat.messages[*index];
            let role = message
                .role
                .as_ref()
                .map_err(|reason| Fault::invalid_input(&**reason))?;
            let content = message
                .content
                .as_ref()
                .map_err(|reason| Fault::invalid_input(&**reason))?;
            Payload::Message {
                role: Arc::clone(role),
                content: content.text.clone(),
                links: if with_links {
                    message_links(
                        Some(chat),
                        &message.tool_call_id,
                        message.calls.clone(),
                        message.null_content,
                        None,
                    )
                } else {
                    None
                },
            }
        }
        Value::Built(built) => built_payload(built, input, with_links)?,
        Value::List(items) => Payload::List(
            items
                .iter()
                .filter(|item| !empty_input_item(item, input))
                .map(|item| payload_with_links(item, input, with_links))
                .collect::<Result<_, _>>()?,
        ),
        Value::Item(section, index) => {
            let Some(Part::Present(data)) = input.sections.get(&**section) else {
                return Err(Fault::invalid_input("the section is unreadable"));
            };
            item_payload(data, *index)
        }
        Value::Tool(index) => {
            let Part::Present(chat) = &input.chat else {
                return Err(Fault::invalid_input("the conversation is unreadable"));
            };
            let tools = chat
                .tools
                .as_ref()
                .map_err(|reason| Fault::invalid_input(&**reason))?;
            let tool = &tools[*index];
            let description = tool
                .description
                .as_ref()
                .map_err(|reason| Fault::invalid_input(&**reason))?;
            Payload::Tool {
                kind: Arc::clone(tool.kind.text.as_arc()),
                name: Arc::clone(tool.name.text.as_arc()),
                description: description.as_ref().map(|text| text.text.clone()),
                parameters: tool.parameters.clone(),
            }
        }
        Value::Call(_)
        | Value::DerivedCall(_)
        | Value::Span(_)
        | Value::Window(_)
        | Value::WindowIds(_) => {
            return Err(Fault::unsupported(
                "A model input of tool calls, spans or token windows",
                "send the messages or texts that hold them",
            ));
        }
        Value::Unreadable(reason) => return Err(Fault::invalid_input(&**reason)),
        Value::Refused(refusal) => return Err(Fault::refused(refusal)),
    })
}

/// The values of model input `value` its request sends one message each, in the order it sends
/// them: a message, a derived message, a text and an input item one each, a list its items' in
/// order, a null, missing or empty item none. This is the order [`payload`] keeps and a request's
/// messages flatten, so the `n`-th message a model reads back, such as a span's, is the `n`-th
/// value here (S-E-9).
///
/// # Errors
///
/// An unreadable or refused value, as [`payload`]; `unsupported` for a value that sends no
/// message.
pub fn sent_values(value: &Value, input: &Input, out: &mut Vec<Value>) -> Result<(), Fault> {
    match value {
        Value::List(items) => {
            for item in items.iter() {
                sent_values(item, input, out)?;
            }
        }
        Value::Null | Value::Missing => {}
        Value::Item(..) if empty_input_item(value, input) => {}
        Value::Message(_) | Value::Built(_) | Value::Text(_) | Value::Item(..) => {
            out.push(value.clone());
        }
        Value::Unreadable(reason) => return Err(Fault::invalid_input(&**reason)),
        Value::Refused(refusal) => return Err(Fault::refused(refusal)),
        _ => {
            return Err(Fault::unsupported(
                "A model input that is not messages",
                "pass the model messages or texts",
            ));
        }
    }
    Ok(())
}

/// Whether a readable input item supplies no message.
pub(crate) fn empty_input_item(value: &Value, input: &Input) -> bool {
    let Value::Item(section, index) = value else {
        return false;
    };
    matches!(input.sections.get(&**section), Some(Part::Present(data)) if item_contents(data, *index).next().is_none())
}

/// The content fields item `index` of `data` sends, each with its field, in the order the
/// section declares them: each the item holds as a nonempty text (S-A-32).
pub fn item_contents(
    data: &SectionData,
    index: usize,
) -> impl Iterator<Item = (&Arc<str>, &TextBytes)> {
    let item = &data.items[index];
    data.content.iter().filter_map(move |field| {
        item.iter().find_map(|(name, value)| match value {
            Json::String(text) if *name.text == **field && !text.text.is_empty() => {
                Some((field, &text.text))
            }
            _ => None,
        })
    })
}

fn item_payload(data: &SectionData, index: usize) -> Payload {
    let contents: Vec<_> = item_contents(data, index)
        .map(|(_, text)| text.clone())
        .collect();
    match contents.as_slice() {
        [] => Payload::Null,
        [content] => Payload::Message {
            role: Arc::clone(&data.role),
            content: content.clone(),
            links: None,
        },
        _ => Payload::Item {
            role: Arc::clone(&data.role),
            contents,
        },
    }
}
