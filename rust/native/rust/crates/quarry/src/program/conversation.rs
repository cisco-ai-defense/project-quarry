// Copyright 2026 Cisco Systems, Inc. and its affiliates
// SPDX-License-Identifier: Apache-2.0

//! Conversation checks for converters and typed host messages.

use crate::eval::input::Admission;
use crate::services::conversation::{Limits, Part};
use crate::services::json::Json;

/// The first admission fault, optionally checking only the conversation structure.
#[must_use]
pub fn read_conversation_fault(
    value: &Json,
    structure_only: bool,
    max_nesting_depth: usize,
) -> Option<String> {
    let input = match admit_chat(
        value,
        &Limits {
            max_nesting_depth,
            ..Limits::default()
        },
    ) {
        Admission::Invalid(reason) => return Some(reason),
        Admission::Admitted(input) => input,
    };
    let chat = match input.chat {
        Part::Present(chat) => chat,
        Part::Invalid(reason) => return Some(reason),
        Part::Absent => return Some("the input carries no messages".to_owned()),
        Part::Failed(_) => unreachable!("no input adapter supplied part of the input"),
    };
    if structure_only {
        return chat.tools.as_ref().err().map(ToString::to_string);
    }
    let fault = |field: Result<(), &std::sync::Arc<str>>| field.err().map(ToString::to_string);
    for message in &chat.messages {
        let found = message
            .unreadable
            .as_ref()
            .map(ToString::to_string)
            .or_else(|| fault(message.role.as_ref().map(|_| ())))
            .or_else(|| fault(message.content.as_ref().map(|_| ())))
            .or_else(|| fault(message.refusal.as_ref().map(|_| ())))
            .or_else(|| fault(message.tool_call_id.as_ref().map(|_| ())));
        if found.is_some() {
            return found;
        }
    }
    for call in &chat.calls {
        let found = call
            .unreadable
            .as_ref()
            .map(ToString::to_string)
            .or_else(|| fault(call.id.as_ref().map(|_| ())))
            .or_else(|| fault(call.name.as_ref().map(|_| ())))
            .or_else(|| fault(call.raw_arguments.as_ref().map(|_| ())))
            .or_else(|| fault(call.response.as_ref().map(|_| ())))
            .or_else(|| fault(call.arguments(max_nesting_depth).as_ref().map(|_| ())));
        if found.is_some() {
            return found;
        }
    }
    match &chat.tools {
        Err(reason) => Some(reason.to_string()),
        Ok(tools) => tools
            .iter()
            .find_map(|tool| fault(tool.description.as_ref().map(|_| ()))),
    }
}

fn admit_chat(value: &Json, limits: &Limits) -> Admission {
    use crate::eval::input::admit;
    use crate::extension::input::Adapted;
    use crate::services::conversation::Reads;

    let reads = Reads {
        chat: true,
        tools: true,
        ..Reads::default()
    };
    // A converter's conversation is the whole input: no section, and no input adapter gave
    // part of it.
    admit(
        value,
        &reads,
        &std::collections::BTreeMap::new(),
        limits,
        &[],
        &Adapted::default(),
    )
}

/// Check the synthetic message used to project role and tool-call readability.
///
/// # Errors
///
/// Returns the admission error for a malformed conversation.
pub fn message_readability(
    value: &Json,
    count: usize,
) -> Result<(Option<String>, Vec<bool>), String> {
    let limits = Limits {
        max_total_size: None,
        ..Limits::default()
    };
    let input = match admit_chat(value, &limits) {
        Admission::Invalid(reason) => return Err(reason),
        Admission::Admitted(input) => input,
    };
    let chat = match input.chat {
        Part::Present(chat) => Ok(chat),
        Part::Invalid(reason) => Err(reason),
        Part::Absent => Err("the input carries no messages".to_owned()),
        Part::Failed(_) => unreachable!("no input adapter supplied part of the input"),
    }?;
    let message = chat
        .messages
        .first()
        .ok_or("the input carries no messages")?;
    let reason = message.unreadable.as_ref().map(|why| {
        why.strip_prefix("Message at index 0 ")
            .unwrap_or(why)
            .to_owned()
    });
    let faults = chat
        .calls
        .iter()
        .take(count)
        .map(|call| call.unreadable.is_some())
        .collect();
    Ok((reason, faults))
}

/// Search a host message with the rule language's regular expression dialect.
///
/// # Errors
///
/// Returns the dialect error for an invalid pattern.
pub fn regex_search(pattern: &str, text: &str, nocase: bool) -> Result<bool, String> {
    use crate::pattern::dialect;
    let regex = dialect::check(pattern)
        .and_then(|_| dialect::compile(pattern, nocase))
        .map_err(|error| error.message)?;
    Ok(regex.is_match(text))
}

/// Read a conversation file with the engine's file handling.
///
/// # Errors
///
/// Returns the underlying I/O failure.
pub fn read_bytes(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    crate::foundation::files::read_bytes(path)
}

/// A timed file read distinguishes decoding errors from JSON parse errors.
pub type FileInput = Result<Result<Json, crate::services::json::ParseError>, String>;

/// Decode and parse on the CPU pool, preserving invalid input priority at startup.
///
/// # Errors
///
/// Returns the pool startup failure for a decodable input.
pub fn parse_file(bytes: &[u8]) -> Result<(FileInput, crate::engine::Task), String> {
    use crate::engine::Task;
    use crate::foundation::files::decode;
    crate::services::root::on_pool(|| {
        Task::measure(|| decode(bytes).map(|text| Json::parse(text, false)))
    })
    .or_else(|startup| {
        let (decoded, timing) = Task::measure(|| decode(bytes));
        match decoded {
            Ok(_) => Err(startup),
            Err(reason) => Ok((Err(reason), timing)),
        }
    })
}
