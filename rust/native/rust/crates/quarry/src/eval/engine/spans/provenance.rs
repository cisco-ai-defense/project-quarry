// Copyright 2026 Cisco Systems, Inc. and its affiliates
// SPDX-License-Identifier: Apache-2.0

//! Original conversation coordinates for spans selected by a collection.

use std::sync::Arc;

use super::Run;
use crate::foundation::fault::Fault;
use crate::services::conversation::Message;
use crate::services::json::Json;
use crate::services::span::SourcePart;
use crate::services::span::SourceRange;
use crate::services::span::Span;
use crate::services::span::SpanProvenance;
use crate::services::value::Place;

/// Adjacent plain spans from one text share their projected message coordinates.
pub(super) type PlainOrigin = Option<(usize, usize, Arc<SpanProvenance>)>;

impl Run<'_> {
    pub(super) fn span_provenance(
        &self,
        span: &mut Arc<Span>,
        recent: &mut PlainOrigin,
    ) -> Result<(), Fault> {
        if span.source.is_some() {
            return Ok(());
        }
        let whole_messages = span.whole && span.field.is_empty();
        if !whole_messages
            && span.found.is_none()
            && let Some((start, end, origin)) = recent
            && (*start, *end) == (span.position, span.end_position)
        {
            Arc::make_mut(span).provenance = Some(Arc::clone(origin));
            return Ok(());
        }
        let chat = self.chat()?;
        let index = |event| {
            chat.messages
                .binary_search_by_key(&event, |message| message.event)
                .ok()
                .or_else(|| {
                    let call = chat
                        .calls
                        .binary_search_by_key(&event, |call| call.event)
                        .ok()?;
                    Some(chat.calls[call].message)
                })
        };
        let Some(message_index) = index(span.position) else {
            return Ok(());
        };
        let mut provenance = SpanProvenance {
            message_index,
            end_message_index: if span.position == span.end_position {
                message_index
            } else {
                index(span.end_position).unwrap_or(message_index)
            },
            ..SpanProvenance::default()
        };
        let span = Arc::make_mut(span);
        if let Some(found) = &mut span.found
            && let Some((origin, start, end)) = Arc::make_mut(found).origin.take()
        {
            let (mapped, unmapped, parts) = origin.provenance(start, end)?;
            for (place, low, high) in mapped {
                if let Place::Message(index) = *place {
                    ranges(
                        &chat.messages[index],
                        low,
                        high,
                        &mut provenance.source_ranges,
                    );
                }
            }
            provenance.source_unmapped = unmapped;
            provenance.source_parts = parts
                .into_iter()
                .map(|(message_index, part_index)| SourcePart {
                    message_index,
                    part_index,
                })
                .collect();
        }
        if whole_messages && span.found.is_none() {
            for (index, message) in chat.messages[message_index..=provenance.end_message_index]
                .iter()
                .enumerate()
            {
                if (index + 1).is_multiple_of(256) {
                    self.check_stop()?;
                }
                if let Some(parts) = &message.parts {
                    for (part_index, part) in parts.iter().enumerate() {
                        if (part_index + 1).is_multiple_of(256) {
                            self.check_stop()?;
                        }
                        if matches!(
                            part.get("type").and_then(Json::as_str),
                            Some("image_url" | "input_audio")
                        ) {
                            provenance.source_parts.push(SourcePart {
                                message_index: message.index,
                                part_index,
                            });
                        }
                    }
                }
            }
        }
        let origin = Arc::new(provenance);
        if !whole_messages && span.found.is_none() {
            *recent = Some((span.position, span.end_position, Arc::clone(&origin)));
        }
        span.provenance = Some(origin);
        Ok(())
    }
}

fn ranges(message: &Message, low: usize, high: usize, out: &mut Vec<SourceRange>) {
    let Some(parts) = &message.parts else {
        append(out, message.index, None, low, high);
        return;
    };
    let mut position = 0;
    for (part_index, part) in parts.iter().enumerate() {
        if part.get("type").and_then(Json::as_str) != Some("text") {
            continue;
        }
        let Some(Json::String(text)) = part.get("text") else {
            continue;
        };
        let length = text.text.char_count();
        if length == 0 {
            continue;
        }
        if message.space_text_parts && position > 0 {
            position += 1;
        }
        if position >= high {
            break;
        }
        let end = position + length;
        let start = low.max(position);
        let stop = high.min(end);
        if start < stop {
            append(
                out,
                message.index,
                Some(part_index),
                start - position,
                stop - position,
            );
        }
        position = end;
    }
}

fn append(out: &mut Vec<SourceRange>, index: usize, part: Option<usize>, start: usize, end: usize) {
    if start >= end {
        return;
    }
    if let Some(last) = out.last_mut()
        && last.message_index == index
        && last.part_index == part
        && last.start <= start
        && start <= last.end
    {
        last.end = last.end.max(end);
    } else {
        out.push(SourceRange {
            message_index: index,
            part_index: part,
            start,
            end,
        });
    }
}
