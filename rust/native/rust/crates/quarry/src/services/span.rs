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

//! Spans and their source provenance.

use std::sync::Arc;

use crate::foundation::span::{InputText, Precision, Score};
use crate::transform::origin::Located;

/// A span (S-A-21, S-G-18): a place of the conversation and a code-point range in its text.
#[derive(Clone, Debug)]
pub struct Span {
    /// The event position of the text's item (S-D-27).
    pub position: usize,
    /// The field: `""` for a message's text, `raw_arguments`, or `arguments.<path>`.
    pub field: Arc<str>,
    /// The start.
    pub start: usize,
    /// The end.
    pub end: usize,
    /// A model's score.
    pub score: Option<Score>,
    /// The end's position, for a span across texts.
    pub end_position: usize,
    /// The end's field.
    pub end_field: Arc<str>,
    /// How the offsets were placed.
    pub precision: Precision,
    /// A model's label.
    pub label: Option<Arc<str>>,
    /// The input item of input-section text.
    pub source: Option<Arc<InputText>>,
    /// The field's rank among its item's texts, for conversation order: a message's text
    /// first, then its calls' argument values in the order the call writes them.
    pub(crate) rank: usize,
    /// The end field's rank among its item's texts, as `rank` ranks the start's.
    pub(crate) end_rank: usize,
    /// The place of a whole message or call, which covers every text of its event
    /// (`inside`), whatever field a span inside it names.
    pub(crate) whole: bool,
    /// For a span found in a made text: where (S-G-18's `found_in`).
    pub(crate) found: Option<Arc<FoundIn>>,
    /// The producer's rendered input prefix cut before it found this span.
    pub(crate) chars_dropped: usize,
    /// For an inexact span found in a made text: the offsets that tell it apart from other
    /// matches placed at the same range, an exact end read as 0 for a start and the maximum
    /// for an end (S-G-18).
    pub(crate) compared: Option<(usize, usize)>,
    pub(crate) provenance: Option<Arc<SpanProvenance>>,
}

/// The place of a span in a made text and the source offsets an extraction can use.
#[derive(Clone, Debug)]
pub(crate) struct FoundIn {
    pub(crate) identity: [u8; 32],
    pub(crate) message_index: usize,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) sources: Option<FoundSources>,
    pub(crate) origin: Option<(Arc<crate::transform::origin::Derived>, usize, usize)>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SpanProvenance {
    pub(crate) message_index: usize,
    pub(crate) end_message_index: usize,
    pub(crate) source_ranges: Vec<SourceRange>,
    pub(crate) source_unmapped: bool,
    pub(crate) source_parts: Vec<SourcePart>,
}

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct SourceRange {
    pub(crate) message_index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) part_index: Option<usize>,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct SourcePart {
    pub(crate) message_index: usize,
    pub(crate) part_index: usize,
}

#[derive(Clone, Debug)]
pub(crate) enum FoundSource {
    At(Option<Located>),
    Derived([u8; 32]),
}

#[derive(Clone, Debug)]
pub(crate) struct FoundSources {
    pub(crate) first: FoundSource,
    pub(crate) start: usize,
    pub(crate) last: Option<FoundSource>,
    pub(crate) end: usize,
    pub(crate) derived: Vec<(usize, [u8; 32])>,
}
