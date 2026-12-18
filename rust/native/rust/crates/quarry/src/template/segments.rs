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

//! Segment maps (S-E-35, S-E-36): the provenance of a text rendering. Segments tile the
//! rendering's UTF-8 bytes in order; each says whether its bytes copy a message's text, escape
//! it as JSON, carry a media part, or were added by the builder. A builder template marks where
//! each segment starts with `seg_copied(i, p)`, `seg_synthetic(label)` and `seg_message(i)`
//! (the start of message `i`'s rendering), written at the template's top level as the message
//! markers are; the `orjson_mapped` filter marks the escaped text and media inside the JSON of
//! one message.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

/// What a segment's bytes are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SegmentKind {
    /// The source's UTF-8 bytes, equal to them.
    Copied(Source),
    /// The source escaped as JSON: each source code point is its whole escape sequence.
    Escaped(Source),
    /// A media part, or its data URL text in a JSON rendering: placed as the whole part.
    Media {
        /// The input message.
        message: usize,
        /// The part of its content.
        part: usize,
    },
    /// Bytes the builder adds (`separator`, `role_prefix`, `json_syntax`, `template`, ...).
    Synthetic(&'static str),
}

/// The text a copied or escaped segment holds: a range of one text part of an input message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    /// The input message.
    pub message: usize,
    /// The part of its content; 0 for a string content.
    pub part: usize,
    /// The code-point range of that part's text.
    pub start: usize,
    /// End of the range.
    pub end: usize,
    /// Where the part's text starts in the message's text (its text parts joined, S-E-33).
    pub offset: usize,
}

/// One segment: its byte range in the rendering and what the bytes are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    /// First byte.
    pub start: usize,
    /// End byte.
    pub end: usize,
    /// What the bytes are.
    pub kind: SegmentKind,
}

/// A place a range of the rendering maps to (S-E-36).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// A code-point range of an input message's text (its text parts joined).
    Text {
        /// The input message.
        message: usize,
        /// First code point.
        start: usize,
        /// End code point.
        end: usize,
    },
    /// A whole media part, for a range inside it (precision `enclosing`).
    Part {
        /// The input message.
        message: usize,
        /// The part of its content.
        part: usize,
    },
}

/// A run of a rendering's code points that holds one input message's text: its range in the
/// rendering, the message, the code-point range of the message's text (its text parts joined,
/// S-E-33) it holds, and whether each code point is written as itself (an escape sequence is
/// not, and stands for its whole source code point).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextRun {
    /// The range in the rendering, in code points.
    pub out: (usize, usize),
    /// The input message.
    pub message: usize,
    /// The range of the message's text.
    pub source: (usize, usize),
    /// Whether the run copies its source code point for code point.
    pub exact: bool,
}

/// A segment's start a template marks.
#[derive(Clone, Debug)]
pub(crate) enum Mark {
    Copied { message: usize, part: usize },
    Escaped { message: usize, part: usize },
    Media { message: usize, part: usize },
    Synthetic(&'static str),
    Message(usize),
}

/// The labels a template may give synthetic bytes (S-E-35).
pub(crate) fn label(name: &str) -> Option<&'static str> {
    [
        "separator",
        "role_prefix",
        "boundary",
        "json_syntax",
        "template",
        "quote",
    ]
    .into_iter()
    .find(|l| *l == name)
}

/// The segment map of a text rendering, and where each rendered message starts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SegmentMap {
    /// The segments, tiling the rendering's bytes in order; none is empty.
    pub segments: Vec<Segment>,
    /// Each rendered message's index and the byte its rendering starts at, in order, when the
    /// builder renders messages one after another (the join builders); empty otherwise.
    pub messages: Vec<(usize, usize)>,
}

/// The byte ranges of the source code points a JSON-escaped text holds, in order, read as
/// they are needed: counting them allocates nothing.
struct EscapeUnits<'e> {
    escaped: &'e str,
    at: usize,
}

impl Iterator for EscapeUnits<'_> {
    type Item = (usize, usize);

    fn next(&mut self) -> Option<(usize, usize)> {
        let (escaped, bytes) = (self.escaped, self.escaped.as_bytes());
        let start = self.at;
        if start >= bytes.len() {
            return None;
        }
        let mut at = start;
        if bytes[at] == b'\\' {
            at += if bytes.get(at + 1) == Some(&b'u') {
                6
            } else {
                2
            };
            // A high surrogate's escape and the low one after it are one code point.
            let high = escaped
                .get(start + 2..start + 6)
                .and_then(|h| u16::from_str_radix(h, 16).ok())
                .is_some_and(|unit| (0xD800..0xDC00).contains(&unit));
            if bytes.get(start + 1) == Some(&b'u') && high && escaped.get(at..at + 2) == Some("\\u")
            {
                at += 6;
            }
        } else {
            at += escaped[at..].chars().next().map_or(1, char::len_utf8);
        }
        self.at = at.min(bytes.len());
        Some((start, self.at))
    }
}

/// The byte ranges of an escaped segment's source code points.
type Units = Vec<(usize, usize)>;

fn escape_units(escaped: &str) -> EscapeUnits<'_> {
    EscapeUnits { escaped, at: 0 }
}

impl SegmentMap {
    /// The map of the rendering `text` from the marks its template wrote, each at the byte
    /// offset it was written at: each segment runs to the next mark, bytes before the first
    /// are `template`, and empty segments are left out.
    pub(crate) fn from_marks(text: &str, marks: &[(usize, Mark)]) -> SegmentMap {
        let mut map = SegmentMap::default();
        // Each message's next text part starts where its last one ended in its text.
        let mut offsets: HashMap<usize, usize> = HashMap::new();
        let mut source = |message: usize, part: usize, length: usize| {
            let offset = offsets.entry(message).or_insert(0);
            let found = Source {
                message,
                part,
                start: 0,
                end: length,
                offset: *offset,
            };
            *offset += length;
            found
        };
        let mut starts: Vec<(usize, &Mark)> = Vec::new();
        for (at, mark) in marks {
            match mark {
                Mark::Message(index) => map.messages.push((*index, *at)),
                other => starts.push((*at, other)),
            }
        }
        let first = starts.first().map_or(text.len(), |s| s.0);
        let mut push = |start: usize, end: usize, kind: SegmentKind| {
            if end > start {
                map.segments.push(Segment { start, end, kind });
            }
        };
        push(0, first, SegmentKind::Synthetic("template"));
        for (n, &(start, mark)) in starts.iter().enumerate() {
            let end = starts.get(n + 1).map_or(text.len(), |s| s.0);
            let bytes = &text[start..end];
            let kind = match *mark {
                Mark::Copied { message, part } => {
                    let length = if bytes.is_ascii() {
                        bytes.len()
                    } else {
                        bytes.chars().count()
                    };
                    SegmentKind::Copied(source(message, part, length))
                }
                Mark::Escaped { message, part } => {
                    SegmentKind::Escaped(source(message, part, escape_units(bytes).count()))
                }
                Mark::Media { message, part } => SegmentKind::Media { message, part },
                Mark::Synthetic(label) => SegmentKind::Synthetic(label),
                Mark::Message(_) => continue,
            };
            push(start, end, kind);
        }
        map
    }

    pub(crate) fn text_chars(&self, text: &str) -> usize {
        Self::segment_chars(&self.segments, text)
    }

    /// Count the code points between two segment boundaries.
    pub(crate) fn text_chars_between(&self, text: &str, start: usize, end: usize) -> usize {
        let first = self
            .segments
            .partition_point(|segment| segment.end <= start);
        let last = self.segments[first..].partition_point(|segment| segment.start < end);
        Self::segment_chars(&self.segments[first..first + last], text)
    }

    fn segment_chars(segments: &[Segment], text: &str) -> usize {
        segments
            .iter()
            .map(|segment| match segment.kind {
                SegmentKind::Copied(source) => source.end - source.start,
                _ => text[segment.start..segment.end].chars().count(),
            })
            .sum()
    }

    /// Where the rendering of the messages before the last rendered one ends, in bytes, when
    /// it is an exact prefix of this rendering (the join builders, S-E-58): the start of the
    /// separator before the last rendered message, or 0 when it is the only one. None for a
    /// rendering that does not render its messages one after another (JSON).
    #[must_use]
    pub fn context_end(&self) -> Option<usize> {
        let &(_, last) = self.messages.last()?;
        if self.messages.len() == 1 {
            return Some(0);
        }
        // The bytes between the message before and the last one are its separator.
        Some(
            self.segments
                .iter()
                .rev()
                .find(|s| s.end <= last && s.kind == SegmentKind::Synthetic("separator"))
                .filter(|s| s.end == last)
                .map_or(last, |s| s.start),
        )
    }

    /// Where the rendering of the input messages from `message` on starts, in bytes: the start
    /// of the first rendered message at or after it, or the rendering's end when none is
    /// rendered; None for a rendering that does not mark its messages (JSON).
    #[must_use]
    pub fn rendered_from(&self, message: usize, length: usize) -> Option<usize> {
        if self.messages.is_empty() {
            return None;
        }
        Some(
            self.messages
                .iter()
                .find(|(index, _)| *index >= message)
                .map_or(length, |(_, at)| *at),
        )
    }

    /// The places the byte range `[start, end)` of the rendering `text` maps to (S-E-36), as
    /// [`Placer::place`] finds them. Placing many ranges of one rendering is cheaper with one
    /// [`Placer`].
    #[must_use]
    pub fn place(&self, text: &str, start: usize, end: usize) -> Vec<Place> {
        self.placer(text).place(start, end)
    }

    /// The code-point runs of the rendering `text` that hold input messages' text, in order
    /// (S-E-36): a copied segment is one exact run; an escaped segment is an exact run for each
    /// stretch of code points written as themselves and an inexact one for each escape sequence,
    /// which stands for its whole source code point. Media and synthetic segments hold no text
    /// run.
    /// Report media ranges while building the text runs from the same byte offsets.
    pub(crate) fn text_runs_with_media(
        &self,
        text: &str,
        mut media: impl FnMut((usize, usize), usize, usize),
    ) -> Vec<TextRun> {
        let mut runs: Vec<TextRun> = Vec::new();
        let mut at = 0;
        for segment in &self.segments {
            let bytes = &text[segment.start..segment.end];
            let length = bytes.chars().count();
            match &segment.kind {
                SegmentKind::Copied(source) => runs.push(TextRun {
                    out: (at, at + length),
                    message: source.message,
                    source: (
                        source.offset + source.start,
                        source.offset + source.start + length,
                    ),
                    exact: true,
                }),
                SegmentKind::Escaped(source) => {
                    let mut out = at;
                    let first = source.offset + source.start;
                    for (point, (low, high)) in (first..).zip(escape_units(bytes)) {
                        let unit = &bytes[low..high];
                        let width = unit.chars().count();
                        let plain = !unit.starts_with('\\');
                        match runs.last_mut() {
                            Some(last)
                                if plain
                                    && last.exact
                                    && last.message == source.message
                                    && last.out.1 == out
                                    && last.source.1 == point =>
                            {
                                last.out.1 += 1;
                                last.source.1 += 1;
                            }
                            _ => runs.push(TextRun {
                                out: (out, out + width),
                                message: source.message,
                                source: (point, point + 1),
                                exact: plain,
                            }),
                        }
                        out += width;
                    }
                }
                SegmentKind::Media { message, part } => media((at, at + length), *message, *part),
                SegmentKind::Synthetic(_) => {}
            }
            at += length;
        }
        runs
    }

    /// A placer of ranges of the rendering `text`, which indexes each escaped segment once, the
    /// first time a range reaches it, and counts a copied segment's code points on from where
    /// the range before left off, so ranges placed in order count each segment once.
    #[must_use]
    pub fn placer<'m, 't>(&'m self, text: &'t str) -> Placer<'m, 't> {
        Placer {
            map: self,
            text,
            units: RefCell::new(HashMap::new()),
            cursor: Cell::new((usize::MAX, 0, 0)),
        }
    }
}

/// Places ranges of one rendering (S-E-36), sharing each escaped segment's index of its source
/// code points across the ranges it places.
pub struct Placer<'m, 't> {
    map: &'m SegmentMap,
    text: &'t str,
    /// Per escaped segment, by its index, the byte ranges of its source code points.
    units: RefCell<HashMap<usize, Rc<Units>>>,
    /// Where the last range placed in a copied segment left off: the segment's index, a byte of
    /// the rendering, and the code points from the segment's start to it.
    cursor: Cell<(usize, usize, usize)>,
}

impl Placer<'_, '_> {
    fn units(&self, index: usize, segment: &Segment) -> Rc<Units> {
        if let Some(found) = self.units.borrow().get(&index) {
            return found.clone();
        }
        let units: Rc<Units> =
            Rc::new(escape_units(&self.text[segment.start..segment.end]).collect());
        self.units.borrow_mut().insert(index, units.clone());
        units
    }

    /// The code points of copied segment `index`, which starts at byte `from`, before byte
    /// `to`: counted from where the last range in the segment left off.
    fn points(&self, index: usize, from: usize, to: usize) -> usize {
        let (at, byte, points) = self.cursor.get();
        // Back from the cursor when that is the shorter count, as for overlapping ranges.
        let points = if at == index && byte <= to {
            points + self.text[byte..to].chars().count()
        } else if at == index && to - from > byte - to {
            points - self.text[to..byte].chars().count()
        } else {
            self.text[from..to].chars().count()
        };
        self.cursor.set((index, to, points));
        points
    }

    /// The places the byte range `[start, end)` maps to: the union of the source ranges of the
    /// copied, escaped and media segments it overlaps, in order. A range that starts or ends
    /// inside a code point takes that whole code point: inside an escape sequence, its whole
    /// source code point; inside a copied character, the whole character. One inside a media
    /// segment takes the whole part. An empty range, and one over only synthetic bytes, places
    /// nothing.
    #[must_use]
    pub fn place(&self, start: usize, end: usize) -> Vec<Place> {
        let text = self.text;
        let end = end.min(text.len());
        let mut places: Vec<Place> = Vec::new();
        if start >= end {
            return places;
        }
        let segments = &self.map.segments;
        let first = segments.partition_point(|s| s.end <= start);
        for (index, segment) in segments.iter().enumerate().skip(first) {
            if segment.start >= end {
                break;
            }
            let low = start.max(segment.start);
            let high = end.min(segment.end);
            let (source, a, b) = match &segment.kind {
                SegmentKind::Copied(source) => {
                    let low = text.floor_char_boundary(low).max(segment.start);
                    let high = text.ceil_char_boundary(high).min(segment.end);
                    let a = self.points(index, segment.start, low);
                    (source, a, a + text[low..high].chars().count())
                }
                SegmentKind::Escaped(source) => {
                    let units = self.units(index, segment);
                    let (low, high) = (low - segment.start, high - segment.start);
                    let a = units.partition_point(|u| u.1 <= low);
                    (source, a, units.partition_point(|u| u.0 < high))
                }
                SegmentKind::Media { message, part } => {
                    places.push(Place::Part {
                        message: *message,
                        part: *part,
                    });
                    continue;
                }
                SegmentKind::Synthetic(_) => continue,
            };
            if a == b {
                continue;
            }
            let (a, b) = (
                source.offset + source.start + a,
                source.offset + source.start + b,
            );
            match places.last_mut() {
                Some(Place::Text {
                    message,
                    end: last_end,
                    ..
                }) if *message == source.message && *last_end >= a => {
                    *last_end = (*last_end).max(b);
                }
                _ => places.push(Place::Text {
                    message: source.message,
                    start: a,
                    end: b,
                }),
            }
        }
        places
    }
}
