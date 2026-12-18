// Copyright 2026 Cisco Systems, Inc. and its affiliates
// SPDX-License-Identifier: Apache-2.0

//! Bounded, literal operations for configured message text transforms.

use crate::foundation::failure_type::FailureType;
use std::sync::Arc;

use caseless::Caseless;

use crate::eval::value::TextBytes;
use crate::extension::python::length;
use crate::foundation::fault::Fault;
use crate::pattern::interrupt;
use crate::transform::origin::{Kind, Run};

/// One declared operation. Literal lengths are checked at configuration load.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Operation {
    /// Remove leading and trailing Unicode whitespace.
    Strip,
    /// Apply Unicode full case folding.
    Casefold,
    /// Replace disjoint, literal matches.
    Replace {
        /// A non-empty literal to find.
        old: String,
        /// Its replacement, possibly empty.
        new: String,
    },
    /// Insert text before the source.
    Prefix {
        /// The inserted text.
        text: String,
    },
    /// Insert text after the source.
    Suffix {
        /// The inserted text.
        text: String,
    },
}

/// An edit maps one intermediate result to the preceding text.
pub type Edit = (TextBytes, Vec<Run>);

const MAX_INPUT: usize = 1_000_000;
const MAX_OUTPUT: usize = 2_000_000;
const MAX_SEGMENTS: usize = 8_192;
const MAX_WORK: usize = 4_000_000;

/// Apply a declared plan without losing the intermediate range maps.
pub(super) fn apply(
    operations: &[Operation],
    source: &str,
    size: usize,
) -> Result<Arc<[Edit]>, Fault> {
    if size > MAX_INPUT {
        return Err(limit("input characters"));
    }
    let maximum = MAX_OUTPUT.min(size.saturating_mul(8).saturating_add(4096));
    let mut edits: Vec<Edit> = Vec::new();
    let mut work = 0;
    let mut current_size = size;
    for operation in operations {
        let text = edits.last().map_or(source, |edit| &*edit.0);
        work += current_size;
        if work > MAX_WORK {
            return Err(limit("character work"));
        }
        if let Some(fault) = interrupt::binding_watch()
            .as_deref()
            .and_then(crate::services::stop::StopView::stopped)
        {
            return Err(fault);
        }
        if let Some(edit) = edit(operation, text, current_size, maximum)? {
            current_size = edit.0.char_count();
            work += current_size + edit.1.len();
            if work > MAX_WORK {
                return Err(limit("character work"));
            }
            edits.push(edit);
        }
    }
    Ok(edits.into())
}

fn limit(what: &str) -> Fault {
    Fault::error(
        FailureType::SizeLimit,
        format!("Content transform exceeds its limit for {what}"),
    )
}

fn range(output: usize, width: usize, start: usize, end: usize, kind: Kind) -> Run {
    Run {
        out_start: output,
        out_end: output + width,
        source: 0,
        source_start: start,
        source_end: end,
        kind,
    }
}

fn edit(
    operation: &Operation,
    source: &str,
    size: usize,
    maximum: usize,
) -> Result<Option<Edit>, Fault> {
    match operation {
        Operation::Strip => {
            let text = source.trim();
            if text.len() == source.len() {
                return Ok(None);
            }
            let width = length(text);
            let start = source
                .chars()
                .take_while(|character| character.is_whitespace())
                .count();
            let runs = if width == 0 {
                Vec::new()
            } else {
                vec![range(0, width, start, start + width, Kind::Linear)]
            };
            Ok(Some((text.into(), runs)))
        }
        Operation::Casefold => casefold(source, maximum),
        Operation::Replace { old, new } => replace(source, old, new, maximum),
        Operation::Prefix { text } | Operation::Suffix { text } => {
            if text.is_empty() {
                return Ok(None);
            }
            let inserted = length(text);
            if size + inserted > maximum {
                return Err(limit("output characters"));
            }
            let prefix = matches!(operation, Operation::Prefix { .. });
            let output = if prefix {
                format!("{text}{source}")
            } else {
                format!("{source}{text}")
            };
            let runs = if size == 0 {
                Vec::new()
            } else {
                vec![range(
                    if prefix { inserted } else { 0 },
                    size,
                    0,
                    size,
                    Kind::Linear,
                )]
            };
            Ok(Some((output.into(), runs)))
        }
    }
}

struct Output {
    text: String,
    runs: Vec<Run>,
    width: usize,
    maximum: usize,
}

impl Output {
    fn new(maximum: usize) -> Self {
        Self {
            text: String::new(),
            runs: Vec::new(),
            width: 0,
            maximum,
        }
    }

    fn push(&mut self, text: &str, start: usize, end: usize, kind: Kind) -> Result<(), Fault> {
        let width = length(text);
        if width == 0 {
            return Ok(());
        }
        if self.width + width > self.maximum {
            return Err(limit("output characters"));
        }
        if let Some(last) = self.runs.last_mut().filter(|run| {
            run.kind == Kind::Linear && kind == Kind::Linear && run.source_end == start
        }) {
            last.out_end += width;
            last.source_end = end;
        } else {
            if self.runs.len() == MAX_SEGMENTS {
                return Err(limit("source ranges"));
            }
            self.runs.push(range(self.width, width, start, end, kind));
        }
        self.width += width;
        self.text.push_str(text);
        Ok(())
    }

    fn finish(self, source: &str) -> Option<Edit> {
        (self.text != source).then(|| (self.text.into(), self.runs))
    }
}

fn replace(source: &str, old: &str, new: &str, maximum: usize) -> Result<Option<Edit>, Fault> {
    let mut matches = source.match_indices(old).peekable();
    if old == new || matches.peek().is_none() {
        return Ok(None);
    }
    let mut output = Output::new(maximum);
    let mut byte = 0;
    let mut position = 0;
    let old_width = length(old);
    for (offset, _) in matches {
        let prefix = &source[byte..offset];
        let match_start = position + length(prefix);
        output.push(prefix, position, match_start, Kind::Linear)?;
        position = match_start + old_width;
        output.push(new, match_start, position, Kind::Whole)?;
        byte = offset + old.len();
        checkpoint(prefix.len() + old.len())?;
    }
    let suffix = &source[byte..];
    output.push(suffix, position, position + length(suffix), Kind::Linear)?;
    Ok(output.finish(source))
}

fn casefold(source: &str, maximum: usize) -> Result<Option<Edit>, Fault> {
    if source.is_ascii() {
        checkpoint(source.len())?;
        return Ok(source
            .bytes()
            .any(|byte| byte.is_ascii_uppercase())
            .then(|| {
                (
                    source.to_ascii_lowercase().into(),
                    vec![range(0, source.len(), 0, source.len(), Kind::Linear)],
                )
            }));
    }
    let mut output = Output::new(maximum);
    let mut folded = String::new();
    for (position, character) in source.chars().enumerate() {
        folded.clear();
        folded.extend(std::iter::once(character).default_case_fold());
        let kind = if length(&folded) == 1 {
            Kind::Linear
        } else {
            Kind::Whole
        };
        output.push(&folded, position, position + 1, kind)?;
        checkpoint(character.len_utf8())?;
    }
    Ok(output.finish(source))
}

fn checkpoint(bytes: usize) -> Result<(), Fault> {
    interrupt::scanned(bytes).map_err(|_| {
        interrupt::binding_watch()
            .as_deref()
            .and_then(crate::services::stop::StopView::stopped)
            .unwrap_or_else(|| {
                Fault::stop(
                    crate::foundation::fault::StopKind::RuleTimeout,
                    "Content transform interrupted",
                )
            })
    })
}
