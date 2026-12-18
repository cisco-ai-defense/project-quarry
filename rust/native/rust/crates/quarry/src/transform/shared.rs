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

//! The versioned, relative result of sharing one long transform input.

use crate::foundation::failure_type::FailureType;
use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::Deserialize;
use serde::Serialize;
use serde_json::Value;

use super::Applied;
use super::KeptKey;
use super::Transform;
use super::origin::Kind;
use super::origin::MAX_RUNS_PER_UNIT;
use super::origin::RawRun;
use super::origin::checked_map;
use crate::foundation::fault::Fault;
use crate::services::cache::Tier1;
use crate::services::call::CallKey;
use crate::services::shared;
use crate::services::shared::Tier;

const RUN_BYTES: usize = 6 * size_of::<u64>();

#[derive(Deserialize, Serialize)]
struct Changed {
    text: String,
    runs: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    copied: Vec<usize>,
}

pub(super) fn key((transform, text): KeptKey) -> CallKey {
    shared::key(b"transform/1", &[&transform, &text])
}

pub(super) fn read(
    transform: &Transform,
    input: &str,
    length: usize,
    key: CallKey,
    tier1: &Tier1,
    tier: &Tier,
) -> Result<Option<Arc<Applied>>, Fault> {
    if !tier1.rejected_shared(key) {
        let value = shared::read_frame(tier, key)
            .map_err(shared::TierError::into_fault)?
            .as_deref()
            .and_then(shared::decompressed::<Value>);
        if let Some(value) = value {
            match thaw(value, input, length) {
                Ok(applied) => return Ok(Some(Arc::new(applied))),
                Err(reason) => {
                    tier1.reject_shared(key);
                    return Err(Fault::error(
                        FailureType::InvalidOutput,
                        format!("Transform '{}' returned {reason}", transform.name),
                    ));
                }
            }
        }
    }
    Ok(None)
}

pub(super) fn write(
    input: &str,
    applied: &Applied,
    key: CallKey,
    tier1: &Tier1,
    tier: &Tier,
) -> Result<(), Fault> {
    let queued = match applied {
        Applied::Unchanged => shared::put(tier, key, &false),
        Applied::Changed { .. } => shared::put(tier, key, &freeze(input, applied)),
        Applied::Chain(_) => return Ok(()),
    }
    .map_err(crate::services::shared::TierError::into_fault)?;
    if queued {
        tier1.replace_shared(key);
    }
    Ok(())
}

fn freeze(input: &str, applied: &Applied) -> Changed {
    let Applied::Changed { text, runs } = applied else {
        unreachable!("only a changed output has a map");
    };
    let mut out = TextCursor::new(text);
    let mut source = TextCursor::new(input);
    let mut pieces = String::new();
    let mut copied = Vec::new();
    let mut map = Vec::with_capacity(runs.len() * RUN_BYTES);
    for (index, run) in runs.iter().enumerate() {
        let piece = out.slice(run.out_start, run.out_end);
        let original = source.slice(run.source_start, run.source_end);
        if run.kind == Kind::Linear && piece == original {
            copied.push(index);
        } else {
            pieces.push_str(piece);
        }
        for field in [
            run.out_start,
            run.out_end,
            run.source,
            run.source_start,
            run.source_end,
            usize::from(run.kind == Kind::Whole),
        ] {
            map.extend_from_slice(&(field as u64).to_le_bytes());
        }
    }
    Changed {
        text: pieces,
        runs: STANDARD.encode(map),
        copied,
    }
}

fn thaw(value: Value, input: &str, length: usize) -> Result<Applied, &'static str> {
    if value == Value::Bool(false) {
        return Ok(Applied::Unchanged);
    }
    let value: Changed =
        serde_json::from_value(value).map_err(|_| "an invalid cached transform result")?;
    let max_encoded = (MAX_RUNS_PER_UNIT * RUN_BYTES).div_ceil(3) * 4;
    if value.runs.len() > max_encoded {
        return Err("too many cached transform runs");
    }
    let map = STANDARD
        .decode(value.runs)
        .map_err(|_| "an invalid cached transform map")?;
    let (encoded, rest) = map.as_chunks::<RUN_BYTES>();
    if !rest.is_empty() {
        return Err("an incomplete cached transform map");
    }
    let rows = encoded.iter().map(run).collect::<Result<Vec<_>, _>>()?;
    let last = rows.last().map_or(0, |last| last.out_end);
    let checked = checked_map(last, length, Some(&rows))?;
    let mut source = (!value.copied.is_empty()).then(|| TextCursor::new(input));
    let mut copied = value.copied.into_iter().peekable();
    let mut output = String::new();
    let mut pieces = value.text.char_indices();
    let mut start = 0;
    for (index, row) in rows.iter().enumerate() {
        let count = row.out_end - row.out_start;
        if copied.next_if_eq(&index).is_some() {
            if row.whole || row.source_end - row.source_start != count {
                return Err("an unequal copied cached transform run");
            }
            let source = source.as_mut().expect("copied runs have source offsets");
            output.push_str(source.slice(row.source_start, row.source_end));
        } else {
            let Some((end, last)) = pieces.nth(count - 1) else {
                return Err("a cached transform run outside the stored text");
            };
            let end = end + last.len_utf8();
            output.push_str(&value.text[start..end]);
            start = end;
        }
    }
    if copied.next().is_some() || start != value.text.len() {
        return Err("a cached transform map that does not cover its stored text");
    }
    Ok(Applied::Changed {
        text: output.into(),
        runs: checked.into(),
    })
}

fn run(bytes: &[u8; RUN_BYTES]) -> Result<RawRun, &'static str> {
    let mut fields = [0; 6];
    for (field, word) in fields.iter_mut().zip(bytes.as_chunks::<8>().0) {
        *field = usize::try_from(u64::from_le_bytes(*word))
            .map_err(|_| "a cached transform offset outside the input")?;
    }
    let [out_start, out_end, source, source_start, source_end, kind] = fields;
    if source != 0 || kind > 1 {
        return Err("an invalid cached transform run source or kind");
    }
    Ok(RawRun {
        out_start,
        out_end,
        source_start,
        source_end,
        whole: kind == 1,
    })
}

struct TextCursor<'a> {
    text: &'a str,
    unicode: Option<std::str::CharIndices<'a>>,
    chars: usize,
    bytes: usize,
}

impl<'a> TextCursor<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            unicode: (!text.is_ascii()).then(|| text.char_indices()),
            chars: 0,
            bytes: 0,
        }
    }

    fn offset(&mut self, position: usize) -> usize {
        let Some(chars) = &mut self.unicode else {
            return position;
        };
        if position > self.chars {
            let (at, ch) = chars
                .nth(position - self.chars - 1)
                .expect("validated map offset");
            self.chars = position;
            self.bytes = at + ch.len_utf8();
        }
        self.bytes
    }

    fn slice(&mut self, start: usize, end: usize) -> &'a str {
        let start = self.offset(start);
        let end = self.offset(end);
        &self.text[start..end]
    }
}
