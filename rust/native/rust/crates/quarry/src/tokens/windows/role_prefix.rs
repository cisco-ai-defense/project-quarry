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

//! Role headers for end-anchored token windows.

use super::{
    Arc, CandidateEncoding, KeyHasher, LocalTokenizer, Points, TokenError, TokenWindowing, cache,
    encode_all, text_digest,
};
use crate::template::segments::SegmentMap;

const HEADERS: [&str; 2] = ["user:", "assistant:"];

#[derive(Clone, Copy)]
pub(crate) struct RolePrefixInput<'a> {
    pub(crate) map: &'a SegmentMap,
    pub(crate) header_identity: Option<cache::Key>,
    /// Unversioned headers are local to this loaded windowing, like Python's adapter scope.
    pub(crate) header_scope: Option<&'a Arc<str>>,
}

impl RolePrefixInput<'_> {
    pub(super) fn digest(self, text: &str) -> cache::Key {
        let mut hash = KeyHasher::new();
        for &(_, byte) in &self.map.messages {
            hash.update((byte as u64).to_le_bytes());
            // A cut can start inside a message whose role lies before the cache key's suffix.
            hash.update([u8::from(text[byte..].starts_with("assistant: "))]);
        }
        hash.finish()
    }
}

/// Each window refers to one of two encoded headers, prepended without source positions.
#[derive(Debug)]
pub(super) struct Prefixes {
    headers: [Vec<u32>; 2],
    roles: Vec<Option<usize>>,
    digest: cache::Key,
}

impl Prefixes {
    fn new(headers: [Vec<u32>; 2], roles: Vec<Option<usize>>) -> Self {
        let mut hash = KeyHasher::new();
        for header in &headers {
            hash.update((header.len() as u64).to_le_bytes());
            for &id in header {
                hash.update(id.to_le_bytes());
            }
        }
        for role in &roles {
            hash.update([role.map_or(0, |role| if role == 0 { 1 } else { 2 })]);
        }
        Self {
            headers,
            roles,
            digest: hash.finish(),
        }
    }

    pub(super) fn at(&self, index: usize) -> &[u32] {
        self.roles[index].map_or(&[], |role| &self.headers[role])
    }

    pub(super) fn digest(&self) -> cache::Key {
        self.digest
    }

    pub(super) fn heap_bytes(&self) -> u64 {
        use crate::foundation::vec_bytes;
        vec_bytes(&self.roles) + self.headers.iter().map(vec_bytes).sum::<u64>()
    }
}

/// Keep the plain cut's window ends. Every window away from the head reserves space for
/// the starting message's role header and BOS, then starts at the earliest content that fits.
pub(super) fn apply_role_prefix(
    tokenizer: &Arc<LocalTokenizer>,
    points: &Points<'_>,
    input: RolePrefixInput<'_>,
    windowing: TokenWindowing,
    (cut, dropped, encoded): (usize, usize, &CandidateEncoding),
    ranges: &mut [(usize, usize)],
) -> Result<Option<Prefixes>, TokenError> {
    let length = encoded.len();
    let head_intact = cut == 0 && dropped == 0;
    if ranges.is_empty() || (head_intact && length <= windowing.size) {
        // This exit must precede both the header encodes and all message counts.
        return Ok(None);
    }
    let headers = role_headers(tokenizer, input)?;
    let longest = headers.iter().map(Vec::len).max().expect("two headers");
    if windowing.size <= longest || windowing.overlap < longest {
        return Err(TokenError::configuration(format!(
            "windows role_prefix: size {} and overlap {} must hold the {longest}-token role prefix (<bos> and the longest role header)",
            windowing.size, windowing.overlap,
        )));
    }
    if encoded.first_id() != headers[0].first().copied() {
        return Err(TokenError::configuration(
            "windows role_prefix: the encoding of the input does not start with <bos>",
        ));
    }
    let earliest = dropped.max(ranges[0].1.saturating_sub(windowing.size - 1));
    let starts = message_starts(
        tokenizer,
        points,
        input.map,
        &headers,
        (cut, length, earliest),
    )?;
    let roles = ranges
        .iter_mut()
        .map(|(start, end)| {
            if head_intact && *start == 0 {
                return None;
            }
            let (content, role) = window_start(*end, dropped, windowing.size, &starts, &headers);
            *start = content;
            Some(role)
        })
        .collect();
    Ok(Some(Prefixes::new(headers, roles)))
}

struct ScopedHeaders {
    // Keep the allocation identifying the loaded windowing live while its entry is cached.
    scope: Arc<str>,
    ids: [Vec<u32>; 2],
}

fn role_headers(
    tokenizer: &Arc<LocalTokenizer>,
    input: RolePrefixInput<'_>,
) -> Result<[Vec<u32>; 2], TokenError> {
    let Some(scope) = input
        .header_scope
        .filter(|_| input.header_identity.is_none())
    else {
        return encode_headers(tokenizer, input.header_identity);
    };
    let address = Arc::as_ptr(scope).cast::<()>() as usize;
    let key = cache::key("scoped-role-headers-v1", [0; 32], &[&address.to_le_bytes()]);
    if let Some(headers) = cache::cut::<ScopedHeaders>(&key) {
        return Ok(headers.ids.clone());
    }
    let ids = encode_headers(tokenizer, None)?;
    let kept = ScopedHeaders {
        scope: Arc::clone(scope),
        ids: ids.clone(),
    };
    cache::store_cut_sized(&key, Arc::new(kept), |kept| {
        let bytes = kept.ids.iter().map(crate::foundation::vec_bytes).sum();
        let shared = crate::services::cache::SharedAllocation::Scope(Arc::clone(&kept.scope));
        (bytes, vec![shared])
    });
    Ok(ids)
}

fn encode_headers(
    tokenizer: &Arc<LocalTokenizer>,
    identity: Option<cache::Key>,
) -> Result<[Vec<u32>; 2], TokenError> {
    let mut points = Points::new("");
    points.host_identity = identity;
    let encoded = encode_all(tokenizer, &points, &HEADERS, None)?.0;
    let valid = |index: usize| {
        let encoding = &encoded[index];
        encoding.offsets.first() == Some(&(0, 0))
            && encoding.offsets[1..]
                .iter()
                .all(|&(start, end)| start != 0 || end != 0)
            && encoding.ids.first() == encoded[0].ids.first()
    };
    if !valid(0) || !valid(1) {
        return Err(TokenError::configuration(
            "windows role_prefix needs a tokenizer that adds only a leading special token (<bos>)",
        ));
    }
    let mut encoded = encoded.into_iter();
    Ok(std::array::from_fn(|_| {
        encoded
            .next()
            .expect("both headers were encoded")
            .ids
            .clone()
    }))
}

#[derive(Clone, Copy)]
struct MessageStart {
    role: usize,
    header: usize,
    content: usize,
}

fn role_at(text: &str, byte: usize) -> Result<usize, TokenError> {
    let tail = &text[byte..];
    if tail.starts_with("user: ") {
        Ok(0)
    } else if tail.starts_with("assistant: ") {
        Ok(1)
    } else {
        Err(TokenError::configuration(
            "windows role_prefix: a rendered message does not start with a user or assistant role header",
        ))
    }
}

fn count(tokenizer: &LocalTokenizer, points: &Points<'_>, text: &str) -> Result<usize, TokenError> {
    match tokenizer.host_answers() {
        Some(answers) if points.host_ids => points.count_ids(answers, text),
        Some(answers) => points
            .encode_host(answers, text)
            .map(|encoding| encoding.ids.len()),
        None => tokenizer
            .special_count_with_digest(text, true, || text_digest(text))
            .map(super::super::waited),
    }
}

/// Count from the shorter side of each boundary. The tokenizer separates newline runs separately,
/// so the next message starts at the sum of the preceding tokens and the leading BOS.
fn message_starts(
    tokenizer: &LocalTokenizer,
    points: &Points<'_>,
    map: &SegmentMap,
    headers: &[Vec<u32>; 2],
    (cut, length, earliest): (usize, usize, usize),
) -> Result<Vec<MessageStart>, TokenError> {
    let messages = &map.messages;
    if messages.is_empty() {
        return Err(TokenError::configuration(
            "windows role_prefix needs message starts",
        ));
    }
    let cut_byte = points.byte(cut);
    let first = messages
        .partition_point(|&(_, at)| at <= cut_byte)
        .saturating_sub(1);
    let mut starts = Vec::new();
    let mut next_byte = points.text.len();
    let mut next_point = points.len();
    let mut next_header = length;
    for &(_, at) in messages[first + 1..].iter().rev() {
        let role = role_at(points.text, at)?;
        let suffix_points = map.text_chars_between(points.text, at, next_byte);
        let point = next_point - suffix_points;
        let header = if point - cut <= suffix_points {
            count(tokenizer, points, points.slice_bytes(cut_byte, at))?
        } else {
            let suffix = count(tokenizer, points, points.slice_bytes(at, next_byte))?;
            next_header
                .checked_sub(suffix.saturating_sub(1))
                .ok_or_else(|| {
                    TokenError::new(
                        "invalid_output",
                        "a message boundary is outside the encoded input",
                    )
                })?
        };
        if header == 0 || header >= next_header {
            return Err(TokenError::new(
                "invalid_output",
                "a role-prefixed message boundary is outside the encoded input",
            ));
        }
        starts.push(MessageStart {
            role,
            header,
            content: header + headers[role].len() - 1,
        });
        if header <= earliest {
            break;
        }
        next_byte = at;
        next_point = point;
        next_header = header;
    }
    if starts.last().is_none_or(|start| start.header > earliest) {
        let byte = messages[first].1;
        let role = role_at(points.text, byte)?;
        let inside = cut_byte > byte;
        starts.push(MessageStart {
            role,
            header: usize::from(!inside || headers[role].len() == 1),
            content: if inside { 1 } else { headers[role].len() },
        });
    }
    starts.reverse();
    Ok(starts)
}

fn window_start(
    end: usize,
    dropped: usize,
    size: usize,
    starts: &[MessageStart],
    headers: &[Vec<u32>; 2],
) -> (usize, usize) {
    let mut start = dropped
        .max(end.saturating_sub(size - 1))
        .max(starts[0].header);
    loop {
        let message = starts[starts.partition_point(|message| message.header <= start) - 1];
        let content = start
            .max(message.content)
            .max(end.saturating_sub(size - headers[message.role].len()));
        if content == start {
            return (start.min(end), message.role);
        }
        start = content;
    }
}
