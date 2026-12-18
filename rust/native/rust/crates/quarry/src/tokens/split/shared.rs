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

//! Shared split plans with validation against the reading conversation.

use std::collections::HashMap;
use std::sync::Arc;

use super::{Anchor, CountSource, CutKeep, Measure, Piece, Read, RequestForm, Split, Splitter};
use super::{TokenError, cache, slice};
use crate::services::cache::Lifetime;
use crate::services::cache::Tier1Key;
use crate::services::cache::Tier1Value;
use crate::services::call::CallKey;
use crate::services::shared;
use crate::services::shared::Tier;

#[derive(serde::Serialize, serde::Deserialize)]
struct WirePlan {
    ranges: Vec<[usize; 2]>,
    remainder: Option<usize>,
}

pub(super) struct SharedWirePlan {
    tier: Tier,
    key: CallKey,
    full_key: Option<CallKey>,
    message: usize,
    length: usize,
    anchor: Anchor,
    read: Read,
    overlap: usize,
}

impl SharedWirePlan {
    pub(super) fn selection(&self, requested: Read) -> Read {
        if self.read == Read::All {
            requested
        } else {
            Read::All
        }
    }

    pub(super) fn for_split(
        splitter: &Splitter<'_>,
        read: Read,
        last: usize,
    ) -> Result<Option<Self>, TokenError> {
        let Some(tier) = cache::active_shared() else {
            return Ok(None);
        };
        let Measure::Remote(CountSource::Host, counter, RequestForm::Wire, _) = splitter.measure
        else {
            return Ok(None);
        };
        let Some(tokenizer) = counter.shared_split_identity() else {
            return Ok(None);
        };
        if !splitter.context.is_empty() {
            return Ok(None);
        }
        let n = splitter.messages.len();
        let settings = splitter.settings;
        let (message, planned, selected) = match (settings.anchor, read) {
            (Anchor::Start, Read::Oldest(k)) => (0, read, k),
            (Anchor::End, Read::Newest(k)) => (last, read, k),
            // The opposite end has no bounded path. It computes the whole split, then slices.
            (Anchor::Start | Anchor::End, _) if n == 1 => (last, Read::All, 0),
            _ => return Ok(None),
        };
        let source = splitter.load(message)?;
        if !source.cuttable || source.text.len() < 65_536 {
            return Ok(None);
        }
        let length = splitter.whole(message)?.end;
        if length < 65_536 {
            return Ok(None);
        }
        let arguments = [
            settings.limit,
            settings.overlap,
            settings.anchor as usize,
            settings.cut_keep as usize,
        ]
        .map(|value| (value as u64).to_le_bytes());
        let mut parts: Vec<&[u8]> = vec![tokenizer];
        parts.extend(arguments.iter().map(|value| &value[..]));
        let selected = (selected as u64).to_le_bytes();
        let position = parts.len();
        parts.push(&selected);
        splitter.identity(message, &mut parts)?;
        let key = shared::key(b"wire-split-plan/3", &parts);
        let full_key = if n == 1 && planned != Read::All {
            parts[position] = &[0; 8];
            Some(shared::key(b"wire-split-plan/3", &parts))
        } else {
            None
        };
        Ok(Some(Self {
            tier,
            key,
            full_key,
            message,
            length,
            anchor: settings.anchor,
            read: planned,
            overlap: settings.overlap,
        }))
    }

    pub(super) fn get(&self, splitter: &Splitter<'_>) -> Result<Option<Split>, TokenError> {
        cache::shared_plan_fault(self.key)?;
        if let Some(full) = self.full_key
            && let Some(plan) =
                cache::cut::<WirePlan>(&full.0[5..].try_into().expect("fixed key digest length"))
        {
            let complete = Self {
                tier: Arc::clone(&self.tier),
                key: full,
                full_key: None,
                message: self.message,
                length: self.length,
                anchor: self.anchor,
                read: Read::All,
                overlap: self.overlap,
            };
            let mut split = complete.validate(&plan)?;
            split.chunks = slice(split.chunks, self.read);
            return Ok(Some(split));
        }
        let raw_key = self.key.0[5..].try_into().expect("fixed key digest length");
        if let Some(chunks) = cache::cut::<WirePlan>(&raw_key) {
            return self.validate(&chunks).map(Some);
        }
        let Some(value) = read_cut::<serde_json::Value>(self.key)? else {
            return Ok(None);
        };
        let (plan, split) = serde_json::from_value::<WirePlan>(value)
            .map_err(|_| {
                TokenError::new("invalid_output", "read an invalid shared wire split result")
            })
            .and_then(|plan| self.validate(&plan).map(|split| (plan, split)))
            .map_err(|error| cache::reject_shared_plan(self.key, error))?;
        if !restored_chunks_fit(splitter, &split.chunks)? {
            return Err(cache::reject_shared_plan(
                self.key,
                TokenError::new(
                    "conversation_too_large",
                    "cannot split the input: a part of one message exceeds max_input_tokens as it is sent",
                ),
            ));
        }
        let weight = crate::foundation::vec_bytes(&plan.ranges);
        cache::store_cut(&raw_key, Arc::new(plan), weight);
        Ok(Some(split))
    }

    fn validate(&self, plan: &WirePlan) -> Result<Split, TokenError> {
        let invalid = || {
            TokenError::new(
                "invalid_output",
                "read invalid ranges in a shared wire split result",
            )
        };
        if plan.ranges.is_empty()
            || plan.remainder.is_some_and(|end| end > self.length)
            || plan
                .ranges
                .iter()
                .any(|&[start, end]| start >= end || end > self.length)
            || plan.ranges.windows(2).any(|rows| {
                rows[0][0] >= rows[1][0] || rows[0][1] >= rows[1][1] || rows[0][1] < rows[1][0]
            })
        {
            return Err(invalid());
        }
        let first = plan.ranges.first().expect("ranges were checked");
        let last = plan.ranges.last().expect("ranges were checked");
        let covers = match self.read {
            Read::All => first[0] == 0 && last[1] == self.length,
            Read::Oldest(count) => {
                plan.ranges.len() == count && first[0] == 0 && last[1] < self.length
            }
            Read::Newest(count) => {
                plan.ranges.len() == count && first[0] > 0 && last[1] == self.length
            }
        };
        let remainder = (self.anchor == Anchor::End).then_some(first[1]);
        if !covers
            || plan.remainder != remainder
            || (self.overlap == 0 && plan.ranges.windows(2).any(|rows| rows[0][1] != rows[1][0]))
        {
            return Err(invalid());
        }
        let chunks = plan
            .ranges
            .iter()
            .map(|&[start, end]| {
                vec![Piece {
                    message: self.message,
                    start,
                    end,
                    projected: true,
                }]
            })
            .collect();
        Ok(Split {
            chunks,
            measurements: Vec::new(),
        })
    }

    pub(super) fn put(&self, split: &Split) -> Result<(), TokenError> {
        let Some(ranges) = split
            .chunks
            .iter()
            .map(|chunk| {
                let [piece] = chunk.as_slice() else {
                    return None;
                };
                (piece.projected && piece.message == self.message)
                    .then_some([piece.start, piece.end])
            })
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(());
        };
        let Some(first) = ranges.first() else {
            return Ok(());
        };
        let remainder = (self.anchor == Anchor::End).then_some(first[1]);
        let plan = WirePlan { ranges, remainder };
        if self.validate(&plan).is_err() {
            return Ok(());
        }
        let key = self.key.0[5..].try_into().expect("fixed key digest length");
        let weight = crate::foundation::vec_bytes(&plan.ranges);
        let plan = Arc::new(plan);
        cache::store_cut(&key, Arc::clone(&plan), weight);
        if shared::put(&self.tier, self.key, &*plan).map_err(TokenError::tier)? {
            cache::active_tier1().replace_shared(self.key);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(super) enum CutGeometry {
    Inside(Option<(usize, usize)>),
    Overlap(usize),
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(super) struct WireCutFamily(Vec<(cache::Key, CutGeometry)>);

fn family_key(splitter: &Splitter<'_>, message: usize) -> Result<Option<CallKey>, TokenError> {
    let Some(identity) = splitter.shared_inside_cut(message)? else {
        return Ok(None);
    };
    let settings = splitter.settings;
    let shape = [
        settings.limit,
        settings.overlap,
        settings.anchor as usize,
        settings.cut_keep as usize,
    ]
    .map(|value| (value as u64).to_le_bytes());
    let mut parts: Vec<&[u8]> = vec![identity];
    parts.extend(shape.iter().map(|part| &part[..]));
    splitter.identity(message, &mut parts)?;
    for &index in splitter.context {
        splitter.identity(index, &mut parts)?;
    }
    Ok(Some(shared::key(b"wire-cut-family/3", &parts)))
}

fn keep_family(key: CallKey, family: WireCutFamily) -> Arc<WireCutFamily> {
    let bytes = crate::foundation::vec_bytes(&family.0);
    let family = Arc::new(family);
    cache::store_cut(&digest(key), Arc::clone(&family), bytes);
    family
}

pub(super) fn family_cut(
    splitter: &Splitter<'_>,
    message: usize,
    key: CallKey,
) -> Result<Option<CutGeometry>, TokenError> {
    if cache::active_shared().is_none_or(|tier| tier.application_callbacks()) {
        return Ok(None);
    }
    let Some(family) = family_key(splitter, message)? else {
        return Ok(None);
    };
    let tier1 = cache::active_tier1();
    if cache::shared_plan_rejected(&tier1, key)? || cache::shared_plan_rejected(&tier1, family)? {
        return Ok(None);
    }
    let stored = if let Some(stored) = cache::cut::<WireCutFamily>(&digest(family)) {
        stored
    } else {
        let Measure::Remote(_, counter, ..) = splitter.measure else {
            unreachable!("wire family requires a remote counter");
        };
        let stored = if counter.considered_wire_block(family) {
            counter
                .take_wire_frame(family)
                .as_deref()
                .and_then(shared::decompressed::<WireCutFamily>)
        } else {
            read_cut::<WireCutFamily>(family)?
        };
        let Some(stored) = stored else {
            return Ok(None);
        };
        if stored
            .0
            .windows(2)
            .any(|entries| entries[0].0 >= entries[1].0)
        {
            return Err(reject_cut(family));
        }
        keep_family(family, stored)
    };
    Ok(stored
        .0
        .binary_search_by_key(&digest(key), |(part, _)| *part)
        .ok()
        .map(|index| stored.0[index].1))
}

pub(super) fn remember_cut(
    splitter: &Splitter<'_>,
    message: usize,
    key: CallKey,
    geometry: CutGeometry,
) -> Result<bool, TokenError> {
    if !splitter.host_wire_plan
        || cache::active_shared().is_none_or(|tier| tier.application_callbacks())
    {
        return Ok(false);
    }
    let Some(family) = family_key(splitter, message)? else {
        return Ok(false);
    };
    let mut families = splitter.wire_cuts.borrow_mut();
    families
        .entry(family)
        .or_default()
        .0
        .push((digest(key), geometry));
    Ok(true)
}

/// Whole wire splits have enough information to read the plan and count blocks together.
pub(super) struct SharedWholeWirePlan {
    tier: Tier,
    key: CallKey,
}

impl SharedWholeWirePlan {
    pub(super) fn for_split(splitter: &Splitter<'_>, read: Read) -> Option<Self> {
        let tier = cache::active_shared()?;
        if tier.application_callbacks() {
            return None;
        }
        let bounded = matches!(
            (splitter.settings.anchor, read),
            (Anchor::Start, Read::Oldest(_))
                | (Anchor::End, Read::Newest(_))
                | (Anchor::Hybrid, Read::Newest(1))
        );
        if bounded
            || splitter.messages.len() < 2
            || splitter.settings.most.is_some_and(|most| most <= 32)
        {
            return None;
        }
        let identity = splitter.shared_wire_identity()?;
        let mut long = false;
        for index in 0..splitter.messages.len() {
            if splitter.context.contains(&index) {
                continue;
            }
            let message = splitter.load(index).ok()?;
            if message.cuttable && message.text.len() >= 65_536 {
                long = true;
                break;
            }
        }
        if !long {
            return None;
        }
        let settings = splitter.settings;
        let shape = [
            settings.limit,
            settings.overlap,
            settings.anchor as usize,
            settings.cut_keep as usize,
            splitter.context.len(),
        ]
        .into_iter()
        .chain(splitter.context.iter().copied())
        .flat_map(|value| (value as u64).to_le_bytes())
        .collect::<Vec<_>>();
        let mut parts: Vec<&[u8]> = vec![identity, &shape];
        for index in 0..splitter.messages.len() {
            if splitter.identity(index, &mut parts).is_err() {
                return None;
            }
        }
        Some(Self {
            tier,
            key: shared::key(b"wire-whole-split/3", &parts),
        })
    }

    pub(super) fn get(
        &self,
        splitter: &Splitter<'_>,
        last: usize,
    ) -> Result<Option<Split>, TokenError> {
        cache::shared_plan_fault(self.key)?;
        let raw_key = digest(self.key);
        if let Some(chunks) = cache::cut::<Vec<Vec<Piece>>>(&raw_key) {
            return Ok(Some(Split {
                chunks: (*chunks).clone(),
                measurements: Vec::new(),
            }));
        }
        let tier1 = cache::active_tier1();
        if cache::shared_plan_rejected(&tier1, self.key)? || cache::shared_missed(self.key) {
            return Ok(None);
        }
        let Measure::Remote(_, counter, ..) = splitter.measure else {
            unreachable!("wire plan requires a remote counter");
        };
        let mut names = if splitter.messages.len() > 32
            && splitter.settings.most.is_none_or(|most| most > 32)
        {
            let start = if splitter.settings.anchor == Anchor::End {
                last
            } else {
                0
            };
            splitter.wire_block_names(
                splitter.shared_wire_identity().expect("pinned shared plan"),
                start,
                splitter.host_probe(),
            )?
        } else {
            Vec::new()
        };
        let families = (0..splitter.messages.len())
            .filter(|index| !splitter.context.contains(index))
            .filter_map(|index| family_key(splitter, index).ok().flatten())
            .filter(|&key| !tier1.rejected_shared(key))
            .filter(|&key| cache::cut::<WireCutFamily>(&digest(key)).is_none())
            .take(99 - usize::from(!names.is_empty()))
            .collect::<Vec<_>>();
        names.truncate(99 - families.len());
        names.splice(0..0, families);
        let found = counter.prefetch_wire_blocks(names, Some(self.key))?;
        let Some(frame) = found else {
            cache::mark_shared_miss(self.key);
            return Ok(None);
        };
        let Some(chunks) = decode_local_plan(splitter, self.key, &frame)? else {
            cache::mark_shared_miss(self.key);
            return Ok(None);
        };
        if !restored_chunks_fit(splitter, &chunks)? {
            return Err(reject_oversized_plan(self.key));
        }
        Self::keep(raw_key, &chunks);
        Ok(Some(Split {
            chunks,
            measurements: Vec::new(),
        }))
    }

    pub(super) fn put(&self, splitter: &Splitter<'_>, split: &Split) -> Result<(), TokenError> {
        for (key, mut family) in splitter.wire_cuts.take() {
            family.0.sort_unstable_by_key(|(part, _)| *part);
            family.0.dedup_by_key(|(part, _)| *part);
            if shared::put(&self.tier, key, &family).map_err(TokenError::tier)? {
                let tier1 = cache::active_tier1();
                tier1.replace_shared(key);
                for (part, _) in &family.0 {
                    let mut raw = key.0;
                    raw[5..].copy_from_slice(part);
                    tier1.replace_shared(CallKey(raw));
                }
            }
            keep_family(key, family);
        }
        if validate_local_plan(splitter, &split.chunks).is_err() {
            return Ok(());
        }
        Self::keep(digest(self.key), &split.chunks);
        if shared::put(&self.tier, self.key, &split.chunks).map_err(TokenError::tier)? {
            cache::active_tier1().replace_shared(self.key);
        }
        Ok(())
    }

    fn keep(key: cache::Key, chunks: &[Vec<Piece>]) {
        let chunks = Arc::new(chunks.to_vec());
        cache::store_cut(&key, Arc::clone(&chunks), super::plan_bytes(&chunks));
    }
}

fn digest(key: CallKey) -> cache::Key {
    key.0[5..].try_into().expect("fixed key digest length")
}

pub(super) fn read_cut<T: serde::de::DeserializeOwned + Send + 'static>(
    key: CallKey,
) -> Result<Option<T>, TokenError> {
    let Some(tier) = cache::active_shared() else {
        return Ok(None);
    };
    if cache::shared_plan_rejected(&cache::active_tier1(), key)? || cache::shared_missed(key) {
        return Ok(None);
    }
    let frame = shared::read_frame(&tier, key).map_err(TokenError::tier)?;
    let found = frame.as_deref().and_then(shared::decompressed);
    if found.is_none() {
        cache::mark_shared_miss(key);
    }
    Ok(found)
}

pub(super) fn put_cut(key: CallKey, value: &impl serde::Serialize) -> Result<(), TokenError> {
    if let Some(tier) = cache::active_shared()
        && shared::put(&tier, key, value).map_err(TokenError::tier)?
    {
        cache::active_tier1().replace_shared(key);
    }
    Ok(())
}

pub(super) fn reject_cut(key: CallKey) -> TokenError {
    cache::reject_shared_plan(
        key,
        TokenError::new("invalid_output", "read invalid ranges in a shared wire cut"),
    )
}

pub(super) fn reject_oversized_plan(key: CallKey) -> TokenError {
    cache::reject_shared_plan(
        key,
        TokenError::new(
            "invalid_output",
            "read a shared split plan with a chunk exceeding max_input_tokens",
        ),
    )
}

pub(super) fn shared_local_plan(
    splitter: &Splitter<'_>,
    tier: &Tier,
    plan: cache::Key,
) -> Result<Option<Split>, TokenError> {
    let plan = shared::key(b"split-plan/2", &[&plan]);
    let tier1 = cache::active_tier1();
    if cache::shared_plan_rejected(&tier1, plan)? {
        return Ok(None);
    }
    let mut blocks = Vec::new();
    if !tier.application_callbacks()
        && let Measure::Texts(tokenizer, form) = splitter.measure
    {
        for index in 0..splitter.messages.len() {
            if let Some(text) = splitter.block(form, &splitter.whole(index)?)? {
                let key = cache::block_count_key(tokenizer.digest(), &text);
                if cache::block_count(&tier1, &key).is_none() {
                    blocks.push(key);
                }
            }
        }
    }
    let mut keys = vec![plan];
    keys.extend(
        blocks
            .iter()
            .map(|key| shared::key(b"token-count/1", &[key])),
    );
    let mut reads = shared::read_frames(tier, &keys)
        .map_err(TokenError::tier)?
        .into_iter();
    let frame = |result: shared::FrameRead| result.map_err(TokenError::tier);
    let stored = reads.next().map(frame).transpose()?.flatten();
    for (key, read) in blocks.into_iter().zip(reads) {
        if let Some(frame) = frame(read)?
            && let Some(count) = cache::shared_count(&frame)
        {
            tier1.insert_value(
                Tier1Key::Token(key),
                Tier1Value::TokenCount(count),
                0,
                Lifetime::Kept,
            );
        }
    }
    let Some(chunks) = stored
        .as_deref()
        .map(|frame| decode_local_plan(splitter, plan, frame))
        .transpose()?
        .flatten()
    else {
        return Ok(None);
    };
    if !restored_chunks_fit(splitter, &chunks)? {
        return Err(reject_oversized_plan(plan));
    }
    Ok(Some(Split {
        chunks,
        measurements: Vec::new(),
    }))
}

fn decode_local_plan(
    splitter: &Splitter<'_>,
    key: CallKey,
    frame: &shared::Frame,
) -> Result<Option<Vec<Vec<Piece>>>, TokenError> {
    let Some(bytes) = shared::decompressed_bytes(frame) else {
        return Ok(None);
    };
    let Ok(json) = std::str::from_utf8(&bytes) else {
        shared::report("read", &shared::TierError::InvalidFrame);
        return Ok(None);
    };
    let Ok(chunks) = serde_json::from_str::<Vec<Vec<Piece>>>(json) else {
        // A typed error can precede malformed JSON later in the frame. Read the
        // syntax before distinguishing a corrupt frame from a rejected plan.
        if serde_json::from_str::<serde::de::IgnoredAny>(json).is_err() {
            shared::report("read", &shared::TierError::InvalidFrame);
            return Ok(None);
        }
        return Err(cache::reject_shared_plan(
            key,
            TokenError::new("invalid_output", "read an invalid shared split plan"),
        ));
    };
    match validate_local_plan(splitter, &chunks) {
        Ok(()) => Ok(Some(chunks)),
        Err(error) if error.code == "invalid_output" && error.tier_fault.is_none() => {
            Err(cache::reject_shared_plan(key, error))
        }
        Err(error) => Err(error),
    }
}

fn restored_chunks_fit(splitter: &Splitter<'_>, chunks: &[Vec<Piece>]) -> Result<bool, TokenError> {
    if let Some(most) = splitter.settings.most
        && chunks.len() > most
    {
        return Err(super::size_limit("chunks", most + 1, most));
    }
    let mut pending = None;
    for chunk in chunks {
        match splitter.restored_chunk_fits(chunk) {
            Ok(true) => {}
            Ok(false) => return Ok(false),
            Err(error)
                if error.code == super::super::answered::PENDING
                    || error
                        .tier_fault
                        .as_deref()
                        .is_some_and(crate::foundation::fault::Fault::is_pending) =>
            {
                pending = Some(error);
            }
            Err(error) => return Err(error),
        }
    }
    pending.map_or(Ok(true), Err)
}

fn validate_local_plan(splitter: &Splitter<'_>, chunks: &[Vec<Piece>]) -> Result<(), TokenError> {
    let invalid_order = || {
        TokenError::new(
            "invalid_output",
            "read a shared split plan with out-of-order pieces",
        )
    };
    let mut ranges: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for (index, chunk) in chunks.iter().enumerate() {
        if chunk.is_empty() {
            return Err(TokenError::new(
                "invalid_output",
                "read an empty chunk in a shared split plan",
            ));
        }
        let mut before = None;
        for piece in chunk {
            let start = (piece.message, piece.start);
            if before.is_some_and(|(prior, end)| start <= prior || start < end) {
                return Err(invalid_order());
            }
            before = Some((start, (piece.message, piece.end)));
            if piece.message >= splitter.messages.len() || splitter.context.contains(&piece.message)
            {
                return Err(TokenError::new(
                    "invalid_output",
                    "read an invalid message in a shared split plan",
                ));
            }
            let whole = splitter.whole(piece.message)?;
            if piece.end > whole.end
                || piece.start > piece.end
                || (piece.projected && piece.start == piece.end)
                || (!piece.projected && *piece != whole)
            {
                return Err(TokenError::new(
                    "invalid_output",
                    "read an invalid range in a shared split plan",
                ));
            }
            ranges
                .entry(piece.message)
                .or_default()
                .push((piece.start, piece.end));
        }
        if index > 0
            && !local_chunks_in_order(
                splitter,
                &chunks[index - 1],
                chunk,
                index + 1 == chunks.len(),
            )?
        {
            return Err(invalid_order());
        }
    }
    for index in 0..splitter.messages.len() {
        if splitter.context.contains(&index) {
            continue;
        }
        let length = splitter.whole(index)?.end;
        let covers = ranges.get_mut(&index).is_some_and(|ranges| {
            ranges.sort_unstable();
            let mut covered = 0;
            for &(start, end) in ranges.iter() {
                if start > covered {
                    return false;
                }
                covered = covered.max(end);
            }
            length == covered
        });
        if !covers {
            return Err(TokenError::new(
                "invalid_output",
                "read incomplete coverage in a shared split plan",
            ));
        }
    }
    Ok(())
}

/// The order and overlap a pair of adjacent, nonempty restored chunks may have.
fn local_chunks_in_order(
    splitter: &Splitter<'_>,
    previous: &[Piece],
    chunk: &[Piece],
    terminal: bool,
) -> Result<bool, TokenError> {
    let first = &chunk[0];
    let last = &chunk[chunk.len() - 1];
    let earlier = &previous[0];
    let previous_last = &previous[previous.len() - 1];
    let start = (first.message, first.start);
    let end = (last.message, last.end);
    let before = (previous_last.message, previous_last.end);
    let hybrid_tail = splitter.settings.anchor == Anchor::Hybrid && terminal;
    let advances = start >= (earlier.message, earlier.start)
        && end >= before
        && if hybrid_tail {
            previous != chunk
        } else {
            end > before
        };
    let needs_zero_overlap = !hybrid_tail
        && splitter.settings.overlap == 0
        && (start < before || previous_last == first);
    if advances && !needs_zero_overlap {
        return Ok(true);
    }

    // The end writer can emit the retained prefix again in its final chunk (S-E-49).
    if splitter.settings.anchor == Anchor::End
        && splitter.settings.cut_keep == CutKeep::Start
        && terminal
        && first.projected
        && first.start == 0
        && chunk[1..].iter().all(|piece| !piece.projected)
        && before == (first.message, splitter.length(first.message)?)
        && splitter.load(first.message)?.cuttable
        // A sole body message already held whole needs no terminal cut.
        && (splitter.messages.len() != splitter.context.len() + 1 || previous_last.projected)
    {
        return Ok(true);
    }
    let repeated = &chunk[..chunk.partition_point(|piece| piece.message <= before.0)];
    Ok(advances
        && splitter.carries_zero_wire_overlap()
        && previous.ends_with(repeated)
        && repeated.iter().all(|piece| !piece.projected)
        && splitter.has_zero_wire_contribution(repeated)?)
}
