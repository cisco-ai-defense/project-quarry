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

//! Shared count blocks for a full reverse wire split.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::cache;
use super::{TokenError, answered};
use crate::services::cache::Lifetime;
use crate::services::cache::Tier1Key;
use crate::services::cache::Tier1Value;
use crate::services::call::CallKey;
use crate::services::shared;
use crate::services::shared::Frame;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Need {
    pub key: CallKey,
    pub cap: usize,
    pub texts: Vec<Arc<str>>,
}

#[derive(Default)]
pub(super) struct Blocks {
    used: HashSet<CallKey>,
    considered: HashSet<CallKey>,
    prefetched: HashMap<CallKey, Option<Arc<Frame>>>,
}

impl Blocks {
    pub(super) fn used(&self, key: CallKey) -> bool {
        self.used.contains(&key)
    }

    pub(super) fn accept(&mut self, key: CallKey) {
        self.used.insert(key);
    }

    pub(super) fn missing(&self, keys: &[CallKey]) -> Vec<CallKey> {
        let tier1 = cache::active_tier1();
        keys.iter()
            .copied()
            .filter(|key| {
                !self.used(*key)
                    && !self.prefetched.contains_key(key)
                    && !tier1.contains_live(&Tier1Key::WireCounts(*key))
            })
            .collect()
    }

    pub(super) fn read(
        keys: Vec<CallKey>,
    ) -> Result<HashMap<CallKey, Option<Arc<Frame>>>, TokenError> {
        let Some(tier) = cache::active_shared() else {
            return Ok(HashMap::new());
        };
        if keys.is_empty() {
            return Ok(HashMap::new());
        }
        let found = shared::read_frames(&tier, &keys).map_err(TokenError::tier)?;
        keys.into_iter()
            .zip(found)
            .map(|(key, frame)| frame.map(|frame| (key, frame)).map_err(TokenError::tier))
            .collect()
    }

    pub(super) fn remember(
        &mut self,
        considered: Vec<CallKey>,
        prefetched: HashMap<CallKey, Option<Arc<Frame>>>,
    ) {
        self.considered.extend(considered);
        self.prefetched.extend(prefetched);
    }

    pub(super) fn take_frame(&mut self, key: CallKey) -> Option<Arc<Frame>> {
        self.prefetched.remove(&key).flatten()
    }

    pub(super) fn considered(&self, key: CallKey) -> bool {
        self.considered.contains(&key)
    }

    pub(super) fn get(&mut self, need: &Need) -> Option<Arc<[usize]>> {
        let tier1 = cache::active_tier1();
        if let Some((Tier1Value::WireCounts(counts), _)) =
            tier1.read_value(&Tier1Key::WireCounts(need.key))
        {
            return Some(counts);
        }
        let frame = self.prefetched.remove(&need.key)??;
        let counts = shared::decompressed::<Vec<usize>>(&frame)?;
        if counts.len() != need.texts.len()
            || counts
                .iter()
                .any(|&count| count > need.cap.saturating_add(1))
        {
            shared::report("read", &shared::TierError::InvalidFrame);
            return None;
        }
        let counts: Arc<[usize]> = counts.into();
        Self::keep(need.key, Arc::clone(&counts));
        Some(counts)
    }

    pub(super) fn put(need: &Need, counts: Vec<usize>) -> Result<(), TokenError> {
        let counts: Arc<[usize]> = counts.into();
        Self::keep(need.key, Arc::clone(&counts));
        if let Some(tier) = cache::active_shared() {
            shared::put(&tier, need.key, &counts.as_ref()).map_err(TokenError::tier)?;
        }
        Ok(())
    }

    fn keep(key: CallKey, counts: Arc<[usize]>) {
        cache::active_tier1().insert_value(
            Tier1Key::WireCounts(key),
            Tier1Value::WireCounts(counts),
            0,
            Lifetime::Kept,
        );
    }
}

impl Need {
    pub(super) fn new(
        key: CallKey,
        cap: usize,
        messages: &[minijinja::Value],
    ) -> Result<Self, TokenError> {
        let texts = answered::request_texts(messages, &[])?
            .into_iter()
            .map(Arc::from)
            .collect();
        Ok(Self { key, cap, texts })
    }
}
