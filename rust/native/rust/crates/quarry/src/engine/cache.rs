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

//! Engine policy for publishing replies to the result cache.

use std::time::Instant;

use crate::services::cache::ReplyLifetime;
use crate::services::cached_reply::RetainedReply;
use crate::services::call::CallKey;
use crate::services::shared::TierError;
use crate::services::shared::report;
use crate::services::shared_reads::current_watch;

use super::scan::wait_shared;
use crate::services::effect::Admission;

use crate::services::cache::{Cache, REFUSAL_LIFETIME, Tier1};

/// Selects the lifetime of an accepted model reply before it is published.
pub(crate) fn publication_lifetime(
    settled: &RetainedReply,
    admission: Admission,
) -> Option<ReplyLifetime> {
    if settled.is_retired()
        || settled.reply.is_unsent_value()
        || settled.reply.kept.as_ref().is_some_and(|k| !k.cacheable)
    {
        return None;
    }
    let lifetime = if let Some(cooldown) = settled.byte_bound_cooldown() {
        ReplyLifetime::Fixed(cooldown)
    } else if settled.reply.refused() {
        ReplyLifetime::Fixed(REFUSAL_LIFETIME)
    } else if admission == Admission::Kept
        && (settled.reply.cache_answer().is_some() || settled.reply.has_unreadable_chunks())
    {
        ReplyLifetime::Sliding
    } else {
        return None;
    };
    Some(lifetime)
}

impl Tier1 {
    /// Admits a model-call result a reader accepted, under `admission`, unless `key` holds a
    /// live entry, which is kept with its lifetime (S-H-10); a refusal is stored for 10 minutes
    /// from when its call finished (S-H-11). Failed byte-bound probes also use a fixed cooldown.
    /// A scan pin keeps a read available to the scan after eviction without putting it back into
    /// tier 1 (S-H-17). Other failures and uncacheable host payloads are not retained (S-H-12).
    pub fn admit(
        &self,
        key: CallKey,
        settled: &RetainedReply,
        admission: Admission,
        read: Option<Instant>,
    ) {
        if read.is_none()
            && let Some(lifetime) = publication_lifetime(settled, admission)
        {
            self.publish_call(key, settled, lifetime);
        }
    }

    pub(crate) fn admit_in_order(
        &self,
        events: impl IntoIterator<Item = (CallKey, RetainedReply, Admission)>,
    ) {
        self.publish_calls(events, publication_lifetime);
    }
}

impl Cache {
    /// Connects a configured shared cache at host startup.
    ///
    /// # Errors
    ///
    /// A registered tier's factory or startup callback failed.
    pub fn start(&self) -> Result<(), TierError> {
        if let Some(tier) = self.shared()? {
            let watch = current_watch();
            match wait_shared(watch.as_ref(), async move { tier.start().await }) {
                Ok(Ok(())) => {}
                Ok(Err(error @ TierError::Application(_))) => return Err(error),
                Ok(Err(error)) | Err(error) => report("connect", &error),
            }
        }
        Ok(())
    }

    /// Flushes queued shared writes, within the store's deadline.
    ///
    /// # Errors
    ///
    /// The shared store failed to flush in time.
    pub fn flush(&self) -> Result<(), TierError> {
        let Some(tier) = self.shared()? else {
            return Ok(());
        };
        let watch = current_watch();
        wait_shared(watch.as_ref(), async move { tier.flush().await })?
    }
}
