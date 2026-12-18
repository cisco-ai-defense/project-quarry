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

//! Retained outcome and provenance of a physical call.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::call::CallKey;
use super::effect::Reply;

/// A model reply and the immutable facts needed to read it again.
#[derive(Debug)]
pub struct CachedReply {
    /// The reply.
    pub reply: Reply,
    /// The scan that started the call, when it has one.
    pub starter: Option<u64>,
    /// When the call started.
    pub started: Instant,
    /// When it finished.
    pub finished: Instant,
    pub(crate) byte_bound_probe: bool,
    pub(crate) usage_missing: bool,
    pub(crate) flight: Option<u64>,
}

impl CachedReply {
    /// A reply without a scan-specific origin.
    #[must_use]
    pub fn new(reply: Reply, started: Instant, finished: Instant) -> Self {
        Self {
            reply,
            starter: None,
            started,
            finished,
            byte_bound_probe: false,
            usage_missing: false,
            flight: None,
        }
    }

    /// A failed probe is evidence only of temporary unavailability.
    pub(crate) fn byte_bound_cooldown(&self) -> Option<Duration> {
        (self.byte_bound_probe && self.reply.answer.is_err()).then_some(Duration::from_secs(60))
    }
}

/// The restriction a retained reply carries into another scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReplyScope {
    Any,
    StarterDeadline,
    VerdictDeadline,
    Starter,
}

/// A Tier 2 key and its write-once ticket, which can outlive a flight when an unread pin
/// enters Tier 1. The engine decides whether to accept or publish the pending write.
pub(crate) enum SharedCall {
    Hit(CallKey),
    Computed {
        key: CallKey,
        spent: AtomicBool,
        pending: Mutex<Option<SharedPayload>>,
    },
}

pub(crate) struct SharedPayload {
    pub(crate) kept: Option<String>,
    pub(crate) accepted: bool,
}

impl std::fmt::Debug for SharedCall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SharedCall(..)")
    }
}

/// An owned reference to a Tier 1 model reply and its cache bookkeeping.
#[derive(Clone, Debug)]
pub struct RetainedReply(Arc<ReplyRetention>);

#[derive(Debug)]
struct ReplyRetention {
    payload: CachedReply,
    retired: AtomicBool,
    scope: ReplyScope,
    shared: Option<Box<SharedCall>>,
}

#[cfg(test)]
pub(super) const RETENTION_BYTES: usize = size_of::<ReplyRetention>();

impl std::ops::Deref for RetainedReply {
    type Target = CachedReply;

    fn deref(&self) -> &CachedReply {
        &self.0.payload
    }
}

impl RetainedReply {
    /// An independently retainable reply with no scan-specific origin.
    #[must_use]
    pub fn new(reply: Reply, started: Instant, finished: Instant) -> Self {
        Self::with_scope(
            CachedReply::new(reply, started, finished),
            ReplyScope::Any,
            None,
        )
    }

    pub(crate) fn with_scope(
        payload: CachedReply,
        scope: ReplyScope,
        shared: Option<Box<SharedCall>>,
    ) -> Self {
        Self(Arc::new(ReplyRetention {
            payload,
            retired: AtomicBool::new(false),
            scope,
            shared,
        }))
    }

    pub(crate) fn scope(&self) -> ReplyScope {
        self.0.scope
    }

    /// The sole allocation shared by the Tier 1 store and flight readers.
    pub(super) fn retained_bytes(&self) -> u64 {
        crate::foundation::arc_bytes(self.0.as_ref())
    }

    pub(super) fn retained_bookkeeping_bytes(&self) -> u64 {
        self.0.shared.as_deref().map_or(0, |shared| {
            let pending = match shared {
                SharedCall::Computed { pending, .. } => pending
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .as_ref()
                    .and_then(|payload| payload.kept.as_ref())
                    .map_or(0, String::capacity),
                SharedCall::Hit(_) => 0,
            };
            (size_of_val(shared) + pending) as u64
        })
    }

    pub(crate) fn shared(&self) -> Option<&SharedCall> {
        self.0.shared.as_deref()
    }

    pub(crate) fn same_reply(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub(crate) fn identity(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    pub(crate) fn is_retired(&self) -> bool {
        self.0.retired.load(Ordering::Acquire)
    }

    pub(crate) fn retire(&self) {
        self.0.retired.store(true, Ordering::Release);
    }

    /// Whether another scan may read it after the call ended: an unexpired value (`ttl`) or
    /// an unexpired refusal (`REFUSAL_LIFETIME`, S-H-11), or a probe's fixed cooldown.
    /// The call's own waiters can also read unsent values, other failures and incomplete
    /// finder replies (S-H-25).
    pub(crate) fn reusable_at(&self, now: Instant, ttl: Duration) -> bool {
        if self.is_retired()
            || self.reply.is_unsent_value()
            || self.reply.finder_read().is_some_and(|read| read.scan_only)
        {
            false
        } else if let Some(cooldown) = self.byte_bound_cooldown() {
            now.saturating_duration_since(self.finished) < cooldown
        } else if self.reply.refused() {
            now.saturating_duration_since(self.finished) < super::cache::REFUSAL_LIFETIME
        } else if (self.reply.answer.is_ok() || self.reply.has_unreadable_chunks())
            && self
                .reply
                .completion
                .as_ref()
                .is_none_or(|reply| !reply.failed())
        {
            now.saturating_duration_since(self.finished) < ttl
        } else {
            false
        }
    }
}
