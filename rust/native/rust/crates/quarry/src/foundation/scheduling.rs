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

//! Value types shared by evaluation and the effects that can suspend it.

use std::cmp::Ordering;
use std::num::NonZeroU8;

use crate::foundation::ir::Cost;

/// An eligibility bucket on the global log2-millisecond scale. Bucket zero is below 1 ms,
/// and bucket b contains [2^(b-1), 2^b) ms. The biased byte also keeps optional levels one byte.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct Level(NonZeroU8);

#[expect(
    non_upper_case_globals,
    reason = "named eligibility buckets are used as variants"
)]
impl Level {
    pub(crate) const Pure: Self = Self::from_bucket(0);
    pub(crate) const Local: Self = Self::from_bucket(1);
    pub(crate) const Finder: Self = Self::from_bucket(2);
    pub(crate) const Paid: Self = Self::from_bucket(3);
    pub(crate) const MAX: Self = Self::from_bucket(30);

    const fn from_bucket(bucket: u8) -> Self {
        assert!(bucket <= 30, "level bucket exceeds the millisecond scale");
        Self(NonZeroU8::new(bucket + 1).expect("the biased bucket is nonzero"))
    }

    /// The bucket of a validated nonnegative estimate, at policy preparation time.
    pub(crate) fn of_millis(millis: f64) -> Self {
        if millis < 1.0 {
            Self::Pure
        } else {
            // For normal numbers the unbiased exponent is floor(log2(millis)).
            let exponent = ((millis.to_bits() >> 52) & 0x7ff) - 1023;
            Self::from_bucket((exponent + 1).min(30) as u8)
        }
    }

    /// Today's fixed eligibility of each operation kind.
    pub(crate) const fn for_kind(kind: Cost) -> Self {
        match kind {
            Cost::Pure => Self::Pure,
            Cost::Local => Self::Local,
            Cost::Finder => Self::Finder,
            Cost::Paid => Self::Paid,
        }
    }

    pub(crate) const fn mask(self) -> u32 {
        1 << (self.0.get() - 1)
    }

    pub(crate) fn in_mask(mut mask: u32) -> impl Iterator<Item = Self> {
        std::iter::from_fn(move || {
            if mask == 0 {
                return None;
            }
            let bucket = u8::try_from(mask.trailing_zeros()).expect("a level bit fits a byte");
            mask &= mask - 1;
            Some(Self::from_bucket(bucket))
        })
    }
}

/// An exact estimate or fold score. Eligibility uses levels independently.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Score(f64);

impl Score {
    pub(crate) const ZERO: Self = Self(0.0);

    pub(crate) fn new(value: f64) -> Self {
        // Cost overrides may spell zero as -0.0. Both spellings have the same order.
        Self(value + 0.0)
    }

    pub(crate) fn level(self) -> Level {
        Level::of_millis(self.0)
    }

    pub(crate) fn divided_by(self, chance: f64) -> Self {
        Self(self.0 / chance)
    }

    pub(crate) fn plus(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
}

impl Ord for Score {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl PartialOrd for Score {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Score {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Score {}

/// Estimated continuation of a Boolean prefix with unresolved siblings.
#[derive(Clone, Copy)]
pub(crate) struct Speculation {
    needed: f64,
    overlap_ms: f64,
    estimated: bool,
}

impl Speculation {
    pub(crate) fn after(previous: Option<Self>, estimate: Option<(f64, f64)>, all: bool) -> Self {
        let previous = previous.unwrap_or(Self {
            needed: 1.0,
            overlap_ms: 0.0,
            estimated: false,
        });
        let (pass_rate, overlap_ms) = estimate.unwrap_or((0.5, 0.0));
        let continuation = if all { pass_rate } else { 1.0 - pass_rate };
        Self {
            needed: previous.needed * continuation,
            overlap_ms: previous.overlap_ms.max(overlap_ms),
            estimated: previous.estimated || estimate.is_some(),
        }
    }

    pub(crate) fn key(self) -> ([u64; 2], bool) {
        // An unpriced outer prefix can still affect a priced inner prefix.
        (
            [self.needed.to_bits(), self.overlap_ms.to_bits()],
            self.estimated,
        )
    }

    pub(crate) const fn is_priced(self) -> bool {
        self.estimated
    }

    pub(crate) const fn continuation(self) -> (f64, f64) {
        (self.needed, self.overlap_ms)
    }
}

/// The work whose completion lets a suspended read be retried.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
enum WaitCause {
    FutureLevel,
    InFlight,
    Held,
    FinderBarrier,
}

/// A suspension's level and cause. Occurrence identity belongs to the admission record
/// once the evaluator can track it there. The two bytes fit in the Fault's existing padding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Wait {
    pub(crate) level: Level,
    state: u8,
}

impl Wait {
    pub(crate) fn is_future_of(self, level: Level) -> bool {
        self.is_future() && self.level > level
    }

    pub(crate) const fn future(level: Level) -> Self {
        Self {
            level,
            state: WaitCause::FutureLevel as u8,
        }
    }

    pub(crate) const fn in_flight(level: Level) -> Self {
        Self {
            level,
            state: WaitCause::InFlight as u8,
        }
    }

    pub(crate) const fn is_in_flight(self) -> bool {
        self.state & 3 == WaitCause::InFlight as u8
    }

    pub(crate) const fn held(level: Level) -> Self {
        Self {
            level,
            state: WaitCause::Held as u8,
        }
    }

    pub(crate) const fn held_by(level: Level, blocker: Self) -> Self {
        if blocker.is_finder_barrier() {
            Self::finder_barrier(level)
        } else {
            Self::held(level)
        }
    }

    pub(crate) const fn finder_barrier(level: Level) -> Self {
        Self {
            level,
            state: WaitCause::FinderBarrier as u8,
        }
        .with_kind(Cost::Paid)
    }

    pub(crate) const fn is_finder_barrier(self) -> bool {
        self.state & 3 == WaitCause::FinderBarrier as u8
    }

    pub(crate) const fn is_future(self) -> bool {
        self.state & 3 == WaitCause::FutureLevel as u8
    }

    pub(crate) const fn with_kind(self, kind: Cost) -> Self {
        Self {
            level: self.level,
            state: (self.state & 3) | (((kind as u8) + 1) << 2),
        }
    }

    /// Fault arbitration uses the operation's canonical kind, independently of its level.
    pub(crate) const fn kind(self) -> Option<Cost> {
        match self.state >> 2 {
            1 => Some(Cost::Pure),
            2 => Some(Cost::Local),
            3 => Some(Cost::Finder),
            4 => Some(Cost::Paid),
            _ => None,
        }
    }

    /// A wait above an item's lead ceiling wakes at its level unless it needs discovery.
    pub(crate) const fn above_ceiling(self) -> Self {
        if self.is_finder_barrier() {
            self
        } else {
            Self {
                level: self.level,
                state: (self.state & !3) | WaitCause::FutureLevel as u8,
            }
        }
    }

    pub(crate) const fn lead_order(self) -> (bool, Level, Option<Cost>) {
        (self.is_finder_barrier(), self.level, self.kind())
    }

    /// Keep the first wait when two reads rank at the same level.
    pub(crate) fn earlier(self, other: Self) -> Self {
        if (self.is_finder_barrier(), self.level) <= (other.is_finder_barrier(), other.level) {
            self
        } else {
            other
        }
    }
}
