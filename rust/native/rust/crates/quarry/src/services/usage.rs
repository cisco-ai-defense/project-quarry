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

//! Exact nonnegative counts and optional provider usage.

use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use super::effect::Usage;
use crate::foundation::numbers::Int;

/// A nonnegative count. Values outside the usual range retain all their digits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsageCount(Count);

#[derive(Clone, Debug, PartialEq, Eq)]
enum Count {
    Small(u64),
    Wide(Arc<Int>),
}

impl Default for UsageCount {
    fn default() -> Self {
        Self::from(0)
    }
}

impl From<u64> for UsageCount {
    fn from(value: u64) -> Self {
        Self(Count::Small(value))
    }
}

impl UsageCount {
    /// A nonnegative integer, or none for a negative count.
    #[must_use]
    pub fn from_exact(value: Int) -> Option<Self> {
        if value.is_negative() {
            return None;
        }
        Some(
            value
                .text()
                .parse::<u64>()
                .map_or_else(|_| Self(Count::Wide(Arc::new(value))), Self::from),
        )
    }

    /// The count when it fits the unsigned 64-bit range.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self.0 {
            Count::Small(value) => Some(value),
            Count::Wide(_) => None,
        }
    }

    /// The integer without a format-specific limit.
    #[must_use]
    pub fn exact(&self) -> Int {
        match &self.0 {
            Count::Small(value) => {
                i64::try_from(*value).map_or_else(|_| Int::from_words(false, &[*value]), Int::Small)
            }
            Count::Wide(value) => (**value).clone(),
        }
    }

    /// The exact sum.
    #[must_use]
    pub fn plus(&self, other: &Self) -> Self {
        if let (Some(left), Some(right)) = (self.as_u64(), other.as_u64())
            && let Some(sum) = left.checked_add(right)
        {
            return Self::from(sum);
        }
        Self(Count::Wide(Arc::new(self.exact().add(&other.exact()))))
    }
}

impl Ord for UsageCount {
    fn cmp(&self, other: &Self) -> Ordering {
        match (&self.0, &other.0) {
            (Count::Small(left), Count::Small(right)) => left.cmp(right),
            (Count::Wide(left), Count::Wide(right)) => left.cmp(right),
            (Count::Small(_), Count::Wide(_)) => Ordering::Less,
            (Count::Wide(_), Count::Small(_)) => Ordering::Greater,
        }
    }
}

impl PartialOrd for UsageCount {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq<u64> for UsageCount {
    fn eq(&self, other: &u64) -> bool {
        self.as_u64() == Some(*other)
    }
}

impl fmt::Display for UsageCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Count::Small(value) => write!(f, "{value}"),
            Count::Wide(value) => f.write_str(&value.text()),
        }
    }
}

/// A reply's reported usage, keeping omission distinct from explicit zero counts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ReportedUsage {
    /// The reply did not report usage.
    #[default]
    Missing,
    /// The provider reported output usage without an input count.
    OutputOnly(UsageCount),
    /// Output and provider-cache counts without an input count.
    WithoutInput(Arc<[UsageCount; 3]>),
    /// Fixed-width counts.
    Native(Usage),
    /// At least one count is wider than `u64`.
    Wide(Arc<[UsageCount; 4]>),
}

impl From<Usage> for ReportedUsage {
    fn from(value: Usage) -> Self {
        Self::Native(value)
    }
}

impl From<Option<Usage>> for ReportedUsage {
    fn from(value: Option<Usage>) -> Self {
        value.map_or(Self::Missing, Self::Native)
    }
}

impl ReportedUsage {
    /// Keeps reported cache counts even when the input count is absent.
    #[must_use]
    pub fn without_input(output: UsageCount, read: UsageCount, write: UsageCount) -> Self {
        if read == 0 && write == 0 {
            Self::OutputOnly(output)
        } else {
            Self::WithoutInput(Arc::new([output, read, write]))
        }
    }

    /// Validates the input, output, provider read, and provider write counts.
    ///
    /// # Errors
    /// The provider's read and write counts exceed its total input count.
    pub fn from_counts(counts: [UsageCount; 4]) -> Result<Self, &'static str> {
        let [input, output, read, write] = &counts;
        let usage = if let (Some(input), Some(output), Some(read), Some(write)) = (
            input.as_u64(),
            output.as_u64(),
            read.as_u64(),
            write.as_u64(),
        ) {
            Self::Native(Usage {
                input_tokens: input,
                output_tokens: output,
                provider_cache_read_input_tokens: read,
                provider_cache_write_input_tokens: write,
            })
        } else {
            Self::Wide(Arc::new(counts))
        };
        usage.checked()
    }

    pub(crate) fn checked(self) -> Result<Self, &'static str> {
        match &self {
            Self::Missing | Self::OutputOnly(_) | Self::WithoutInput(_) => {}
            Self::Native(usage) => {
                usage.checked()?;
            }
            Self::Wide(counts) => {
                let [input, _, read, write] = counts.as_ref();
                if read.plus(write) > *input {
                    return Err("reported provider-cache token counts above its input token count");
                }
            }
        }
        Ok(self)
    }

    pub(crate) fn heap_bytes(&self) -> u64 {
        let (mut bytes, counts): (usize, &[UsageCount]) = match self {
            Self::Wide(counts) => (
                std::mem::size_of_val(counts.as_ref()) + 2 * std::mem::size_of::<usize>(),
                counts.as_ref(),
            ),
            Self::WithoutInput(counts) => (
                std::mem::size_of_val(counts.as_ref()) + 2 * std::mem::size_of::<usize>(),
                counts.as_ref(),
            ),
            Self::OutputOnly(count) => (0, std::slice::from_ref(count)),
            _ => return 0,
        };
        for count in counts {
            if let Count::Wide(value) = &count.0 {
                bytes = bytes
                    .saturating_add(std::mem::size_of::<Int>())
                    .saturating_add(2 * std::mem::size_of::<usize>())
                    .saturating_add(value.heap_bytes());
            }
        }
        bytes as u64
    }

    /// Provider input usage, when that count was reported.
    #[must_use]
    pub fn input(&self) -> Option<UsageCount> {
        match self {
            Self::Missing | Self::OutputOnly(_) | Self::WithoutInput(_) => None,
            Self::Native(value) => Some(value.input_tokens.into()),
            Self::Wide(value) => Some(value[0].clone()),
        }
    }

    /// Input, output, provider read, and provider write totals for legacy usage reports.
    #[must_use]
    pub fn counts(&self) -> Option<[UsageCount; 4]> {
        match self {
            Self::Missing => None,
            Self::OutputOnly(output) => Some([
                UsageCount::default(),
                output.clone(),
                UsageCount::default(),
                UsageCount::default(),
            ]),
            Self::WithoutInput(counts) => {
                let [output, read, write] = (**counts).clone();
                Some([UsageCount::default(), output, read, write])
            }
            Self::Native(value) => Some(
                [
                    value.input_tokens,
                    value.output_tokens,
                    value.provider_cache_read_input_tokens,
                    value.provider_cache_write_input_tokens,
                ]
                .map(UsageCount::from),
            ),
            Self::Wide(value) => Some((**value).clone()),
        }
    }
}
