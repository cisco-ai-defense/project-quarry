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

//! Membership and rank for the whole encoding's exact cut coordinates (S-E-46).

#[cfg(kani)]
mod kani_proofs;

const WORD: usize = u64::BITS as usize;

pub(super) struct Marks(Vec<u64>);

impl Marks {
    pub(super) fn new(len: usize) -> Self {
        Self(vec![0; len.div_ceil(WORD)])
    }

    pub(super) fn set(&mut self, at: usize) {
        self.0[at / WORD] |= 1 << (at % WORD);
    }

    pub(super) fn contains(&self, at: usize) -> bool {
        self.0[at / WORD] & (1 << (at % WORD)) != 0
    }

    pub(super) fn count(&self) -> usize {
        self.0.iter().map(|word| word.count_ones() as usize).sum()
    }
}

struct Ranked {
    marks: Marks,
    /// Number of set bits before each word, with the total at the end.
    prefix: Vec<usize>,
}

impl Ranked {
    fn new(marks: Marks) -> Self {
        let mut prefix = Vec::with_capacity(marks.0.len() + 1);
        let mut count = 0;
        prefix.push(count);
        for word in &marks.0 {
            count += word.count_ones() as usize;
            prefix.push(count);
        }
        Self { marks, prefix }
    }

    fn len(&self) -> usize {
        *self.prefix.last().expect("rank index has a total")
    }

    fn before(&self, position: usize) -> usize {
        let word = position / WORD;
        let Some(bits) = self.marks.0.get(word) else {
            return self.len();
        };
        let mask = (1u64 << (position % WORD)) - 1;
        self.prefix[word] + (bits & mask).count_ones() as usize
    }

    fn at(&self, rank: usize) -> usize {
        let word = self.prefix.partition_point(|&n| n <= rank) - 1;
        let mut bits = self.marks.0[word];
        for _ in self.prefix[word]..rank {
            bits &= bits - 1;
        }
        word * WORD + bits.trailing_zeros() as usize
    }

    fn allocated_bytes(&self) -> usize {
        self.marks.0.capacity() * size_of::<u64>() + self.prefix.capacity() * size_of::<usize>()
    }
}

pub(super) struct Positions {
    storage: PositionStorage,
}

enum PositionStorage {
    Sparse(Box<[usize]>),
    Dense(Ranked),
    Consecutive(usize),
}

impl Positions {
    pub(super) fn len(&self) -> usize {
        match &self.storage {
            PositionStorage::Sparse(positions) => positions.len(),
            PositionStorage::Dense(positions) => positions.len(),
            PositionStorage::Consecutive(count) => *count,
        }
    }

    pub(super) fn before(&self, position: usize) -> usize {
        match &self.storage {
            PositionStorage::Sparse(positions) => positions.partition_point(|&p| p < position),
            PositionStorage::Dense(positions) => positions.before(position),
            PositionStorage::Consecutive(count) => position.saturating_sub(1).min(*count),
        }
    }

    pub(super) fn at(&self, rank: usize) -> usize {
        match &self.storage {
            PositionStorage::Sparse(positions) => positions[rank],
            PositionStorage::Dense(positions) => positions.at(rank),
            PositionStorage::Consecutive(count) => {
                assert!(rank < *count);
                rank + 1
            }
        }
    }

    fn allocated_bytes(&self) -> usize {
        match &self.storage {
            PositionStorage::Sparse(positions) => size_of_val(&**positions),
            PositionStorage::Dense(positions) => positions.allocated_bytes(),
            PositionStorage::Consecutive(_) => 0,
        }
    }
}

/// Non-empty token offsets (`end > start`) in encoding order. Only ordered
/// starts and ends support bisection.
enum Covering {
    /// Every covering token occupies `offsets[range]` contiguously (the common case,
    /// including leading/trailing `(0, 0)` special tokens): zero allocation.
    Slice(std::ops::Range<usize>),
    /// Filtered copy used only when `offsets` contains interior zero-width tokens.
    Filtered(Box<[(usize, usize)]>),
    Unordered,
    CodePoints,
}

impl Covering {
    fn new(offsets: &[(usize, usize)]) -> Self {
        let mut first = None;
        let mut last = 0;
        let mut contiguous = true;
        for (index, &(start, end)) in offsets.iter().enumerate() {
            if end <= start {
                continue;
            }
            if first.is_none() {
                first = Some(index);
            } else {
                let previous = offsets[last - 1];
                if start < previous.0 || end < previous.1 {
                    return Self::Unordered;
                }
                contiguous &= index == last;
            }
            last = index + 1;
        }
        let Some(first) = first else {
            return Self::Slice(0..0);
        };
        if contiguous {
            return Self::Slice(first..last);
        }
        let pairs: Vec<(usize, usize)> = offsets[first..last]
            .iter()
            .copied()
            .filter(|&(start, end)| end > start)
            .collect();
        Self::Filtered(pairs.into_boxed_slice())
    }

    fn tokens_inside(&self, offsets: &[(usize, usize)], start: usize, end: usize) -> usize {
        if start >= end {
            return 0;
        }
        let pairs = match self {
            Self::Slice(range) => &offsets[range.clone()],
            Self::Filtered(pairs) => pairs,
            Self::Unordered => {
                return offsets
                    .iter()
                    .filter(|&&(a, b)| start <= a && a < b && b <= end)
                    .count();
            }
            Self::CodePoints => return end - start,
        };
        let first = pairs.partition_point(|&(a, _)| a < start);
        let last = pairs.partition_point(|&(_, b)| b <= end);
        last.saturating_sub(first)
    }

    fn allocated_bytes(&self) -> usize {
        match self {
            Self::Slice(_) | Self::Unordered | Self::CodePoints => 0,
            Self::Filtered(pairs) => size_of_val(&**pairs),
        }
    }
}

/// Exact positions, with whitespace ranked separately, and counts of text-covering tokens.
pub(in crate::tokens) struct Boundaries {
    pub(super) white: Positions,
    pub(super) all: Positions,
    covering: Covering,
}

impl Boundaries {
    pub(super) fn new(
        text: &str,
        length: usize,
        offsets: &[(usize, usize)],
        after_space: bool,
    ) -> Self {
        let positions = offsets
            .iter()
            .flat_map(|&(start, end)| [start, end])
            .filter(|&point| point > 0 && point < length);
        let (white, all) = if offsets.len() >= 4_096 && length.div_ceil(WORD) <= offsets.len() / 4 {
            let mut all = Marks::new(length);
            for point in positions {
                all.set(point);
            }
            let mut white = Marks::new(length);
            let mut previous = false;
            for (point, character) in text.chars().enumerate() {
                let space = character.is_whitespace();
                if (space || after_space && previous) && all.contains(point) {
                    white.set(point);
                }
                previous = space;
            }
            (
                PositionStorage::Dense(Ranked::new(white)),
                PositionStorage::Dense(Ranked::new(all)),
            )
        } else {
            let mut all: Vec<_> = positions.collect();
            all.sort_unstable();
            all.dedup();
            let mut chars = text.chars();
            let mut at = 0;
            let white = all
                .iter()
                .copied()
                .filter(|&point| {
                    let before = chars.nth(point - at - 1);
                    at = point;
                    chars.clone().next().is_some_and(char::is_whitespace)
                        || after_space && before.is_some_and(char::is_whitespace)
                })
                .collect();
            (
                PositionStorage::Sparse(white),
                PositionStorage::Sparse(all.into_boxed_slice()),
            )
        };
        Self {
            white: Positions { storage: white },
            all: Positions { storage: all },
            covering: Covering::new(offsets),
        }
    }

    pub(super) fn code_points(text: &str, length: usize, after_space: bool) -> Self {
        let mut white = Marks::new(length);
        let mut previous = false;
        for (point, character) in text.chars().enumerate() {
            let space = character.is_whitespace();
            if point > 0 && (space || after_space && previous) {
                white.set(point);
            }
            previous = space;
        }
        Self {
            white: Positions {
                storage: PositionStorage::Dense(Ranked::new(white)),
            },
            all: Positions {
                storage: PositionStorage::Consecutive(length.saturating_sub(1)),
            },
            covering: Covering::CodePoints,
        }
    }

    pub(super) fn needs_offsets(&self) -> bool {
        !matches!(self.covering, Covering::CodePoints)
    }

    pub(super) fn tokens_inside(
        &self,
        offsets: &[(usize, usize)],
        start: usize,
        end: usize,
    ) -> usize {
        self.covering.tokens_inside(offsets, start, end)
    }

    pub(super) fn allocated_bytes(&self) -> u64 {
        (self.white.allocated_bytes()
            + self.all.allocated_bytes()
            + self.covering.allocated_bytes()) as u64
    }
}
