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

//! The items of a comprehension or a quantifier as their last reads left them
//! ([`super::Run::comprehension`], [`super::Run::item_fold`]). A read of the collection again,
//! at a later walk or round, takes a settled item's value and passes over an item that waits
//! for a class above its ceiling without reading either. Under each ceiling the leading
//! items it passes over are summed up ([`Lead`]), so a read starts after them and a round
//! costs the items whose state can change, not the collection's length.

use smallvec::SmallVec;

use crate::foundation::ir::Cost;
use crate::foundation::scheduling::{Level, Wait};

/// An item as its last read left it, with the dearest own class of the reads that gave it.
pub(super) enum Item<T> {
    /// Not read, read with an error, or read while values are not kept.
    Open,
    /// Settled as `value`; `quiet` when the value decides nothing alone, so a read passes over
    /// it ([`Items::lead`]).
    Settled {
        value: T,
        rank: Cost,
        quiet: bool,
        chars_dropped: usize,
    },
    /// Waiting for a call of the class it holds: under a ceiling below that class its work
    /// up to the ceiling settled, so a read there gives the same (S-B-10).
    Waits(Wait, Cost),
}

impl<T> Item<T> {
    /// Whether a read under `ceiling` passes over the item.
    fn passed(&self, ceiling: Level) -> bool {
        match self {
            Item::Open => false,
            Item::Settled { quiet, .. } => *quiet,
            Item::Waits(wait, _) => wait.level > ceiling,
        }
    }

    fn rank(&self) -> Cost {
        match self {
            Item::Open => Cost::Pure,
            Item::Settled { rank, .. } | Item::Waits(_, rank) => *rank,
        }
    }
}

/// The leading items a read under one ceiling passes over: how many, and what they add.
#[derive(Default)]
pub(super) struct Lead {
    /// How many leading items are passed over.
    pub len: usize,
    /// The characters trimmed by the settled items this read passes over.
    pub chars_dropped: usize,
    /// Counts by wake level and canonical kind for the items above the ceiling.
    waits: SmallVec<[(Wait, u32); 4]>,
    /// How many of them have each rank.
    ranks: [u32; Cost::ALL.len()],
    /// How many of them settled.
    settled: u32,
    /// The settled one whose value a fold takes as its unknown, if any ([`Items::new`]).
    pub unknown: Option<usize>,
}

impl Lead {
    /// The cheapest class an item waits for.
    pub fn wait(&self) -> Option<Wait> {
        self.waits.first().map(|&(wait, _)| wait)
    }

    /// All distinct waits on the lead. Strict fault selection compares their kinds.
    pub fn waits(&self) -> impl Iterator<Item = Wait> + '_ {
        self.waits.iter().map(|&(wait, _)| wait)
    }

    /// The dearest rank among the items.
    pub fn rank(&self) -> Option<Cost> {
        Cost::ALL
            .into_iter()
            .rev()
            .find(|class| self.ranks[*class as usize] > 0)
    }

    /// Whether an item settled.
    pub fn settled(&self) -> bool {
        self.settled > 0
    }

    fn count<T>(&mut self, item: &Item<T>, add: bool) {
        let step = |count: &mut u32| {
            *count = if add { *count + 1 } else { *count - 1 };
        };
        step(&mut self.ranks[item.rank() as usize]);
        match item {
            Item::Open => {}
            Item::Settled { chars_dropped, .. } => {
                step(&mut self.settled);
                if add {
                    self.chars_dropped += chars_dropped;
                } else {
                    self.chars_dropped -= chars_dropped;
                }
            }
            Item::Waits(wait, _) => {
                let wait = wait.above_ceiling();
                match self
                    .waits
                    .binary_search_by_key(&wait.lead_order(), |&(other, _)| other.lead_order())
                {
                    Ok(at) => {
                        step(&mut self.waits[at].1);
                        if self.waits[at].1 == 0 {
                            self.waits.remove(at);
                        }
                    }
                    Err(at) => {
                        assert!(add, "the old wait was counted by this lead");
                        self.waits.insert(at, (wait, 1));
                    }
                }
            }
        }
    }
}

/// A collection's items as their reads left them, with the [`Lead`] of each ceiling.
pub(super) struct Items<T> {
    held: SmallVec<[Item<T>; 1]>,
    leads: Vec<(Level, Lead)>,
    /// Whether a settled value takes the place of the lead's unknown before it.
    replaces: fn(&T, &T) -> bool,
    /// Whether a settled value is an unknown a fold keeps.
    unknown: fn(&T) -> bool,
}

impl<T> Items<T> {
    /// `len` unread items. A settled value for which `unknown` holds is the lead's unknown
    /// when it is the first such, or `replaces` the one before it, as a fold reading them in
    /// order keeps it.
    pub fn new(len: usize, unknown: fn(&T) -> bool, replaces: fn(&T, &T) -> bool) -> Items<T> {
        Items {
            held: std::iter::repeat_with(|| Item::Open).take(len).collect(),
            leads: Vec::new(),
            replaces,
            unknown,
        }
    }

    pub fn get(&self, at: usize) -> &Item<T> {
        &self.held[at]
    }

    pub fn starts_lead(&self, ceiling: Level) -> bool {
        self.held.first().is_some_and(|item| item.passed(ceiling))
    }

    /// The leading items a read under `ceiling` passes over.
    pub fn lead(&mut self, ceiling: Level) -> &Lead {
        let at = if let Some(at) = self.leads.iter().position(|&(level, _)| level == ceiling) {
            at
        } else {
            self.leads.push((ceiling, Lead::default()));
            self.leads.len() - 1
        };
        let lead = &mut self.leads[at].1;
        Self::extend(lead, &self.held, ceiling, self.unknown, self.replaces);
        lead
    }

    /// Item `at` as a read left it.
    pub fn set(&mut self, at: usize, item: Item<T>) {
        let previous = std::mem::replace(&mut self.held[at], item);
        if self.leads.is_empty() {
            return;
        }
        let item = &self.held[at];
        if let (Item::Waits(old, old_rank), Item::Waits(new, new_rank)) = (&previous, item)
            && old.above_ceiling() == new.above_ceiling()
            && old_rank == new_rank
        {
            return;
        }
        let unknown = matches!(item, Item::Settled { value, .. } if (self.unknown)(value));
        for (ceiling, lead) in &mut self.leads {
            // Only a subsequent fold read needs the newly passed suffix.
            if at >= lead.len {
                continue;
            }
            if !item.passed(*ceiling) || lead.unknown == Some(at) {
                // Losing a passed item shortens the prefix. Replacing its selected unknown
                // can change which earlier item wins, so rebuild on the next read.
                *lead = Lead::default();
                continue;
            }
            // Both states are passed here. Their wait, rank and settled totals may differ.
            lead.count(&previous, false);
            lead.count(item, true);
            if let (true, Item::Settled { value, .. }) = (unknown, item) {
                let known = lead
                    .unknown
                    .map(|known| (known, Self::value(&self.held, known)));
                lead.unknown = match known {
                    None => Some(at),
                    Some((known, held)) => {
                        let ahead = (self.replaces)(value, held);
                        let behind = (self.replaces)(held, value);
                        match (ahead, behind) {
                            (true, true) => Some(known.max(at)),
                            (true, false) => Some(at),
                            _ => Some(known),
                        }
                    }
                };
            }
        }
    }

    /// The value of settled item `at`.
    fn value(items: &[Item<T>], at: usize) -> &T {
        match &items[at] {
            Item::Settled { value, .. } => value,
            _ => unreachable!("a lead's unknown is settled"),
        }
    }

    /// Extends `lead` over the items after it that a read under `ceiling` passes over.
    fn extend(
        lead: &mut Lead,
        items: &[Item<T>],
        ceiling: Level,
        unknown: fn(&T) -> bool,
        replaces: fn(&T, &T) -> bool,
    ) {
        while let Some(item) = items.get(lead.len) {
            if !item.passed(ceiling) {
                break;
            }
            if let Item::Settled { value, .. } = item
                && unknown(value)
            {
                let known = lead.unknown.map(|at| Self::value(items, at));
                if known.is_none_or(|known| replaces(value, known)) {
                    lead.unknown = Some(lead.len);
                }
            }
            lead.count(item, true);
            lead.len += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Cost, Item, Items, Level, Wait};

    #[test]
    fn leads_keep_waits_at_every_bucket_and_only_for_visited_ceilings() {
        let levels: Vec<_> = Level::in_mask((1 << 31) - 1).collect();
        let mut items = Items::new(levels.len(), |&()| false, |&(), &()| false);
        for (at, &level) in levels.iter().rev().enumerate() {
            items.set(at, Item::Waits(Wait::held(level), Cost::Paid));
        }
        assert!(items.leads.is_empty());

        for (at, &ceiling) in levels.iter().enumerate() {
            let lead = items.lead(ceiling);
            assert_eq!(lead.len, 30 - at);
            assert_eq!(lead.wait(), levels.get(at + 1).copied().map(Wait::future));
            assert!(!lead.settled(), "held waits do not settle");
            assert_eq!(items.leads.len(), at + 1);
        }

        items.set(0, Item::Waits(Wait::held(levels[15]), Cost::Paid));
        assert_eq!(items.lead(levels[15]).len, 0);
        assert_eq!(items.lead(levels[14]).len, 16);
        items.set(
            0,
            Item::Settled {
                value: (),
                rank: Cost::Pure,
                quiet: true,
                chars_dropped: 4,
            },
        );
        assert_eq!(items.lead(levels[30]).len, 1);
        assert!(items.lead(levels[0]).settled());
        assert_eq!(items.lead(levels[0]).chars_dropped, 4);
    }
}
