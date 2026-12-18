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

//! Work recorded by synchronous evaluator tests on their own thread.

use std::cell::RefCell;
use std::collections::HashMap;

/// A unit of evaluator or search work.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Work {
    /// A message copied into a replacement projection.
    DerivedMessage,
    /// A fixed text searched or hashed in a filter.
    FixedTextRead,
    /// Bytes or range storage examined by an interruptible pattern operation.
    PatternCharge,
    /// A search automaton built for an interruptible pattern operation.
    PatternBuild,
    /// A short hybrid regex search's scratch allocated on first use or contention.
    PatternScratch,
    /// A raw match tried by a pattern reader before validation.
    MatchedRange,
    /// A raw match read by an ordered merge or adjacent deduplication.
    MergedRange,
    /// A raw match taken from the ordered merge heap.
    OrderedRange,
    /// A match placed in its source text.
    PlacedSpan,
    /// A span's key read or compared during a union or sort.
    UnionItem,
    /// A JSON node searched for text or a scalar visited while indexing arguments.
    TextValue,
    /// A text searched for a match or count.
    SearchedText,
    /// A text passed to a scalar length operation.
    TextLength,
    /// A nested event-order `parts`, `completions`, or `point_steps` visit.
    OrderStep,
}

/// Work recorded while running one operation.
#[derive(Debug, Default)]
pub struct Counts(HashMap<Work, usize>);

impl Counts {
    /// Returns the number of units recorded for `work`.
    #[must_use]
    pub fn get(&self, work: Work) -> usize {
        self.0.get(&work).copied().unwrap_or(0)
    }
}

#[derive(Default)]
struct Probe {
    counts: Counts,
    limit: Option<(Work, usize)>,
}

thread_local! {
    static PROBE: RefCell<Option<Probe>> = const { RefCell::new(None) };
}

struct Restore(Option<Probe>);

impl Drop for Restore {
    fn drop(&mut self) {
        PROBE.replace(self.0.take());
    }
}

fn run<T>(probe: Probe, execute: impl FnOnce() -> T) -> (T, Counts) {
    let _restore = Restore(PROBE.replace(Some(probe)));
    let outcome = execute();
    let counts = PROBE.take().expect("the work probe is active").counts;
    (outcome, counts)
}

/// Runs an operation with fresh work counts on the current thread.
pub fn measure<T>(execute: impl FnOnce() -> T) -> (T, Counts) {
    run(Probe::default(), execute)
}

/// Runs an operation with counts and a rule deadline that expires at `budget` units of `work`.
pub fn limit<T>(work: Work, budget: usize, execute: impl FnOnce() -> T) -> (T, Counts) {
    run(
        Probe {
            counts: Counts::default(),
            limit: Some((work, budget)),
        },
        execute,
    )
}

pub(crate) fn record(work: Work, amount: usize) {
    PROBE.with_borrow_mut(|probe| {
        if let Some(probe) = probe {
            *probe.counts.0.entry(work).or_default() += amount;
        }
    });
}

pub(crate) fn deadline_armed() -> bool {
    PROBE.with_borrow(|probe| probe.as_ref().is_some_and(|probe| probe.limit.is_some()))
}

pub(crate) fn deadline_reached() -> bool {
    PROBE.with_borrow(|probe| {
        probe.as_ref().is_some_and(|probe| {
            probe
                .limit
                .is_some_and(|(work, budget)| probe.counts.get(work) >= budget)
        })
    })
}
