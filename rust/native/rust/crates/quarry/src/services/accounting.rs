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

//! Inspection-local attribution of live model attempts.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Instant;

use super::usage::UsageCount;

/// Lowercase HTTP names and their textual values in response order.
pub type ResponseHeaders = BTreeMap<String, Vec<String>>;

/// Captured HTTP responses by billing group, then submitting alias, one entry per attempt
/// with at least one captured field.
pub type ResponseAttribution = BTreeMap<String, BTreeMap<String, Vec<ResponseHeaders>>>;

/// The usage ledger shared by scans in one inspection.
#[derive(Clone, Default)]
pub struct InspectionUsage(Arc<Mutex<Ledger>>);

impl std::fmt::Debug for InspectionUsage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InspectionUsage").finish_non_exhaustive()
    }
}

/// A scan's selections in an inspection-wide usage ledger.
#[derive(Clone, Debug)]
pub struct UsageGroups {
    inspection: InspectionUsage,
    bindings: BTreeMap<String, Vec<String>>,
}

impl UsageGroups {
    /// Associates each binding with the groups that bill its calls.
    #[must_use]
    pub fn new(inspection: InspectionUsage, bindings: BTreeMap<String, Vec<String>>) -> Self {
        Self {
            inspection,
            bindings,
        }
    }

    pub(crate) fn flight(
        &self,
        binding: &str,
        alias: &Arc<str>,
        cutoff: &Arc<UsageCutoff>,
    ) -> Option<FlightUsage> {
        let groups = self.bindings.get(binding)?;
        Some(self.inspection.flight(groups, alias, cutoff))
    }

    pub(crate) fn read(&self, binding: &str, flight: &FlightUsage) {
        if let Some(groups) = self.bindings.get(binding) {
            self.inspection.read(flight, groups);
        }
    }
}

#[derive(Debug, Default)]
struct Ledger {
    flights: Vec<UsageCount>,
    responses: BTreeMap<usize, (Arc<str>, Vec<ResponseHeaders>)>,
    groups: BTreeMap<String, BTreeSet<usize>>,
}

/// Shared by all flights submitted by one scan. A scan without a deadline stops
/// accepting new usage at the beginning of teardown.
#[derive(Debug)]
pub(crate) struct UsageCutoff {
    deadline: Option<Instant>,
    closed: AtomicBool,
}

impl UsageCutoff {
    pub(crate) fn new(deadline: Option<Instant>) -> Self {
        Self {
            deadline,
            closed: AtomicBool::new(false),
        }
    }

    pub(crate) fn close(&self) -> Option<Instant> {
        if self.deadline.is_none() {
            self.closed.store(true, Ordering::Release);
        }
        self.deadline
    }

    fn accepts_usage(&self) -> bool {
        self.deadline.map_or_else(
            || !self.closed.load(Ordering::Acquire),
            |deadline| Instant::now() < deadline,
        )
    }
}

impl InspectionUsage {
    /// Includes selected groups, even when their bindings never call a model.
    pub fn include(&self, groups: impl IntoIterator<Item = String>) {
        let mut ledger = lock(&self.0);
        for group in groups {
            ledger.groups.entry(group).or_default();
        }
    }

    fn flight(
        &self,
        submitters: &[String],
        alias: &Arc<str>,
        cutoff: &Arc<UsageCutoff>,
    ) -> FlightUsage {
        let mut ledger = lock(&self.0);
        let index = ledger.flights.len();
        ledger.flights.push(UsageCount::default());
        ledger.attribute(index, submitters);
        FlightUsage(Arc::new(LiveFlight {
            ledger: Arc::downgrade(&self.0),
            alias: Arc::clone(alias),
            index,
            cutoff: Arc::clone(cutoff),
        }))
    }

    pub(crate) fn read(&self, flight: &FlightUsage, readers: &[String]) {
        if std::ptr::eq(flight.0.ledger.as_ptr(), Arc::as_ptr(&self.0)) {
            lock(&self.0).attribute(flight.0.index, readers);
        }
    }

    /// Captured response headers for this inspection. Cached results add no responses.
    #[must_use]
    pub fn response_headers(&self) -> ResponseAttribution {
        let ledger = lock(&self.0);
        let mut result = ResponseAttribution::new();
        for (group, flights) in &ledger.groups {
            for index in flights {
                if let Some((alias, responses)) = ledger.responses.get(index) {
                    result
                        .entry(group.clone())
                        .or_default()
                        .entry(alias.to_string())
                        .or_default()
                        .extend_from_slice(responses);
                }
            }
        }
        result
    }

    /// Returns the known input counts, by group, for this inspection.
    #[must_use]
    pub fn token_counts(&self) -> BTreeMap<String, UsageCount> {
        let ledger = lock(&self.0);
        ledger
            .groups
            .iter()
            .map(|(group, flights)| {
                let sum = flights.iter().fold(UsageCount::default(), |sum, index| {
                    sum.plus(&ledger.flights[*index])
                });
                (group.clone(), sum)
            })
            .collect()
    }
}

impl Ledger {
    fn attribute(&mut self, flight: usize, groups: &[String]) {
        for group in groups {
            self.groups.entry(group.clone()).or_default().insert(flight);
        }
    }
}

/// Stored on the live flight only. A cached reply cannot carry it into a later scan.
#[derive(Clone, Debug)]
pub(crate) struct FlightUsage(Arc<LiveFlight>);

#[derive(Debug)]
struct LiveFlight {
    ledger: Weak<Mutex<Ledger>>,
    alias: Arc<str>,
    index: usize,
    cutoff: Arc<UsageCutoff>,
}

impl FlightUsage {
    pub(crate) fn start(&self) -> AttemptUsage {
        AttemptUsage {
            flight: self.clone(),
            recorded: AtomicBool::new(false),
        }
    }
}

/// Records the input count of one physical attempt independently of the reply channel.
#[derive(Debug)]
pub struct AttemptUsage {
    flight: FlightUsage,
    recorded: AtomicBool,
}

impl AttemptUsage {
    pub(crate) fn capture(&self, headers: ResponseHeaders) {
        let flight = &self.flight.0;
        if let Some(ledger) = flight.ledger.upgrade() {
            let mut ledger = lock(&ledger);
            if flight.cutoff.accepts_usage() {
                ledger
                    .responses
                    .entry(flight.index)
                    .or_insert_with(|| (Arc::clone(&flight.alias), Vec::new()))
                    .1
                    .push(headers);
            }
        }
    }

    /// Keeps the first verified count for the attempt.
    pub fn input(&self, count: &UsageCount) {
        if !self.recorded.swap(true, Ordering::Relaxed)
            && let Some(ledger) = self.flight.0.ledger.upgrade()
        {
            let mut ledger = lock(&ledger);
            if self.flight.0.cutoff.accepts_usage() {
                let total = &mut ledger.flights[self.flight.0.index];
                *total = total.plus(count);
            }
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
