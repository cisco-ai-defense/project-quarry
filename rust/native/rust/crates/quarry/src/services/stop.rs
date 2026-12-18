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

//! Stop checks and task wakeups used by service workers.

use std::time::Instant;

use crate::foundation::cancel::Cancel;
use crate::foundation::fault::Fault;

#[cfg(feature = "fakes")]
use super::work;

/// The stops a binding's evaluation observes at each primitive and before each call: its
/// deadline (S-B-26) and the scan's cancellation (S-B-28). The match budget's stop is the
/// meter's, read when a timed call opens and at its search checkpoints (S-B-33, S-H-33).
#[derive(Clone, Debug, Default)]
pub struct StopView {
    /// The deadline and the stop it gives: `rule_timeout` with the message of the deadline
    /// that set it (S-B-29).
    pub deadline: Option<(Instant, Fault)>,
    /// Set when the host cancels the scan.
    pub cancelled: Option<Cancel>,
    /// A scan's test clock for the deadline observed on the worker.
    #[cfg(feature = "fakes")]
    #[doc(hidden)]
    pub clock: Option<std::sync::Arc<std::sync::Mutex<Instant>>>,
}

impl StopView {
    /// The stop the binding has reached, if any.
    #[must_use]
    pub fn stopped(&self) -> Option<Fault> {
        if let Some(cancelled) = &self.cancelled
            && cancelled.is_cancelled()
        {
            return Some(Fault::stop(
                crate::foundation::fault::StopKind::Cancelled,
                "the scan was cancelled",
            ));
        }
        #[cfg(feature = "fakes")]
        if work::deadline_reached() {
            return Some(Fault::stop(
                crate::foundation::fault::StopKind::RuleTimeout,
                "the work deadline was reached",
            ));
        }
        self.deadline.as_ref().and_then(|(at, stop)| {
            #[cfg(feature = "fakes")]
            if let Some(clock) = &self.clock {
                let now = *clock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                return (now >= *at).then(|| stop.clone());
            }
            (Instant::now() >= *at).then(|| stop.clone())
        })
    }

    /// The deadline's instant.
    #[must_use]
    pub fn deadline(&self) -> Option<Instant> {
        self.deadline.as_ref().map(|(at, _)| *at)
    }

    pub(crate) fn watches_searches(&self) -> bool {
        #[cfg(feature = "fakes")]
        if work::deadline_armed() {
            return true;
        }
        self.deadline.is_some() || self.cancelled.is_some()
    }
}
