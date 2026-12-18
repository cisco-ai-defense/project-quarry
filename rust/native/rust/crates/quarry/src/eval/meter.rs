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

//! Per-binding logical search bytes (S-B-31 to S-B-35).

/// Work allowed for a binding's imported signatures.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Budget {
    /// Initial bytes.
    pub base: u64,
    /// Additional bytes per input character.
    pub per_char: u64,
    /// Maximum total bytes.
    pub cap: u64,
}

impl Budget {
    /// Saturate before applying the configured cap.
    #[must_use]
    pub fn allowance(&self, chars: usize) -> u64 {
        self.cap.min(
            self.base
                .saturating_add(self.per_char.saturating_mul(chars as u64)),
        )
    }
}

/// A binding's matching work.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BudgetReport {
    /// A reservation failed.
    pub exceeded: bool,
    /// Bytes admitted.
    pub spent_bytes: u64,
    /// Final allowance in bytes.
    pub allowance_bytes: u64,
    /// Input characters counted.
    pub chars: usize,
    /// Signatures cut.
    pub cut: u32,
    /// Search attempts, including the first refusal.
    pub calls: u32,
}

/// A binding owns its reservations even when other bindings share pattern jobs.
pub(super) struct MatchMeter {
    budget: Budget,
    frames: Vec<Option<usize>>,
    report: BudgetReport,
}

impl MatchMeter {
    pub(super) fn new(budget: Budget) -> Self {
        Self {
            budget,
            frames: Vec::new(),
            report: BudgetReport {
                allowance_bytes: budget.allowance(0),
                ..BudgetReport::default()
            },
        }
    }

    pub(super) fn cuts(&self) -> bool {
        self.report.exceeded
    }

    pub(super) fn count_frame(&mut self, frame: Option<usize>, chars: impl FnOnce() -> usize) {
        if !self.frames.contains(&frame) {
            self.frames.push(frame);
            self.report.chars = self.report.chars.saturating_add(chars());
            self.report.allowance_bytes = self.budget.allowance(self.report.chars);
        }
    }

    pub(super) fn reserve(&mut self, bytes: usize) -> bool {
        let report = &mut self.report;
        report.calls = report.calls.saturating_add(1);
        let bytes = bytes.max(1) as u64;
        if report.exceeded || bytes > report.allowance_bytes - report.spent_bytes {
            report.exceeded = true;
            return false;
        }
        report.spent_bytes += bytes;
        true
    }

    pub(super) fn report(&self, cut: u32) -> BudgetReport {
        BudgetReport { cut, ..self.report }
    }
}
