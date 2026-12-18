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

//! Facade trace initialization and report mapping.

mod export;
mod settings;

use crate::foundation::failure_type::FailureType;
use crate::foundation::fault::FaultReason;
use std::time::Instant;

use crate::engine::{ScanError, ScanReport};
use crate::services::telemetry::{Delivery, ScanSpan, ScanTrace};

pub(crate) fn validate_environment() -> Result<(), crate::config::ConfigurationError> {
    settings::validate_environment().map_err(|field| {
        crate::config::ConfigurationError::at(
            field,
            format!("OpenTelemetry setting {field} is invalid"),
        )
        .with_reason(crate::config::Reason::InvalidTelemetrySetting)
    })
}

impl Delivery for export::Pipeline {
    fn deliver(&self, trace: Vec<opentelemetry_sdk::trace::SpanData>) {
        self.submit(trace);
    }
}

impl ScanSpan {
    #[must_use]
    pub fn start(
        called: impl FnOnce() -> Instant,
        parent: Option<&str>,
        state: Option<&str>,
    ) -> Self {
        let Some(active) = export::active() else {
            return Self::off();
        };
        Self::start_with(called, parent, state, || {
            let pipeline = export::pipeline(active)?;
            Some((&pipeline.tracer, pipeline))
        })
    }
}

impl ScanTrace {
    pub fn outcome(&self, outcome: Result<&ScanReport, &ScanError>) {
        match outcome {
            Err(ScanError::Cache(error)) if error.timed_out() => {
                let reason = Some(FaultReason::SharedCacheTimeout);
                self.limit(FailureType::RuleTimeout, reason, None, "shared_cache");
                self.fail_with_reason("rule_timeout", reason);
            }
            Err(error) => self.fail(error.error_type()),
            Ok(report) => {
                if let Some(timing) = report.timing {
                    self.timing(timing.cpu_ms, timing.queue_ms);
                }
                if let Some(error) = report
                    .error
                    .as_ref()
                    .map(|error| error.code)
                    .or(report.validation_error.as_ref().map(|_| "invalid_input"))
                    .or(report
                        .adapter_error
                        .as_ref()
                        .map(|_| "input_adapter_failed"))
                    .or_else(|| {
                        report
                            .rules
                            .iter()
                            .find_map(|rule| rule.failure().map(|(kind, _)| kind))
                    })
                {
                    self.fail(error);
                }
            }
        }
    }
}
