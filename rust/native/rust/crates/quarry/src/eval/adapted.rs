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

//! What one scan's input adapters gave (S-A-22, S-A-36, S-A-41): the values they converted,
//! which admission reads where the input would carry them directly, and the part faults of
//! what they could not supply. The host converts (the Python wrapper calls each adapter once
//! per scan, on the scan's calling thread); nothing here is repaired.

use crate::extension::input::{Adapted, AdaptedFault, FaultKind};
use crate::foundation::failure_type::FailureType;
use std::sync::Arc;

use crate::foundation::fault::Fault;
use crate::load::reads::RuleReads;
use crate::services::json::Json;
use crate::services::json::JsonString;

impl AdaptedFault {
    /// Whether a rule that reads `reads` reads what this fault covers.
    fn read_by(&self, reads: &RuleReads) -> bool {
        self.covers.iter().any(|covered| match covered.as_str() {
            "messages" => reads.chat || self.kind != FaultKind::Conversion && reads.tools,
            "tools" => reads.tools,
            section => reads.sections.contains(section),
        })
    }

    /// Whether it ends the scan when every selected rule reads it (S-A-41): what an adapter
    /// fills, except a returned section's own fault, which is a section fault.
    fn ends_the_scan(&self) -> bool {
        self.kind != FaultKind::Returned
            || self
                .covers
                .iter()
                .any(|covered| matches!(covered.as_str(), "messages" | "tools"))
    }
}

/// How the adapters' faults end a scan before any rule runs.
pub enum Ending<'a> {
    /// An `invalid_input` fault: the scan is invalid with its message.
    Invalid(&'a Fault),
    /// An adapter's own error: the scan's one failure is the adapter's, named
    /// `input_adapter:<key>`, and the scan's `error` is the text given.
    Failed {
        /// `input_adapter:<key>`.
        name: String,
        /// The failure, with the error's class as its message.
        fault: Fault,
        /// `Input adapter '<name>' failed: <class>`.
        error: String,
    },
}

impl Adapted {
    /// `input` with each converted value where admission reads it: `messages` and `tools` as
    /// keys of the input object, a section under its namespace's object, which is added when
    /// the input carries none. A namespace the input carries as something other than an
    /// object keeps its fault, so the section is not added there.
    #[must_use]
    pub(crate) fn apply(&self, input: &Json) -> Option<Json> {
        if self.values.is_empty() {
            return None;
        }
        let Json::Object(entries) = input else {
            return None;
        };
        let mut entries: Vec<(JsonString, Json)> = entries.to_vec();
        for (fills, value) in &self.values {
            let Some((namespace, name)) = fills.split_once('.') else {
                entries.push((JsonString::new(fills), value.clone()));
                continue;
            };
            let member = (JsonString::new(name), value.clone());
            match entries.iter_mut().find(|(key, _)| &*key.text == namespace) {
                Some((_, Json::Object(members))) => {
                    let mut extended = members.to_vec();
                    extended.push(member);
                    *members = Arc::from(extended);
                }
                Some(_) => {}
                None => entries.push((
                    JsonString::new(namespace),
                    Json::Object(Arc::from([member])),
                )),
            }
        }
        Some(Json::Object(Arc::from(entries)))
    }

    /// The fault a rule that reads `reads` fails with, if it reads what a fault covers.
    #[must_use]
    pub(crate) fn fault_of(&self, reads: &RuleReads) -> Option<&Fault> {
        self.faults
            .iter()
            .find(|fault| fault.read_by(reads))
            .map(|fault| &fault.fault)
    }

    /// The fault of section `section`, which admission holds as the section's part, so that
    /// a flow's clock and the timeline read it as faulty (S-A-35, S-A-41).
    #[must_use]
    pub(crate) fn section_fault(&self, section: &str) -> Option<&Fault> {
        self.faults
            .iter()
            .find(|fault| fault.covers.iter().any(|covered| covered == section))
            .map(|fault| &fault.fault)
    }

    /// How the faults end the scan of the selected rules, whose reads `selected` holds with
    /// the sections each reads only as a flow's clock, if one is read by every one of them
    /// (S-A-41).
    #[must_use]
    pub(crate) fn ending(&self, selected: &[RuleReads]) -> Option<Ending<'_>> {
        if selected.is_empty() {
            return None;
        }
        let fault = self.faults.iter().find(|fault| {
            fault.ends_the_scan() && selected.iter().all(|reads| fault.read_by(reads))
        })?;
        Some(if fault.fault.failure_type == FailureType::InvalidInput {
            Ending::Invalid(&fault.fault)
        } else {
            Ending::Failed {
                name: format!("input_adapter:{}", fault.key),
                fault: Fault::error(fault.fault.failure_type, Arc::clone(&fault.error_class)),
                error: format!(
                    "Input adapter {} failed: {}",
                    crate::foundation::quoting::py_repr_str(&fault.name),
                    fault.error_class
                ),
            }
        })
    }
}
