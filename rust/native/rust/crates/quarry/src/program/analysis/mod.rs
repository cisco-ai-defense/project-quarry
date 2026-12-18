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

//! Analysis of the original declarations paired with their lowered program.
mod check;
mod graph;
mod requirements;
mod validate;

use super::{Authored, Program};
use crate::services::json::Json;
pub use check::{RuleCheck, Severity, Warning};
pub use requirements::Requirements;

impl Program {
    /// Checks in load order, available for authored loads only.
    #[must_use]
    pub fn check_rules(&self) -> Option<Vec<RuleCheck>> {
        Some(check::check(self, self.authored.as_ref()?))
    }

    /// Build graphs on demand, using each compiled rule's identity.
    #[must_use]
    pub fn source_graphs(&self) -> Option<Vec<Json>> {
        let written = self.authored.as_ref()?;
        self.rules
            .iter()
            .map(|rule| {
                graph::source_graph(
                    self,
                    written,
                    rule.index,
                    &rule.name,
                    &self.identity(rule.index).compiled_sha256,
                )
            })
            .collect()
    }
}
