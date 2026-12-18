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

//! Outcomes (S-B-1): every boolean position resolves to true, false or unknown with a reason,
//! and a reason is an error or a stop with its failure type, its message and the canonical
//! position of the leaf that produced it (S-B-6, S-B-10).

use std::cmp::Ordering;
use std::sync::Arc;

use crate::foundation::fault::{FailedModelCall, Fault};
use crate::foundation::ir::Cost;

/// An unknown's reason: the fault and the canonical position of the leaf that produced it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reason {
    /// The fault.
    pub fault: Fault,
    /// The leaf's cost class, the first key of canonical order (S-B-10).
    pub class: Cost,
    /// The leaf's source path from the root: operand positions and element indexes.
    pub path: Arc<[u32]>,
}

impl Reason {
    /// Whether `self` dominates `other` (S-B-6): a stop dominates every error, `unsupported`
    /// included; among errors, a feature this version does not run yet dominates the others,
    /// since the unsupported operation might have decided the rule; then, among stops or among errors
    /// of one rank, the one first in canonical order.
    #[must_use]
    pub fn dominates(&self, other: &Reason) -> bool {
        match (self.fault.is_stop(), other.fault.is_stop()) {
            (true, false) => return true,
            (false, true) => return false,
            _ => {}
        }
        match (self.fault.is_unsupported(), other.fault.is_unsupported()) {
            (true, false) => true,
            (false, true) => false,
            _ => (self.class, &*self.path).cmp(&(other.class, &*other.path)) != Ordering::Greater,
        }
    }
}

/// A boolean position's value (S-B-1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Truth {
    /// True.
    True,
    /// False.
    False,
    /// Unknown, with its dominant reason.
    Unknown(Arc<Reason>),
}

impl Fault {
    /// Attribute a model-call failure to its reader, keeping a nested call's provenance.
    pub(crate) fn note_model_call(&mut self, alias: &str, stage: &'static str) {
        if !self.is_stop()
            && self.model_calls.is_none()
            && (self.failure_type.as_str() == "internal"
                || crate::providers::error::normalize(Some(self.failure_type.as_str()))
                    == self.failure_type.as_str())
        {
            self.model_calls = Some(Arc::from([FailedModelCall {
                alias: Arc::from(alias),
                stage,
                required: true,
            }]));
        }
    }
}
