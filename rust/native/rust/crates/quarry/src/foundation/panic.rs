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

//! Evaluation stack sizing and panic diagnostics.

/// The stack an evaluation needs: evaluation recurses along the expanded condition, which
/// well-formedness bounds at 600 levels (S-F-41), as the loader's does. Evaluation
/// runs on a thread with at least this stack whatever the caller's thread has.
pub const EVALUATION_STACK: usize = 64 * 1024 * 1024;

/// A panic's message, when it carries one, else `a defect`: the summary each fault boundary
/// (a round, a transport, a scan, the command line and the Python module's) reports.
#[must_use]
pub fn panic_text(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<&str>()
        .map(|text| (*text).to_owned())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a defect".to_owned())
}
