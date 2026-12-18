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

//! The scan engine (S-H-1 to
//! S-H-37, S-B-13 to S-B-30): a scan's rule bindings run in parallel on the process's CPU
//! pool, sharing one view of the input, one memo and the calls, which run on the effects
//! runtime and are shared by content key through tier 1 and in-flight sharing.
//!
//! - [`api`] prepares a compiled policy for the facade's scan driver;
//! - [`root`](crate::services::root) holds the process generation's pool, runtime, tier 1 and calls in flight;
//! - `fake` supplies test providers and oracle replies;
//! - [`report`] is the result the scan projects.

pub mod api;
mod cache;
pub mod call;
mod caller;
mod dispatch;
#[cfg(feature = "fakes")]
#[doc(hidden)]
pub use dispatch::Turns;
#[cfg(feature = "fakes")]
pub mod fake;
#[cfg(feature = "fakes")]
#[doc(hidden)]
pub use scan::{ScoreCountEvent, TestQueue};
pub mod report;
#[expect(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "the scan's driver enters the pool (install for prepare and record, \
              in_place_scope for rounds), and its inbox waits on a Condvar for replies; \
              phase 3.4 of the threading design replaces this with per-site marks"
)]
pub(crate) mod scan;

mod call_policy;
#[cfg(test)]
mod deadline_referee;
mod window_heads;

pub use dispatch::UsageRecord;
pub use report::RuleReport;
pub use report::ScanFailure;
pub use report::ScanReport;
pub use report::Timing;
pub use report::Verdict;
pub use report::WindowClassification;
pub use scan::RuleBinding;
pub use scan::ScanError;
pub use scan::ScanHandle;
pub use scan::ScanLimits;
pub use scan::ScanOptions;
pub use scan::Task;
pub(crate) use scan::binding_builder;
pub use scan::contain_future;
