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

//! Service values and contracts shared by Quarry's runtime components.

pub(crate) mod accounting;
pub mod cache;
pub mod cached_reply;
pub mod call;
pub mod conversation;
pub mod effect;
pub(crate) mod execution;
pub mod flight;
pub mod json;
pub mod root;
pub mod shared;
pub(crate) mod shared_reads;
pub mod span;
pub mod stop;
pub mod telemetry;
mod usage;
pub mod value;
mod window_rows;
pub mod windowing;
#[cfg(feature = "fakes")]
pub mod work;

pub mod direct;
