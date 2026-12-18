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

//! The Quarry engine.

#![forbid(unsafe_code)]

pub mod archive;
pub(crate) mod check;
pub mod config;
pub mod engine;
pub mod eval;
pub mod extension;
pub mod foundation;
pub mod input_adapters;
mod ir;
pub mod load;
pub mod pattern;
pub(crate) mod pii;
pub mod program;
pub mod providers;
pub mod services;
pub mod syntax;
pub(crate) mod telemetry;
pub mod template;
pub mod tokens;
pub mod transform;
