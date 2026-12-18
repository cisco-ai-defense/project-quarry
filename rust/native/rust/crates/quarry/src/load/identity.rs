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

//! `rule_sha256` (S-F-39): the hash of each public rule's source, as `quarry hash` prints it
//! and `DSLScanner.rule_identity(name).rule_sha256` reports it. Only parsing and linking run,
//! so no model configuration is needed.

use super::{LoadError, Source, Version, declared, link};
use crate::check;

/// Each public rule's `rule_sha256`, in load order, as a loaded policy's declarations hold
/// it ([`Hashes`](super::Hashes)).
///
/// # Errors
///
/// The first parse or composition error, as a load reports it.
///
/// # Panics
///
/// When a linked declaration has no hashes, which a load from sources gives every one.
pub fn rule_sha256(
    sources: &[Source],
    version: &Version,
) -> Result<Vec<(String, String)>, LoadError> {
    let declarations = super::Authored::parse(sources)?.declarations;
    check::well_formed(&declarations)?;
    let linked = link::link(declarations, version)?;
    Ok(declared::declared(&linked.declarations)
        .into_iter()
        .filter(declared::Declared::is_public_rule)
        .map(|declaration| {
            let hashes = declaration
                .hashes
                .expect("a policy loaded from sources holds every declaration's hashes");
            (declaration.name, hashes.rule_sha256)
        })
        .collect())
}
