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

//! Verified policy data and the passive descriptors used during compilation.

use std::collections::BTreeMap;

use super::decision::Resources;
use super::{Declared, GroupKind, Policy, Section};
use crate::foundation::digests::sha256_hex;

/// A private child linked into a composed owner (S-G-20).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Member {
    /// The child's name.
    pub name: String,
    /// The import group the owner reads it through.
    pub group: String,
    /// Its metadata other than `category` and `requires_quarry`, sorted by key.
    pub metadata: Vec<(String, String)>,
}

/// The members of `owner` in import order, each with its declaration index.
pub(crate) fn members_of(owner: &Declared, declarations: &[Declared]) -> Vec<(usize, Member)> {
    if !owner.is_owner() {
        return Vec::new();
    }
    let mut members = Vec::new();
    for group in &owner.groups {
        let children: &[usize] = match &group.kind {
            GroupKind::Rule(index) => std::slice::from_ref(index),
            GroupKind::Pack(indices) => indices,
            GroupKind::Value(_) | GroupKind::Call(_) | GroupKind::Undefined => &[],
        };
        for &index in children {
            let child = &declarations[index];
            members.push((
                index,
                Member {
                    name: child.name.clone(),
                    group: group.name.clone(),
                    metadata: member_metadata(&child.metadata),
                },
            ));
        }
    }
    members
}

/// A member's metadata (S-F-27): without `category` and `requires_quarry`, sorted by key.
#[must_use]
pub fn member_metadata(metadata: &[(String, String)]) -> Vec<(String, String)> {
    let mut kept: Vec<(String, String)> = metadata
        .iter()
        .filter(|(key, _)| key != "category" && key != "requires_quarry")
        .cloned()
        .collect();
    kept.sort();
    kept
}

/// Compiler output shared by archive writing, input projection and engine preparation.
pub struct CompiledProgram {
    pub(crate) policy: Policy,
    pub(crate) sections: BTreeMap<String, Section>,
    pub(crate) resources: Resources,
}

impl CompiledProgram {
    /// Collects the facts of a verified policy and its declared input sections.
    #[must_use]
    pub fn new(policy: Policy, sections: BTreeMap<String, Section>) -> Self {
        let resources = Resources {
            models: BTreeMap::new(),
            texts: policy
                .texts()
                .iter()
                .map(|(name, text)| (name.clone(), sha256_hex(text.as_bytes())))
                .collect(),
            transforms: policy
                .transforms()
                .iter()
                .map(|(name, transform)| (name.clone(), transform.identity()))
                .collect(),
        };
        Self {
            policy,
            sections,
            resources,
        }
    }

    /// The verified policy.
    #[must_use]
    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    /// The public rules' declaration indexes, in load order (S-G-8).
    #[must_use]
    pub fn public_rules(&self) -> Vec<usize> {
        self.policy
            .declarations()
            .iter()
            .enumerate()
            .filter(|(_, declaration)| declaration.listed)
            .map(|(index, _)| index)
            .collect()
    }
}
