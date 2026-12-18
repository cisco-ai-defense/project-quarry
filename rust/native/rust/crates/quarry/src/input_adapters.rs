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

//! Input adapters at load (S-A-22, S-A-36): the `adapters:` configuration
//! maps a conversation key to the input adapter that converts the native value carried under
//! it into declared sections, `messages` or `tools`. The host supplies each adapter (the
//! Python wrapper resolves it from the host's mapping or an installed entry point); this
//! module checks what each declares against the configuration and adds the sections it
//! declares itself. A configuration that names
//! an adapter no host supplied, as in the pure-Rust binary, fails to load.

use std::collections::{BTreeMap, BTreeSet};

use indexmap::IndexMap;

use crate::config::{Configuration, InputDeclaration, input_declaration};
use crate::extension::input::AdapterSpec;
use crate::foundation::quoting::py_repr_str;
use crate::load::{ErrorClass, LoadError};
use crate::program::ReadKeys;

/// The keys the input object itself uses, which no adapter key may take (S-A-22).
const CONVERSATION_KEYS: [&str; 4] = ["messages", "tools", "timeline", "functions"];

/// A loaded input adapter: its conversation key, name, version and the sections it fills.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputAdapter {
    /// The conversation key whose native value it converts.
    pub key: String,
    /// Its name.
    pub name: String,
    /// Its version.
    pub version: String,
    /// The sections it fills, as it declares them.
    pub sections: Vec<String>,
}

impl InputAdapter {
    pub(crate) fn archive_identity(&self) -> crate::archive::AdapterIdentity<'_> {
        crate::archive::AdapterIdentity {
            key: &self.key,
            name: &self.name,
            version: &self.version,
            sections: &self.sections,
        }
    }

    /// The sections of this adapter that the rules reading `read` read: `messages` when they
    /// read the chat, `tools` when they read the tools, and each read section.
    #[must_use]
    pub fn read_sections(&self, read: &ReadKeys) -> Vec<String> {
        self.sections
            .iter()
            .filter(|section| match section.as_str() {
                "messages" | "tools" => read.keys.contains(section.as_str()),
                _ => section.split_once('.').is_some_and(|(namespace, name)| {
                    read.members
                        .get(namespace)
                        .is_some_and(|members| members.contains(name))
                }),
            })
            .cloned()
            .collect()
    }
}

/// The adapters of `config`'s `adapters:` entries, in their order, from `supplied` (by
/// conversation key), and the declarations they add to `config.inputs`, in that order.
///
/// # Errors
///
/// A `ConfigurationError` for a key the conversation itself uses, a key no adapter was
/// supplied for, an adapter that declares another name, a declaration outside the grammar or
/// of a section declared already, a filled section no input declares, a section two adapters
/// fill, and a key that is the name of an input namespace.
pub fn load(
    config: &Configuration,
    supplied: &BTreeMap<String, AdapterSpec>,
) -> Result<(Vec<InputAdapter>, IndexMap<String, InputDeclaration>), LoadError> {
    load_declared(
        config
            .adapters
            .iter()
            .map(|(key, entry)| (key.as_str(), entry.adapter.as_str())),
        config.inputs.keys().cloned(),
        supplied,
    )
}

pub(crate) fn load_declared<'a>(
    configured: impl IntoIterator<Item = (&'a str, &'a str)>,
    existing_sections: impl IntoIterator<Item = String>,
    supplied: &BTreeMap<String, AdapterSpec>,
) -> Result<(Vec<InputAdapter>, IndexMap<String, InputDeclaration>), LoadError> {
    let fail = |message: String| LoadError::new(ErrorClass::Configuration, message);
    let mut declared: BTreeSet<String> = existing_sections.into_iter().collect();
    let mut added = IndexMap::new();
    let mut owners: BTreeMap<&str, &str> = BTreeMap::new();
    let mut loaded = Vec::new();
    for (key, name) in configured {
        if CONVERSATION_KEYS.contains(&key) {
            return Err(fail(format!(
                "Adapter key '{key}' is a key the conversation itself uses"
            )));
        }
        let Some(spec) = supplied.get(key) else {
            let mut available: Vec<&str> = supplied.values().map(|s| s.name.as_str()).collect();
            available.sort_unstable();
            available.dedup();
            let available = if available.is_empty() {
                "none".to_owned()
            } else {
                available.join(", ")
            };
            return Err(fail(format!(
                "Adapter key '{key}' names input adapter '{name}', which is not available; \
                 available: {available}"
            )));
        };
        if spec.name != name {
            return Err(fail(format!(
                "Input adapter '{name}' declares the name {}; register it under the name it \
                 declares",
                py_repr_str(&spec.name)
            )));
        }
        for (section, raw) in &spec.declarations {
            if declared.contains(section) {
                return Err(fail(format!(
                    "Input adapter '{name}' declares '{section}', which is declared already"
                )));
            }
            let raw = raw.as_ref().map_err(|message| fail(message.clone()))?;
            let declaration =
                input_declaration(section, raw).map_err(|error| fail(error.message))?;
            declared.insert(section.clone());
            added.insert(section.clone(), declaration);
        }
        for section in &spec.sections {
            if !matches!(section.as_str(), "messages" | "tools") && !declared.contains(section) {
                return Err(fail(format!(
                    "Input adapter '{name}' fills '{section}', which no input declares"
                )));
            }
            if let Some(owner) = owners.insert(section, key) {
                return Err(fail(format!(
                    "Adapter keys '{owner}' and '{key}' both fill '{section}'"
                )));
            }
        }
        loaded.push(InputAdapter {
            key: key.to_owned(),
            name: name.to_owned(),
            version: spec.version.clone(),
            sections: spec.sections.clone(),
        });
    }
    // A key a namespace holds would be read as that namespace's sections, never converted.
    let namespaces: BTreeSet<&str> = declared
        .iter()
        .filter_map(|section| section.split_once('.').map(|(namespace, _)| namespace))
        .collect();
    if let Some(adapter) = loaded
        .iter()
        .find(|adapter| namespaces.contains(adapter.key.as_str()))
    {
        return Err(fail(format!(
            "Adapter key '{}' is the name of an input namespace",
            adapter.key
        )));
    }
    Ok((loaded, added))
}
