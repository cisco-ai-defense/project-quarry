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

//! Inference configuration beside a rule file or in a rule directory (S-G-68).
//! A host reads this YAML 1.2 file only when the caller supplies no inference backend.

use std::path::{Path, PathBuf};

use super::{Configuration, ConfigurationError, Node, Result, Value, yaml};

/// The file a rule directory, or the directory of a rule file, may hold.
pub const INFERENCE_CONFIG_FILENAME: &str = "quarry_inference.yaml";

/// `Path.resolve()`: the canonical path when it exists, else the path made absolute.
fn resolved(path: &Path) -> PathBuf {
    crate::foundation::files::canonical_path(path).unwrap_or_else(|_| {
        std::env::current_dir().map_or_else(|_| path.to_path_buf(), |dir| dir.join(path))
    })
}

/// The inference configuration beside `rule_paths`, or None when there is none: each
/// configured directory and the directory of each configured rule file is searched. A path
/// that does not exist is left to the scanner, which reports it.
///
/// # Errors
///
/// Two rule paths that each carry one, since picking one would be arbitrary, and one that is
/// there but cannot be read: a dangling link, or an entry that is not a regular file.
pub fn inference_config_path(rule_paths: &[PathBuf]) -> Result<Option<PathBuf>> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for path in rule_paths {
        let directory = if path.is_file() {
            path.parent().map_or_else(PathBuf::new, Path::to_path_buf)
        } else {
            path.clone()
        };
        let candidate = resolved(&directory.join(INFERENCE_CONFIG_FILENAME));
        if !candidates.contains(&candidate) {
            candidates.push(candidate);
        }
    }
    // Only a missing path is absent. One that is there but cannot be read fails: a link that
    // leads to itself or to a missing file, or an entry that is not a regular file.
    let mut found: Vec<PathBuf> = Vec::new();
    for candidate in candidates {
        match std::fs::metadata(&candidate) {
            Ok(metadata) if metadata.is_file() => found.push(candidate),
            Ok(_) => {
                return Err(of_file(
                    &candidate,
                    format!("{} cannot be read: not a regular file", candidate.display()),
                ));
            }
            Err(error)
                if error.kind() == std::io::ErrorKind::NotFound
                    && std::fs::symlink_metadata(&candidate).is_err() => {}
            Err(error) => return Err(unreadable(&candidate, &error)),
        }
    }
    if found.len() > 1 {
        let names: Vec<String> = found.iter().map(|p| p.display().to_string()).collect();
        return Err(ConfigurationError {
            message: format!(
                "Multiple {INFERENCE_CONFIG_FILENAME} files found under the configured rule \
                 paths: {}. At most one may configure inference",
                names.join(", ")
            ),
            paths: names,
            ..ConfigurationError::new(String::new())
        });
    }
    Ok(found.into_iter().next())
}

/// The document of the inference file at `path`, read as plain YAML 1.2 by the reader every
/// configuration file is read with.
///
/// # Errors
///
/// A file that cannot be read, is not YAML (with the line and column), or is not a mapping.
pub fn inference_document(path: &Path) -> Result<Node> {
    let bytes = std::fs::read(path).map_err(|error| unreadable(path, &error))?;
    let document = yaml::read_bytes(&bytes).map_err(|error| ConfigurationError {
        position: Some((error.line, error.column)),
        field: error.field.clone(),
        ..of_file(
            path,
            format!("Invalid YAML config {}: {error}", path.display()),
        )
    })?;
    match document {
        Some(node) if node.as_map().is_some() => Ok(node),
        _ => Err(not_a_mapping(path)),
    }
}

/// An error of the inference file at `path`, which `details["paths"]` names.
fn of_file(path: &Path, message: String) -> ConfigurationError {
    ConfigurationError {
        paths: vec![path.display().to_string()],
        ..ConfigurationError::new(message)
    }
}

/// The inference file at `path` that cannot be read, with the reason as Python's `OSError`
/// gives it.
fn unreadable(path: &Path, error: &std::io::Error) -> ConfigurationError {
    of_file(
        path,
        format!(
            "{} cannot be read: {}",
            path.display(),
            crate::foundation::os_error::python_os_error(error)
        ),
    )
}

fn not_a_mapping(path: &Path) -> ConfigurationError {
    of_file(path, format!("{} must be a mapping", path.display()))
}

/// The inference file beside the rules, as [`inference_config_beside`] loads it.
#[derive(Debug)]
pub struct Beside {
    /// Its configuration.
    pub configuration: Configuration,
    /// The document the configuration was loaded from: the file's, with `rules` replaced.
    pub document: Node,
    /// The file's directory, which its relative paths resolve against.
    pub directory: PathBuf,
}

/// The configuration of the inference file beside `rule_paths`, or None when there is none.
/// Its own `rules` key is replaced by `rule_paths`, so a mounted file cannot change which rules
/// load, and its relative paths (a `texts` entry's `file:`) resolve against its directory.
///
/// # Errors
///
/// As [`inference_config_path`] and [`inference_document`], and the configuration's own
/// errors (`from_mapping`).
pub fn inference_config_beside(rule_paths: &[PathBuf]) -> Result<Option<Beside>> {
    let Some(path) = inference_config_path(rule_paths)? else {
        return Ok(None);
    };
    let mut document = inference_document(&path)?;
    let Value::Map(entries) = &mut document.value else {
        return Err(not_a_mapping(&path));
    };
    let rules = Node::new(Value::Seq(
        rule_paths
            .iter()
            .map(|p| Node::new(Value::Str(p.display().to_string())))
            .collect(),
    ));
    // `document | {"rules": ...}`: an existing key keeps its place.
    match entries.iter_mut().find(|(key, _)| key == "rules") {
        Some((_, node)) => *node = rules,
        None => entries.push(("rules".into(), rules)),
    }
    let directory = path.parent().map_or_else(PathBuf::new, Path::to_path_buf);
    let configuration = Configuration::from_mapping(&document, &directory, true)?;
    Ok(Some(Beside {
        configuration,
        document,
        directory,
    }))
}
