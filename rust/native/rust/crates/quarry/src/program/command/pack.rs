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

//! A configured rule pack: the configuration read from its YAML file, its rule files found
//! in load order (S-G-8) and read, and the program they load into.

use crate::foundation::failure_type::FailureType;
use std::path::{Path, PathBuf};

use crate::config::{Configuration, LoadFailure, ModelConfig};
use crate::load::{ErrorClass, LoadError, Source, Version};
use crate::program::{Input, Profile, Program};

use super::Extensions;

/// `QuarryConfig.from_yaml(path)`: the error text is the exception's `str()`.
///
/// # Errors
///
/// A read failure as Python's `OSError` reads, or the `ConfigurationError`.
pub(super) fn configuration(path: &Path) -> Result<Configuration, String> {
    Configuration::from_yaml(path).map_err(|failure| match failure {
        LoadFailure::NotFound(path) => {
            format!("[Errno 2] No such file or directory: '{}'", path.display())
        }
        LoadFailure::Read(error) => crate::foundation::os_error::os_error(&error, path),
        LoadFailure::Configuration(error) => error.to_string(),
    })
}

/// The rule files under `paths`, in load order (S-G-8): each path in order; within a
/// directory its `*.rule` files (`**/*.rule` when `recursive`) sorted by path. A path that
/// does not exist fails, and so do paths that hold no rule file when no rule `texts` are
/// given either.
///
/// # Errors
///
/// The `ConfigurationError` message.
pub fn rule_files(
    paths: &[PathBuf],
    recursive: bool,
    texts: usize,
) -> Result<Vec<PathBuf>, String> {
    let mut found = Vec::new();
    for path in paths {
        if path.is_file() {
            found.push(path.clone());
        } else if path.is_dir() {
            let mut files = crate::foundation::files::walk_rule_files(path, recursive)
                .map_err(|error| error.to_string())?;
            files.sort_by_key(|path| posix(path));
            found.extend(files);
        } else {
            return Err(format!(
                "Configured rule path does not exist: {}",
                path.display()
            ));
        }
    }
    if !paths.is_empty() && found.is_empty() && texts == 0 {
        return Err("No rule files found in configured rule paths".to_owned());
    }
    Ok(found)
}

/// A path as `PurePath.as_posix()` writes it, which orders rule files.
pub fn posix(path: &Path) -> String {
    path.to_string_lossy()
        .replace(std::path::MAIN_SEPARATOR, "/")
}

/// The sources of `files` then `texts`, in load order: each file by its path, each text as
/// `inline:<i>`.
///
/// # Errors
///
/// A file that cannot be read, as `RuleLoadError` reads.
pub fn sources(files: &[PathBuf], texts: &[String]) -> Result<Vec<Source>, String> {
    let mut sources = Vec::with_capacity(files.len() + texts.len());
    for path in files {
        let text = crate::foundation::files::read_text(path, crate::foundation::os_error::os_error)
            .map_err(|error| format!("Failed to read rule source '{}': {error}", path.display()))?;
        sources.push(Source {
            name: path.display().to_string(),
            text,
        });
    }
    sources.extend(texts.iter().enumerate().map(|(at, text)| Source {
        name: format!("inline:{at}"),
        text: text.clone(),
    }));
    Ok(sources)
}

/// The configured rule pack's sources, in load order.
///
/// # Errors
///
/// As [`rule_files`] and [`sources`].
pub fn pack_sources(config: &Configuration, recursive: bool) -> Result<Vec<Source>, String> {
    if config.rules_paths.is_empty() && config.rule_texts.is_empty() {
        return Err("Config must specify at least one Quarry rule path or rule text".to_owned());
    }
    let files = rule_files(&config.rules_paths, recursive, config.rule_texts.len())?;
    sources(&files, &config.rule_texts)
}

/// `version` as the loader checks `requires_quarry` against it (S-F-4).
///
/// # Errors
///
/// A version that is no PEP 440 version.
pub fn version(version: &str) -> Result<Version, String> {
    Version::parse(version).ok_or_else(|| format!("invalid package version {version}"))
}

/// Loads `sources` under `config`, each alias served by a built-in provider adapter, one of
/// `extensions`, or as the engine resolves it (`program::services`).
///
/// # Errors
///
/// An alias a rule calls that no adapter serves, as a configuration error, or the rules'
/// first load error.
pub fn load(
    config: &Configuration,
    sources: &[Source],
    analyze: bool,
    version: Version,
    extensions: &dyn Extensions,
) -> Result<Program, (FailureType, String)> {
    let serve = |alias: &str, model: &ModelConfig| {
        if let Some(route) =
            crate::program::builtin_route(config, alias, model, std::convert::identity)?
        {
            return Ok(Some(route));
        }
        extensions
            .transport(alias, model, &|upstream| {
                crate::providers::limit::settings_of(&config.llm_rate_limits, upstream)
            })
            .map_err(|message| LoadError::new(ErrorClass::Configuration, message))
    };
    let input = if analyze {
        Input::Check(sources)
    } else {
        Input::Sources(sources)
    };
    Program::load_with(
        config,
        input,
        version,
        Profile::Any,
        &serve,
        &crate::program::Extensions::default(),
        &|_, _| None,
    )
    .map_err(|error| {
        let unserved = config
            .models
            .keys()
            .any(|alias| error.field.as_deref() == Some(&*format!("models.{alias}.adapter")));
        let text = match extensions.unserved_remedy().filter(|_| unserved) {
            Some(remedy) => format!("{}; {remedy}", message(&error)),
            None => message(&error),
        };
        (FailureType::public_code(error.error_type()), text)
    })
}

/// A load error's text, as the Python exception's `str()` reads.
pub fn message(error: &LoadError) -> String {
    error.to_string()
}
