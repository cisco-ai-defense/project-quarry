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

//! Scanning files: one JSON file is one conversation, or with `--batch` a JSON array of them
//! (S-G-54, S-G-55).

use std::path::Path;
use std::time::Instant;

use crate::engine::{ScanOptions, ScanReport};
use crate::eval::evidence::Level;
use crate::program::Program;
use crate::services::json::Json;
use crate::services::telemetry::ScanSpan;

use super::Extensions;
use super::record::{Conversation, FileResult, merged};

/// How the files of one run are scanned.
pub struct Scanner<'p> {
    /// The loaded pack.
    pub program: &'p Program,
    /// `--batch`.
    pub batch: bool,
    /// `--explain`.
    pub explain: Option<Level>,
    /// The host that supplies scan bindings and observes interrupts.
    pub extensions: &'p dyn Extensions,
}

impl Scanner<'_> {
    /// Scans `path`: an unreadable file yields an incomplete result with Python's
    /// `OSError` text. Invalid UTF-8 and JSON yield invalid results (S-G-55, S-A-44).
    /// `diagnostics` collects `-v`'s lines.
    pub fn file(&self, path: &Path, diagnostics: Option<&mut Vec<String>>) -> FileResult {
        let file = path.display().to_string();
        let started = Instant::now();
        let span = ScanSpan::start(|| started, None, None);
        let bytes = match crate::foundation::files::read_bytes(path) {
            Ok(bytes) => bytes,
            Err(error) => {
                span.fail("file_read");
                let mut result = FileResult::failed(
                    &file,
                    started.elapsed().as_secs_f64(),
                    crate::foundation::os_error::os_error(&error, path),
                    "file_read",
                );
                result.error_category = Some("input_read");
                return result;
            }
        };
        let parsing = span.cpu();
        let text = match crate::foundation::files::decode(&bytes) {
            Ok(text) => text,
            Err(reason) => {
                span.fail("invalid_input");
                return FileResult::invalid(&file, reason, Some("invalid_input"));
            }
        };
        // `NaN` and `Infinity` are not JSON, so a file holding one runs no rule (S-A-44).
        let input = match Json::parse(text, false) {
            Ok(input) => input,
            Err(error) => {
                span.fail("invalid_input");
                return FileResult::invalid(&file, error.to_string(), Some("invalid_input"));
            }
        };
        drop(parsing);
        if self.batch
            && let Json::Array(conversations) = &input
        {
            if let Some(diagnostics) = diagnostics {
                diagnostics.push(format!(
                    "[STATUS] Processing {} conversations from batch file: {file}\n",
                    conversations.len()
                ));
            }
            let mut scanned = Vec::with_capacity(conversations.len());
            for conversation in conversations.iter() {
                if self.extensions.interrupted() {
                    break;
                }
                let called = Instant::now();
                let child = ScanSpan::start(|| called, None, None);
                scanned.push(match self.run(called, conversation, &child) {
                    Ok(report) => Conversation::Scanned(Box::new(FileResult::of(&file, &report))),
                    Err((message, code)) => Conversation::Failed(message, code),
                });
            }
            return merged(
                &file,
                scanned,
                started.elapsed().as_secs_f64(),
                conversations.len(),
            );
        }
        match self.run(started, &input, &span) {
            Ok(report) => FileResult::of(&file, &report),
            Err((message, code)) => {
                FileResult::failed(&file, started.elapsed().as_secs_f64(), message, code)
            }
        }
    }

    /// Scans `input`; a scan that returns no result fails with its message and type, as
    /// `error_type()` types the exception `DSLScanner` raises (S-G-25, S-G-31).
    fn run(
        &self,
        called: Instant,
        input: &Json,
        span: &ScanSpan,
    ) -> Result<ScanReport, (String, &'static str)> {
        if let Some(reason) = not_an_object(input) {
            span.fail("invalid_input");
            return Ok(ScanReport::invalid(reason));
        }
        let mut options = ScanOptions {
            limits: self.program.limits.clone(),
            keeps_results: true,
            called: Some(called),
            explain: self.explain,
            trace_boundary: span.boundary(),
            ..ScanOptions::default()
        };
        self.extensions
            .scan(self.program, input, &mut options)
            .map_err(|error| (error.to_string(), error.error_type()))
    }
}

/// Why `input` is no conversation object (S-G-9).
fn not_an_object(input: &Json) -> Option<String> {
    let python_type = match input {
        Json::Object(_) => return None,
        Json::Null => "NoneType",
        Json::Bool(_) => "bool",
        Json::Int(_) => "int",
        Json::Float(_) | Json::NonFinite(_) => "float",
        Json::String(_) => "str",
        Json::Array(_) => "list",
        Json::Unreadable(fault) => &fault.kind,
    };
    Some(format!(
        "Expected dict, got {python_type}. Conversation must be a JSON object with 'messages' key."
    ))
}
