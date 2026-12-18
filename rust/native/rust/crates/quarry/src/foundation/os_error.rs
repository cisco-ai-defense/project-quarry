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

//! An I/O error as Python's `OSError` reads it, so a failure to read a file has one text in
//! the engine, the Python module and both commands ([`crate::foundation::files`]).

use std::path::Path;

use crate::foundation::quoting::py_repr_str;

/// An I/O error as Python's `OSError` reads without a file name: `[Errno N] <reason>`.
#[must_use]
pub fn python_os_error(error: &std::io::Error) -> String {
    let text = error.to_string();
    let Some(code) = error.raw_os_error() else {
        return text;
    };
    let message = text.split(" (os error").next().unwrap_or(&text);
    #[cfg(windows)]
    let diagnostic = match error.kind() {
        std::io::ErrorKind::NotFound => "[Errno 2] No such file or directory".to_owned(),
        std::io::ErrorKind::PermissionDenied => "[Errno 13] Permission denied".to_owned(),
        _ => {
            // CPython removes trailing ASCII whitespace and periods from FormatMessageW.
            let message = message.trim_end_matches(|tail: char| tail <= ' ' || tail == '.');
            format!("[WinError {code}] {message}")
        }
    };
    #[cfg(not(windows))]
    let diagnostic = format!("[Errno {code}] {message}");
    diagnostic
}

/// An I/O error about `path` as Python's `OSError` reads: `[Errno N] <reason>: '<path>'`.
#[must_use]
pub fn os_error(error: &std::io::Error, path: &Path) -> String {
    format!(
        "{}: {}",
        python_os_error(error),
        py_repr_str(&path.to_string_lossy())
    )
}
