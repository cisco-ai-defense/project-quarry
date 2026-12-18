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

//! The `quarry` command: [`quarry::program::command::main`] with the built-in adapters only.

#![forbid(unsafe_code)]

use std::process::ExitCode;

/// The package version in the PEP 440 spelling used by `requires_quarry`.
fn version() -> String {
    env!("CARGO_PKG_VERSION")
        .replace("-alpha.", "a")
        .replace("-beta.", "b")
        .replace("-rc.", "rc")
}

/// Run the standalone console with the process arguments and streams.
pub fn run() -> ExitCode {
    let mut argv = Vec::new();
    for arg in std::env::args_os() {
        let Ok(arg) = arg.into_string() else {
            // Paths and option values are UTF-8, as every name a rule pack holds is.
            eprintln!(
                "quarry: error[{}]: Argument is not valid UTF-8",
                quarry::foundation::failure_type::FailureType::InvalidInput
            );
            return ExitCode::from(2);
        };
        argv.push(arg);
    }
    let status = quarry::program::command::main(
        &argv,
        &version(),
        &quarry::program::command::NoExtensions,
        &mut std::io::stdout().lock(),
        &mut std::io::stderr().lock(),
    );
    ExitCode::from(status)
}
