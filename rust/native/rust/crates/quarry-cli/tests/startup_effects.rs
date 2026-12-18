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

//! A scan reports a startup error if the effects runtime cannot start. This Linux test runs
//! in a dedicated binary because it sets a process-wide limit on address space. The tests in
//! `startup.rs` exercise the loader thread and CPU pool separately.

#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::sync::Arc;

use quarry::engine::api::prepare;
use quarry::engine::{ScanError, ScanOptions};
use quarry::load::compiled::CompiledProgram;
use quarry::load::{Environment, Source, Version, load};
use quarry::program::driver::scan;
use quarry::services::effect::Services;
use quarry::services::json::Json;

/// Leaves this process `room` bytes of address space beyond what it maps now.
#[expect(unsafe_code, reason = "setrlimit is the test's subject")]
fn limit_address_space(room: u64) {
    let status = std::fs::read_to_string("/proc/self/status").expect("the process status");
    let kib: u64 = status
        .lines()
        .find_map(|line| line.strip_prefix("VmSize:"))
        .and_then(|size| size.split_whitespace().next())
        .and_then(|size| size.parse().ok())
        .expect("VmSize");
    let limit = libc::rlimit {
        rlim_cur: kib * 1024 + room,
        rlim_max: libc::RLIM_INFINITY,
    };
    // SAFETY: a valid limit for this process.
    assert_eq!(
        unsafe { libc::setrlimit(libc::RLIMIT_AS, &raw const limit) },
        0
    );
}

#[test]
fn a_scan_whose_effects_runtime_cannot_start_fails_with_startup() {
    let policy = load(
        &[Source {
            name: "inline:0".to_owned(),
            text: "rule \"R\"\ncondition:\n    user_said(\"x\")\n".to_owned(),
        }],
        &Environment::empty(Version::parse("2.0.0a1").expect("a version")),
    )
    .expect("the rule loads");
    let input = Json::parse(r#"{"messages": [{"role": "user", "content": "x"}]}"#, false)
        .expect("a conversation");
    quarry::foundation::pools::set_threads(1).expect("the pool has not started");
    // Start the CPU pool before imposing a limit on construction of the effects runtime.
    quarry::services::root::root()
        .pool()
        .expect("the pool starts");

    // 4 MiB: less than one of the effects runtime's 8 MiB thread stacks.
    limit_address_space(4 << 20);
    let loaded = prepare(
        Arc::new(CompiledProgram::new(policy, BTreeMap::new())),
        Services::default().into(),
    );
    let first = scan(&loaded, &input, &ScanOptions::default());
    let second = scan(&loaded, &input, &ScanOptions::default());

    let refused = ScanError::Startup(format!(
        "Quarry's effects runtime did not start: {}",
        std::io::Error::from_raw_os_error(libc::EAGAIN)
    ));
    assert_eq!(first.err(), Some(refused.clone()));
    // The runtime does not start for the rest of the process generation.
    assert_eq!(second.err(), Some(refused));
}
