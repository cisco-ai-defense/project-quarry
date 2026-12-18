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

//! A scan whose loader thread or CPU pool cannot start reports the type `configuration`, and
//! the load error carries the reason `startup`. This binary holds one test because the
//! address-space limit and the threads it tests belong to the process. It runs on Linux only:
//! an address-space limit fails a thread without load, where macOS has no such limit and
//! would need the process's thread limit exhausted.

#![cfg(target_os = "linux")]

use std::path::Path;

use quarry::foundation::panic::EVALUATION_STACK;
use quarry::load::Environment;
use quarry::load::ErrorClass;
use quarry::load::Source;
use quarry::load::Version;
use quarry::load::load;

/// Leaves this process `room` bytes of address space beyond what it maps now. Each of the
/// scan's loader thread (`quarry::load::load`) and its pool threads takes a 64 MiB stack, and
/// the loader's ends before the pool starts.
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

fn quarry(args: &[&str]) -> (u8, String, String) {
    let mut line = vec!["quarry".to_owned()];
    line.extend(args.iter().map(|arg| (*arg).to_owned()));
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let status = quarry::program::command::main(
        &line,
        "2.0.0a1",
        &quarry::program::command::NoExtensions,
        &mut out,
        &mut err,
    );
    (
        status,
        String::from_utf8(out).expect("UTF-8 output"),
        String::from_utf8(err).expect("UTF-8 errors"),
    )
}

#[test]
fn a_scan_whose_threads_cannot_start_fails_as_configuration() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("quarry-cli-startup-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a temporary directory");
    std::fs::write(
        dir.join("r.rule"),
        "rule \"R\"\ncondition:\n    user_said(\"x\")\n",
    )
    .expect("a rule");
    std::fs::write(
        dir.join("config.yaml"),
        format!(
            "config_version: 3\nrules:\n  - {}\n",
            dir.join("r.rule").display()
        ),
    )
    .expect("a config");
    std::fs::write(
        dir.join("one.json"),
        r#"{"messages": [{"role": "user", "content": "x"}]}"#,
    )
    .expect("a conversation");
    // Require four pool stacks so the final limit can leave room for ordinary allocations.
    quarry::foundation::pools::set_threads(4).expect("the pool has not started");
    let config = dir.join("config.yaml").display().to_string();
    let target = dir.join("one.json").display().to_string();
    let eagain = std::io::Error::from_raw_os_error(libc::EAGAIN);
    // 40 MiB: no room for the loader thread, so the load fails typed and nothing is scanned.
    limit_address_space(40 << 20);
    let error = quarry::load::load(
        &[quarry::load::Source {
            name: "inline:0".to_owned(),
            text: "rule \"R\"\ncondition:\n    user_said(\"x\")\n".to_owned(),
        }],
        &quarry::load::Environment::empty(
            quarry::load::Version::parse("2.0.0a1").expect("a version"),
        ),
    )
    .expect_err("the loader thread cannot start");
    assert_eq!(
        (error.class, error.reason, error.to_string()),
        (
            quarry::load::ErrorClass::Configuration,
            Some("startup"),
            format!("Quarry's loader thread did not start: {eagain}")
        )
    );
    let (status, out, err) = quarry(&["scan", "-c", &config, "-t", &target, "-o", "json"]);
    assert_eq!((status, out.as_str()), (2, ""), "{err}");
    let diagnostic: serde_json::Value = serde_json::from_str(&err).unwrap();
    assert_eq!(diagnostic["code"], "startup");
    assert_eq!(
        diagnostic["message"],
        format!("Failed to initialize scanner: Quarry's loader thread did not start: {eagain}"),
    );
    // The load error uses the registered `startup` code.
    let sources = [Source {
        name: "r.rule".to_owned(),
        text: "rule \"R\"\ncondition:\n    user_said(\"x\")\n".to_owned(),
    }];
    let environment = Environment::empty(Version::parse("2.0.0a1").expect("a version"));
    let error = load(&sources, &environment).expect_err("the loader thread cannot start");
    assert_eq!(
        (error.class, error.reason, error.to_string()),
        (
            ErrorClass::Configuration,
            Some("startup"),
            format!("Quarry's loader thread did not start: {eagain}")
        )
    );

    // The loader fits. Three stacks and 44 MiB of headroom leave no room for a fourth.
    limit_address_space((44 << 20) + 3 * u64::try_from(EVALUATION_STACK).expect("a size"));
    let (status, out, err) = quarry(&["scan", "-c", &config, "-t", &target, "-o", "json"]);

    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(status, 2, "{err}");
    let value: serde_json::Value = serde_json::from_str(&out).expect("JSON output");
    assert_eq!(
        value[0]["error"].as_str(),
        Some(format!("Quarry's CPU pool did not start: {eagain}").as_str())
    );
    assert_eq!(value[0]["error_code"].as_str(), Some("startup"));
    assert_eq!(value[0]["scan_error_type"].as_str(), Some("startup"));
    assert_eq!(value[0]["completion_state"].as_str(), Some("incomplete"));
    assert_eq!(value[0]["matches"], serde_json::json!([]));
}
