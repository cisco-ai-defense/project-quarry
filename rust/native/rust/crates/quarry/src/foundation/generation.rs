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

//! One atomic process-generation counter, shared by all fork-aware state.

use std::sync::atomic::{AtomicU64, Ordering};

/// The current process's generation (high 32 bits) and process ID (low 32 bits).
static CURRENT: AtomicU64 = AtomicU64::new(0);

/// The generation of the running process: 0 in the first process that enters Quarry, one more
/// in each forked child than in its parent.
#[must_use]
pub fn generation() -> usize {
    let pid = u64::from(std::process::id());
    let mut current = CURRENT.load(Ordering::Acquire);
    loop {
        if current & 0xFFFF_FFFF == pid {
            return usize::try_from(current >> 32).unwrap_or(usize::MAX);
        }
        // The first entry of this process: the first process takes generation 0 (its word
        // still holds no process ID), a child the one after its parent's.
        let next = if current == 0 {
            0
        } else {
            ((current >> 32) + 1).min(u64::from(u32::MAX))
        };
        match CURRENT.compare_exchange(
            current,
            next << 32 | pid,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return usize::try_from(next).unwrap_or(usize::MAX),
            Err(seen) => current = seen,
        }
    }
}
