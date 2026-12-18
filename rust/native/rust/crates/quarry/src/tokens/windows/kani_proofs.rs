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

use super::plain_ranges;

/// Nonempty text yields a plain window, and all window endpoints stay within the text without overflow or panic.
#[kani::proof]
#[kani::unwind(8)]
fn plain_window_endpoints() {
    let length: usize = kani::any();
    let size: usize = kani::any();
    let overlap: usize = kani::any();
    let most: Option<usize> = kani::any();
    kani::assume(size > 0 && overlap < size);
    // Keep full-width arithmetic while allocating at most five ranges.
    kani::assume(length <= 4 || most.is_some_and(|limit| limit <= 4));

    let ranges = plain_ranges(length, size, overlap, most);
    assert!(length == 0 || !ranges.is_empty());
    for &(start, end) in &ranges {
        assert!(start < end && end <= length);
    }
}
