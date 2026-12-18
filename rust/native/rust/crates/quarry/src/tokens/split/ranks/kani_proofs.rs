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

use super::Boundaries;

fn naive_count(offsets: &[(usize, usize)], start: usize, end: usize) -> usize {
    offsets
        .iter()
        .filter(|&&(left, right)| left < right && start <= left && right <= end)
        .count()
}

/// The token count inside a range equals a direct count for any offset order.
#[kani::proof]
#[kani::unwind(6)]
fn token_boundaries_count() {
    let offsets: [(u8, u8); 3] = kani::any();
    let offsets = offsets.map(|(left, right)| (usize::from(left), usize::from(right)));
    let len = usize::from(kani::any::<u8>());
    kani::assume(len <= offsets.len());
    let offsets = &offsets[..len];
    kani::assume(offsets.iter().all(|&(left, right)| left <= 4 && right <= 4));
    let start = usize::from(kani::any::<u8>());
    let end = usize::from(kani::any::<u8>());
    kani::assume(start <= 5 && end <= 5);
    // The count reads the offsets. An empty text keeps the unrelated position index empty.
    let boundaries = Boundaries::new("", 0, offsets, false);
    assert!(boundaries.tokens_inside(offsets, start, end) == naive_count(offsets, start, end));
}

/// An interior zero-width token does not contribute to the count in any bounded query.
#[kani::proof]
#[kani::unwind(8)]
fn interior_special_token_count() {
    let start = usize::from(kani::any::<u8>());
    let end = usize::from(kani::any::<u8>());
    kani::assume(start <= 5 && end <= 5);
    let with_special_token = [(0, 2), (0, 0), (2, 4)];
    let boundaries = Boundaries::new("a bc", 4, &with_special_token, false);
    assert!(
        boundaries.tokens_inside(&with_special_token, start, end)
            == naive_count(&with_special_token, start, end)
    );
}

/// The non-monotonic offsets in KI-1812 count as one token in the range 0..1.
#[kani::proof]
#[kani::unwind(10)]
fn ki_1812_token_count() {
    let offsets = [(1, 2), (0, 1)];
    let boundaries = Boundaries::new("ab", 2, &offsets, false);
    assert!(boundaries.tokens_inside(&offsets, 0, 1) == 1);
}

/// The code-point token count inside a range equals a direct count over its implicit offsets.
#[kani::proof]
#[kani::unwind(12)]
fn code_point_boundaries_count() {
    let start: usize = kani::any();
    let end: usize = kani::any();
    kani::assume(start <= 3 && end <= 3);
    let boundaries = Boundaries::code_points("a b", 3, kani::any());
    let offsets = [(0, 1), (1, 2), (2, 3)];

    assert!(boundaries.tokens_inside(&[], start, end) == naive_count(&offsets, start, end));
}
