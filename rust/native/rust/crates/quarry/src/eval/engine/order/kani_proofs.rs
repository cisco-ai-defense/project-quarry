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

use super::{earlier_bounds, later_bounds};

/// Event-window bounds never overflow and every nonzero event has earlier bounds.
#[kani::proof]
fn within_event_bounds() {
    let within: Option<u64> = kani::any();
    let event: usize = kani::any();
    let earlier = earlier_bounds(event, within);
    assert!(earlier.is_some() == (event != 0));
    if let Some((start, end)) = earlier {
        assert!(start <= event && end < event);
    }
    let (start, end) = later_bounds(event, within);
    assert!(start >= event && end >= event);
}
