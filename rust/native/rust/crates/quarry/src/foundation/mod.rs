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

//! Primitives that do not depend on the policy compiler or scan runtime.

pub mod cancel;
pub mod catalog;
pub mod clock;
pub(crate) mod deadlines;
pub mod digests;
pub mod failure_type;
pub mod fault;
pub mod files;
pub mod generation;
pub mod ir;
pub mod json_size;
pub(crate) mod key_hash;
pub mod numbers;
pub mod once;
pub mod os_error;
pub mod panic;
pub mod pools;
pub mod process;
pub mod quoting;
pub(crate) mod scheduling;
pub mod span;
pub(crate) mod span_stream;

pub(crate) fn arc_bytes<T: ?Sized>(value: &T) -> u64 {
    // ArcInner is repr(C): two reference counts followed by the value.
    let align = align_of_val(value).max(align_of::<usize>());
    let header = (2 * size_of::<usize>()).next_multiple_of(align);
    (header + size_of_val(value)).next_multiple_of(align) as u64
}

pub(crate) fn vec_bytes<T>(value: &Vec<T>) -> u64 {
    (value.capacity() * size_of::<T>()) as u64
}
