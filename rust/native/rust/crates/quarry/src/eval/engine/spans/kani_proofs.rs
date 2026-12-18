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

use super::{CHAR_INDEX_MIN_BYTES, CHAR_STRIDE, CharIndex, extraction_count, extraction_range};
use crate::foundation::numbers::Int;

fn reference_slice(
    text: &str,
    length: usize,
    byte_offset: impl Fn(usize) -> usize,
    first: usize,
    last: usize,
) -> &str {
    let first_byte = byte_offset(first.min(length));
    let last_byte = byte_offset(last.max(first).min(length));
    &text[first_byte..last_byte]
}

/// Extracting a span with any requested bounds returns text inside the source without panicking.
#[kani::proof]
#[kani::unwind(8)]
fn span_extraction_bounds() {
    let texts: [(&str, &[usize]); 3] =
        [("", &[0]), ("abc", &[0, 1, 2, 3]), ("éa💬", &[0, 2, 3, 7])];
    let choice: usize = kani::any();
    kani::assume(choice < texts.len());
    let (text, byte_offsets) = texts[choice];
    let first: usize = kani::any();
    let last: usize = kani::any();
    let length = byte_offsets.len() - 1;
    let expected = reference_slice(text, length, |at| byte_offsets[at], first, last);
    assert!(super::slice_char_range(text, first, last) == expected);
}

/// Indexed span extraction agrees with code-point slicing even when the right bound saturates.
#[kani::proof]
#[kani::unwind(12)]
fn indexed_span_extraction_bounds() {
    const PREFIX: usize = CHAR_INDEX_MIN_BYTES.div_ceil(CHAR_STRIDE) * CHAR_STRIDE;
    const STRIDE_COUNT: usize = PREFIX / CHAR_STRIDE + 1;
    // A multibyte code point immediately before the earlier tested stride shifts both strides.
    const MARKER_AT: usize = PREFIX - CHAR_STRIDE - 1;
    const MARKER: &str = "é";
    const EXTRA_BYTES: usize = MARKER.len() - 1;
    const PREFIX_BYTES: usize = PREFIX + EXTRA_BYTES;
    const TAIL: &str = "éa💬";
    const TAIL_OFFSETS: [usize; 4] = [0, 2, 3, 7];
    const BYTES: [u8; PREFIX_BYTES + TAIL.len()] = {
        let mut bytes = [b'a'; PREFIX_BYTES + TAIL.len()];
        let (prefix, tail) = bytes.split_at_mut(PREFIX_BYTES);
        let (_, marker_and_rest) = prefix.split_at_mut(MARKER_AT);
        marker_and_rest
            .split_at_mut(MARKER.len())
            .0
            .copy_from_slice(MARKER.as_bytes());
        tail.copy_from_slice(TAIL.as_bytes());
        bytes
    };
    const TEXT: &str = match std::str::from_utf8(&BYTES) {
        Ok(text) => text,
        Err(_) => panic!("the fixture is valid UTF-8"),
    };
    const STRIDES: [usize; STRIDE_COUNT] = {
        let mut strides = [0; STRIDE_COUNT];
        let mut at = 0;
        while at < STRIDE_COUNT {
            let code_point = at * CHAR_STRIDE;
            strides[at] = if code_point > MARKER_AT {
                code_point + EXTRA_BYTES
            } else {
                code_point
            };
            at += 1;
        }
        strides
    };
    let index = CharIndex::Strides(Box::new(STRIDES));

    let start_offset: u8 = kani::any();
    kani::assume(start_offset <= 4);
    let end_offset: u8 = kani::any();
    kani::assume(end_offset <= 4);
    let start_stride = if kani::any() {
        PREFIX
    } else {
        PREFIX - CHAR_STRIDE
    };
    let start = start_stride + usize::from(start_offset);
    let end = PREFIX + usize::from(end_offset);
    let right: usize = kani::any();
    let (first, last) = extraction_range(start, end, 0, right);
    let expected = reference_slice(
        TEXT,
        PREFIX + 3,
        |at| {
            if at <= MARKER_AT {
                at
            } else if at < PREFIX {
                at + EXTRA_BYTES
            } else {
                PREFIX_BYTES + TAIL_OFFSETS[at - PREFIX]
            }
        },
        first,
        last,
    );
    let actual = index.slice(TEXT, first, last);
    assert!(actual.len() == expected.len());
    // A symbolic position checks every byte without unrolling a long string comparison.
    let byte = usize::from(kani::any::<u16>());
    assert!(actual.as_bytes().get(byte) == expected.as_bytes().get(byte));
    kani::cover!(right == usize::MAX, "saturated right context");
}

/// Widening a span for extraction saturates its requested bounds without overflowing.
#[kani::proof]
fn span_extraction_context() {
    let start: usize = kani::any();
    let end: usize = kani::any();
    let left: usize = kani::any();
    let right: usize = kani::any();
    let (first, last) = extraction_range(start, end, left, right);
    let expected_first = (start as u128).saturating_sub(left as u128);
    let expected_last = (end as u128 + right as u128).min(usize::MAX as u128);
    assert!(first as u128 == expected_first);
    assert!(last as u128 == expected_last.max(expected_first));
}

/// An oversized positive extraction argument reaches the edge of a source text without panicking.
#[kani::proof]
#[kani::unwind(24)]
fn oversized_span_argument() {
    let value = Int::parse("9223372036854775808").unwrap();
    assert!(extraction_count(Some(&value)) == Some(usize::MAX));
}
