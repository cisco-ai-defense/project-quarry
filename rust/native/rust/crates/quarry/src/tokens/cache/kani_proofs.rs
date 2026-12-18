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

use super::{Key, encode_key};

const MAX_BYTES: usize = 2;
const MAX_PARTS: usize = 2;

fn input_bytes() -> ([u8; MAX_BYTES], usize) {
    let bytes = kani::any();
    let len = usize::from(kani::any::<u8>());
    kani::assume(len <= MAX_BYTES);
    (bytes, len)
}

/// Different cache-key inputs produce different byte streams before hashing.
#[kani::proof]
#[kani::unwind(10)]
fn cache_key_stream_is_injective() {
    let (kind, kind_len) = input_bytes();
    let Ok(kind) = std::str::from_utf8(&kind[..kind_len]) else {
        return;
    };
    let tokenizer: Key = kani::any();
    let bytes: [_; MAX_PARTS] = std::array::from_fn(|_| input_bytes());
    let parts = bytes.each_ref().map(|(bytes, len)| &bytes[..*len]);
    let count = usize::from(kani::any::<u8>());
    kani::assume(count <= MAX_PARTS);
    let parts = &parts[..count];
    let mut fields = [kind.as_bytes(), &tokenizer[..]]
        .into_iter()
        .chain(parts.iter().copied());
    let mut announced_length = None;
    // One symbolic index checks equality at every byte position of each field.
    let byte_index = usize::from(kani::any::<u8>());

    // Each prefix lets a stream reader find the next prefix, even for an empty field.
    // The reader recovers the whole tuple by consuming these frames until the stream ends.
    encode_key(kind, &tokenizer, parts, |bytes| {
        if let Some(length) = announced_length.take() {
            let Some(field) = fields.next() else {
                panic!("extra field in the encoding");
            };
            assert!(length == bytes.len() as u64);
            assert!(bytes.len() == field.len());
            assert!(bytes.get(byte_index) == field.get(byte_index));
        } else {
            assert!(bytes.len() == 8);
            let Some(prefix) = bytes.first_chunk::<8>() else {
                panic!("missing length prefix");
            };
            announced_length = Some(u64::from_le_bytes(*prefix));
        }
    });
    assert!(announced_length.is_none() && fields.next().is_none());
}
