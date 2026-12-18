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

//! SHA-256 for result-cache inputs, with a byte counter in unit tests.

use sha2::{Digest, Sha256};

#[derive(Clone, Debug)]
pub(crate) struct KeyHasher(Sha256);

impl KeyHasher {
    pub(crate) fn new() -> Self {
        Self(Sha256::new())
    }

    pub(crate) fn update(&mut self, bytes: impl AsRef<[u8]>) {
        let bytes = bytes.as_ref();
        #[cfg(test)]
        HASHED_BYTES.with(|count| count.set(count.get() + bytes.len()));
        self.0.update(bytes);
    }

    /// Hash a packed stream of little-endian token IDs without allocating a copy.
    pub(crate) fn update_token_ids(
        &mut self,
        ids: impl Iterator<Item = Option<u32>>,
    ) -> Option<()> {
        let mut block = [0; 4096];
        let mut used = 0;
        for id in ids {
            block[used..used + 4].copy_from_slice(&id?.to_le_bytes());
            used += 4;
            if used == block.len() {
                self.update(block);
                used = 0;
            }
        }
        self.update(&block[..used]);
        Some(())
    }

    pub(crate) fn finish(self) -> [u8; 32] {
        self.0.finalize().into()
    }
}

pub(crate) fn text_digest(text: &str) -> [u8; 32] {
    let mut hasher = KeyHasher::new();
    hasher.update(text.as_bytes());
    hasher.finish()
}

#[cfg(test)]
thread_local! {
    static HASHED_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn take_bytes() -> usize {
    HASHED_BYTES.with(|count| count.replace(0))
}
