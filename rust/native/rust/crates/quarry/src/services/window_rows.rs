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

//! Passive host classifier data retained by a reply.

type Bytes = Box<dyn AsRef<[u8]> + Send + Sync>;

/// One host classifier chunk's immutable, row-major float32 token probabilities.
pub struct WindowTokenRows {
    pub(crate) rows: usize,
    pub(crate) classes: usize,
    pub(crate) bytes: Bytes,
    allocated_bytes: usize,
    pub(crate) offsets: Option<Bytes>,
}

impl WindowTokenRows {
    /// Detaches a window's native-endian float32 buffer.
    ///
    /// # Errors
    ///
    /// The shape does not match the buffer.
    pub fn new(rows: usize, classes: usize, bytes: Vec<u8>) -> Result<Self, &'static str> {
        let allocated_bytes = bytes.capacity();
        Self::from_owner(rows, classes, bytes, allocated_bytes)
    }

    /// Retains an immutable snapshot without copying the byte buffer.
    ///
    /// # Errors
    /// The shape does not match the buffer.
    pub fn from_owner<B: AsRef<[u8]> + Send + Sync + 'static>(
        rows: usize,
        classes: usize,
        bytes: B,
        allocated_bytes: usize,
    ) -> Result<Self, &'static str> {
        let len = bytes.as_ref().len();
        if rows.checked_mul(classes).and_then(|n| n.checked_mul(4)) != Some(len) {
            return Err("returned token probabilities with an invalid shape");
        }
        Ok(Self {
            rows,
            classes,
            bytes: Box::new(bytes),
            allocated_bytes: allocated_bytes.max(len) + size_of::<B>(),
            offsets: None,
        })
    }

    /// Keeps ordinary classifier ranges as native-endian pairs of signed 64-bit points.
    #[must_use]
    pub fn with_offsets<B: AsRef<[u8]> + Send + Sync + 'static>(
        mut self,
        offsets: B,
        allocated: usize,
    ) -> Self {
        self.allocated_bytes += allocated.max(offsets.as_ref().len()) + size_of::<B>();
        self.offsets = Some(Box::new(offsets));
        self
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }
}
