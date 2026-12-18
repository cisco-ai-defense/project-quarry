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

use std::cell::RefCell;

const CHECKPOINT_BYTES: usize = 256;

/// A UTF-8 coordinate index for a single text. Checkpoints grow from the nearer end
/// as lookups reach farther into the text.
pub(crate) struct PointIndex {
    length: usize,
    front: RefCell<Vec<(usize, usize)>>,
    back: RefCell<Vec<(usize, usize)>>,
}

impl PointIndex {
    pub(crate) fn new(text: &str) -> Self {
        Self::with_length(text.chars().count())
    }

    pub(crate) fn with_length(length: usize) -> Self {
        Self {
            length,
            front: RefCell::new(Vec::new()),
            back: RefCell::new(Vec::new()),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.length
    }

    pub(crate) fn byte(&self, text: &str, point: usize) -> usize {
        if point >= self.length {
            return text.len();
        }
        if point == 0 || self.length == text.len() {
            return point;
        }
        if point <= self.length / 2 {
            let (byte, indexed) = self.checkpoint(text, true, |(_, p)| p <= point);
            return byte + front_byte(&text[byte..], point - indexed);
        }
        let (byte, indexed) = self.checkpoint(text, false, |(_, p)| point <= p);
        byte - super::tail(&text[..byte], indexed - point).len()
    }

    pub(crate) fn point(&self, text: &str, byte: usize) -> usize {
        if byte == 0 || self.length == text.len() {
            return byte;
        }
        if byte == text.len() {
            return self.length;
        }
        if byte <= text.len() / 2 {
            let (start, point) = self.checkpoint(text, true, |(b, _)| b <= byte);
            return point + text[start..byte].chars().count();
        }
        let (end, point) = self.checkpoint(text, false, |(b, _)| byte <= b);
        point - text[byte..end].chars().count()
    }

    fn checkpoint(
        &self,
        text: &str,
        forward: bool,
        before: impl Fn((usize, usize)) -> bool,
    ) -> (usize, usize) {
        let mut points = if forward { &self.front } else { &self.back }.borrow_mut();
        if points.is_empty() {
            points.push(if forward {
                (0, 0)
            } else {
                (text.len(), self.length)
            });
        }
        let mut at = points[points.len() - 1];
        while before(at) {
            let (byte, point) = at;
            at = if forward {
                let next = text.floor_char_boundary((byte + CHECKPOINT_BYTES).min(text.len()));
                (next, point + text[byte..next].chars().count())
            } else {
                let next = text.floor_char_boundary(byte.saturating_sub(CHECKPOINT_BYTES));
                (next, point - text[next..byte].chars().count())
            };
            points.push(at);
        }
        points[points.partition_point(|&at| before(at)) - 1]
    }
}

fn front_byte(text: &str, point: usize) -> usize {
    text.char_indices()
        .nth(point)
        .map_or(text.len(), |(byte, _)| byte)
}
