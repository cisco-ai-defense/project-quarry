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

//! A text's lowercase form for `nocase` literals (S-D-6): `L(t)` is `str::to_lowercase` of
//! the whole text, which applies `Final_Sigma`, with a map from each of its characters back to
//! the character of `t` it comes from. Every character lowercases to one character except
//! U+0130, which lowercases to two; a range of `L(t)` maps back to the characters it touches,
//! so a range that starts or ends inside U+0130's two covers all of it.

/// A text's lowercase form and the way back.
#[derive(Debug)]
pub struct Lowered {
    /// `L(t)`.
    pub text: String,
    /// The characters whose lowercase differs in UTF-8 length or holds two characters, in
    /// order: their byte ranges in `L(t)` and in `t`. Between two of them, characters keep
    /// their length, so offsets shift by the same amount.
    irregular: Vec<(usize, usize, usize, usize)>,
}

impl Lowered {
    /// The lowercase form of `text`.
    ///
    /// # Panics
    ///
    /// Never: `L(t)` holds each character's lowercase in order.
    #[must_use]
    pub fn new(text: &str) -> Lowered {
        if text.is_ascii() {
            return Lowered {
                text: text.to_ascii_lowercase(),
                irregular: Vec::new(),
            };
        }
        let lowered = text.to_lowercase();
        let mut irregular = Vec::new();
        let mut from = lowered.char_indices().peekable();
        for (start, c) in text.char_indices() {
            let end = start + c.len_utf8();
            let count = c.to_lowercase().count();
            let (l_start, first) = from.next().expect("L(t) holds each character's lowercase");
            let mut l_end = l_start + first.len_utf8();
            for _ in 1..count {
                let (at, next) = from.next().expect("L(t) holds each character's lowercase");
                l_end = at + next.len_utf8();
            }
            if count != 1 || l_end - l_start != end - start {
                irregular.push((l_start, l_end, start, end));
            }
        }
        Lowered {
            text: lowered,
            irregular,
        }
    }

    /// The bytes it holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.text.capacity() + self.irregular.capacity() * size_of::<(usize, usize, usize, usize)>()
    }

    /// The byte range of the original text that the byte range `start..end` of `L(t)`
    /// covers.
    #[must_use]
    pub fn back(&self, start: usize, end: usize) -> (usize, usize) {
        let first = self.irregular.partition_point(|entry| entry.0 <= start);
        let start = match first.checked_sub(1).map(|at| self.irregular[at]) {
            None => start,
            Some((_, l_end, t_start, _)) if start < l_end => t_start,
            Some((_, l_end, _, t_end)) => t_end + (start - l_end),
        };
        let last = self.irregular.partition_point(|entry| entry.0 < end);
        let end = match last.checked_sub(1).map(|at| self.irregular[at]) {
            None => end,
            Some((_, l_end, _, t_end)) if end <= l_end => t_end,
            Some((_, l_end, _, t_end)) => t_end + (end - l_end),
        };
        (start, end)
    }
}

#[cfg(test)]
mod tests {
    use super::Lowered;

    #[test]
    fn ranges_map_back_to_the_characters_they_touch() {
        let lowered = Lowered::new("x\u{130}y");
        assert_eq!(lowered.text, "xi\u{307}y");
        // `i` alone, and the combining dot alone, each cover the whole U+0130.
        assert_eq!(lowered.back(1, 2), (1, 3));
        assert_eq!(lowered.back(2, 4), (1, 3));
        assert_eq!(lowered.back(4, 5), (3, 4));
        // Final sigma: `ΟΔΟΣ` lowercases to `οδος`.
        assert_eq!(Lowered::new("ΟΔΟΣ").text, "οδος");
        assert_eq!(Lowered::new("ΟΣΟ").text, "οσο");
    }
}
