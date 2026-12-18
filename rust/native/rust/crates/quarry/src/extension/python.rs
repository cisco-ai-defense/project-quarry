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

//! Unicode scalar indexing and character predicates.

use crate::foundation::process::PerProcess;
use crate::foundation::quoting::py_isprintable;
use crate::template::pyjinja::py_isspace;

/// Detector scoring counts letters and numbers in the same Unicode repertoire
/// as the existing printable check. Declarative transforms use Rust whitespace.
///
/// # Panics
///
/// Only if the regex engine rejects the built-in letter and number classes.
#[must_use]
pub fn isalnum(c: char) -> bool {
    static ALNUM: PerProcess<regex::Regex> = PerProcess::new();
    if c.is_ascii() {
        return c.is_ascii_alphanumeric();
    }
    py_isprintable(c)
        && ALNUM
            .get(|| regex::Regex::new(r"[\pL\pN]").expect("letter or number"))
            .is_match(c.encode_utf8(&mut [0; 4]))
}

/// Python's `str.isprintable()` of one character.
#[must_use]
pub fn isprintable(c: char) -> bool {
    py_isprintable(c)
}

/// Python's `str.isspace()` of one character.
#[must_use]
pub fn isspace(c: char) -> bool {
    py_isspace(c)
}

/// A text indexed by code point, as Python indexes a `str`: slices and lengths in code
/// points, and the text's ASCII image (each character one byte, `?` for every character that
/// is not ASCII, as `str.encode("ascii", "replace")` writes it).
pub struct Chars<'t> {
    text: &'t str,
    /// For a text that is not ASCII, the byte offset of every [`MARK`]th code point; empty for
    /// an ASCII text, whose code points are its bytes.
    marks: Vec<usize>,
    /// Its length in code points.
    len: usize,
    /// Its ASCII image, made on the first read, for a text that is not ASCII.
    image: std::cell::OnceCell<Vec<u8>>,
}

/// The code points between two marks of [`Chars`]: an offset is found from the mark before
/// it, so the index is a small fraction of the text.
const MARK: usize = 64;

/// The UTF-8 length of the character a leading byte starts.
fn width(lead: u8) -> usize {
    match lead {
        0..0x80 => 1,
        0x80..0xE0 => 2,
        0xE0..0xF0 => 3,
        _ => 4,
    }
}

impl<'t> Chars<'t> {
    /// `text`, indexed.
    #[must_use]
    pub fn new(text: &'t str) -> Chars<'t> {
        if text.is_ascii() {
            return Chars {
                text,
                marks: Vec::new(),
                len: text.len(),
                image: std::cell::OnceCell::new(),
            };
        }
        let mut marks = Vec::with_capacity(text.len() / MARK + 1);
        let mut len = 0;
        for (at, byte) in text.bytes().enumerate() {
            // A byte that continues a character starts no code point.
            if byte & 0xC0 != 0x80 {
                if len % MARK == 0 {
                    marks.push(at);
                }
                len += 1;
            }
        }
        Chars {
            text,
            marks,
            len,
            image: std::cell::OnceCell::new(),
        }
    }

    /// The text.
    #[must_use]
    pub fn text(&self) -> &'t str {
        self.text
    }

    /// Its length in code points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// The byte offset of code point `at`, at most its length.
    #[must_use]
    pub fn byte(&self, at: usize) -> usize {
        if self.marks.is_empty() {
            return at;
        }
        if at == self.len {
            return self.text.len();
        }
        let bytes = self.text.as_bytes();
        let mut byte = self.marks[at / MARK];
        for _ in 0..at % MARK {
            byte += width(bytes[byte]);
        }
        byte
    }

    /// The code-point offset of a byte on a character boundary.
    pub(crate) fn point(&self, byte: usize) -> usize {
        if self.marks.is_empty() {
            return byte;
        }
        let mark = self.marks.partition_point(|&at| at <= byte) - 1;
        mark * MARK + self.text[self.marks[mark]..byte].chars().count()
    }

    /// `text[start:end]` in code points.
    #[must_use]
    pub fn slice(&self, start: usize, end: usize) -> &'t str {
        &self.text[self.byte(start)..self.byte(end)]
    }

    /// The ASCII image: one byte per code point, `?` for a character that is not ASCII; an
    /// ASCII text is its own image.
    #[must_use]
    pub fn ascii(&self) -> &[u8] {
        if self.marks.is_empty() {
            return self.text.as_bytes();
        }
        self.image.get_or_init(|| {
            self.text
                .chars()
                .map(|c| if c.is_ascii() { c as u8 } else { b'?' })
                .collect()
        })
    }
}

/// The length of `text` in code points.
#[must_use]
pub fn length(text: &str) -> usize {
    if text.is_ascii() {
        text.len()
    } else {
        text.chars().count()
    }
}

/// `text` without the whitespace at either end.
#[must_use]
pub fn strip(text: &str) -> &str {
    text.trim()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_points_index_a_text_past_its_marks() {
        let text: String = (0..200).map(|at| ['a', 'é', '中', '😀'][at % 4]).collect();
        let chars = Chars::new(&text);
        let expected: Vec<usize> = text.char_indices().map(|(at, _)| at).collect();
        assert_eq!(chars.len(), 200);
        for (at, byte) in expected.iter().enumerate() {
            assert_eq!(chars.byte(at), *byte);
        }
        assert_eq!(chars.byte(200), text.len());
        assert_eq!(chars.slice(63, 66), "😀aé");
    }
}
