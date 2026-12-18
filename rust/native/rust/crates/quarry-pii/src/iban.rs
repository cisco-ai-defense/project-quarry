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

//! The IBAN finder: `pii_analyzer`'s `IbanRecognizer` as the Python finder reads it (from
//! Presidio 2.2.357, MIT License, Copyright (c) Microsoft Corporation; see data/NOTICE). Its two
//! patterns, the generic one and the Japanese variant, are matched here by hand, as the
//! `regex` module matches them: a header of two letters and two digits, the furthest end the
//! body can reach (its lookahead), and the body's groups, which backtrack greedily within that
//! end. Each match is cut back to the end of its groups in turn, from the last, and the first
//! prefix with the IBAN checksum and its country's format is found unless an ASCII letter,
//! digit or `_` is beside it.

use std::collections::HashSet;

use crate::Stopped;
use crate::compiled::{Tables, in_runs};
use crate::data;

/// How many headers the search reads between two checks of its cancellation.
const CHECK_EVERY: usize = 64;
/// How many positions the search passes between two checks of its cancellation.
const CHECK_POSITIONS: usize = 1 << 16;

/// The characters `pii_analyzer`'s Japanese guards read as a boundary.
fn japanese_boundary(c: char) -> bool {
    matches!(
        c,
        '　' | '＿'
            | '_'
            | ' '
            | '\\'
            | '/'
            | '\n'
            | 'ﾞ'
            | 'ﾟ'
            | 'ー'
            | '。'
            | '、'
            | '：'
            | '；'
            | '．'
            | '，'
            | '.'
            | ','
            | '（'
            | '）'
            | 'ぁ'..='ん'
            | 'ァ'..='ヶ'
            | 'ｱ'..='ﾝ'
            | '一'..='龠'
    )
}

fn separator(c: char) -> bool {
    c == ' ' || c == '-'
}

/// One pattern's search of a text.
struct Variant<'a> {
    japanese: bool,
    text: &'a [char],
}

impl Variant<'_> {
    fn letter(&self, c: char) -> bool {
        c.is_ascii_uppercase() || self.japanese && ('Ａ'..='Ｚ').contains(&c)
    }

    fn digit(&self, c: char) -> bool {
        c.is_ascii_digit() || self.japanese && ('０'..='９').contains(&c)
    }

    fn alnum(&self, c: char) -> bool {
        self.letter(c) || self.digit(c)
    }

    /// The pattern's left guard before a header at `p`.
    fn left(&self, p: usize) -> bool {
        if p == 0 {
            return true;
        }
        let previous = self.text[p - 1];
        if self.japanese {
            japanese_boundary(previous)
        } else {
            !regex_word(previous)
        }
    }

    /// The pattern's right guard after an alphanumeric that ends at `e`, in text read up to
    /// `limit`.
    fn right(&self, e: usize, limit: usize) -> bool {
        if e >= limit {
            return true;
        }
        if self.japanese {
            japanese_boundary(self.text[e])
        } else {
            !regex_word(self.text[e])
        }
    }

    /// The end of the header at `p`.
    fn header(&self, p: usize) -> Option<usize> {
        let t = self.text;
        if p + 4 > t.len() || !self.letter(t[p]) || !self.letter(t[p + 1]) {
            return None;
        }
        if p + 5 <= t.len() && separator(t[p + 2]) && self.digit(t[p + 3]) && self.digit(t[p + 4]) {
            return Some(p + 5);
        }
        (self.digit(t[p + 2]) && self.digit(t[p + 3])).then_some(p + 4)
    }

    /// The end of one `[ \-]?alnum` from `q`.
    fn unit(&self, q: usize) -> Option<usize> {
        let t = self.text;
        if q + 1 < t.len() && separator(t[q]) && self.alnum(t[q + 1]) {
            return Some(q + 2);
        }
        (q < t.len() && self.alnum(t[q])).then_some(q + 1)
    }

    /// The header's lookahead: at least 9 units follow, and the end of the most units, from
    /// 38 down to 6, after which the right guard holds.
    fn furthest(&self, after: usize) -> Option<usize> {
        let mut ends = [0; 38];
        let mut q = after;
        let mut len = 0;
        for end in &mut ends {
            let Some(next) = self.unit(q) else { break };
            *end = next;
            q = next;
            len += 1;
        }
        if len < 9 {
            return None;
        }
        ends[5..len]
            .iter()
            .rev()
            .copied()
            .find(|end| self.right(*end, self.text.len()))
    }

    /// The grouped body at `after`, within `limit`, as the `regex` module backtracks it: two
    /// `[ \-]?alnum{3,5}` (group 1), five optional ones (groups 2-6), an optional
    /// `[ \-]?alnum{1,3}` (group 7), then the right guard. The match end and each group's
    /// end, `None` for a group that takes no part.
    fn body(&self, after: usize, limit: usize) -> Option<(usize, [Option<usize>; 7])> {
        let mut body = Body {
            variant: self,
            limit,
            ends: [None; 7],
            failed: HashSet::new(),
        };
        let end = body.try_item(0, after)?;
        Some((end, body.ends))
    }
}

struct Body<'v, 'a> {
    variant: &'v Variant<'a>,
    limit: usize,
    ends: [Option<usize>; 7],
    failed: HashSet<(usize, usize)>,
}

impl Body<'_, '_> {
    fn try_item(&mut self, item: usize, pos: usize) -> Option<usize> {
        if item == 8 {
            return self.variant.right(pos, self.limit).then_some(pos);
        }
        if self.failed.contains(&(item, pos)) {
            return None;
        }
        let (low, high) = if item == 7 { (1, 3) } else { (3, 5) };
        let text = self.variant.text;
        let separated = pos < self.limit && separator(text[pos]);
        for from in [separated.then_some(pos + 1), Some(pos)]
            .into_iter()
            .flatten()
        {
            let mut run = 0;
            while from + run < self.limit && run < high && self.variant.alnum(text[from + run]) {
                run += 1;
            }
            for count in (low..=run).rev() {
                let end = from + count;
                if item >= 1 {
                    self.ends[item - 1] = Some(end);
                }
                if let Some(done) = self.try_item(item + 1, end) {
                    return Some(done);
                }
            }
        }
        if item >= 2 {
            self.ends[item - 1] = None;
            if let Some(done) = self.try_item(item + 1, pos) {
                return Some(done);
            }
        }
        self.failed.insert((item, pos));
        None
    }
}

/// The byte ranges of `text` of the IBANs either pattern finds, each once, sorted.
pub(crate) fn find(
    tables: &Tables,
    text: &str,
    stopped: &mut dyn FnMut() -> bool,
) -> Result<Vec<(usize, usize)>, Stopped> {
    let points: Vec<char> = text.chars().collect();
    let mut found = Vec::new();
    for japanese in [false, true] {
        let variant = Variant {
            japanese,
            text: &points,
        };
        let mut steps = 0usize;
        let mut at = 0;
        while at < points.len() {
            if at.is_multiple_of(CHECK_POSITIONS) && stopped() {
                return Err(Stopped);
            }
            let start = at;
            at += 1;
            if !variant.left(start) {
                continue;
            }
            let Some(after) = variant.header(start) else {
                continue;
            };
            steps += 1;
            if steps.is_multiple_of(CHECK_EVERY) && stopped() {
                return Err(Stopped);
            }
            // No other header can start inside two letters followed by two digits.
            at = after;
            let Some(furthest) = variant.furthest(after) else {
                continue;
            };
            let Some((end, groups)) = variant.body(after, furthest) else {
                continue;
            };
            at = end;
            let mut ends = groups
                .into_iter()
                .rev()
                .map(|group| group.unwrap_or(end))
                .chain(std::iter::once(after));
            if let Some(end) = ends.find(|end| *end > start && valid(tables, &points[start..*end]))
                && ascii_word_bounded(&points, start, end)
            {
                found.push((start, end));
            }
        }
    }
    found.sort_unstable();
    found.dedup();
    // Each ASCII code point occupies one byte. Build an offset table only if a span
    // needs conversion.
    if !found.is_empty() && points.len() != text.len() {
        let offsets: Vec<usize> = text
            .char_indices()
            .map(|(at, _)| at)
            .chain(std::iter::once(text.len()))
            .collect();
        for (start, end) in &mut found {
            (*start, *end) = (offsets[*start], offsets[*end]);
        }
    }
    Ok(found)
}

/// Whether `regex` treats this code point as part of a word.
fn regex_word(c: char) -> bool {
    if c.is_ascii() {
        ascii_word(c)
    } else {
        in_runs(data::REGEX_WORD, c)
    }
}

fn ascii_word(c: char) -> bool {
    c == '_' || c.is_ascii_alphanumeric()
}

/// `pii_analyzer`'s `_span_has_ascii_word_boundaries`.
fn ascii_word_bounded(text: &[char], start: usize, end: usize) -> bool {
    !(start > 0 && ascii_word(text[start - 1]) || end < text.len() && ascii_word(text[end]))
}

/// `pii_analyzer`'s `IbanRecognizer.validate_result`: the text's letters and digits, made ASCII
/// and upper case, have the IBAN checksum and their country's format.
fn valid(tables: &Tables, text: &[char]) -> bool {
    let iban: String = text
        .iter()
        .map(|c| match *c {
            // Full-width digits and letters, made ASCII (`pii_analyzer`'s `_normalize_alphanumeric`).
            '０'..='９' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ' => char::from_u32(u32::from(*c) - 0xFEE0)
                .map_or(*c, |ascii| ascii.to_ascii_uppercase()),
            other => other.to_ascii_uppercase(),
        })
        .filter(char::is_ascii_alphanumeric)
        .collect();
    if iban.len() < 4 {
        return false;
    }
    let mut remainder = 0u32;
    for c in iban[4..]
        .chars()
        .chain(iban[..2].chars())
        .chain("00".chars())
    {
        remainder = match c.to_digit(36) {
            Some(value) if value >= 10 => (remainder * 100 + value) % 97,
            Some(value) => (remainder * 10 + value) % 97,
            None => return false,
        };
    }
    let checksum = 98 - remainder;
    format!("{checksum:02}") == iban[2..4]
        && tables
            .iban_format(&iban[..2])
            .is_some_and(|format| format.is_match(&iban))
}
