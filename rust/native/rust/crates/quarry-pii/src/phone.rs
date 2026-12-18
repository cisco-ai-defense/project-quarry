// Copyright 2026 Cisco Systems, Inc. and its affiliates
// Copyright (C) 2011 The Libphonenumber Authors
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

//! The phone finder: `pii_analyzer`'s `PhoneRecognizer` as the Python finder reads it, the
//! numbers python-phonenumbers' `PhoneNumberMatcher` finds at leniency VALID for any of nine
//! regions, searching the whole text with no limit of tries, and reading a candidate that is a
//! decimal, an IPv4 address or an ISO date as no number. The matcher's search is ported from
//! python-phonenumbers' `phonenumbermatcher.py` (see `data/NOTICE`).
//!
//! The nine searches run together while they are at the same place: from there they reach the
//! same candidate, which each reads for its own region. A part's validity for a region is
//! kept, so a part several searches reach is parsed once for each region, and a part written
//! with its country code after a plus once for every region.

use std::collections::{BTreeSet, HashMap};

use regex_automata::{Anchored, Input, meta};

use crate::Stopped;
use crate::compiled::{Form, Preparer, Tables, in_runs};
use crate::data;
use crate::phonelib::{KEPT, Lib, exceeds_max_input_length, trim_unwanted_end};

/// `pii_analyzer`'s `PhoneRecognizer` regions, in its order.
const REGIONS: [&str; 9] = ["US", "GB", "CA", "JP", "FR", "DE", "IT", "AE", "ES"];
const ALL_REGIONS: u16 = (1 << REGIONS.len()) - 1;
/// How many candidates a search reads between two checks of its cancellation.
const CHECK_EVERY: usize = 64;
/// How many bytes one candidate search scans between two cancellation checks.
const WINDOW: usize = 1 << 16;
/// The bytes a candidate can hold before its first digit, and the digit: at most two openers
/// with four punctuation characters each, of up to 3 bytes, then a digit of up to 4. A match
/// that starts this far before the end of a window has a shorter match inside it.
const MARGIN: usize = 64;
/// Upper bound on the byte length of `candidate`'s body before its optional extension:
/// at most 2 openers of 15 bytes + 21 groups of up to 20 4-byte digits and 4 3-byte
/// separators = 1950 bytes.
const MAX_CANDIDATE_BODY: usize = 2048;
/// Upper bound on the non-separator bytes inside `candidate`'s optional extension: keyword
/// (<= 12 bytes) + punctuation (<= 3 bytes) + up to 20 4-byte digits + `#` = 96 bytes.
const MAX_EXT_NON_SEP: usize = 128;
/// A part's checks: bit `2r` once region `r` is read, bit `2r + 1` when the part is a valid
/// number of it; `SHAPE_READ` once the region-independent shape is read and `SHAPE_OK` when
/// it passes.
const SHAPE_READ: u32 = 1 << 30;
const SHAPE_OK: u32 = 1 << 31;
/// Every region's read bit.
const EVERY_REGION: u32 = ((1 << (2 * REGIONS.len())) - 1) & 0x5555_5555;

/// The matcher forms and metadata the phone finder can reach.
pub(crate) fn prepare<'a>(tables: &'a Tables, preparer: &mut Preparer<'a>) {
    let _ = tables.phone_candidate(false);
    let _ = tables.phone_candidate(true);
    for name in [
        "second_number_start",
        "slash_separated_dates",
        "time_stamps",
        "pub_pages",
    ] {
        preparer.prepare(tables.pattern(name), Form::Search);
    }
    preparer.prepare(tables.pattern("time_stamps_suffix"), Form::Anchored);
    for name in ["not_numbers", "matching_brackets"] {
        preparer.prepare(tables.pattern(name), Form::Whole);
    }
    crate::phonelib::prepare(tables, preparer);
    tables.prepare_regions(&REGIONS, preparer);
}

/// The byte ranges of `text` of the numbers any region's matcher finds, each once, sorted.
pub(crate) fn find(
    tables: &Tables,
    text: &str,
    stopped: &mut dyn FnMut() -> bool,
) -> Result<Vec<(usize, usize)>, Stopped> {
    // The generated ASCII pattern preserves the Unicode matcher's branches on this
    // alphabet. Bound the check by the search window so a long request gets no extra pass.
    let short_search = text.len() <= WINDOW;
    let mut search = Search {
        candidate_pattern: tables.phone_candidate(short_search && text.is_ascii()),
        lib: Lib::new(tables, short_search),
        text,
        valid: HashMap::new(),
        found: BTreeSet::new(),
    };
    let mut budget = PollBudget::new(stopped);
    search.run(&mut budget)?;
    Ok(search.found.into_iter().collect())
}

struct Search<'t, 'a> {
    lib: Lib<'t>,
    candidate_pattern: &'t meta::Regex,
    text: &'a str,
    valid: HashMap<&'a str, u32>,
    found: BTreeSet<(usize, usize)>,
}

impl<'a> Search<'_, 'a> {
    fn run(&mut self, budget: &mut PollBudget<'_>) -> Result<(), Stopped> {
        let mut at = [0usize; REGIONS.len()];
        let mut active = ALL_REGIONS;
        let mut steps = 0usize;
        while active != 0 {
            steps += 1;
            if steps.is_multiple_of(CHECK_EVERY) {
                budget.poll()?;
            }
            let mut here = usize::MAX;
            let mut group = 0u16;
            for (region, place) in at.iter().enumerate() {
                if active & (1 << region) == 0 {
                    continue;
                }
                if *place < here {
                    (here, group) = (*place, 1 << region);
                } else if *place == here {
                    group |= 1 << region;
                }
            }
            let Some((start, end)) = self.candidate(here, budget)? else {
                active &= !group;
                continue;
            };
            let candidate = &self.text[start..end];
            let skipped = self.skipped(candidate, start);
            let mut parts: Option<Vec<(&'a str, usize)>> = None;
            for (region, place) in at.iter_mut().enumerate() {
                if group & (1 << region) == 0 {
                    continue;
                }
                let mut next = end;
                if !skipped
                    && let Some(found) =
                        self.extract(candidate, start, region, &mut parts, budget)?
                {
                    self.found.insert(found);
                    next = found.1;
                }
                *place = next;
                if next >= self.text.len() {
                    active &= !(1 << region);
                }
            }
        }
        Ok(())
    }

    /// The matcher's next candidate from `at`: the next match of its pattern, cut before a
    /// second number's start. The search shares `budget` across all stages so `stopped` is
    /// polled every [`WINDOW`] bytes scanned: it searches windows of up to `budget.remaining()`
    /// bytes, whose earliest match starts where the whole text's does when it starts
    /// [`MARGIN`] bytes before the window's end (the pattern has no anchor or boundary, so a
    /// match inside the window is one in the text), and then extends that match without
    /// running the regex unpolled across unbounded extension separator runs.
    fn candidate(
        &self,
        mut at: usize,
        budget: &mut PollBudget<'_>,
    ) -> Result<Option<(usize, usize)>, Stopped> {
        let text = self.text;
        let find_at = |haystack: &str, start| {
            self.candidate_pattern
                .find(Input::new(haystack).span(start..haystack.len()))
        };
        let found = loop {
            if at > text.len() {
                return Ok(None);
            }
            if text.len() - at > budget.remaining() && budget.remaining() <= MARGIN + 8 {
                budget.poll()?;
            }
            let end = text.floor_char_boundary(at.saturating_add(budget.remaining()));
            if end + MARGIN >= text.len() {
                let matched = find_at(text, at).map(|m| (m.start(), m.end()));
                let scanned = matched.map_or(text.len() - at, |(_, m_end)| m_end - at);
                budget.advance(scanned)?;
                break matched;
            }
            if let Some(found) = find_at(&text[..end], at)
                && found.start() + MARGIN <= end
            {
                budget.advance(found.end() - at)?;
                break Some(self.extend_candidate(found.start(), found.end(), end, budget)?);
            }
            budget.advance(end - at)?;
            at = text.floor_char_boundary(end - MARGIN);
        };
        match found {
            Some((start, end)) => {
                let trimmed = self.trim_second_number_start(&text[start..end], budget)?;
                Ok(Some((start, start + trimmed.len())))
            }
            None => Ok(None),
        }
    }

    /// Resolve the full match ending for a candidate proven to start at `start` in one pass,
    /// stopping immediately at any character that cannot appear in an extension or upon
    /// entering a third separator run after `base_end`, collapsing separator runs past
    /// [`MAX_CANDIDATE_BODY`] into <= 2 equivalent ASCII bytes, and charging `budget`.
    fn extend_candidate(
        &self,
        start: usize,
        found_end: usize,
        window_end: usize,
        budget: &mut PollBudget<'_>,
    ) -> Result<(usize, usize), Stopped> {
        let text = self.text;
        let body_limit =
            text.ceil_char_boundary(start.saturating_add(MAX_CANDIDATE_BODY).min(text.len()));
        let base_end = if body_limit <= window_end {
            found_end
        } else {
            let matched = self
                .candidate_pattern
                .find(
                    Input::new(&text[..body_limit])
                        .span(start..body_limit)
                        .anchored(Anchored::Yes),
                )
                .expect("window match already proved a candidate starts here");
            budget.advance(body_limit - start)?;
            matched.end()
        };
        if base_end >= text.len() {
            return Ok((start, base_end));
        }

        let mut pos = base_end;
        let mut non_sep = 0usize;
        let mut sep_runs = 0usize;
        let mut in_sep_run = false;
        let mut compact: Option<(String, Vec<(usize, usize)>)> = None;

        while pos < text.len() {
            if compact.is_none() && pos >= body_limit {
                let mut buf = String::with_capacity(MAX_CANDIDATE_BODY + 512);
                buf.push_str(&text[start..pos]);
                compact = Some((buf, vec![(0usize, start)]));
            }
            let Some(ch) = text[pos..].chars().next() else {
                break;
            };
            if is_ext_sep(ch) {
                if !in_sep_run {
                    // Every extension alternative in `candidate` has at most two separator
                    // runs (`;ext=`: 0; `[ -]+` digits `#`: 1; keyword forms: 2).
                    if sep_runs == 2 {
                        break;
                    }
                    sep_runs += 1;
                    in_sep_run = true;
                }
                if let Some((buf, segments)) = &mut compact {
                    pos = compact_ext_sep_run(text, pos, buf, segments, budget)?;
                } else {
                    let stop_at = body_limit.min(text.len());
                    let mut advanced = pos;
                    for (rel, c) in text[pos..stop_at].char_indices() {
                        if !is_ext_sep(c) {
                            advanced = pos + rel;
                            break;
                        }
                        advanced = pos + rel + c.len_utf8();
                    }
                    let scanned = advanced - pos;
                    pos = advanced;
                    budget.advance(scanned)?;
                }
            } else if is_ext_non_sep(ch) {
                in_sep_run = false;
                let len = ch.len_utf8();
                non_sep += len;
                if let Some((buf, _)) = &mut compact {
                    buf.push(ch);
                }
                pos += len;
                budget.advance(len)?;
                if non_sep > MAX_EXT_NON_SEP {
                    break;
                }
            } else {
                // `ch` cannot appear anywhere in `candidate`'s optional extension, so no
                // extension can cross `pos`.
                break;
            }
        }

        if let Some((buf, segments)) = compact {
            let matched = self
                .candidate_pattern
                .find(Input::new(&buf).anchored(Anchored::Yes))
                .expect("window match already proved a candidate starts here");
            let compact_end = matched.end();
            let seg = segments.partition_point(|&(c, _)| c <= compact_end) - 1;
            let (c_base, o_base) = segments[seg];
            return Ok((start, o_base + (compact_end - c_base)));
        }
        Ok((start, base_end))
    }

    /// `trim_after("second_number_start", candidate)` (`[/\\] *x`), chunked by `budget` so
    /// long candidates and consecutive candidates poll `stopped` every [`WINDOW`] bytes.
    fn trim_second_number_start<'b>(
        &self,
        candidate: &'b str,
        budget: &mut PollBudget<'_>,
    ) -> Result<&'b str, Stopped> {
        if candidate.len() <= budget.remaining() {
            let trimmed = self.lib.trim_after("second_number_start", candidate);
            budget.advance(candidate.len())?;
            return Ok(trimmed);
        }
        let bytes = candidate.as_bytes();
        let mut from = 0;
        while let Some(start) =
            find_in_chunks(candidate, from, budget, |chunk| chunk.find(['/', '\\']))?
        {
            let mut pos = start + 1;
            while pos < bytes.len() {
                let chunk_end = pos.saturating_add(budget.remaining()).min(bytes.len());
                if let Some(rel) = bytes[pos..chunk_end].iter().position(|&b| b != b' ') {
                    budget.advance(rel)?;
                    pos += rel;
                    break;
                }
                let scanned = chunk_end - pos;
                pos = chunk_end;
                budget.advance(scanned)?;
            }
            if bytes.get(pos) == Some(&b'x') {
                return Ok(&candidate[..start]);
            }
            from = pos;
        }
        Ok(candidate)
    }

    /// Whether no region reads the candidate: a shape that is no number (the Python finder's
    /// `_NOT_NUMBERS`), or the matcher's date or time.
    fn skipped(&self, candidate: &str, offset: usize) -> bool {
        let lib = &self.lib;
        // `not_numbers` and `time_stamps` never match a candidate whose length exceeds the
        // body bound (which requires an extension), and `/` only appears inside the body.
        let body = if candidate.len() > MAX_CANDIDATE_BODY {
            &candidate[..candidate.ceil_char_boundary(MAX_CANDIDATE_BODY)]
        } else {
            candidate
        };
        if (candidate.len() <= MAX_CANDIDATE_BODY && lib.fullmatch("not_numbers", candidate))
            || body.contains('/') && lib.search("slash_separated_dates", body).is_some()
        {
            return true;
        }
        if candidate.len() > MAX_CANDIDATE_BODY {
            return false;
        }
        // The anchored suffix must start with a colon.
        let suffix = &self.text[offset + candidate.len()..];
        suffix.starts_with(':')
            && lib.search("time_stamps", candidate).is_some()
            && lib.match_start("time_stamps_suffix", suffix).is_some()
    }

    /// The matcher's `_extract_match` after its date and time checks: the whole candidate,
    /// then its parts, the first that is a valid number of the region, as a byte range.
    /// `parts` holds the candidate's parts once a region has read them.
    fn extract(
        &mut self,
        candidate: &'a str,
        offset: usize,
        region: usize,
        parts: &mut Option<Vec<(&'a str, usize)>>,
        budget: &mut PollBudget<'_>,
    ) -> Result<Option<(usize, usize)>, Stopped> {
        if self.parse_and_verify(candidate, offset, region) {
            return Ok(Some((offset, offset + candidate.len())));
        }
        let parts = match parts {
            Some(parts) => parts.as_slice(),
            None => parts
                .insert(inner_parts(candidate, offset, budget)?)
                .as_slice(),
        };
        for (index, &(part, start)) in parts.iter().enumerate() {
            if index > 0 && index.is_multiple_of(CHECK_EVERY) {
                budget.poll()?;
            }
            if self.parse_and_verify(part, start, region) {
                return Ok(Some((start, start + part.len())));
            }
        }
        Ok(None)
    }

    /// The matcher's `_parse_and_verify` at leniency VALID, keeping each part's result, which
    /// depends on the part and the region, and its shape.
    fn parse_and_verify(&mut self, part: &'a str, offset: usize, region: usize) -> bool {
        if part.len() < 2 || exceeds_max_input_length(part) {
            return false;
        }
        let (lib, valid, text) = (&mut self.lib, &mut self.valid, self.text);
        let mut known = valid.get(part).copied().unwrap_or(0);
        if known & SHAPE_READ == 0 {
            known |= SHAPE_READ;
            if lib.fullmatch("matching_brackets", part) {
                // A page reference needs a digit, a hyphen and another digit before '('.
                let has_page_opening = part
                    .as_bytes()
                    .get(3..)
                    .is_some_and(|tail| tail.contains(&b'('));
                if !has_page_opening || lib.search("pub_pages", part).is_none() {
                    known |= SHAPE_OK;
                }
            }
            if valid.len() >= KEPT {
                valid.clear();
            }
            valid.insert(part, known);
        }
        if known & SHAPE_OK == 0 {
            return false;
        }
        if offset > 0
            && lib.match_start("lead", part).is_none()
            && text[..offset].chars().next_back().is_some_and(beside)
        {
            return false;
        }
        if text[offset + part.len()..]
            .chars()
            .next()
            .is_some_and(beside)
        {
            return false;
        }
        let read = 1 << (2 * region);
        let passes = 1 << (2 * region + 1);
        if known & read == 0 {
            let (is_number, every_region) = lib.valid(part, REGIONS[region]);
            // A number written with its country code after a plus is checked once, for every
            // region.
            let regions = if every_region { EVERY_REGION } else { read };
            known |= regions;
            if is_number {
                known |= regions << 1;
            }
            valid.insert(part, known);
        }
        known & passes != 0
    }
}

/// Whether a character beside a number makes it none: the matcher's invalid punctuation (`%`
/// or a currency symbol) or a Latin letter (`_is_latin_letter`).
fn beside(c: char) -> bool {
    c == '%' || in_runs(data::CURRENCY, c) || in_runs(data::LATIN_LETTERS, c)
}

/// Collapse a maximal run of extension separators starting at `pos` into <= 2 equivalent
/// ASCII bytes while polling `budget` every [`WINDOW`] bytes scanned.
fn compact_ext_sep_run(
    text: &str,
    mut pos: usize,
    buf: &mut String,
    segments: &mut Vec<(usize, usize)>,
    budget: &mut PollBudget<'_>,
) -> Result<usize, Stopped> {
    let mut has_dash = false;
    let mut has_other = false;
    while pos < text.len() {
        let chunk_end = next_chunk_end(text, pos, budget.remaining());
        let mut advanced = pos;
        let mut ended = false;
        for (rel, c) in text[pos..chunk_end].char_indices() {
            if !is_ext_sep(c) {
                advanced = pos + rel;
                ended = true;
                break;
            }
            has_dash |= c == '-';
            has_other |= matches!(c, '\t' | ',' | '\u{A0}');
            advanced = pos + rel + c.len_utf8();
        }
        let scanned = advanced - pos;
        pos = advanced;
        budget.advance(scanned)?;
        if ended {
            break;
        }
    }
    // `candidate`'s extension quantifiers are sub-monoids over `{' '}`, `{'-', ' '}`,
    // `{'\t', ' ', ',', '\u{A0}'}`, and their union, so these 4 representatives preserve exact
    // membership in every separator quantifier.
    match (has_dash, has_other) {
        (false, false) => buf.push(' '),
        (false, true) => buf.push(','),
        (true, false) => buf.push('-'),
        (true, true) => buf.push_str("-,"),
    }
    segments.push((buf.len(), pos));
    Ok(pos)
}

/// Characters matched by the unbounded separator quantifiers in `candidate`'s optional
/// extension (`[\t , \u{A0}]*`, `[\t , - \u{A0}]*`, `[ -]+`).
fn is_ext_sep(c: char) -> bool {
    matches!(c, '\t' | ' ' | ',' | '-' | '\u{A0}')
}

/// Non-separator characters that can appear inside `candidate`'s optional extension group
/// (keywords, punctuation, digits, and `#`). Any character failing both `is_ext_sep` and
/// `is_ext_non_sep` terminates every possible extension match.
fn is_ext_non_sep(c: char) -> bool {
    if c.is_ascii() {
        matches!(
            c,
            ';' | '=' | '.' | ':' | '#' | '~' | '0'
                ..='9'
                    | 'a'
                    | 'A'
                    | 'e'
                    | 'E'
                    | 'i'
                    | 'I'
                    | 'n'
                    | 'N'
                    | 'o'
                    | 'O'
                    | 's'
                    | 'S'
                    | 't'
                    | 'T'
                    | 'x'
                    | 'X'
        )
    } else {
        c.is_numeric()
            || matches!(
                c,
                '\u{00D3}'
                    | '\u{00F3}'
                    | '\u{0130}'
                    | '\u{0131}'
                    | '\u{017F}'
                    | '\u{0301}'
                    | '\u{0411}'
                    | '\u{0414}'
                    | '\u{041E}'
                    | '\u{0431}'
                    | '\u{0434}'
                    | '\u{043E}'
                    | '\u{1C81}'
                    | '\u{1C82}'
                    | '\u{FF03}'
                    | '\u{FF0E}'
                    | '\u{FF25}'
                    | '\u{FF29}'
                    | '\u{FF2E}'
                    | '\u{FF34}'
                    | '\u{FF38}'
                    | '\u{FF45}'
                    | '\u{FF49}'
                    | '\u{FF4E}'
                    | '\u{FF54}'
                    | '\u{FF58}'
                    | '\u{FF5E}'
            )
    }
}

/// Tracks scanned bytes across chunked stages so `stopped()` fires whenever `WINDOW` bytes
/// have been scanned, including across UTF-8 boundaries and stage transitions.
struct PollBudget<'a> {
    scanned: usize,
    stopped: &'a mut dyn FnMut() -> bool,
}

impl<'a> PollBudget<'a> {
    fn new(stopped: &'a mut dyn FnMut() -> bool) -> Self {
        Self {
            scanned: 0,
            stopped,
        }
    }

    fn remaining(&self) -> usize {
        WINDOW.saturating_sub(self.scanned).max(1)
    }

    fn advance(&mut self, bytes: usize) -> Result<(), Stopped> {
        self.scanned = self.scanned.saturating_add(bytes);
        if self.scanned >= WINDOW {
            return self.poll();
        }
        Ok(())
    }

    fn poll(&mut self) -> Result<(), Stopped> {
        self.scanned = 0;
        if (self.stopped)() {
            return Err(Stopped);
        }
        Ok(())
    }
}

fn next_chunk_end(text: &str, from: usize, max_bytes: usize) -> usize {
    let raw_end = from.saturating_add(max_bytes).min(text.len());
    let mut chunk_end = text.floor_char_boundary(raw_end);
    if chunk_end == from {
        chunk_end = text.ceil_char_boundary(raw_end);
    }
    chunk_end
}

fn prev_chunk_start(text: &str, end: usize, max_bytes: usize) -> usize {
    let raw_start = end.saturating_sub(max_bytes);
    let mut chunk_start = text.ceil_char_boundary(raw_start);
    if chunk_start == end {
        chunk_start = text.floor_char_boundary(raw_start);
    }
    chunk_start
}

/// Whitespace matched by Python's `\s` in `python-phonenumbers`' `_INNER_MATCHES`.
fn is_inner_space(c: char) -> bool {
    c.is_whitespace() || ('\x1C'..='\x1F').contains(&c)
}

/// Keep a candidate part only when its length can pass `Lib::parse`.
fn push_viable<'a>(parts: &mut Vec<(&'a str, usize)>, text: &'a str, offset: usize) {
    if text.len() >= 2 && !exceeds_max_input_length(text) {
        parts.push((text, offset));
    }
}

/// Find the first byte offset in `text[from..]` matching `find_in_slice`, polling `stopped`
/// every [`WINDOW`] bytes scanned across UTF-8 boundaries.
fn find_in_chunks(
    text: &str,
    mut from: usize,
    budget: &mut PollBudget<'_>,
    mut find_in_slice: impl FnMut(&str) -> Option<usize>,
) -> Result<Option<usize>, Stopped> {
    while from < text.len() {
        let chunk_end = next_chunk_end(text, from, budget.remaining());
        if let Some(rel) = find_in_slice(&text[from..chunk_end]) {
            budget.advance(rel + 1)?;
            return Ok(Some(from + rel));
        }
        let scanned = chunk_end - from;
        from = chunk_end;
        budget.advance(scanned)?;
    }
    Ok(None)
}

/// `trim_unwanted_end` in [`WINDOW`] chunks from the right so trimming long separator runs
/// still polls `stopped`.
fn trim_unwanted_end_chunked<'a>(
    text: &'a str,
    budget: &mut PollBudget<'_>,
) -> Result<&'a str, Stopped> {
    let mut end = text.len();
    while end > 0 {
        let chunk_start = prev_chunk_start(text, end, budget.remaining());
        let kept = trim_unwanted_end(&text[chunk_start..end]);
        if !kept.is_empty() {
            budget.advance(end - (chunk_start + kept.len()))?;
            return Ok(&text[..chunk_start + kept.len()]);
        }
        let scanned = end - chunk_start;
        end = chunk_start;
        budget.advance(scanned)?;
    }
    Ok("")
}

/// Skip a run of [`is_inner_space`] from `from`, polling `stopped` every [`WINDOW`] bytes.
fn skip_inner_space(
    text: &str,
    mut from: usize,
    budget: &mut PollBudget<'_>,
) -> Result<usize, Stopped> {
    while from < text.len() {
        let chunk_end = next_chunk_end(text, from, budget.remaining());
        let rest = text[from..chunk_end].trim_start_matches(is_inner_space);
        if !rest.is_empty() {
            let end = chunk_end - rest.len();
            budget.advance(end - from)?;
            return Ok(end);
        }
        let scanned = chunk_end - from;
        from = chunk_end;
        budget.advance(scanned)?;
    }
    Ok(text.len())
}

/// The matcher's inner matches of a candidate, in the order `_extract_inner_match` tries
/// them (`inner_0`..`inner_5`): for each inner pattern, the text before its first match, then
/// each distinct match's group, each cut before unwanted end characters. Scanned linearly so
/// long candidates with unbounded extension separator runs do not go quadratic, skipping parts
/// outside `Lib::parse`'s viable length range and polling `stopped` every [`WINDOW`] bytes.
fn inner_parts<'a>(
    candidate: &'a str,
    offset: usize,
    budget: &mut PollBudget<'_>,
) -> Result<Vec<(&'a str, usize)>, Stopped> {
    let mut parts = Vec::new();
    let trimmed_end = trim_unwanted_end_chunked(candidate, budget)?.len();
    inner_slashes(candidate, offset, trimmed_end, &mut parts, budget)?;
    inner_parens(candidate, offset, &mut parts, budget)?;
    inner_spaced_hyphens(candidate, offset, trimmed_end, &mut parts, budget)?;
    inner_unicode_dashes(candidate, offset, trimmed_end, &mut parts, budget)?;
    inner_dots(candidate, offset, &mut parts, budget)?;
    inner_spaces(candidate, offset, &mut parts, budget)?;
    Ok(parts)
}

/// `inner_0`: `/+(.*)`
fn inner_slashes<'a>(
    candidate: &'a str,
    offset: usize,
    trimmed_end: usize,
    parts: &mut Vec<(&'a str, usize)>,
    budget: &mut PollBudget<'_>,
) -> Result<(), Stopped> {
    let bytes = candidate.as_bytes();
    let mut from = 0;
    let mut first = true;
    while let Some(start) = find_in_chunks(candidate, from, budget, |chunk| chunk.find('/'))? {
        if first {
            push_viable(
                parts,
                trim_unwanted_end_chunked(&candidate[..start], budget)?,
                offset,
            );
            first = false;
        }
        let mut group_start = start + 1;
        while group_start < bytes.len() && bytes[group_start] == b'/' {
            group_start += 1;
        }
        if group_start < trimmed_end {
            push_viable(
                parts,
                &candidate[group_start..trimmed_end],
                offset + group_start,
            );
        }
        from = group_start;
    }
    Ok(())
}

/// `inner_1`: `(\([^(]*)`
fn inner_parens<'a>(
    candidate: &'a str,
    offset: usize,
    parts: &mut Vec<(&'a str, usize)>,
    budget: &mut PollBudget<'_>,
) -> Result<(), Stopped> {
    let Some(first_open) = find_in_chunks(candidate, 0, budget, |chunk| chunk.find('('))? else {
        return Ok(());
    };
    push_viable(
        parts,
        trim_unwanted_end_chunked(&candidate[..first_open], budget)?,
        offset,
    );
    let mut from = first_open;
    while from < candidate.len() {
        let end = find_in_chunks(candidate, from + 1, budget, |chunk| chunk.find('('))?
            .unwrap_or(candidate.len());
        push_viable(
            parts,
            trim_unwanted_end_chunked(&candidate[from..end], budget)?,
            offset + from,
        );
        from = end;
    }
    Ok(())
}

/// `inner_2`: `(\s-|-\s)\s*(.+)`
fn inner_spaced_hyphens<'a>(
    candidate: &'a str,
    offset: usize,
    trimmed_end: usize,
    parts: &mut Vec<(&'a str, usize)>,
    budget: &mut PollBudget<'_>,
) -> Result<(), Stopped> {
    let mut from = 0;
    let mut first = true;
    while let Some(dash) = find_in_chunks(candidate, from, budget, |chunk| chunk.find('-'))? {
        let sep = if dash > from
            && let Some(prev) = candidate[from..dash].chars().next_back()
            && is_inner_space(prev)
        {
            Some((dash - prev.len_utf8(), dash + 1))
        } else if let Some(next) = candidate[dash + 1..].chars().next()
            && is_inner_space(next)
        {
            Some((dash, dash + 1 + next.len_utf8()))
        } else {
            None
        };
        let Some((start, sep_end)) = sep else {
            from = dash + 1;
            continue;
        };
        let group_start = skip_inner_space(candidate, sep_end, budget)?;
        if group_start >= candidate.len() {
            // Trailing non-newline whitespace after `sep_end` lets `\s*` backtrack into
            // `([^\n]+)`, triggering `first` even though the captured group trims to empty.
            if first && candidate[sep_end..group_start].bytes().any(|b| b != b'\n') {
                push_viable(
                    parts,
                    trim_unwanted_end_chunked(&candidate[..start], budget)?,
                    offset,
                );
            }
            break;
        }
        if first {
            push_viable(
                parts,
                trim_unwanted_end_chunked(&candidate[..start], budget)?,
                offset,
            );
            first = false;
        }
        if group_start < trimmed_end {
            push_viable(
                parts,
                &candidate[group_start..trimmed_end],
                offset + group_start,
            );
        }
        // Keep one trailing whitespace char before `group_start` in view so `" - -2"`
        // still finds the `" -"` before `2` while advancing strictly past `start`.
        from = match candidate[start..group_start].chars().next_back() {
            Some(prev) if is_inner_space(prev) && group_start - prev.len_utf8() > start => {
                group_start - prev.len_utf8()
            }
            _ => group_start,
        };
    }
    Ok(())
}

/// `inner_3`: `[‒–—―－]\s*(.+)`
fn inner_unicode_dashes<'a>(
    candidate: &'a str,
    offset: usize,
    trimmed_end: usize,
    parts: &mut Vec<(&'a str, usize)>,
    budget: &mut PollBudget<'_>,
) -> Result<(), Stopped> {
    let mut from = 0;
    let mut first = true;
    while let Some(start) = find_in_chunks(candidate, from, budget, |chunk| {
        (!chunk.is_ascii())
            .then(|| {
                chunk.find(|c: char| ('\u{2012}'..='\u{2015}').contains(&c) || c == '\u{FF0D}')
            })
            .flatten()
    })? {
        let dash_len = candidate[start..].chars().next().map_or(1, char::len_utf8);
        let sep_end = start + dash_len;
        let group_start = skip_inner_space(candidate, sep_end, budget)?;
        if group_start >= candidate.len() {
            if first && candidate[sep_end..group_start].bytes().any(|b| b != b'\n') {
                push_viable(
                    parts,
                    trim_unwanted_end_chunked(&candidate[..start], budget)?,
                    offset,
                );
            }
            break;
        }
        if first {
            push_viable(
                parts,
                trim_unwanted_end_chunked(&candidate[..start], budget)?,
                offset,
            );
            first = false;
        }
        if group_start < trimmed_end {
            push_viable(
                parts,
                &candidate[group_start..trimmed_end],
                offset + group_start,
            );
        }
        from = group_start;
    }
    Ok(())
}

/// `inner_4`: `\.+\s*([^\.]+)`
fn inner_dots<'a>(
    candidate: &'a str,
    offset: usize,
    parts: &mut Vec<(&'a str, usize)>,
    budget: &mut PollBudget<'_>,
) -> Result<(), Stopped> {
    let bytes = candidate.as_bytes();
    let mut from = 0;
    let mut first = true;
    while let Some(start) = find_in_chunks(candidate, from, budget, |chunk| chunk.find('.'))? {
        let mut after_dots = start + 1;
        while after_dots < bytes.len() && bytes[after_dots] == b'.' {
            after_dots += 1;
        }
        let group_start = skip_inner_space(candidate, after_dots, budget)?;
        if group_start >= candidate.len() {
            // Trailing whitespace after the dot run lets `\s*` backtrack into `([^\.]+)`,
            // triggering `first` even though the captured group trims to empty.
            if first && group_start > after_dots {
                push_viable(
                    parts,
                    trim_unwanted_end_chunked(&candidate[..start], budget)?,
                    offset,
                );
            }
            break;
        }
        if bytes[group_start] == b'.' {
            // Only whitespace separates two dot runs (`".  ."`); backtracking captures
            // whitespace, which trims to `""`, while still triggering `first`.
            if first && group_start > after_dots {
                push_viable(
                    parts,
                    trim_unwanted_end_chunked(&candidate[..start], budget)?,
                    offset,
                );
                first = false;
            }
            from = group_start;
            continue;
        }
        if first {
            push_viable(
                parts,
                trim_unwanted_end_chunked(&candidate[..start], budget)?,
                offset,
            );
            first = false;
        }
        let group_end = find_in_chunks(candidate, group_start, budget, |chunk| chunk.find('.'))?
            .unwrap_or(candidate.len());
        push_viable(
            parts,
            trim_unwanted_end_chunked(&candidate[group_start..group_end], budget)?,
            offset + group_start,
        );
        from = group_end;
    }
    Ok(())
}

/// `inner_5`: `\s+(\S+)`
fn inner_spaces<'a>(
    candidate: &'a str,
    offset: usize,
    parts: &mut Vec<(&'a str, usize)>,
    budget: &mut PollBudget<'_>,
) -> Result<(), Stopped> {
    let mut from = 0;
    let mut first = true;
    while let Some(start) =
        find_in_chunks(candidate, from, budget, |chunk| chunk.find(is_inner_space))?
    {
        let group_start = skip_inner_space(candidate, start, budget)?;
        if group_start >= candidate.len() {
            break;
        }
        if first {
            push_viable(
                parts,
                trim_unwanted_end_chunked(&candidate[..start], budget)?,
                offset,
            );
            first = false;
        }
        let group_end = find_in_chunks(candidate, group_start, budget, |chunk| {
            chunk.find(is_inner_space)
        })?
        .unwrap_or(candidate.len());
        push_viable(
            parts,
            trim_unwanted_end_chunked(&candidate[group_start..group_end], budget)?,
            offset + group_start,
        );
        from = group_end;
    }
    Ok(())
}
