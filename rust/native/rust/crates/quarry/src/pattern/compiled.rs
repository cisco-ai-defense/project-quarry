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

//! One declared string compiled (S-D-5 to S-D-13): each pattern as the search its modifiers
//! make, and the match sequence of one search in one text.

use regex_automata::nfa::thompson::pikevm::{self, PikeVM};
use regex_automata::util::iter::Searcher;
use regex_automata::{Input, Match, meta};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, binary_heap::PeekMut};
use std::sync::Mutex;

use super::dialect::{self, DialectError, Needle, Shape};
use super::fold::Lowered;
use super::interrupt;
use super::literal;
use super::neighbors::{self, Side};
use super::shared::{Shared, Store, shared};
use super::stepped::{Cache as SteppedCache, Halt, Ordinary, Stepped};
use super::word::Word;
use crate::foundation::fault::Stopped;
use crate::foundation::ir::Pattern;
use crate::foundation::process::Cloned;
use crate::foundation::process::PerProcess;

/// A byte range of a text.
pub type Range = (usize, usize);

/// One pattern's search.
#[derive(Clone, Debug)]
pub enum Search {
    /// A literal (S-D-5), a `base64` pattern's encoding included (S-D-11).
    Literal(String),
    /// A `nocase` literal, lowercased, searched in the lowercased text (S-D-6).
    Folded(String),
    /// A regex (S-D-7, S-D-8), which the programs of a process share.
    Regex(Shared<RegexSearch>),
    /// A `fullword` search (S-D-9, S-D-10), which the programs of a process share.
    Word(Shared<WordSearch>),
}

/// A regex search.
#[derive(Debug)]
pub struct RegexSearch {
    /// Its shape.
    pub shape: Shape,
    /// Its text for a regex set.
    pub text: String,
    /// Whether it folds case.
    pub nocase: bool,
    /// Whether the set holds it: its syntax admits it and its NFA fits (PM-36).
    pub set_member: bool,
    /// Its prepared interruptible search, built with it. Each scan supplies its own scratch
    /// cache.
    stepped: Stepped,
    short: ShortSearch,
}

const LARGE_REGEX: usize = 1 << 20;

#[derive(Debug)]
enum ShortSearch {
    Meta {
        regex: Shared<Cloned<meta::Regex>>,
        scratch: Option<PerProcess<CacheSlot<meta::Cache>>>,
    },
    Hybrid {
        program: Box<Ordinary>,
        fallback: PikeVM,
        // A child can take its private copy of idle scratch after a fork. If the slot
        // was locked at the fork, it stays locked in the child and try_lock fails.
        // The child then creates scratch for the search without waiting on the parent.
        scratch: CacheSlot<HybridCache>,
    },
}

struct HybridCache {
    dfa: SteppedCache,
    fallback: Option<pikevm::Cache>,
}

impl HybridCache {
    fn new(program: &Ordinary) -> Self {
        #[cfg(feature = "fakes")]
        crate::services::work::record(crate::services::work::Work::PatternScratch, 1);
        Self {
            dfa: program.cache(),
            fallback: None,
        }
    }

    fn fallback(&mut self, program: &PikeVM) -> &mut pikevm::Cache {
        self.fallback.get_or_insert_with(|| program.create_cache())
    }

    fn find(&mut self, program: &Ordinary, fallback: &PikeVM, input: &Input<'_>) -> Option<Match> {
        program
            .try_search(&mut self.dfa, input)
            .unwrap_or_else(|_| fallback.find(self.fallback(fallback), input.clone()))
    }
}

struct CacheSlot<C>(Mutex<Option<Box<C>>>);

impl<C> std::fmt::Debug for CacheSlot<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CacheSlot").finish_non_exhaustive()
    }
}

impl<C> CacheSlot<C> {
    const fn new() -> Self {
        Self(Mutex::new(None))
    }

    fn use_cache<T>(&self, create: impl FnOnce() -> C, search: impl FnOnce(&mut C) -> T) -> T {
        // Contending searches use their own scratch, with one cache retained between scans.
        let mut cache = self
            .0
            .try_lock()
            .ok()
            .and_then(|mut cached| cached.take())
            .unwrap_or_else(|| Box::new(create()));
        let result = search(&mut cache);
        let displaced = self
            .0
            .try_lock()
            .ok()
            .and_then(|mut cached| cached.replace(cache));
        drop(displaced);
        result
    }
}

impl RegexSearch {
    #[cfg(test)]
    pub(super) fn has_stepped_reverse(&self) -> bool {
        self.stepped.has_reverse()
    }

    #[cfg(test)]
    pub(super) fn fallback_shares_forward_nfa(&self) -> bool {
        let ShortSearch::Hybrid { fallback, .. } = &self.short else {
            return false;
        };
        std::ptr::eq(
            fallback.get_nfa().states(),
            self.stepped.forward_nfa().states(),
        )
    }

    fn matches_any(&self, text: &str) -> bool {
        match &self.short {
            ShortSearch::Meta {
                regex,
                scratch: None,
            } => regex.get().is_match(text),
            ShortSearch::Meta {
                regex,
                scratch: Some(slot),
            } => {
                let program = regex.get();
                slot.get(CacheSlot::new).use_cache(
                    || program.create_cache(),
                    |cache| program.is_match_with(cache, &Input::new(text)),
                )
            }
            ShortSearch::Hybrid {
                program,
                fallback,
                scratch,
            } => scratch.use_cache(
                || HybridCache::new(program),
                |cache| {
                    program
                        .try_is_match(&mut cache.dfa, text)
                        .unwrap_or_else(|_| fallback.is_match(cache.fallback(fallback), text))
                },
            ),
        }
    }

    fn ranges(&self, text: &str, mut take: impl FnMut(Match) -> bool) {
        match &self.short {
            ShortSearch::Meta { regex, .. } => {
                for found in regex.get().find_iter(text) {
                    if !take(found) {
                        break;
                    }
                }
            }
            ShortSearch::Hybrid {
                program,
                fallback,
                scratch,
            } => {
                scratch.use_cache(
                    || HybridCache::new(program),
                    |cache| {
                        let mut positions = Searcher::new(Input::new(text));
                        while let Some(found) =
                            positions.advance(|input| Ok(cache.find(program, fallback, input)))
                        {
                            if !take(found) {
                                break;
                            }
                        }
                    },
                );
            }
        }
    }
}

/// A `fullword` search.
#[derive(Debug)]
pub struct WordSearch {
    /// The compiled search.
    pub word: Word,
    /// A literal every match holds.
    pub required: Option<Needle>,
    /// The wrapped search's text for a regex set, which prefilters it.
    pub text: String,
    /// Whether it folds case.
    pub nocase: bool,
    /// Whether the set holds the wrapped search: the pattern's syntax admits it and the
    /// wrapped search's NFA fits (PM-36).
    pub set_member: bool,
}

impl Search {
    /// The stepped form of a regex search of `text`: always for a regex whose empty match can
    /// split a code point, since the crate's search retries one byte later after each such
    /// match, rescanning the text, and `regex::Regex::is_match` can then miss a match that
    /// starts before it; otherwise when the text warrants a stop check (S-H-33).
    fn stepped(&self, text: &str) -> Option<&Stepped> {
        let Search::Regex(search) = self else {
            return None;
        };
        let stepped = &search.stepped;
        let checked = text.len() > interrupt::INTERVAL && interrupt::active();
        (stepped.splits_code_points() || checked).then_some(stepped)
    }

    /// Whether a regex search matches anywhere in `text`, an empty match included, as
    /// `regex::Regex::find` reports (S-D-28), on a short text as on a long one. An empty
    /// match inside a code point is no match, and no match is lost to it.
    ///
    /// # Errors
    ///
    /// [`Halt`] when the search ends before it knows (S-H-33).
    ///
    /// # Panics
    ///
    /// When the search is not a regex.
    pub fn is_match(&self, text: &str) -> Result<bool, Halt> {
        let Search::Regex(search) = self else {
            panic!("`is_match` reads a regex search")
        };
        if let Some(stepped) = self.stepped(text) {
            return stepped.is_match(text);
        }
        let found = search.matches_any(text);
        interrupt::scanned(text.len())?;
        Ok(found)
    }

    /// The identity two equal searches share: kind, text and case setting.
    #[must_use]
    pub fn identity(&self) -> (u8, &str, bool) {
        match self {
            Search::Literal(text) => (0, text, false),
            Search::Folded(text) => (1, text, true),
            Search::Regex(search) => (2, &search.text, search.nocase),
            Search::Word(search) => (3, &search.text, search.nocase),
        }
    }

    /// The matches in `text` as byte ranges, in order, at most `cap` of them; `lowered` is
    /// the text's lowercase form, which a folded literal reads.
    ///
    /// # Errors
    ///
    /// [`Stopped`] when the evaluation's stop ends the search (S-H-33).
    pub fn matches(
        &self,
        text: &str,
        lowered: impl FnOnce() -> std::sync::Arc<Lowered>,
        cap: Option<usize>,
        keep: Option<fn(&str) -> bool>,
    ) -> Result<Vec<Range>, Stopped> {
        let cap = cap.unwrap_or(usize::MAX);
        let mut out = Vec::new();
        let take = |range: Range, out: &mut Vec<Range>| {
            #[cfg(feature = "fakes")]
            crate::services::work::record(crate::services::work::Work::MatchedRange, 1);
            if keep.is_none_or(|keep| keep(&text[range.0..range.1])) {
                out.push(range);
            }
            out.len() < cap
        };
        match self {
            Search::Literal(needle) => {
                literal::occurrences(text.as_bytes(), needle.as_bytes(), |start| {
                    take((start, start + needle.len()), &mut out)
                })?;
            }
            Search::Folded(needle) => {
                if !needle.is_empty() {
                    let lowered = lowered();
                    literal::occurrences(lowered.text.as_bytes(), needle.as_bytes(), |start| {
                        take(lowered.back(start, start + needle.len()), &mut out)
                    })?;
                }
            }
            Search::Regex(search) => {
                if let Some(stepped) = self.stepped(text) {
                    stepped.ranges(text, |start, end| {
                        // An empty match is no match (S-D-7).
                        end == start || take((start, end), &mut out)
                    })?;
                    return Ok(out);
                }
                search.ranges(text, |found| {
                    // An empty match is no match (S-D-7).
                    found.is_empty() || take((found.start(), found.end()), &mut out)
                });
                interrupt::scanned(text.len())?;
            }
            Search::Word(search) => {
                // The search applies the `valid` filter to each match as it finds it, and
                // stops at `cap` accepted matches (S-D-12).
                out = search.word.matches(text, Some(cap), keep)?;
            }
        }
        Ok(out)
    }
}

/// A declared string, compiled: its searches, one per pattern, and its `valid` check.
#[derive(Clone, Debug)]
pub struct Compiled {
    /// The searches, in the order of the string's patterns.
    pub searches: Vec<Search>,
    /// The `valid` check, which keeps only the matches it accepts (S-D-12).
    pub valid: Option<fn(&str) -> bool>,
}

/// A string declaration with invalid modifiers or an empty pattern list.
#[derive(Debug)]
pub enum StringFormError {
    /// The modifier and why the engine refuses it.
    Modifier(String),
    /// The string's label and the requirement for at least one pattern.
    EmptyPatterns(String),
}

impl std::fmt::Display for StringFormError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Modifier(message) | Self::EmptyPatterns(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for StringFormError {}

/// Checks that `string` lists at least one pattern and checks its modifiers (S-D-2, S-D-10,
/// S-D-12): a known `valid` check, a valid `before` or `after` spec only with `fullword` and
/// without `nocase`, and `base64` with none of `regex`, `nocase` and `valid`. Source and
/// archive loads both run this check (S-F-38 step 3).
///
/// # Errors
///
/// What is wrong with the first modifier or the empty list, and what to write.
pub fn modifiers(string: &Pattern, label: &str) -> Result<(), StringFormError> {
    use StringFormError::{EmptyPatterns, Modifier};

    if let Some(check) = &string.valid
        && quarry_pii::check(check).is_none()
    {
        let known: Vec<String> = quarry_pii::CHECKS
            .iter()
            .map(|c| format!("\"{c}\""))
            .collect();
        return Err(Modifier(format!(
            "`valid`: Unknown check \"{check}\"; the checks are {}",
            known.join(", ")
        )));
    }
    for (end, spec) in [("before", &string.before), ("after", &string.after)] {
        let Some(spec) = spec else { continue };
        if !string.fullword {
            return Err(Modifier(format!(
                "`{end}` changes what `fullword` keeps away from a match: write `fullword {end} \"...\"`"
            )));
        }
        if string.nocase {
            return Err(Modifier(format!(
                "`{end}` names characters as written, so a string with it cannot be `nocase`: \
                 to ignore case in the pattern, write `(?i)` inside a `regex`"
            )));
        }
        neighbors::check(spec, end).map_err(Modifier)?;
    }
    if string.base64 {
        for (other, written) in [
            ("regex", string.regex),
            ("nocase", string.nocase),
            ("valid", string.valid.is_some()),
        ] {
            if written {
                // C-47: base64 encodes a literal's bytes, which these change.
                return Err(Modifier(format!(
                    "`base64` encodes the pattern's text, so a string with it cannot be `{other}`"
                )));
            }
        }
    }
    if string.patterns.is_empty() {
        return Err(EmptyPatterns(format!(
            "{label} lists no patterns; write at least one"
        )));
    }
    Ok(())
}

impl Compiled {
    /// Compiles `string`.
    ///
    /// # Errors
    ///
    /// Each pattern the regex dialect rejects (S-D-14 to S-D-21), in the string's
    /// order, a `fullword` search past the size limit included; never empty.
    ///
    /// # Panics
    ///
    /// When `string` has modifiers that [`modifiers`] refuses.
    pub fn new(string: &Pattern) -> Result<Compiled, Vec<DialectError>> {
        let valid = string
            .valid
            .as_deref()
            .map(|name| quarry_pii::check(name).expect("the loader knows every check (S-D-12)"));
        let side = |spec: &Option<String>, end: &str| {
            spec.as_deref().map(|spec| {
                neighbors::side(spec, end).expect("the loader checked the spec (S-D-10)")
            })
        };
        let before = side(&string.before, "before");
        let after = side(&string.after, "after");
        let mut searches = Vec::with_capacity(string.patterns.len());
        let mut errors = Vec::new();
        for pattern in &string.patterns {
            match search(string, pattern, before.as_ref(), after.as_ref()) {
                Ok(search) => searches.push(search),
                Err(error) => errors.push(error),
            }
        }
        if errors.is_empty() {
            Ok(Compiled { searches, valid })
        } else {
            Err(errors)
        }
    }
}

/// The search of `pattern`, one pattern of `string`.
fn search(
    string: &Pattern,
    pattern: &str,
    before: Option<&Side>,
    after: Option<&Side>,
) -> Result<Search, DialectError> {
    let literal = if string.base64 {
        base64(pattern.as_bytes())
    } else {
        pattern.to_owned()
    };
    Ok(if string.fullword {
        let text = if string.regex {
            pattern.to_owned()
        } else {
            regex_syntax::escape(&literal)
        };
        let key = Key {
            word: Some((string.regex, string.before.clone(), string.after.clone())),
            text,
            nocase: string.nocase,
        };
        Search::Word(shared(&WORDS, &key, || {
            word(&key.text, string.regex, string.nocase, before, after)
        })?)
    } else if string.regex {
        tilde(pattern, string.nocase)?
    } else if string.nocase {
        Search::Folded(Lowered::new(&literal).text)
    } else {
        Search::Literal(literal)
    })
}

/// A regex search of `~` (S-D-28): the pattern as written, with `nocase` from a declared
/// string.
///
/// # Errors
///
/// What the dialect rejects.
pub fn tilde(pattern: &str, nocase: bool) -> Result<Search, DialectError> {
    let key = Key {
        word: None,
        text: pattern.to_owned(),
        nocase,
    };
    let search = shared(&REGEXES, &key, || {
        let analysed = dialect::analyse(pattern, nocase)?;
        // Only a regex whose syntax admits it to the set needs its NFA's size.
        let set_member = analysed.checked.set_syntax && fits_set(analysed.program_size());
        let regex = dialect::shared_regex(pattern, nocase)?;
        let large = regex.get().memory_usage() >= LARGE_REGEX;
        let hir = analysed.hir();
        let direct =
            large && !regex.get().is_accelerated() && !hir.properties().is_alternation_literal();
        let stepped = Stepped::for_bank(pattern, nocase, hir, direct)?;
        let ordinary = if direct { stepped.ordinary(hir) } else { None };
        let short = if let Some(program) = ordinary {
            ShortSearch::Hybrid {
                program: Box::new(program),
                fallback: stepped.range_fallback(),
                scratch: CacheSlot::new(),
            }
        } else {
            ShortSearch::Meta {
                regex,
                scratch: large.then(PerProcess::new),
            }
        };
        Ok(RegexSearch {
            shape: analysed.shape,
            text: pattern.to_owned(),
            nocase,
            set_member,
            stepped,
            short,
        })
    })?;
    Ok(Search::Regex(search))
}

/// The `fullword` search of `text`, a regex or an escaped literal (`regex` false), with the
/// given ends.
fn word(
    text: &str,
    regex: bool,
    nocase: bool,
    before: Option<&Side>,
    after: Option<&Side>,
) -> Result<WordSearch, DialectError> {
    let (set_syntax, required) = if regex {
        let analysed = dialect::analyse(text, nocase)?;
        (analysed.checked.set_syntax, analysed.shape.required)
    } else {
        (true, dialect::shape(text, nocase)?.required)
    };
    let word = Word::new(text, nocase, before, after)?;
    let wrapped = word.prefilter().to_owned();
    // Only a search whose pattern's syntax admits it to the set needs the wrapped NFA's size.
    let set_member = set_syntax && fits_set(dialect::program_size(&wrapped, nocase));
    Ok(WordSearch {
        word,
        required,
        text: wrapped,
        nocase,
        set_member,
    })
}

/// Whether an NFA of `size` states fits a regex set (PM-36).
fn fits_set(size: Option<usize>) -> bool {
    size.is_some_and(|size| size <= super::bank::SET_PROGRAM_SIZE)
}

/// What decides a regex or `fullword` search: two patterns with equal keys compile to equal
/// searches, which one key of [`REGEXES`] or [`WORDS`] holds.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Key {
    /// For a `fullword` search: whether its pattern is a regex, and its `before` and `after`
    /// specs.
    word: Option<(bool, Option<String>, Option<String>)>,
    /// The regex, or a `fullword` literal escaped.
    text: String,
    nocase: bool,
}

/// The regex searches and the `fullword` searches the programs of a process share.
static REGEXES: PerProcess<Store<Key, RegexSearch, DialectError>> = PerProcess::new();
static WORDS: PerProcess<Store<Key, WordSearch, DialectError>> = PerProcess::new();

/// The standard base64 encoding of `bytes`, with `=` padding (S-D-11).
#[must_use]
pub fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for (index, shift) in [18u32, 12, 6, 0].into_iter().enumerate() {
            if index <= chunk.len() {
                out.push(char::from(ALPHABET[((n >> shift) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// The S-D-13 union of match sequences: ordered by start then end, a range several patterns
/// match given once.
#[must_use]
pub fn union(mut ranges: Vec<Range>) -> Vec<Range> {
    ranges.sort_unstable();
    ranges.dedup();
    ranges
}

/// Visits ordered ranges and their sequence indexes, stopping when the reader says it
/// has enough or its checkpoint returns a stop.
pub(crate) fn merge_ordered<I, E>(
    mut sequences: Vec<I>,
    mut checkpoint: impl FnMut() -> Result<(), E>,
    mut visit: impl FnMut(Range, usize) -> bool,
) -> Result<(), E>
where
    I: Iterator<Item = Range>,
{
    let mut pending = BinaryHeap::with_capacity(sequences.len());
    for (index, ranges) in sequences.iter_mut().enumerate() {
        if index.is_multiple_of(64) {
            checkpoint()?;
        }
        if let Some(range) = ranges.next() {
            pending.push(Reverse((range, index)));
        }
    }

    let mut read = 0usize;
    while let Some(mut first) = pending.peek_mut() {
        if read.is_multiple_of(64) {
            checkpoint()?;
        }
        read += 1;
        #[cfg(feature = "fakes")]
        {
            use crate::services::work::Work;
            use crate::services::work::record;
            record(Work::MergedRange, 1);
            record(Work::OrderedRange, 1);
        }
        let Reverse((range, index)) = *first;
        if !visit(range, index) {
            break;
        }
        if let Some(next) = sequences[index].next() {
            *first = Reverse((next, index));
        } else {
            PeekMut::pop(first);
        }
    }
    checkpoint()
}

pub(super) fn union_interruptible(mut ranges: Vec<Range>) -> Result<Vec<Range>, Stopped> {
    const RANGES: usize = interrupt::INTERVAL / std::mem::size_of::<Range>();
    let mut ordered = true;
    let mut previous = None;
    for part in ranges.chunks_mut(RANGES) {
        interrupt::check()?;
        interrupt::scanned(std::mem::size_of_val(part))?;
        part.sort_unstable();
        ordered &= previous <= part.first().copied();
        previous = part.last().copied();
    }
    if ordered {
        let mut kept = 0;
        for read in 0..ranges.len() {
            if read.is_multiple_of(RANGES) {
                interrupt::check()?;
                let count = (ranges.len() - read).min(RANGES);
                interrupt::scanned(count * std::mem::size_of::<Range>())?;
            }
            #[cfg(feature = "fakes")]
            crate::services::work::record(crate::services::work::Work::MergedRange, 1);
            if kept == 0 || ranges[kept - 1] != ranges[read] {
                ranges[kept] = ranges[read];
                kept += 1;
            }
        }
        ranges.truncate(kept);
        interrupt::check()?;
        return Ok(ranges);
    }
    let mut union = Vec::new();
    merge_ordered(
        ranges
            .chunks(RANGES)
            .map(|part| part.iter().copied())
            .collect(),
        || {
            interrupt::check()?;
            interrupt::scanned(64 * std::mem::size_of::<Range>())
        },
        |range, _| {
            if union.last() != Some(&range) {
                union.push(range);
            }
            true
        },
    )?;
    Ok(union)
}

/// `ranges`, byte ranges of `text` in order of start, as code-point ranges.
///
/// # Panics
///
/// When a range does not fall on character boundaries of `text`.
#[must_use]
pub fn code_points(text: &str, ranges: &[Range]) -> Vec<Range> {
    if text.is_ascii() {
        return ranges.to_vec();
    }
    let mut boundaries: Vec<usize> = ranges.iter().flat_map(|(s, e)| [*s, *e]).collect();
    boundaries.sort_unstable();
    boundaries.dedup();
    let mut points = Vec::with_capacity(boundaries.len());
    let (mut byte, mut point) = (0, 0);
    for boundary in &boundaries {
        point += text[byte..*boundary].chars().count();
        byte = *boundary;
        points.push(point);
    }
    let at = |offset: usize| points[boundaries.binary_search(&offset).expect("a boundary")];
    ranges.iter().map(|(s, e)| (at(*s), at(*e))).collect()
}

#[cfg(test)]
mod tests {
    use super::{
        HybridCache, Input, Key, REGEXES, Searcher, Stepped, Store, base64, dialect, tilde,
    };
    use crate::load::{Environment, Source, Version, load};
    use crate::pattern::interrupt::INTERVAL;

    #[test]
    fn ordinary_range_search_recovers_when_its_lazy_dfa_gives_up() {
        let pattern = "[01]*1[01]{10}x";
        let analysed = dialect::analyse(pattern, false).expect("the pattern compiles");
        let hir = analysed.hir();
        let stepped = Stepped::for_bank(pattern, false, hir, true).expect("the bank builds");
        let program = stepped
            .ordinary_with_capacity(hir, 8 << 10)
            .expect("the small cache can start a search");
        let fallback = stepped.range_fallback();
        let mut bits = 42u32;
        let mut text: String = (0..8192)
            .map(|_| {
                bits = bits.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                char::from(b'0' + (bits >> 31) as u8)
            })
            .collect();
        text.push_str("10000000000x");
        let input = Input::new(&text);
        assert!(program.try_search(&mut program.cache(), &input).is_err());

        let regex = dialect::compile(pattern, false).expect("the pattern compiles");
        let expected: Vec<_> = regex.find_iter(&text).collect();
        assert_eq!(expected.len(), 1);
        let mut cache = HybridCache::new(&program);
        let mut searcher = Searcher::new(input);
        let mut found = Vec::new();
        while let Some(matched) =
            searcher.advance(|input| Ok(cache.find(&program, &fallback, input)))
        {
            found.push(matched);
        }
        assert_eq!(found, expected);
        assert!(cache.fallback.is_some());
    }

    #[test]
    fn a_regex_that_fails_to_build_keeps_its_error_for_every_later_load() {
        // A build's outcome is a function of its key (pattern/shared.rs), so the store keeps
        // the error, and a later load of the pattern reads it without compiling again.
        let pattern = "kept failure{";
        let text = format!(
            "rule \"R\"\nstrings:\n    $a = \"{pattern}\" regex\ncondition:\n    any m in user_messages where $a in m.content\n"
        );
        let environment = Environment::empty(Version::parse("2.0.0a1").expect("a version"));
        let load_error = || {
            load(
                &[Source {
                    name: "inline:0".to_owned(),
                    text: text.clone(),
                }],
                &environment,
            )
            .expect_err("the pattern does not load")
        };
        let first = load_error();
        assert_eq!(first.code, Some("regex_syntax"), "{first}");
        let key = Key {
            word: None,
            text: pattern.to_owned(),
            nocase: false,
        };
        let kept = REGEXES
            .get(Store::default)
            .failure(&key)
            .expect("the store keeps the failure");
        assert_eq!(kept.code, "regex_syntax");
        let second = load_error();
        assert_eq!(second.to_string(), first.to_string());
    }

    #[test]
    fn base64_follows_rfc_4648() {
        assert_eq!(base64(b"secret"), "c2VjcmV0");
        assert_eq!(base64("é".as_bytes()), "w6k=");
        assert_eq!(base64(b"ab"), "YWI=");
        assert_eq!(base64(b"a"), "YQ==");
        assert_eq!(base64(b""), "");
    }

    #[test]
    fn a_regex_whose_empty_match_can_split_a_code_point_walks_a_short_text_ki_944() {
        // The crate's search restarts one byte after such a match and rescans the text, on a
        // text too short for a stop check as on a long one, so every such search walks.
        let text = "a ".repeat(32_765) + "aéa";
        assert!(text.len() <= INTERVAL);
        let split = tilde("(?-u:\\B)|z{10}", false).expect("compiles");
        assert!(split.stepped(&text).is_some());
        assert_eq!(split.is_match(&text), Ok(false));
        let whole = tilde("(?-u:\\b)z{10}", false).expect("compiles");
        assert!(whole.stepped(&text).is_none());
    }
}
