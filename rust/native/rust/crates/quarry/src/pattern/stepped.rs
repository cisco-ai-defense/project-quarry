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

//! A regex search over a long text that observes the evaluation's stop (S-H-33). It walks
//! the crate's lazy DFA as `regex-automata`'s own search loop does, a run of untagged states
//! at a time, each run no longer than the bytes left before the next charge, so it can
//! charge each [`interrupt::INTERVAL`] bytes it scans to [`interrupt::scanned`], and it
//! reports the matches `regex::Regex::find_iter` reports: leftmost-first ends found forward,
//! starts found by the anchored reverse DFA when the pattern does not fix them, an empty
//! match that splits a code point skipped, and an empty match at the previous match's end
//! stepped over. A Boolean search walks a
//! second lazy DFA over the same NFA that keeps every thread alive (`MatchKind::All`), as the
//! crate's regex set does, once over the text: it passes over a match that ends inside a code
//! point, which only an empty match can, and answers at the first match ending on a code-point
//! boundary, so it answers what `regex::Regex::find` finds. A regex whose empty match can
//! split a code point finds its matches from the code-point boundaries where a match starts,
//! which one walk of a reverse DFA that keeps every match finds, each match's end by an
//! anchored forward walk from its start: the crate's search, which retries one byte later
//! after such an empty match, rescans the text for each one. A prefilter skips ahead one
//! window at a time, each no longer than the bytes left before the next charge; a `fullword`
//! search's prefilter is its group's prefix, and a skip lands as far before a candidate as
//! the part before the group reaches. The lazy DFA never gives up (no minimum clear count),
//! so a pattern whose states overflow the cache runs slowly but exactly; a Unicode boundary on
//! non-ASCII input switches to a checkpointed walk of the same NFA (S-D-38).

use regex_automata::hybrid::dfa;
use regex_automata::hybrid::regex::{Cache as PairCache, Regex};
use regex_automata::nfa::thompson;
use regex_automata::util::look::Look;
use regex_automata::util::prefilter::Prefilter;
use regex_automata::util::syntax;
use regex_automata::{Anchored, Input, Match, MatchError, MatchKind, Span};
use regex_syntax::hir::Hir;

use super::captures::CaptureWalk;
use super::dialect;
use super::interrupt;
use crate::foundation::fault::Stopped;

/// Why a lazy DFA walk ended early.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Halt {
    /// The evaluation's stop came; the thread is marked interrupted.
    Stopped,
    /// The lazy DFA gave up or met a byte it quits on.
    Failed,
}

impl From<Stopped> for Halt {
    fn from(_: Stopped) -> Self {
        Self::Stopped
    }
}

/// How a forward walk ends.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// At the end of the leftmost-first match.
    Leftmost,
    /// At the end of the leftmost-first match that starts where the walk starts.
    Anchored,
    /// At the first match end on a code-point boundary, any match's, walking the
    /// [`Stepped::any`] DFA.
    Any,
}

/// One regex compiled for stepped searches.
#[derive(Debug)]
pub struct Stepped {
    machine: Machine,
    /// The forward NFA's lazy DFA with every match kept (`MatchKind::All`), for Boolean
    /// searches: a leftmost-first DFA drops the threads that start after a match it has
    /// found, so passing over an empty match inside a code point would lose them.
    any: dfa::DFA,
    /// Whether an empty match can end inside a code point: the regex can match the empty
    /// text and holds `(?-u:\B)` or an ASCII half-word boundary, the assertions that hold
    /// between two bytes of one code point, neither of which is an ASCII word character. `regex::Regex::is_match` can then answer false although
    /// `regex::Regex::find` finds a match ([`Stepped::splits_code_points`]).
    splits: bool,
    /// For a regex whose empty match can split a code point: the reverse NFA's unanchored
    /// lazy DFA with every match kept, whose walk from the text's end finds every position
    /// where a match starts ([`Stepped::match_starts`]).
    starts: Option<dfa::DFA>,
    prefilter: Option<Prefilter>,
    /// How far before a prefilter's candidate a match can start: 0 when the prefilter is the
    /// regex's own prefix, the longest text of the part before a `fullword` group when it is
    /// the group's prefix ([`Stepped::word`]).
    back: usize,
    /// Whether every search start has one start state, so a prefilter's skip keeps it.
    universal_start: bool,
}

#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "keep the DFA handles inline in the shared matcher"
)]
enum Machine {
    Pair(Regex),
    Known {
        forward: dfa::DFA,
        start: MatchStart,
    },
}

/// The start of a match is known without following the suffix backwards.
#[derive(Clone, Copy, Debug)]
enum MatchStart {
    Absolute,
    Width(usize),
}

impl MatchStart {
    fn at(self, end: usize) -> usize {
        match self {
            MatchStart::Absolute => 0,
            MatchStart::Width(width) => end - width,
        }
    }
}

impl Machine {
    fn forward(&self) -> &dfa::DFA {
        match self {
            Machine::Pair(pair) => pair.forward(),
            Machine::Known { forward, .. } => forward,
        }
    }

    fn scratch(&self) -> Cache {
        Cache(match self {
            Machine::Pair(regex) => DirectionCaches::Pair(regex.create_cache()),
            Machine::Known { forward, .. } => DirectionCaches::Forward(forward.create_cache()),
        })
    }

    fn reverse(&self) -> Option<&dfa::DFA> {
        match self {
            Machine::Pair(pair) => Some(pair.reverse()),
            Machine::Known { .. } => None,
        }
    }
}

/// Scratch for one stepped regex. Known match starts need forward scratch only.
#[derive(Debug)]
pub(super) struct Cache(DirectionCaches);

#[allow(
    clippy::large_enum_variant,
    reason = "keep the scratch headers inline during a walk"
)]
#[derive(Debug)]
enum DirectionCaches {
    Pair(PairCache),
    Forward(dfa::Cache),
}

impl Cache {
    fn directions(&mut self) -> (&mut dfa::Cache, Option<&mut dfa::Cache>) {
        match &mut self.0 {
            DirectionCaches::Pair(cache) => {
                let (forward, reverse) = cache.as_parts_mut();
                (forward, Some(reverse))
            }
            DirectionCaches::Forward(cache) => (cache, None),
        }
    }
}

/// The unmetered search over the stepped matcher’s immutable NFAs.
#[derive(Debug)]
pub(super) struct Ordinary(Machine);

impl Ordinary {
    pub(super) fn cache(&self) -> Cache {
        self.0.scratch()
    }

    /// Unmetered Boolean search for a regex whose empty matches cannot split a code point.
    pub(super) fn try_is_match(&self, cache: &mut Cache, text: &str) -> Result<bool, MatchError> {
        let input = Input::new(text).earliest(true);
        self.0
            .forward()
            .try_search_fwd(cache.directions().0, &input)
            .map(|found| found.is_some())
    }

    /// Unmetered leftmost-first span search for a regex that cannot split a code point.
    pub(super) fn try_search(
        &self,
        cache: &mut Cache,
        input: &Input<'_>,
    ) -> Result<Option<Match>, MatchError> {
        match (&self.0, &mut cache.0) {
            (Machine::Pair(regex), DirectionCaches::Pair(cache)) => regex.try_search(cache, input),
            (Machine::Known { forward, start }, DirectionCaches::Forward(cache)) => {
                forward.try_search_fwd(cache, input).map(|found| {
                    found.map(|end| Match::new(end.pattern(), start.at(end.offset())..end.offset()))
                })
            }
            _ => unreachable!("the cache was created by its regex"),
        }
    }
}

/// Counts the bytes a search scans and charges them to the stop check each time they reach
/// the thread's allowance ([`interrupt::allowance`]), so the check comes once per interval
/// across searches, and the rest when the search ends.
pub(super) struct Meter {
    bytes: usize,
    limit: usize,
}

impl Meter {
    pub(super) fn new() -> Meter {
        Meter {
            bytes: 0,
            limit: interrupt::allowance(),
        }
    }

    pub(super) fn tick(&mut self) -> Result<(), Stopped> {
        self.advance(1)
    }

    fn advance(&mut self, bytes: usize) -> Result<(), Stopped> {
        self.bytes += bytes;
        if self.bytes >= self.limit {
            self.flush()?;
        }
        Ok(())
    }

    /// The bytes left before the next charge.
    fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.bytes).max(1)
    }

    pub(super) fn flush(&mut self) -> Result<(), Stopped> {
        let bytes = std::mem::take(&mut self.bytes);
        let charged = interrupt::scanned(bytes);
        self.limit = interrupt::allowance();
        charged
    }
}

impl Stepped {
    /// Compiles `text` with `nocase` and prepares its stepped searches at load time.
    ///
    /// # Errors
    ///
    /// The dialect rejects the pattern or its automata cannot be built.
    pub fn new(text: &str, nocase: bool) -> Result<Stepped, dialect::DialectError> {
        let syntax = Self::syntax(nocase);
        let hir = syntax::parse_with(text, &syntax)
            .map_err(|error| dialect::syntax(error.to_string()))?;
        Self::build(text, syntax, Self::prefix(&hir), 0, None, false)
    }

    /// The bank validates both NFA size limits before preparing a forward-only search.
    /// Keep the paired check for literal alternatives because meta can skip both NFAs.
    pub(super) fn for_bank(
        text: &str,
        nocase: bool,
        hir: &Hir,
        fallback: bool,
    ) -> Result<Stepped, dialect::DialectError> {
        let properties = hir.properties();
        let start = if properties.is_alternation_literal() {
            None
        } else if properties
            .look_set_prefix()
            .contains(regex_syntax::hir::Look::Start)
        {
            Some(MatchStart::Absolute)
        } else {
            properties
                .minimum_len()
                .filter(|&width| width != 0 && properties.maximum_len() == Some(width))
                .map(MatchStart::Width)
        };
        Self::build(
            text,
            Self::syntax(nocase),
            Self::prefix(hir),
            0,
            start,
            fallback,
        )
    }

    /// `before` followed by `word` and the rest of `text`, its whole text, compiled as
    /// [`Stepped::new`] compiles it, with a prefilter of `word`'s prefix when `before` has a
    /// longest text: every match starts no further than that before a candidate of `word`,
    /// so a skip to that far before the next candidate passes no match start.
    #[must_use]
    pub fn word(text: &str, nocase: bool, before: &str, word: &str) -> Option<Stepped> {
        let syntax = Self::syntax(nocase);
        let back = syntax::parse_with(before, &syntax)
            .ok()?
            .properties()
            .maximum_len();
        let prefilter = match back {
            Some(_) => Self::prefix(&syntax::parse_with(word, &syntax).ok()?),
            None => None,
        };
        Self::build(text, syntax, prefilter, back.unwrap_or(0), None, false).ok()
    }

    fn syntax(nocase: bool) -> syntax::Config {
        syntax::Config::new()
            .case_insensitive(nocase)
            .nest_limit(dialect::NEST_LIMIT + dialect::WRAP_DEPTH)
    }

    /// A fast prefilter of the texts a match of `hir` starts with.
    fn prefix(hir: &Hir) -> Option<Prefilter> {
        Prefilter::from_hir_prefix(MatchKind::LeftmostFirst, hir).filter(Prefilter::is_fast)
    }

    fn build(
        text: &str,
        syntax: syntax::Config,
        prefilter: Option<Prefilter>,
        back: usize,
        start: Option<MatchStart>,
        fallback: bool,
    ) -> Result<Stepped, dialect::DialectError> {
        #[cfg(feature = "fakes")]
        crate::services::work::record(crate::services::work::Work::PatternBuild, 1);
        let config = || {
            dfa::Config::new()
                .unicode_word_boundary(true)
                .cache_capacity(dialect::HYBRID_CACHE)
                .skip_cache_capacity_check(true)
                .minimum_cache_clear_count(None)
                // A start state is tagged where a prefilter can skip from it; the walk runs
                // the prefilter itself.
                .specialize_start_states(prefilter.is_some())
        };
        let thompson = thompson::Config::new().nfa_size_limit(Some(dialect::SIZE_LIMIT));
        let machine = if fallback {
            // The stepped DFA ignores captures. Keeping the overall range slots lets the
            // PikeVM handle any native search error over the same forward NFA.
            let nfa = thompson::Compiler::new()
                .syntax(syntax)
                .configure(
                    thompson
                        .clone()
                        .which_captures(thompson::WhichCaptures::Implicit),
                )
                .build(text)
                .map_err(|error| dialect::nfa_error(&error))?;
            let forward = dfa::Builder::new()
                .configure(config())
                .build_from_nfa(nfa)
                .map_err(|error| dialect::hybrid_error(&error))?;
            if let Some(start) = start {
                Machine::Known { forward, start }
            } else {
                let reverse = dfa::Builder::new()
                    .syntax(syntax)
                    .thompson(thompson.reverse(true))
                    .configure(
                        config()
                            .match_kind(MatchKind::All)
                            .specialize_start_states(false),
                    )
                    .build(text)
                    .map_err(|error| dialect::hybrid_error(&error))?;
                Machine::Pair(Regex::builder().build_from_dfas(forward, reverse))
            }
        } else if let Some(start) = start {
            let forward = dfa::Builder::new()
                .syntax(syntax)
                .thompson(thompson)
                .configure(config())
                .build(text)
                .map_err(|error| dialect::hybrid_error(&error))?;
            Machine::Known { forward, start }
        } else {
            let pair = Regex::builder()
                .syntax(syntax)
                .thompson(thompson)
                .dfa(config())
                .build(text)
                .map_err(|error| dialect::hybrid_error(&error))?;
            Machine::Pair(pair)
        };
        let nfa = machine.forward().get_nfa();
        let any = dfa::Builder::new()
            .configure(config().match_kind(MatchKind::All))
            .build_from_nfa(nfa.clone())
            .map_err(|error| dialect::hybrid_error(&error))?;
        let looks = nfa.look_set_any();
        let splits = machine.reverse().is_some()
            && nfa.has_empty()
            && [
                Look::WordAsciiNegate,
                Look::WordStartHalfAscii,
                Look::WordEndHalfAscii,
            ]
            .into_iter()
            .any(|look| looks.contains(look));
        let starts = if splits {
            Some(
                dfa::Builder::new()
                    .configure(config().match_kind(MatchKind::All))
                    .build_from_nfa(
                        machine
                            .reverse()
                            .expect("split match starts use a reverse DFA")
                            .get_nfa()
                            .clone(),
                    )
                    .map_err(|error| dialect::hybrid_error(&error))?,
            )
        } else {
            None
        };
        let universal_start = nfa.look_set_prefix_any().is_empty();
        Ok(Stepped {
            machine,
            any,
            splits,
            starts,
            prefilter,
            back,
            universal_start,
        })
    }

    /// Complete span fallback over the same forward program used by the lazy DFA.
    pub(super) fn range_fallback(&self) -> thompson::pikevm::PikeVM {
        let nfa = self.machine.forward().get_nfa();
        debug_assert_eq!(nfa.group_info().implicit_slot_len(), 2);
        thompson::pikevm::PikeVM::new_from_nfa(nfa.clone())
            .expect("the bank's dialect supports every look assertion")
    }

    #[cfg(test)]
    pub(super) fn forward_nfa(&self) -> &thompson::NFA {
        self.machine.forward().get_nfa()
    }

    #[cfg(test)]
    pub(super) fn has_reverse(&self) -> bool {
        self.machine.reverse().is_some()
    }

    /// The crate's unmetered kernel over the same NFAs. Match the meta engine's
    /// cache guards so costly state churn falls back to the `PikeVM`.
    pub(super) fn ordinary(&self, hir: &Hir) -> Option<Ordinary> {
        self.ordinary_with_capacity(hir, dialect::HYBRID_CACHE)
    }

    pub(super) fn ordinary_with_capacity(&self, hir: &Hir, capacity: usize) -> Option<Ordinary> {
        if self.splits {
            return None;
        }
        let make = |dfa: &dfa::DFA, prefilter: Option<Prefilter>| {
            let configured = dfa
                .get_config()
                .clone()
                .cache_capacity(capacity)
                .starts_for_each_pattern(true)
                .unicode_word_boundary(true)
                .skip_cache_capacity_check(false)
                .minimum_cache_clear_count(Some(3))
                .minimum_bytes_per_state(Some(10))
                .specialize_start_states(prefilter.is_some())
                .prefilter(prefilter);
            dfa::Builder::new()
                .configure(configured)
                .build_from_nfa(dfa.get_nfa().clone())
                .ok()
        };
        let absolute = hir
            .properties()
            .look_set_prefix()
            .contains(regex_syntax::hir::Look::Start);
        let prefix = if absolute {
            None
        } else {
            Prefilter::from_hir_prefix(MatchKind::LeftmostFirst, hir)
        };
        let forward = make(self.machine.forward(), prefix)?;
        let machine = match &self.machine {
            Machine::Pair(pair) => Machine::Pair(
                Regex::builder().build_from_dfas(forward, make(pair.reverse(), None)?),
            ),
            Machine::Known { start, .. } => Machine::Known {
                forward,
                start: *start,
            },
        };
        Some(Ordinary(machine))
    }

    /// Passes each match of `text`, as `regex::Regex::find_iter` gives them, to `take` until
    /// it returns false.
    ///
    /// # Errors
    ///
    /// [`Halt`] when the search ends before the text does; the matches already passed stand.
    pub fn find_iter(
        &self,
        text: &str,
        take: impl FnMut(usize, usize) -> bool,
    ) -> Result<(), Halt> {
        self.ranges(text, take).map_err(Halt::from)
    }

    pub(super) fn ranges(
        &self,
        text: &str,
        mut take: impl FnMut(usize, usize) -> bool,
    ) -> Result<(), Stopped> {
        let mut cache = self.machine.scratch();
        let (forward, mut reverse) = cache.directions();
        let mut meter = Meter::new();
        let mut walk = None;
        let starts = match &self.starts {
            Some(dfa) => match match_starts(dfa, text.as_bytes(), &mut meter) {
                Ok(starts) => Some(starts),
                Err(Halt::Stopped) => return Err(Stopped),
                Err(Halt::Failed) => {
                    walk = Some(CaptureWalk::default());
                    None
                }
            },
            None => None,
        };
        let mut find = |at: usize, meter: &mut Meter| {
            if walk.is_none() {
                let result = match &starts {
                    Some(starts) => self.find_from_start(forward, starts, text, at, meter),
                    None => self.find_at(forward, reverse.as_deref_mut(), text, at, meter),
                };
                match result {
                    Ok(found) => return Ok(found),
                    Err(Halt::Stopped) => return Err(Stopped),
                    Err(Halt::Failed) => {}
                }
            }
            // Retry only the unfinished search, from its original cursor. A match can
            // start before the quit byte. Look assertions still see the entire text.
            walk.get_or_insert_default().whole(
                self.machine.forward().get_nfa(),
                text,
                at,
                false,
                meter,
            )
        };
        let mut at = 0;
        let mut last_end = None;
        loop {
            let Some(mut found) = find(at, &mut meter)? else {
                return meter.flush();
            };
            if found.0 == found.1 && Some(found.1) == last_end {
                // An empty match at the previous match's end is stepped over, as the crate's
                // iterator steps.
                let resume = next_char_boundary(text, at);
                for _ in at..resume.min(text.len()) {
                    meter.tick()?;
                }
                let Some(next) = find(resume, &mut meter)? else {
                    return meter.flush();
                };
                found = next;
            }
            at = found.1;
            last_end = Some(found.1);
            if !take(found.0, found.1) {
                return meter.flush();
            }
        }
    }

    /// A cache for [`Stepped::find_from`], which a walk of several searches keeps.
    #[must_use]
    pub fn cache(&self) -> PairCache {
        let Machine::Pair(regex) = &self.machine else {
            unreachable!("only the bank uses a forward-only stepped DFA");
        };
        regex.create_cache()
    }

    /// The first match of `text` at or after `at`, as `regex::Regex::find_at` finds it; with
    /// `anchored`, only a match that starts at `at`. `cache` is this regex's.
    ///
    /// # Errors
    ///
    /// [`Halt`] when the search ends before it knows.
    pub fn find_from(
        &self,
        cache: &mut PairCache,
        text: &str,
        at: usize,
        anchored: bool,
    ) -> Result<Option<(usize, usize)>, Halt> {
        let (forward, reverse) = cache.as_parts_mut();
        let mut meter = Meter::new();
        let found = if anchored {
            self.forward(forward, text.as_bytes(), at, Mode::Anchored, &mut meter)
                .map(|end| end.map(|end| (at, end)))
        } else {
            self.find_at(forward, Some(reverse), text, at, &mut meter)
        };
        meter.flush()?;
        found
    }

    /// Whether an empty match can end inside a code point, so that
    /// `regex::Regex::is_match`, which restarts its search one byte later each time it finds
    /// one, can answer false where [`Stepped::is_match`] finds a match.
    #[must_use]
    pub fn splits_code_points(&self) -> bool {
        self.splits
    }

    /// Whether the regex matches anywhere in `text`, an empty match included: whether
    /// `regex::Regex::find` finds a match. One walk of the text: an empty match inside a code
    /// point is passed over, not searched again from a later start.
    ///
    /// # Errors
    ///
    /// [`Halt`] when the search ends before it knows.
    pub fn is_match(&self, text: &str) -> Result<bool, Halt> {
        let mut cache = dfa::Cache::new(&self.any);
        let mut meter = Meter::new();
        let found = match self.forward(&mut cache, text.as_bytes(), 0, Mode::Any, &mut meter) {
            Ok(end) => end.is_some(),
            Err(Halt::Stopped) => return Err(Halt::Stopped),
            Err(Halt::Failed) => CaptureWalk::default()
                .whole(self.any.get_nfa(), text, 0, true, &mut meter)?
                .is_some(),
        };
        meter.flush()?;
        Ok(found)
    }

    /// The leftmost-first match at or after `at`, for a regex whose empty match can split a
    /// code point: the first of `starts` at or after `at`, the leftmost start, and the end of
    /// the leftmost-first match from it, as the crate's search finds it after passing over
    /// every empty match inside a code point before it.
    fn find_from_start(
        &self,
        forward: &mut dfa::Cache,
        starts: &Starts,
        text: &str,
        at: usize,
        meter: &mut Meter,
    ) -> Result<Option<(usize, usize)>, Halt> {
        let Some(start) = starts.first_at(at) else {
            return Ok(None);
        };
        let end = self
            .forward(forward, text.as_bytes(), start, Mode::Anchored, meter)?
            .ok_or(Halt::Failed)?;
        Ok(Some((start, end)))
    }

    /// The leftmost-first match at or after `at`, skipping an empty match that splits a
    /// code point.
    fn find_at(
        &self,
        forward: &mut dfa::Cache,
        reverse: Option<&mut dfa::Cache>,
        text: &str,
        mut at: usize,
        meter: &mut Meter,
    ) -> Result<Option<(usize, usize)>, Halt> {
        loop {
            if at > text.len() {
                return Ok(None);
            }
            let Some(end) = self.forward(forward, text.as_bytes(), at, Mode::Leftmost, meter)?
            else {
                return Ok(None);
            };
            // Only an empty match can end inside a code point (UTF-8 mode). Because
            // `Mode::Leftmost` prefers any match starting before `end`, no valid match can
            // start before the next code-point boundary after `end`.
            if !text.is_char_boundary(end) {
                at = next_char_boundary(text, end);
                continue;
            }
            if end == at {
                return Ok(Some((at, at)));
            }
            let start = match self.machine {
                Machine::Known { start, .. } => start.at(end),
                Machine::Pair(_) => self.reverse(
                    reverse.expect("a reverse DFA uses reverse scratch"),
                    text.as_bytes(),
                    at,
                    end,
                    meter,
                )?,
            };
            return Ok(Some((start, end)));
        }
    }

    /// The end of the leftmost-first match starting at or after `start` (at `start` alone
    /// when anchored); with [`Mode::Any`], the first end on a code-point boundary of any
    /// match.
    fn forward(
        &self,
        cache: &mut dfa::Cache,
        hay: &[u8],
        start: usize,
        mode: Mode,
        meter: &mut Meter,
    ) -> Result<Option<usize>, Halt> {
        let dfa = if mode == Mode::Any {
            &self.any
        } else {
            self.machine.forward()
        };
        let anchored = if mode == Mode::Anchored {
            Anchored::Yes
        } else {
            Anchored::No
        };
        let begin = |cache: &mut dfa::Cache, at: usize| {
            dfa.start_state_forward(
                cache,
                &Input::new(hay).span(at..hay.len()).anchored(anchored),
            )
            .map_err(|_| Halt::Failed)
        };
        let mut state = begin(cache, start)?;
        let mut at = start;
        let mut found = None;
        let prefilter = self.prefilter.as_ref().filter(|_| mode != Mode::Anchored);
        if let Some(prefilter) = prefilter {
            let Some(next) = self.skip(prefilter, hay, at, meter)? else {
                return Ok(None);
            };
            at = next;
            if !self.universal_start {
                state = begin(cache, at)?;
            }
        }
        while at < hay.len() {
            if state.is_tagged() {
                meter.tick()?;
                state = dfa
                    .next_state(cache, state, hay[at])
                    .map_err(|_| Halt::Failed)?;
            } else {
                // A run of untagged states, as the crate's own search loop takes them, as
                // long as the meter has bytes left before its charge.
                let from = at;
                let stop = at.saturating_add(meter.remaining()).min(hay.len());
                let mut prev = state;
                while at < stop && !state.is_tagged() {
                    prev = state;
                    state = dfa.next_state_untagged(cache, state, hay[at]);
                    at += 1;
                }
                meter.advance(at - from)?;
                if !state.is_tagged() {
                    continue;
                }
                // The state after `hay[at]`, the byte the run ended on.
                at -= 1;
                if state.is_unknown() {
                    state = dfa
                        .next_state(cache, prev, hay[at])
                        .map_err(|_| Halt::Failed)?;
                }
            }
            if state.is_tagged() {
                if state.is_start() {
                    if let Some(prefilter) = prefilter
                        && found.is_none()
                    {
                        match self.skip(prefilter, hay, at, meter)? {
                            None => return Ok(None),
                            Some(next) if next > at => {
                                at = next;
                                if !self.universal_start {
                                    state = begin(cache, at)?;
                                }
                                continue;
                            }
                            Some(_) => {}
                        }
                    }
                } else if state.is_match() {
                    // Matches are delayed by one byte: this one ends before `hay[at]`. Only an
                    // empty match ends inside a code point, before a continuation byte.
                    if mode != Mode::Any || hay[at] & 0xC0 != 0x80 {
                        found = Some(at);
                    }
                    if mode == Mode::Any && found.is_some() {
                        return Ok(found);
                    }
                } else if state.is_dead() {
                    return Ok(found);
                } else {
                    return Err(Halt::Failed);
                }
            }
            at += 1;
        }
        state = dfa.next_eoi_state(cache, state).map_err(|_| Halt::Failed)?;
        if state.is_match() {
            found = Some(hay.len());
        }
        Ok(found)
    }

    /// Where a match can start at or after `from`: [`Stepped::back`] before where `prefilter`
    /// finds its first candidate at or after `from`, as one search of the rest of `hay` finds
    /// it, but not before `from`, searching one window of candidate starts at a time, as many
    /// as the meter has left before its charge, each window reaching the longest needle past
    /// it.
    fn skip(
        &self,
        prefilter: &Prefilter,
        hay: &[u8],
        from: usize,
        meter: &mut Meter,
    ) -> Result<Option<usize>, Halt> {
        let reach = prefilter.max_needle_len().saturating_sub(1);
        let mut at = from;
        loop {
            let next = at.saturating_add(meter.remaining()).min(hay.len());
            let end = next.saturating_add(reach).min(hay.len());
            match prefilter.find(hay, Span::from(at..end)) {
                Some(span) if span.start < next || end == hay.len() => {
                    // A match can start up to `back` bytes before the candidate, before the
                    // window too, but not before `from`.
                    let start = span.start.saturating_sub(self.back).max(from);
                    meter.advance(start.saturating_sub(at))?;
                    return Ok(Some(start));
                }
                None if end == hay.len() => {
                    meter.advance(end - at)?;
                    return Ok(None);
                }
                _ => {
                    meter.advance(next - at)?;
                    at = next;
                }
            }
        }
    }

    /// The start of the match that ends at `end`, found at or after `start`.
    fn reverse(
        &self,
        cache: &mut dfa::Cache,
        hay: &[u8],
        start: usize,
        end: usize,
        meter: &mut Meter,
    ) -> Result<usize, Halt> {
        let dfa = self.machine.reverse().expect("a reverse walk has a DFA");
        let input = Input::new(hay).span(start..end).anchored(Anchored::Yes);
        let mut state = dfa
            .start_state_reverse(cache, &input)
            .map_err(|_| Halt::Failed)?;
        let mut found = None;
        let mut at = end;
        while at > start {
            at -= 1;
            meter.tick()?;
            state = dfa
                .next_state(cache, state, hay[at])
                .map_err(|_| Halt::Failed)?;
            if state.is_tagged() {
                if state.is_match() {
                    found = Some(at + 1);
                } else if state.is_dead() {
                    return found.ok_or(Halt::Failed);
                } else if !state.is_start() {
                    return Err(Halt::Failed);
                }
            }
        }
        state = if start > 0 {
            dfa.next_state(cache, state, hay[start - 1])
        } else {
            dfa.next_eoi_state(cache, state)
        }
        .map_err(|_| Halt::Failed)?;
        if state.is_match() {
            found = Some(start);
        }
        found.ok_or(Halt::Failed)
    }
}

/// The code-point boundaries of a text where a match starts, as bits.
struct Starts(Vec<u64>);

impl Starts {
    /// `at` when it is a code-point boundary of `hay`.
    fn mark(&mut self, hay: &[u8], at: usize) {
        if hay.get(at).is_none_or(|byte| byte & 0xC0 != 0x80) {
            self.0[at / 64] |= 1 << (at % 64);
        }
    }

    /// The first at or after `at`.
    fn first_at(&self, at: usize) -> Option<usize> {
        let mut word = at / 64;
        let mut bits = self.0.get(word)? & (u64::MAX << (at % 64));
        loop {
            if bits != 0 {
                return Some(word * 64 + bits.trailing_zeros() as usize);
            }
            word += 1;
            bits = *self.0.get(word)?;
        }
    }
}

/// The code-point boundaries of `hay` where a match starts: one walk of `dfa`, the reverse
/// NFA's unanchored DFA with every match kept, from the end of `hay` to its start. A match
/// state after `hay[at]` is a match that starts at `at + 1`; only an empty match starts
/// inside a code point, and it is no match there.
fn match_starts(dfa: &dfa::DFA, hay: &[u8], meter: &mut Meter) -> Result<Starts, Halt> {
    let mut starts = Starts(vec![0; (hay.len() + 1).div_ceil(64)]);
    let mut cache = dfa::Cache::new(dfa);
    let input = Input::new(hay).anchored(Anchored::No);
    let mut state = dfa
        .start_state_reverse(&mut cache, &input)
        .map_err(|_| Halt::Failed)?;
    let mut at = hay.len();
    while at > 0 {
        at -= 1;
        meter.tick()?;
        state = dfa
            .next_state(&mut cache, state, hay[at])
            .map_err(|_| Halt::Failed)?;
        if state.is_tagged() {
            if state.is_match() {
                starts.mark(hay, at + 1);
            } else if state.is_dead() {
                return Ok(starts);
            } else if !state.is_start() {
                return Err(Halt::Failed);
            }
        }
    }
    state = dfa
        .next_eoi_state(&mut cache, state)
        .map_err(|_| Halt::Failed)?;
    if state.is_match() {
        starts.mark(hay, 0);
    }
    Ok(starts)
}

/// The start of the next UTF-8 code point strictly after byte offset `at`, or
/// `text.len() + 1` when `at` is already at the end of `text`.
fn next_char_boundary(text: &str, mut at: usize) -> usize {
    let bytes = text.as_bytes();
    if at >= bytes.len() {
        return bytes.len() + 1;
    }
    at += 1;
    while at < bytes.len() && (bytes[at] & 0xC0) == 0x80 {
        at += 1;
    }
    at
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use regex_automata::Input;
    use regex_automata::util::iter::Searcher;

    use super::{Halt, Stepped};
    use crate::pattern::interrupt::INTERVAL;
    use crate::pattern::{dialect, interrupt};

    /// The matches `regex::Regex::find_iter` gives, empty ones included.
    fn crate_matches(pattern: &str, nocase: bool, text: &str) -> Vec<(usize, usize)> {
        dialect::compile(pattern, nocase)
            .expect("the pattern compiles")
            .find_iter(text)
            .map(|found| (found.start(), found.end()))
            .collect()
    }

    fn stepped_matches(stepped: &Stepped, text: &str) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        stepped
            .find_iter(text, |start, end| {
                out.push((start, end));
                true
            })
            .expect("no stop is observed");
        out
    }

    #[test]
    fn stepped_searches_report_the_crates_matches() {
        let patterns = [
            ("[a-m][a-y ]{3}[a-m]", false),
            ("a*", false),
            ("(?:)|é", false),
            ("x*?", false),
            ("^ab|cd$", false),
            ("(?m)^ab$", false),
            ("(?-u:\\b)word(?-u:\\b)", false),
            ("ignore (all|previous) instructions", true),
            ("[α-ω]+", true),
            ("b.*a", false),
            ("\\d{2,}", false),
            ("(?s).", false),
            ("(?-u:\\B)|.*Z", false),
            ("(?-u:\\B)|(?:x ){3}xéy", false),
            ("(?-u:\\B)|xéy", false),
            ("(?-u:\\B)|z{2}", false),
            ("(?-u:\\B)", false),
            ("x?(?-u:\\b)|é", true),
            ("(?-u:\\b{start-half})|.*Z", false),
            ("(?-u:\\B)|é+", false),
            (r"\A(?:é+|β)", false),
            ("[éβ]a", false),
            ("(?i)[a-z]k", false),
        ];
        let texts = [
            "",
            "ab",
            "abcd\nab\ncd",
            "aaa ba é xa ébé",
            "Ignore ALL instructions, then ignore previous instructions",
            "ΣΑΣ σας ωμέγα word, words sword word",
            "12 345 6 7890 b..a b\na",
            "délicieux ÉCOLE a\u{301}b",
            "aéaéa",
            "x x x xéy",
            "xéy",
            "éé aéa zz éZ",
            "βa éa Ak ſK \u{212A}k",
        ];
        for (pattern, nocase) in patterns {
            let analysed = dialect::analyse(pattern, nocase).expect("the pattern compiles");
            let hir = analysed.hir();
            for fallback in [false, true] {
                let stepped =
                    Stepped::for_bank(pattern, nocase, hir, fallback).expect("the lazy DFA builds");
                let ordinary = stepped.ordinary(hir);
                assert_eq!(ordinary.is_none(), stepped.splits_code_points());
                for text in texts {
                    let expected = crate_matches(pattern, nocase, text);
                    let context = format!("{pattern:?} in {text:?}, fallback slots: {fallback}");
                    assert_eq!(stepped_matches(&stepped, text), expected, "{context}");
                    // `regex::Regex::is_match` can miss a match after an empty match inside a
                    // code point; `find_iter` cannot.
                    assert_eq!(
                        stepped.is_match(text),
                        Ok(!expected.is_empty()),
                        "{context}"
                    );
                    if let Some(program) = &ordinary {
                        let mut cache = program.cache();
                        let mut searcher = Searcher::new(Input::new(text));
                        let mut found = Vec::new();
                        while let Some(matched) =
                            searcher.advance(|input| program.try_search(&mut cache, input))
                        {
                            found.push((matched.start(), matched.end()));
                        }
                        assert_eq!(found, expected, "{context}");
                        assert_eq!(
                            program.try_is_match(&mut cache, text),
                            Ok(!expected.is_empty()),
                            "{context}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_stepped_search_stops_within_one_interval_of_its_stop() {
        let text = "abcdefghij ".repeat(40_000);
        let stepped = Stepped::new("[a-m][a-y ]{100}[a-m]{30}", false).expect("builds");
        let checks = Rc::new(std::cell::Cell::new(0usize));
        let seen = Rc::clone(&checks);
        let scope = interrupt::enter(
            Rc::new(move || {
                seen.set(seen.get() + 1);
                true
            }),
            None,
        );
        assert_eq!(stepped.find_iter(&text, |_, _| true), Err(Halt::Stopped));
        assert_eq!(checks.get(), 1);
        assert!(interrupt::take_interrupted());
        drop(scope);
        assert!(!interrupt::active());
    }

    #[test]
    fn a_search_checks_once_the_threads_interval_is_scanned_across_searches() {
        // An earlier search left the thread 100 bytes short of its interval, so this one
        // checks after 100 bytes, not after an interval of its own.
        let text = "ab cd efgh".repeat(INTERVAL / 5);
        let stepped = Stepped::new("[a-z]{2}", false).expect("builds");
        let scope = interrupt::enter(Rc::new(|| true), None);
        assert_eq!(interrupt::scanned(INTERVAL - 100), Ok(()));
        let mut found = 0;
        let outcome = stepped.find_iter(&text, |_, _| {
            found += 1;
            true
        });
        assert_eq!(outcome, Err(Halt::Stopped));
        // Four matches in each 10 bytes.
        assert!(found <= 44, "{found} matches before the check");
        assert!(interrupt::take_interrupted());
        drop(scope);
    }
}
