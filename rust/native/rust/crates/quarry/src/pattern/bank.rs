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

//! The pattern bank (PM-35 to PM-43, PM-45 to PM-47): every
//! search of a loaded policy, found in a text by one regex-set pass and one `aho-corasick`
//! pass per form of the text (as written, and lowercased for `nocase` literals), whose
//! result ([`Job`]) is shared by every test that reads the text.
//!
//! - The set pass answers presence for every regex the admission test lets in (Python's
//!   `_set_admits`): syntax that keeps many states alive stays out, and so does a regex past
//!   [`SET_PROGRAM_SIZE`] states. A pass whose lazy DFA cache is cleared more than
//!   [`OVERFLOW_CLEARS`] times gives up; that text's regexes are then searched alone, and
//!   the bank counts the move.
//! - The literal pass finds every literal and every literal a regex outside the set
//!   requires; a regex runs alone only on a text that holds its required literal (PM-41).
//! - A job computes, per search, what its readers ask for: presence, which stops at the
//!   first match, or the match sequence, which a bounded count stops early (PM-42, PM-43).
//! - Each pass runs on a text only when a test of it first needs that pass.
//! - Jobs of texts of [`CACHED_BYTES`] or more are kept in the process by text digest and
//!   bank fingerprint for 12 hours after their last use (Cache, tier 1); shorter texts are
//!   searched again (PM-47).
//!
//! Every pass and search charges the bytes it scans to the evaluation's stop check, and a
//! pass over a long text stops within [`interrupt::INTERVAL`] bytes of its stop (S-H-33). A
//! job's shared passes belong to their readers (S-H-33, S-H-24): one reader computes a pass
//! while the others wait, each until its own stop at most; a reader whose stop ends the pass
//! while others still wait hands its place in the text to them, and the next one goes on
//! from there, and a pass whose last reader stopped keeps nothing, so its next reader
//! computes it under its own limits (S-B-25). A public reader answers `false`, nothing or 0
//! when a stop ended its search, with the thread marked interrupted, so the evaluation takes
//! the stop in place of the answer.
//!
//! Every shortcut only skips a search whose result it proves (S-D-36).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use aho_corasick::AhoCorasick;
use aho_corasick::AhoCorasickKind;
use aho_corasick::MatchKind as LiteralKind;
use regex_automata::Input;
use regex_automata::MatchKind;
use regex_automata::PatternSet;
use regex_automata::hybrid::LazyStateID;
use regex_automata::hybrid::dfa::Cache;
use regex_automata::hybrid::dfa::DFA;
use sha2::Digest;
use sha2::Sha256;

use super::compiled::Compiled;
use super::compiled::Range;
use super::compiled::Search;
use super::compiled::union_interruptible;
use super::dialect;
use super::dialect::DialectError;
use super::dialect::Needle;
use super::fold::Lowered;
use super::interrupt;
use super::literal;
use super::shared as store;
use super::shared::Shared;
use super::shared::Store;
use super::stepped::Halt;
use crate::foundation::fault::Stopped;
use crate::foundation::ir::Ir;
use crate::foundation::ir::Op;
use crate::foundation::ir::PatternId;
use crate::foundation::once;
use crate::foundation::process::PerProcess;
use crate::services::cache;
use crate::services::cache::Lifetime;
use crate::services::cache::Tier1;
use crate::services::cache::Tier1Key;
use crate::services::cache::Tier1Value;

/// A regex of more NFA states than this stays out of a set (Python's `_SET_PROGRAM_SIZE`).
pub const SET_PROGRAM_SIZE: usize = 2000;
/// A set pass whose lazy DFA cache is cleared more times than this gives up, and the text's
/// regexes are searched alone (PM-36).
pub const OVERFLOW_CLEARS: usize = 3;
/// The set pass's lazy DFA cache: 64 MiB, the budget Python's sets run with (PM-37).
/// The production pack's 592 set members over a 1 MB text thrash a 16 or 32 MiB cache (each
/// pass gives up after its clears, 505 and 906 ms) and fit in 64 MiB (68 ms, no clear).
pub const SET_CACHE: usize = 64 << 20;
/// Texts at least this long have their jobs kept in tier 1 (PM-46, PM-47).
pub const CACHED_BYTES: usize = 4096;

/// A `valid` check (S-D-12): its name, which keys the search's results, and its function.
type Valid = Option<(String, fn(&str) -> bool)>;

/// What a search is in the bank: its literal-pass needle, its set member and its `valid`
/// check. A search is one pattern under one `valid` check, so two strings that share a
/// pattern but not their check keep their results apart (S-D-12); they share the set member
/// and the needle, which report the unfiltered pattern.
#[derive(Clone, Debug, Default)]
struct Entry {
    /// The literal-pass needle that answers it (a literal) or that it requires (a regex).
    needle: Option<(bool, usize)>,
    /// Its member index in the set.
    member: Option<usize>,
    /// The `valid` check that keeps only the matches it accepts.
    valid: Option<fn(&str) -> bool>,
}

/// The bank of one loaded policy.
#[derive(Debug)]
pub struct Bank {
    searches: Vec<Search>,
    entries: Vec<Entry>,
    /// Per declared string, by its id: its searches.
    strings: Vec<Vec<usize>>,
    /// The `~` regexes, by pattern and case setting.
    tilde: HashMap<(String, bool), usize>,
    /// The literal needles of `contains` tests, by needle.
    contains: HashMap<String, usize>,
    /// The needles of `user_said` and `assistant_said`, by needle and case sensitivity: the
    /// literal pass's form and id.
    said: HashMap<(String, bool), (bool, usize)>,
    set: Option<SetPass>,
    exact: Option<Shared<AhoCorasick>>,
    exact_len: usize,
    folded: Option<Shared<AhoCorasick>>,
    folded_len: usize,
    fingerprint: [u8; 32],
    overflows: AtomicU64,
    /// Whether the set failed to build, so every regex is searched alone.
    set_failed: bool,
}

struct SetPass {
    dfa: Shared<DFA>,
    /// Pooled set caches, per process generation: a forked child never takes the parent's
    /// lock (S-H-35).
    caches: PerProcess<Mutex<Vec<Cache>>>,
}

impl std::fmt::Debug for SetPass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SetPass")
            .field("members", &self.dfa.pattern_len())
            .finish_non_exhaustive()
    }
}

/// An error building a bank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BankError {
    /// A declared string, with each of its patterns the dialect rejects.
    String(PatternId, Vec<DialectError>),
    /// A `~` regex.
    Tilde(DialectError),
}

impl std::fmt::Display for BankError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BankError::String(_, errors) => {
                let messages: Vec<&str> =
                    errors.iter().map(|error| error.message.as_str()).collect();
                f.write_str(&messages.join("; "))
            }
            BankError::Tilde(error) => f.write_str(&error.message),
        }
    }
}

impl std::error::Error for BankError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tilde(error) => Some(error),
            Self::String(_, errors) if errors.len() == 1 => Some(&errors[0]),
            Self::String(_, _) => None,
        }
    }
}

impl Bank {
    /// The bank of every declared string, `~` regex and literal `contains` needle of `ir`.
    ///
    /// # Errors
    ///
    /// A declared string or `~` regex that fails to compile.
    pub fn new(ir: &Ir) -> Result<Bank, BankError> {
        Bank::with_set_cache(ir, SET_CACHE)
    }

    /// [`Bank::new`] with a set cache of `capacity` bytes, which tests make small to make a
    /// set pass give up.
    ///
    /// # Errors
    ///
    /// As [`Bank::new`].
    #[doc(hidden)]
    pub fn with_set_cache(ir: &Ir, capacity: usize) -> Result<Bank, BankError> {
        let mut builder = Builder::default();
        for (id, pattern) in ir.patterns() {
            let compiled = Compiled::new(pattern).map_err(|error| BankError::String(id, error))?;
            let valid: Valid = pattern.valid.clone().zip(compiled.valid);
            let searches = compiled
                .searches
                .into_iter()
                .map(|search| builder.add(search, valid.clone()))
                .collect();
            builder.strings.push(searches);
        }
        for (_, node) in ir.nodes() {
            match &node.op {
                Op::Regex { pattern, nocase } => {
                    let key = (pattern.clone(), *nocase);
                    if !builder.tilde.contains_key(&key) {
                        let search =
                            super::compiled::tilde(pattern, *nocase).map_err(BankError::Tilde)?;
                        let index = builder.add(search, None);
                        builder.tilde.insert(key, index);
                    }
                }
                Op::Contains => {
                    if let Op::Text(needle) = &ir.node(node.children[1]).op
                        && !needle.is_empty()
                    {
                        let id = builder.needle(Needle {
                            text: needle.clone(),
                            folded: false,
                        });
                        builder.contains.insert(needle.clone(), id.1);
                    }
                }
                Op::Call("function:user_said" | "function:assistant_said") => {
                    if let (Op::Text(needle), Op::Bool(case_sensitive)) =
                        (&ir.node(node.children[0]).op, &ir.node(node.children[1]).op)
                        && !needle.is_empty()
                    {
                        let form = if *case_sensitive {
                            Needle {
                                text: needle.clone(),
                                folded: false,
                            }
                        } else {
                            Needle {
                                text: needle.to_lowercase(),
                                folded: true,
                            }
                        };
                        let id = builder.needle(form);
                        builder.said.insert((needle.clone(), *case_sensitive), id);
                    }
                }
                _ => {}
            }
        }
        Ok(builder.finish(capacity))
    }

    /// Whether the set failed to build, so every regex is searched alone.
    #[must_use]
    pub fn set_failed(&self) -> bool {
        self.set_failed
    }

    /// How many set passes gave up and searched their regexes alone.
    #[must_use]
    pub fn overflows(&self) -> u64 {
        self.overflows.load(Ordering::Relaxed)
    }

    /// The number of regexes in the set.
    #[must_use]
    pub fn set_members(&self) -> usize {
        self.set.as_ref().map_or(0, |set| set.dfa.pattern_len())
    }

    /// The job of `text`: from the default tier 1 when a job of the same text and bank is
    /// kept, else run now, and kept in tier 1 for later scans when `keep` (S-H-18: pattern
    /// results are scan-only for a scan that does not keep its results).
    #[must_use]
    pub fn job(&self, text: &str, keep: bool) -> Arc<Job> {
        self.job_in(&cache::tier1(), text, keep)
    }

    /// The job of `text` backed by `tier1`: scan-local execution state that reads and publishes
    /// immutable pass results in `tier1` with their exact final byte weight when `keep` and
    /// `text.len() >= CACHED_BYTES` (S-H-18).
    #[must_use]
    pub fn job_in(&self, tier1: &Arc<Tier1>, text: &str, keep: bool) -> Arc<Job> {
        let kept = if text.len() >= CACHED_BYTES {
            let key = (self.fingerprint, digest(text));
            Some(KeptTarget {
                key,
                tier1: Arc::clone(tier1),
                publish: keep,
            })
        } else {
            None
        };
        Arc::new(self.run(kept))
    }

    fn run(&self, kept: Option<KeptTarget>) -> Job {
        Job {
            exact: Pass::default(),
            folded: Pass::default(),
            set: Pass::default(),
            lowered: once::Cell::default(),
            sequences: SearchMemo::new(self.searches.len()),
            present: SearchMemo::new(self.searches.len()),
            kept,
        }
    }

    /// The literal pass over the text as written.
    fn exact<'j>(&self, job: &'j Job, text: &str) -> Result<&'j [bool], Stopped> {
        shared(&job.exact, |progress| {
            if let Some(PatternResult::Flags(found)) = job.read_pass(PatternPass::Exact) {
                return Ok(found);
            }
            let found = literal_pass(self.exact.as_deref(), self.exact_len, text, progress)?;
            let found: Arc<[bool]> = found.into();
            job.store_pass(PatternPass::Exact, PatternResult::Flags(Arc::clone(&found)));
            Ok(found)
        })
        .map(Arc::as_ref)
    }

    /// The literal pass over the lowercased text.
    fn folded<'j>(&self, job: &'j Job, text: &str) -> Result<&'j [bool], Stopped> {
        shared(&job.folded, |progress| {
            if let Some(PatternResult::Flags(found)) = job.read_pass(PatternPass::Folded) {
                return Ok(found);
            }
            let lowered = match &self.folded {
                Some(_) => match lowered(job, text) {
                    Ok(lowered) => lowered.text.as_str(),
                    Err(stopped) => {
                        return Err((
                            stopped,
                            progress.unwrap_or_else(|| Needles {
                                at: 0,
                                found: vec![false; self.folded_len],
                                left: self.folded_len,
                            }),
                        ));
                    }
                },
                None => "",
            };
            let found = literal_pass(self.folded.as_deref(), self.folded_len, lowered, progress)?;
            let found: Arc<[bool]> = found.into();
            job.store_pass(
                PatternPass::Folded,
                PatternResult::Flags(Arc::clone(&found)),
            );
            Ok(found)
        })
        .map(Arc::as_ref)
    }

    /// The set pass: each member's presence, or `None` when the pass gave up.
    fn set<'j>(&self, job: &'j Job, text: &str) -> Result<Option<&'j [bool]>, Stopped> {
        let Some(set) = self.set.as_ref() else {
            return Ok(None);
        };
        let report = shared(&job.set, |progress: Option<Box<SetWalk>>| {
            if let Some(PatternResult::Set(found)) = job.read_pass(PatternPass::Set) {
                return Ok(found);
            }
            let pool = set.caches.get(|| Mutex::new(Vec::new()));
            // A pass another reader stopped goes on from where it stopped, with its cache.
            let mut walk = progress.unwrap_or_else(|| {
                let mut cache = pool
                    .lock()
                    .expect("the cache pool is never poisoned")
                    .pop()
                    .unwrap_or_else(|| set.dfa.create_cache());
                // The overflow check counts the clears of one pass (PM-36), and a cache keeps
                // its count across searches until it is reset.
                if cache.clear_count() > 0 {
                    cache.reset(&set.dfa);
                }
                Box::new(SetWalk {
                    cache,
                    state: None,
                    at: 0,
                    found: PatternSet::new(set.dfa.pattern_len()),
                })
            });
            let outcome = which(&set.dfa, &mut walk, text.as_bytes());
            if outcome == Err(Halt::Stopped) {
                return Err((Stopped, walk));
            }
            let SetWalk { cache, found, .. } = *walk;
            pool.lock()
                .expect("the cache pool is never poisoned")
                .push(cache);
            let result = if outcome.is_err() {
                self.overflows.fetch_add(1, Ordering::Relaxed);
                None
            } else {
                let flags: Vec<bool> = (0..set.dfa.pattern_len())
                    .map(|member| found.contains(regex_automata::PatternID::new_unchecked(member)))
                    .collect();
                Some(Arc::<[bool]>::from(flags))
            };
            job.store_pass(PatternPass::Set, PatternResult::Set(result.clone()));
            Ok(result)
        })?;
        Ok(report.as_deref())
    }

    /// Whether `string` matches in `text`, whose job is `job` (S-D-23).
    #[must_use]
    pub fn holds(&self, job: &Job, string: PatternId, text: &str) -> bool {
        let held = || -> Result<bool, Stopped> {
            for search in &self.strings[string.index()] {
                if self.present(job, *search, text)? {
                    return Ok(true);
                }
            }
            Ok(false)
        };
        held().unwrap_or_default()
    }

    /// The match sequence of `string` in `text` as byte ranges (S-D-13), at most `cap`
    /// matches of each pattern.
    #[must_use]
    pub fn sequence(
        &self,
        job: &Job,
        string: PatternId,
        text: &str,
        cap: Option<usize>,
    ) -> Vec<Range> {
        let sequence = || -> Result<Vec<Range>, Stopped> {
            let mut ranges = Vec::new();
            for search in &self.strings[string.index()] {
                append_ranges(&mut ranges, &self.matches(job, *search, text, cap)?)?;
            }
            union_interruptible(ranges)
        };
        sequence().unwrap_or_default()
    }

    /// The length of the S-D-13 union of the match sequences of `strings` in `text`, stopped
    /// at `cap` (S-D-24, PM-42): once the ranges found reach it, no later pattern is searched.
    #[must_use]
    pub fn count(&self, job: &Job, strings: &[PatternId], text: &str, cap: Option<usize>) -> usize {
        #[cfg(feature = "fakes")]
        crate::services::work::record(crate::services::work::Work::SearchedText, 1);
        let count = || -> Result<usize, Stopped> {
            let mut ranges = Vec::new();
            for string in strings {
                for search in &self.strings[string.index()] {
                    append_ranges(&mut ranges, &self.matches(job, *search, text, cap)?)?;
                    if let Some(cap) = cap
                        && ranges.len() >= cap
                    {
                        ranges = union_interruptible(ranges)?;
                        if ranges.len() >= cap {
                            return Ok(cap);
                        }
                    }
                }
            }
            let count = union_interruptible(ranges)?.len();
            Ok(cap.map_or(count, |cap| count.min(cap)))
        };
        count().unwrap_or_default()
    }

    /// Whether the `~` regex `pattern` matches anywhere in `text`, an empty match included
    /// (S-D-28).
    ///
    /// # Errors
    ///
    /// [`Halt`] when the search ends before it knows.
    pub fn tilde(&self, job: &Job, pattern: &str, nocase: bool, text: &str) -> Result<bool, Halt> {
        let search = self.tilde[&(pattern.to_owned(), nocase)];
        if let Some(found) = self.set_report(job, search, text)? {
            return Ok(found);
        }
        let Search::Regex(regex) = &self.searches[search] else {
            unreachable!("a `~` search is a regex")
        };
        if regex.shape.matches_empty {
            // `~` counts empties. The presence cached for `in` counts non-empty matches.
            return self.searches[search].is_match(text);
        }
        if self.ruled_out(job, search, text)? {
            return Ok(false);
        }
        if let Some(found) = job.present.get(search) {
            return Ok(*found);
        }
        if let Some(PatternResult::Present(found)) = job.read_pass(PatternPass::Present(search)) {
            job.present.store(search, found);
            return Ok(found);
        }
        let found = self.searches[search].is_match(text)?;
        job.present.store(search, found);
        job.store_pass(PatternPass::Present(search), PatternResult::Present(found));
        Ok(found)
    }

    /// Where the `~` regex `pattern` matches in `text`, for an explanation's spans (S-G-37).
    #[must_use]
    pub fn tilde_ranges(&self, job: &Job, pattern: &str, nocase: bool, text: &str) -> Vec<Range> {
        let search = self.tilde[&(pattern.to_owned(), nocase)];
        self.matches(job, search, text, None)
            .map_or_default(|found| found.to_vec())
    }

    /// The literal pass's id of `needle`, a literal `contains` needle of the policy (PM-13).
    #[must_use]
    pub fn literal(&self, needle: &str) -> Option<usize> {
        self.contains.get(needle).copied()
    }

    /// The literal pass's needle of a `user_said` or `assistant_said` needle (PM-13).
    #[must_use]
    pub fn said(&self, needle: &str, case_sensitive: bool) -> Option<(bool, usize)> {
        self.said.get(&(needle.to_owned(), case_sensitive)).copied()
    }

    /// Whether the needle of [`Bank::said`] occurs in `text`, or in its lowercase form for a
    /// case-insensitive one.
    #[must_use]
    pub fn said_in(&self, job: &Job, (folded, id): (bool, usize), text: &str) -> bool {
        let found = if folded {
            self.folded(job, text)
        } else {
            self.exact(job, text)
        };
        found.is_ok_and(|found| found[id])
    }

    /// Whether the literal of `id` ([`Bank::literal`]) occurs in `text` (S-D-30).
    #[must_use]
    pub fn contains(&self, job: &Job, id: usize, text: &str) -> bool {
        self.exact(job, text).is_ok_and(|found| found[id])
    }

    fn set_report(&self, job: &Job, search: usize, text: &str) -> Result<Option<bool>, Stopped> {
        let Some(member) = self.entries[search].member else {
            return Ok(None);
        };
        Ok(self.set(job, text)?.map(|set| set[member]))
    }

    /// Whether the literal pass rules `search` out: a literal it does not find, or a regex
    /// whose required literal it does not find.
    fn ruled_out(&self, job: &Job, search: usize, text: &str) -> Result<bool, Stopped> {
        Ok(match self.entries[search].needle {
            Some((false, id)) => !self.exact(job, text)?[id],
            Some((true, id)) => !self.folded(job, text)?[id],
            None => false,
        })
    }

    fn present(&self, job: &Job, search: usize, text: &str) -> Result<bool, Stopped> {
        if let Some(found) = job.sequences.get(search) {
            return Ok(!found.is_empty());
        }
        if let Some(found) = job.present.get(search) {
            return Ok(*found);
        }
        if let Some(PatternResult::Sequence(found)) = job.read_pass(PatternPass::Sequence(search)) {
            let empty = found.is_empty();
            job.sequences.store(search, found);
            return Ok(!empty);
        }
        if let Some(PatternResult::Present(found)) = job.read_pass(PatternPass::Present(search)) {
            job.present.store(search, found);
            return Ok(found);
        }
        let valid = self.entries[search].valid;
        let found = match &self.searches[search] {
            Search::Literal(needle) | Search::Folded(needle) if valid.is_none() => {
                return Ok(!needle.is_empty() && !self.ruled_out(job, search, text)?);
            }
            Search::Regex(regex) if valid.is_none() && !regex.shape.matches_empty => {
                if let Some(found) = self.set_report(job, search, text)? {
                    return Ok(found);
                }
                let found = if self.ruled_out(job, search, text)? {
                    false
                } else {
                    match self.searches[search].is_match(text) {
                        Ok(found) => found,
                        Err(Halt::Stopped) => return Err(Stopped),
                        Err(Halt::Failed) => !self.matches(job, search, text, Some(1))?.is_empty(),
                    }
                };
                if !found {
                    job.store_sequence(search, &Arc::from([]));
                }
                found
            }
            _ => !self.matches(job, search, text, Some(1))?.is_empty(),
        };
        job.present.store(search, found);
        job.store_pass(PatternPass::Present(search), PatternResult::Present(found));
        Ok(found)
    }

    fn matches(
        &self,
        job: &Job,
        search: usize,
        text: &str,
        cap: Option<usize>,
    ) -> Result<Arc<[Range]>, Stopped> {
        if let Some(found) = job.sequences.get(search) {
            return Ok(match cap {
                Some(cap) if cap < found.len() => found[..cap].into(),
                _ => Arc::clone(found),
            });
        }
        if let Some(PatternResult::Sequence(found)) = job.read_pass(PatternPass::Sequence(search)) {
            job.sequences.store(search, Arc::clone(&found));
            return Ok(match cap {
                Some(cap) if cap < found.len() => found[..cap].into(),
                _ => found,
            });
        }
        if self.ruled_out(job, search, text)? || self.set_report(job, search, text)? == Some(false)
        {
            let none: Arc<[Range]> = Arc::from(Vec::new());
            job.store_sequence(search, &none);
            return Ok(none);
        }
        let valid = self.entries[search].valid;
        let pre_lowered = if matches!(self.searches[search], Search::Folded(_)) {
            Some(Arc::clone(lowered(job, text)?))
        } else {
            None
        };
        let found = self.searches[search].matches(
            text,
            || pre_lowered.expect("folded search precomputed lowered text"),
            cap,
            valid,
        )?;
        let complete = cap.is_none_or(|cap| found.len() < cap);
        let found: Arc<[Range]> = found.into();
        if complete {
            job.store_sequence(search, &found);
        }
        Ok(found)
    }
}

fn append_ranges(out: &mut Vec<Range>, ranges: &[Range]) -> Result<(), Stopped> {
    const RANGES: usize = interrupt::INTERVAL / std::mem::size_of::<Range>();
    interrupt::check()?;
    out.reserve(ranges.len());
    for chunk in ranges.chunks(RANGES) {
        interrupt::scanned(std::mem::size_of_val(chunk))?;
        out.extend_from_slice(chunk);
    }
    Ok(())
}

/// A job's pass that several readers share (S-H-33, S-H-24): the value, and the place in
/// the text where a stop ended its computation while other readers waited for it.
struct Pass<V, P> {
    cell: once::Cell<V>,
    handover: Mutex<Handover<P>>,
}

/// The readers of a pass and the place in the text its last computation stopped at.
struct Handover<P> {
    readers: usize,
    progress: Option<P>,
}

impl<V, P> Default for Pass<V, P> {
    fn default() -> Pass<V, P> {
        Pass {
            cell: once::Cell::default(),
            handover: Mutex::new(Handover {
                readers: 0,
                progress: None,
            }),
        }
    }
}

impl<V: std::fmt::Debug, P> std::fmt::Debug for Pass<V, P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Pass").field(&self.cell).finish()
    }
}

impl<V, P> Pass<V, P> {
    fn handover(&self) -> std::sync::MutexGuard<'_, Handover<P>> {
        self.handover
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// One reader of a pass while it reads: the last to leave drops a place in the text that no
/// reader took up.
struct Reader<'p, V, P>(&'p Pass<V, P>);

impl<V, P> Drop for Reader<'_, V, P> {
    fn drop(&mut self) {
        let orphan = {
            let mut handover = self.0.handover();
            handover.readers -= 1;
            if handover.readers == 0 {
                handover.progress.take()
            } else {
                None
            }
        };
        drop(orphan);
    }
}

/// A part of a job, which belongs to its readers (S-H-33, S-H-24): one computes it with
/// `init`, given the place in the text where another reader's stop ended it, if any, while
/// the others wait, each until its own stop at most. A computation a stop ended returns its
/// place, which waits for the next reader while other readers remain; the part stays empty
/// (S-B-25), and the thread is marked interrupted.
fn shared<V, P>(
    pass: &Pass<V, P>,
    init: impl FnOnce(Option<P>) -> Result<V, (Stopped, P)>,
) -> Result<&V, Stopped> {
    if let Some(value) = pass.cell.get() {
        return Ok(value);
    }
    pass.handover().readers += 1;
    let _reader = Reader(pass);
    interrupt::wait_for(&pass.cell, || {
        let progress = pass.handover().progress.take();
        init(progress).map_err(|(stopped, progress)| {
            let mut handover = pass.handover();
            // The reader computing the pass is one of its readers.
            if handover.readers > 1 {
                handover.progress = Some(progress);
            }
            stopped
        })
    })
}

/// A literal pass's place in the text: where its next window starts, the needles found
/// before it, and how many are still to find.
struct Needles {
    at: usize,
    found: Vec<bool>,
    left: usize,
}

/// The literal pass of `automaton` (of `len` needles) over `text`, from `progress` on.
fn literal_pass(
    automaton: Option<&AhoCorasick>,
    len: usize,
    text: &str,
    progress: Option<Needles>,
) -> Result<Vec<bool>, (Stopped, Needles)> {
    let mut walk = progress.unwrap_or_else(|| Needles {
        at: 0,
        found: vec![false; len],
        left: len,
    });
    if let Some(automaton) = automaton
        && let Err(stopped) = literal::needles(
            automaton,
            text.as_bytes(),
            &mut walk.at,
            &mut walk.found,
            &mut walk.left,
        )
    {
        return Err((stopped, walk));
    }
    Ok(walk.found)
}

/// A set pass's place in the text: its cache, the lazy DFA's state after the first `at`
/// bytes (none before the walk starts), and the members found in them.
struct SetWalk {
    cache: Cache,
    state: Option<LazyStateID>,
    at: usize,
    found: PatternSet,
}

/// The set pass over `hay` (PM-36), from `walk`'s place on: marks in its `found` each member
/// that matches, walking the lazy DFA as `try_which_overlapping_matches` does, which drops
/// the matches that end inside a code point when a member can match the empty text, and
/// charging the bytes it walks to the stop check (S-H-33), as many at a time as the thread's
/// allowance. A pass that ends on the charge that finds the stop is complete: the thread is
/// marked and its reader takes the stop, but the result stands.
fn which(dfa: &DFA, walk: &mut SetWalk, hay: &[u8]) -> Result<(), Halt> {
    let utf8_empty = dfa.get_nfa().has_empty() && dfa.get_nfa().is_utf8();
    // Only an empty match can end inside a code point, before a continuation byte.
    let splits = |at: usize| utf8_empty && hay.get(at).is_some_and(|byte| byte & 0xC0 == 0x80);
    let record = |cache: &Cache, state: LazyStateID, found: &mut PatternSet| {
        for index in 0..dfa.match_len(cache, state) {
            let _ = found.try_insert(dfa.match_pattern(cache, state, index));
        }
    };
    let SetWalk {
        cache,
        state: held,
        at,
        found,
    } = walk;
    let mut state = match held.take() {
        Some(state) => state,
        None => dfa
            .start_state_forward(cache, &Input::new(hay))
            .map_err(|_| Halt::Failed)?,
    };
    cache.search_start(*at);
    while *at < hay.len() {
        let end = at.saturating_add(interrupt::allowance()).min(hay.len());
        for (offset, byte) in hay[*at..end].iter().enumerate() {
            state = dfa
                .next_state(cache, state, *byte)
                .map_err(|_| Halt::Failed)?;
            if !state.is_tagged() {
                continue;
            }
            // Matches are delayed by one byte; a start state reports nothing without a
            // prefilter, which the set has none of.
            let ended = if state.is_match() {
                if !splits(*at + offset) {
                    record(cache, state, found);
                }
                found.is_full()
            } else if state.is_dead() {
                true
            } else if state.is_quit() {
                return Err(Halt::Failed);
            } else {
                false
            };
            if ended {
                cache.search_finish(*at + offset);
                let _ = interrupt::scanned(offset + 1);
                return Ok(());
            }
        }
        let charged = interrupt::scanned(end - *at);
        *at = end;
        if charged.is_err() {
            cache.search_finish(end);
            *held = Some(state);
            return Err(Halt::Stopped);
        }
        cache.search_update(end);
    }
    state = dfa.next_eoi_state(cache, state).map_err(|_| Halt::Failed)?;
    if state.is_match() {
        record(cache, state, found);
    }
    cache.search_finish(hay.len());
    Ok(())
}

/// The lowercase form of `text`, once per scan job (interruptible across sibling readers and
/// published immutably to Tier 1 with its exact final byte weight).
fn lowered<'j>(job: &'j Job, text: &str) -> Result<&'j Arc<Lowered>, Stopped> {
    if let Some(found) = job.lowered.get() {
        return Ok(found);
    }
    interrupt::wait_for(&job.lowered, || {
        if let Some(PatternResult::Lowered(found)) = job.read_pass(PatternPass::Lowered) {
            return Ok(found);
        }
        interrupt::check()?;
        let lowered = Arc::new(Lowered::new(text));
        job.store_pass(
            PatternPass::Lowered,
            PatternResult::Lowered(Arc::clone(&lowered)),
        );
        Ok(lowered)
    })
}

/// Identifies one immutable pattern-bank pass result in Tier 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PatternPass {
    /// Case-sensitive literal pass over the text as written.
    Exact,
    /// Case-folded literal pass over the lowercased text.
    Folded,
    /// Regex-set lazy DFA presence pass.
    Set,
    /// Lowercased text and reverse offset mapping.
    Lowered,
    /// Complete match-range sequence for search index.
    Sequence(usize),
    /// Presence boolean for search index.
    Present(usize),
}

/// One immutable, final-sized pattern-bank pass result stored in Tier 1.
#[derive(Clone, Debug)]
pub enum PatternResult {
    /// Presence bitmap produced by an exact or folded literal pass.
    Flags(Arc<[bool]>),
    /// Presence bitmap produced by the regex-set pass, or `None` when the DFA overflowed.
    Set(Option<Arc<[bool]>>),
    /// Lowercased form of the text with irregular-offset mapping.
    Lowered(Arc<Lowered>),
    /// Complete ordered match ranges for one search.
    Sequence(Arc<[Range]>),
    /// Boolean presence answer for one search.
    Present(bool),
}

impl PatternResult {
    pub(crate) fn retained_bytes(&self) -> u64 {
        use crate::foundation::arc_bytes;
        match self {
            Self::Flags(flags) | Self::Set(Some(flags)) => arc_bytes(flags.as_ref()),
            Self::Sequence(ranges) => arc_bytes(ranges.as_ref()),
            Self::Lowered(lowered) => arc_bytes(lowered.as_ref()) + lowered.bytes() as u64,
            Self::Present(_) | Self::Set(None) => 0,
        }
    }
}

struct KeptTarget {
    key: KeptKey,
    tier1: Arc<Tier1>,
    publish: bool,
}

impl std::fmt::Debug for KeptTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeptTarget")
            .field("publish", &self.publish)
            .finish_non_exhaustive()
    }
}

/// One text's scan-local bank state, each pass computed when a test first needs it and
/// published immutably to Tier 1 with its final byte weight once complete.
#[derive(Debug)]
pub struct Job {
    exact: Pass<Arc<[bool]>, Needles>,
    folded: Pass<Arc<[bool]>, Needles>,
    set: Pass<Option<Arc<[bool]>>, Box<SetWalk>>,
    lowered: once::Cell<Arc<Lowered>>,
    sequences: SearchMemo<Arc<[Range]>>,
    /// Each search's presence, once a reader asked for it alone.
    present: SearchMemo<bool>,
    /// Tier 1 lookup and publication target for texts of `CACHED_BYTES` or more.
    kept: Option<KeptTarget>,
}

impl Job {
    fn store_sequence(&self, search: usize, ranges: &Arc<[Range]>) {
        self.sequences.store(search, Arc::clone(ranges));
        self.store_pass(
            PatternPass::Sequence(search),
            PatternResult::Sequence(Arc::clone(ranges)),
        );
    }

    fn read_pass(&self, pass: PatternPass) -> Option<PatternResult> {
        let target = self.kept.as_ref()?;
        let full = Tier1Key::Pattern(target.key.0, target.key.1, pass);
        let (Tier1Value::Pattern(result), _) = target.tier1.read_value(&full)? else {
            return None;
        };
        Some(result)
    }

    fn store_pass(&self, pass: PatternPass, result: PatternResult) {
        let Some(target) = self.kept.as_ref() else {
            return;
        };
        if !target.publish {
            return;
        }
        let full = Tier1Key::Pattern(target.key.0, target.key.1, pass);
        target
            .tier1
            .insert_value(full, Tier1Value::Pattern(result), 0, Lifetime::Kept);
    }
}

/// Results of individual searches. A job allocates cells only on pages where a reader
/// saves a result.
#[derive(Debug)]
struct SearchMemo<T> {
    len: usize,
    pages: OnceLock<SearchPage<SearchPage<T>>>,
}

type SearchPage<T> = Box<[OnceLock<T>]>;

impl<T> SearchMemo<T> {
    const PAGE_SIZE: usize = 32;

    fn new(len: usize) -> Self {
        Self {
            len,
            pages: OnceLock::new(),
        }
    }

    fn get(&self, search: usize) -> Option<&T> {
        let page = self.pages.get()?[search / Self::PAGE_SIZE].get()?;
        page[search % Self::PAGE_SIZE].get()
    }

    fn store(&self, search: usize, value: T) {
        let pages = self.pages.get_or_init(|| {
            (0..self.len.div_ceil(Self::PAGE_SIZE))
                .map(|_| OnceLock::new())
                .collect()
        });
        let page_index = search / Self::PAGE_SIZE;
        let page = pages[page_index].get_or_init(|| {
            let remaining = self.len - page_index * Self::PAGE_SIZE;
            (0..remaining.min(Self::PAGE_SIZE))
                .map(|_| OnceLock::new())
                .collect()
        });
        let _ = page[search % Self::PAGE_SIZE].set(value);
    }
}

/// A search's identity in the bank: its kind, text and case setting, and its `valid` check's
/// name.
type SearchKey = (u8, String, bool, Option<String>);

#[derive(Default)]
struct Builder {
    searches: Vec<Search>,
    entries: Vec<Entry>,
    index: HashMap<SearchKey, usize>,
    strings: Vec<Vec<usize>>,
    tilde: HashMap<(String, bool), usize>,
    contains: HashMap<String, usize>,
    said: HashMap<(String, bool), (bool, usize)>,
    needles: [Vec<String>; 2],
    needle_index: HashMap<Needle, usize>,
}

impl Builder {
    fn needle(&mut self, needle: Needle) -> (bool, usize) {
        let folded = needle.folded;
        if let Some(id) = self.needle_index.get(&needle) {
            return (folded, *id);
        }
        let list = &mut self.needles[usize::from(folded)];
        let id = list.len();
        list.push(needle.text.clone());
        self.needle_index.insert(needle, id);
        (folded, id)
    }

    fn add(&mut self, search: Search, valid: Valid) -> usize {
        let (kind, text, nocase) = search.identity();
        let key = (
            kind,
            text.to_owned(),
            nocase,
            valid.as_ref().map(|(name, _)| name.clone()),
        );
        if let Some(index) = self.index.get(&key) {
            return *index;
        }
        let needle = match &search {
            Search::Literal(text) if !text.is_empty() => Some(Needle {
                text: text.clone(),
                folded: false,
            }),
            Search::Folded(text) if !text.is_empty() => Some(Needle {
                text: text.clone(),
                folded: true,
            }),
            Search::Regex(regex) => regex.shape.required.clone(),
            Search::Word(word) => word.required.clone(),
            _ => None,
        };
        let needle = needle.map(|needle| self.needle(needle));
        let index = self.searches.len();
        self.searches.push(search);
        self.entries.push(Entry {
            needle,
            member: None,
            valid: valid.map(|(_, check)| check),
        });
        self.index.insert(key, index);
        index
    }

    fn finish(mut self, capacity: usize) -> Bank {
        // The shared automata number sorted, distinct patterns. Point each of this bank's
        // searches and literal readers to the corresponding pattern ID.
        let mut members = Vec::new();
        let mut member_searches = Vec::new();
        for (index, search) in self.searches.iter().enumerate() {
            let (text, nocase, admitted) = match search {
                Search::Regex(regex) => (&regex.text, regex.nocase, regex.set_member),
                Search::Word(word) => (&word.text, word.nocase, word.set_member),
                _ => continue,
            };
            if !admitted {
                // Outside the set, it runs only where its required literal is found.
                continue;
            }
            members.push(if nocase {
                // Each member is parsed separately. A leading flag also works for a
                // pattern that ends with an extended-mode comment.
                format!("(?i){text}")
            } else {
                text.clone()
            });
            member_searches.push(index);
        }
        let (members, set_ids) = canonicalize(members);
        let built = shared_set(&members, capacity);
        let set_failed = built.is_err();
        let set = built.ok().flatten().map(|dfa| {
            for (search, id) in member_searches.into_iter().zip(set_ids) {
                self.entries[search].member = Some(id);
            }
            SetPass {
                dfa,
                caches: PerProcess::new(),
            }
        });
        let literal_ids = self.needles.each_mut().map(|needles| {
            let (sorted, ids) = canonicalize(std::mem::take(needles));
            *needles = sorted;
            ids
        });
        let remap = |folded: bool, id: &mut usize| *id = literal_ids[usize::from(folded)][*id];
        for entry in &mut self.entries {
            if let Some((folded, id)) = &mut entry.needle {
                remap(*folded, id);
            }
        }
        for id in self.contains.values_mut() {
            remap(false, id);
        }
        for (folded, id) in self.said.values_mut() {
            remap(*folded, id);
        }
        let literal_set = |needles: &[String]| (!needles.is_empty()).then(|| literals(needles));
        let fingerprint = self.fingerprint();
        Bank {
            exact: literal_set(&self.needles[0]),
            exact_len: self.needles[0].len(),
            folded: literal_set(&self.needles[1]),
            folded_len: self.needles[1].len(),
            searches: self.searches,
            entries: self.entries,
            strings: self.strings,
            tilde: self.tilde,
            contains: self.contains,
            said: self.said,
            set,
            fingerprint,
            overflows: AtomicU64::new(0),
            set_failed,
        }
    }
}

impl Builder {
    /// What tells two banks' jobs apart: every search with its `valid` check, every needle and
    /// every set member.
    fn fingerprint(&self) -> [u8; 32] {
        let mut fingerprint = Sha256::new();
        let mut keys: Vec<(&SearchKey, &usize)> = self.index.iter().collect();
        keys.sort_by_key(|(_, index)| **index);
        for ((kind, text, nocase, valid), _) in keys {
            fingerprint.update([*kind, u8::from(*nocase)]);
            fingerprint.update((text.len() as u64).to_le_bytes());
            fingerprint.update(text.as_bytes());
            let valid = valid.as_deref().unwrap_or("");
            fingerprint.update((valid.len() as u64).to_le_bytes());
            fingerprint.update(valid.as_bytes());
        }
        for list in &self.needles {
            fingerprint.update((list.len() as u64).to_le_bytes());
            for needle in list {
                fingerprint.update((needle.len() as u64).to_le_bytes());
                fingerprint.update(needle.as_bytes());
            }
        }
        for (entry, search) in self.entries.iter().zip(0u64..) {
            if let Some(member) = entry.member {
                fingerprint.update(search.to_le_bytes());
                fingerprint.update((member as u64).to_le_bytes());
            }
        }
        fingerprint.finalize().into()
    }
}

/// Sorted, distinct texts and the resulting IDs in the caller's original order.
fn canonicalize(texts: Vec<String>) -> (Vec<String>, Vec<usize>) {
    let mut indexed: Vec<_> = texts.into_iter().enumerate().collect();
    indexed.sort_unstable_by(|(_, left), (_, right)| left.cmp(right));
    let mut sorted = Vec::new();
    let mut ids = vec![0; indexed.len()];
    for (original, text) in indexed {
        if sorted.last() != Some(&text) {
            sorted.push(text);
        }
        ids[original] = sorted.len() - 1;
    }
    (sorted, ids)
}

/// The digest of the sorted, distinct `texts` after `prefix`.
fn texts_key(prefix: &[u8], texts: &[String]) -> [u8; 32] {
    let mut key = Sha256::new();
    key.update(prefix);
    for text in texts {
        key.update((text.len() as u64).to_le_bytes());
        key.update(text.as_bytes());
    }
    key.finalize().into()
}

/// The literal automaton of the sorted, distinct `needles`. Bound the input to dense DFA
/// construction and use a compact automaton for larger banks.
fn literals(needles: &[String]) -> Shared<AhoCorasick> {
    const DFA_MAX_NEEDLE_BYTES: usize = 32 * 1024;
    static BUILT: PerProcess<Store<[u8; 32], AhoCorasick, aho_corasick::BuildError>> =
        PerProcess::new();
    let built = store::shared(&BUILT, &texts_key(b"literals", needles), || {
        let mut builder = AhoCorasick::builder();
        builder.match_kind(LiteralKind::Standard);
        if needles.iter().map(String::len).sum::<usize>() <= DFA_MAX_NEEDLE_BYTES
            && let Ok(automaton) = builder.kind(Some(AhoCorasickKind::DFA)).build(needles)
        {
            return Ok(automaton);
        }
        builder
            .kind(Some(AhoCorasickKind::ContiguousNFA))
            .build(needles)
            .or_else(|_| {
                builder
                    .kind(Some(AhoCorasickKind::NoncontiguousNFA))
                    .build(needles)
            })
    });
    built.expect("a literal set of valid needles builds")
}

static SETS: PerProcess<Store<[u8; 32], DFA, Arc<DialectError>>> = PerProcess::new();

/// The set of the sorted, distinct `members` with a cache of `capacity` bytes, shared by the
/// banks of a process; `None` when it has no members.
fn shared_set(
    members: &[String],
    capacity: usize,
) -> Result<Option<Shared<DFA>>, Arc<DialectError>> {
    if members.is_empty() {
        return Ok(None);
    }
    store::shared(&SETS, &set_key(members, capacity), || {
        DFA::builder()
            .configure(
                DFA::config()
                    .match_kind(MatchKind::All)
                    .cache_capacity(capacity)
                    .skip_cache_capacity_check(capacity < SET_CACHE)
                    .minimum_cache_clear_count(Some(OVERFLOW_CLEARS)),
            )
            .syntax(
                regex_automata::util::syntax::Config::new().nest_limit(dialect::NEST_LIMIT + 16),
            )
            .thompson(
                regex_automata::nfa::thompson::Config::new()
                    .nfa_size_limit(Some(dialect::SIZE_LIMIT)),
            )
            .build_many(members)
            .map_err(|error| Arc::new(dialect::hybrid_error(&error)))
    })
    .map(Some)
}

fn set_key(members: &[String], capacity: usize) -> [u8; 32] {
    let prefix = [b"set".as_slice(), &(capacity as u64).to_le_bytes()].concat();
    texts_key(&prefix, members)
}

/// A kept job's key: the bank fingerprint and the text digest.
type KeptKey = ([u8; 32], [u8; 32]);

fn digest(text: &str) -> [u8; 32] {
    Sha256::digest(text.as_bytes()).into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Configuration;
    use crate::engine::ScanOptions;
    use crate::load::Source;
    use crate::load::Version;
    use crate::program::Profile;
    use crate::program::Program;
    use crate::services::json::Json;

    #[test]
    fn a_set_that_exceeds_the_size_limit_keeps_its_error_for_later_loads() {
        let body = "[ab]{9}".repeat(200);
        // Each pattern fits on its own and is eligible for the set. The combined NFA is
        // larger than the build limit.
        let members: Vec<_> = (0..950).map(|i| format!("r{i:04}{body}")).collect();
        let written = members
            .iter()
            .map(|text| format!("\"{text}\""))
            .collect::<Vec<_>>();
        let source = Source {
            name: "inline:0".to_owned(),
            text: format!(
                "rule \"R\"\nstrings:\n    $a = [{}] regex\ncondition:\n    any m in user_messages where $a in m.content\n",
                written.join(", ")
            ),
        };
        let config = Configuration::empty();
        let version = Version::parse("2.0.0a1").expect("a version");
        let load = || {
            Program::load(
                &config,
                std::slice::from_ref(&source),
                version.clone(),
                Profile::Any,
                &|_, _| None,
            )
            .expect("the policy loads with individual searches")
        };
        let first = load();
        assert!(first.compiled_policy().bank().set_failed());
        let key = set_key(&members, SET_CACHE);
        let store = SETS.get(Store::default);
        let kept = store.failure(&key).expect("the set failure is kept");
        assert_eq!(kept.code, "regex_size");
        let second = load();
        assert!(second.compiled_policy().bank().set_failed());
        let again = store.failure(&key).expect("the set failure is reused");
        assert!(Arc::ptr_eq(&kept, &again));

        let input = serde_json::json!({
            "messages": [{"role": "user", "content": format!("r0000{}", "a".repeat(1800))}]
        });
        let input = Json::parse(&input.to_string(), false).expect("a conversation");
        let report = second
            .scan(&input, &ScanOptions::default())
            .expect("the scan runs");
        assert_eq!(report.rule_matches(), ["R"]);
    }

    #[test]
    fn a_source_and_its_archive_share_automata_built_from_the_same_members() {
        let source = Source {
            name: "inline:0".to_owned(),
            text: concat!(
                "private rule \"Child\"\ncondition: len(messages) > 0\n",
                "rule \"R\"\nimports:\n    child = \"Child\"\n",
                "conversation: [m for m in messages if m.content ~ \"z[0-9]\" and m.content contains \"zulu\"]\n",
                "condition: child and (any m in messages where m.content ~ \"a[0-9]\" and m.content contains \"alpha\")\n",
            )
            .to_owned(),
        };
        let config = Configuration::empty();
        let version = Version::parse("2.0.0a1").expect("a version");
        let source = Program::load(
            &config,
            &[source],
            version.clone(),
            Profile::Any,
            &|_, _| None,
        )
        .expect("the source loads");
        let bytes = source
            .archive(
                &config,
                source.rule("R").expect("a rule"),
                &serde_json::Map::new(),
            )
            .expect("the rule archives")
            .text;
        let (archive, _) =
            Program::from_archive(&config, bytes.as_bytes(), version, Profile::Any, &|_, _| {
                None
            })
            .expect("the archive loads");
        let (source, archive) = (
            source.compiled_policy().bank(),
            archive.compiled_policy().bank(),
        );
        assert!(Shared::ptr_eq(
            &source.set.as_ref().expect("a source set").dfa,
            &archive.set.as_ref().expect("an archive set").dfa,
        ));
        assert!(Shared::ptr_eq(
            source.exact.as_ref().expect("source literals"),
            archive.exact.as_ref().expect("archive literals"),
        ));
        for bank in [source, archive] {
            let text = "z1 zulu";
            let job = bank.job(text, false);
            assert_eq!(bank.tilde(&job, "z[0-9]", false, text), Ok(true));
            assert_eq!(bank.tilde(&job, "a[0-9]", false, text), Ok(false));
            assert!(bank.contains(&job, bank.literal("zulu").expect("zulu"), text));
            assert!(!bank.contains(&job, bank.literal("alpha").expect("alpha"), text));
        }
    }

    #[test]
    fn rule_regex_with_a_known_match_start_needs_no_reverse_dfa() {
        use crate::load::Environment;
        use crate::load::Source;
        use crate::load::Version;
        use crate::load::load;

        let absolute = r"\A(?:é+|β)";
        let fixed = r"[éβ]a";
        let policy = load(
            &[Source {
                name: "inline:0".to_owned(),
                text: format!(
                    "rule \"Unicode\"\ncondition:\n    any m in user_messages where m.content ~ \"{absolute}\" or m.content ~ \"{fixed}\"\n"
                ),
            }],
            &Environment::empty(Version::parse("2.0.0a1").expect("a version")),
        )
        .expect("the rule loads");
        let bank = policy.bank();
        let middle = " ".repeat(interrupt::INTERVAL);
        let text = format!("éé{middle}βa éa");
        let job = bank.job(&text, false);
        let _scope = interrupt::enter(std::rc::Rc::new(|| false), None);

        let fixed_start = 4 + middle.len();
        let fixed_spans = [
            (fixed_start, fixed_start + 3),
            (fixed_start + 4, text.len()),
        ];
        for (pattern, spans) in [(absolute, &[(0, 4)][..]), (fixed, &fixed_spans[..])] {
            let Search::Regex(regex) = &bank.searches[bank.tilde[&(pattern.to_owned(), false)]]
            else {
                panic!("the bank holds the Unicode regex");
            };
            assert!(!regex.has_stepped_reverse());
            assert_eq!(bank.tilde(&job, pattern, false, &text), Ok(true));
            assert_eq!(bank.tilde_ranges(&job, pattern, false, &text), spans);
        }
    }

    #[test]
    fn large_rule_regex_reuses_the_stepped_dfas_for_short_searches() {
        let pattern = r"\w{128}";
        let policy = crate::load::load(
            &[crate::load::Source {
                name: "inline:0".to_owned(),
                text: format!(
                    "rule \"Unicode\"\ncondition:\n    any m in user_messages where m.content ~ \"{pattern}\"\n"
                ),
            }],
            &crate::load::Environment::empty(
                crate::load::Version::parse("2.0.0a1").expect("a version"),
            ),
        )
        .expect("the rule loads");
        let bank = policy.bank();
        let Search::Regex(regex) = &bank.searches[bank.tilde[&(pattern.to_owned(), false)]] else {
            panic!("the bank holds the Unicode regex");
        };
        assert!(regex.fallback_shares_forward_nfa());

        let text = format!(".{}.", "é".repeat(128));
        let job = bank.job(&text, false);
        assert_eq!(bank.tilde(&job, pattern, false, &text), Ok(true));
        assert_eq!(bank.tilde_ranges(&job, pattern, false, &text), [(1, 257)]);
    }

    #[test]
    fn two_loads_of_one_rule_share_its_searches_set_and_literal_automata() {
        let text = "rule \"R\"\nstrings:\n    $s1 = \"secret[0-9]{3}\" regex\n    \
                    $s2 = \"pass\" fullword\n    $s3 = \"token\"\ncondition:\n    \
                    any m in user_messages where any of ($s*) in m.content\n";
        let environment = crate::load::Environment::empty(
            crate::load::Version::parse("2.0.0a1").expect("a version"),
        );
        let policy = crate::load::load(
            &[crate::load::Source {
                name: "inline:0".to_owned(),
                text: text.to_owned(),
            }],
            &environment,
        )
        .expect("the rule loads");
        // An archive's load builds its bank from its IR as this does (S-F-38 step 3).
        let again = Bank::new(policy.ir()).expect("the bank builds");
        let (first, second) = (policy.bank(), &again);
        let set = |bank: &Bank| bank.set.as_ref().expect("a set").dfa.clone();
        assert!(Shared::ptr_eq(&set(first), &set(second)));
        let exact = |bank: &Bank| bank.exact.clone().expect("literals");
        assert!(Shared::ptr_eq(&exact(first), &exact(second)));
        let regex = |bank: &Bank| {
            bank.searches
                .iter()
                .find_map(|search| match search {
                    Search::Regex(regex) => Some(regex.clone()),
                    _ => None,
                })
                .expect("a regex search")
        };
        assert!(Shared::ptr_eq(&regex(first), &regex(second)));
        let word = |bank: &Bank| {
            bank.searches
                .iter()
                .find_map(|search| match search {
                    Search::Word(word) => Some(word.clone()),
                    _ => None,
                })
                .expect("a fullword search")
        };
        assert!(Shared::ptr_eq(&word(first), &word(second)));
    }
}
