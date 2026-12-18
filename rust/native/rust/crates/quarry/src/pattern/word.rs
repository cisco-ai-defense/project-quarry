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

//! `fullword` searches (S-D-9, S-D-10): the pattern wrapped as `(?:^|N)(P)(?:N|$)`, `N` one
//! non-word character, or with `before` and `after` in place of `N` at their ends, searched
//! from the next candidate start `e` (the match end, or one character past an empty match). The
//! search starts at `e` minus one character without `^`, an empty group 1 is no match, and for
//! a `before` that names two characters in a row, the match right after the one before is
//! tried first from the character before it.
//!
//! A search of a long text that observes the evaluation's stop (S-H-33) finds each match's
//! bounds by a stepped lazy-DFA walk and then its group 1 by an anchored search of those
//! bounds. A Thompson walk reads the capture in steps when the range exceeds the remaining
//! checkpoint allowance. It also searches directly if the lazy DFA cannot find the bounds.

use regex_automata::nfa::thompson::NFA;
use regex_automata::util::captures::Captures;
use regex_automata::{Anchored, Input, meta};

use super::captures::CaptureWalk;
use super::dialect::{self, DialectError, SharedRegex};
use super::interrupt;
use super::neighbors::Side;
use super::stepped::{Halt, Stepped};
use crate::foundation::fault::Stopped;
use crate::foundation::process::Cloned;

/// A match's group 1 as a byte range.
type Group = (usize, usize);

/// A non-word character: not a letter, number or `_`, or a Hangul filler (S-D-9). It never
/// folds case, so under `nocase` a combining mark whose fold is a letter, such as U+0345, is
/// still a boundary.
const BOUNDARY: &str = "(?-i:[^\\pL\\pN_]|[\u{115f}\u{1160}\u{3164}\u{ffa0}])";

/// A `fullword` search, compiled.
#[derive(Debug)]
pub struct Word {
    /// The search with and without the start of the text as a boundary.
    regexes: [SharedRegex; 2],
    prefilter: String,
    /// Anchored capture readers. A forked child uses a new scratch pool (S-H-35).
    captures: Cloned<CaptureRegexes>,
    /// Prepared interruptible searches, by whether the search starts at the beginning.
    stepped: [PreparedSearch; 2],
    /// Prepared searches of the adjacent pair, when the boundary needs a restart.
    restarts: Option<[PreparedSearch; 2]>,
}

/// The anchored capture readers of a `fullword` search.
#[derive(Clone, Debug)]
struct CaptureRegexes {
    /// The anchored capture readers of the stepped searches. Their scratch is per generation.
    captures: [Option<meta::Regex>; 2],
    /// For a `before` pair: the search with only the pairs before it, by whether the pair
    /// starts at the start of the text.
    restart: Option<[meta::Regex; 2]>,
}

/// The immutable automata of a stepped search. The DFA finds match bounds and the
/// capture NFA handles long bounds or a search the DFA cannot complete.
#[derive(Debug)]
struct PreparedSearch {
    bounds: Option<Stepped>,
    capture: NFA,
}

impl Word {
    /// The search for `pattern`, a regex of the dialect, with `nocase` folding and the given
    /// ends.
    ///
    /// # Errors
    ///
    /// A wrapped search over the size limit (S-D-21).
    pub fn new(
        pattern: &str,
        nocase: bool,
        before: Option<&Side>,
        after: Option<&Side>,
    ) -> Result<Word, DialectError> {
        let tail = match after {
            Some(side) => side.allowed_after(),
            None => format!("(?:{BOUNDARY}|$)"),
        };
        let group = dialect::wrap_non_capturing(pattern);
        let word = format!("({group}){tail}");
        let befores = match before {
            Some(side) => [side.allowed_before(true), side.allowed_before(false)],
            None => [format!("(?:^|{BOUNDARY})"), BOUNDARY.to_owned()],
        };
        let [at_start, after_start] = befores.each_ref().map(|before| format!("{before}{word}"));
        let restart_texts = match before {
            Some(side) => match (side.pair_restart(true), side.pair_restart(false)) {
                (Some(first), Some(later)) => {
                    Some([format!("{first}{word}"), format!("{later}{word}")])
                }
                _ => None,
            },
            None => None,
        };
        let restart = match &restart_texts {
            Some([first, later]) => Some([
                dialect::compile_anchored(first, nocase)?,
                dialect::compile_anchored(later, nocase)?,
            ]),
            None => None,
        };
        let at_start_regex = dialect::shared_regex(&at_start, nocase)?;
        let after_start_regex = dialect::shared_regex(&after_start, nocase)?;
        let texts = [&at_start, &after_start];
        let stepped = std::array::from_fn(|which| PreparedSearch {
            bounds: Stepped::word(texts[which], nocase, &befores[which], &group),
            capture: dialect::capture_nfa(texts[which], nocase),
        });
        let restarts = restart_texts.as_ref().map(|texts| {
            texts.each_ref().map(|text| PreparedSearch {
                bounds: Stepped::new(text, nocase).ok(),
                capture: dialect::capture_nfa(text, nocase),
            })
        });
        Ok(Word {
            regexes: [at_start_regex, after_start_regex],
            captures: Cloned::new(CaptureRegexes {
                captures: texts.map(|text| dialect::compile_anchored(text, nocase).ok()),
                restart,
            }),
            prefilter: at_start,
            stepped,
            restarts,
        })
    }

    /// The regex texts of the search, for a regex set: a text the first one does not match
    /// holds no match.
    #[must_use]
    pub fn prefilter(&self) -> &str {
        &self.prefilter
    }

    /// The matches in `text` that `keep` accepts (every match without it), as byte ranges,
    /// at most `cap` of them: the search stops once it has them (S-D-12, PM-42).
    ///
    /// # Errors
    ///
    /// [`Stopped`] when the evaluation's stop ends the search (S-H-33).
    pub fn matches(
        &self,
        text: &str,
        cap: Option<usize>,
        keep: Option<fn(&str) -> bool>,
    ) -> Result<Vec<Group>, Stopped> {
        if text.len() > interrupt::INTERVAL && interrupt::active() {
            return self.stepped_matches(text, cap, keep);
        }
        let regexes = self.regexes.each_ref().map(|regex| regex.get());
        let captures = self.captures.get();
        let mut locations = regexes.map(meta::Regex::create_captures);
        let mut restart_captures = captures
            .restart
            .as_ref()
            .map(|[first, _]| first.create_captures());
        // The crate's searches never halt.
        let Ok(found) = self.walk::<std::convert::Infallible>(
            text,
            cap,
            keep,
            |search, pos| {
                let regex = regexes[search];
                let slots = &mut locations[search];
                regex.search_captures(&Input::new(text).span(pos..text.len()), slots);
                Ok(slots.get_match().map(|whole| {
                    slots
                        .get_group(1)
                        .map_or((whole.start(), whole.start()), |group| {
                            (group.start, group.end)
                        })
                }))
            },
            |restart, at, finish| {
                let (Some(restarts), Some(captures)) =
                    (&captures.restart, restart_captures.as_mut())
                else {
                    unreachable!("a restart has its captures")
                };
                Ok(restart_at(
                    &restarts[restart],
                    captures,
                    text,
                    at,
                    text.len(),
                    finish,
                ))
            },
        );
        interrupt::scanned(text.len())?;
        Ok(found)
    }

    /// [`Word::matches`] over the stepped form: a lazy DFA finds each match's bounds while
    /// observing the stop, and an anchored search of those bounds finds group 1.
    fn stepped_matches(
        &self,
        text: &str,
        cap: Option<usize>,
        keep: Option<fn(&str) -> bool>,
    ) -> Result<Vec<Group>, Stopped> {
        let regexes = self.captures.get();
        let mut captures = regexes
            .captures
            .each_ref()
            .map(|regex| regex.as_ref().map(meta::Regex::create_captures));
        let restarts = &regexes.restart;
        let mut restart_captures = restarts
            .as_ref()
            .map(|regexes| regexes.each_ref().map(meta::Regex::create_captures));
        let mut caches = self
            .stepped
            .each_ref()
            .map(|search| search.bounds.as_ref().map(Stepped::cache));
        let mut restart_caches = self.restarts.as_ref().map(|searches| {
            searches
                .each_ref()
                .map(|search| search.bounds.as_ref().map(Stepped::cache))
        });
        let mut find_group = CaptureWalk::default();
        let mut restart_group = CaptureWalk::default();
        self.walk(
            text,
            cap,
            keep,
            |search, pos| {
                let prepared = &self.stepped[search];
                let nfa = &prepared.capture;
                if let (Some(dfa), Some(cache)) = (&prepared.bounds, &mut caches[search]) {
                    match dfa.find_from(cache, text, pos, false) {
                        Ok(Some((start, end))) => {
                            return capture_at(
                                &mut find_group,
                                nfa,
                                regexes.captures[search]
                                    .as_ref()
                                    .zip(captures[search].as_mut()),
                                text,
                                start..end,
                            );
                        }
                        Ok(None) => return Ok(None),
                        Err(Halt::Stopped) => return Err(Stopped),
                        Err(Halt::Failed) => {}
                    }
                }
                find_group.find(nfa, text, pos..text.len(), false)
            },
            |restart, at, finish| {
                let (Some(searches), Some(regexes), Some(captures), Some(caches)) = (
                    &self.restarts,
                    restarts,
                    restart_captures.as_mut(),
                    restart_caches.as_mut(),
                ) else {
                    unreachable!("a restart is built with its stepped form")
                };
                let prepared = &searches[restart];
                let nfa = &prepared.capture;
                let found = match (&prepared.bounds, &mut caches[restart]) {
                    (Some(dfa), Some(cache)) => match dfa.find_from(cache, text, at, true) {
                        Ok(Some((_, end))) => capture_at(
                            &mut restart_group,
                            nfa,
                            Some((&regexes[restart], &mut captures[restart])),
                            text,
                            at..end,
                        ),
                        Ok(None) => Ok(None),
                        Err(Halt::Stopped) => Err(Stopped),
                        Err(Halt::Failed) => restart_group.find(nfa, text, at..text.len(), true),
                    },
                    _ => restart_group.find(nfa, text, at..text.len(), true),
                }?;
                Ok(found.filter(|&(start, _)| start == finish))
            },
        )
    }

    /// The matches of [`Word::matches`], with `search(s, pos)` group 1 of the next match of
    /// search `s` (0 with the start of the text as a boundary, 1 without) at or after `pos`,
    /// and `restart(r, at, finish)` group 1 of restart `r`'s (0 at the start of the text, 1
    /// after it) anchored match at `at` when it starts at `finish`.
    fn walk<E>(
        &self,
        text: &str,
        cap: Option<usize>,
        keep: Option<fn(&str) -> bool>,
        mut search: impl FnMut(usize, usize) -> Result<Option<Group>, E>,
        mut restart: impl FnMut(usize, usize, usize) -> Result<Option<Group>, E>,
    ) -> Result<Vec<Group>, E> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        let mut adjacent: Option<Group> = None;
        let mut searches = 0usize;
        loop {
            if cap.is_some_and(|cap| out.len() >= cap) {
                return Ok(out);
            }
            let found = match adjacent.take() {
                Some(group) => Some(group),
                None if pos <= text.len() => {
                    let which = usize::from(pos == 0 && searches != 0);
                    searches += 1;
                    search(which, pos)?
                }
                None => None,
            };
            let Some((begin, finish)) = found else {
                return Ok(out);
            };
            if finish > begin && keep.is_none_or(|keep| keep(&text[begin..finish])) {
                out.push((begin, finish));
                // The count is decided: no restart is searched past it (PM-42, PM-43).
                if cap.is_some_and(|cap| out.len() >= cap) {
                    return Ok(out);
                }
            }
            // An empty group consumes one source character for progress. In either
            // case the next start can require both preceding characters.
            let next = if finish > begin {
                finish
            } else if let Some(ch) = text[begin..].chars().next() {
                begin + ch.len_utf8()
            } else {
                return Ok(out);
            };
            pos = char_before(text, next);
            if self.restarts.is_some() {
                let (which, at) = if pos == 0 {
                    (0, 0)
                } else {
                    (1, char_before(text, pos))
                };
                adjacent = restart(which, at, next)?;
            }
        }
    }
}

fn capture_at(
    walk: &mut CaptureWalk,
    nfa: &NFA,
    quick: Option<(&meta::Regex, &mut Captures)>,
    text: &str,
    range: std::ops::Range<usize>,
) -> Result<Option<Group>, Stopped> {
    let Some((regex, captures)) = quick.filter(|_| range.len() <= interrupt::allowance()) else {
        return walk.find(nfa, text, range, true);
    };
    let bytes = range.len();
    regex.search_captures(
        &Input::new(text).span(range).anchored(Anchored::Yes),
        captures,
    );
    interrupt::scanned(bytes)?;
    Ok(captures.get_group(1).map(|group| (group.start, group.end)))
}

/// Group 1 of the match of `regex` that starts at `at` and ends by `end`, when group 1 starts
/// at `finish`.
fn restart_at(
    regex: &meta::Regex,
    captures: &mut Captures,
    text: &str,
    at: usize,
    end: usize,
    finish: usize,
) -> Option<Group> {
    let input = Input::new(text).span(at..end).anchored(Anchored::Yes);
    regex.search_captures(&input, captures);
    let group = captures.get_group(1)?;
    (group.start == finish).then_some((group.start, group.end))
}

/// The byte offset of the character before `offset`.
fn char_before(text: &str, offset: usize) -> usize {
    let mut at = offset - 1;
    while at > 0 && !text.is_char_boundary(at) {
        at -= 1;
    }
    at
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use super::Word;
    use crate::foundation::fault::Stopped;
    use crate::pattern::interrupt;
    use crate::pattern::interrupt::INTERVAL;
    use crate::pattern::neighbors;

    #[test]
    fn a_stepped_search_of_a_long_text_finds_what_the_crates_search_finds() {
        // Boundaries of one to four bytes before a word, so a skip to a candidate of the
        // word's prefix lands as far before it as a boundary reaches.
        let piece =
            "cat a:cat b:cat, cats Cat\u{3164}cat é-cat xcat x:cat catcat 日本cat_ 😀dog\u{a0}cat ";
        let mut text = piece.repeat(INTERVAL / piece.len() + 2);
        text.push_str("cat");
        for (pattern, nocase, before, after) in [
            ("cat", false, None, None),
            ("cat", true, None, None),
            ("c[a-z]*t", false, None, None),
            ("cat", false, Some("a:|x"), None),
            ("cat", true, Some("[a-c]:"), Some(",|s")),
            ("(?:cat)?", false, None, None),
            ("dog|cat", false, None, None),
            ("ca+t", true, Some("😀|x"), Some(",|s")),
        ] {
            let before = before.map(|spec| neighbors::side(spec, "before").expect("a spec"));
            let after = after.map(|spec| neighbors::side(spec, "after").expect("a spec"));
            let word = Word::new(pattern, nocase, before.as_ref(), after.as_ref()).expect("builds");
            let crates = word.matches(&text, None, None).expect("no scope");
            let scope = interrupt::enter(Rc::new(|| false), None);
            for cap in [None, Some(1), Some(7)] {
                let stepped = word.matches(&text, cap, None).expect("never stops");
                let expected = &crates[..cap.unwrap_or(crates.len()).min(crates.len())];
                assert_eq!(stepped, expected, "{pattern:?} {cap:?}");
            }
            drop(scope);
        }
    }

    #[test]
    fn a_stepped_search_finds_a_match_longer_than_an_interval() {
        // One match spans the text but its last character, and group 1 ends before the
        // boundary character that follows it.
        let mut text = "abc def ".repeat(INTERVAL / 4);
        text.push('!');
        let word = Word::new("[a-z ]*[a-z]", false, None, None).expect("builds");
        let crates = word.matches(&text, None, None).expect("no scope");
        assert_eq!(crates, [(0, text.len() - 2)]);
        let checks = Rc::new(std::cell::Cell::new(0usize));
        let seen = Rc::clone(&checks);
        let scope = interrupt::enter(
            Rc::new(move || {
                seen.set(seen.get() + 1);
                false
            }),
            None,
        );
        assert_eq!(word.matches(&text, None, None), Ok(crates));
        // The walk and the anchored search of the match's bounds both charge the text.
        assert!(checks.get() >= 3, "{} checks", checks.get());
        drop(scope);
    }

    #[test]
    fn a_stepped_search_stops_within_one_interval_of_its_stop() {
        let text = "abcdefghij ".repeat(INTERVAL / 4);
        let word = Word::new("[a-m][a-y ]{100}[a-m]{30}", false, None, None).expect("builds");
        let checks = Rc::new(std::cell::Cell::new(0usize));
        let seen = Rc::clone(&checks);
        let scope = interrupt::enter(
            Rc::new(move || {
                seen.set(seen.get() + 1);
                true
            }),
            None,
        );
        assert_eq!(word.matches(&text, None, None), Err(Stopped));
        assert_eq!(checks.get(), 1);
        assert!(interrupt::take_interrupted());
        drop(scope);
    }
}
