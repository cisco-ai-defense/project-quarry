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

//! Literal searches that observe the evaluation's stop (S-H-33): a text is searched in
//! windows, each starting where the one before it stops owning text and reaching a needle's
//! length minus one byte past that point, so every occurrence lies whole in the window where
//! it starts. A window owns as many bytes as the thread may still scan before its next stop
//! check ([`interrupt::allowance`]), or a needle's length when that is longer, and the scan
//! charges each window's own bytes to [`interrupt::scanned`], so it stops within one interval
//! (and one needle's length) of its stop. The results are those of one search of the whole
//! text.

use aho_corasick::AhoCorasick;
use memchr::memmem;

use super::interrupt;
use crate::foundation::fault::Stopped;

/// The next window of a scan of `len` bytes from `start` for needles of at most `longest`
/// bytes: the start of the one after it, and its end.
fn window(start: usize, len: usize, longest: usize) -> (usize, usize) {
    let step = interrupt::allowance().max(longest);
    let next = start.saturating_add(step).min(len);
    (
        next,
        next.saturating_add(longest.saturating_sub(1)).min(len),
    )
}

/// Passes each non-overlapping occurrence of `needle` in `hay`, as `memmem::find_iter` finds
/// them, to `take` until it returns false. An empty needle has no occurrence.
///
/// # Errors
///
/// [`Stopped`] when the stop comes before the scan ends; the occurrences already passed
/// stand.
pub fn occurrences(
    hay: &[u8],
    needle: &[u8],
    mut take: impl FnMut(usize) -> bool,
) -> Result<(), Stopped> {
    if needle.is_empty() {
        return Ok(());
    }
    let finder = memmem::Finder::new(needle);
    // The next search starts after the last occurrence: occurrences do not overlap.
    let mut from = 0;
    let mut start = 0;
    loop {
        let (next, end) = window(start, hay.len(), needle.len());
        let begin = from.max(start);
        if begin < end {
            for found in finder.find_iter(&hay[begin..end]) {
                let at = begin + found;
                if at >= next {
                    break;
                }
                if !take(at) {
                    return interrupt::scanned((at + needle.len()).min(next) - start);
                }
                from = at + needle.len();
            }
        }
        interrupt::scanned(next - start)?;
        start = next;
        if start >= hay.len() {
            return Ok(());
        }
    }
}

/// Whether `needle` occurs in `hay`; an empty needle occurs everywhere, as in
/// `str::contains`.
///
/// # Errors
///
/// [`Stopped`] when the stop comes before the scan knows.
pub fn contains(hay: &[u8], needle: &[u8]) -> Result<bool, Stopped> {
    if needle.is_empty() {
        return Ok(true);
    }
    let mut found = false;
    occurrences(hay, needle, |_| {
        found = true;
        false
    })?;
    Ok(found)
}

/// Marks in `found` each needle of `automaton` (a `Standard` automaton) that occurs in `hay`
/// from `from` on, counting `left` down as it marks one; the scan ends once `left` is 0.
/// `from` moves past each window the scan finishes, so a scan the stop ended goes on from
/// there when called again with the same `found` and `left`.
///
/// # Errors
///
/// [`Stopped`] when the stop comes before the scan ends; the needles already marked are
/// found.
pub fn needles(
    automaton: &AhoCorasick,
    hay: &[u8],
    from: &mut usize,
    found: &mut [bool],
    left: &mut usize,
) -> Result<(), Stopped> {
    if *left == 0 || (*from >= hay.len() && *from > 0) {
        return Ok(());
    }
    let mut start = *from;
    loop {
        let (next, end) = window(start, hay.len(), automaton.max_pattern_len());
        for hit in automaton.find_overlapping_iter(&hay[start..end]) {
            let slot = &mut found[hit.pattern().as_usize()];
            if !*slot {
                *slot = true;
                *left -= 1;
                if *left == 0 {
                    *from = hay.len();
                    return interrupt::scanned(hit.end().min(next - start));
                }
            }
        }
        *from = next;
        interrupt::scanned(next - start)?;
        start = next;
        if start >= hay.len() {
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use aho_corasick::{AhoCorasick, MatchKind};
    use memchr::memmem;

    use super::{contains, needles, occurrences};
    use crate::foundation::fault::Stopped;
    use crate::pattern::interrupt;
    use crate::pattern::interrupt::INTERVAL;

    fn all(hay: &[u8], needle: &[u8]) -> Vec<usize> {
        let mut out = Vec::new();
        occurrences(hay, needle, |at| {
            out.push(at);
            true
        })
        .expect("no stop is observed");
        out
    }

    #[test]
    fn windowed_searches_find_what_one_search_finds() {
        // Occurrences across every window boundary, overlapping runs, and a needle longer
        // than a window.
        let mut hay = "ab".repeat(INTERVAL);
        hay.push_str(&"a".repeat(3 * INTERVAL + 5));
        hay.push_str("needle");
        let long = "a".repeat(INTERVAL + 3);
        for needle in [
            "ab",
            "ba",
            "aa",
            "aaa",
            "bab",
            "needle",
            "a",
            "x",
            long.as_str(),
        ] {
            let expected: Vec<usize> =
                memmem::find_iter(hay.as_bytes(), needle.as_bytes()).collect();
            assert_eq!(
                all(hay.as_bytes(), needle.as_bytes()),
                expected,
                "{needle:?}"
            );
            assert_eq!(
                contains(hay.as_bytes(), needle.as_bytes()),
                Ok(!expected.is_empty())
            );
        }
        assert_eq!(all(b"abc", b""), Vec::<usize>::new());
        assert_eq!(contains(b"", b""), Ok(true));
        let longer = "a".repeat(300);
        let patterns = ["needle", "bab", "aab", "zz", longer.as_str()];
        let automaton = AhoCorasick::builder()
            .match_kind(MatchKind::Standard)
            .build(patterns)
            .expect("builds");
        let mut found = vec![false; patterns.len()];
        let mut left = patterns.len();
        needles(&automaton, hay.as_bytes(), &mut 0, &mut found, &mut left).expect("no stop");
        assert_eq!(found, [true, true, false, false, true]);
        assert_eq!(left, 2);
    }

    #[test]
    fn a_literal_scan_stops_within_one_window_of_its_stop() {
        let hay = "abcdefghij".repeat(INTERVAL);
        let checks = Rc::new(std::cell::Cell::new(0usize));
        let seen = Rc::clone(&checks);
        let scope = interrupt::enter(
            Rc::new(move || {
                seen.set(seen.get() + 1);
                true
            }),
            None,
        );
        let mut taken = 0;
        assert_eq!(
            occurrences(hay.as_bytes(), b"j", |_| {
                taken += 1;
                true
            }),
            Err(Stopped)
        );
        assert_eq!((checks.get(), taken), (1, INTERVAL / 10));
        assert!(interrupt::take_interrupted());
        let automaton = AhoCorasick::new(["zz"]).expect("builds");
        let (mut found, mut left) = (vec![false], 1);
        assert_eq!(
            needles(&automaton, hay.as_bytes(), &mut 0, &mut found, &mut left),
            Err(Stopped)
        );
        assert_eq!(checks.get(), 2);
        drop(scope);
    }

    #[test]
    fn a_scan_checks_once_the_threads_interval_is_scanned_across_searches() {
        let hay = "abcdefghij".repeat(INTERVAL);
        let scope = interrupt::enter(Rc::new(|| true), None);
        assert_eq!(interrupt::scanned(INTERVAL - 100), Ok(()));
        let mut taken = 0;
        assert_eq!(
            occurrences(hay.as_bytes(), b"j", |_| {
                taken += 1;
                true
            }),
            Err(Stopped)
        );
        assert_eq!(taken, 10);
        assert!(interrupt::take_interrupted());
        drop(scope);
    }

    #[test]
    fn a_literal_pass_a_stop_ended_goes_on_from_where_it_stopped() {
        let mut hay = "x".repeat(3 * INTERVAL);
        hay.insert_str(10, "early");
        hay.push_str("late");
        let automaton = AhoCorasick::builder()
            .match_kind(MatchKind::Standard)
            .build(["early", "late", "never"])
            .expect("builds");
        let checks = Rc::new(std::cell::Cell::new(0usize));
        let seen = Rc::clone(&checks);
        let (mut from, mut found, mut left) = (0, vec![false; 3], 3);
        {
            let _scope = interrupt::enter(
                Rc::new(move || {
                    seen.set(seen.get() + 1);
                    true
                }),
                None,
            );
            assert_eq!(
                needles(&automaton, hay.as_bytes(), &mut from, &mut found, &mut left),
                Err(Stopped)
            );
            assert!(interrupt::take_interrupted());
        }
        assert_eq!(
            (from, &found[..], left),
            (INTERVAL, &[true, false, false][..], 2)
        );
        let resumed = Rc::new(std::cell::Cell::new(0usize));
        let seen = Rc::clone(&resumed);
        let _scope = interrupt::enter(
            Rc::new(move || {
                seen.set(seen.get() + 1);
                false
            }),
            None,
        );
        needles(&automaton, hay.as_bytes(), &mut from, &mut found, &mut left).expect("no stop");
        assert_eq!((&found[..], left), (&[true, true, false][..], 1));
        // The two windows after the first, not the whole text again.
        assert_eq!((checks.get(), resumed.get()), (1, 2));
    }
}
