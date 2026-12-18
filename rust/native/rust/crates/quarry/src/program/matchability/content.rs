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

//! Feasible message-content valuations.

use std::collections::HashSet;
use std::time::Instant;

use crate::foundation::process::PerProcess;

use super::{Budget, Stop, Valuation};

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) enum Test {
    Equals(String),
    Contains { needles: Vec<String>, nocase: bool },
}

/// The prefix length of a literal, or its rejecting state for equality.
struct Literal {
    text: Vec<char>,
    prefix: Vec<usize>,
    equals: bool,
    nocase: bool,
}

impl Literal {
    fn new(written: &str, equals: bool, nocase: bool, budget: &Budget) -> Result<Self, Stop> {
        budget.time()?;
        let text: Vec<char> = if nocase {
            written.to_lowercase().chars().collect()
        } else {
            written.chars().collect()
        };
        let mut prefix = vec![0; text.len()];
        for index in 1..text.len() {
            if index % 1024 == 0 {
                budget.time()?;
            }
            let mut length = prefix[index - 1];
            while length != 0 && text[length] != text[index] {
                length = prefix[length - 1];
            }
            prefix[index] = length + usize::from(text[length] == text[index]);
        }
        Ok(Self {
            text,
            prefix,
            equals,
            nocase,
        })
    }

    fn read(&self, mut length: usize, ch: char) -> usize {
        if self.equals {
            return if self.text.get(length) == Some(&ch) {
                length + 1
            } else {
                self.text.len() + 1
            };
        }
        if length == self.text.len() {
            return length;
        }
        while length != 0 && self.text[length] != ch {
            length = self.prefix[length - 1];
        }
        length + usize::from(self.text[length] == ch)
    }

    fn accepts(&self, length: usize) -> bool {
        length == self.text.len() && (self.equals || length != 0)
    }
}

/// Lowercase sigma reads past all case-ignorable characters. A choice made at a sigma
/// after a cased character remains pending until the next non-ignorable character.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
enum Sigma {
    #[default]
    None,
    Final,
    Medial,
}

#[derive(Clone, Debug, Default, Eq, Hash, PartialEq)]
struct Casing {
    before: bool,
    pending: Sigma,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct Letter {
    raw: char,
    lower: Vec<char>,
    greek_sigma: bool,
    cased: bool,
    ignorable: bool,
}

impl Letter {
    fn next(&self, casing: &Casing) -> [Option<(Casing, bool)>; 2] {
        if self.ignorable {
            return [Some((casing.clone(), false)), None];
        }
        if matches!(
            (casing.pending, self.cased),
            (Sigma::Final, true) | (Sigma::Medial, false)
        ) {
            return [None, None];
        }
        if self.greek_sigma && casing.before {
            return [
                Some((
                    Casing {
                        before: true,
                        pending: Sigma::Final,
                    },
                    true,
                )),
                Some((
                    Casing {
                        before: true,
                        pending: Sigma::Medial,
                    },
                    false,
                )),
            ];
        }
        [
            Some((
                Casing {
                    before: self.cased,
                    pending: Sigma::None,
                },
                false,
            )),
            None,
        ]
    }
}

/// The scalar values for which Unicode lowercase changes or expands the input.
fn lowercase_variants() -> &'static [char] {
    static VARIANTS: PerProcess<Vec<char>> = PerProcess::new();
    VARIANTS.get(|| {
        scalars()
            .filter(|ch| {
                let mut lower = ch.to_lowercase();
                lower.next() != Some(*ch) || lower.next().is_some()
            })
            .collect()
    })
}

fn scalars() -> impl Iterator<Item = char> {
    std::iter::once(' ').chain((0..=0x0010_ffff).filter_map(char::from_u32))
}

/// The verifier and scanner use Rust's contextual lowercase operation.
fn casing(ch: char) -> (bool, bool) {
    let mut probe = String::from("AΣ");
    probe.push(ch);
    probe.push('.');
    let cased = probe.to_lowercase().starts_with("aσ");
    probe.pop();
    probe.push('A');
    let ignorable = !cased && probe.to_lowercase().starts_with("aσ");
    (cased, ignorable)
}

/// Characters the tests cannot distinguish share a representative.
fn alphabet(literals: &[Literal], end: Instant) -> Result<(Vec<(Letter, char)>, char), Stop> {
    let raw: HashSet<char> = literals
        .iter()
        .filter(|lit| !lit.nocase)
        .flat_map(|lit| lit.text.iter().copied())
        .collect();
    let lower: HashSet<char> = literals
        .iter()
        .filter(|lit| lit.nocase)
        .flat_map(|lit| lit.text.iter().copied())
        .collect();
    let absent = scalars()
        .find(|ch| !raw.contains(ch) && !lower.contains(ch))
        .ok_or(Stop::Checks)?;
    let symbol = |letters: &HashSet<char>, ch| if letters.contains(&ch) { ch } else { absent };
    let needs_casing = lower.contains(&'σ') || lower.contains(&'ς');
    let properties = |ch| {
        if needs_casing {
            casing(ch)
        } else {
            (false, false)
        }
    };
    let mut candidates: Vec<_> = raw.union(&lower).copied().collect();
    if !lower.is_empty() {
        candidates.extend(lowercase_variants());
    }
    candidates.sort_unstable();
    candidates.dedup();
    // Identity mappings outside the literal alphabet need one example per casing class.
    let mut classes = HashSet::new();
    let mut representatives = Vec::new();
    for (index, ch) in scalars().enumerate() {
        if index % 1024 == 0 && Instant::now() >= end {
            return Err(Stop::Time);
        }
        if candidates.binary_search(&ch).is_err() && classes.insert(properties(ch)) {
            representatives.push(ch);
            if !needs_casing || classes.len() == 3 {
                break;
            }
        }
    }
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for ch in representatives.into_iter().chain(candidates) {
        let (cased, ignorable) = properties(ch);
        let letter = Letter {
            raw: symbol(&raw, ch),
            lower: ch.to_lowercase().map(|next| symbol(&lower, next)).collect(),
            greek_sigma: needs_casing && ch == 'Σ',
            cased,
            ignorable,
        };
        if seen.insert(letter.clone()) {
            out.push((letter, ch));
        }
    }
    Ok((out, symbol(&lower, 'ς')))
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct State {
    offsets: Vec<usize>,
    casing: Casing,
}

pub(super) fn feasible(
    tests: &[Test],
    limit: &mut Budget,
) -> Result<Vec<(Valuation, String)>, Stop> {
    if limit.checks == 0 {
        return Err(Stop::Checks);
    }
    let mut literals = Vec::new();
    let mut parents = Vec::new();
    for (index, test) in tests.iter().enumerate() {
        match test {
            Test::Equals(text) => {
                literals.push(Literal::new(text, true, false, limit)?);
                parents.push(index);
            }
            Test::Contains { needles, nocase } => {
                for needle in needles {
                    if !needle.is_empty() {
                        literals.push(Literal::new(needle, false, *nocase, limit)?);
                        parents.push(index);
                    }
                }
            }
        }
    }
    let (alphabet, final_sigma) = alphabet(&literals, limit.end)?;
    // Every product state stores one offset per literal, including grouped alternatives.
    let state_limit = 65_536.min(2_000_000 / literals.len().max(1));
    let start = State {
        offsets: vec![0; literals.len()],
        casing: Casing::default(),
    };
    let mut seen = HashSet::from([start.clone()]);
    let mut states = vec![(start, None)];
    let mut output = Vec::new();
    let mut valuations = HashSet::new();
    let mut at = 0;
    while at < states.len() {
        limit.time()?;
        let (state, _) = &states[at];
        if state.casing.pending != Sigma::Medial {
            let mask = literals
                .iter()
                .zip(&state.offsets)
                .zip(&parents)
                .filter(|((lit, length), _)| lit.accepts(**length))
                .fold(0, |mask, (_, index)| mask | (1 << index));
            if valuations.insert(mask) {
                limit.check()?;
                let mut letters = Vec::new();
                let mut step = at;
                while let Some((previous, ch)) = states[step].1 {
                    letters.push(ch);
                    step = previous;
                }
                output.push((mask, letters.into_iter().rev().collect()));
            }
        }
        let mut next_states = Vec::new();
        for (letter, ch) in &alphabet {
            for (casing, final_form) in letter.next(&state.casing).into_iter().flatten() {
                let offsets = literals
                    .iter()
                    .zip(&state.offsets)
                    .map(|(lit, start)| {
                        if !lit.nocase {
                            lit.read(*start, letter.raw)
                        } else if final_form {
                            lit.read(*start, final_sigma)
                        } else {
                            letter
                                .lower
                                .iter()
                                .fold(*start, |pos, ch| lit.read(pos, *ch))
                        }
                    })
                    .collect();
                let next = State { offsets, casing };
                if seen.insert(next.clone()) {
                    if seen.len() > state_limit {
                        return Err(Stop::Checks);
                    }
                    next_states.push((next, Some((at, *ch))));
                }
            }
        }
        states.extend(next_states);
        at += 1;
    }
    Ok(output)
}
