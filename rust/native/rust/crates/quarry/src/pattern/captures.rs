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

//! A checkpointed Thompson search for whole matches and the fullword wrapper’s first group.

use std::ops::Range;

use regex_automata::nfa::thompson::{NFA, State};
use regex_automata::util::primitives::StateID;

use super::stepped::Meter;
use crate::foundation::fault::Stopped;

type Group = (usize, usize);

#[derive(Clone, Copy)]
struct Thread {
    state: StateID,
    group: Group,
}

#[derive(Default)]
struct Frontier {
    threads: Vec<Thread>,
    seen: Vec<usize>,
    generation: usize,
}

impl Frontier {
    fn clear(&mut self, states: usize) {
        self.threads.clear();
        self.seen.resize(states, 0);
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.seen.fill(0);
            self.generation = 1;
        }
    }

    /// Add the epsilon closure depth-first, in the NFA's priority order. At a given
    /// offset each state keeps the first thread to reach it and that thread's capture.
    fn add<const WHOLE: bool>(
        &mut self,
        nfa: &NFA,
        hay: &[u8],
        at: usize,
        seed: Thread,
        stack: &mut Vec<Thread>,
    ) {
        stack.push(seed);
        while let Some(mut thread) = stack.pop() {
            let visited = &mut self.seen[thread.state.as_usize()];
            if *visited == self.generation {
                continue;
            }
            *visited = self.generation;
            let follow = |state| Thread { state, ..thread };
            match nfa.state(thread.state) {
                State::Union { alternates } => {
                    stack.extend(alternates.iter().rev().copied().map(follow));
                }
                State::BinaryUnion { alt1, alt2 } => {
                    stack.push(follow(*alt2));
                    stack.push(follow(*alt1));
                }
                State::Look { look, next } => {
                    if nfa.look_matcher().matches(*look, hay, at) {
                        stack.push(follow(*next));
                    }
                }
                State::Capture {
                    next,
                    slot,
                    group_index,
                    ..
                } => {
                    if !WHOLE && group_index.as_usize() == 1 {
                        if slot.as_usize() == 2 {
                            thread.group.0 = at;
                        } else {
                            thread.group.1 = at;
                        }
                    }
                    thread.state = *next;
                    stack.push(thread);
                }
                State::Fail => {}
                _ => self.threads.push(thread),
            }
        }
    }
}

/// Scratch for one Thompson search, reused across its matches.
#[derive(Default)]
pub(super) struct CaptureWalk {
    current: Frontier,
    next: Frontier,
    stack: Vec<Thread>,
}

impl CaptureWalk {
    /// The leftmost-first group 1 in the span. The span limits transitions, and look
    /// assertions see the original text on either side of it.
    pub(super) fn find(
        &mut self,
        nfa: &NFA,
        text: &str,
        range: Range<usize>,
        anchored: bool,
    ) -> Result<Option<Group>, Stopped> {
        let mut meter = Meter::new();
        let found = self.walk::<false>(nfa, text, range, anchored, false, &mut meter)?;
        meter.flush()?;
        Ok(found)
    }

    /// The DFA's NFA may omit captures. Each thread already carries its start,
    /// and a matching thread ends at the current byte offset.
    pub(super) fn whole(
        &mut self,
        nfa: &NFA,
        text: &str,
        start: usize,
        earliest: bool,
        meter: &mut Meter,
    ) -> Result<Option<Group>, Stopped> {
        self.walk::<true>(nfa, text, start..text.len(), false, earliest, meter)
    }

    fn walk<const WHOLE: bool>(
        &mut self,
        nfa: &NFA,
        text: &str,
        range: Range<usize>,
        anchored: bool,
        earliest: bool,
        meter: &mut Meter,
    ) -> Result<Option<Group>, Stopped> {
        let hay = text.as_bytes();
        let states = nfa.states().len();
        self.current.clear(states);
        let mut matched = None;
        for at in range.start..=range.end {
            if at == range.start || !anchored && matched.is_none() && text.is_char_boundary(at) {
                self.current.add::<WHOLE>(
                    nfa,
                    hay,
                    at,
                    Thread {
                        state: nfa.start_anchored(),
                        group: (at, at),
                    },
                    &mut self.stack,
                );
            }
            if self.current.threads.is_empty() && (anchored || matched.is_some()) {
                break;
            }
            self.next.clear(states);
            for thread in &self.current.threads {
                let next = match nfa.state(thread.state) {
                    State::Match { .. } if text.is_char_boundary(at) => {
                        // Only the higher-priority threads already added to the next
                        // frontier may replace this match.
                        matched = Some(if WHOLE {
                            (thread.group.0, at)
                        } else {
                            thread.group
                        });
                        if earliest {
                            return Ok(matched);
                        }
                        break;
                    }
                    _ if at == range.end => None,
                    State::ByteRange { trans } => trans.matches(hay, at).then_some(trans.next),
                    State::Sparse(trans) => trans.matches(hay, at),
                    State::Dense(trans) => trans.matches(hay, at),
                    _ => None,
                };
                if let Some(state) = next {
                    self.next.add::<WHOLE>(
                        nfa,
                        hay,
                        at + 1,
                        Thread { state, ..*thread },
                        &mut self.stack,
                    );
                }
            }
            if at < range.end {
                meter.tick()?;
            }
            std::mem::swap(&mut self.current, &mut self.next);
        }
        Ok(matched)
    }
}
