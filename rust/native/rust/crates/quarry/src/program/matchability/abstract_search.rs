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

//! Reachability when every predicate can take either value.

use std::collections::HashSet;

use super::{Budget, Frame, Model, State, Stop, Valuation};

/// The atoms actually read on one transition and the values they took.
#[derive(Clone, Copy)]
pub(super) struct Step {
    pub(super) used: Valuation,
    pub(super) values: Valuation,
}

/// A partially assigned set of Boolean atoms. Unassigned bits provisionally read false.
#[derive(Clone, Copy, Default)]
struct Cube {
    known: Valuation,
    values: Valuation,
}

struct Assignments(Vec<Cube>);

impl Assignments {
    fn new() -> Self {
        Self(vec![Cube::default()])
    }

    /// Evaluate one completion of a partial assignment. If a bit was never read, changing
    /// it cannot affect this result. Split only on a read that has yet to be assigned.
    fn next<T>(
        &mut self,
        mut read: impl FnMut(Valuation) -> (T, Valuation),
        work: &mut usize,
        budget: &Budget,
    ) -> Result<Option<(T, Step)>, Stop> {
        while let Some(cube) = self.0.pop() {
            budget.time()?;
            *work = work.checked_sub(1).ok_or(Stop::Checks)?;
            let (result, used) = read(cube.values);
            let pending = used & !cube.known;
            if pending == 0 {
                return Ok(Some((
                    result,
                    Step {
                        used,
                        values: cube.values,
                    },
                )));
            }
            let next = 1 << pending.trailing_zeros();
            let known = cube.known | next;
            // Push false before true so the LIFO stack visits true edges first, matching
            // Python's `_get_abstract_transitions`.
            self.0.push(Cube {
                known,
                values: cube.values,
            });
            self.0.push(Cube {
                known,
                values: cube.values | next,
            });
        }
        Ok(None)
    }
}

impl Model {
    pub(super) fn abstract_path(
        &self,
        nonempty: bool,
        budget: &Budget,
    ) -> Result<Option<Vec<Step>>, Stop> {
        if self.closed > Valuation::BITS as usize {
            return Err(Stop::Checks);
        }
        if let super::Expr::Bool(value) = self.root
            && (!value || !nonempty)
        {
            return Ok(value.then(Vec::new));
        }

        let mut work = 262_144;
        let initial = self.initial();
        let mut seen = HashSet::new();
        if !nonempty {
            if self.abstract_accepts(&initial, &mut work, budget)? {
                return Ok(Some(Vec::new()));
            }
            seen.insert(initial.clone());
        }
        let mut states = vec![(initial, None)];
        let mut at = 0;
        while at < states.len() {
            budget.time()?;
            let (state, _) = &states[at];
            let mut assignments = Assignments::new();
            let mut next_states = Vec::new();
            while let Some((next, event)) =
                assignments.next(|values| self.advance(state, values), &mut work, budget)?
            {
                if seen.insert(next.clone()) {
                    if self.abstract_accepts(&next, &mut work, budget)? {
                        let mut path = vec![event];
                        let mut last = at;
                        while let Some((previous, event)) = states[last].1 {
                            path.push(event);
                            last = previous;
                        }
                        path.reverse();
                        return Ok(Some(path));
                    }
                    if seen.len() > budget.states {
                        return Err(Stop::Checks);
                    }
                    next_states.push((next, Some((at, event))));
                }
            }
            states.extend(next_states);
            at += 1;
        }
        Ok(None)
    }

    fn abstract_accepts(
        &self,
        state: &[State],
        work: &mut usize,
        budget: &Budget,
    ) -> Result<bool, Stop> {
        let mut assignments = Assignments::new();
        while let Some((matches, _)) = assignments.next(
            |closed| {
                let frame = Frame::new(state, closed, 0);
                (self.root.eval(&frame), frame.read.get())
            },
            work,
            budget,
        )? {
            if matches {
                return Ok(true);
            }
        }
        Ok(false)
    }
}
