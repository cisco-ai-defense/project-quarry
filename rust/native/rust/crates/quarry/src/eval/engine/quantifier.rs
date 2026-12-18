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

//! Retained admission and prefix progress for ordinary paid quantifiers.

use super::{ItemFold, K, Ledger, MemoKey, Run};
use crate::eval::effects::{FoldAdmissions, SpeculativeMember};
use crate::foundation::ir::{Cost, Every, NodeId};
use crate::foundation::scheduling::Level;
use crate::services::value::Value;

/// Consecutive nondeciding values, read and retired at the canonical prefix.
pub(super) struct FoldPrefix {
    input: MemoKey,
    next: usize,
    rank: Cost,
    ledger: Ledger,
}

impl Run<'_> {
    pub(super) fn resume_quantifier(
        &mut self,
        id: NodeId,
        items: &[Value],
        body: NodeId,
        every: Every,
        env: &mut Vec<Value>,
    ) -> Option<K> {
        if !self.can_resume_fold(id) {
            return None;
        }
        let admissions = self.effects.fold_admissions()?;
        let scope = self.admission_scopes.last()?.scope;
        let input = self.key(id, env);
        let mut prefix = match self.incremental_prefix.remove(&scope) {
            Some(prefix) if prefix.input == input => prefix,
            _ => {
                admissions.reset_speculation(scope);
                FoldPrefix {
                    input,
                    next: 0,
                    rank: Cost::Pure,
                    ledger: Ledger::default(),
                }
            }
        };
        let outcome = self.resume_items(items, body, every, env, &mut prefix, admissions);
        if matches!(outcome, K::Pending(_)) {
            self.incremental_prefix.insert(scope, prefix);
        }
        Some(outcome)
    }

    /// Incremental folds run only in an ordinary paid walk. An observation pass or shared
    /// memo needs the original reads, including each pending admission's provenance.
    fn can_resume_fold(&self, id: NodeId) -> bool {
        self.plan.incremental_fold[id.index()]
            && self.pass == Level::Paid
            && self.level() == Level::Paid
            && self.split_peers.is_none()
            && !self.spare
            && !self.no_effects
            && !self.settled_only
            && !self.answers_only()
            && !self.chunk_replies
            && self.decision.is_none()
            && !self.tracking_fold_reads()
            && !self.recording_pending
            && !self.in_budget
            && self.replacement_reads.is_none()
            && self.message_selection.is_none()
            && self.check_stop().is_ok()
    }

    /// Resume the canonical prefix and offer fresh work past it. Already projected members
    /// stay pending there, regardless of whether their provider replies have arrived.
    fn resume_items(
        &mut self,
        items: &[Value],
        body: NodeId,
        every: Every,
        env: &mut Vec<Value>,
        prefix: &mut FoldPrefix,
        admissions: &dyn FoldAdmissions,
    ) -> K {
        let mut fold = ItemFold::new(every);
        let mut index = if self.unsettled {
            0
        } else {
            self.rank = self.rank.max(prefix.rank);
            if prefix.ledger.asked {
                self.note_ask();
                self.read_call(prefix.ledger.answered);
            }
            self.record_drops(prefix.ledger.chars_dropped);
            prefix.next
        };
        while let Some(item) = items.get(index) {
            self.admission_member(index);
            let ahead = self.unsettled;
            let wait = self.held(Level::Paid);
            let checkpoint = if ahead {
                match admissions.speculative_member(&self.admission_scopes) {
                    SpeculativeMember::Blocked => return K::Pending(wait),
                    SpeculativeMember::Retained(end) => {
                        self.note_ask();
                        self.rank = self.rank.max(Cost::Paid);
                        fold.wait(wait);
                        index = end as usize;
                        continue;
                    }
                    SpeculativeMember::Walk(checkpoint) => checkpoint,
                }
            } else {
                None
            };
            let outer = std::mem::replace(&mut self.rank, Cost::Pure);
            let asks = self.asks;
            let spare_walks = self.spare_walks;
            let retaining = self.retaining_speculation;
            self.retaining_speculation |= checkpoint.is_some();
            let (k, ledger) = if !ahead && prefix.next == index {
                self.measured(|run| run.item_truth(None, body, every, index, item, env))
            } else {
                (
                    self.item_truth(None, body, every, index, item, env),
                    Ledger::default(),
                )
            };
            self.retaining_speculation = retaining;
            let rank = self.rank;
            self.rank = outer.max(rank);
            if ahead {
                if let Some(at) = checkpoint
                    && matches!(k, K::Pending(class) if class == wait)
                    && self.asks != asks
                    && rank == Cost::Paid
                {
                    admissions.retain_member(&self.admission_scopes, at);
                }
                fold.wait(match k {
                    K::Pending(class) => class,
                    _ => wait,
                });
            } else {
                if prefix.next == index
                    && self.spare_walks == spare_walks
                    && !self.unsettled
                    && matches!((&k, every), (K::F, Every::Any) | (K::T, Every::All))
                    && admissions.at_settled_prefix()
                {
                    prefix.next += 1;
                    prefix.rank = prefix.rank.max(rank);
                    prefix.ledger.asked |= ledger.asked;
                    prefix.ledger.answered.merge(ledger.answered);
                    prefix.ledger.chars_dropped += ledger.chars_dropped;
                }
                if let Some(decided) = fold.add(k) {
                    if rank == Cost::Paid
                        && let Some(wait) =
                            self.spare_items(items, (index, rank), None, body, every, env)
                    {
                        return K::Pending(wait);
                    }
                    return decided;
                }
            }
            index += 1;
        }
        fold.finish()
    }
}
