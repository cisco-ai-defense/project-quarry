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

//! A rule's decision tree (S-G-42) and a scan's path through it (S-G-43).
//!
//! The checks of a rule are the operands of the `and`, `or` and `not` its condition is built
//! from. The tree keeps its own canonical check order. The tree is the reduced decision diagram of
//! the condition over its checks: a check reached with two continuations is two steps, keyed
//! `<id>` then `<id>~<n>` in breadth-first order. A condition with more than [`crate::load::decision::MAX_CHECKS`]
//! checks, or whose value no check decides, is one whole-rule node. A rule with `collect:` passes
//! through a `collect` step on the way to `match`.
//!
//! Node IDs are `t:` plus the SHA-256 of the check's semantic identity (its IR, a declared
//! string by its patterns, a linked rule by its name and identity) and the identities of the
//! models, texts and transforms it reads, so they do not depend on node numbering or on
//! where a model is served. The tree is built once per loaded policy and rule (PM-115).

use std::collections::BTreeSet;
use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Map;
use serde_json::Value as J;
use serde_json::json;
use smallvec::SmallVec;

use crate::eval::evidence::ChunkSummary;
use crate::eval::evidence::InputSpan;
use crate::foundation::fault::Fault;
use crate::load::Policy;
use crate::load::decision::COLLECT;
use crate::load::decision::DecisionShape;
use crate::load::decision::Form;
use crate::load::decision::MATCH;
use crate::load::decision::NO_MATCH;
use crate::load::decision::Resources;
use crate::load::decision::chunk_check;

/// A walk from one step: the settled checks it read, each as its step's key and its check,
/// and the key of the step it ends at, or `None` when it stops at an unsettled check.
type Walked<'a> = (SmallVec<[(&'a str, usize); 4]>, Option<&'a str>);

/// A compiled decision shape with this engine's path traversal policy.
#[derive(Clone, Debug)]
pub struct DecisionTree {
    shape: DecisionShape,
    has_chunk_checks: bool,
    has_check_details: bool,
}

/// What a scan settled each check of a rule's tree to.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionReads {
    /// After the verdict.
    pub checks: Vec<CheckRead>,
    /// For an explored path, after the explanation pass.
    pub explored: Option<Vec<CheckRead>>,
}

/// Reached checks that need optional work, grouped by deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChunkWork {
    Window,
    Split,
}

/// What a scan settled one check to.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckRead {
    /// Whether the scan settled it: a check the verdict did not need and that would call a
    /// model is not settled.
    pub settled: bool,
    /// Its outcome, `None` for a check that failed or stopped.
    pub outcome: Option<bool>,
    /// How long it took to settle, in milliseconds, its calls included; `None` for a check
    /// no pass computed.
    pub duration_ms: Option<f64>,
    /// Whether Quarry's result cache or another request answered every model call it read.
    pub cache_hit: Option<bool>,
    /// A fault that prevented projection of this settled check's details.
    pub error: Option<Fault>,
    /// Whether the conversation was selected for exploration.
    pub(crate) explored: bool,
    /// A reached check still needs chunk reads or window placement.
    pub(crate) needs_chunks: Option<ChunkWork>,
    /// Completion stopped before the last chunk. The settled prefix is still valid.
    pub cutoff: bool,
    /// Code points dropped by the model input reads that settled this check.
    pub(crate) chars_dropped: usize,
    /// A score or number check's compared value, and the bound it was compared with.
    pub value: Option<(J, J)>,
    /// For a check of a split's chunks, the chunks it read.
    pub split: Option<Arc<ChunkSummary>>,
    /// For a score check of one input, where the input sits in the conversation.
    pub input: Option<InputSpan>,
    /// Requested metadata of the score of one input.
    pub note: Option<crate::services::effect::VerdictNote>,
}

impl CheckRead {
    /// A check the scan has not settled.
    pub(crate) fn unsettled() -> Self {
        Self {
            settled: false,
            outcome: None,
            duration_ms: None,
            cache_hit: None,
            error: None,
            explored: false,
            needs_chunks: None,
            cutoff: false,
            chars_dropped: 0,
            value: None,
            split: None,
            input: None,
            note: None,
        }
    }
}

/// `seconds` in milliseconds to 3 places, as Quarry rounds them.
#[must_use]
pub fn millis(seconds: f64) -> f64 {
    (seconds * 1_000_000.0).round() / 1000.0
}

impl DecisionTree {
    pub(crate) fn has_chunk_checks(&self) -> bool {
        self.has_chunk_checks
    }

    /// Whether projecting a settled check can read values or chunk details.
    pub(crate) fn has_check_details(&self) -> bool {
        self.has_check_details
    }

    /// The tree of declaration `rule` of `policy` under `resources`.
    #[must_use]
    pub fn build(policy: &Policy, rule: usize, resources: &Resources) -> Self {
        let shape = DecisionShape::build(policy, rule, resources);
        let ir = policy.ir();
        let has_chunk_checks = shape
            .checks
            .iter()
            .any(|check| chunk_check(ir, check.node).is_some());
        let has_check_details = has_chunk_checks
            || shape
                .checks
                .iter()
                .any(|check| !matches!(check.form, Form::Check));
        Self {
            shape,
            has_chunk_checks,
            has_check_details,
        }
    }

    /// The compiler's decision identities and report.
    #[must_use]
    pub fn shape(&self) -> &DecisionShape {
        &self.shape
    }

    /// The path of a scan through the tree (S-G-43) without the keys the host adds
    /// (`parameter_digest`, `conversation_sha256`, `exploration`): `tree_sha256`,
    /// `config_sha256`, `leaf` and `path`, and, for an explored scan, `off_path` and
    /// `failed`. `reads` holds the verdict's read of each check, `explored` the reads after
    /// the explanation pass; `matched` is the verdict, `rule_seconds` the rule's time. A
    /// step of a check of chunks lists every chunk when the scan is `explained`, and an
    /// explored check always does.
    #[must_use]
    pub fn path(
        &self,
        reads: &[CheckRead],
        explored: Option<&[CheckRead]>,
        matched: Option<bool>,
        rule_seconds: Option<f64>,
        explained: bool,
    ) -> J {
        let mut path = Vec::new();
        let mut on_path = BTreeSet::new();
        if self.shape.checks.is_empty() {
            if let Some(matched) = matched {
                let mut entry = Map::new();
                entry.insert("node".into(), J::from(self.shape.root.clone()));
                entry.insert("outcome".into(), J::Bool(matched));
                if let Some(seconds) = rule_seconds {
                    entry.insert("duration_ms".into(), json!(millis(seconds)));
                }
                if let Some(hit) = reads.first().and_then(|read| read.cache_hit) {
                    entry.insert("cache_hit".into(), J::Bool(hit));
                }
                path.push(J::Object(entry));
            }
        } else {
            let decided = matched.is_some();
            let (walked, end) = self.walk(&self.shape.root, reads, decided, &mut HashMap::new());
            for (key, check) in walked {
                if explored.is_some() {
                    on_path.insert(check);
                }
                path.push(self.entry(key, check, &reads[check], explained));
            }
            // The collect step: the condition held, and the collection decided.
            let collected = end.is_some_and(|end| {
                self.shape
                    .steps
                    .iter()
                    .any(|step| step.key == end && step.check.is_none())
            });
            if collected && matched.is_some() {
                path.push(json!({"node": COLLECT, "outcome": matched}));
            }
        }
        let leaf = match matched {
            None => J::Null,
            Some(true) => J::from(MATCH),
            Some(false) => J::from(NO_MATCH),
        };
        let mut report = json!({
            "tree_sha256": self.shape.tree_sha256,
            "config_sha256": self.shape.config_sha256,
            "leaf": leaf,
            "path": path,
        });
        if let Some(explored) = explored {
            let mut off_path = Vec::new();
            let mut failed = Vec::new();
            for at in self.stepped() {
                let read = &explored[at];
                if on_path.contains(&at) || !read.settled {
                    continue;
                }
                if read.outcome.is_none() {
                    failed.push(J::from(self.shape.checks[at].id.clone()));
                } else {
                    off_path.push(self.entry(&self.shape.checks[at].id, at, read, true));
                }
            }
            report["off_path"] = J::Array(off_path);
            report["failed"] = J::Array(failed);
        }
        report
    }

    /// The checks in the scan's walk, in walk order.
    pub(crate) fn reached(&self, reads: &[CheckRead], decided: bool) -> SmallVec<[usize; 4]> {
        self.walk(&self.shape.root, reads, decided, &mut HashMap::new())
            .0
            .into_iter()
            .map(|(_, check)| check)
            .collect()
    }

    /// The checks the tree's steps name, each once, in step order.
    pub(crate) fn stepped(&self) -> impl Iterator<Item = usize> + '_ {
        let mut seen = BTreeSet::new();
        self.shape
            .steps
            .iter()
            .filter_map(|step| step.check)
            .filter(move |check| seen.insert(*check))
    }

    /// The walk from step `key`: each check it reads with its step's key, and the leaf or the
    /// collect step it ends at, `None` when it ends at a check the scan did not settle. The
    /// walk follows each check the scan settled, with or without a verdict; a check that
    /// failed or stopped (outcome None) leads on along its false edge, as Quarry's walk
    /// does. With a decided verdict, the walk passes
    /// over a check the scan did not settle, or one that failed, when both of its edges end
    /// at the same place, since the checks the scan settled decided the verdict without it:
    /// it goes on along the edge whose walk reads a check, the false one when both do, so a
    /// check settled by cheaper work before an earlier check, and the check that decided
    /// beside a failed one, are on the path (S-B-10, S-G-43).
    fn walk<'a>(
        &'a self,
        key: &'a str,
        reads: &[CheckRead],
        decided: bool,
        memo: &mut HashMap<&'a str, Walked<'a>>,
    ) -> Walked<'a> {
        let mut walked = SmallVec::new();
        let mut at = key;
        let end = loop {
            let Some(step) = self.shape.steps.iter().find(|step| step.key == at) else {
                break Some(at);
            };
            let Some(check) = step.check else {
                break Some(at);
            };
            let read = reads.get(check).filter(|read| read.settled);
            if read.is_some() {
                walked.push((step.key.as_str(), check));
            }
            let outcome = read.map(|read| read.outcome);
            // A check settled true or false, or one that failed in a rule whose walk may not
            // pass over it, leads on along its edge.
            if let Some(outcome) = outcome
                && (outcome.is_some() || !decided)
            {
                at = if outcome == Some(true) {
                    &step.on_true
                } else {
                    &step.on_false
                };
                continue;
            }
            if !decided {
                break None;
            }
            let high = self.walk_branch(&step.on_true, reads, memo);
            let low = self.walk_branch(&step.on_false, reads, memo);
            if high.1.is_none() || high.1 != low.1 {
                if outcome.is_some() {
                    // A failed check whose edges part leads on along its false edge.
                    at = &step.on_false;
                    continue;
                }
                break None;
            }
            let (rest, end) = if low.0.is_empty() { high } else { low };
            walked.extend(rest);
            break end;
        };
        (walked, end)
    }

    /// Memoizes the continuations tried to prove an unread check converges.
    fn walk_branch<'a>(
        &'a self,
        key: &'a str,
        reads: &[CheckRead],
        memo: &mut HashMap<&'a str, Walked<'a>>,
    ) -> Walked<'a> {
        if let Some(walked) = memo.get(key) {
            return walked.clone();
        }
        let walked = self.walk(key, reads, true, memo);
        memo.insert(key, walked.clone());
        walked
    }

    fn entry(&self, key: &str, check: usize, read: &CheckRead, chunks: bool) -> J {
        let mut entry = Map::new();
        entry.insert("node".into(), J::from(key));
        entry.insert("outcome".into(), read.outcome.map_or(J::Null, J::Bool));
        if let Some(ms) = read.duration_ms {
            entry.insert("duration_ms".into(), json!(ms));
        }
        if let Some(hit) = read.cache_hit {
            entry.insert("cache_hit".into(), J::Bool(hit));
        }
        if read.outcome.is_none() {
            return J::Object(entry);
        }
        if read.cutoff {
            entry.insert("cutoff".into(), J::Bool(true));
        }
        if let Some(fault) = &read.error {
            entry.insert(
                "error".into(),
                json!({"failure_type": fault.failure_type.as_str(), "message": &*fault.message}),
            );
            return J::Object(entry);
        }
        if read.chars_dropped > 0 {
            entry.insert("chars_dropped".into(), json!(read.chars_dropped));
        }
        let chunks = chunks || read.explored;
        match (&self.shape.checks[check].form, &read.value) {
            (
                Form::Score {
                    alias, operator, ..
                },
                Some((value, bound)),
            ) => {
                let value = if read.split.is_some() {
                    value.clone()
                } else {
                    value.as_f64().map_or(J::Null, |value| json!(value))
                };
                let mut score = Map::new();
                score.insert("value".into(), value.clone());
                score.insert("operator".into(), json!(operator));
                score.insert(
                    "threshold".into(),
                    bound.as_f64().map_or(J::Null, |bound| json!(bound)),
                );
                score.insert("model".into(), json!(alias));
                // A check of chunks: its deciding chunk's score, out of the chunks read.
                if let Some(summary) = &read.split {
                    score.insert("evaluations".into(), json!(summary.chunks.len()));
                    split_fields(summary, chunks, &mut score);
                } else {
                    score.insert("evaluations".into(), json!(u8::from(!value.is_null())));
                    if let Some(note) = &read.note {
                        note.project(&mut score);
                    }
                    // The places of the conversation the scored input read, and for an input
                    // the rule built, a mark that it was built.
                    if let Some(input) = &read.input {
                        if input.constructed {
                            score.insert("constructed".into(), J::Bool(true));
                        }
                        if !input.constructed || !input.pieces.is_empty() {
                            score.insert("pieces".into(), J::Array(input.pieces.clone()));
                        }
                    }
                }
                entry.insert("score".into(), J::Object(score));
            }
            (
                Form::Number {
                    operator,
                    threshold,
                    ..
                },
                Some((value, _)),
            ) => {
                entry.insert(
                    "number".into(),
                    json!({"value": value, "operator": operator, "threshold": threshold}),
                );
            }
            (_, _) => {
                // A split whose chunks are read without a score still says which chunks
                // held, and where the deciding one sits in the conversation.
                if let Some(summary) = &read.split {
                    let mut split = Map::new();
                    split.insert("evaluations".into(), json!(summary.chunks.len()));
                    split_fields(summary, chunks, &mut split);
                    entry.insert("split".into(), J::Object(split));
                }
            }
        }
        J::Object(entry)
    }
}

/// What a step of a check of chunks records of them: how many held, the deciding chunk and
/// its places, and with `chunks` every chunk with its outcome and score (S-G-43).
fn split_fields(summary: &ChunkSummary, chunks: bool, out: &mut Map<String, J>) {
    out.insert("matching".into(), json!(summary.matching()));
    summary.project_note(out);
    if let Some(dropped) = summary.tokens_dropped {
        out.insert("tokens_dropped".into(), json!(dropped));
    }
    if let Some(deciding) = summary.deciding {
        out.insert("deciding".into(), summary.path_chunk(deciding, false));
    }
    if chunks {
        out.insert(
            "chunks".into(),
            J::Array(
                (0..summary.chunks.len())
                    .map(|ordinal| summary.path_chunk(ordinal, true))
                    .collect(),
            ),
        );
    }
}
