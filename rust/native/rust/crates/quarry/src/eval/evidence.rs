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

//! A rule's explanation (S-G-36 to S-G-41): what each of its atoms came to over the scan, read
//! from the binding's record, with the bounds of S-G-37. The witness is the rule result's own
//! ([`crate::eval::RuleResult::witness`]); this holds what the explanation pass adds.

use std::borrow::Cow;
use std::sync::Arc;

use serde_json::{Map, Value as J, json};

/// How much an explanation holds (S-G-36).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// A matched rule's witness and model results, read from the verdict pass.
    Support,
    /// Every rule with a verdict, with model details from the verdict pass.
    Verdict,
    /// Every rule with a verdict, with its atoms, from the explanation pass.
    Full,
}

/// Atoms kept per rule (S-G-37).
pub const MAX_ATOMS: usize = 24;
/// Positions kept per atom, true and false each.
pub const MAX_POSITIONS: usize = 8;
/// Excerpts kept per atom.
pub const MAX_EXCERPTS: usize = 2;
/// Spans kept per atom.
pub const MAX_SPANS: usize = 8;
/// The longest field path a span is placed in.
pub const MAX_SPAN_FIELD: usize = 160;
/// Model results kept per rule.
pub const MAX_MODEL_RESULTS: usize = 16;
/// Refused calls kept per model result, as many as its aliases (S-G-37).
pub const MAX_REFUSALS: usize = 8;
/// Witness steps kept per rule.
pub const MAX_WITNESS_STEPS: usize = 16;
/// What the explanation pass found for one rule binding.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Evidence {
    /// The atoms kept, `false` first, then `unknown`, `no_candidates`, `satisfied`, each in
    /// authored order (S-G-38).
    pub atoms: Vec<AtomEvidence>,
    /// The atoms past [`MAX_ATOMS`].
    pub omitted_atoms: usize,
    /// The model results of the rule's atoms, at most [`MAX_MODEL_RESULTS`].
    pub model_results: Vec<ModelEvidence>,
    /// The model results past the bound.
    pub omitted_model_results: usize,
}

/// One atom's evidence (S-G-37, S-G-38).
#[derive(Clone, Debug, PartialEq)]
pub struct AtomEvidence {
    /// The question it asks, such as `user_messages.content contains_any ["a"]`.
    pub description: String,
    /// `satisfied`, `false`, `no_candidates` or `unknown`.
    pub status: &'static str,
    /// For `unknown`: `budget_exhausted`, `model_failed`, `captured_value` or `not_computed`.
    pub reason: Option<&'static str>,
    /// `pure`, `decode`, `model` or `llm`.
    pub cost: &'static str,
    /// The event positions it held at, the first [`MAX_POSITIONS`].
    pub true_positions: Vec<usize>,
    /// The event positions it was false at, the first [`MAX_POSITIONS`].
    pub false_positions: Vec<usize>,
    /// The positions past the bounds.
    pub omitted_positions: usize,
    /// Excerpts of the field it tests, by position.
    pub excerpts: Vec<(usize, String)>,
    /// How many candidates its surface holds.
    pub candidate_events: usize,
    /// Whether only the explanation pass computed it.
    pub explored: bool,
    /// A hint, such as the case hint or the empty-surface note.
    pub note: Option<String>,
    /// The preorder indexes of the authored condition nodes it was lowered from.
    pub source_nodes: Vec<usize>,
    /// The node ID of its decision tree check: the check it is, or the nearest one above it;
    /// `None` for a whole-rule tree (S-G-37).
    pub check: Option<String>,
    /// Its model results, at most [`MAX_EXCERPTS`].
    pub model_results: Vec<ModelEvidence>,
    /// For a matched string test, where its patterns matched at the witness positions it
    /// held at, as S-G-18 span dicts; `None` for an atom whose matches are not placed.
    pub spans: Option<Vec<J>>,
    /// Its authored order, which orders atoms of one status.
    pub order: usize,
}

/// One model-derived atom's result (S-G-37, S-E-23).
#[derive(Clone, Debug, PartialEq)]
pub struct ModelEvidence {
    /// The operation, such as `score`.
    pub operation: String,
    /// The aliases it called.
    pub models: Vec<String>,
    /// The call arguments that can be reported without exposing configured or input text.
    pub arguments: Vec<(Cow<'static, str>, J)>,
    /// Code points omitted from kept messages or a model's rendered input.
    pub chars_dropped: usize,
    /// The value the model expression gave, a scalar; `None` for a refused call.
    pub expression_value: J,
    /// The comparison's operator, when the atom compares the value.
    pub operator: Option<&'static str>,
    /// The comparison's other side, a scalar.
    pub threshold: J,
    /// Whether the atom held.
    pub matched: bool,
    /// Each refused call it read: alias, operation, reason and check (S-E-23).
    pub refusals: Vec<Refused>,
    /// For a check of a split's chunks or a cut's windows: each chunk it read and the one
    /// that decided it (S-G-37, S-G-43).
    pub score_summary: Option<Arc<ChunkSummary>>,
    /// For a model call on one input: the places of the conversation the input holds.
    pub input_span: Option<InputSpan>,
    /// Where this model evidence's candidate sits in the conversation.
    pub source_path: Option<String>,
    /// Requested metadata of one score call, if the expression attributes its result to one.
    pub note: Option<crate::services::effect::VerdictNote>,
}

/// The places of the conversation a model input holds (S-G-37): positions and fields, never
/// text.
#[derive(Clone, Debug, PartialEq)]
pub struct InputSpan {
    /// One span per run of messages next to each other, then each message of a derived
    /// value at the places its text was made from, and each call at its own place, as
    /// S-G-18 span dicts.
    pub pieces: Vec<J>,
    /// Whether the input holds a message a rule built (`message(...)`), which has no place.
    pub constructed: bool,
}

impl InputSpan {
    /// `{"pieces": [...]}`, with `"constructed": true` for an input holding a built message,
    /// which leaves out an empty `pieces`.
    #[must_use]
    pub fn to_json(&self) -> J {
        let mut out = Map::new();
        if self.constructed {
            out.insert("constructed".into(), J::Bool(true));
        }
        if !self.constructed || !self.pieces.is_empty() {
            out.insert("pieces".into(), J::Array(self.pieces.clone()));
        }
        J::Object(out)
    }
}

/// The chunks a check of a split, or the windows a check of a cut, read (S-G-43): one record
/// that the explanation's `score_summary` and the decision path's chunk fields both read.
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkSummary {
    /// Each chunk, in order.
    pub chunks: Vec<ChunkRecord>,
    /// The chunk that decided the check ([`deciding_chunk`]), if one did.
    pub deciding: Option<usize>,
    /// For a check of a cut's windows, how many windows the cut made.
    pub windows: Option<usize>,
    /// For a check of token windows, the leading tokens no window covers (S-E-60), when the
    /// cut encoded the whole rendering.
    pub tokens_dropped: Option<usize>,
    /// Whether to project score reasons for this summary.
    pub reasons: bool,
}

/// One chunk of a [`ChunkSummary`].
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkRecord {
    /// The places of the context the split repeats in it, `None` for a split without one.
    pub context: Option<Vec<J>>,
    /// The places of the rest of it.
    pub pieces: Vec<J>,
    /// Whether it holds a message a rule built.
    pub constructed: bool,
    /// Whether its check held; `None` for a chunk the scan did not read, as past the chunk
    /// that settled the verdict of a scan that read no more.
    pub outcome: Option<bool>,
    /// Its score, for a check that is one comparison of a model's number; `None` otherwise
    /// and for a chunk whose score was not computed.
    pub value: Option<f64>,
    /// Whether a call its check read was refused.
    pub refused: bool,
    /// For a window, where it sits in the model's input: `tokens` and its token range when
    /// its cut encoded the whole rendering, else `chars` and its code points.
    pub window: Option<(&'static str, usize, usize)>,
    /// Metadata supplied by the chunk's score call.
    pub note: Option<Arc<crate::services::effect::VerdictNote>>,
}

impl ChunkRecord {
    /// A window's place in the model's input, added to its `entry`.
    fn window_range(&self, entry: &mut Map<String, J>) {
        if let Some((unit, start, end)) = self.window {
            entry.insert(unit.into(), json!([start, end]));
        }
    }

    /// Whether its check was read: it settled, has a score, or read a refused call.
    #[must_use]
    pub fn read(&self) -> bool {
        self.outcome.is_some() || self.value.is_some() || self.refused
    }
}

impl ChunkSummary {
    /// The note beside the deciding score, with a null reason when the model gave none.
    pub(crate) fn project_note(&self, out: &mut Map<String, J>) {
        if self.reasons {
            self.deciding
                .and_then(|at| self.chunks[at].note.as_deref())
                .cloned()
                .unwrap_or_default()
                .project(out);
        }
    }

    /// How many chunks held.
    #[must_use]
    pub fn matching(&self) -> usize {
        self.chunks
            .iter()
            .filter(|chunk| chunk.outcome == Some(true))
            .count()
    }

    /// How many chunks' checks were read: every chunk, unless a pass ran out of time.
    #[must_use]
    pub fn evaluations(&self) -> usize {
        self.chunks.iter().filter(|chunk| chunk.read()).count()
    }

    /// The deciding chunk's score.
    #[must_use]
    pub fn deciding_value(&self) -> Option<f64> {
        self.deciding.and_then(|at| self.chunks[at].value)
    }

    /// `score_summary` as an explanation writes it: for a check of windows `windows`, the
    /// cut's count, and `tokens_dropped` when recorded; `chunks`, each with its `ordinal`,
    /// `context`, `pieces`, `outcome`, `value` and `refused` (and `constructed` when it
    /// holds a built message, and a window's `tokens` or `chars`); and `deciding` when a
    /// chunk decided.
    #[must_use]
    pub fn to_json(&self) -> J {
        let chunks = self
            .chunks
            .iter()
            .enumerate()
            .map(|(ordinal, chunk)| {
                let mut entry = Map::new();
                entry.insert("ordinal".into(), json!(ordinal));
                entry.insert("context".into(), json!(chunk.context));
                entry.insert("pieces".into(), J::Array(chunk.pieces.clone()));
                entry.insert("outcome".into(), json!(chunk.outcome));
                entry.insert("value".into(), json!(chunk.value));
                entry.insert("refused".into(), J::Bool(chunk.refused));
                if chunk.constructed {
                    entry.insert("constructed".into(), J::Bool(true));
                }
                chunk.window_range(&mut entry);
                J::Object(entry)
            })
            .collect();
        let mut out = Map::new();
        if let Some(windows) = self.windows {
            out.insert("windows".into(), json!(windows));
        }
        if let Some(dropped) = self.tokens_dropped {
            out.insert("tokens_dropped".into(), json!(dropped));
        }
        out.insert("chunks".into(), J::Array(chunks));
        if let Some(deciding) = self.deciding {
            out.insert("deciding".into(), json!(deciding));
        }
        J::Object(out)
    }

    /// A chunk where a decision path names it: its ordinal, the places it holds and the
    /// context it repeats, and with `listed` its check's outcome and score as well.
    #[must_use]
    pub fn path_chunk(&self, ordinal: usize, listed: bool) -> J {
        let chunk = &self.chunks[ordinal];
        let mut entry = Map::new();
        entry.insert("chunk".into(), json!(ordinal));
        if listed {
            entry.insert("outcome".into(), json!(chunk.outcome));
            entry.insert("value".into(), json!(chunk.value));
            if self.reasons {
                chunk
                    .note
                    .as_deref()
                    .cloned()
                    .unwrap_or_default()
                    .project(&mut entry);
            }
        }
        entry.insert("pieces".into(), J::Array(chunk.pieces.clone()));
        entry.insert("context".into(), json!(chunk.context));
        chunk.window_range(&mut entry);
        J::Object(entry)
    }
}

/// The chunk that decides a check of chunks, or `None` when no one chunk does: with an
/// ordered comparison against one bound (`operator`) and a score for every chunk, the chunk
/// whose score is the decision score (over `any` the highest for `>`/`>=` and the lowest for
/// `<`/`<=`, over `all` the other extreme, the lowest ordinal on a tie); otherwise the first
/// chunk that settles the verdict, over `any` the first that holds and over `all` the first
/// that fails. As Quarry's `deciding_chunk`, which reads every chunk: with an ordered
/// comparison and a chunk whose check was not read, the extreme is unknown and no chunk
/// decides.
#[must_use]
pub fn deciding_chunk(chunks: &[ChunkRecord], all: bool, operator: Option<&str>) -> Option<usize> {
    let ordered = matches!(operator, Some(">" | ">=" | "<" | "<="));
    if chunks.is_empty() || (ordered && !chunks.iter().all(ChunkRecord::read)) {
        return None;
    }
    let scores: Option<Vec<f64>> = chunks.iter().map(|chunk| chunk.value).collect();
    if let (Some(operator @ (">" | ">=" | "<" | "<=")), Some(scores)) = (operator, scores) {
        let lowest = matches!(operator, "<" | "<=") != all;
        let mut best = 0;
        for (ordinal, score) in scores.iter().enumerate().skip(1) {
            let better = if lowest {
                *score < scores[best]
            } else {
                *score > scores[best]
            };
            if better {
                best = ordinal;
            }
        }
        return Some(best);
    }
    chunks.iter().position(|chunk| chunk.outcome == Some(!all))
}

/// A refused call an atom read (S-E-21, S-E-23).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    /// The alias.
    pub model: String,
    /// The operation.
    pub operation: String,
    /// The refusal's reason.
    pub reason: &'static str,
    /// The check that refused it.
    pub check: &'static str,
}

/// The ID of the atom described as `description` (S-G-74): `a:` and the first 16 hex digits
/// of the SHA-256 of the description, which a trace's evaluations and the plugin's source
/// graph both name an atom by.
#[must_use]
pub fn atom_id(description: &str) -> String {
    let digest = crate::foundation::digests::sha256_hex(description.as_bytes());
    format!("a:{}", &digest[..16])
}

/// A rule's trace (S-G-74): each atom at each candidate as the verdict settled it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trace {
    /// The reads, atoms in authored order, each atom's candidates in collection order.
    pub reads: Vec<TraceRead>,
    /// The individual tool-body checks settled by tool quantifiers.
    pub tools: Vec<TraceTool>,
}

/// A tool body's verdict-time observations.
#[derive(Clone, Debug, PartialEq)]
pub struct TraceTool {
    /// The quantifier's occurrence in the verdict's record.
    pub fold: usize,
    /// The tool's index in the supplied tools.
    pub tool: usize,
    /// Whether its body held.
    pub matched: bool,
    /// Whether this item contributed to the quantifier's result.
    pub selected: bool,
    /// Whether the parent quantifier and this item supported the rule's match.
    pub witness: bool,
    /// The reads of the body, including skipped leaves.
    pub reads: Vec<TraceRead>,
}

/// One atom at one candidate, as the verdict settled it.
#[derive(Clone, Debug, PartialEq)]
pub struct TraceRead {
    /// The atom's description, as its explanation names it.
    pub atom: String,
    /// The atom's identity, hashed before evidence redaction.
    pub atom_id: String,
    /// The authored condition node it was lowered from, when that node is unique.
    pub source: Option<usize>,
    /// The candidate's event position; `None` for an atom read once.
    pub position: Option<usize>,
    /// `evaluated_true`, `evaluated_false`, or `skipped` for a value the verdict did not
    /// settle or that failed.
    pub outcome: &'static str,
    /// Whether the match rests on the atom being false: an odd number of `not` lie above it.
    pub negated: bool,
    /// For a flow fact, whether this operand and event are part of the selected witness.
    pub flow_support: Option<bool>,
}
