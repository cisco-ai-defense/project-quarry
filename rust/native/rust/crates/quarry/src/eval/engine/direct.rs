// Copyright 2026 Cisco Systems, Inc. and its affiliates
// SPDX-License-Identifier: Apache-2.0

//! Typed model reads on the ordinary binding scheduler.

use crate::foundation::failure_type::FailureType;
use std::sync::Arc;

use serde_json::Value as Wire;
use serde_json::json;

use super::{
    Evaluation, Fault, Int, NodeId, Op, RuleResult, Run, Surface, Text, Truth, Value, chat_of,
    search_scope,
};
use smallvec::{SmallVec, smallvec};

use crate::engine::api::DirectRead;
use crate::eval::span::Ids;
use crate::foundation::ir::INPUT_TOKENS;
use crate::foundation::ir::SPLIT;
use crate::foundation::scheduling::Level;
use crate::services::direct::{DirectAnswer, DirectRequest};
use crate::services::value::Place;
use crate::tokens::split::Read;

const SCORE: &str = "compiler_form:model.score";
const CLASSIFY: &str = "compiler_form:model.classify";
const SPANS: &str = "compiler_form:model.spans";
const COMPLETE: &str = "compiler_form:model.complete";

impl Evaluation<'_> {
    pub(crate) fn direct_round(
        &mut self,
        direct: &DirectRead<'_>,
    ) -> Option<Result<RuleResult, Fault>> {
        let _searches = search_scope(&self.run.watch);
        self.run.clear_pass_memo();
        self.run.ceiling = Level::MAX;
        self.run.unsettled = false;
        self.run.finder_pending = false;
        self.run.finder_discovery = None;
        let root = self.run.policy.lowered()[self.rule].condition;
        let answer = self.run.read_direct(self.rule, root, direct);
        match answer {
            Err(fault) if fault.is_pending() => None,
            Err(fault) => Some(Err(fault)),
            Ok(answer) => {
                self.run.effects.finish_finder_reads();
                let _ = direct.answer.set(answer);
                Some(Ok(RuleResult {
                    verdict: Truth::True,
                    witness: Vec::new(),
                    captured: None,
                    budget: None,
                    output: None,
                    empty_collection: false,
                    evidence: None,
                    decision: None,
                    trace: None,
                    children: None,
                }))
            }
        }
    }
}

impl Run<'_> {
    fn read_direct(
        &mut self,
        rule: usize,
        root: NodeId,
        direct: &DirectRead<'_>,
    ) -> Result<DirectAnswer, Fault> {
        self.check_stop()?;
        let ir = self.policy.ir();
        let mut pending = vec![root];
        let (id, alias, op) = loop {
            let id = pending.pop().ok_or_else(|| {
                Fault::error(FailureType::Internal, "direct model plan has no model read")
            })?;
            let node = ir.node(id);
            if let Op::Model { alias, operation } = &node.op {
                break (id, alias, *operation);
            }
            pending.extend(node.children.iter().copied());
        };
        let arguments = self.direct_arguments(op, direct.request)?;
        if op == SCORE {
            self.score_notes.get_or_insert_with(Default::default);
        }
        let value = if self.computes(alias, op) {
            self.token_operation_with_arguments(id, Read::All, &arguments)?
        } else {
            self.effect_with_arguments(id, arguments, &[])?
        };
        match (op, value) {
            (CLASSIFY, Value::Null) if direct.classifier.get().is_some() => Ok(Wire::Null),
            (CLASSIFY, Value::List(chunks)) if direct.request.raw_classifier => {
                let chunks = chunks.iter().map(|chunk| {
                    let Value::List(probabilities) = chunk else {
                        return Err(Fault::error(FailureType::InvalidOutput, "invalid classification chunk"));
                    };
                    let probabilities = probabilities.iter().map(|value| {
                        match value {
                            Value::Float(number) if (0.0..=1.0).contains(number) => Ok(*number),
                            _ => Err(Fault::error(FailureType::InvalidOutput, "invalid classification probability")),
                        }
                    }).collect::<Result<Vec<_>, _>>()?;
                    Ok(json!({"probabilities": probabilities}))
                }).collect::<Result<Vec<_>, _>>()?;
                Ok(json!({"chunks": chunks}))
            }
            (SCORE | CLASSIFY, Value::Float(number)) => {
                let note = self.score_note(id, &[]);
                Ok(json!({"score": number, "reason": note.as_ref().and_then(|note| note.reason.as_deref())}))
            }
            (COUNT, Value::Int(Int::Small(number))) => Ok(json!(number)),
            (SPANS, value @ Value::List(_)) => self.direct_spans(rule, id, &value),
            (COMPLETE, Value::Json(json, _)) => {
                return Ok(DirectAnswer::Completion(json));
            }
            (SPLIT, Value::List(chunks)) => {
                let chunks = chunks.iter().map(|chunk| self.direct_chunk(chunk)).collect::<Result<Vec<_>, _>>()?;
                Ok(Wire::Array(chunks))
            }
            (_, Value::Refused(refusal)) => return Ok(DirectAnswer::Refusal(refusal)),
            (_, Value::Missing | Value::Null) => Err(Fault::invalid_input("model input is empty")),
            _ => Err(Fault::error(FailureType::InvalidOutput, "model returned an unexpected value")),
        }.map(DirectAnswer::Value)
    }

    fn direct_spans(&self, rule: usize, id: NodeId, value: &Value) -> Result<Wire, Fault> {
        let chat = chat_of(self.input)?;
        let collection = self.collect_value(rule, id, value)?;
        let mut wire = collection.to_json(&mut Ids::default());
        let items = wire["items"]
            .as_array_mut()
            .expect("a collection has items");
        for (item, span) in items.iter_mut().zip(&collection.items) {
            self.check_stop()?;
            for (field, position) in [
                ("message_index", span.position),
                ("end_message_index", span.end_position),
            ] {
                if let Ok(index) = chat
                    .messages
                    .binary_search_by_key(&position, |message| message.event)
                {
                    item["value"][field] = json!(index);
                }
            }
        }
        Ok(wire)
    }

    fn direct_arguments(
        &self,
        op: &str,
        direct: &DirectRequest,
    ) -> Result<SmallVec<[Value; 2]>, Fault> {
        let messages = self.view(Surface::Messages)?;
        let select = |indexes: &[usize]| -> Result<Value, Fault> {
            let selected = indexes
                .iter()
                .map(|&index| {
                    messages.get(index).cloned().ok_or_else(|| {
                        Fault::invalid_input("model selection is outside its conversation")
                    })
                })
                .collect::<Result<Arc<[Value]>, _>>()?;
            Ok(Value::List(selected))
        };
        let input = match direct.selection.as_deref() {
            Some(indexes) => select(indexes)?,
            None => Value::List(Arc::clone(&messages)),
        };
        let tools = || {
            if direct.tools {
                self.surface(Surface::Tools)
            } else {
                Ok(Value::Null)
            }
        };
        Ok(match op {
            SCORE => {
                let constitution = direct
                    .constitution
                    .as_deref()
                    .ok_or_else(|| Fault::invalid_input("a score requires a constitution"))?;
                smallvec![input, Value::Text(Text::built(constitution)), tools()?]
            }
            CLASSIFY | COMPLETE | COUNT => smallvec![input, tools()?],
            SPANS => {
                let threshold = direct
                    .threshold
                    .filter(|n| (0.0..=1.0).contains(n))
                    .ok_or_else(|| {
                        Fault::invalid_input("span threshold must be finite and between 0 and 1")
                    })?;
                smallvec![input, Value::Float(threshold)]
            }
            SPLIT => {
                let (limit, overlap) = direct
                    .split
                    .filter(|&(limit, overlap)| limit > 0 && overlap >= 0)
                    .ok_or_else(|| Fault::invalid_input("invalid split token limit or overlap"))?;
                let context = if direct.context.is_empty() {
                    Value::Null
                } else {
                    select(&direct.context)?
                };
                smallvec![
                    input,
                    Value::Int(Int::Small(limit)),
                    Value::Int(Int::Small(overlap)),
                    context,
                    Value::Text(Text::built("start")),
                    Value::Null,
                ]
            }
            _ => {
                return Err(Fault::error(
                    FailureType::Unsupported,
                    "unsupported direct model operation",
                ));
            }
        })
    }

    fn direct_chunk(&self, chunk: &Value) -> Result<Wire, Fault> {
        let (owners, messages) = self.wire(chunk, true, false, None)?;
        let items = owners
            .iter()
            .zip(&messages)
            .map(|(owner, wire)| match owner {
                Value::Message(index) => Ok(json!({"index": index})),
                Value::Built(message) => {
                    let Some(Place::Message(index)) = &message.home else {
                        return Err(Fault::error(
                            FailureType::InvalidOutput,
                            "split message has no source",
                        ));
                    };
                    let text = &message.content(None)?.text;
                    let start = match &text.place {
                        Place::Made(made) => {
                            made.derived.runs.first().map_or(0, |run| run.source_start)
                        }
                        _ => 0,
                    };
                    let wire = serde_json::to_value(wire).map_err(|_| {
                        Fault::error(FailureType::InvalidOutput, "invalid split message")
                    })?;
                    Ok(json!({"index": index, "start": start, "message": wire}))
                }
                _ => Err(Fault::error(
                    FailureType::InvalidOutput,
                    "split returned a non-message value",
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Wire::Array(items))
    }
}

const COUNT: &str = INPUT_TOKENS;
