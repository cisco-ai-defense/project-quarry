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

//! The evaluator's side of derived messages values (`crate::transform`): transforms,
//! `strip`, `replace`, `message(...)` and the concatenation of messages. Each derived value is
//! a messages value (S-A-21), a single message's included.

use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::PoisonError;
use std::sync::atomic::Ordering;

use super::FrameKey;
use super::ItemFold;
use super::K;
use super::Run;
use super::bounds;
use super::chat_of;
use super::items;
use super::position;
use super::spans::CodePoints;
use crate::foundation::fault::Fault;
use crate::foundation::ir::Cost;
use crate::foundation::ir::Every;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::Surface;
use crate::foundation::ir::Ty;
use crate::services::conversation::Chat;
use crate::services::conversation::Role;
use crate::services::json::Json;
use crate::services::value::Text;
use crate::services::value::Value;
use crate::transform::messages::Built;
use crate::transform::messages::Content;
use crate::transform::messages::EditKey;
use crate::transform::messages::LocalEdit;
use crate::transform::messages::MessageEdit;
use crate::transform::messages::Operation;
use crate::transform::messages::Projection;
use crate::transform::messages::ProjectionInput;
use crate::transform::messages::ProjectionSource;
use crate::transform::messages::bounded_items_of;
use crate::transform::messages::check_message_count;
use crate::transform::messages::derive;
use crate::transform::messages::items_of;
use crate::transform::messages::message;

pub(super) type Projections = HashMap<(ProjectionSource, EditKey), Arc<Projection>>;

/// The byte allowance belongs to the reader, even when another reader produced the edit.
struct ReplacementRead {
    id: usize,
    reached: HashSet<usize>,
    written: HashMap<usize, u64>,
}

#[derive(Default)]
pub(super) struct ReplacementReads {
    active: Vec<ReplacementRead>,
    saved: HashMap<FrameKey, ReplacementRead>,
    reading_source: bool,
    bindings: Vec<(usize, usize)>,
}

impl ReplacementReads {
    pub(super) fn reader(&self) -> usize {
        self.active.last().map_or(0, |read| read.id)
    }
}

/// Ordinal selections retain their source order, including through nested slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Crop {
    Index(i64),
    Slice(Option<i64>, Option<i64>),
}

impl Crop {
    fn restrict(self, range: std::ops::Range<usize>) -> std::ops::Range<usize> {
        match self {
            Self::Index(index) => position(range.len(), index)
                .map_or(range.start..range.start, |at| {
                    range.start + at..range.start + at + 1
                }),
            Self::Slice(from, to) => {
                let at = bounds(range.len(), from, to);
                range.start + at.start..range.start + at.end
            }
        }
    }
}

/// The selection to apply after evaluating a message collection's structure.
enum MessageRead {
    Guard(Vec<NodeId>),
    Crop(Crop),
    Role(Role),
    SystemPrompt,
    Shape,
}

/// The local edits that supply the structure of the current message read.
pub(super) struct MessageSelection(Vec<NodeId>);

impl MessageSelection {
    pub(super) fn includes(&self, id: NodeId) -> bool {
        self.0.contains(&id)
    }
}

#[derive(Clone, Copy)]
pub(super) enum ComprehensionInput<'a> {
    Values(&'a [Value]),
    Projection(&'a Arc<Projection>, &'a [NodeId]),
}

impl<'a> ComprehensionInput<'a> {
    pub(super) fn len(self) -> usize {
        match self {
            Self::Values(items) => items.len(),
            Self::Projection(view, _) => view.len(),
        }
    }

    fn item(self, ordinal: usize, chat: Option<&Chat>) -> Cow<'a, Value> {
        match self {
            Self::Values(items) => Cow::Borrowed(&items[ordinal]),
            Self::Projection(view, _) => Cow::Owned(view.select(chat, ordinal)),
        }
    }

    pub(super) fn read(
        self,
        run: &mut Run<'_>,
        ordinal: usize,
        env: &mut Vec<Value>,
    ) -> Option<Cow<'a, Value>> {
        if let Self::Projection(view, guards) = self
            && !run.settled_only
            && run.decision.is_none()
            && !guards.is_empty()
            && let Some(item) = view.metadata_source(ordinal)
            && !run.metadata_keeps(guards, false, item, env)
        {
            return None;
        }
        Some(self.item(ordinal, run.present_chat()))
    }

    pub(super) fn kept_item(
        self,
        ordinal: usize,
        passes: &Value,
        chat: Option<&Chat>,
    ) -> Cow<'a, Value> {
        if matches!(passes, Value::Bool(false)) {
            Cow::Owned(Value::Missing)
        } else {
            self.item(ordinal, chat)
        }
    }
}

impl Run<'_> {
    /// `value.transform("name")`: a part transform applied when a message is read, or a
    /// message transform applied now.
    pub(super) fn transform(
        &mut self,
        name: &str,
        children: &[NodeId],
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let receiver = self.projectable_value(children[0], env)?;
        let transform = Arc::clone(
            self.policy
                .transforms()
                .get(name)
                .expect("the loader resolved every transform the rules apply"),
        );
        transform.adapter()?;
        if transform.rewrites_messages() {
            self.derived(&self.materialized(receiver), Operation::ToolResults)
        } else {
            let edit = LocalEdit::Part(
                transform,
                self.scan.keeps_results,
                Arc::clone(self.scan.transforms()),
            );
            self.projected(receiver, edit)
        }
    }

    /// `value.strip()`.
    pub(super) fn strip(
        &mut self,
        children: &[NodeId],
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let receiver = self.projectable_value(children[0], env)?;
        self.projected(receiver, LocalEdit::Strip)
    }

    fn projected(&self, receiver: Value, edit: LocalEdit) -> Result<Value, Fault> {
        let input = ProjectionInput::new(receiver, self.limits.bounds.max_messages)?;
        let compare = matches!(edit, LocalEdit::Replace(_)) || self.replacement_read_active();
        let key = (input.key(compare), edit.key());
        let mut projections = self
            .scan
            .message_projections
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let view = projections
            .entry(key)
            .or_insert_with(|| Arc::new(Projection::new(input, edit)));
        Ok(Value::Projected(Arc::clone(view)))
    }

    pub(super) fn materialized(&self, value: Value) -> Value {
        match value {
            Value::Projected(view) => {
                Value::List(Arc::clone(view.materialize(self.present_chat())))
            }
            other => other,
        }
    }

    pub(super) fn projected_field(
        &self,
        view: &Arc<Projection>,
        name: &str,
    ) -> Result<Value, Fault> {
        let chat = self.present_chat();
        if name == "tool_calls" {
            return Ok(Value::List(Arc::clone(view.calls(chat))));
        }
        if let Some(role) = Role::from_view(name) {
            return Ok(Value::List(
                (0..view.len())
                    .filter(|&ordinal| view.visible_as(chat, ordinal, role))
                    .map(|ordinal| view.select(chat, ordinal))
                    .collect(),
            ));
        }
        if name == "system_prompt" {
            let first = (view.len() > 0).then(|| view.select(chat, 0));
            return self.system_prompt(first.as_slice());
        }
        self.list_field(view.materialize(chat), name)
    }

    /// The leading tests that can settle a projected message without reading its content.
    /// Stop at the first other test so preceding effects and unknowns keep their order.
    pub(super) fn metadata_prefix(&self, test: NodeId) -> Vec<NodeId> {
        self.metadata_tests(test, false)
    }

    fn metadata_tests(&self, test: NodeId, skip: bool) -> Vec<NodeId> {
        let node = self.policy.ir().node(test);
        let fold = if skip { Op::Or } else { Op::And };
        let tests = if node.op == fold {
            &*node.children
        } else {
            std::slice::from_ref(&test)
        };
        tests
            .iter()
            .copied()
            .take_while(|test| self.metadata_test(*test))
            .collect()
    }

    fn metadata_test(&self, id: NodeId) -> bool {
        let ir = self.policy.ir();
        let node = ir.node(id);
        let facts = ir.facts(id);
        if facts.effect || facts.cost != Cost::Pure {
            return false;
        }
        let surface = |id| {
            matches!(
                ir.node(id).op,
                Op::Surface(
                    Surface::Messages
                        | Surface::SystemMessages
                        | Surface::DeveloperMessages
                        | Surface::UserMessages
                        | Surface::AssistantMessages
                        | Surface::ToolResponses
                )
            )
        };
        match &node.op {
            Op::Bool(_) | Op::Int(_) | Op::Text(_) | Op::Null => true,
            Op::Not | Op::And | Op::Or | Op::Compare(_) | Op::Member | Op::Array => {
                node.children.iter().all(|id| self.metadata_test(*id))
            }
            Op::Call("compiler_form:len" | "compiler_form:count") => surface(node.children[0]),
            Op::Field(name) if name == "role" || name == "message_index" => {
                let message = ir.node(node.children[0]);
                matches!(message.ty, Ty::Message(_) | Ty::ToolResponse)
                    && match message.op {
                        Op::Var(0) => true,
                        Op::Index(_) => surface(message.children[0]),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    fn metadata_keeps(
        &mut self,
        guards: &[NodeId],
        skip: bool,
        item: &Value,
        env: &mut Vec<Value>,
    ) -> bool {
        env.push(item.clone());
        let keep = guards
            .iter()
            .map(|&guard| {
                if let Some(test) = self.plan.role_tests[guard.index()] {
                    let role = match item {
                        Value::Message(index) => self
                            .present_chat()
                            .and_then(|chat| chat.messages[*index].role.as_deref().ok()),
                        Value::Built(built) => built.role.as_deref().ok(),
                        _ => None,
                    };
                    if let Some(role) = role {
                        return Ok(Value::Bool(test.holds(role)));
                    }
                }
                self.bool_of(guard, env)
            })
            .find(|verdict| !matches!(verdict, Ok(Value::Bool(flag)) if *flag != skip))
            .is_none_or(|verdict| !matches!(verdict, Ok(Value::Bool(flag)) if flag == skip));
        env.pop();
        keep
    }

    fn message_edit(&self, id: NodeId) -> Option<MessageEdit> {
        match &self.policy.ir().node(id).op {
            Op::Call(form) => MessageEdit::builtin(form),
            Op::Transform(name) => self
                .policy
                .transforms()
                .get(name)
                .filter(|transform| !transform.rewrites_messages() && transform.adapter().is_ok())
                .map(|_| MessageEdit::Part),
            _ => None,
        }
    }

    pub(super) fn with_replacement_read<T>(
        &mut self,
        id: NodeId,
        env: &mut Vec<Value>,
        nested: bool,
        read: impl FnOnce(&mut Self, &mut Vec<Value>) -> T,
    ) -> T {
        let scope = self.begin_replacement_read(id, env, nested);
        let outcome = read(self, env);
        self.end_replacement_read(scope);
        outcome
    }

    fn begin_replacement_read(
        &mut self,
        id: NodeId,
        env: &[Value],
        nested: bool,
    ) -> Option<FrameKey> {
        if self.replacement_read_active() && !nested {
            return None;
        }
        let key = (self.key(id, env), self.frame);
        let reads = self.replacement_reads.get_or_insert_with(Box::default);
        let scope = reads.saved.remove(&key).unwrap_or_else(|| ReplacementRead {
            id: self
                .scan
                .next_replacement_reader
                .fetch_add(1, Ordering::Relaxed),
            reached: HashSet::new(),
            written: HashMap::new(),
        });
        reads.active.push(scope);
        Some(key)
    }

    pub(super) fn end_replacement_read(&mut self, key: Option<FrameKey>) {
        if let Some(key) = key {
            let reads = self.replacement_reads.as_mut().expect("the read is open");
            let scope = reads.active.pop().expect("the read is open");
            reads.saved.insert(key, scope);
        }
    }

    pub(super) fn replacement_read_active(&self) -> bool {
        self.replacement_reads
            .as_ref()
            .is_some_and(|reads| !reads.active.is_empty())
    }

    pub(super) fn begin_conversation_read(&mut self, rule: usize) -> Option<FrameKey> {
        let conversation = self.policy.lowered()[rule].conversation?;
        if !self.plan.has_replacement[conversation.index()] {
            return None;
        }
        // `conversation:` itself reads the scanned conversation (S-F-23).
        let frame = self.frame.take();
        let scope = self.begin_replacement_read(conversation, &[], true);
        self.frame = frame;
        scope
    }

    pub(super) fn reading_replacement_source(&self) -> bool {
        self.replacement_reads
            .as_ref()
            .is_some_and(|reads| reads.reading_source)
    }

    pub(super) fn with_message_source<T>(
        &mut self,
        active: bool,
        read: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let Some(reads) = self.replacement_reads.as_mut() else {
            return read(self);
        };
        let saved = std::mem::replace(&mut reads.reading_source, active);
        let value = read(self);
        self.replacement_reads
            .as_mut()
            .expect("the read is open")
            .reading_source = saved;
        value
    }

    pub(super) fn bind_replacement_reader(&mut self, slot: usize) -> bool {
        let Some(reads) = self.replacement_reads.as_mut() else {
            return false;
        };
        let reader = reads.reader();
        if reader == 0 {
            return false;
        }
        reads.bindings.push((slot, reader));
        true
    }

    pub(super) fn unbind_replacement_reader(&mut self, bound: bool) {
        if bound {
            self.replacement_reads
                .as_mut()
                .expect("the read is open")
                .bindings
                .pop();
        }
    }

    pub(super) fn bound_replacement_reader(&self, mut id: NodeId, slots: usize) -> Option<usize> {
        let reads = self.replacement_reads.as_ref()?;
        if reads.bindings.is_empty() {
            return None;
        }
        loop {
            let node = self.policy.ir().node(id);
            match node.op {
                Op::Field(_) | Op::Index(_) | Op::Slice(..) => id = node.children[0],
                Op::Var(depth) => {
                    let slot = slots.checked_sub(depth as usize + 1)?;
                    return reads
                        .bindings
                        .iter()
                        .rev()
                        .find_map(|&(bound, reader)| (bound == slot).then_some(reader));
                }
                _ => return None,
            }
        }
    }

    pub(super) fn message_field_source(
        &mut self,
        id: NodeId,
        name: &str,
        source: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        if self.replacement_sources[source.index()]
            && !self
                .message_selection
                .as_ref()
                .is_some_and(|scope| scope.includes(id))
        {
            let read = match name {
                "system_prompt" => Some(MessageRead::SystemPrompt),
                "tool_calls" | "call" => Some(MessageRead::Shape),
                role => Role::from_view(role).map(MessageRead::Role),
            };
            if let Some(read) = read {
                return self.source_selection(id, source, &read, env);
            }
        }
        self.value_receiver(source, env)
    }

    fn source_crop(&self, id: NodeId) -> Option<Crop> {
        let ir = self.policy.ir();
        let node = ir.node(id);
        let crop = match node.op {
            Op::Index(index) => Crop::Index(index),
            Op::Slice(from, to) => Crop::Slice(from, to),
            _ => return None,
        };
        matches!(
            ir.node(node.children[0]).ty.item(),
            Some(Ty::Message(_) | Ty::ToolResponse)
        )
        .then_some(crop)
    }

    pub(super) fn selected_message_source(
        &mut self,
        source: NodeId,
        test: Option<NodeId>,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        if !self.replacement_sources[source.index()] || self.selected_shape(source) {
            return self.projectable_value(source, env);
        }
        let Some(test) = test else {
            return self.projectable_value(source, env);
        };
        self.source_selection(
            source,
            source,
            &MessageRead::Guard(self.metadata_prefix(test)),
            env,
        )
    }

    pub(super) fn fold_message_source(
        &mut self,
        source: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        self.eval_message_shape(source, env)
    }

    pub(super) fn cropped_message_source(
        &mut self,
        id: NodeId,
        source: NodeId,
        env: &mut Vec<Value>,
    ) -> Option<Result<Value, Fault>> {
        if !self.replacement_sources[source.index()] || self.selected_shape(id) {
            return None;
        }
        let crop = self.source_crop(id)?;
        Some(self.source_selection(id, source, &MessageRead::Crop(crop), env))
    }

    pub(super) fn selected_shape(&self, id: NodeId) -> bool {
        self.message_selection
            .as_ref()
            .is_some_and(|selection| selection.includes(id))
    }

    /// Evaluate collection structure first so filters, renumbering edits and imported values
    /// apply their actual ordinals and links before the downstream reader opens any text.
    fn source_selection(
        &mut self,
        reader: NodeId,
        source: NodeId,
        read: &MessageRead,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        self.with_replacement_read(
            reader,
            env,
            !self.reading_replacement_source(),
            |run, env| {
                let value = run.eval_message_shape(source, env)?;
                run.read_selected_messages(&value, read, env)?;
                Ok(value)
            },
        )
    }

    pub(super) fn selected_branch(
        &mut self,
        id: NodeId,
        branch: NodeId,
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        if self.selected_shape(id) {
            self.eval_message_shape(branch, env)
        } else {
            self.projectable_value(branch, env)
        }
    }

    fn eval_message_shape(&mut self, source: NodeId, env: &mut Vec<Value>) -> Result<Value, Fault> {
        let mut chain = Vec::new();
        let mut id = source;
        while self.replacement_sources[id.index()] {
            let node = self.policy.ir().node(id);
            if matches!(node.op, Op::Cond | Op::Value(_)) {
                chain.push(id);
                break;
            }
            if self.message_edit(id).is_none()
                && self.source_crop(id).is_none()
                && node.op != Op::Filter
                && !matches!(&node.op, Op::Field(name) if Role::from_view(name).is_some())
            {
                break;
            }
            chain.push(id);
            id = node.children[0];
        }
        if chain.is_empty() {
            return self.projectable_value(source, env);
        }
        let old = self.message_selection.replace(MessageSelection(chain));
        let result = self.projectable_value(source, env);
        self.message_selection = old;
        result
    }

    pub(super) fn builtin_message_edit(
        &mut self,
        id: NodeId,
        name: &str,
        children: &[NodeId],
        env: &mut Vec<Value>,
    ) -> Option<Result<Value, Fault>> {
        Some(match MessageEdit::builtin(name)? {
            MessageEdit::Strip => self.strip(children, env),
            MessageEdit::Replace => self.replace(id, children, env),
            MessageEdit::Part => unreachable!("configured transforms use their own operator"),
        })
    }

    /// `value.replace($s, "text")`: every match of the string in each reached text unit
    /// replaced now, with the rebuilt texts held to `max_total_size` (S-G-61).
    fn replace(
        &mut self,
        id: NodeId,
        children: &[NodeId],
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let receiver = self.projectable_value(children[0], env)?;
        let value = self.projected(receiver, LocalEdit::Replace(id))?;
        self.with_replacement_read(id, env, false, |run, env| {
            let Value::Projected(view) = &value else {
                unreachable!("a local edit yields a projection");
            };
            let active = &mut run
                .replacement_reads
                .as_mut()
                .expect("the read is open")
                .active;
            active
                .last_mut()
                .expect("the read is open")
                .written
                .entry(Arc::as_ptr(view).addr())
                .or_default();
            if !run.selected_shape(id) {
                run.read_selected_messages(&value, &MessageRead::Guard(Vec::new()), env)?;
            }
            Ok(())
        })?;
        Ok(value)
    }

    fn read_selected_messages(
        &mut self,
        value: &Value,
        read: &MessageRead,
        env: &mut Vec<Value>,
    ) -> Result<(), Fault> {
        if matches!(read, MessageRead::Shape) {
            return Ok(());
        }
        let held;
        let input = match value {
            Value::Projected(view) => ComprehensionInput::Projection(view, &[]),
            other => {
                held = items(other)?;
                ComprehensionInput::Values(&held)
            }
        };
        let range = match read {
            MessageRead::Crop(crop) => crop.restrict(0..input.len()),
            MessageRead::SystemPrompt => 0..input.len().min(1),
            _ => 0..input.len(),
        };
        let chat = chat_of(self.input).ok();
        for ordinal in range {
            self.check_stop()?;
            if let MessageRead::Role(role) = read
                && let ComprehensionInput::Projection(view, _) = input
                && !view.visible_as(chat, ordinal, *role)
            {
                continue;
            }
            let metadata = match (read, input) {
                (
                    MessageRead::Guard(_) | MessageRead::SystemPrompt,
                    ComprehensionInput::Projection(view, _),
                ) => view.metadata_source(ordinal),
                _ => None,
            };
            let item = metadata.map_or_else(|| input.item(ordinal, chat), Cow::Borrowed);
            let keep = match read {
                MessageRead::Guard(tests) => {
                    tests.is_empty() || self.metadata_keeps(tests, false, &item, env)
                }
                MessageRead::SystemPrompt => {
                    matches!(self.field(&item, "role"), Ok(Value::Text(role)) if &*role.text == "system")
                }
                MessageRead::Role(role) if matches!(input, ComprehensionInput::Values(_)) => {
                    crate::transform::messages::visible_as(chat, &item, *role)
                }
                _ => true,
            };
            if keep {
                // The metadata lookup can return the source rather than the edited message.
                let item = if metadata.is_some() {
                    input.item(ordinal, chat)
                } else {
                    item
                };
                self.reach_replacement(item.as_ref(), None)?;
            }
        }
        self.check_stop()
    }

    pub(super) fn reach_replacement(
        &mut self,
        item: &Value,
        reader: Option<usize>,
    ) -> Result<(), Fault> {
        if !self.replacement_read_active() {
            return Ok(());
        }
        match item {
            Value::Built(message) => self.reach_message_edit(message, reader),
            Value::List(items) => items
                .iter()
                .try_for_each(|item| self.reach_replacement(item, reader)),
            _ => Ok(()),
        }
    }

    fn reach_message_edit(
        &mut self,
        message: &Arc<Built>,
        reader: Option<usize>,
    ) -> Result<(), Fault> {
        let Some((source, edit)) = message.edit_source() else {
            return Ok(());
        };
        let Some((id, projection)) = edit else {
            return self.reach_replacement(source, reader);
        };
        let active = &self
            .replacement_reads
            .as_ref()
            .expect("the read is open")
            .active;
        let owner = reader
            .and_then(|reader| {
                active
                    .iter()
                    .position(|read| read.id == reader && read.written.contains_key(&projection))
            })
            .or_else(|| {
                active
                    .iter()
                    .rposition(|read| read.written.contains_key(&projection))
            })
            .unwrap_or(active.len() - 1);
        let address = Arc::as_ptr(message).addr();
        if active[owner].reached.contains(&address) {
            return self.check_stop();
        }
        let written = active[owner].written.get(&projection).copied().unwrap_or(0);
        self.reach_replacement(source, reader)?;
        self.check_stop()?;
        if self.settled_only && !message.is_made() {
            return Err(Self::unsettled());
        }
        self.rank = self.rank.max(Cost::Local);
        let chat = chat_of(self.input).ok();
        let bytes = message.fill_replacement(self.accepts_shared_memo(), || {
            let (content, total) =
                self.write_replacement(id, written, |matches, replacement, budget| {
                    message.replacement_content(chat, source, matches, replacement, budget)
                })?;
            Ok((content, total - written))
        })?;
        let total = written.saturating_add(bytes);
        replacement_limit(self.limits.max_total_size, total)?;
        let scope = &mut self
            .replacement_reads
            .as_mut()
            .expect("the read is open")
            .active[owner];
        scope.written.insert(projection, total);
        scope.reached.insert(address);
        Ok(())
    }

    pub(super) fn replacement_fold(
        &mut self,
        source: &Value,
        filter: Option<NodeId>,
        body: NodeId,
        every: Every,
        env: &mut Vec<Value>,
    ) -> Result<K, Fault> {
        let values;
        let input = match source {
            Value::Projected(view) => ComprehensionInput::Projection(view, &[]),
            value => {
                values = items(value)?;
                ComprehensionInput::Values(&values)
            }
        };
        let dearer = self.dearer(filter, body);
        let mut fold = ItemFold::new(every);
        let mut decided = None;
        for index in 0..input.len() {
            self.check_stop()?;
            self.admission_member(index);
            let ahead = self.unsettled && dearer;
            if ahead && !self.admits_more() {
                decided = Some(K::Pending(self.held(self.level())));
                break;
            }
            let item = input.item(index, self.present_chat());
            let item = item.as_ref();
            let k = self.after_unknown(fold.unknown.is_some(), |run| {
                run.item_truth(filter, body, every, index, item, env)
            });
            if ahead {
                fold.wait(match k {
                    K::Pending(class) => class,
                    _ => self.held(self.level()),
                });
                continue;
            }
            if let K::Pending(class) = k
                && self.ends_read(class, self.ceiling)
            {
                fold.wait(class);
                break;
            }
            if let Some(k) = fold.add(k) {
                decided = Some(k);
                break;
            }
        }
        Ok(decided.unwrap_or_else(|| fold.finish()))
    }

    fn write_replacement<T>(
        &mut self,
        id: NodeId,
        mut written: u64,
        build: impl FnOnce(
            crate::transform::messages::Matches<'_>,
            &str,
            &mut dyn FnMut(usize) -> Result<(), Fault>,
        ) -> Result<T, Fault>,
    ) -> Result<(T, u64), Fault> {
        let policy = self.policy;
        let children = &policy.ir().node(id).children;
        let Op::Strings(strings) = &policy.ir().node(children[1]).op else {
            unreachable!("the checker requires a declared string")
        };
        let Op::Text(replacement) = &policy.ir().node(children[2]).op else {
            unreachable!("the checker requires a literal replacement")
        };
        let limit = self.limits.max_total_size;
        let mut budget = |bytes: usize| {
            written = written.saturating_add(bytes as u64);
            replacement_limit(limit, written)
        };
        let mut matches = |text: &Arc<str>| {
            self.check_stop()?;
            let job = self.job(text);
            let mut ranges = Vec::new();
            for string in strings {
                ranges.extend(self.search(text.len(), || {
                    policy.bank().sequence(&job, *string, text, None)
                })?);
            }
            ranges.sort_unstable();
            Ok(code_points(text, &merged(ranges)))
        };
        let output = build(&mut matches, replacement, &mut budget)?;
        Ok((output, written))
    }

    /// `a + b` of two messages values: their messages one after another, renumbered.
    pub(super) fn concat(&self, a: &Value, b: &Value) -> Result<Value, Fault> {
        // The caller has checked that each operand is a message or a flat list.
        let count = |value: &Value| match value {
            Value::List(items) => items.len(),
            _ => 1,
        };
        check_message_count(
            self.limits.bounds.max_messages,
            count(a).saturating_add(count(b)),
        )?;
        let mut items = items_of(a)?;
        items.extend(items_of(b)?);
        Ok(result(derive(
            self.present_chat(),
            &items,
            Operation::Copy,
        )?))
    }

    /// `message(role, content)`: a one-message value; missing, null or empty content gives
    /// no message, as Quarry builds none.
    pub(super) fn message(
        &mut self,
        children: &[NodeId],
        env: &mut Vec<Value>,
    ) -> Result<Value, Fault> {
        let Op::Text(role) = &self.policy.ir().node(children[0]).op else {
            unreachable!("the checker requires a literal role")
        };
        let text = match self.value(children[1], env)? {
            Value::Text(text) => self.project_cut_argument(text)?,
            Value::Null | Value::Missing => return Ok(Value::List(Arc::from([]))),
            Value::Refused(refusal) => return Err(Fault::refused(&refusal)),
            Value::Unreadable(reason) => return Err(Fault::invalid_input(&*reason)),
            Value::PlacedScalar(scalar, place) => {
                self.project_cut_argument(scalar.to_text(&place))?
            }
            scalar @ (Value::Int(_) | Value::Float(_) | Value::Bool(_)) => {
                Text::built(scalar.scalar_text().expect("a scalar has a text"))
            }
            value @ Value::Json(Json::Array(_) | Json::Object(_), _) => {
                self.join_text(&value, "\n")?
            }
            _ => {
                return Err(Fault::unsupported(
                    "message() content that is not text",
                    "give message() text content",
                ));
            }
        };
        if text.text.is_empty() {
            return Ok(Value::List(Arc::from([])));
        }
        check_message_count(self.limits.bounds.max_messages, 1)?;
        Ok(Value::List(Arc::from([Value::Built(Arc::new(message(
            role, text,
        )))])))
    }

    fn derived(&self, receiver: &Value, operation: Operation) -> Result<Value, Fault> {
        let items = bounded_items_of(receiver, self.limits.bounds.max_messages)?;
        Ok(result(derive(self.present_chat(), &items, operation)?))
    }

    /// The scanned conversation, which only a message of it needs; a derived value of
    /// `message(...)` alone reads none.
    pub(super) fn present_chat(&self) -> Option<&Chat> {
        chat_of(self.input).ok()
    }

    /// A derived message's content, made on its first read unless the binding has stopped.
    pub(super) fn built_content<'b>(&self, built: &'b Arc<Built>) -> Result<&'b Content, Fault>
    where
        Self: 'b,
    {
        if !built.is_made()
            && let Some(stop) = self.watch.stopped()
        {
            return Err(stop);
        }
        built.content(self.present_chat())
    }
}

/// The messages value of derived messages (S-A-21).
fn replacement_limit(limit: Option<u64>, written: u64) -> Result<(), Fault> {
    if let Some(most) = limit
        && written > most
    {
        return Err(Fault::oversized_text(format!(
            ".replace() text bytes: at least {written}, exceeding max_total_bytes={most}"
        )));
    }
    Ok(())
}

fn result(built: Vec<Arc<Built>>) -> Value {
    Value::List(built.into_iter().map(Value::Built).collect())
}

/// Byte ranges sorted by start, each run of overlapping ones (one that starts before the
/// previous ends) merged into one, as `replace` replaces them.
fn merged(ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        match out.last_mut() {
            Some(last) if start < last.1 => last.1 = last.1.max(end),
            _ => out.push((start, end)),
        }
    }
    out
}

/// Byte ranges of `text` as code-point ranges, in one forward pass.
fn code_points(text: &str, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if text.is_ascii() {
        return ranges.to_vec();
    }
    let mut points = CodePoints::new(text);
    ranges
        .iter()
        .map(|&(start, end)| (points.at(start), points.at(end)))
        .collect()
}
