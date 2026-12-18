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

//! The typed IR.
//!
//! One arena holds every node of a loaded policy, hash-consed: a node is its operation and
//! its children, and interning an equal node returns the existing one, so equal
//! subexpressions of any rule of the policy share one node. Binders are De Bruijn indices
//! ([`Op::Var`] counts the binders between a read and the binder it reads), so equality is
//! equality of meaning up to the names chosen. Each node's [`Facts`] are derived bottom-up
//! when it is interned: its type, its free bindings, the surfaces it reads, its cost class
//! and whether it holds an effect, and, for a quantifier or filter, the parts of its body that
//! do not read its item, which evaluation hoists out of the body (S-C-10).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize};

/// A node of the arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(u32);

impl NodeId {
    pub(crate) const fn from_index(index: u32) -> Self {
        Self(index)
    }

    pub(crate) const fn raw(self) -> u32 {
        self.0
    }

    /// The node's index in the arena.
    #[must_use]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// A value's static type.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Ty {
    /// `true` or `false`.
    Bool,
    /// An exact integer.
    Int,
    /// An integer or a float.
    Number,
    /// Text.
    Text,
    /// `null`.
    Null,
    /// A JSON value of the input, whose kind is known only when the rule runs.
    Json,
    /// A message, read through the view it came from.
    Message(View),
    /// A tool call.
    ToolCall,
    /// A tool response.
    ToolResponse,
    /// A tool definition of `tools`.
    ToolDefinition,
    /// A span.
    Span,
    /// A token window.
    TokenWindow,
    /// A character window, which reads as its text (S-E-55).
    CharWindow,
    /// An item of a declared input section.
    SectionItem(String),
    /// An ordered list.
    List(Box<Ty>),
    /// `model("alias")`.
    Model(String),
    /// A configured text (`text_ref`, S-F-14).
    TextReference,
    /// Declared strings, as the argument of an operation that reads their matches, such as
    /// `messages.replace($s, "")`.
    Strings,
}

impl Ty {
    /// `messages` and its views.
    #[must_use]
    pub fn messages(view: View) -> Ty {
        Ty::List(Box::new(Ty::Message(view)))
    }

    /// The item type of a list.
    #[must_use]
    pub fn item(&self) -> Option<&Ty> {
        match self {
            Ty::List(item) => Some(item),
            _ => None,
        }
    }

    /// Whether a model reads this value as its input messages (the catalog's `model_input`).
    #[must_use]
    pub fn is_model_input(&self) -> bool {
        match self {
            Ty::Message(View::Completion) => false,
            Ty::Message(_) | Ty::ToolResponse | Ty::SectionItem(_) => true,
            Ty::List(item) => item.is_model_input(),
            _ => false,
        }
    }

    /// The type's name in messages, as the catalog spells types.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Ty::Bool => "boolean".into(),
            Ty::Int => "integer".into(),
            Ty::Number => "number".into(),
            Ty::Text => "string".into(),
            Ty::Null => "null".into(),
            Ty::Json => "JSON value".into(),
            Ty::Message(_) => "message".into(),
            Ty::ToolCall => "tool_call".into(),
            Ty::ToolResponse => "tool_response".into(),
            Ty::ToolDefinition => "tool_definition".into(),
            Ty::Span => "span".into(),
            Ty::TokenWindow => "token_window".into(),
            Ty::CharWindow => "char_window".into(),
            Ty::SectionItem(section) => format!("{section} item"),
            Ty::List(item) if item.is_model_input() => "model_input".into(),
            Ty::List(item) => format!("collection<{}>", item.describe()),
            Ty::Model(_) => "model_reference".into(),
            Ty::TextReference => "text_reference".into(),
            Ty::Strings => "string_variable".into(),
        }
    }
}

/// The view a message was read through, which decides its fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum View {
    /// `messages`.
    All,
    /// `user_messages`.
    User,
    /// `assistant_messages`.
    Assistant,
    /// `system_messages`.
    System,
    /// `developer_messages`.
    Developer,
    /// A message the rule builds with `message(...)`, which has no place (S-F-24).
    Built,
    /// The message a model's `complete` returns.
    Completion,
}

/// A surface of the conversation (S-C-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Surface {
    /// `messages`.
    Messages,
    /// `user_messages`.
    UserMessages,
    /// `assistant_messages`.
    AssistantMessages,
    /// `system_messages`.
    SystemMessages,
    /// `developer_messages`.
    DeveloperMessages,
    /// `tool_calls`.
    ToolCalls,
    /// `tool_responses`.
    ToolResponses,
    /// `tools`.
    Tools,
    /// `system_prompt`.
    SystemPrompt,
}

impl Surface {
    /// Every surface, in the order of [`SurfaceSet`]'s bits.
    pub const ALL: [Surface; 9] = [
        Surface::Messages,
        Surface::UserMessages,
        Surface::AssistantMessages,
        Surface::SystemMessages,
        Surface::DeveloperMessages,
        Surface::ToolCalls,
        Surface::ToolResponses,
        Surface::Tools,
        Surface::SystemPrompt,
    ];

    /// The surface named `name`.
    #[must_use]
    pub fn named(name: &str) -> Option<Surface> {
        Self::ALL.into_iter().find(|surface| surface.name() == name)
    }

    /// The surface's name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Surface::Messages => "messages",
            Surface::UserMessages => "user_messages",
            Surface::AssistantMessages => "assistant_messages",
            Surface::SystemMessages => "system_messages",
            Surface::DeveloperMessages => "developer_messages",
            Surface::ToolCalls => "tool_calls",
            Surface::ToolResponses => "tool_responses",
            Surface::Tools => "tools",
            Surface::SystemPrompt => "system_prompt",
        }
    }

    /// The surface's type.
    #[must_use]
    pub fn ty(self) -> Ty {
        match self {
            Surface::Messages => Ty::messages(View::All),
            Surface::UserMessages => Ty::messages(View::User),
            Surface::AssistantMessages => Ty::messages(View::Assistant),
            Surface::SystemMessages => Ty::messages(View::System),
            Surface::DeveloperMessages => Ty::messages(View::Developer),
            Surface::ToolCalls => Ty::List(Box::new(Ty::ToolCall)),
            Surface::ToolResponses => Ty::List(Box::new(Ty::ToolResponse)),
            Surface::Tools => Ty::List(Box::new(Ty::ToolDefinition)),
            Surface::SystemPrompt => Ty::Text,
        }
    }

    fn bit(self) -> u16 {
        1 << (self as u16)
    }
}

/// A set of surfaces, with one more member for the input sections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SurfaceSet(u16);

impl SurfaceSet {
    const SECTIONS: u16 = 1 << 9;

    /// The set of one surface.
    #[must_use]
    pub fn of(surface: Surface) -> SurfaceSet {
        SurfaceSet(surface.bit())
    }

    /// The set that reads the input sections.
    #[must_use]
    pub fn sections() -> SurfaceSet {
        SurfaceSet(Self::SECTIONS)
    }

    /// The union.
    #[must_use]
    pub fn union(self, other: SurfaceSet) -> SurfaceSet {
        SurfaceSet(self.0 | other.0)
    }

    /// Whether `surface` is a member.
    #[must_use]
    pub fn contains(self, surface: Surface) -> bool {
        self.0 & surface.bit() != 0
    }

    /// Whether the set reads an input section.
    #[must_use]
    pub fn reads_sections(self) -> bool {
        self.0 & Self::SECTIONS != 0
    }

    /// Whether the set is empty.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The surfaces of the set, in [`Surface::ALL`]'s order.
    pub fn surfaces(self) -> impl Iterator<Item = Surface> {
        Surface::ALL
            .into_iter()
            .filter(move |surface| self.contains(*surface))
    }
}

/// The cost class of a node: `and` and `or` run operands in
/// this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Cost {
    /// No conversation text is searched and nothing is called.
    Pure,
    /// Work over the conversation in this process: pattern passes, quantifiers, transforms.
    Local,
    /// A call of a PII finder alias (S-B-10): its leaves go before the other paid leaves.
    Finder,
    /// A model call, which a provider or the host answers.
    Paid,
}

impl Cost {
    /// Every class, cheapest first.
    pub const ALL: [Cost; 4] = [Cost::Pure, Cost::Local, Cost::Finder, Cost::Paid];

    /// The next cheaper class; the pure class for itself.
    #[must_use]
    pub fn below(self) -> Cost {
        match self {
            Cost::Pure | Cost::Local => Cost::Pure,
            Cost::Finder => Cost::Local,
            Cost::Paid => Cost::Finder,
        }
    }
}

/// The kinds of effect a node can be (S-F-31): evaluation suspends at an effect. Transforms
/// performed in the process are computations of the evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Effect {
    /// A model operation: `score`, `classify`, `complete`, `spans`, `input_tokens`, `split`,
    /// `trim`, `token_windows`, `char_windows`.
    Model,
}

/// A comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Compare {
    /// `==`, and its deprecated spelling `=` (S-A-9).
    Eq,
    /// `!=`.
    Ne,
    /// `>`.
    Gt,
    /// `<`.
    Lt,
    /// `>=`.
    Ge,
    /// `<=`.
    Le,
}

/// An arithmetic operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Arith {
    /// `+`: numbers, or two model inputs joined.
    Add,
    /// `-`.
    Sub,
    /// `*`.
    Mul,
}

/// An event-order operator, `right_*` written as `within: 1` (S-C-22).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Flow {
    /// `a before b`, or `b after a`: children are the earlier then the later operand.
    Before {
        /// The inclusive positive event distance, validated as a u64 at source load.
        within: Option<u64>,
        /// Written `b after a`, so the later operand is the left one, which a tie of the
        /// demand frontier's cost classes sends first (S-C-31).
        written_after: bool,
    },
    /// `a until b`: children are the sustained side then the release.
    Until,
}

/// `any` or `all`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Every {
    /// `any`.
    Any,
    /// `all`.
    All,
}

/// The quantifier of `N of`, a fold over its children (S-F-20, S-D-29).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AtLeast {
    /// At least this many.
    Count(u64),
    /// Every member.
    All,
}

/// A declared string's patterns, interned in the arena ([`Ir::pattern`]): every test of
/// one string, in any rule, holds the same id, so a node holds and hashes an id rather than
/// up to 1,000 patterns (PM-19).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PatternId(u32);

impl PatternId {
    /// Its index in the arena.
    #[must_use]
    pub fn index(self) -> usize {
        self.0 as usize
    }

    /// The id at `index`, when it fits.
    #[must_use]
    pub fn at(index: usize) -> Option<PatternId> {
        u32::try_from(index).ok().map(PatternId)
    }
}

/// A declared string with its decoded patterns and modifiers (S-D-1 to S-D-3). Two rules'
/// strings with equal patterns and modifiers are one string.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "a string's four flag modifiers combine freely (S-D-2)"
)]
pub struct Pattern {
    /// The patterns, decoded, or as written for a regex (S-D-3).
    pub patterns: Vec<String>,
    /// `nocase`.
    pub nocase: bool,
    /// `fullword`.
    pub fullword: bool,
    /// `base64`.
    pub base64: bool,
    /// `regex`.
    pub regex: bool,
    /// `valid "name"`.
    pub valid: Option<String>,
    /// `before "spec"`.
    pub before: Option<String>,
    /// `after "spec"`.
    pub after: Option<String>,
}

/// What a pattern test reads of its string's matches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PatternRead {
    /// Whether it matches (`$s in T`).
    Test,
    /// How many times (`#s in T`).
    Count,
    /// The first match's start (`@s in T`).
    Position,
    /// The spans of its matches (`$s.spans(T)`).
    Spans,
}

/// The operation a `trim()` written as a model call's messages lowers to: a token operation
/// of the call's alias ([`Op::Model`]).
pub const TRIM: &str = "compiler_form:trim";
pub(crate) const SPLIT: &str = "compiler_form:model.split";
pub(crate) const TOKEN_WINDOWS: &str = "compiler_form:model.token_windows";
pub(crate) const INPUT_TOKENS: &str = "compiler_form:model.input_tokens";

/// An operation. A node's children follow the order its variant documents.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Op {
    /// A boolean literal.
    Bool(bool),
    /// An integer literal, in canonical decimal.
    Int(String),
    /// A float literal, by its bits.
    Float(u64),
    /// A text literal.
    Text(String),
    /// `null`.
    Null,
    /// A written array; children are its items.
    Array,
    /// A read of the binder `n` binders out (De Bruijn index).
    Var(u32),
    /// A surface of the frame's conversation.
    Surface(Surface),
    /// An input section.
    Section(String),
    /// `params.name`.
    Param(String),
    /// `.name` of the child.
    Field(String),
    /// `[i]` of the child.
    Index(i64),
    /// `[from:to]` of the child.
    Slice(Option<i64>, Option<i64>),
    /// `.*` of the child.
    Expand,
    /// `not`.
    Not,
    /// n-ary `and`.
    And,
    /// n-ary `or`.
    Or,
    /// At least N of the children hold.
    AtLeast(AtLeast),
    /// `then if test else otherwise`: children are test, then, otherwise.
    Cond,
    /// A comparison of two children.
    Compare(Compare),
    /// Arithmetic of two children.
    Arith(Arith),
    /// `text contains needle`.
    Contains,
    /// `value in [array]`: children are the value and the array.
    Member,
    /// `text ~ "regex"` (S-D-28): the regex as written, with `nocase` when it is a declared
    /// string's; child is the text.
    Regex {
        /// The regex as written.
        pattern: String,
        /// Whether it folds case.
        nocase: bool,
    },
    /// A test of a declared string on the child text, or on the binder `item` levels out
    /// for a test written alone in a comprehension (S-D-24, S-D-25).
    Pattern {
        /// The strings tested; several for a wildcard or a string set.
        strings: Box<[PatternId]>,
        /// What it reads.
        read: PatternRead,
        /// For a string set: how many of `strings` must match.
        at_least: Option<AtLeast>,
    },
    /// `inner inside outer`, two lists of spans.
    Inside,
    /// `any` or `all`: children are the collection (outside the binder) and the test (under
    /// it).
    Quantifier(Every),
    /// `[x for x in C if p]`: children as [`Op::Quantifier`].
    Filter,
    /// `[e for x in C if p]`: children are the collection, the value and the test, the last
    /// two under the binder.
    Map,
    /// A capture (S-C-33): the rule's condition under the binder of the captured value.
    Exists,
    /// The bind site of a capture: `$s in text as v`; children are the text.
    Capture(PatternId),
    /// An event-order fold of two operands.
    Flow(Flow),
    /// A catalog function or compiler form, by its catalog id; children are its arguments
    /// in parameter order, an omitted optional argument as [`Op::Null`].
    Call(#[serde(deserialize_with = "catalog_id")] CatalogId),
    /// A model operation of `alias`, by its catalog id; children are its arguments in
    /// parameter order, the receiver left out. A [`TRIM`] is the messages argument of the
    /// call it is written in: `[x, N, context, from, cut_keep, Text(the call's catalog id)]`,
    /// each left out as [`Op::Null`], and for a trim without a size the call's `tools` and
    /// `policy` after them, which its room leaves out (S-E-52). A score or classification
    /// with a registered builder also carries those arguments for a written size.
    Model {
        /// The model alias.
        alias: String,
        /// The catalog id, such as `compiler_form:model.score`.
        #[serde(deserialize_with = "catalog_id")]
        operation: CatalogId,
    },
    /// A configured transform of the child messages.
    Transform(String),
    /// A configured text (S-F-14).
    TextRef(String),
    /// A child rule's verdict, by its index in the policy (S-F-21).
    Child(usize),
    /// A call of a public rule over the child messages (S-F-25).
    CallRule(usize),
    /// A private value, by its index in the policy (S-F-19).
    Value(usize),
    /// The second child evaluated with the first, a messages value, as its conversation: a
    /// conversation function written on a split chunk, such as `chunk.called_tool("x")`.
    Frame,
    /// `model("alias")`, the receiver of a model operation; never evaluated alone.
    Alias(String),
    /// Declared strings as an argument, such as the `$s` of `messages.replace($s, "")`.
    Strings(Box<[PatternId]>),
}

impl Op {
    /// The operation with each declaration index it names (a child, value or called rule)
    /// and each string id replaced as `declaration` and `string` map them, or `None` when one
    /// has no replacement: how an archive numbers one rule's IR on its own (S-F-36).
    pub fn renumbered(
        &self,
        declaration: &mut dyn FnMut(usize) -> Option<usize>,
        string: &mut dyn FnMut(PatternId) -> Option<PatternId>,
    ) -> Option<Op> {
        let mut strings = |ids: &[PatternId]| -> Option<Box<[PatternId]>> {
            ids.iter().map(|id| string(*id)).collect()
        };
        Some(match self {
            Op::Child(index) => Op::Child(declaration(*index)?),
            Op::Value(index) => Op::Value(declaration(*index)?),
            Op::CallRule(index) => Op::CallRule(declaration(*index)?),
            Op::Pattern {
                strings: ids,
                read,
                at_least,
            } => Op::Pattern {
                strings: strings(ids)?,
                read: *read,
                at_least: *at_least,
            },
            Op::Strings(ids) => Op::Strings(strings(ids)?),
            Op::Capture(id) => Op::Capture(strings(std::slice::from_ref(id))?[0]),
            other => other.clone(),
        })
    }

    /// The number of binders this operation opens over its children from `index` on.
    pub(crate) fn binds_from(&self) -> Option<usize> {
        match self {
            Op::Quantifier(_) | Op::Filter | Op::Map => Some(1),
            Op::Exists => Some(0),
            _ => None,
        }
    }

    /// A model operation that uses its alias's token counter (S-B-9).
    pub(crate) fn token_alias(&self) -> Option<&str> {
        match self {
            Op::Model {
                alias,
                operation: TRIM | INPUT_TOKENS | SPLIT | TOKEN_WINDOWS,
            } => Some(alias),
            _ => None,
        }
    }

    /// The node's own cost class (S-B-9): reads, literals, comparisons, arithmetic,
    /// string and pattern tests and joins are pure; transforms and local cuts and counts
    /// are local, and cuts and counts through external counters are paid. A paid model
    /// operation of one of the PII finder aliases
    /// `finders` is a finder call; any other paid model operation is paid. A node's class is
    /// the dearest of its own and its children's, and a child rule's, a value's or a called
    /// rule's is that of its linked condition ([`Ir::link`]).
    fn base_cost(&self, finders: &BTreeSet<String>, paid_token_aliases: &BTreeSet<String>) -> Cost {
        match self {
            Op::Model { alias, operation } => {
                if self.token_alias().is_some() && paid_token_aliases.contains(alias) {
                    Cost::Paid
                } else if !PAID_OPERATIONS.contains(operation) {
                    Cost::Local
                } else if finders.contains(alias) {
                    Cost::Finder
                } else {
                    Cost::Paid
                }
            }
            Op::Transform(_) => Cost::Local,
            _ => Cost::Pure,
        }
    }

    fn effect(&self) -> Option<Effect> {
        match self {
            Op::Model { .. } => Some(Effect::Model),
            _ => None,
        }
    }

    /// Whether evaluating the node reads nothing but a literal, a parameter, a binder, a
    /// surface, a section or a linked value: such a part is never worth hoisting (S-C-10).
    fn is_bare_read(&self) -> bool {
        matches!(
            self,
            Op::Bool(_)
                | Op::Int(_)
                | Op::Float(_)
                | Op::Text(_)
                | Op::Null
                | Op::Var(_)
                | Op::Surface(_)
                | Op::Section(_)
                | Op::Param(_)
                | Op::Alias(_)
                | Op::TextRef(_)
                | Op::Strings(_)
                | Op::Value(_)
        )
    }

    fn surfaces(&self) -> SurfaceSet {
        let of = SurfaceSet::of;
        match self {
            Op::Surface(surface) => of(*surface),
            Op::Section(_) => SurfaceSet::sections(),
            Op::Call(id) => match *id {
                "function:user_said" => of(Surface::UserMessages),
                "function:assistant_said" => of(Surface::AssistantMessages),
                "function:has_tool" | "function:has_tools" => of(Surface::Tools),
                "function:get_tool_responses" => of(Surface::ToolResponses),
                "function:called_tool"
                | "function:count_tool_calls"
                | "function:get_tool_calls"
                | "function:has_sequence"
                | "function:call_sequence" => of(Surface::ToolCalls),
                _ => SurfaceSet::default(),
            },
            _ => SurfaceSet::default(),
        }
    }
}

/// The model inference operations a provider or finder answers (S-B-9).
pub(crate) const PAID_OPERATIONS: [&str; 4] = [
    "compiler_form:model.score",
    "compiler_form:model.classify",
    "compiler_form:model.complete",
    "compiler_form:model.spans",
];

/// A catalog id, as the catalog holds it. Spelled as an alias so that a derived
/// deserializer reads it through [`catalog_id`] rather than borrowing from its input.
pub type CatalogId = &'static str;

/// The catalog id `id` as the catalog holds it: an archived IR names each catalog function
/// by its id (S-F-36).
///
/// # Errors
///
/// When the catalog has no callable `id`.
pub fn catalog_id<'de, D: Deserializer<'de>>(deserializer: D) -> Result<&'static str, D::Error> {
    let id = String::deserialize(deserializer)?;
    static_id(&id).ok_or_else(|| serde::de::Error::custom(format!("unknown catalog id {id:?}")))
}

/// The catalog's own copy of the callable id `id`.
#[must_use]
pub fn static_id(id: &str) -> Option<&'static str> {
    crate::foundation::catalog::catalog()
        .callable(id)
        .map(|callable| callable.id.as_str())
}

/// A node: its operation, children and type. The type is part of the node because a binder
/// read ([`Op::Var`]) has the type of the binder it reads; for every other operation it
/// follows from the operation and the children.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Node {
    /// The operation.
    pub op: Op,
    /// The children.
    pub children: Box<[NodeId]>,
    /// Its type.
    pub ty: Ty,
}

impl Node {
    /// The validated character suffix of a rendered spans call.
    pub(crate) fn span_suffix(&self, ir: &Ir) -> Option<usize> {
        self.children.get(2).map(|&id| {
            let Op::Int(value) = &ir.node(id).op else {
                unreachable!("validated spans suffix")
            };
            value.parse().expect("validated spans suffix")
        })
    }
}

/// What is known of a node without evaluating it, besides its type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Facts {
    /// The De Bruijn indices it reads that no binder inside it opens, sorted.
    pub free: Box<[u32]>,
    /// The surfaces it reads.
    pub surfaces: SurfaceSet,
    /// This operation's cost class before accounting for its inputs.
    own_cost: Cost,
    /// Its cost class: the highest of its own and its children's.
    pub cost: Cost,
    /// Whether the node or a descendant, a linked declaration's included, calls a PII finder:
    /// only then does an evaluation of it run the finder class's pass, and a rule's evaluation
    /// order its work by cost at every fold (S-B-10).
    pub finder: bool,
    /// Whether the node or a descendant is an effect.
    pub effect: bool,
    /// For a quantifier, filter or map: the largest parts of its body that read neither its
    /// item nor anything bound inside the body, each evaluated once per frame (S-C-10).
    /// Literals, parameters and bare reads are cheap and never listed; nor is a part of a
    /// frame whose conversation depends on the item.
    pub hoisted: Box<[NodeId]>,
}

/// The arena of one loaded policy. Each node and each string is held once, shared by the
/// arena and its index.
#[derive(Debug, Default)]
pub struct Ir {
    nodes: Vec<Arc<Node>>,
    facts: Vec<Facts>,
    index: HashMap<Arc<Node>, NodeId>,
    patterns: Vec<Arc<Pattern>>,
    pattern_index: HashMap<Arc<Pattern>, PatternId>,
    /// Each lowered declaration's root and its `conversation:`, by its index in the policy,
    /// whose facts a child, value or call node of it takes ([`Ir::link`]).
    roots: HashMap<usize, (NodeId, Option<NodeId>)>,
    /// The aliases that name a PII finder, whose calls are of the finder class (S-B-10).
    finders: BTreeSet<String>,
    /// Aliases whose token counter is a call (S-B-9).
    paid_token_aliases: BTreeSet<String>,
}

impl Ir {
    /// Records the aliases that name a PII finder (`crate::pii::is_finder`), before any node
    /// is interned: their calls are of the finder class (S-B-10).
    pub fn set_finders(&mut self, finders: impl IntoIterator<Item = String>) {
        debug_assert!(self.nodes.is_empty(), "set before the rules are lowered");
        self.finders = finders.into_iter().collect();
    }

    /// Records the aliases with paid token operations before any node is interned.
    pub(crate) fn set_paid_token_aliases(&mut self, aliases: impl IntoIterator<Item = String>) {
        debug_assert!(self.nodes.is_empty(), "set before the rules are lowered");
        self.paid_token_aliases = aliases.into_iter().collect();
    }

    pub(crate) fn has_paid_token_counter(&self, alias: &str) -> bool {
        self.paid_token_aliases.contains(alias)
    }

    /// The node `id`.
    #[must_use]
    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.index()]
    }

    /// Whether this read projects the whole wire function object of a tool call (S-A-27).
    pub(crate) fn is_tool_function_object(&self, id: NodeId) -> bool {
        let node = self.node(id);
        matches!(&node.op, Op::Field(name) if name == "function")
            && matches!(node.children.as_ref(), [owner] if self.node(*owner).ty == Ty::ToolCall)
    }

    /// Records `root` as the lowered root of declaration `index`: its condition, or a
    /// value's expression, with its `conversation:` when it has one. A node interned later
    /// that reads it, [`Op::Child`], [`Op::Value`] or [`Op::CallRule`], takes the root's cost,
    /// effect and, for a child or a value, the surfaces it reads; a called rule reads the
    /// surfaces of its argument instead (S-F-25). A `conversation:` that calls a PII finder
    /// gives the node its finder flag and its class too, so the rule that reads it orders its
    /// work by cost (S-B-10); any other `conversation:` adds nothing (KI-440).
    pub fn link(&mut self, index: usize, root: NodeId, conversation: Option<NodeId>) {
        self.roots.insert(index, (root, conversation));
    }

    /// The root of declaration `index`, once it has been lowered.
    pub(crate) fn declaration_root(&self, index: usize) -> Option<NodeId> {
        self.roots.get(&index).map(|&(root, _)| root)
    }

    /// The condition (or value) root and optional `conversation:` root of declaration `index`.
    pub(crate) fn declaration_roots(&self, index: usize) -> Option<(NodeId, Option<NodeId>)> {
        self.roots.get(&index).copied()
    }

    /// Interns an independently verified archive's nodes with its declaration indices
    /// shifted into the combined policy. Returns the new ID of each source node.
    pub(crate) fn append_archive(&mut self, source: &Ir, base: usize) -> Vec<NodeId> {
        let patterns: Vec<_> = source
            .patterns()
            .map(|(_, pattern)| self.intern_pattern(pattern.clone()))
            .collect();
        let mut nodes: Vec<NodeId> = Vec::with_capacity(source.len());
        for (_, node) in source.nodes() {
            let op = node
                .op
                .renumbered(
                    &mut |index| {
                        let (root, conversation) = source.roots[&index];
                        self.link(
                            base + index,
                            nodes[root.index()],
                            conversation.map(|node| nodes[node.index()]),
                        );
                        Some(base + index)
                    },
                    &mut |id| Some(patterns[id.index()]),
                )
                .expect("a verified archive contains its references");
            let children = node.children.iter().map(|id| nodes[id.index()]).collect();
            nodes.push(self.intern(op, children, node.ty.clone()));
        }
        for (&index, &(root, conversation)) in &source.roots {
            self.link(
                base + index,
                nodes[root.index()],
                conversation.map(|node| nodes[node.index()]),
            );
        }
        nodes
    }

    /// The string `id`.
    #[must_use]
    pub fn pattern(&self, id: PatternId) -> &Pattern {
        &self.patterns[id.0 as usize]
    }

    /// The id of `pattern`: the existing one when an equal string was interned.
    ///
    /// # Panics
    ///
    /// When the arena passes `u32::MAX` strings.
    pub fn intern_pattern(&mut self, pattern: Pattern) -> PatternId {
        if let Some(id) = self.pattern_index.get(&pattern) {
            return *id;
        }
        let id = PatternId(u32::try_from(self.patterns.len()).expect("the arena fits u32 indices"));
        let pattern = Arc::new(pattern);
        self.pattern_index.insert(Arc::clone(&pattern), id);
        self.patterns.push(pattern);
        id
    }

    /// Every string, in the order it was interned.
    ///
    /// # Panics
    ///
    /// Never: the arena holds at most `u32::MAX` strings ([`Ir::intern_pattern`]).
    pub fn patterns(&self) -> impl Iterator<Item = (PatternId, &Pattern)> {
        self.patterns.iter().enumerate().map(|(index, pattern)| {
            (
                PatternId(u32::try_from(index).expect("u32 ids")),
                &**pattern,
            )
        })
    }

    /// The facts of `id`.
    #[must_use]
    pub fn facts(&self, id: NodeId) -> &Facts {
        &self.facts[id.index()]
    }

    /// The cost class of `id`'s own operation, its children's left out (S-B-9): a model call's
    /// is the class of the call it sends.
    #[must_use]
    pub fn own_cost(&self, id: NodeId) -> Cost {
        self.facts(id).own_cost
    }

    /// Every node, in the order it was interned.
    ///
    /// # Panics
    ///
    /// When the arena passes `u32::MAX` nodes, which [`Ir::intern`] refuses first.
    pub fn nodes(&self) -> impl Iterator<Item = (NodeId, &Node)> {
        self.nodes.iter().enumerate().map(|(index, node)| {
            (
                NodeId(u32::try_from(index).expect("the arena fits u32 indices")),
                &**node,
            )
        })
    }

    /// The number of distinct nodes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the arena is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The node of `op` over `children`, typed `ty`: the existing node when an equal one was
    /// interned, so equal subexpressions share one node.
    ///
    /// # Panics
    ///
    /// When the arena passes `u32::MAX` nodes.
    pub fn intern(&mut self, op: Op, children: Vec<NodeId>, ty: Ty) -> NodeId {
        // `and` and `or` are n-ary and idempotent: an operand of the same operation is spliced
        // in place and duplicate operand nodes are dropped in first-occurrence order, so
        // `a or (b or c)` and `(a or b) or c` are one node, shared `as`-binding DAGs cannot
        // multiply operands exponentially, and the cost order sees every distinct operand
        // (Boolean order, PM-13).
        let children = if matches!(op, Op::And | Op::Or) {
            let mut flat = Vec::with_capacity(children.len());
            let mut seen = HashSet::with_capacity(children.len());
            for child in children {
                let sub = self.node(child);
                if sub.op == op {
                    for &operand in &sub.children {
                        if seen.insert(operand) {
                            flat.push(operand);
                        }
                    }
                } else if seen.insert(child) {
                    flat.push(child);
                }
            }
            flat
        } else {
            children
        };
        let node = Node {
            op,
            children: children.into_boxed_slice(),
            ty,
        };
        if let Some(id) = self.index.get(&node) {
            return *id;
        }
        let facts = self.derive(&node);
        let id = NodeId(u32::try_from(self.nodes.len()).expect("the arena fits u32 indices"));
        let node = Arc::new(node);
        self.index.insert(Arc::clone(&node), id);
        self.nodes.push(node);
        self.facts.push(facts);
        id
    }

    fn derive(&self, node: &Node) -> Facts {
        let mut free: Vec<u32> = Vec::new();
        let mut surfaces = node.op.surfaces();
        let own_cost = node.op.base_cost(&self.finders, &self.paid_token_aliases);
        let mut cost = own_cost;
        let mut finder = cost == Cost::Finder;
        let mut effect = node.op.effect().is_some();
        if let Op::Var(index) = node.op {
            free.push(index);
        }
        let bound_from = node.op.binds_from();
        for (position, child) in node.children.iter().enumerate() {
            let facts = self.facts(*child);
            let shift = u32::from(bound_from.is_some_and(|from| position >= from));
            free.extend(
                facts
                    .free
                    .iter()
                    .filter(|index| **index >= shift)
                    .map(|index| index - shift),
            );
            surfaces = surfaces.union(facts.surfaces);
            cost = cost.max(facts.cost);
            finder |= facts.finder;
            effect |= facts.effect;
        }
        if let Op::Child(index) | Op::Value(index) | Op::CallRule(index) = node.op
            && let Some((root, conversation)) = self.roots.get(&index)
        {
            let linked = self.facts(*root);
            cost = cost.max(linked.cost);
            finder |= linked.finder;
            effect |= linked.effect;
            if !matches!(node.op, Op::CallRule(_)) {
                surfaces = surfaces.union(linked.surfaces);
            }
            if let Some(conversation) = conversation
                && self.facts(*conversation).finder
            {
                cost = cost.max(self.facts(*conversation).cost);
                finder = true;
            }
        }
        free.sort_unstable();
        free.dedup();
        let hoisted = match node.op {
            Op::Quantifier(_) | Op::Filter | Op::Map => {
                self.invariant_parts(&node.children[1..]).into_boxed_slice()
            }
            _ => Box::default(),
        };
        Facts {
            free: free.into_boxed_slice(),
            surfaces,
            own_cost,
            cost,
            finder,
            effect,
            hoisted,
        }
    }

    /// `body` with its innermost binder (De Bruijn index 0) replaced by `value`, a node read
    /// outside that binder: each read of the binder becomes `value`, and each read of a binder
    /// further out moves one binder in. This is how `e as n` is lowered (S-F-42): every read of
    /// `n` is the node `e`, so it takes `e`'s cost class, effect and error at its own place in
    /// canonical order, and hash-consing still evaluates `e` once.
    ///
    /// # Panics
    ///
    /// When the arena passes `u32::MAX` nodes.
    pub fn instantiate(&mut self, body: NodeId, value: NodeId) -> NodeId {
        let mut done = HashMap::new();
        let mut shifted = HashMap::new();
        self.substitute(body, 0, value, &mut done, &mut shifted)
    }

    fn substitute(
        &mut self,
        id: NodeId,
        depth: u32,
        value: NodeId,
        done: &mut HashMap<(NodeId, u32), NodeId>,
        shifted: &mut HashMap<(NodeId, u32, u32), NodeId>,
    ) -> NodeId {
        if !self.facts(id).free.iter().any(|index| *index >= depth) {
            return id;
        }
        if let Some(found) = done.get(&(id, depth)) {
            return *found;
        }
        let node = Arc::clone(&self.nodes[id.index()]);
        let result = match node.op {
            Op::Var(index) if index == depth => self.shift(value, depth, 0, shifted),
            Op::Var(index) => self.intern(Op::Var(index - 1), Vec::new(), node.ty.clone()),
            _ => {
                let bound_from = node.op.binds_from();
                let mut children = Vec::with_capacity(node.children.len());
                for (position, child) in node.children.iter().enumerate() {
                    let inner = depth + u32::from(bound_from.is_some_and(|from| position >= from));
                    children.push(self.substitute(*child, inner, value, done, shifted));
                }
                self.intern(node.op.clone(), children, node.ty.clone())
            }
        };
        done.insert((id, depth), result);
        result
    }

    /// `id` with every read of a binder at or past `cutoff` moved `by` binders out.
    fn shift(
        &mut self,
        id: NodeId,
        by: u32,
        cutoff: u32,
        done: &mut HashMap<(NodeId, u32, u32), NodeId>,
    ) -> NodeId {
        if by == 0 || !self.facts(id).free.iter().any(|index| *index >= cutoff) {
            return id;
        }
        if let Some(found) = done.get(&(id, by, cutoff)) {
            return *found;
        }
        let node = Arc::clone(&self.nodes[id.index()]);
        let result = if let Op::Var(index) = node.op {
            self.intern(Op::Var(index + by), Vec::new(), node.ty.clone())
        } else {
            let bound_from = node.op.binds_from();
            let mut children = Vec::with_capacity(node.children.len());
            for (position, child) in node.children.iter().enumerate() {
                let inner = cutoff + u32::from(bound_from.is_some_and(|from| position >= from));
                children.push(self.shift(*child, by, inner, done));
            }
            self.intern(node.op.clone(), children, node.ty.clone())
        };
        done.insert((id, by, cutoff), result);
        result
    }

    /// Collects the largest parts of `bodies` that read no binder at or inside the binder's
    /// body (its item), whatever their cost class (S-C-10), except bare reads. Runs iteratively
    /// with a visited set so shared DAGs stay linear and deep trees cannot overflow the stack.
    fn invariant_parts(&self, bodies: &[NodeId]) -> Vec<NodeId> {
        let mut found = Vec::new();
        let mut seen_found: HashSet<NodeId> = HashSet::new();
        let mut visited: HashSet<(NodeId, u32)> = HashSet::new();
        let mut stack: Vec<(NodeId, u32)> = bodies.iter().rev().map(|&body| (body, 0)).collect();
        while let Some((id, depth)) = stack.pop() {
            if !visited.insert((id, depth)) {
                continue;
            }
            let facts = self.facts(id);
            let node = self.node(id);
            let reads_inner = facts.free.iter().any(|index| *index <= depth);
            if !reads_inner {
                let bare = node.op.is_bare_read()
                    || (matches!(
                        node.op,
                        Op::Field(_) | Op::Index(_) | Op::Slice(..) | Op::Expand
                    ) && node
                        .children
                        .iter()
                        .all(|child| self.node(*child).op.is_bare_read()));
                if !bare && seen_found.insert(id) {
                    found.push(id);
                }
                continue;
            }
            // A frame's second child reads the conversation its first child gives, which here
            // depends on the item, so no part of it is the same for every item.
            let children: &[NodeId] = if matches!(node.op, Op::Frame) {
                &node.children[..1]
            } else {
                &node.children
            };
            let bound_from = node.op.binds_from();
            for (position, child) in children.iter().enumerate().rev() {
                let inner = depth + u32::from(bound_from.is_some_and(|from| position >= from));
                stack.push((*child, inner));
            }
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn surface(ir: &mut Ir, surface: Surface) -> NodeId {
        ir.intern(Op::Surface(surface), Vec::new(), surface.ty())
    }

    #[test]
    fn equal_nodes_are_one_node() {
        let mut ir = Ir::default();
        let a = surface(&mut ir, Surface::UserMessages);
        let b = surface(&mut ir, Surface::UserMessages);
        assert_eq!(a, b);
        let item = ir.intern(Op::Var(0), Vec::new(), Ty::Message(View::User));
        let content = ir.intern(Op::Field("content".into()), vec![item], Ty::Text);
        let x = ir.intern(Op::Text("x".into()), Vec::new(), Ty::Text);
        let test = ir.intern(Op::Contains, vec![content, x], Ty::Bool);
        let first = ir.intern(Op::Quantifier(Every::Any), vec![a, test], Ty::Bool);
        let again = ir.intern(Op::Quantifier(Every::Any), vec![b, test], Ty::Bool);
        assert_eq!(first, again);
        assert!(ir.facts(first).free.is_empty());
        assert_eq!(ir.facts(test).free.as_ref(), &[0]);
        assert!(ir.facts(first).surfaces.contains(Surface::UserMessages));
    }

    #[test]
    fn parts_that_do_not_read_the_item_are_hoisted() {
        let mut ir = Ir::default();
        let messages = surface(&mut ir, Surface::UserMessages);
        let name = ir.intern(Op::Text("sh".into()), Vec::new(), Ty::Text);
        let called = ir.intern(Op::Call("function:called_tool"), vec![name], Ty::Bool);
        let item = ir.intern(Op::Var(0), Vec::new(), Ty::Message(View::User));
        let content = ir.intern(Op::Field("content".into()), vec![item], Ty::Text);
        let x = ir.intern(Op::Text("x".into()), Vec::new(), Ty::Text);
        let test = ir.intern(Op::Contains, vec![content, x], Ty::Bool);
        let body = ir.intern(Op::And, vec![test, called], Ty::Bool);
        let any = ir.intern(Op::Quantifier(Every::Any), vec![messages, body], Ty::Bool);
        assert_eq!(ir.facts(any).hoisted.as_ref(), &[called]);
        // String tests and conversation functions are pure (S-B-9).
        assert_eq!(ir.facts(any).cost, Cost::Pure);
    }
}
