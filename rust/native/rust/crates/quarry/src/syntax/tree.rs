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

//! The concrete syntax tree, in the shape Lark's parse tree has for the same text.
//!
//! A node is named by its rule's alias or, without one, its rule; helper rules are inlined,
//! single-child `?rule`s collapse to their child and an omitted `[optional]` is a
//! [`Child::Missing`], all as Lark builds them. Lark drops anonymous punctuation such as `(`,
//! `and` or `==`; this tree keeps each such token in the node's [`Node::punctuation`], so the
//! spelling of an operator survives.

/// A place in the source text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Position {
    /// The byte offset from the start of the text.
    pub offset: usize,
    /// The line, from 1.
    pub line: u32,
    /// The column, from 1, counted in characters as Lark counts them.
    pub column: u32,
}

/// The text from `start` up to, not including, `end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// Where the text starts.
    pub start: Position,
    /// Where the text ends.
    pub end: Position,
}

impl Span {
    /// The span from the start of `self` to the end of `other`.
    #[must_use]
    pub fn to(self, other: Span) -> Span {
        Span {
            start: self.start,
            end: other.end,
        }
    }
}

/// One token of the source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token<'s> {
    /// The terminal's name in the grammar, such as `IDENTIFIER` or `EQUAL`.
    pub terminal: &'static str,
    /// The token's text.
    pub text: &'s str,
    /// Where the token is.
    pub span: Span,
}

/// A child of a node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Child<'s> {
    /// A node.
    Node(Node<'s>),
    /// A token Lark keeps in the tree.
    Token(Token<'s>),
    /// An omitted `[optional]` part.
    Missing,
}

/// One node of the tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node<'s> {
    /// The rule's alias or, without one, the rule's name, such as `eq_op` or `or_expr`.
    pub kind: &'static str,
    /// The text the node covers, its punctuation included.
    pub span: Span,
    /// The children Lark's tree has, in order.
    pub children: Vec<Child<'s>>,
    /// The tokens Lark's tree drops, in order.
    pub punctuation: Vec<Token<'s>>,
    /// The number of nodes on the deepest path from this node, itself included.
    pub(crate) depth: u32,
}

impl Child<'_> {
    /// Where the child is; `None` for [`Child::Missing`].
    #[must_use]
    pub fn span(&self) -> Option<Span> {
        match self {
            Child::Node(node) => Some(node.span),
            Child::Token(token) => Some(token.span),
            Child::Missing => None,
        }
    }
}
