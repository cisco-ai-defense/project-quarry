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

//! The LR driver: Lark's LALR parse loop over the exported tables, building the tree as
//! Lark's tree builder does.

use super::lexer::Cursor;
use super::tables::{Action, Rule, Symbol, Tables, tables};
use super::tree::{Child, Node, Position, Span, Token};
use super::{ErrorKind, ParseError, Start};

/// The deepest tree the driver builds, and so the deepest abstract syntax. Later steps walk
/// both recursively, and the bound keeps every walk within a 2 MiB thread stack in a debug
/// build, the largest being a copy of a 590-operand chain (about 1.6 MiB). The deepest texts
/// that parse are about 20% deeper than Python's `DSLParser` loads: 98 nested parentheses
/// (Python 81), 73 comprehensions (60), 73 calls (60), 99 indexes (82), 295 arrays (243) and
/// 591 chained `not`, `+` or `if`/`else` operands (486).
pub(crate) const MAX_DEPTH: u32 = 600;

/// The tree of `text` read from `start`.
pub(crate) fn parse(text: &str, start: Start) -> Result<Node<'_>, ParseError> {
    let tables = tables();
    let (start_state, end_state) = tables.entry(start);
    let mut parser = Parser {
        tables,
        cursor: Cursor::new(text),
        states: vec![start_state],
        values: Vec::new(),
    };
    loop {
        let state = parser.top();
        let lexeme = match parser.cursor.next(tables, tables.states[state].lexer) {
            Ok(lexeme) => lexeme,
            Err(error) => return Err(parser.error(error.kind, error.position)),
        };
        let Some(lexeme) = lexeme else {
            // Python reports the end of the text where its trailing whitespace starts.
            let end = parser.cursor.end();
            if let Some(Child::Node(node)) = parser.feed(tables.end, None, end, end_state)? {
                return Ok(node);
            }
            return Err(parser.error(ErrorKind::UnexpectedEnd, end));
        };
        let token = Token {
            terminal: tables.terminal_name(lexeme.terminal),
            text: parser.cursor.text(lexeme.span),
            span: lexeme.span,
        };
        parser.feed(lexeme.terminal, Some(token), lexeme.span.start, end_state)?;
    }
}

struct Parser<'s> {
    tables: &'static Tables,
    cursor: Cursor<'s>,
    states: Vec<usize>,
    values: Vec<Child<'s>>,
}

impl<'s> Parser<'s> {
    fn top(&self) -> usize {
        // The stack always holds the start state below every pushed state.
        self.states.last().copied().unwrap_or_default()
    }

    /// The error `kind` at `position`, listing the terminals the parser accepts in its
    /// current state, as Lark's `accepts()` gives them.
    fn error(&self, kind: ErrorKind, position: Position) -> ParseError {
        ParseError {
            kind,
            position,
            expected: self.tables.accepts(&self.states),
        }
    }

    /// Feeds one terminal: reduces while the state says so, then shifts it. `$END` (no token)
    /// reduces until the end state and returns the parsed value.
    fn feed(
        &mut self,
        symbol: Symbol,
        token: Option<Token<'s>>,
        at: Position,
        end_state: usize,
    ) -> Result<Option<Child<'s>>, ParseError> {
        loop {
            let state = self.top();
            let Some(&action) = self.tables.states[state].actions.get(&symbol) else {
                // Like Lark, the error reads the state the reductions so far have reached.
                let kind = match &token {
                    Some(token) => ErrorKind::UnexpectedToken {
                        terminal: token.terminal,
                        text: token.text.to_owned(),
                    },
                    None => ErrorKind::UnexpectedEnd,
                };
                return Err(self.error(kind, at));
            };
            match action {
                Action::Shift(next) => {
                    // Lark's tables never shift `$END`; a token is always present here.
                    let Some(token) = token else {
                        return Err(self.error(ErrorKind::UnexpectedEnd, at));
                    };
                    self.states.push(next);
                    self.values.push(Child::Token(token));
                    return Ok(None);
                }
                Action::Reduce(rule) => {
                    let tables = self.tables;
                    let rule = &tables.rules[rule];
                    let split = self.values.len() - rule.len;
                    let children = self.values.split_off(split);
                    self.states.truncate(self.states.len() - rule.len);
                    let value = build(rule, children, at)?;
                    let Some(&Action::Shift(next)) =
                        self.tables.states[self.top()].actions.get(&rule.origin)
                    else {
                        return Err(self.error(ErrorKind::UnexpectedEnd, at));
                    };
                    self.states.push(next);
                    if token.is_none() && next == end_state {
                        return Ok(Some(value));
                    }
                    self.values.push(value);
                }
            }
        }
    }
}

/// The value of one reduction, as Lark's wrappers for the rule build it: the child filter
/// keeps, inlines and pads children, then a single-child `?rule` collapses to its child.
///
/// A left-recursive helper (`_list: _list "," item | item`, as Lark writes `item*`) is
/// inlined by moving its vectors into the result and appending the new children, as Lark's
/// `ChildFilterLALR` reuses the first child's list, so a list of n items costs O(n).
fn build<'s>(
    rule: &'static Rule,
    children: Vec<Child<'s>>,
    at: Position,
) -> Result<Child<'s>, ParseError> {
    let span = match (
        children.first().and_then(Child::span),
        children.last().and_then(Child::span),
    ) {
        (Some(first), Some(last)) => first.to(last),
        _ => Span { start: at, end: at },
    };
    // The deepest child, so far; an inlined helper's children are one level below it.
    let mut deepest = 0;
    let (mut kept, punctuation) = match &rule.include {
        None => {
            deepest = children.iter().map(depth).max().unwrap_or(0);
            (children, Vec::new())
        }
        Some(include) => {
            let mut slots: Vec<Option<Child<'s>>> = children.into_iter().map(Some).collect();
            let mut kept = Vec::new();
            let mut punctuation = Vec::new();
            let mut items = include.iter().peekable();
            for (index, slot) in slots.iter_mut().enumerate() {
                let Some(item) = items.next_if(|item| item.index == index) else {
                    // The table load checked that every child the filter drops is a token.
                    if let Some(Child::Token(token)) = slot.take() {
                        punctuation.push(token);
                    }
                    continue;
                };
                kept.extend((0..item.missing_before).map(|_| Child::Missing));
                match slot.take() {
                    Some(Child::Node(helper)) if item.expand => {
                        deepest = deepest.max(helper.depth - 1);
                        if kept.is_empty() && punctuation.is_empty() {
                            kept = helper.children;
                            punctuation = helper.punctuation;
                        } else {
                            kept.extend(helper.children);
                            punctuation.extend(helper.punctuation);
                        }
                    }
                    Some(child) => {
                        deepest = deepest.max(depth(&child));
                        kept.push(child);
                    }
                    None => {}
                }
            }
            kept.extend((0..rule.missing_after).map(|_| Child::Missing));
            (kept, punctuation)
        }
    };
    if rule.expand_single
        && kept.len() == 1
        && let Some(child) = kept.pop()
    {
        return Ok(child);
    }
    let depth = 1 + deepest;
    if depth > MAX_DEPTH {
        return Err(ParseError {
            kind: ErrorKind::NestedTooDeeply,
            position: at,
            expected: Vec::new(),
        });
    }
    Ok(Child::Node(Node {
        kind: &rule.kind,
        span,
        children: kept,
        punctuation,
        depth,
    }))
}

/// The depth of a child: its node's, or 0 for a token or a placeholder.
fn depth(child: &Child<'_>) -> u32 {
    match child {
        Child::Node(node) => node.depth,
        _ => 0,
    }
}
