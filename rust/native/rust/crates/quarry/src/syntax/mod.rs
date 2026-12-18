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

//! Parsing: rule text to a syntax tree.
//!
//! An LR driver runs over the tables `tools/generate_frontend_grammar.py` exports from the
//! Lark grammar in `tools/frontend_grammar.py`, with the contextual lexer and the tree shapes Lark
//! uses, so a text parses exactly when Lark parses it and gives the same tree. The exported
//! grammar adds the contract's two spellings that Python rejects: `==` beside `=`, which is
//! canonical (S-A-9, S-F-34), with the syntax tree recording which spelling a comparison
//! used, and the `load` parameter marker (S-F-7, S-F-10).
//!
//! [`parse_tree`] gives the concrete tree ([`tree`]); [`parse_rule`] and [`parse_module`]
//! give the abstract one ([`ast`]). Every node carries its byte and line/column [`Span`].

pub mod ast;
mod lexer;
pub(crate) use lexer::python_whitespace;
mod parser;
pub(crate) mod report;
mod tables;
#[cfg(test)]
mod tests;
pub mod tree;

use std::fmt;

use crate::foundation::quoting::py_repr_str;

pub use tree::{Position, Span};

/// What a text is parsed as: the grammar's two start symbols.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    /// One rule (the grammar's `start`).
    Rule = 0,
    /// One or more rules and private values (the grammar's `module`), as a rule file is read.
    Module = 1,
}

/// The concrete syntax tree of `text`.
///
/// # Errors
///
/// A [`ParseError`] when `text` is not a `start` declaration.
pub fn parse_tree(text: &str, start: Start) -> Result<tree::Node<'_>, ParseError> {
    parser::parse(text, start)
}

/// The rule `text` declares.
///
/// # Errors
///
/// A [`ParseError`] when `text` is not one rule, or the rule has no `condition:`.
pub fn parse_rule(text: &str) -> Result<ast::Rule, ParseError> {
    ast::rule(&parser::parse(text, Start::Rule)?)
}

/// The declarations of a module, as a rule file holds them.
///
/// # Errors
///
/// A [`ParseError`] when `text` is not a module, or one of its rules has no `condition:`.
pub fn parse_module(text: &str) -> Result<ast::Module, ParseError> {
    ast::module(&parser::parse(text, Start::Module)?)
}

/// A text that does not parse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    /// What went wrong.
    pub kind: ErrorKind,
    /// Where: the unexpected character or token; for the end of the text, after its last
    /// character that is not whitespace, as Python reports it; the rule, for a missing
    /// condition.
    pub position: Position,
    /// The terminals the parser accepts there, by name, sorted, as Lark's `accepts()` lists
    /// them; empty for [`ErrorKind::NestedTooDeeply`] and [`ErrorKind::MissingCondition`].
    pub expected: Vec<&'static str>,
}

/// The kind of a [`ParseError`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// No terminal of the grammar starts with this character.
    UnexpectedCharacter(char),
    /// A token the grammar does not allow here.
    UnexpectedToken {
        /// The token's terminal, such as `IDENTIFIER`.
        terminal: &'static str,
        /// The token's text.
        text: String,
    },
    /// The text ends where the grammar needs more.
    UnexpectedEnd,
    /// The tree would be deeper than the driver builds (about 98 nested parentheses or 591
    /// chained operands, above Python's limits).
    NestedTooDeeply,
    /// A rule has no `condition:` (S-F-1).
    MissingCondition,
    /// The AST builder rejected a source value after the grammar accepted it.
    Transform(String),
    /// The tree has a shape the abstract syntax does not read: a defect of this crate, not
    /// of the text.
    Internal(&'static str),
}

impl ParseError {
    /// The message as Quarry's reporter words it, with the line of `text` around
    /// the position and a caret under it: `Unexpected token 'x' at line 2, column 1.`, the
    /// context, then `Expected one of: ...`.
    #[must_use]
    pub fn message(&self, text: &str) -> String {
        let message = self.to_string();
        if !self.position_is_reported() {
            return message;
        }
        let Some(context) = context(text, self.position.offset) else {
            return message;
        };
        match message.split_once('\n') {
            Some((first, rest)) => format!("{first}\n{context}\n{rest}"),
            None => format!("{message}\n{context}"),
        }
    }

    fn position_is_reported(&self) -> bool {
        matches!(
            self.kind,
            ErrorKind::UnexpectedCharacter(_)
                | ErrorKind::UnexpectedToken { .. }
                | ErrorKind::UnexpectedEnd
        )
    }
}

/// The source line around byte `offset` of `text`, at most 40 characters on each side, with
/// a caret under the position, as Quarry's `_context` writes it.
fn context(text: &str, offset: usize) -> Option<String> {
    let offset = offset.min(text.len());
    if !text.is_char_boundary(offset) {
        return None;
    }
    let (head, tail) = text.split_at(offset);
    let before: String = {
        let chars: Vec<char> = head.chars().collect();
        let window: String = chars[chars.len().saturating_sub(40)..].iter().collect();
        window.rsplit('\n').next().unwrap_or_default().to_owned()
    };
    let after: String = tail
        .chars()
        .take(40)
        .collect::<String>()
        .split('\n')
        .next()
        .unwrap_or_default()
        .to_owned();
    // Python's `expandtabs()` restarts eight-column tab stops after a carriage return.
    let mut width = 0;
    let mut line_start = 0;
    for character in before.chars() {
        match character {
            '\t' => width += 8 - (width - line_start) % 8,
            '\r' => {
                width += 1;
                line_start = width;
            }
            _ => width += 1,
        }
    }
    Some(format!("{before}{after}\n{}^", " ".repeat(width)))
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.kind == ErrorKind::MissingCondition {
            // As Python words it, without a position: the whole rule lacks the block.
            return f.write_str("rule requires a condition");
        }
        let Position { line, column, .. } = self.position;
        let found = match &self.kind {
            ErrorKind::UnexpectedCharacter(character) => {
                format!("character {}", py_repr_str(&character.to_string()))
            }
            ErrorKind::UnexpectedToken { text, .. } => format!("token {}", py_repr_str(text)),
            ErrorKind::UnexpectedEnd => "end of the rule".to_owned(),
            ErrorKind::MissingCondition => unreachable!("written above"),
            ErrorKind::Transform(reason) => return f.write_str(reason),
            ErrorKind::NestedTooDeeply => {
                return write!(
                    f,
                    "line {line}, column {column}: the rule is nested too deeply to parse; \
                     split it into several rules"
                );
            }
            ErrorKind::Internal(node) => {
                return write!(
                    f,
                    "line {line}, column {column}: internal error: unexpected `{node}` syntax"
                );
            }
        };
        write!(f, "Unexpected {found} at line {line}, column {column}.")?;
        if !self.expected.is_empty() {
            let tables = tables::tables();
            let mut spellings: Vec<String> = self
                .expected
                .iter()
                .map(|name| tables.describe(name))
                .collect();
            spellings.sort();
            spellings.dedup();
            write!(f, "\nExpected one of: {}", spellings.join(", "))?;
        }
        Ok(())
    }
}

impl std::error::Error for ParseError {}
