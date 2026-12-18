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

//! The contextual lexer, as Lark's `ContextualLexer` reads text.
//!
//! The parser state picks one lexer record; at the cursor the first terminal of the record's
//! scanner order that matches wins, with no longest-match rule across terminals. Each
//! terminal matches by its reviewed policy ([`Recognizer`]). A terminal the record skips
//! (whitespace, newlines, comments) is consumed and the next one tried; a matched terminal
//! with an `Unless` entry becomes the first literal that equals its whole text.

use super::tables::{Lexer, Recognizer, Symbol, Tables, tables};
use super::tree::{Position, Span};
use super::{ErrorKind, ParseError};

/// A token as the lexer reads it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lexeme {
    pub terminal: Symbol,
    pub span: Span,
}

/// The cursor over one source text.
pub(crate) struct Cursor<'s> {
    text: &'s str,
    at: Position,
}

impl<'s> Cursor<'s> {
    pub fn new(text: &'s str) -> Self {
        Cursor {
            text,
            at: Position {
                offset: 0,
                line: 1,
                column: 1,
            },
        }
    }

    /// Where Python reports the end of the text: after its last character that is not
    /// whitespace (`len(text.rstrip())`). The cursor must be at the end of the text.
    pub fn end(&self) -> Position {
        let offset = self.text.trim_end_matches(python_whitespace).len();
        let line_start = self.text[..offset].rfind('\n').map_or(0, |at| at + 1);
        let stripped_lines = self.text[offset..].matches('\n').count();
        Position {
            offset,
            line: self.at.line - count(stripped_lines),
            column: 1 + count(self.text[line_start..offset].chars().count()),
        }
    }

    /// The text of `span`.
    pub fn text(&self, span: Span) -> &'s str {
        &self.text[span.start.offset..span.end.offset]
    }

    /// The next token the lexer of `lexer` reads, or `None` at the end of the text.
    pub fn next(
        &mut self,
        tables: &'static Tables,
        lexer: usize,
    ) -> Result<Option<Lexeme>, ParseError> {
        let record = &tables.lexers[lexer];
        while self.at.offset < self.text.len() {
            let Some((terminal, end)) = self.scan(tables, record) else {
                return Err(self.unexpected(tables));
            };
            let start = self.at;
            self.advance(end);
            if record.ignore.contains(&terminal) {
                continue;
            }
            let span = Span {
                start,
                end: self.at,
            };
            let terminal = self.unless(tables, record, terminal, span);
            return Ok(Some(Lexeme { terminal, span }));
        }
        Ok(None)
    }

    /// The first scanner terminal that matches at the cursor, with the end of its match.
    fn scan(&self, tables: &Tables, record: &Lexer) -> Option<(Symbol, usize)> {
        let bytes = self.text.as_bytes();
        record.scanner.iter().find_map(|&terminal| {
            let end = recognize(
                &tables.terminals[terminal as usize].recognizer,
                self.text,
                bytes,
                self.at.offset,
            );
            (end > self.at.offset).then_some((terminal, end))
        })
    }

    /// The literal a matched terminal's text names in this lexer, if any, else the terminal.
    fn unless(&self, tables: &Tables, record: &Lexer, terminal: Symbol, span: Span) -> Symbol {
        let text = self.text(span);
        let Some(targets) = record.unless.get(&terminal) else {
            return terminal;
        };
        targets
            .iter()
            .copied()
            .find(|&target| {
                matches!(&tables.terminals[target as usize].recognizer, Recognizer::Literal(spelling) if spelling == text)
            })
            .unwrap_or(terminal)
    }

    /// Moves the cursor to byte `end`, counting lines and columns as Lark does: a line ends
    /// at each `\n`, and columns count characters.
    fn advance(&mut self, end: usize) {
        for character in self.text[self.at.offset..end].chars() {
            if character == '\n' {
                self.at.line += 1;
                self.at.column = 1;
            } else {
                self.at.column += 1;
            }
        }
        self.at.offset = end;
    }

    /// The error at a cursor where no terminal of the state's lexer matches. Like Lark, it
    /// names the token the root lexer reads there, if any; the parser adds the terminals it
    /// accepts.
    fn unexpected(&self, tables: &'static Tables) -> ParseError {
        let root = &tables.lexers[tables.root_lexer];
        let kind = match self.scan(tables, root) {
            Some((terminal, end)) => {
                let mut probe = Cursor {
                    text: self.text,
                    at: self.at,
                };
                probe.advance(end);
                let span = Span {
                    start: self.at,
                    end: probe.at,
                };
                let terminal = self.unless(tables, root, terminal, span);
                ErrorKind::UnexpectedToken {
                    terminal: tables.terminal_name(terminal),
                    text: self.text(span).to_owned(),
                }
            }
            None => ErrorKind::UnexpectedCharacter(
                self.text[self.at.offset..].chars().next().unwrap_or('\0'),
            ),
        };
        ParseError {
            kind,
            position: self.at,
            expected: Vec::new(),
        }
    }
}

/// The end of the match of `recognizer` at byte `at`; `at` when it does not match.
fn recognize(recognizer: &Recognizer, text: &str, bytes: &[u8], at: usize) -> usize {
    let s = Scan { text, bytes };
    match recognizer {
        Recognizer::Literal(spelling) => s.prefix(at, spelling),
        Recognizer::Ordered(alternatives) => alternatives
            .iter()
            .map(|alternative| s.prefix(at, alternative))
            .find(|&end| end > at)
            .unwrap_or(at),
        Recognizer::ArgName => s.arg_name(at),
        Recognizer::BindingName => s.binding_name(at),
        Recognizer::Newlines => s.newlines(at),
        Recognizer::DollarName => s.dollar_name(at),
        Recognizer::QuotedString => s.quoted_string(at),
        Recognizer::Whitespace => s.skip(at, b" \t\x0c\r\n"),
        Recognizer::Identifier => {
            if s.guarded(at, &["right_after"]) {
                at
            } else {
                s.name_end(at)
            }
        }
        Recognizer::MetadataKey => s.metadata_key(at),
        Recognizer::SignedInt => s.signed_int(at),
        Recognizer::Number => s.number(at),
        Recognizer::ParamName => s.param_name(at),
        Recognizer::LineComment => s.line_comment(at),
        Recognizer::StartEarly => s.start_early(at),
    }
}

/// Character tests over one text, by byte offset.
struct Scan<'s> {
    text: &'s str,
    bytes: &'s [u8],
}

impl Scan<'_> {
    fn byte(&self, at: usize) -> Option<u8> {
        self.bytes.get(at).copied()
    }

    /// The end of `spelling` at `at`; `at` when the text does not start with it there.
    fn prefix(&self, at: usize, spelling: &str) -> usize {
        if self.bytes[at..].starts_with(spelling.as_bytes()) {
            at + spelling.len()
        } else {
            at
        }
    }

    /// `ARG_NAME`: a name followed by `=` that is not `==`, across spaces, tabs and line
    /// breaks, which are not consumed.
    fn arg_name(&self, at: usize) -> usize {
        let end = self.name_end(at);
        let tail = self.skip(end, b" \t\r\n");
        if end > at && self.byte(tail) == Some(b'=') && self.byte(tail + 1) != Some(b'=') {
            end
        } else {
            at
        }
    }

    /// `VAR_NAME`: a name that is not a block header, one of these words followed by spaces
    /// or tabs and `:`.
    fn binding_name(&self, at: usize) -> usize {
        const HEADERS: [&str; 9] = [
            "condition",
            "collect",
            "conversation",
            "imports",
            "strings",
            "variables",
            "metadata",
            "parameters",
            "value",
        ];
        let header = HEADERS.iter().any(|word| {
            self.prefix(at, word) > at
                && self.byte(self.skip(at + word.len(), b" \t")) == Some(b':')
        });
        if header { at } else { self.name_end(at) }
    }

    /// `NEWLINE`: one or more line feeds, each optionally after a carriage return.
    fn newlines(&self, at: usize) -> usize {
        let mut end = at;
        loop {
            let tail = if self.byte(end) == Some(b'\r') {
                end + 1
            } else {
                end
            };
            if self.byte(tail) != Some(b'\n') {
                return end;
            }
            end = tail + 1;
        }
    }

    /// `STRING_VAR`: `$` and a name.
    fn dollar_name(&self, at: usize) -> usize {
        if self.byte(at) == Some(b'$') && self.name_end(at + 1) > at + 1 {
            self.name_end(at + 1)
        } else {
            at
        }
    }

    /// `STRING`: up to the first closing quote after an even run of backslashes, on one line.
    fn quoted_string(&self, at: usize) -> usize {
        if self.byte(at) != Some(b'"') {
            return at;
        }
        let mut backslashes = 0usize;
        for (index, &byte) in self.bytes.iter().enumerate().skip(at + 1) {
            match byte {
                b'\n' => return at,
                b'"' if backslashes.is_multiple_of(2) => return index + 1,
                b'\\' => backslashes += 1,
                _ => backslashes = 0,
            }
        }
        at
    }

    /// `METADATA_KEY`: a name other than five block words, followed by spaces or tabs and `=`.
    fn metadata_key(&self, at: usize) -> usize {
        if self.guarded(
            at,
            &["condition", "collect", "strings", "variables", "parameters"],
        ) {
            return at;
        }
        let end = self.name_end(at);
        if end > at && self.byte(self.skip(end, b" \t")) == Some(b'=') {
            end
        } else {
            at
        }
    }

    /// `SIGNED_INT`: an optionally negative integer followed by whitespace and `:` or `]`.
    fn signed_int(&self, at: usize) -> usize {
        let digits = if self.byte(at) == Some(b'-') {
            at + 1
        } else {
            at
        };
        let end = self.digits(digits);
        if end > digits
            && matches!(
                self.byte(self.skip_python_whitespace(end)),
                Some(b':' | b']')
            )
        {
            end
        } else {
            at
        }
    }

    /// `PARAM_NAME`: a name other than `condition` and `params`; the binding markers `policy`
    /// and `load` are names only where a `:` follows them, as the next parameter's name.
    fn param_name(&self, at: usize) -> usize {
        let marker = ["policy", "load"].iter().any(|&word| {
            self.guarded(at, &[word]) && self.byte(self.skip(at + word.len(), b" \t")) != Some(b':')
        });
        if marker || self.guarded(at, &["condition", "params"]) {
            at
        } else {
            self.name_end(at)
        }
    }

    /// `LINE_COMMENT`: `//` up to a carriage return or line feed.
    fn line_comment(&self, at: usize) -> usize {
        if self.prefix(at, "//") == at {
            return at;
        }
        self.bytes[at + 2..]
            .iter()
            .position(|&byte| byte == b'\r' || byte == b'\n')
            .map_or(self.bytes.len(), |offset| at + 2 + offset)
    }

    /// `START_EARLY`: `start`, spaces or tabs, and `early` not followed by a name character.
    fn start_early(&self, at: usize) -> usize {
        let gap = self.prefix(at, "start");
        let word = self.skip(gap, b" \t");
        let end = self.prefix(word, "early");
        let tail_is_name = self
            .byte(end)
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
        if gap == at || word == gap || end == word || tail_is_name {
            at
        } else {
            end
        }
    }

    /// The end of the ASCII name `[A-Za-z_][A-Za-z0-9_]*` at `at`; `at` when there is none.
    fn name_end(&self, at: usize) -> usize {
        match self.byte(at) {
            Some(byte) if byte.is_ascii_alphabetic() || byte == b'_' => {
                at + 1
                    + self.bytes[at + 1..]
                        .iter()
                        .take_while(|byte| byte.is_ascii_alphanumeric() || **byte == b'_')
                        .count()
            }
            _ => at,
        }
    }

    /// The offset after the run of bytes from `set` at `at`.
    fn skip(&self, at: usize, set: &[u8]) -> usize {
        at + self.bytes.get(at..).map_or(0, |rest| {
            rest.iter().take_while(|byte| set.contains(byte)).count()
        })
    }

    fn digits(&self, at: usize) -> usize {
        self.skip(at, b"0123456789")
    }

    /// The offset after the run of characters Python's `\s` matches in a str pattern.
    fn skip_python_whitespace(&self, at: usize) -> usize {
        let rest = &self.text[at..];
        let run: usize = rest
            .chars()
            .take_while(|&c| python_whitespace(c))
            .map(char::len_utf8)
            .sum();
        at + run
    }

    /// Whether one of `words` starts at `at` and ends at a word boundary, as Python's `\b`
    /// reads it (see [`python_word`]).
    fn guarded(&self, at: usize, words: &[&str]) -> bool {
        words.iter().any(|word| {
            let end = at + word.len();
            self.bytes[at..].starts_with(word.as_bytes())
                && !self.text[end..].chars().next().is_some_and(python_word)
        })
    }

    /// Lark's `NUMBER`: digits with an exponent, or a decimal with an optional exponent, or
    /// digits, tried in that order as Python's regex alternation tries them.
    fn number(&self, at: usize) -> usize {
        let integer = self.digits(at);
        if integer > at {
            let exponent = self.exponent(integer);
            if exponent > integer {
                return exponent;
            }
        }
        let decimal = if integer > at && self.byte(integer) == Some(b'.') {
            self.digits(integer + 1)
        } else if integer == at && self.byte(at) == Some(b'.') && self.digits(at + 1) > at + 1 {
            self.digits(at + 1)
        } else {
            at
        };
        if decimal > at {
            let exponent = self.exponent(decimal);
            if exponent > decimal {
                exponent
            } else {
                decimal
            }
        } else {
            integer
        }
    }

    /// The end of an exponent `[eE][+-]?[0-9]+` at `at`; `at` when there is none.
    fn exponent(&self, at: usize) -> usize {
        if !matches!(self.byte(at), Some(b'e' | b'E')) {
            return at;
        }
        let sign = if matches!(self.byte(at + 1), Some(b'+' | b'-')) {
            at + 2
        } else {
            at + 1
        };
        let end = self.digits(sign);
        if end > sign { end } else { at }
    }
}

/// A character Python's `\s` matches in a str pattern: `str.isspace()` on the interpreter
/// the tables were exported with.
pub(crate) fn python_whitespace(c: char) -> bool {
    tables().python_space.contains(c)
}

/// A word character for Python's `\b`: `_` or `str.isalnum()` on the interpreter the tables
/// were exported with. Rust's `char::is_alphanumeric` differs from it, for example on U+0345.
fn python_word(c: char) -> bool {
    tables().python_word.contains(c)
}

/// A line or column count; a text has fewer than 2^32 lines and characters per line in
/// practice, and a larger count saturates.
fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matched<'t>(recognizer: &Recognizer, text: &'t str) -> &'t str {
        &text[..recognize(recognizer, text, text.as_bytes(), 0)]
    }

    #[test]
    fn numbers_follow_the_ordered_alternation() {
        for (text, expected) in [
            ("12", "12"),
            ("1.5", "1.5"),
            ("1.", "1."),
            (".5", ".5"),
            ("1e5", "1e5"),
            ("1e", "1"),
            ("1.5e-3x", "1.5e-3"),
            ("1.5e", "1.5"),
            (".", ""),
            ("-1", ""),
        ] {
            assert_eq!(matched(&Recognizer::Number, text), expected, "{text}");
        }
    }

    #[test]
    fn strings_end_at_an_even_run_of_backslashes() {
        let r = Recognizer::QuotedString;
        assert_eq!(matched(&r, r#""a\"b" c"#), r#""a\"b""#);
        assert_eq!(matched(&r, r#""a\\" b""#), r#""a\\""#);
        assert_eq!(matched(&r, "\"a\nb\""), "");
        assert_eq!(matched(&r, "\"open"), "");
        assert_eq!(matched(&r, "\"é\" x"), "\"é\"");
    }

    #[test]
    fn lookaheads_do_not_consume() {
        assert_eq!(matched(&Recognizer::ArgName, "name = 1"), "name");
        assert_eq!(matched(&Recognizer::ArgName, "name\n= 1"), "name");
        assert_eq!(matched(&Recognizer::ArgName, "name == 1"), "");
        assert_eq!(matched(&Recognizer::MetadataKey, "key\t= \"v\""), "key");
        assert_eq!(matched(&Recognizer::MetadataKey, "key\n= \"v\""), "");
        assert_eq!(matched(&Recognizer::MetadataKey, "condition = \"v\""), "");
        assert_eq!(
            matched(&Recognizer::MetadataKey, "conditions = \"v\""),
            "conditions"
        );
        assert_eq!(matched(&Recognizer::SignedInt, "-3 ]"), "-3");
        assert_eq!(matched(&Recognizer::SignedInt, "3\u{a0}:"), "3");
        assert_eq!(matched(&Recognizer::SignedInt, "3 )"), "");
    }

    #[test]
    fn keyword_guards() {
        assert_eq!(matched(&Recognizer::Identifier, "right_after"), "");
        assert_eq!(
            matched(&Recognizer::Identifier, "right_afterx"),
            "right_afterx"
        );
        assert_eq!(matched(&Recognizer::BindingName, "condition :"), "");
        assert_eq!(
            matched(&Recognizer::BindingName, "condition = 1"),
            "condition"
        );
        assert_eq!(matched(&Recognizer::ParamName, "policy"), "");
        assert_eq!(matched(&Recognizer::ParamName, "policy :"), "policy");
        assert_eq!(matched(&Recognizer::ParamName, "params"), "");
        assert_eq!(matched(&Recognizer::ParamName, "load\n"), "");
        assert_eq!(matched(&Recognizer::ParamName, "load\t:"), "load");
        assert_eq!(matched(&Recognizer::ParamName, "loader"), "loader");
        // `\b` follows Python's `str.isalnum()`: U+0345 is no word character there.
        assert_eq!(matched(&Recognizer::Identifier, "right_after\u{345}"), "");
        assert_eq!(
            matched(&Recognizer::Identifier, "right_afteré"),
            "right_after"
        );
        assert_eq!(
            matched(&Recognizer::StartEarly, "start \t early"),
            "start \t early"
        );
        assert_eq!(matched(&Recognizer::StartEarly, "start early_x"), "");
        assert_eq!(matched(&Recognizer::StartEarly, "start\nearly"), "");
    }

    #[test]
    fn layout_terminals() {
        assert_eq!(matched(&Recognizer::Newlines, "\r\n\n\rx"), "\r\n\n");
        assert_eq!(
            matched(&Recognizer::Whitespace, " \t\u{c}\r\n\u{b}"),
            " \t\u{c}\r\n"
        );
        assert_eq!(
            matched(&Recognizer::LineComment, "// a\u{2028}b\r\nc"),
            "// a\u{2028}b"
        );
        assert_eq!(matched(&Recognizer::DollarName, "$a_1 "), "$a_1");
        assert_eq!(matched(&Recognizer::DollarName, "$1"), "");
    }
}
