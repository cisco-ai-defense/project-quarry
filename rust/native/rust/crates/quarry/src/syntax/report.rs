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

//! Syntax errors in a rule with the canonical form that fixes each error
//! (S-G-24 `guidance` and `following`).
//!
//! Each error reads `Unexpected <token> at line L, column C. <one sentence naming the
//! canonical form>.`, then the source line with a caret, then what could follow. A documented
//! spelling swap, such as `&&` for `and`, is answered from the catalog's rejected spellings
//! (`rejected_spellings`); a mistake that depends on where it stands, such as a block named
//! `match:`, by one hint below; a misspelled keyword by the nearest keywords (`suggestions`).
//!
//! An answer that names a fix also says how to apply it to the text. Applying it and parsing
//! again finds the next mistake, so one load reports each mistake, up to
//! [`MAX_SYNTAX_ERRORS`]. Collection stops at the first error with no known fix, since
//! guessing past it would report errors the author never made.

use std::collections::BTreeSet;

use regex::Regex;

use super::tables::tables;
use super::{ErrorKind, ParseError, Position, Start, context, parser};
use crate::check::close_matches_within;
use crate::foundation::catalog::RejectedSpelling;
use crate::foundation::catalog::catalog;
use crate::foundation::catalog::rejection_guidance;
use crate::foundation::process::PerProcess;
use crate::foundation::quoting::py_repr_str;
use crate::load::Guidance;
use crate::template::pyjinja::py_isspace;

/// The most syntax errors one parse reports, so a garbled text cannot flood a response.
pub(crate) const MAX_SYNTAX_ERRORS: usize = 10;

/// The block headers, in the order a fix lists them.
const BLOCK_HEADERS: [&str; 7] = [
    "imports:",
    "metadata:",
    "strings:",
    "variables:",
    "parameters:",
    "condition:",
    "collect:",
];
/// Block names authors bring from other rule languages for what Quarry calls `condition:`.
const CONDITION_ALIASES: [&str; 3] = ["match", "when", "events"];
/// The surfaces a fix names when it tells an author what a quantifier ranges over.
const COMMON_SURFACES: &str = "`messages`, `user_messages`, `assistant_messages` or `tool_calls`";
/// A string literal as an author spells it.
const STRING: &str = r#""(?:\\.|[^"\\\n])*""#;

/// One syntax error as reported: where it is in the author's text, its message and its fix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Reported {
    /// The token it is at, in the original text.
    pub position: Position,
    /// `Unexpected ... at line L, column C.`, the fix sentence, the context and what could
    /// follow.
    pub message: String,
    /// The structured fix, when the error has one.
    pub guidance: Option<Guidance>,
}

/// The reporter's patterns, compiled once per process generation.
struct Patterns {
    /// One token as an author spells it: a string, a name (`$name` included), a number, a run
    /// of comparison and boolean punctuation such as `==` or `&&`, or any other character.
    token: Regex,
    name: Regex,
    brace: Regex,
    assignment: Regex,
    colon: Regex,
    string: Regex,
    quantifier_head: Regex,
    lambda_head: Regex,
    lambda_form: Regex,
    named_head: Regex,
    count_head: Regex,
    regex_operator: Regex,
    matches_operator: Regex,
    literal_before: Regex,
    modifiers: Regex,
    argument_name: Regex,
    leading_junction: Regex,
    string_start: Regex,
}

fn patterns() -> &'static Patterns {
    static PATTERNS: PerProcess<Patterns> = PerProcess::new();
    PATTERNS.get(|| {
        // Quarry's patterns are Python's, whose `\s` is `str.isspace()`: the crate's
        // Unicode white space and U+001C to U+001F.
        let compile = |pattern: &str| {
            let pattern = pattern
                .replace(r"\s", r"[\s\x1C-\x1F]")
                .replace(r"\S", r"[^\s\x1C-\x1F]");
            Regex::new(&pattern).expect("a reporter pattern compiles")
        };
        let modifier =
            format!(r"(?:nocase|fullword|base64|regex|(?:valid|before|after)\s+{STRING})");
        Patterns {
            token: compile(&format!(
                r"{STRING}|\$?[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[=!<>~&|]+|\S"
            )),
            name: compile(r"\A[A-Za-z_][A-Za-z0-9_]*\z"),
            brace: compile(r"\A\s*\{"),
            assignment: compile(r"\A\s*="),
            colon: compile(r"\A[ \t]*:"),
            string: compile(&format!(r"\A{STRING}\z")),
            quantifier_head: compile(r"\b(?:any|all)\s+\w+\s+in\s+.+?\s*\z"),
            lambda_head: compile(r"\b(any|all)\s*\z"),
            lambda_form: compile(r"\A\s*(.+?)\s*,\s*(\w+)\s*=>\s*(.+?)\s*\z"),
            named_head: compile(r"\b(any|all)\s+(\w+)\s*\z"),
            count_head: compile(r"\bcount\(\s*(\w+)\s*\z"),
            regex_operator: compile(r"(\S+)\s*(~|matches)\s*\z"),
            matches_operator: compile(r"(\S+)\s*\bmatches\s*\z"),
            literal_before: compile(&format!(r"({STRING})\s*\z")),
            modifiers: compile(&format!(r"\A{modifier}(?:\s+{modifier})*")),
            argument_name: compile(r"[(,]\s*([A-Za-z_][A-Za-z0-9_]*)\s*\z"),
            leading_junction: compile(r"\A\s*(?:and|or)\s+"),
            string_start: compile(&format!(r"\A{STRING}")),
        }
    })
}

/// Replace `text[start..end]` with `text`.
#[derive(Clone, Debug)]
struct Edit {
    start: usize,
    end: usize,
    text: String,
}

impl Edit {
    fn new(start: usize, end: usize, text: impl Into<String>) -> Edit {
        Edit {
            start,
            end,
            text: text.into(),
        }
    }
}

/// The sentence naming the canonical form (no closing period), the edits that apply it as
/// far as parsing needs, and the structured fix.
#[derive(Default)]
struct Fix {
    sentence: String,
    edits: Vec<Edit>,
    guidance: Option<Guidance>,
}

impl Fix {
    fn new(sentence: String, edits: Vec<Edit>) -> Fix {
        Fix {
            sentence,
            edits,
            guidance: None,
        }
    }
}

/// Where a syntax error stands: the text, the token the author wrote there, and the literal
/// spellings and terminal names the parser would have accepted.
struct At<'t> {
    text: &'t str,
    start: usize,
    end: usize,
    spelling: &'t str,
    literals: BTreeSet<&'static str>,
    accepts: BTreeSet<&'static str>,
}

impl At<'_> {
    fn before(&self) -> &str {
        &self.text[..self.start]
    }

    fn after(&self) -> &str {
        &self.text[self.end..]
    }

    fn is_name(&self) -> bool {
        patterns().name.is_match(self.spelling)
    }
}

/// The syntax errors of `text`, read from `start`, beginning with `first`, the error the
/// parser stopped at: each in turn, up to [`MAX_SYNTAX_ERRORS`], with its fix applied before
/// the next parse.
pub(crate) fn report(text: &str, start: Start, first: &ParseError) -> Vec<Reported> {
    let mut edited = text.to_owned();
    // The offset in `text` of each byte of `edited`, and of its end.
    let mut origin: Vec<usize> = (0..=text.len()).collect();
    let mut found: Vec<Reported> = Vec::new();
    let mut reached: Option<usize> = None;
    let mut error = first.clone();
    while found.len() < MAX_SYNTAX_ERRORS {
        if !matches!(
            error.kind,
            ErrorKind::UnexpectedCharacter(_)
                | ErrorKind::UnexpectedToken { .. }
                | ErrorKind::UnexpectedEnd
        ) {
            break;
        }
        let (at, fix) = diagnose(&error, &edited);
        let position = origin[at.start];
        // A fix that does not move the parser past this point would repeat it.
        if reached.is_some_and(|reached| position <= reached) {
            break;
        }
        reached = Some(position);
        found.push(reported(&error, text, position, &at, &fix));
        if fix.edits.is_empty() {
            break;
        }
        let mut edits = fix.edits;
        edits.sort_by_key(|edit| std::cmp::Reverse(edit.start));
        for edit in edits {
            edited.replace_range(edit.start..edit.end, &edit.text);
            let at = origin[edit.start];
            origin.splice(
                edit.start..edit.end,
                std::iter::repeat_n(at, edit.text.len()),
            );
        }
        match parser::parse(&edited, start) {
            Ok(_) => break,
            Err(next) => error = next,
        }
    }
    found
}

/// The token at `error` in `text`, and the fix that answers it, or an empty one.
fn diagnose<'t>(error: &ParseError, text: &'t str) -> (At<'t>, Fix) {
    let accepts: BTreeSet<&'static str> = error.expected.iter().copied().collect();
    if error.kind == ErrorKind::UnexpectedEnd {
        let end = error.position.offset;
        let at = At {
            text,
            start: end,
            end,
            spelling: "",
            literals: BTreeSet::new(),
            accepts,
        };
        return (at, Fix::default());
    }
    let (start, end) = token_at(text, error.position.offset);
    let tables = tables();
    let at = At {
        text,
        start,
        end,
        spelling: &text[start..end],
        literals: accepts
            .iter()
            .filter_map(|name| tables.literal(name))
            .collect(),
        accepts,
    };
    if at.spelling.is_empty() {
        return (at, Fix::default());
    }
    let hints: [fn(&At<'_>) -> Option<Fix>; 12] = [
        documented_swap,
        rule_name,
        metadata_entry,
        block_header,
        quantifier_where,
        lambda_quantifier,
        named_collection,
        count_where,
        regex_literal,
        matches_string,
        inline_modifier,
        near_keyword,
    ];
    let fix = hints.iter().find_map(|hint| hint(&at)).unwrap_or_default();
    (at, fix)
}

/// The error at `position` of the original `text` as reported: its line and column there, the
/// fix sentence, the context and what could follow.
fn reported(error: &ParseError, text: &str, position: usize, at: &At<'_>, fix: &Fix) -> Reported {
    let line_start = text[..position].rfind('\n').map_or(0, |index| index + 1);
    let place = Position {
        offset: position,
        line: u32::try_from(text[..position].matches('\n').count() + 1).unwrap_or(u32::MAX),
        column: u32::try_from(text[line_start..position].chars().count() + 1).unwrap_or(u32::MAX),
    };
    let found = match &error.kind {
        ErrorKind::UnexpectedCharacter(character) => {
            format!("character {}", py_repr_str(&character.to_string()))
        }
        ErrorKind::UnexpectedEnd => "end of the rule".to_owned(),
        _ => format!("token {}", py_repr_str(at.spelling)),
    };
    let mut message = format!(
        "Unexpected {found} at line {}, column {}.",
        place.line, place.column
    );
    if !fix.sentence.is_empty() {
        message.push(' ');
        message.push_str(&fix.sentence);
        if !fix.sentence.ends_with('?') {
            message.push('.');
        }
    }
    if let Some(context) = context(text, position) {
        message.push('\n');
        message.push_str(&context);
    }
    if !at.accepts.is_empty() {
        let tables = tables();
        let spelled: BTreeSet<String> = at
            .accepts
            .iter()
            .map(|name| tables.describe(name))
            .collect();
        message.push_str("\nExpected one of: ");
        message.push_str(&spelled.into_iter().collect::<Vec<_>>().join(", "));
    }
    Reported {
        position: place,
        message,
        guidance: fix.guidance.clone(),
    }
}

/// The token covering byte `position` of `text`, as its start and end: a parser reports a
/// run such as `&&` at one of its characters.
fn token_at(text: &str, position: usize) -> (usize, usize) {
    let line_start = text[..position].rfind('\n').map_or(0, |index| index + 1);
    for token in patterns().token.find_iter(&text[line_start..]) {
        let (start, end) = (line_start + token.start(), line_start + token.end());
        if end > position {
            if start <= position {
                return (start, end);
            }
            break;
        }
    }
    (position, position)
}

/// The tokens of `text` from `start`, as byte ranges; a string is one token and a `//`
/// comment none. A comment ends at its line's carriage return or line feed, as the lexer ends
/// it (`LINE_COMMENT`).
fn code_tokens(text: &str, start: usize) -> Vec<(usize, usize)> {
    let mut tokens = Vec::new();
    let mut position = start;
    loop {
        position += text[position..].len() - text[position..].trim_start_matches(py_isspace).len();
        if position >= text.len() {
            return tokens;
        }
        if text[position..].starts_with("//") {
            position = text[position..]
                .find(['\r', '\n'])
                .map_or(text.len(), |line| position + line);
            continue;
        }
        let Some(token) = patterns()
            .token
            .find_at(text, position)
            .filter(|token| token.start() == position)
        else {
            // Every character other than whitespace is a token.
            return tokens;
        };
        tokens.push((token.start(), token.end()));
        position = token.end();
    }
}

/// Whether the last of `tokens` (byte ranges of `text`) is the declaration keyword `keyword`
/// (`rule` or `value`) and not a name spelled the same, such as `x.rule`, `@rule` or `#rule`
/// (`$rule` is one token).
fn ends_with_keyword(text: &str, tokens: &[(usize, usize)], keyword: &str) -> bool {
    let spelled = |&(start, end): &(usize, usize)| &text[start..end];
    match tokens {
        [.., before, last] => {
            spelled(last) == keyword && !matches!(spelled(before), "." | "@" | "#")
        }
        [last] => spelled(last) == keyword,
        [] => false,
    }
}

/// Whether the code token of `text` before byte `position`, past white space and comments, is
/// the `rule` keyword.
fn after_rule_keyword(text: &str, position: usize) -> bool {
    let tokens = code_tokens(text, 0);
    let before = tokens.partition_point(|&(start, _)| start < position);
    ends_with_keyword(text, &tokens[..before], "rule")
}

/// The offset of the parenthesis closing the one at `opening`, skipping strings.
fn closing(text: &str, opening: usize) -> Option<usize> {
    let mut depth = 0_i64;
    for (start, end) in code_tokens(text, opening) {
        depth += match &text[start..end] {
            "(" => 1,
            ")" => -1,
            _ => 0,
        };
        if depth == 0 {
            return Some(start);
        }
    }
    None
}

fn rule_name(at: &At<'_>) -> Option<Fix> {
    if !at.accepts.contains("STRING") || !at.is_name() || !after_rule_keyword(at.text, at.start) {
        return None;
    }
    let mut edits = vec![Edit::new(at.start, at.end, format!("\"{}\"", at.spelling))];
    let mut reason = "a rule name is a quoted string".to_owned();
    if let Some(brace) = patterns().brace.find(at.after()) {
        let opened = at.end + brace.end();
        edits.push(Edit::new(opened - 1, opened, ""));
        // The rule's closing brace is the last one before the next rule; one in a string, a
        // comment or a field block is not it.
        let mut close = None;
        for (start, end) in code_tokens(at.text, opened) {
            let token = &at.text[start..end];
            if token == "rule" && !patterns().assignment.is_match(&at.text[end..]) {
                break;
            }
            if token == "}" {
                close = Some(start);
            }
        }
        if let Some(close) = close {
            edits.push(Edit::new(close, close + 1, ""));
        }
        reason.push_str(" and a rule has no braces");
    }
    Some(Fix::new(
        format!("Write `rule \"{}\"`; {reason}", at.spelling),
        edits,
    ))
}

/// The `key = "value"` an author's `key: value` means, and the edits that write it. A metadata
/// value is a quoted string, so an unquoted one such as `severity: high` is quoted too;
/// otherwise the repair would stop at the next parse error on the same line.
fn metadata_assignment(at: &At<'_>, colon_end: usize) -> (String, Vec<Edit>) {
    let rest = &at.after()[colon_end..];
    let line = rest.split('\n').next().unwrap_or_default();
    // A trailing comment stays a comment, not part of the value.
    let value = before_comment(line).trim_matches(py_isspace);
    let mut edits = vec![Edit::new(at.end, at.end + colon_end, " =")];
    let mut written = value.to_owned();
    if !value.is_empty() && !patterns().string.is_match(value) {
        // A single-quoted value, as YAML and Python write it, keeps its text, a `''` in it
        // read as YAML reads it, one `'`.
        let inner = if value.len() > 1 && value.starts_with('\'') && value.ends_with('\'') {
            value[1..value.len() - 1].replace("''", "'")
        } else {
            value.to_owned()
        };
        let quoted = format!("\"{}\"", inner.replace('\\', "\\\\").replace('"', "\\\""));
        let start = at.end + colon_end + line.len() - line.trim_start_matches(py_isspace).len();
        edits.push(Edit::new(start, start + value.len(), quoted.clone()));
        written = quoted;
    }
    (format!("{} = {written}", at.spelling), edits)
}

/// `line` up to its trailing `//` comment: the first `//` that white space precedes, outside a
/// string literal or a value single-quoted whole (as YAML and Python write it), so a quoted
/// value that holds ` //` stays whole.
fn before_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut at = 0;
    while at < bytes.len() {
        match bytes[at] {
            // A `'` opens a quoted value only where the value starts: elsewhere it is an
            // apostrophe, as in `note: don't`.
            quote @ (b'"' | b'\'')
                if quote == b'"' || line[..at].trim_matches(py_isspace).is_empty() =>
            {
                at += 1;
                while at < bytes.len() {
                    if bytes[at] == quote {
                        // YAML writes a `'` inside a single-quoted value as `''`.
                        if quote == b'\'' && bytes.get(at + 1) == Some(&b'\'') {
                            at += 2;
                            continue;
                        }
                        break;
                    }
                    // A backslash escapes only inside double quotes: YAML reads it as itself
                    // inside single quotes.
                    at += if quote == b'"' && bytes[at] == b'\\' {
                        2
                    } else {
                        1
                    };
                }
                at += 1;
            }
            // `at` is the ASCII `/`'s, so a character boundary.
            b'/' if bytes.get(at + 1) == Some(&b'/') && line[..at].ends_with(py_isspace) => {
                return &line[..at];
            }
            _ => at += 1,
        }
    }
    line
}

fn metadata_entry(at: &At<'_>) -> Option<Fix> {
    let colon = patterns().colon.find(at.after())?;
    if !at.accepts.contains("METADATA_KEY") || !at.is_name() {
        return None;
    }
    let (entry, edits) = metadata_assignment(at, colon.end());
    Some(Fix::new(
        format!("Write `{entry}`; a metadata entry is `key = \"value\"`"),
        edits,
    ))
}

fn block_header(at: &At<'_>) -> Option<Fix> {
    let colon = patterns().colon.find(at.after())?;
    let headers: Vec<&str> = BLOCK_HEADERS
        .into_iter()
        .filter(|header| at.literals.contains(header))
        .collect();
    if !at.is_name() || headers.is_empty() {
        return None;
    }
    let value = at.after()[colon.end()..]
        .split('\n')
        .next()
        .unwrap_or_default()
        .trim_matches(py_isspace);
    let spelled = format!("{}:", at.spelling);
    let near = close_matches_within(&spelled, headers.iter().copied(), 7);
    let header = if let Some(near) = near.first() {
        *near
    } else if CONDITION_ALIASES.contains(&at.spelling) && headers.contains(&"condition:") {
        "condition:"
    } else if !value.is_empty() && headers.contains(&"metadata:") {
        // `severity: "high"` where a block could start is a metadata entry without its block.
        let line_start = at.before().rfind('\n').map_or(0, |index| index + 1);
        let (entry, edits) = metadata_assignment(at, colon.end());
        let mut all = vec![Edit::new(line_start, line_start, "metadata:\n")];
        all.extend(edits);
        return Some(Fix::new(
            format!(
                "Write `{entry}` under a `metadata:` block; a metadata entry is `key = \"value\"`"
            ),
            all,
        ));
    } else {
        return None;
    };
    let blocks: Vec<String> = headers.iter().map(|item| format!("`{item}`")).collect();
    Some(Fix::new(
        format!(
            "Write `{header}`; the blocks that can start here are {}",
            blocks.join(", ")
        ),
        vec![Edit::new(at.start, at.end + colon.end(), header)],
    ))
}

fn quantifier_where(at: &At<'_>) -> Option<Fix> {
    if at.spelling != ":" || !at.literals.contains("where") {
        return None;
    }
    let shown = patterns()
        .quantifier_head
        .find(at.before())
        .map_or("any x in <collection>", |head| {
            head.as_str().trim_matches(py_isspace)
        });
    Some(Fix::new(
        format!(
            "Write `{shown} where ...`; a quantifier separates its collection from its \
             condition with `where`"
        ),
        vec![Edit::new(at.start, at.end, " where")],
    ))
}

fn lambda_quantifier(at: &At<'_>) -> Option<Fix> {
    if at.spelling != "(" {
        return None;
    }
    let quantifier = patterns().lambda_head.captures(at.before())?;
    let close = closing(at.text, at.start)?;
    let parts = patterns().lambda_form.captures(&at.text[at.end..close])?;
    let written = format!(
        "{} {} in {} where {}",
        &quantifier[1], &parts[2], &parts[1], &parts[3]
    );
    let start = quantifier.get(0).map_or(at.start, |whole| whole.start());
    Some(Fix::new(
        format!(
            "Write `{written}`; a quantifier is written `any <name> in <collection> where \
             <condition>`"
        ),
        vec![Edit::new(start, close + 1, written)],
    ))
}

fn named_collection(at: &At<'_>) -> Option<Fix> {
    if at.spelling != "where" || !at.literals.contains("in") {
        return None;
    }
    let head = patterns().named_head.captures(at.before())?;
    Some(Fix::new(
        format!(
            "Write `{} {} in messages where ...`; a quantifier names the collection it ranges \
             over, such as {COMMON_SURFACES}",
            &head[1], &head[2]
        ),
        vec![Edit::new(at.start, at.start, "in messages ")],
    ))
}

fn count_where(at: &At<'_>) -> Option<Fix> {
    if at.spelling != "where" {
        return None;
    }
    let head = patterns().count_head.captures(at.before())?;
    let whole = head.get(0)?;
    let collection = head.get(1)?;
    let close = closing(at.text, whole.start() + "count".len())?;
    let mut condition = at.text[at.end..close].trim_matches(py_isspace).to_owned();
    // Each bare name in the condition is a field of each item: one that is no keyword,
    // follows no `.` and calls nothing.
    let keywords: BTreeSet<&str> = catalog().token_spellings().collect();
    let fields: Vec<usize> = patterns()
        .token
        .find_iter(&condition)
        .filter(|token| {
            patterns().name.is_match(token.as_str())
                && !keywords.contains(token.as_str())
                && !condition[..token.start()]
                    .trim_end_matches(py_isspace)
                    .ends_with('.')
                && !condition[token.end()..]
                    .trim_start_matches(py_isspace)
                    .starts_with('(')
        })
        .map(|token| token.start())
        .collect();
    for position in fields.into_iter().rev() {
        condition.insert_str(position, "c.");
    }
    let listed = format!("[c for c in {} if {condition}]", collection.as_str());
    Some(Fix::new(
        format!(
            "Write `count({listed})`; `where` belongs to a quantifier, and `count` counts a list"
        ),
        vec![Edit::new(collection.start(), close, listed)],
    ))
}

/// The first `/` at or after `from` that no backslash escapes.
fn unescaped_slash(text: &str, from: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    (from..bytes.len())
        .find(|&index| bytes[index] == b'/' && (index == 0 || bytes[index - 1] != b'\\'))
}

fn regex_literal(at: &At<'_>) -> Option<Fix> {
    if at.spelling != "/" {
        return None;
    }
    let operator = patterns().regex_operator.captures(at.before())?;
    let close = unescaped_slash(at.text, at.end)?;
    if at.text[at.end..close].contains('\n') {
        return None;
    }
    // A `/.../` literal escapes its slashes; a quoted string escapes its quotes instead.
    let body = at.text[at.end..close]
        .replace("\\/", "/")
        .replace('"', "\\\"");
    let pattern = format!("\"{body}\"");
    let mut edits = vec![Edit::new(at.start, close + 1, pattern.clone())];
    let keyword = operator.get(2)?;
    if keyword.as_str() == "matches" {
        edits.push(Edit::new(keyword.start(), keyword.end(), "~"));
    }
    Some(Fix::new(
        format!(
            "Write `{} ~ {pattern}`; a regex is a quoted string after `~`, or a `strings:` entry \
             marked `regex`",
            &operator[1]
        ),
        edits,
    ))
}

fn matches_string(at: &At<'_>) -> Option<Fix> {
    if !at.spelling.starts_with('"') {
        return None;
    }
    let operator = patterns().matches_operator.captures(at.before())?;
    let keyword = at.before().rfind("matches")?;
    Some(Fix::new(
        format!(
            "Write `{} ~ {}` for a regex; `matches` takes a field block such as `msg matches {{ \
             content contains \"x\" }}`",
            &operator[1], at.spelling
        ),
        vec![Edit::new(keyword, keyword + "matches".len(), "~")],
    ))
}

fn inline_modifier(at: &At<'_>) -> Option<Fix> {
    let literal = patterns().literal_before.captures(at.before())?;
    let modifiers = patterns().modifiers.find(&at.text[at.start..])?;
    let written = literal.get(1)?;
    Some(Fix::new(
        format!(
            "Declare `$s = {} {}` under `strings:` and test `contains $s`; a modifier belongs \
             to a `strings:` entry",
            written.as_str(),
            modifiers.as_str()
        ),
        vec![Edit::new(written.end(), at.start + modifiers.end(), "")],
    ))
}

/// A documented spelling swap from the catalog's rejected spellings, such as `&&` for `and`.
fn documented_swap(at: &At<'_>) -> Option<Fix> {
    let records: Vec<&RejectedSpelling> = catalog().rejected_tokens(at.spelling).collect();
    let record = records.first()?;
    let mut sentence = rejection_guidance(&records);
    let replacement = record.replacement_token.as_deref().unwrap_or_default();
    // Spaces keep a word replacement, such as `not` for `!`, apart from its neighbours.
    let swapped = if replacement.is_empty() {
        String::new()
    } else {
        format!(" {replacement} ")
    };
    let mut edits = vec![Edit::new(at.start, at.end, swapped.clone())];
    if replacement == "="
        && let Some(named) = patterns()
            .argument_name
            .captures(at.before())
            .and_then(|named| named.get(1))
    {
        // `f(x == 1)` swapped is `f(x = 1)`, which names an argument: the comparison is
        // written in parentheses.
        let end = argument_end(at.text, at.end);
        edits.insert(0, Edit::new(named.start(), named.start(), "("));
        edits.push(Edit::new(end, end, ")"));
    }
    let tokens = |text: &str| -> Vec<String> {
        patterns()
            .token
            .find_iter(text)
            .map(|token| token.as_str().to_owned())
            .collect()
    };
    let form_swapped = record.source_form.replacen(at.spelling, &swapped, 1);
    if record
        .replacement
        .as_deref()
        .is_some_and(|written| tokens(&form_swapped) == tokens(written))
    {
        // The swap is the whole fix, so the author's own expression shows it best.
        let line_start = at.before().rfind('\n').map_or(0, |index| index + 1);
        let line_end = at
            .after()
            .find('\n')
            .map_or(at.text.len(), |index| at.end + index);
        let mut own = at.text[line_start..line_end].to_owned();
        for edit in edits.iter().rev() {
            let start = edit.start.saturating_sub(line_start).min(own.len());
            let end = edit
                .end
                .saturating_sub(line_start)
                .min(own.len())
                .max(start);
            own.replace_range(start..end, &edit.text);
        }
        let own = own.rsplit(" where ").next().unwrap_or_default();
        let own = patterns().leading_junction.replace(own, "");
        sentence = format!(
            "Write `{}`; Quarry spells `{}` as `{replacement}`",
            own.split(py_isspace)
                .filter(|word| !word.is_empty())
                .collect::<Vec<_>>()
                .join(" "),
            at.spelling
        );
    }
    Some(Fix {
        sentence,
        edits,
        guidance: Some(Guidance::rejected(&records)),
    })
}

/// Where the call argument running through `start` ends: at the next `,` or `)` that no
/// bracket or string after `start` holds, or at the end of the text.
fn argument_end(text: &str, start: usize) -> usize {
    let mut depth = 0_usize;
    let mut index = start;
    while let Some(character) = text[index..].chars().next() {
        match character {
            '"' => {
                index += patterns()
                    .string_start
                    .find(&text[index..])
                    .map_or(1, |found| found.end());
                continue;
            }
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' if depth > 0 => depth -= 1,
            ',' | ')' if depth == 0 => return index,
            _ => {}
        }
        index += character.len_utf8();
    }
    index
}

/// The grammar's keywords spelled closest to `word`, nearest first: none for a keyword, or a
/// block header read without its colon, since a keyword in the wrong place is not misspelled.
fn suggest_keywords(word: &str) -> Vec<&'static str> {
    let spellings: BTreeSet<&'static str> = catalog().token_spellings().collect();
    if spellings.contains(word) || spellings.contains(format!("{word}:").as_str()) {
        return Vec::new();
    }
    let candidates = spellings
        .into_iter()
        .filter(|spelling| spelling.chars().next().is_some_and(char::is_alphabetic));
    close_matches_within(word, candidates, 7)
}

fn near_keyword(at: &At<'_>) -> Option<Fix> {
    if !at.is_name() {
        return None;
    }
    let suggestions = suggest_keywords(at.spelling);
    if suggestions.is_empty() {
        return None;
    }
    // Parsing on is safe only when one keyword is meant.
    let edits = match suggestions.as_slice() {
        [only] => vec![Edit::new(at.start, at.end, *only)],
        _ => Vec::new(),
    };
    let names: Vec<String> = suggestions.iter().map(|name| format!("`{name}`")).collect();
    Some(Fix {
        sentence: format!("Did you mean {}?", names.join(" or ")),
        edits,
        guidance: Some(Guidance::Suggestions(
            suggestions.iter().map(|name| (*name).to_owned()).collect(),
        )),
    })
}
