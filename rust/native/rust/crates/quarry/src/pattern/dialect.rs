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

//! The regex dialect (S-D-14 to S-D-21): the syntax and meaning of the `regex` crate 1.13.2
//! (`regex-syntax` 0.8.12, `regex-automata` 0.4.19) with Unicode on and octal escapes off,
//! within Quarry's limits on nesting (S-D-14), repetition counts (S-D-20) and compiled size
//! (S-D-21).
//!
//! [`check`] checks a pattern against the dialect; [`compile`] builds it with those limits,
//! once per process for each text and case setting (PM-45). A pattern outside the dialect is
//! a typed error: `regex_syntax`, `regex_repetition` or `regex_size`. Unicode boundaries run outside the set.
//! [`Checked`] and [`Shape`] hold what the pattern bank reads of
//! a regex: whether it may join a regex set (Python's `_set_admits`, PM-36), whether it can
//! match empty, and a literal every match holds (PM-41).

use std::error::Error;
use std::sync::Arc;

use regex_automata::{MatchKind, meta, util::syntax as regex_syntax_config};
use regex_syntax::ast::{self, AssertionKind, Ast, ClassSet, ClassSetItem, Flag, GroupKind, Span};
use regex_syntax::hir::{Class, Hir, HirKind};

use super::shared::{Shared, Store, shared};
use crate::foundation::process::Cloned;
use crate::foundation::process::PerProcess;

/// The compiled-size limit (S-D-21).
pub const SIZE_LIMIT: usize = 32 << 20;
/// The lazy DFA's cache per active search (S-D-21: it affects only speed).
pub const HYBRID_CACHE: usize = 16 << 20;
/// The largest repetition count, alone or as a product of nested counts (S-D-20).
pub const REPETITION_CAP: u64 = 1000;
/// The deepest nesting a pattern may have (S-D-14, C-136).
pub const NEST_LIMIT: u32 = 1000;
/// The nesting the engine's own searches add around a pattern (a `fullword` wrap, a scoped
/// flag group), so a pattern the dialect admits at [`NEST_LIMIT`] still compiles.
pub const WRAP_DEPTH: u32 = 16;

/// A pattern outside the dialect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DialectError {
    /// `regex_syntax`, `regex_repetition` or `regex_size`.
    pub code: &'static str,
    /// What is wrong: the crate's message and where in the pattern, or the limit passed.
    pub message: String,
}

impl std::fmt::Display for DialectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for DialectError {}

pub(super) fn syntax(message: impl Into<String>) -> DialectError {
    DialectError {
        code: "regex_syntax",
        message: message.into(),
    }
}

pub(super) fn hybrid_error(error: &regex_automata::hybrid::BuildError) -> DialectError {
    let cause = error.source();
    let size_limit = cause
        .and_then(|cause| cause.downcast_ref::<regex_automata::nfa::thompson::BuildError>())
        .and_then(regex_automata::nfa::thompson::BuildError::size_limit);
    DialectError {
        code: if size_limit.is_some() {
            "regex_size"
        } else {
            "regex_syntax"
        },
        message: cause.map_or_else(|| error.to_string(), ToString::to_string),
    }
}

pub(super) fn nfa_error(error: &regex_automata::nfa::thompson::BuildError) -> DialectError {
    DialectError {
        code: if error.size_limit().is_some() {
            "regex_size"
        } else {
            "regex_syntax"
        },
        message: error.to_string(),
    }
}

/// What the pattern bank reads of a pattern's syntax.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checked {
    /// Whether the syntax admits it to a set (PM-36): no counted repetition to 10 or more,
    /// no repetition inside a repetition or over `.`, a negated class, `\W`, `\S` or `\D`,
    /// no Unicode word boundary and no start anchor.
    pub set_syntax: bool,
}

/// Checks `pattern` against the dialect: the regex crate's syntax with Unicode on and octal
/// escapes off (S-D-14), nesting to [`NEST_LIMIT`] and
/// counts to [`REPETITION_CAP`] (S-D-20).
///
/// # Errors
///
/// What the crate rejects, as `regex_syntax` with the crate's message and where in the
/// pattern it is; a count over the cap as
/// `regex_repetition`.
pub fn check(pattern: &str) -> Result<Checked, DialectError> {
    checked(pattern, false).map(|(checked, _)| checked)
}

/// A pattern [`check`] admitted, translated with its case setting: what the pattern bank reads
/// of it, from one parse.
#[derive(Debug)]
pub struct Analysed {
    /// What the dialect check found.
    pub checked: Checked,
    /// Its shape.
    pub shape: Shape,
    hir: Hir,
}

impl Analysed {
    pub(super) fn hir(&self) -> &Hir {
        &self.hir
    }

    /// The number of states of its Thompson NFA, or `None` when the NFA does not build within
    /// [`SIZE_LIMIT`]: the size a regex set's admission reads (PM-36), built only when asked.
    #[must_use]
    pub fn program_size(&self) -> Option<usize> {
        nfa_states(&self.hir)
    }
}

/// [`check`] of `pattern`, with its [`shape`] with `nocase`, from one parse.
///
/// # Errors
///
/// As [`check`].
pub fn analyse(pattern: &str, nocase: bool) -> Result<Analysed, DialectError> {
    checked(pattern, nocase).map(|(checked, hir)| Analysed {
        checked,
        shape: shape_of(&hir),
        hir,
    })
}

/// [`check`], with the pattern translated with `nocase`.
fn checked(pattern: &str, nocase: bool) -> Result<(Checked, Hir), DialectError> {
    let parsed = parse_ast(pattern).map_err(|error| parse_error(pattern, &error))?;
    repetitions(&parsed, 1)?;
    let hir = regex_syntax::hir::translate::TranslatorBuilder::new()
        .case_insensitive(nocase)
        .build()
        .translate(pattern, &parsed)
        .map_err(|error| crate_error(pattern, error.kind(), error.span()))?;
    Ok((
        Checked {
            set_syntax: !hir.properties().look_set().contains_word_unicode()
                && !anchored(&parsed)
                && bounded(&parsed, false),
        },
        hir,
    ))
}

/// Parses user-written regex syntax under the dialect's source nesting limit.
pub(super) fn parse_ast(pattern: &str) -> Result<Ast, Box<ast::Error>> {
    ast::parse::ParserBuilder::new()
        .octal(false)
        .nest_limit(NEST_LIMIT)
        .build()
        .parse(pattern)
        .map_err(Box::new)
}

/// Wraps `pattern` in a non-capturing group without letting a trailing extended-mode (`(?x)`)
/// `#` comment swallow the closing `)` (S-D-9).
pub(super) fn wrap_non_capturing(pattern: &str) -> String {
    fn ends_ignore_whitespace(node: &Ast, ignore: &mut bool) {
        match node {
            Ast::Flags(set) => {
                if let Some(state) = set.flags.flag_state(Flag::IgnoreWhitespace) {
                    *ignore = state;
                }
            }
            Ast::Alternation(alternation) => {
                for item in &alternation.asts {
                    ends_ignore_whitespace(item, ignore);
                }
            }
            Ast::Concat(concat) => {
                for item in &concat.asts {
                    ends_ignore_whitespace(item, ignore);
                }
            }
            _ => {}
        }
    }

    let trailing_comment = pattern.contains('#')
        && parse_ast(pattern).is_ok_and(|ast| {
            let mut ignore = false;
            ends_ignore_whitespace(&ast, &mut ignore);
            ignore
        });
    if trailing_comment {
        format!("(?:{pattern}\n)")
    } else {
        format!("(?:{pattern})")
    }
}

pub(super) fn parse_error(pattern: &str, error: &ast::Error) -> DialectError {
    match error.kind() {
        ast::ErrorKind::NestLimitExceeded(_) => syntax(format!(
            "the pattern nests more than {NEST_LIMIT} levels of groups, repetitions and \
             alternations; flatten it"
        )),
        // A count too large for the crate's 32-bit integers is over the cap (S-D-20).
        ast::ErrorKind::DecimalInvalid => over_cap(),
        kind => crate_error(pattern, kind, error.span()),
    }
}

/// The crate's message for `kind`, with the characters of `pattern` it is about.
fn crate_error(pattern: &str, kind: &impl std::fmt::Display, span: &Span) -> DialectError {
    let at = |offset: usize| pattern[..offset].chars().count();
    syntax(format!(
        "{kind} (characters {}..{})",
        at(span.start.offset),
        at(span.end.offset)
    ))
}

fn over_cap() -> DialectError {
    DialectError {
        code: "regex_repetition",
        message: format!("a repetition count is over {REPETITION_CAP}"),
    }
}

/// Compiles `text`, a pattern [`check`] admitted or a text the engine writes, case-insensitively
/// when `nocase` (S-D-8). Equal texts and settings share one compiled regex in the process: the
/// first caller builds it while later callers of that text wait for it, and the shared store
/// retains build failures. A bounded cache holds successful searches for callers such as
/// spec validation that use the search briefly. Loaded banks share the same compiled
/// program and keep it for the life of their policies.
///
/// # Errors
///
/// `regex_size` or `regex_syntax` when the crate rejects the pattern.
pub fn compile(text: &str, nocase: bool) -> Result<meta::Regex, DialectError> {
    type Kept = quick_cache::sync::Cache<CompileKey, SharedRegex>;
    static KEPT: PerProcess<Kept> = PerProcess::new();
    let kept = KEPT.get(|| Kept::new(COMPILED_KEPT));
    let key = (text.to_owned(), nocase);
    if let Some(regex) = kept.get(&key) {
        return Ok(regex.get().clone());
    }
    let regex = shared_regex_for(&key)?;
    let search = regex.get().clone();
    kept.insert(key, regex);
    Ok(search)
}

type CompileKey = (String, bool);
pub(super) type SharedRegex = Shared<Cloned<meta::Regex>>;
static COMPILED: PerProcess<Store<CompileKey, Cloned<meta::Regex>, Arc<DialectError>>> =
    PerProcess::new();

pub(super) fn shared_regex(text: &str, nocase: bool) -> Result<SharedRegex, DialectError> {
    shared_regex_for(&(text.to_owned(), nocase))
}

fn shared_regex_for(key: &CompileKey) -> Result<SharedRegex, DialectError> {
    shared(&COMPILED, key, || {
        build(&key.0, key.1).map(Cloned::new).map_err(Arc::new)
    })
    .map_err(|error| (*error).clone())
}

#[cfg(test)]
pub(super) fn compile_failure(text: String, nocase: bool) -> Option<Arc<DialectError>> {
    COMPILED.get(Store::default).failure(&(text, nocase))
}

/// The compiled regexes a process keeps (PM-45).
const COMPILED_KEPT: usize = 8192;

/// Compiles one regex with the dialect's limits. The shared store calls this on a miss.
///
/// # Errors
///
/// `regex_size` past [`SIZE_LIMIT`] (S-D-21), or `regex_syntax` for a text the crate
/// rejects.
pub fn build(text: &str, nocase: bool) -> Result<meta::Regex, DialectError> {
    meta::Regex::builder()
        .syntax(
            regex_syntax_config::Config::new()
                .case_insensitive(nocase)
                .nest_limit(NEST_LIMIT + WRAP_DEPTH)
                .utf8(true),
        )
        .configure(
            meta::Config::new()
                .match_kind(MatchKind::LeftmostFirst)
                .utf8_empty(true)
                .nfa_size_limit(Some(SIZE_LIMIT))
                .hybrid_cache_capacity(HYBRID_CACHE)
                // Active searches can borrow separate scratch. Idle scratch is shared by
                // every worker instead of following a worker to each regex it ever read.
                .pool_capacity(1),
        )
        .build(text)
        .map_err(|error| {
            if let Some(limit) = error.size_limit() {
                DialectError {
                    code: "regex_size",
                    message: format!(
                        "the compiled regex exceeds the size limit of {} MiB; write a smaller \
                         pattern, such as fewer repetitions of a Unicode class",
                        limit >> 20
                    ),
                }
            } else {
                let message = error
                    .syntax_error()
                    .map_or_else(|| error.to_string(), ToString::to_string);
                syntax(message.lines().last().unwrap_or("").to_owned())
            }
        })
}

/// What the pattern bank reads of a compiled regex.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Whether it can match the empty text, so a set's report of it settles nothing alone.
    pub matches_empty: bool,
    /// A literal every non-empty match holds, at least two bytes long, when one is known:
    /// as written, or lowercased and to be found in the lowercased text (`folded`).
    pub required: Option<Needle>,
}

/// A literal a search looks for.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Needle {
    /// The literal.
    pub text: String,
    /// Whether it is lowercased and searched in the text's lowercase form (S-D-6).
    pub folded: bool,
}

/// The shape of `text` compiled with `nocase`.
///
/// # Errors
///
/// `regex_syntax` when the crate does not parse `text`.
pub fn shape(text: &str, nocase: bool) -> Result<Shape, DialectError> {
    let hir = regex_syntax::ParserBuilder::new()
        .case_insensitive(nocase)
        .nest_limit(NEST_LIMIT + WRAP_DEPTH)
        .build()
        .parse(text)
        .map_err(|error| syntax(error.to_string().lines().last().unwrap_or("").to_owned()))?;
    Ok(shape_of(&hir))
}

/// The shape of a pattern translated as `hir`.
fn shape_of(hir: &Hir) -> Shape {
    let matches_empty = hir.properties().minimum_len().is_none_or(|len| len == 0);
    let required = required(hir)
        .into_iter()
        .filter(|needle| needle.text.len() >= 2)
        .max_by_key(|needle| needle.text.len());
    Shape {
        matches_empty,
        required,
    }
}

/// Literals each of which every match of `hir` holds.
fn required(hir: &Hir) -> Vec<Needle> {
    match hir.kind() {
        HirKind::Literal(literal) => std::str::from_utf8(&literal.0)
            .ok()
            .map(|text| Needle {
                text: text.to_owned(),
                folded: false,
            })
            .into_iter()
            .collect(),
        HirKind::Capture(capture) => required(&capture.sub),
        HirKind::Repetition(repetition) if repetition.min >= 1 => required(&repetition.sub),
        HirKind::Concat(items) => {
            // A run of literals reads as one literal. A case-folded ASCII letter joins a run
            // of ASCII literals, which then reads lowercased, to be found in the lowercased
            // text: every match is ASCII there, and lowercases to the run.
            let mut out = Vec::new();
            let mut run = String::new();
            let mut folded = false;
            for item in items {
                if let Some(c) = folded_char(item) {
                    if !run.is_ascii() {
                        flush(&mut run, &mut folded, &mut out);
                    }
                    run.push(c);
                    folded = true;
                    continue;
                }
                if let HirKind::Literal(literal) = item.kind()
                    && let Ok(text) = std::str::from_utf8(&literal.0)
                {
                    if folded && !text.is_ascii() {
                        flush(&mut run, &mut folded, &mut out);
                    }
                    run.push_str(text);
                    continue;
                }
                flush(&mut run, &mut folded, &mut out);
                out.extend(required(item));
            }
            flush(&mut run, &mut folded, &mut out);
            out
        }
        _ => Vec::new(),
    }
}

fn flush(run: &mut String, folded: &mut bool, out: &mut Vec<Needle>) {
    if !run.is_empty() {
        let text = std::mem::take(run);
        out.push(Needle {
            text: if *folded {
                text.to_ascii_lowercase()
            } else {
                text
            },
            folded: *folded,
        });
    }
    *folded = false;
}

/// An item that is one ASCII letter in both cases (a case-folded letter whose fold orbit is
/// those two alone), as its lowercase form.
fn folded_char(hir: &Hir) -> Option<char> {
    let HirKind::Class(Class::Unicode(class)) = hir.kind() else {
        return None;
    };
    let ranges = class.ranges();
    let members: Vec<char> = ranges
        .iter()
        .flat_map(|range| range.start()..=range.end())
        .take(3)
        .collect();
    match members.as_slice() {
        [upper, lower] if upper.is_ascii_uppercase() && upper.to_ascii_lowercase() == *lower => {
            Some(*lower)
        }
        _ => None,
    }
}

fn count_of(kind: &ast::RepetitionKind) -> Option<(u32, u32)> {
    match kind {
        ast::RepetitionKind::Range(
            ast::RepetitionRange::Exactly(n) | ast::RepetitionRange::AtLeast(n),
        ) => Some((*n, *n)),
        ast::RepetitionKind::Range(ast::RepetitionRange::Bounded(a, b)) => Some((*a, *b)),
        _ => None,
    }
}

/// The repetition cap (S-D-20). `product` is the product of the counts of the counted
/// repetitions enclosing `node`: each contributes its maximum count, or its minimum for
/// `{n,}`, with 0 counted as 1.
fn repetitions(node: &Ast, product: u64) -> Result<(), DialectError> {
    match node {
        Ast::Repetition(repetition) => {
            let mut inner = product;
            if let Some((min, max)) = count_of(&repetition.op.kind) {
                if u64::from(min) > REPETITION_CAP || u64::from(max) > REPETITION_CAP {
                    return Err(over_cap());
                }
                inner = product.saturating_mul(u64::from(max.max(1)));
                if inner > REPETITION_CAP {
                    return Err(DialectError {
                        code: "regex_repetition",
                        message: format!(
                            "nested repetition counts multiply to {inner}, over {REPETITION_CAP}"
                        ),
                    });
                }
            }
            repetitions(&repetition.ast, inner)
        }
        Ast::Group(group) => repetitions(&group.ast, product),
        Ast::Alternation(alternation) => alternation
            .asts
            .iter()
            .try_for_each(|item| repetitions(item, product)),
        Ast::Concat(concat) => concat
            .asts
            .iter()
            .try_for_each(|item| repetitions(item, product)),
        _ => Ok(()),
    }
}

// ----- Set admission (Python's `_set_admits`, PM-36) -------------------------------------

/// A counted repetition with a bound this high or higher stays out of a set.
const SET_COUNT: u32 = 10;

/// Whether every match starts at the start of the text: `^` or `\A` first, outside
/// multi-line mode.
fn anchored(node: &Ast) -> bool {
    let mut node = node;
    loop {
        match node {
            Ast::Assertion(assertion) => {
                return matches!(
                    assertion.kind,
                    AssertionKind::StartText | AssertionKind::StartLine
                );
            }
            Ast::Group(group) => {
                if let GroupKind::NonCapturing(flags) = &group.kind
                    && flags.flag_state(Flag::MultiLine) == Some(true)
                {
                    return false;
                }
                node = &group.ast;
            }
            Ast::Concat(concat) => match concat.asts.first() {
                Some(Ast::Flags(flags))
                    if flags.flags.flag_state(Flag::MultiLine) == Some(true) =>
                {
                    return false;
                }
                Some(Ast::Flags(_)) => match concat.asts.get(1) {
                    Some(next) => node = next,
                    None => return false,
                },
                Some(first) => node = first,
                None => return false,
            },
            _ => return false,
        }
    }
}

/// Whether no repetition in `node` (inside a repetition, if `repeated`) is counted to
/// [`SET_COUNT`] or more, sits inside another, or repeats a broad class.
fn bounded(node: &Ast, repeated: bool) -> bool {
    match node {
        Ast::Repetition(repetition) => {
            let (low, high) = match &repetition.op.kind {
                ast::RepetitionKind::ZeroOrOne => (0, Some(1)),
                ast::RepetitionKind::ZeroOrMore => (0, None),
                ast::RepetitionKind::OneOrMore => (1, None),
                ast::RepetitionKind::Range(ast::RepetitionRange::Exactly(n)) => (*n, Some(*n)),
                ast::RepetitionKind::Range(ast::RepetitionRange::AtLeast(n)) => (*n, None),
                ast::RepetitionKind::Range(ast::RepetitionRange::Bounded(a, b)) => (*a, Some(*b)),
            };
            let many = high.is_none_or(|high| high > 1);
            if low >= SET_COUNT || high.is_some_and(|high| high >= SET_COUNT) {
                return false;
            }
            if many && (repeated || broad(&repetition.ast)) {
                return false;
            }
            bounded(&repetition.ast, repeated || many)
        }
        Ast::Group(group) => bounded(&group.ast, repeated),
        Ast::Alternation(alternation) => {
            alternation.asts.iter().all(|item| bounded(item, repeated))
        }
        Ast::Concat(concat) => concat.asts.iter().all(|item| bounded(item, repeated)),
        _ => true,
    }
}

/// Whether `node` can match `.`, a negated class, `\W`, `\S` or `\D`.
fn broad(node: &Ast) -> bool {
    match node {
        Ast::Dot(_) => true,
        Ast::ClassBracketed(class) => class.negated || broad_set(&class.kind),
        Ast::ClassPerl(perl) => perl.negated,
        Ast::ClassUnicode(unicode) => unicode.negated,
        Ast::Repetition(repetition) => broad(&repetition.ast),
        Ast::Group(group) => broad(&group.ast),
        Ast::Alternation(alternation) => alternation.asts.iter().any(broad),
        Ast::Concat(concat) => concat.asts.iter().any(broad),
        _ => false,
    }
}

/// Whether a bracketed class's contents hold `\W`, `\S`, `\D`, a negated Unicode class or
/// a negated nested class, which make it broad even when the class itself is not negated
/// (Python's `_broad` reads `[\W]` as `\W`).
fn broad_set(set: &ClassSet) -> bool {
    match set {
        ClassSet::Item(item) => broad_item(item),
        ClassSet::BinaryOp(op) => broad_set(&op.lhs) || broad_set(&op.rhs),
    }
}

fn broad_item(item: &ClassSetItem) -> bool {
    match item {
        ClassSetItem::Perl(perl) => perl.negated,
        ClassSetItem::Unicode(unicode) => unicode.negated,
        ClassSetItem::Ascii(ascii) => ascii.negated,
        ClassSetItem::Bracketed(inner) => inner.negated || broad_set(&inner.kind),
        ClassSetItem::Union(union) => union.items.iter().any(broad_item),
        _ => false,
    }
}

/// Compiles `text` as [`compile`] does, for anchored searches with captures. Its callers keep
/// what it builds: a `fullword` search, which the process keeps once (S-D-9).
///
/// # Errors
///
/// As [`compile`].
pub fn compile_anchored(
    text: &str,
    nocase: bool,
) -> Result<regex_automata::meta::Regex, DialectError> {
    #[cfg(feature = "fakes")]
    crate::services::work::record(crate::services::work::Work::PatternBuild, 1);
    regex_automata::meta::Regex::builder()
        .syntax(
            regex_automata::util::syntax::Config::new()
                .case_insensitive(nocase)
                .nest_limit(NEST_LIMIT + WRAP_DEPTH),
        )
        .configure(
            regex_automata::meta::Config::new()
                .nfa_size_limit(Some(SIZE_LIMIT))
                .hybrid_cache_capacity(HYBRID_CACHE),
        )
        .build(text)
        .map_err(|error| {
            if error.size_limit().is_some() {
                DialectError {
                    code: "regex_size",
                    message: format!(
                        "the compiled regex exceeds the size limit of {} MiB",
                        SIZE_LIMIT >> 20
                    ),
                }
            } else {
                syntax(error.to_string())
            }
        })
}

/// The NFA of a wrapped pattern already checked with the same syntax and size limit.
pub(super) fn capture_nfa(text: &str, nocase: bool) -> regex_automata::nfa::thompson::NFA {
    use regex_automata::nfa::thompson::NFA;

    #[cfg(feature = "fakes")]
    crate::services::work::record(crate::services::work::Work::PatternBuild, 1);
    NFA::compiler()
        .syntax(
            regex_automata::util::syntax::Config::new()
                .case_insensitive(nocase)
                .nest_limit(NEST_LIMIT + WRAP_DEPTH),
        )
        .configure(NFA::config().nfa_size_limit(Some(SIZE_LIMIT)).shrink(false))
        .build(text)
        .expect("the wrapped fullword pattern already compiled under this NFA limit")
}

/// The number of states of `text`'s Thompson NFA, the size a regex set's admission reads
/// (in place of Python's program size, PM-36), or `None` when it does not build.
#[must_use]
pub fn program_size(text: &str, nocase: bool) -> Option<usize> {
    let hir = regex_syntax::ParserBuilder::new()
        .case_insensitive(nocase)
        .nest_limit(NEST_LIMIT + WRAP_DEPTH)
        .build()
        .parse(text)
        .ok()?;
    nfa_states(&hir)
}

/// The number of states of the Thompson NFA of a pattern translated as `hir`, or `None` when
/// it does not build within [`SIZE_LIMIT`].
fn nfa_states(hir: &Hir) -> Option<usize> {
    regex_automata::nfa::thompson::Compiler::new()
        .configure(regex_automata::nfa::thompson::Config::new().nfa_size_limit(Some(SIZE_LIMIT)))
        .build_from_hir(hir)
        .ok()
        .map(|nfa| nfa.states().len())
}
