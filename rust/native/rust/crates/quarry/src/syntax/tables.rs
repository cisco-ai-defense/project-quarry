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

//! The parser tables, read once from the embedded `grammar.json` and `terminal-policy.json`
//! that `tools/generate_frontend_grammar.py` exports from the Lark grammar.
//!
//! Loading checks every part of the export the lexer and the driver rely on, so a grammar
//! change that this code does not implement fails the table test instead of parsing
//! differently from Lark.

use std::collections::HashMap;

use serde::Deserialize;

use super::Start;
use crate::foundation::process::PerProcess;

const GRAMMAR: &str = include_str!("grammar.json");
const POLICY: &str = include_str!("terminal-policy.json");

/// A grammar symbol: a terminal, `$END`, or a rule.
pub(crate) type Symbol = u32;

/// One terminal: how it is recognized, and its spelling when it is a literal.
pub(crate) struct Terminal {
    pub name: String,
    pub recognizer: Recognizer,
}

/// How one terminal matches at a position: the reviewed policy of `terminal-policy.json`.
/// Each variant other than [`Recognizer::Literal`] and [`Recognizer::Ordered`] implements
/// one exact Lark pattern, which loading compares with the export.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Recognizer {
    /// An exact spelling.
    Literal(String),
    /// The first of these spellings that is a prefix.
    Ordered(Vec<String>),
    ArgName,
    BindingName,
    Newlines,
    DollarName,
    QuotedString,
    Whitespace,
    Identifier,
    MetadataKey,
    SignedInt,
    Number,
    ParamName,
    LineComment,
    StartEarly,
}

impl Recognizer {
    /// The recognizer of a reviewed policy, with the Lark pattern a fixed one implements.
    fn of(
        policy: &str,
        spelling: Option<&str>,
        alternatives: Option<&[String]>,
    ) -> Result<(Recognizer, Option<&'static str>), String> {
        let fixed = |recognizer, regexp| Ok((recognizer, Some(regexp)));
        match policy {
            "exact-contextual-literal/v1" => {
                let spelling = spelling.ok_or("a literal policy has no spelling")?;
                Ok((Recognizer::Literal(spelling.to_owned()), None))
            }
            "ordered-modifier-prefix/v1"
            | "ordered-parameter-type-prefix/v1"
            | "ordered-pattern-operator-prefix/v1" => {
                let alternatives = alternatives.ok_or("an ordered policy has no alternatives")?;
                Ok((Recognizer::Ordered(alternatives.to_vec()), None))
            }
            "argument-name-equals-lookahead/v1" => fixed(
                Recognizer::ArgName,
                "[a-zA-Z_][a-zA-Z0-9_]*(?=[ \t\r\n]*=(?!=))",
            ),
            "binding-name-header-colon-lookahead/v1" => fixed(
                Recognizer::BindingName,
                "(?!(?:condition|collect|conversation|imports|strings|variables|metadata|parameters|value)[ \t]*:)[a-zA-Z_][a-zA-Z0-9_]*",
            ),
            "cr-optional-lf-runs/v1" => fixed(Recognizer::Newlines, "(?:(?:\r)?\n)+"),
            "dollar-ascii-name/v1" => fixed(Recognizer::DollarName, "\\$[a-zA-Z_][a-zA-Z0-9_]*"),
            "double-quoted-backslash-parity-no-lf/v1" => {
                fixed(Recognizer::QuotedString, "\".*?(?<!\\\\)(\\\\\\\\)*?\"")
            }
            "fixed-ascii-whitespace-runs/v1" => {
                fixed(Recognizer::Whitespace, "(?:[ \t\u{c}\r\n])+")
            }
            "identifier-right-after-unicode-boundary/v1" => fixed(
                Recognizer::Identifier,
                "(?!right_after\\b)[a-zA-Z_][a-zA-Z0-9_]*",
            ),
            "metadata-name-equals-lookahead/v1" => fixed(
                Recognizer::MetadataKey,
                "(?!condition\\b|collect\\b|strings\\b|variables\\b|parameters\\b)[a-zA-Z_][a-zA-Z0-9_]*(?=[ \t]*=)",
            ),
            "negative-optional-integer-subscript-lookahead/v1" => {
                fixed(Recognizer::SignedInt, "-?[0-9]+(?=\\s*(?::|\\]))")
            }
            "ordered-unsigned-decimal-number/v1" => fixed(
                Recognizer::Number,
                "(?:(?:(?:[0-9])+(?:e|E)(?:(?:\\+|\\-))?(?:[0-9])+|(?:(?:[0-9])+\\.(?:(?:[0-9])+)?|\\.(?:[0-9])+)(?:(?:e|E)(?:(?:\\+|\\-))?(?:[0-9])+)?)|(?:[0-9])+)",
            ),
            "parameter-name-marker-lookahead/v1" => fixed(
                Recognizer::ParamName,
                "(?!(?:condition|params)\\b)(?!(?:policy|load)\\b(?![ \t]*:))[a-zA-Z_][a-zA-Z0-9_]*",
            ),
            "slash-line-comment-cr-lf/v1" => fixed(Recognizer::LineComment, "\\/\\/[^\r\n]*"),
            "start-early-ascii-tail-guard/v1" => {
                fixed(Recognizer::StartEarly, "start[ \t]+early(?![a-zA-Z0-9_])")
            }
            other => Err(format!(
                "no recognizer implements the terminal policy {other}"
            )),
        }
    }
}

/// One LR action.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Action {
    Shift(usize),
    Reduce(usize),
}

/// One LR state: its actions, by symbol, and the contextual lexer that reads its next token.
pub(crate) struct State {
    pub actions: HashMap<Symbol, Action>,
    pub lexer: usize,
}

/// One contextual lexer: the terminals it tries, in order, which of them it skips, and the
/// literals a matched terminal's text turns into (Lark's `UnlessCallback`).
pub(crate) struct Lexer {
    pub scanner: Vec<Symbol>,
    pub ignore: Vec<Symbol>,
    pub unless: HashMap<Symbol, Vec<Symbol>>,
}

/// One child Lark's child filter keeps.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Include {
    pub index: usize,
    /// Whether the child is a helper rule whose children are inlined.
    pub expand: bool,
    /// The placeholders inserted before the child.
    pub missing_before: usize,
}

/// How a reduction builds its tree, as Lark's wrappers for the rule do.
pub(crate) struct Rule {
    pub origin: Symbol,
    pub kind: String,
    pub len: usize,
    /// The kept children, or `None` when every child is kept as it is.
    pub include: Option<Vec<Include>>,
    pub missing_after: usize,
    /// Whether a result with exactly one child is that child (a `?rule` without an alias).
    pub expand_single: bool,
}

/// A set of characters, as sorted, disjoint, half-open code point ranges.
pub(crate) struct CharClass(Vec<(u32, u32)>);

impl CharClass {
    pub fn contains(&self, character: char) -> bool {
        let code = u32::from(character);
        let after = self.0.partition_point(|&(start, _)| start <= code);
        after > 0 && code < self.0[after - 1].1
    }
}

/// The tables the lexer and the driver read.
pub(crate) struct Tables {
    pub terminals: Vec<Terminal>,
    /// Python's `\s`: `str.isspace()` on the pinned interpreter.
    pub python_space: CharClass,
    /// Python's word characters for `\b`: `_` or `str.isalnum()` on the pinned interpreter.
    pub python_word: CharClass,
    pub end: Symbol,
    pub states: Vec<State>,
    pub lexers: Vec<Lexer>,
    pub root_lexer: usize,
    pub rules: Vec<Rule>,
    /// The start and end states of `start` and of `module`.
    start_states: [(usize, usize); 2],
}

impl Tables {
    /// The start and end states of `start`.
    pub fn entry(&self, start: Start) -> (usize, usize) {
        self.start_states[start as usize]
    }

    /// The name of a terminal symbol, `$END` included.
    pub fn terminal_name(&self, symbol: Symbol) -> &str {
        match self.terminals.get(symbol as usize) {
            Some(terminal) => &terminal.name,
            None => "$END",
        }
    }

    /// The spelling of the terminal `name` when it is a literal, such as `condition:`.
    pub fn literal(&self, name: &str) -> Option<&str> {
        self.terminals
            .iter()
            .find(|terminal| terminal.name == name)
            .and_then(|terminal| match &terminal.recognizer {
                Recognizer::Literal(spelling) => Some(spelling.as_str()),
                _ => None,
            })
    }

    /// How an error message names a terminal: a literal by its spelling, `$END` as the end of
    /// the text, any other terminal by its name.
    pub fn describe(&self, name: &str) -> String {
        if name == "$END" {
            return "the end of the rule".to_owned();
        }
        match self
            .terminals
            .iter()
            .find(|terminal| terminal.name == name)
            .map(|terminal| &terminal.recognizer)
        {
            Some(Recognizer::Literal(spelling)) => format!("'{spelling}'"),
            // Each other terminal as Quarry's reporter describes the text it takes.
            _ => match name {
                "ARG_NAME" => "an argument name",
                "IDENTIFIER" => "a name",
                "METADATA_KEY" => "a metadata key",
                "MODIFIER" => "a string modifier",
                "NUMBER" => "a number",
                "PARAM_NAME" => "a parameter name",
                "PARAM_TYPE" => "a parameter type",
                "PATTERN_OPERATOR" => "a comparison operator",
                "SIGNED_INT" => "an integer",
                "START_EARLY" => "'start early'",
                "STRING" => "a string",
                "STRING_VAR" => "a $string reference",
                "VAR_NAME" => "a variable name",
                other => other,
            }
            .to_owned(),
        }
    }

    /// The terminals the parser with state stack `stack` accepts, sorted by name, as Lark's
    /// `InteractiveParser.accepts()` finds them: each terminal of the top state's actions
    /// whose reductions on a copy of the stack reach a shift, or for `$END`, an end state.
    pub fn accepts(&self, stack: &[usize]) -> Vec<&str> {
        let Some(&top) = stack.last() else {
            return Vec::new();
        };
        let mut names: Vec<&str> = self.states[top]
            .actions
            .keys()
            .filter(|&&symbol| symbol <= self.end && self.shifts(stack, symbol))
            .map(|&symbol| self.terminal_name(symbol))
            .collect();
        names.sort_unstable();
        names
    }

    /// Whether feeding `symbol` to the parser with state stack `stack` reaches a shift, or for
    /// `$END`, which is never shifted, an end state.
    fn shifts(&self, stack: &[usize], symbol: Symbol) -> bool {
        let mut stack = stack.to_vec();
        loop {
            let Some(&top) = stack.last() else {
                return false;
            };
            match self.states[top].actions.get(&symbol) {
                None => return false,
                Some(Action::Shift(_)) => return true,
                Some(&Action::Reduce(rule)) => {
                    let rule = &self.rules[rule];
                    if rule.len >= stack.len() {
                        return false;
                    }
                    stack.truncate(stack.len() - rule.len);
                    let goto = stack
                        .last()
                        .and_then(|&state| self.states[state].actions.get(&rule.origin));
                    let Some(&Action::Shift(next)) = goto else {
                        return false;
                    };
                    if symbol == self.end && self.start_states.iter().any(|&(_, end)| end == next) {
                        return true;
                    }
                    stack.push(next);
                }
            }
        }
    }
}

/// The tables, loaded on first use in each process generation (S-H-35).
pub(crate) fn tables() -> &'static Tables {
    static TABLES: PerProcess<Tables> = PerProcess::new();
    TABLES.get(|| match load() {
        Ok(tables) => tables,
        // The embedded export is fixed at build time and the table test loads it, so this
        // fails only on a build whose export the code does not implement.
        Err(problem) => panic!("the embedded parser tables are invalid: {problem}"),
    })
}

#[derive(Deserialize)]
struct Export {
    format: String,
    inventory: Inventory,
    terminal_policies: Vec<PolicyEntry>,
    unicode_classes: UnicodeClasses,
}

#[derive(Deserialize)]
struct UnicodeClasses {
    python_isspace: Vec<(u32, u32)>,
    python_word: Vec<(u32, u32)>,
}

#[derive(Deserialize)]
struct Inventory {
    terminals: Vec<TerminalRecord>,
    rules: Vec<RuleRecord>,
    states: Vec<StateRecord>,
    start_states: HashMap<String, usize>,
    end_states: HashMap<String, usize>,
    lexers: HashMap<String, LexerRecord>,
    root_lexer: String,
    ignore_tokens: Vec<String>,
}

#[derive(Deserialize)]
struct TerminalRecord {
    name: String,
    pattern: PatternRecord,
}

#[derive(Deserialize)]
struct PatternRecord {
    #[serde(rename = "type")]
    kind: String,
    value: String,
    flags: Vec<String>,
    regexp: String,
}

#[derive(Deserialize)]
struct RuleRecord {
    id: usize,
    origin: String,
    alias: Option<String>,
    expansion: Vec<SymbolRecord>,
    options: RuleOptions,
    child_projection: Vec<Wrapper>,
    callback_name: String,
}

#[derive(Deserialize)]
struct SymbolRecord {
    name: String,
    terminal: bool,
    filter_out: bool,
}

#[derive(Deserialize)]
struct RuleOptions {
    expand1: bool,
    keep_all_tokens: bool,
}

#[derive(Deserialize)]
struct Wrapper {
    callable: String,
    #[serde(default)]
    args: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct StateRecord {
    id: usize,
    actions: Vec<(String, String, usize)>,
    lexer: String,
}

#[derive(Deserialize)]
struct LexerRecord {
    scanner_terminals: Vec<String>,
    ignore_types: Vec<String>,
    callbacks: HashMap<String, CallbackRecord>,
    g_regex_flags: u64,
    use_bytes: bool,
}

#[derive(Deserialize)]
struct CallbackRecord {
    #[serde(rename = "type")]
    kind: String,
    terminals: Vec<String>,
}

#[derive(Deserialize)]
struct PolicyEntry {
    terminal: String,
    policy_id: String,
    #[serde(default)]
    parameters: HashMap<String, String>,
}

#[derive(Deserialize)]
struct PolicyRecord {
    policy_definitions: HashMap<String, PolicyDefinition>,
}

#[derive(Deserialize)]
struct PolicyDefinition {
    #[serde(default)]
    alternatives: Option<Vec<String>>,
}

const ESCAPE_SINGLE: &str = "lark.parse_tree_builder.ExpandSingleChild";
const FILTER: &str = "lark.parse_tree_builder.ChildFilterLALR";
const FILTER_NO_PLACEHOLDERS: &str = "lark.parse_tree_builder.ChildFilterLALR_NoPlaceholders";

fn load() -> Result<Tables, String> {
    let export: Export = serde_json::from_str(GRAMMAR).map_err(|error| error.to_string())?;
    let policy: PolicyRecord = serde_json::from_str(POLICY).map_err(|error| error.to_string())?;
    if export.format != "reviewed-lark-structural-export/v1" {
        return Err(format!("export format {}", export.format));
    }
    let inventory = export.inventory;

    // Symbols: the terminals in export order, then `$END`, then the rules.
    let mut symbols: HashMap<&str, Symbol> = HashMap::new();
    for (index, terminal) in inventory.terminals.iter().enumerate() {
        symbols.insert(&terminal.name, symbol(index)?);
    }
    let end = symbol(inventory.terminals.len())?;
    symbols.insert("$END", end);
    for rule in &inventory.rules {
        let next = symbol(symbols.len())?;
        symbols.entry(&rule.origin).or_insert(next);
    }
    let find = |name: &str| {
        symbols
            .get(name)
            .copied()
            .ok_or(format!("unknown symbol {name}"))
    };

    let terminals = terminals(&inventory.terminals, &export.terminal_policies, &policy)?;

    let mut lexer_index: HashMap<&str, usize> = HashMap::new();
    let mut lexers = Vec::with_capacity(inventory.lexers.len());
    let mut lexer_keys: Vec<&String> = inventory.lexers.keys().collect();
    lexer_keys.sort();
    for key in lexer_keys {
        let record = &inventory.lexers[key];
        lexer_index.insert(key, lexers.len());
        lexers.push(lexer(
            key,
            record,
            &inventory.ignore_tokens,
            &find,
            &terminals,
        )?);
    }
    let lexer_of = |key: &str| {
        lexer_index
            .get(key)
            .copied()
            .ok_or(format!("unknown lexer {key}"))
    };

    let mut rules = Vec::with_capacity(inventory.rules.len());
    for (index, record) in inventory.rules.iter().enumerate() {
        if record.id != index {
            return Err(format!("rule {} is not numbered in order", record.id));
        }
        rules.push(rule(record, &find)?);
    }

    let states = inventory
        .states
        .iter()
        .enumerate()
        .map(|(index, record)| {
            state(
                index,
                record,
                inventory.states.len(),
                rules.len(),
                &find,
                &lexer_of,
            )
        })
        .collect::<Result<Vec<_>, String>>()?;

    let entry = |name: &str| -> Result<(usize, usize), String> {
        let start = *inventory
            .start_states
            .get(name)
            .ok_or(format!("no start state {name}"))?;
        let end = *inventory
            .end_states
            .get(name)
            .ok_or(format!("no end state {name}"))?;
        Ok((start, end))
    };
    Ok(Tables {
        terminals,
        python_space: char_class("python_isspace", export.unicode_classes.python_isspace)?,
        python_word: char_class("python_word", export.unicode_classes.python_word)?,
        end,
        states,
        lexers,
        root_lexer: lexer_of(&inventory.root_lexer)?,
        rules,
        start_states: [entry("start")?, entry("module")?],
    })
}

/// Each terminal, in export order, with the recognizer of its reviewed policy.
fn terminals(
    records: &[TerminalRecord],
    entries: &[PolicyEntry],
    policy: &PolicyRecord,
) -> Result<Vec<Terminal>, String> {
    let policies: HashMap<&str, &PolicyEntry> = entries
        .iter()
        .map(|entry| (entry.terminal.as_str(), entry))
        .collect();
    records
        .iter()
        .map(|record| {
            let entry = policies
                .get(record.name.as_str())
                .ok_or(format!("no policy for {}", record.name))?;
            terminal(record, entry, policy)
        })
        .collect()
}

/// One terminal and the recognizer its reviewed policy names, which must implement the
/// terminal's exported pattern.
fn terminal(
    record: &TerminalRecord,
    entry: &PolicyEntry,
    policy: &PolicyRecord,
) -> Result<Terminal, String> {
    let alternatives = policy
        .policy_definitions
        .get(&entry.policy_id)
        .and_then(|definition| definition.alternatives.as_deref());
    let spelling = entry.parameters.get("spelling").map(String::as_str);
    let (recognizer, regexp) = Recognizer::of(&entry.policy_id, spelling, alternatives)?;
    let pattern = &record.pattern;
    let implemented = match &recognizer {
        Recognizer::Literal(spelling) => pattern.kind == "str" && &pattern.value == spelling,
        Recognizer::Ordered(alternatives) => {
            pattern.regexp == format!("(?:{})", alternatives.join("|"))
        }
        _ => Some(pattern.regexp.as_str()) == regexp,
    };
    if !implemented || !pattern.flags.is_empty() {
        return Err(format!(
            "terminal {} is not the pattern its recognizer implements",
            record.name
        ));
    }
    Ok(Terminal {
        name: record.name.clone(),
        recognizer,
    })
}

/// One LR state, numbered `index`.
fn state(
    index: usize,
    record: &StateRecord,
    state_count: usize,
    rule_count: usize,
    find: &dyn Fn(&str) -> Result<Symbol, String>,
    lexer_of: &dyn Fn(&str) -> Result<usize, String>,
) -> Result<State, String> {
    if record.id != index {
        return Err(format!("state {} is not numbered in order", record.id));
    }
    let actions = record
        .actions
        .iter()
        .map(|(name, kind, argument)| {
            let action = match kind.as_str() {
                "shift" if *argument < state_count => Action::Shift(*argument),
                "reduce" if *argument < rule_count => Action::Reduce(*argument),
                _ => return Err(format!("state {index}: action {kind} {argument}")),
            };
            Ok((find(name)?, action))
        })
        .collect::<Result<_, String>>()?;
    Ok(State {
        actions,
        lexer: lexer_of(&record.lexer)?,
    })
}

/// One contextual lexer record.
fn lexer(
    key: &str,
    record: &LexerRecord,
    ignore_tokens: &[String],
    find: &dyn Fn(&str) -> Result<Symbol, String>,
    terminals: &[Terminal],
) -> Result<Lexer, String> {
    if record.g_regex_flags != 0 || record.use_bytes {
        return Err(format!("lexer {key} has regex flags or bytes mode"));
    }
    if record
        .ignore_types
        .iter()
        .any(|name| !ignore_tokens.contains(name))
    {
        return Err(format!(
            "lexer {key} ignores a terminal the grammar does not"
        ));
    }
    let symbols = |names: &[String]| {
        names
            .iter()
            .map(|name| find(name))
            .collect::<Result<Vec<_>, _>>()
    };
    let mut unless = HashMap::new();
    for (name, callback) in &record.callbacks {
        if callback.kind != "lark.lexer.UnlessCallback" {
            return Err(format!("lexer {key} has a {} callback", callback.kind));
        }
        let targets = symbols(&callback.terminals)?;
        if targets.iter().any(|&target| {
            !matches!(
                terminals[target as usize].recognizer,
                Recognizer::Literal(_)
            )
        }) {
            return Err(format!(
                "lexer {key} remaps {name} to a terminal that is not a literal"
            ));
        }
        unless.insert(find(name)?, targets);
    }
    Ok(Lexer {
        scanner: symbols(&record.scanner_terminals)?,
        ignore: symbols(&record.ignore_types)?,
        unless,
    })
}

/// A character class from its exported ranges, which must be sorted, disjoint and non-empty.
fn char_class(name: &str, ranges: Vec<(u32, u32)>) -> Result<CharClass, String> {
    let ordered = ranges.iter().all(|&(start, end)| start < end)
        && ranges.windows(2).all(|pair| pair[0].1 < pair[1].0);
    if ordered {
        Ok(CharClass(ranges))
    } else {
        Err(format!("the {name} ranges are not sorted and disjoint"))
    }
}

fn symbol(index: usize) -> Result<Symbol, String> {
    Symbol::try_from(index).map_err(|_| "too many grammar symbols".to_owned())
}

/// The reduction of one rule, from the Lark wrappers its record lists.
fn rule(
    record: &RuleRecord,
    find: &dyn Fn(&str) -> Result<Symbol, String>,
) -> Result<Rule, String> {
    let problem = |what: &str| format!("rule {} ({}): {what}", record.id, record.callback_name);
    if record.options.keep_all_tokens {
        return Err(problem("keeps all tokens"));
    }
    let mut expand_single = false;
    let mut include = None;
    let mut missing_after = 0;
    for (position, wrapper) in record.child_projection.iter().enumerate() {
        match wrapper.callable.as_str() {
            // Lark applies the last wrapper first, so the child filter, when there is one,
            // runs before the single-child expansion listed ahead of it.
            ESCAPE_SINGLE if position == 0 => expand_single = true,
            FILTER | FILTER_NO_PLACEHOLDERS if include.is_none() => {
                let placeholders = wrapper.callable == FILTER;
                let (kept, after) = filter_arguments(wrapper.args.as_ref(), placeholders)
                    .ok_or_else(|| problem("unreadable child filter"))?;
                include = Some(kept);
                missing_after = after;
            }
            other => return Err(problem(&format!("unimplemented wrapper {other}"))),
        }
    }
    // Lark expands a single child for a `?rule`'s alternatives that have no alias.
    if expand_single != (record.options.expand1 && record.alias.is_none()) {
        return Err(problem("single-child expansion differs from expand1"));
    }
    // Every child the filter drops must be punctuation and every inlined child a helper rule,
    // so the tree keeps exactly Lark's children and the punctuation holds the rest.
    for (index, symbol) in record.expansion.iter().enumerate() {
        let kept = match &include {
            Some(kept) => kept.iter().find(|item| item.index == index),
            None => None,
        };
        let valid = match (&include, kept) {
            (None, _) => !symbol.filter_out,
            (Some(_), None) => symbol.terminal && symbol.filter_out,
            (Some(_), Some(item)) => {
                !symbol.filter_out
                    && (!item.expand || (!symbol.terminal && symbol.name.starts_with('_')))
            }
        };
        if !valid {
            return Err(problem(&format!(
                "child {index} ({}) is not projected as Lark does",
                symbol.name
            )));
        }
    }
    if let Some(kept) = &include
        && kept.iter().any(|item| item.index >= record.expansion.len())
    {
        return Err(problem(
            "the child filter names a child the rule does not have",
        ));
    }
    Ok(Rule {
        origin: find(&record.origin)?,
        kind: record.callback_name.clone(),
        len: record.expansion.len(),
        include,
        missing_after,
        expand_single,
    })
}

/// The kept children and trailing placeholders of a child filter's arguments:
/// `[[[index, expand], ...]]`, or with placeholders `[[[index, expand, before], ...], after]`.
fn filter_arguments(
    args: Option<&serde_json::Value>,
    placeholders: bool,
) -> Option<(Vec<Include>, usize)> {
    let args = args?.as_array()?;
    let items = args.first()?.as_array()?;
    let mut kept = Vec::with_capacity(items.len());
    for item in items {
        let item = item.as_array()?;
        let index = usize::try_from(item.first()?.as_u64()?).ok()?;
        let expand = item.get(1)?.as_bool()?;
        let missing_before = if placeholders {
            usize::try_from(item.get(2)?.as_u64()?).ok()?
        } else {
            0
        };
        kept.push(Include {
            index,
            expand,
            missing_before,
        });
    }
    let missing_after = if placeholders {
        usize::try_from(args.get(1)?.as_u64()?).ok()?
    } else {
        0
    };
    Some((kept, missing_after))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_embedded_tables_load() {
        let tables = load().unwrap();
        assert_eq!(tables.terminals.len(), 79);
        assert!(tables.states.len() > 800);
        assert!(tables.rules.iter().any(|rule| rule.kind == "eq_op"));
        // U+0345 is alphabetic to Rust but not `str.isalnum()`; U+2028 is Python whitespace.
        assert!(!tables.python_word.contains('\u{345}'));
        assert!(tables.python_word.contains('é') && tables.python_word.contains('_'));
        assert!(tables.python_space.contains('\u{2028}') && !tables.python_space.contains('x'));
    }
}
