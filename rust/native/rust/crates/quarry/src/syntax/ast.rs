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

//! The abstract syntax: declarations, blocks and expressions as written, each with its span.
//!
//! The tree keeps the source's structure and spellings: literals keep their source text
//! (decoding belongs to the checker), parentheses are [`ExprKind::Group`], and equality keeps
//! the spelling it was written with ([`Equality`]). Names are not resolved.

use super::tree::{Child, Node, Span, Token};
use super::{ErrorKind, ParseError};
use crate::foundation::numbers::decimal_digit_limit;
use crate::foundation::quoting::py_repr_str;

/// The declarations of one module.
#[derive(Clone, Debug, PartialEq)]
pub struct Module {
    /// The declarations, in source order.
    pub declarations: Vec<Declaration>,
    /// The module's text.
    pub span: Span,
}

/// One declaration of a module.
#[derive(Clone, Debug, PartialEq)]
pub enum Declaration {
    /// `rule "name"` or `private rule "name"`.
    Rule(Box<Rule>),
    /// `private value "name"`.
    Value(Box<Value>),
}

/// `[private] rule "name"` with its blocks.
#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    /// The declaration's text.
    pub span: Span,
    /// The `private` marker, when written.
    pub private: Option<Span>,
    /// The rule's name.
    pub name: Text,
    /// The `imports:` groups; empty without the block.
    pub imports: Vec<ImportGroup>,
    /// The `metadata:` entries; empty without the block.
    pub metadata: Vec<MetadataItem>,
    /// The `conversation:` value.
    pub conversation: Option<Expr>,
    /// The `strings:` declarations; empty without the block.
    pub strings: Vec<StringDef>,
    /// The `variables:` bindings; empty without the block.
    pub variables: Vec<Binding>,
    /// The `parameters:` declarations; empty without the block.
    pub parameters: Vec<Parameter>,
    /// The `condition:`, which every rule has (S-F-1).
    pub condition: Expr,
    /// The `collect:` value.
    pub collect: Option<Expr>,
}

/// `private value "name"` with its blocks.
#[derive(Clone, Debug, PartialEq)]
pub struct Value {
    /// The declaration's text.
    pub span: Span,
    /// The value's name.
    pub name: Text,
    /// The `imports:` groups; empty without the block.
    pub imports: Vec<ImportGroup>,
    /// The `strings:` declarations; empty without the block.
    pub strings: Vec<StringDef>,
    /// The `value:` expression.
    pub value: Expr,
}

/// A name as written: an identifier, a `$string` or a key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Name {
    /// The name's text.
    pub text: String,
    /// Where it is.
    pub span: Span,
}

/// A string literal as written, quotes and escapes included.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Text {
    /// The literal's source text.
    pub raw: String,
    /// Where it is.
    pub span: Span,
}

/// `name = "rule" [start early]` or `name = category "c" [start early]` under `imports:`.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportGroup {
    /// The group's text.
    pub span: Span,
    /// The group's name.
    pub name: Name,
    /// What the group imports.
    pub source: ImportSource,
    /// Each `start early` hint, in order. The hint still parses, and the linker rejects it:
    /// it was removed on 2026-12-02 (S-F-15).
    pub start_early: Vec<Span>,
}

/// What an import group names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImportSource {
    /// A rule by name.
    Rule(Text),
    /// `category "c"`: every rule of a category.
    Category(Text),
}

/// `key = "value"` under `metadata:`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataItem {
    /// The entry's text.
    pub span: Span,
    /// The key.
    pub key: Name,
    /// The value.
    pub value: Text,
}

/// `$name = pattern modifiers` under `strings:`.
#[derive(Clone, Debug, PartialEq)]
pub struct StringDef {
    /// The declaration's text.
    pub span: Span,
    /// The `$name`.
    pub name: Name,
    /// The pattern: a string literal or an array of values.
    pub value: Literal,
    /// The modifiers, in order.
    pub modifiers: Vec<Modifier>,
}

/// One modifier of a string declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Modifier {
    /// `nocase`, `fullword`, `base64` or `regex`.
    Flag(Name),
    /// `valid "name"`.
    Valid(Text),
    /// `before "spec"`.
    Before(Text),
    /// `after "spec"`.
    After(Text),
}

/// `name = expression` under `variables:`.
#[derive(Clone, Debug, PartialEq)]
pub struct Binding {
    /// The binding's text.
    pub span: Span,
    /// The variable's name.
    pub name: Name,
    /// Its expression.
    pub value: Expr,
}

/// `name: type [policy | load]` under `parameters:`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parameter {
    /// The declaration's text.
    pub span: Span,
    /// The parameter's name.
    pub name: Name,
    /// `boolean`, `number` or `text`.
    pub kind: Name,
    /// When the host supplies the value, by the marker written (S-F-7).
    pub binding: ParameterBinding,
}

/// The binding of a parameter, by its marker (S-F-7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParameterBinding {
    /// No marker: with each scan.
    Scan,
    /// `policy`, at this span: once, to `compile_policy`.
    Policy(Span),
    /// `load`, at this span: once, as `load_parameters` (S-F-10).
    Load(Span),
}

/// An expression and the text it covers.
#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    /// The expression's text, punctuation included.
    pub span: Span,
    /// The expression.
    pub kind: ExprKind,
}

/// One expression form of the grammar.
#[derive(Clone, Debug, PartialEq)]
pub enum ExprKind {
    /// `then if test else otherwise`.
    Conditional {
        /// The value when `test` holds.
        then: Box<Expr>,
        /// The test.
        test: Box<Expr>,
        /// The value otherwise.
        otherwise: Box<Expr>,
    },
    /// `a or b or ...`, two or more operands.
    Or(Vec<Expr>),
    /// `a and b and ...`, two or more operands.
    And(Vec<Expr>),
    /// `not a`.
    Not(Box<Expr>),
    /// An event-order operator: `a before b`, `a after (within: N) b`, `a until b` and so on.
    Flow {
        /// The operator.
        op: FlowOp,
        /// The `(within: N)` bound.
        within: Option<Number>,
        /// The left operand.
        left: Box<Expr>,
        /// The right operand.
        right: Box<Expr>,
    },
    /// A comparison.
    Compare {
        /// The operator.
        op: CompareOp,
        /// The left side.
        left: Box<Expr>,
        /// The right side.
        right: Box<Expr>,
    },
    /// `text contains needle`.
    Contains {
        /// The searched value.
        text: Box<Expr>,
        /// What is searched for.
        needle: Box<Expr>,
    },
    /// `text contains_any [..]` or `text contains_any $s`.
    ContainsAny {
        /// The searched value.
        text: Box<Expr>,
        /// What is searched for.
        needles: Needles,
    },
    /// `text ~ pattern`.
    Regex {
        /// The searched value.
        text: Box<Expr>,
        /// The pattern.
        pattern: Box<Expr>,
    },
    /// `value matches { ... }`.
    Matches {
        /// The matched value.
        value: Box<Expr>,
        /// The block's tests, joined by `or`.
        tests: Vec<PatternTest>,
    },
    /// `needle in haystack [as name]`.
    In {
        /// The left operand.
        needle: Box<Expr>,
        /// The right operand.
        haystack: Box<Expr>,
        /// The capture's name.
        capture: Option<Name>,
    },
    /// `inner inside outer`.
    Inside {
        /// The left operand.
        inner: Box<Expr>,
        /// The right operand.
        outer: Box<Expr>,
    },
    /// `value as name`.
    Bind {
        /// The named value.
        value: Box<Expr>,
        /// The name.
        name: Name,
    },
    /// `a + b`, `a - b` or `a * b`.
    Arith {
        /// The operator.
        op: ArithOp,
        /// The left operand.
        left: Box<Expr>,
        /// The right operand.
        right: Box<Expr>,
    },
    /// `name(arguments)`.
    Call {
        /// The function's name.
        name: Name,
        /// The arguments, in order.
        arguments: Vec<Argument>,
    },
    /// `base` with fields, method calls, indexes, slices and expansions applied left to
    /// right, such as `messages[-1].content.lower()`. The steps are a list, so a chain of
    /// any length nests no deeper than its base.
    Postfix {
        /// The value the first step applies to.
        base: Box<Expr>,
        /// The steps, in source order; never empty.
        steps: Vec<Postfix>,
    },
    /// `@name` or `@prefix*`.
    StringPosition {
        /// The string's name, without `@`.
        name: Name,
        /// Whether `*` follows.
        wildcard: bool,
    },
    /// `#name` or `#prefix*`.
    StringCount {
        /// The string's name, without `#`.
        name: Name,
        /// Whether `*` follows.
        wildcard: bool,
    },
    /// `N of (...)`, `any of (...)` or `all of (...)`.
    StringSet {
        /// The quantifier.
        quantifier: Quantifier,
        /// The strings and groups listed.
        members: Vec<SetMember>,
    },
    /// `$name`.
    StringVar(Name),
    /// A name: a variable, a surface, a binder or a group.
    Name(Name),
    /// A literal value.
    Literal(Literal),
    /// `(expression)`.
    Group(Box<Expr>),
    /// `any x in collection where test` or `all x in collection where test`.
    Quantified {
        /// `any` or `all`.
        quantifier: Every,
        /// The bound name.
        binder: Name,
        /// The collection.
        collection: Box<Expr>,
        /// The test of each element.
        test: Box<Expr>,
    },
    /// `[item for binder in collection if test]`.
    Filter {
        /// The kept element's name.
        item: Name,
        /// The bound name.
        binder: Name,
        /// The collection.
        collection: Box<Expr>,
        /// The test of each element.
        test: Box<Expr>,
    },
    /// `[value for binder in collection [if test]]`.
    Map {
        /// The value of each element.
        value: Box<Expr>,
        /// The bound name.
        binder: Name,
        /// The collection.
        collection: Box<Expr>,
        /// The test of each element.
        filter: Option<Box<Expr>>,
    },
}

/// One step of a postfix chain.
#[derive(Clone, Debug, PartialEq)]
pub struct Postfix {
    /// The step's own text, such as `.content` or `[1:]`.
    pub span: Span,
    /// The step.
    pub kind: PostfixKind,
}

/// The kind of a postfix step.
#[derive(Clone, Debug, PartialEq)]
pub enum PostfixKind {
    /// `.name(arguments)`.
    Method {
        /// The method's name.
        name: Name,
        /// The arguments, in order.
        arguments: Vec<Argument>,
    },
    /// `.name`.
    Field(Name),
    /// `[expression]`.
    Index(Expr),
    /// `[-1]`: an integer index, which may be negative.
    IntegerIndex(Integer),
    /// `[from:to]`, either bound optional.
    Slice {
        /// The first index.
        from: Option<Integer>,
        /// The index after the last.
        to: Option<Integer>,
    },
    /// `.*`.
    Expand,
}

/// A comparison operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompareOp {
    /// Equality, with its spelling.
    Eq(Equality),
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

/// How an equality is spelled (S-A-9, S-F-34).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Equality {
    /// `==`, the canonical spelling.
    Canonical,
    /// `=`, the deprecated spelling, which loads with a warning naming `==`.
    Deprecated,
}

/// An event-order operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowOp {
    /// `before`.
    Before,
    /// `right_before`.
    RightBefore,
    /// `after`.
    After,
    /// `right_after`.
    RightAfter,
    /// `until`.
    Until,
}

/// An arithmetic operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArithOp {
    /// `+`.
    Add,
    /// `-`.
    Sub,
    /// `*`.
    Mul,
}

/// What `contains_any` searches for.
#[derive(Clone, Debug, PartialEq)]
pub enum Needles {
    /// A written array.
    Array(Literal),
    /// A declared string.
    String(Name),
}

/// One test of a `matches { }` block.
#[derive(Clone, Debug, PartialEq)]
pub struct PatternTest {
    /// The test's text.
    pub span: Span,
    /// What is tested.
    pub subject: Subject,
    /// The operator.
    pub op: PatternOp,
    /// The operand.
    pub value: Literal,
}

/// The left side of a `matches { }` test.
#[derive(Clone, Debug, PartialEq)]
pub enum Subject {
    /// A bare field name of the matched value.
    Field(Name),
    /// Any other value.
    Value(Expr),
}

/// The operator of a `matches { }` test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatternOp {
    /// `contains`.
    Contains,
    /// A comparison.
    Compare(CompareOp),
}

/// An argument of a call.
#[derive(Clone, Debug, PartialEq)]
pub enum Argument {
    /// By position.
    Positional(Expr),
    /// `name = value`.
    Named {
        /// The parameter's name.
        name: Name,
        /// The value.
        value: Expr,
    },
}

/// The quantifier of `N of (...)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Quantifier {
    /// A number.
    Count(Number),
    /// `any`.
    Any,
    /// `all`.
    All,
}

/// `any` or `all` before a binder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Every {
    /// `any`.
    Any,
    /// `all`.
    All,
}

/// One member of `N of (...)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SetMember {
    /// `$name` or `$prefix*`.
    String {
        /// The `$name`.
        name: Name,
        /// Whether `*` follows.
        wildcard: bool,
    },
    /// An import group's name.
    Group(Name),
}

/// A number as written, unsigned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Number {
    /// The number's source text.
    pub raw: String,
    /// Where it is.
    pub span: Span,
}

/// An integer index or slice bound as written, sign included.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Integer {
    /// The integer's source text.
    pub raw: String,
    /// Where it is.
    pub span: Span,
}

/// A literal value and its text.
#[derive(Clone, Debug, PartialEq)]
pub struct Literal {
    /// The literal's text.
    pub span: Span,
    /// The value.
    pub kind: LiteralKind,
}

/// A literal value as written.
#[derive(Clone, Debug, PartialEq)]
pub enum LiteralKind {
    /// A string literal's source text, quotes and escapes included.
    String(String),
    /// A number's source text, and whether a `-` precedes it.
    Number {
        /// The digits as written, without the sign.
        raw: String,
        /// Whether `-` precedes it.
        negative: bool,
    },
    /// `true`.
    True,
    /// `false`.
    False,
    /// `null`.
    Null,
    /// `[value, ...]`.
    Array(Vec<Literal>),
}

type Result<T> = std::result::Result<T, ParseError>;

/// The module a `module` tree holds.
pub(crate) fn module(node: &Node<'_>) -> Result<Module> {
    expect_kind(node, "module")?;
    let declarations = node
        .children
        .iter()
        .map(|child| {
            let declaration = as_node(child, node)?;
            match declaration.kind {
                "rule" => rule(declaration).map(|rule| Declaration::Rule(Box::new(rule))),
                "value_decl" => value(declaration).map(|value| Declaration::Value(Box::new(value))),
                _ => Err(malformed(declaration)),
            }
        })
        .collect::<Result<_>>()?;
    Ok(Module {
        declarations,
        span: node.span,
    })
}

/// The rule a `rule` tree holds.
pub(crate) fn rule(node: &Node<'_>) -> Result<Rule> {
    expect_kind(node, "rule")?;
    let mut private = None;
    let mut name = None;
    let mut imports = Vec::new();
    let mut metadata = Vec::new();
    let mut conversation = None;
    let mut strings = Vec::new();
    let mut variables = Vec::new();
    let mut parameters = Vec::new();
    let mut condition = None;
    let mut collect = None;
    for child in &node.children {
        match child {
            Child::Token(token) if name.is_none() && token.terminal == "STRING" => {
                name = Some(token);
            }
            Child::Node(block) => match block.kind {
                "private_marker" => private = Some(block.span),
                "imports_block" => imports = self::imports(block)?,
                "metadata_block" => metadata = self::metadata(block)?,
                "conversation_block" => conversation = Some(expr(only(block)?, block)?),
                "strings_block" => strings = self::strings(block)?,
                "variables_block" => variables = self::variables(block)?,
                "parameters_block" => parameters = self::parameters(block)?,
                "condition" => condition = Some(expr(only(block)?, block)?),
                "collect_block" => collect = Some(expr(only(block)?, block)?),
                _ => return Err(malformed(block)),
            },
            _ => return Err(malformed(node)),
        }
    }
    let name = name.ok_or_else(|| malformed(node))?;
    // S-F-1: the grammar leaves `condition:` optional, and every rule has one, as Python's
    // transformer requires.
    let condition = condition.ok_or(ParseError {
        kind: ErrorKind::MissingCondition,
        position: node.span.start,
        expected: Vec::new(),
    })?;
    Ok(Rule {
        span: node.span,
        private,
        name: decoded_text_token(name)?,
        imports,
        metadata,
        conversation,
        strings,
        variables,
        parameters,
        condition,
        collect,
    })
}

fn value(node: &Node<'_>) -> Result<Value> {
    let (last, blocks) = node.children.split_last().ok_or_else(|| malformed(node))?;
    let (name, blocks) = blocks.split_first().ok_or_else(|| malformed(node))?;
    let mut declared_imports = Vec::new();
    let mut declared_strings = Vec::new();
    for block in blocks {
        let block = as_node(block, node)?;
        match block.kind {
            "imports_block" => declared_imports = imports(block)?,
            "strings_block" => declared_strings = strings(block)?,
            _ => return Err(malformed(block)),
        }
    }
    let body = expr(last, node)?;
    Ok(Value {
        span: node.span,
        name: decoded_text_token(as_token(name, node)?)?,
        imports: declared_imports,
        strings: declared_strings,
        value: body,
    })
}

fn imports(block: &Node<'_>) -> Result<Vec<ImportGroup>> {
    items(block, "import_group", |group| {
        let (first, rest) = group
            .children
            .split_first()
            .ok_or_else(|| malformed(group))?;
        let (source, hints) = rest.split_first().ok_or_else(|| malformed(group))?;
        let source = match source {
            Child::Token(token) => ImportSource::Rule(decoded_text_token(token)?),
            Child::Node(category) if category.kind == "import_category" => {
                ImportSource::Category(decoded_text_token(as_token(only(category)?, category)?)?)
            }
            _ => return Err(malformed(group)),
        };
        let start_early = hints
            .iter()
            .map(|hint| as_node(hint, group).map(|hint| hint.span))
            .collect::<Result<_>>()?;
        Ok(ImportGroup {
            span: group.span,
            name: name(as_token(first, group)?),
            source,
            start_early,
        })
    })
}

fn metadata(block: &Node<'_>) -> Result<Vec<MetadataItem>> {
    items(block, "metadata_item", |item| {
        let [key, value] = item.children.as_slice() else {
            return Err(malformed(item));
        };
        Ok(MetadataItem {
            span: item.span,
            key: name(as_token(key, item)?),
            value: decoded_text_token(as_token(value, item)?)?,
        })
    })
}

fn strings(block: &Node<'_>) -> Result<Vec<StringDef>> {
    items(block, "string_def", |def| {
        let (first, rest) = def.children.split_first().ok_or_else(|| malformed(def))?;
        let (pattern, modifiers) = rest.split_first().ok_or_else(|| malformed(def))?;
        let lower_modifiers = || match modifiers {
            [] => Ok(Vec::new()),
            [Child::Node(list)] if list.kind == "string_modifiers" => list
                .children
                .iter()
                .map(|modifier| self::modifier(modifier, list))
                .collect::<Result<Vec<_>>>(),
            _ => Err(malformed(def)),
        };
        let (value, modifiers) = match pattern {
            Child::Token(token) => {
                let modifiers = lower_modifiers()?;
                let regex = modifiers.iter().any(
                    |modifier| matches!(modifier, Modifier::Flag(flag) if flag.text == "regex"),
                );
                if !regex {
                    check_string_spelling(token)?;
                }
                (
                    Literal {
                        span: token.span,
                        kind: LiteralKind::String(token.text.to_owned()),
                    },
                    modifiers,
                )
            }
            Child::Node(array) => (literal(array)?, lower_modifiers()?),
            Child::Missing => return Err(malformed(def)),
        };
        Ok(StringDef {
            span: def.span,
            name: name(as_token(first, def)?),
            value,
            modifiers,
        })
    })
}

fn modifier(child: &Child<'_>, parent: &Node<'_>) -> Result<Modifier> {
    match child {
        Child::Token(token) => Ok(Modifier::Flag(name(token))),
        Child::Node(node) => {
            let operand = as_token(only(node)?, node)?;
            match node.kind {
                "valid_modifier" => Ok(Modifier::Valid(decoded_text_token(operand)?)),
                "before_modifier" => Ok(Modifier::Before(text(operand))),
                "after_modifier" => Ok(Modifier::After(text(operand))),
                _ => Err(malformed(node)),
            }
        }
        Child::Missing => Err(malformed(parent)),
    }
}

fn variables(block: &Node<'_>) -> Result<Vec<Binding>> {
    items(block, "variable_def", |def| {
        let [first, value] = def.children.as_slice() else {
            return Err(malformed(def));
        };
        Ok(Binding {
            span: def.span,
            name: name(as_token(first, def)?),
            value: expr(value, def)?,
        })
    })
}

fn parameters(block: &Node<'_>) -> Result<Vec<Parameter>> {
    items(block, "parameter_def", |def| {
        let (first, kind, binding) = match def.children.as_slice() {
            [first, kind] => (first, kind, ParameterBinding::Scan),
            [first, kind, marker] => {
                let marker = as_token(marker, def)?;
                let binding = match marker.terminal {
                    "POLICY_BOUND" => ParameterBinding::Policy(marker.span),
                    "LOAD_BOUND" => ParameterBinding::Load(marker.span),
                    _ => return Err(malformed(def)),
                };
                (first, kind, binding)
            }
            _ => return Err(malformed(def)),
        };
        Ok(Parameter {
            span: def.span,
            name: name(as_token(first, def)?),
            kind: name(as_token(kind, def)?),
            binding,
        })
    })
}

/// The items of a block, each a node of kind `kind`.
fn items<T>(block: &Node<'_>, kind: &str, read: impl Fn(&Node<'_>) -> Result<T>) -> Result<Vec<T>> {
    block
        .children
        .iter()
        .map(|child| {
            let item = as_node(child, block)?;
            expect_kind(item, kind)?;
            read(item)
        })
        .collect()
}

/// The expression a child of `parent` holds. Reading recurses only into the node's
/// descendants, so it is as deep as the tree at most, which the driver bounds
/// ([`MAX_DEPTH`](super::parser::MAX_DEPTH)), and the forms that nest one tree level per
/// operand are read in loops ([`chain`], [`atom`]), so the recursion grows only through
/// parentheses, calls, indexes, comprehensions and blocks, each several tree levels deep.
fn expr(child: &Child<'_>, parent: &Node<'_>) -> Result<Expr> {
    let node = unwrapped(as_node(child, parent)?)?;
    match node.kind {
        "not_op" | "conditional_op" | "add_op" | "sub_op" | "mul_op" => chain(node),
        _ => single(node),
    }
}

/// `node` without the wrappers of one child that Lark's tree keeps.
fn unwrapped<'a, 's>(mut node: &'a Node<'s>) -> Result<&'a Node<'s>> {
    loop {
        node = match (node.kind, node.children.as_slice()) {
            (
                "comparison" | "in_expr" | "condition" | "comprehension" | "or_expr" | "and_expr"
                | "atom",
                [inner],
            ) => as_node(inner, node)?,
            ("primary", [inner]) if node.punctuation.is_empty() => as_node(inner, node)?,
            _ => return Ok(node),
        };
    }
}

/// A chain of the operators that nest without parentheses, one tree level per operand:
/// `not` and `if`/`else` (right-recursive) and `+`, `-` and `*` (left-recursive), in any
/// mix. The spine is walked in a loop and the value built from its innermost operand out,
/// so a chain of any length costs one stack frame here.
fn chain(top: &Node<'_>) -> Result<Expr> {
    let mut spine = Vec::new();
    let mut node = top;
    loop {
        let (next, arms) = match (node.kind, node.children.as_slice()) {
            ("not_op", [operand]) => (operand, None),
            ("conditional_op", [then, test, otherwise]) => {
                (otherwise, Some([boxed(then, node)?, boxed(test, node)?]))
            }
            ("add_op" | "sub_op" | "mul_op", [left, _]) => (left, None),
            _ => break,
        };
        spine.push((node, arms));
        node = unwrapped(as_node(next, node)?)?;
    }
    let mut value = single(node)?;
    for (node, arms) in spine.into_iter().rev() {
        let inner = Box::new(value);
        let kind = match (node.kind, node.children.as_slice(), arms) {
            ("not_op", _, None) => ExprKind::Not(inner),
            ("conditional_op", _, Some([then, test])) => ExprKind::Conditional {
                then,
                test,
                otherwise: inner,
            },
            (kind, [_, right], None) => ExprKind::Arith {
                op: match kind {
                    "add_op" => ArithOp::Add,
                    "sub_op" => ArithOp::Sub,
                    _ => ArithOp::Mul,
                },
                left: inner,
                right: boxed(right, node)?,
            },
            _ => return Err(malformed(node)),
        };
        value = Expr {
            span: node.span,
            kind,
        };
    }
    Ok(value)
}

/// The expression of an unwrapped node that is not a [`chain`].
fn single(node: &Node<'_>) -> Result<Expr> {
    // One call through a function pointer keeps a single result slot in this frame.
    let read: fn(&Node<'_>) -> Result<ExprKind> = match node.kind {
        "or_expr" | "and_expr" => logic,
        "before_op" | "right_before_op" | "after_op" | "right_after_op" | "until_op"
        | "before_within_op" | "after_within_op" => flow,
        "eq_op" | "neq_op" | "gt_op" | "lt_op" | "gte_op" | "lte_op" => compare,
        "contains_op" | "contains_any_op" | "regex_op" | "matches_op" | "in_op"
        | "in_op_with_capture" | "inside_op" | "assignment" => test,
        "atom" => atom,
        "any_comp" | "all_comp" | "filter_comp" | "map_comp" => comprehension,
        "string_literal"
        | "number_literal"
        | "negative_number_literal"
        | "true_literal"
        | "false_literal"
        | "null_literal"
        | "value"
        | "array" => |node| literal(node).map(ExprKind::Literal),
        _ => primary,
    };
    let kind = read(node)?;
    Ok(Expr {
        span: node.span,
        kind,
    })
}

fn boxed(child: &Child<'_>, parent: &Node<'_>) -> Result<Box<Expr>> {
    expr(child, parent).map(Box::new)
}

fn logic(node: &Node<'_>) -> Result<ExprKind> {
    let mut operands = Vec::with_capacity(node.children.len());
    for operand in &node.children {
        operands.push(expr(operand, node)?);
    }
    Ok(if node.kind == "or_expr" {
        ExprKind::Or(operands)
    } else {
        ExprKind::And(operands)
    })
}

fn flow(node: &Node<'_>) -> Result<ExprKind> {
    let op = match node.kind {
        "before_op" | "before_within_op" => FlowOp::Before,
        "right_before_op" => FlowOp::RightBefore,
        "after_op" | "after_within_op" => FlowOp::After,
        "right_after_op" => FlowOp::RightAfter,
        _ => FlowOp::Until,
    };
    let (left, within, right) = match node.children.as_slice() {
        [left, right] => (left, None, right),
        [left, within, right] => {
            let within = as_token(within, node)?;
            check_integer_token(within, None)?;
            (left, Some(number(within)), right)
        }
        _ => return Err(malformed(node)),
    };
    Ok(ExprKind::Flow {
        op,
        within,
        left: boxed(left, node)?,
        right: boxed(right, node)?,
    })
}

fn compare(node: &Node<'_>) -> Result<ExprKind> {
    let [left, right] = node.children.as_slice() else {
        return Err(malformed(node));
    };
    let spelling = node
        .punctuation
        .first()
        .map(|token| token.text)
        .ok_or_else(|| malformed(node))?;
    let op = compare_spelling(spelling).ok_or_else(|| malformed(node))?;
    Ok(ExprKind::Compare {
        op,
        left: boxed(left, node)?,
        right: boxed(right, node)?,
    })
}

/// The text, membership and naming tests.
fn test(node: &Node<'_>) -> Result<ExprKind> {
    Ok(match (node.kind, node.children.as_slice()) {
        ("contains_op", [text, needle]) => ExprKind::Contains {
            text: boxed(text, node)?,
            needle: boxed(needle, node)?,
        },
        ("contains_any_op", [text, needles]) => ExprKind::ContainsAny {
            text: boxed(text, node)?,
            needles: match needles {
                Child::Token(token) => Needles::String(name(token)),
                Child::Node(array) => Needles::Array(literal(array)?),
                Child::Missing => return Err(malformed(node)),
            },
        },
        ("regex_op", [text, pattern]) => ExprKind::Regex {
            text: boxed(text, node)?,
            pattern: boxed(pattern, node)?,
        },
        ("matches_op", [value, block]) => {
            let block = as_node(block, node)?;
            expect_kind(block, "pattern_block")?;
            let tests = block
                .children
                .iter()
                .map(|test| pattern_test(as_node(test, block)?))
                .collect::<Result<_>>()?;
            ExprKind::Matches {
                value: boxed(value, node)?,
                tests,
            }
        }
        ("in_op", [needle, haystack]) => ExprKind::In {
            needle: boxed(needle, node)?,
            haystack: boxed(haystack, node)?,
            capture: None,
        },
        ("in_op_with_capture", [needle, haystack, capture]) => ExprKind::In {
            needle: boxed(needle, node)?,
            haystack: boxed(haystack, node)?,
            capture: Some(name(as_token(capture, node)?)),
        },
        ("inside_op", [inner, outer]) => ExprKind::Inside {
            inner: boxed(inner, node)?,
            outer: boxed(outer, node)?,
        },
        ("assignment", [value, bound]) => ExprKind::Bind {
            value: boxed(value, node)?,
            name: name(as_token(bound, node)?),
        },
        _ => return Err(malformed(node)),
    })
}

fn comprehension(node: &Node<'_>) -> Result<ExprKind> {
    Ok(match (node.kind, node.children.as_slice()) {
        ("any_comp" | "all_comp", [binder, collection, test]) => ExprKind::Quantified {
            quantifier: if node.kind == "any_comp" {
                Every::Any
            } else {
                Every::All
            },
            binder: name(as_token(binder, node)?),
            collection: boxed(collection, node)?,
            test: boxed(test, node)?,
        },
        ("filter_comp", [item, binder, collection, test]) => ExprKind::Filter {
            item: name(as_token(item, node)?),
            binder: name(as_token(binder, node)?),
            collection: boxed(collection, node)?,
            test: boxed(test, node)?,
        },
        ("map_comp", [value, binder, collection, filter @ ..]) => ExprKind::Map {
            value: boxed(value, node)?,
            binder: name(as_token(binder, node)?),
            collection: boxed(collection, node)?,
            filter: match filter {
                [] => None,
                [filter] => Some(boxed(filter, node)?),
                _ => return Err(malformed(node)),
            },
        },
        _ => return Err(malformed(node)),
    })
}

/// A parenthesized expression, a name, a call or a string operation.
fn primary(node: &Node<'_>) -> Result<ExprKind> {
    Ok(match (node.kind, node.children.as_slice()) {
        ("primary", [inner]) => ExprKind::Group(boxed(inner, node)?),
        ("string_var_ref", [token]) => ExprKind::StringVar(name(as_token(token, node)?)),
        ("identifier", [token]) => ExprKind::Name(name(as_token(token, node)?)),
        ("function_call", [callee, arguments]) => ExprKind::Call {
            name: name(as_token(callee, node)?),
            arguments: self::arguments(arguments, node)?,
        },
        ("string_position" | "string_count", [string, wildcard @ ..]) => {
            let name = name(as_token(string, node)?);
            let wildcard = match wildcard {
                [] => false,
                [star] => {
                    as_token(star, node)?;
                    true
                }
                _ => return Err(malformed(node)),
            };
            if node.kind == "string_position" {
                ExprKind::StringPosition { name, wildcard }
            } else {
                ExprKind::StringCount { name, wildcard }
            }
        }
        ("string_set_expr", [quantifier, list]) => {
            let quantifier = as_node(quantifier, node)?;
            let quantifier = match (quantifier.kind, quantifier.children.as_slice()) {
                ("quantifier", [count]) => {
                    let count = as_token(count, quantifier)?;
                    check_integer_token(count, decimal_digit_limit(count.text.len()))?;
                    Quantifier::Count(number(count))
                }
                ("quantifier_any", []) => Quantifier::Any,
                ("quantifier_all", []) => Quantifier::All,
                _ => return Err(malformed(quantifier)),
            };
            let list = as_node(list, node)?;
            expect_kind(list, "string_list")?;
            let members = list
                .children
                .iter()
                .map(|member| set_member(as_node(member, list)?))
                .collect::<Result<_>>()?;
            ExprKind::StringSet {
                quantifier,
                members,
            }
        }
        _ => return Err(malformed(node)),
    })
}

/// Decimal integer syntax, with a digit limit only for string-set counts.
fn check_integer_token(count: &Token<'_>, digit_limit: Option<String>) -> Result<()> {
    let reason = if !count.text.bytes().all(|byte| byte.is_ascii_digit()) {
        // CPython takes the first 200 characters of repr() for this error.
        let prefix = count.text.get(..200).unwrap_or(count.text);
        let literal = py_repr_str(prefix);
        format!("invalid literal for int() with base 10: {literal:.200}")
    } else if let Some(message) = digit_limit {
        message
    } else {
        return Ok(());
    };
    Err(ParseError {
        kind: ErrorKind::Transform(reason),
        position: count.span.start,
        expected: Vec::new(),
    })
}

/// An atom: its primary with each postfix step, left to right.
fn atom(node: &Node<'_>) -> Result<ExprKind> {
    let (primary, postfixes) = node.children.split_first().ok_or_else(|| malformed(node))?;
    if postfixes.is_empty() {
        return Err(malformed(node));
    }
    let mut steps = Vec::with_capacity(postfixes.len());
    for postfix in postfixes {
        steps.push(self::postfix(as_node(postfix, node)?)?);
    }
    Ok(ExprKind::Postfix {
        base: boxed(primary, node)?,
        steps,
    })
}

fn postfix(postfix: &Node<'_>) -> Result<Postfix> {
    let kind = match (postfix.kind, postfix.children.as_slice()) {
        ("method_postfix", [method, arguments]) => PostfixKind::Method {
            name: name(as_token(method, postfix)?),
            arguments: self::arguments(arguments, postfix)?,
        },
        ("attr_postfix", [field]) => PostfixKind::Field(name(as_token(field, postfix)?)),
        ("wildcard_postfix", [_]) => PostfixKind::Expand,
        ("index_postfix", [index]) => PostfixKind::Index(expr(index, postfix)?),
        ("signed_index_postfix", [index]) => {
            PostfixKind::IntegerIndex(integer(as_token(index, postfix)?))
        }
        ("slice_all_postfix", []) => PostfixKind::Slice {
            from: None,
            to: None,
        },
        ("slice_from_postfix", [from]) => PostfixKind::Slice {
            from: Some(integer(as_token(from, postfix)?)),
            to: None,
        },
        ("slice_to_postfix", [to]) => PostfixKind::Slice {
            from: None,
            to: Some(integer(as_token(to, postfix)?)),
        },
        ("slice_range_postfix", [from, to]) => PostfixKind::Slice {
            from: Some(integer(as_token(from, postfix)?)),
            to: Some(integer(as_token(to, postfix)?)),
        },
        _ => return Err(malformed(postfix)),
    };
    Ok(Postfix {
        span: postfix.span,
        kind,
    })
}

fn arguments(child: &Child<'_>, parent: &Node<'_>) -> Result<Vec<Argument>> {
    let list = match child {
        Child::Missing => return Ok(Vec::new()),
        Child::Node(list) if list.kind == "arguments" => list,
        _ => return Err(malformed(parent)),
    };
    let mut read = Vec::with_capacity(list.children.len());
    for argument in &list.children {
        read.push(match argument {
            Child::Node(named) if named.kind == "named_argument" => {
                let [key, value] = named.children.as_slice() else {
                    return Err(malformed(named));
                };
                Argument::Named {
                    name: name(as_token(key, named)?),
                    value: expr(value, named)?,
                }
            }
            _ => Argument::Positional(expr(argument, list)?),
        });
    }
    Ok(read)
}

fn pattern_test(node: &Node<'_>) -> Result<PatternTest> {
    expect_kind(node, "pattern_expr")?;
    let [subject, op, value] = node.children.as_slice() else {
        return Err(malformed(node));
    };
    let subject = match subject {
        Child::Token(field) => Subject::Field(name(field)),
        _ => Subject::Value(expr(subject, node)?),
    };
    let op = match as_token(op, node)?.text {
        "contains" => PatternOp::Contains,
        spelling => PatternOp::Compare(compare_spelling(spelling).ok_or_else(|| malformed(node))?),
    };
    Ok(PatternTest {
        span: node.span,
        subject,
        op,
        value: literal(as_node(value, node)?)?,
    })
}

fn set_member(node: &Node<'_>) -> Result<SetMember> {
    match (node.kind, node.children.as_slice()) {
        ("string_wildcard", [string, wildcard @ ..]) => Ok(SetMember::String {
            name: name(as_token(string, node)?),
            wildcard: !wildcard.is_empty(),
        }),
        ("group_name", [group]) => Ok(SetMember::Group(name(as_token(group, node)?))),
        _ => Err(malformed(node)),
    }
}

/// A literal; a nested array recurses once per level, through loops rather than iterator
/// adapters, which cost many frames each in a debug build.
fn literal(mut node: &Node<'_>) -> Result<Literal> {
    while let ("value", [array]) = (node.kind, node.children.as_slice()) {
        node = as_node(array, node)?;
    }
    let kind = match (node.kind, node.children.as_slice()) {
        ("string_literal", [token]) => {
            LiteralKind::String(decoded_text_token(as_token(token, node)?)?.raw)
        }
        ("number_literal", [token]) => LiteralKind::Number {
            raw: as_token(token, node)?.text.to_owned(),
            negative: false,
        },
        ("negative_number_literal", [token]) => LiteralKind::Number {
            raw: as_token(token, node)?.text.to_owned(),
            negative: true,
        },
        ("true_literal", []) => LiteralKind::True,
        ("false_literal", []) => LiteralKind::False,
        ("null_literal", []) => LiteralKind::Null,
        ("array", [Child::Missing]) => LiteralKind::Array(Vec::new()),
        ("array", values) => {
            let mut items = Vec::with_capacity(values.len());
            for value in values {
                items.push(literal(as_node(value, node)?)?);
            }
            LiteralKind::Array(items)
        }
        _ => return Err(malformed(node)),
    };
    Ok(Literal {
        span: node.span,
        kind,
    })
}

fn compare_spelling(spelling: &str) -> Option<CompareOp> {
    Some(match spelling {
        "==" => CompareOp::Eq(Equality::Canonical),
        "=" => CompareOp::Eq(Equality::Deprecated),
        "!=" => CompareOp::Ne,
        ">" => CompareOp::Gt,
        "<" => CompareOp::Lt,
        ">=" => CompareOp::Ge,
        "<=" => CompareOp::Le,
        _ => return None,
    })
}

fn name(token: &Token<'_>) -> Name {
    Name {
        text: token.text.to_owned(),
        span: token.span,
    }
}

/// Text that Python's transformer decodes. Keep the spelling for later checking.
fn decoded_text_token(token: &Token<'_>) -> Result<Text> {
    check_string_spelling(token)?;
    Ok(text(token))
}

/// Python's transformer rejects a physical NUL or an unescaped carriage return when
/// decoding a quoted token. Raw scalar regexes and neighbor patterns do not decode.
fn check_string_spelling(token: &Token<'_>) -> Result<()> {
    for (at, character) in token.text.match_indices(['\0', '\r']) {
        let backslashes = token.text.as_bytes()[..at]
            .iter()
            .rev()
            .take_while(|&&byte| byte == b'\\')
            .count();
        if character == "\0" || backslashes.is_multiple_of(2) {
            return Err(ParseError {
                kind: ErrorKind::Transform(format!(
                    "Invalid escaped string literal: {}",
                    token.text
                )),
                position: token.span.start,
                expected: Vec::new(),
            });
        }
    }
    Ok(())
}

fn text(token: &Token<'_>) -> Text {
    Text {
        raw: token.text.to_owned(),
        span: token.span,
    }
}

fn number(token: &Token<'_>) -> Number {
    Number {
        raw: token.text.to_owned(),
        span: token.span,
    }
}

fn integer(token: &Token<'_>) -> Integer {
    Integer {
        raw: token.text.to_owned(),
        span: token.span,
    }
}

fn only<'a, 's>(node: &'a Node<'s>) -> Result<&'a Child<'s>> {
    match node.children.as_slice() {
        [child] => Ok(child),
        _ => Err(malformed(node)),
    }
}

fn as_node<'a, 's>(child: &'a Child<'s>, parent: &Node<'_>) -> Result<&'a Node<'s>> {
    match child {
        Child::Node(node) => Ok(node),
        _ => Err(malformed(parent)),
    }
}

fn as_token<'a, 's>(child: &'a Child<'s>, parent: &Node<'_>) -> Result<&'a Token<'s>> {
    match child {
        Child::Token(token) => Ok(token),
        _ => Err(malformed(parent)),
    }
}

fn expect_kind(node: &Node<'_>, kind: &str) -> Result<()> {
    if node.kind == kind {
        Ok(())
    } else {
        Err(malformed(node))
    }
}

fn malformed(node: &Node<'_>) -> ParseError {
    ParseError {
        kind: ErrorKind::Internal(node.kind),
        position: node.span.start,
        expected: Vec::new(),
    }
}
