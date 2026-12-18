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

//! The language catalog: every function,
//! argument, surface, field, type, deprecated spelling with its canonical spelling, rejected
//! spelling and precedence row of the language.
//!
//! The catalog's source is `language.json` beside this file, which this crate owns; the
//! checker reads it through [`catalog`], and [`spec_json`] generates the public
//! specification, adding each callable's signature.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::foundation::process::PerProcess;

const SOURCE: &str = include_str!("language.json");

/// The catalog, read once per process generation from its source (S-H-35).
///
/// # Panics
///
/// When `language.json` is not a valid catalog, a defect of this crate that the catalog
/// tests catch.
pub fn catalog() -> &'static Catalog {
    static CATALOG: PerProcess<Catalog> = PerProcess::new();
    CATALOG.get(|| {
        let catalog: Catalog = serde_json::from_str(SOURCE).expect("language.json is a catalog");
        catalog.validate();
        catalog
    })
}

/// The published `spec.json`: the catalog with each callable's signature, keys sorted,
/// indented by two spaces, ending with a newline.
///
/// # Panics
///
/// Never: the catalog serializes to JSON.
#[must_use]
pub fn spec_json() -> String {
    let mut value = serde_json::to_value(catalog()).expect("the catalog serializes");
    if let Some(items) = value.get_mut("items").and_then(Value::as_array_mut) {
        for (item, typed) in items.iter_mut().zip(&catalog().items) {
            if let Some(signature) = typed.signature() {
                item["signature"] = Value::String(signature);
            }
        }
    }
    let mut text = serde_json::to_string_pretty(&value).expect("JSON serializes");
    text.push('\n');
    text
}

/// The whole catalog.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Catalog {
    /// The compiler identity recorded in compiled policies.
    pub compiler_version: String,
    /// Each overload's deprecated spelling with its canonical spelling (S-F-34).
    pub deprecated_spellings: Vec<DeprecatedSpelling>,
    /// The tested examples.
    pub examples: Vec<Value>,
    /// The format of this document.
    pub format_version: String,
    /// Every language item, sorted by id.
    pub items: Vec<Item>,
    /// The language version.
    pub language_version: String,
    /// The precedence rows, loosest first.
    pub operator_precedence: Vec<PrecedenceRow>,
    /// Spellings no released version accepts, with what to write instead.
    pub rejected_spellings: Vec<RejectedSpelling>,
    /// Names a variable cannot take.
    pub reserved_variable_names: Vec<String>,
    /// The implicit conversions between public types.
    pub type_conversions: Vec<TypeConversion>,
}

/// One deprecated spelling of an overload and its canonical spelling (S-F-34).
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DeprecatedSpelling {
    /// Its id, which a warning names.
    pub id: String,
    /// The meaning both spellings have.
    pub meaning: String,
    /// The deprecated spelling.
    pub written: String,
    /// The canonical spelling.
    pub canonical: String,
    /// The contract rule that owns the row.
    pub rule: String,
    /// Identifier for the change that introduced the compatibility entry.
    pub change: String,
}

/// One precedence row.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PrecedenceRow {
    /// `left`, `right` or `none`.
    pub associativity: String,
    /// What the row means.
    pub description: String,
    /// The operator family.
    pub family: String,
    /// The operators of the row.
    pub operators: Vec<String>,
    /// Its rank, 1 the loosest.
    pub precedence: u32,
}

/// A spelling that fails to load, and the stage that rejects it.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RejectedSpelling {
    /// `parse`, `link`, `validate` or `compile`.
    pub rejected_by: String,
    /// The function the spelling calls, when it calls one.
    pub rejected_call: Option<String>,
    /// The token the spelling writes, when it is a token.
    pub rejected_token: Option<String>,
    /// What to write instead.
    pub replacement: Option<String>,
    /// The replacement's token.
    pub replacement_token: Option<String>,
    /// The rejected text.
    pub source_form: String,
}

/// An implicit conversion.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TypeConversion {
    /// What it means.
    pub description: String,
    /// The converted type.
    pub from: String,
    /// The type it fits.
    pub to: String,
}

/// One language item, by kind.
#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Item {
    /// A token of the grammar.
    Token(Token),
    /// A syntactic construct.
    Construct(Construct),
    /// A form the compiler binds itself, such as `len` or a model operation.
    CompilerForm(Callable),
    /// A function of the conversation.
    Function(Callable),
    /// A surface.
    Surface(Surface),
}

impl Item {
    /// The item's id, such as `function:user_said`.
    #[must_use]
    pub fn id(&self) -> &str {
        match self {
            Self::Token(token) => &token.id,
            Self::Construct(construct) => &construct.id,
            Self::CompilerForm(callable) | Self::Function(callable) => &callable.id,
            Self::Surface(surface) => &surface.id,
        }
    }

    fn signature(&self) -> Option<String> {
        match self {
            Self::CompilerForm(callable) | Self::Function(callable) => Some(callable.signature()),
            _ => None,
        }
    }
}

/// A token.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Token {
    /// Its class.
    pub category: String,
    /// Whether the spelling is deprecated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deprecated: Option<bool>,
    /// The item's id.
    pub id: String,
    /// The canonical spelling of a deprecated token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replacement: Option<String>,
    /// Whether a variable may not take its spelling.
    pub reserved_for_variables: bool,
    /// The token as written.
    pub spelling: String,
    /// One line.
    pub summary: String,
}

/// A construct.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Construct {
    /// Whether the construct is deprecated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deprecated: Option<bool>,
    /// What it means.
    pub description: String,
    /// The grammar rule that handles it.
    pub handler: String,
    /// The item's id.
    pub id: String,
    /// Its name.
    pub name: String,
    /// The canonical spelling of a deprecated construct.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replacement: Option<String>,
    /// One line.
    pub summary: String,
    /// Its grammar production.
    pub syntax: String,
}

/// A function or a compiler form.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Callable {
    /// For a function: the field its accessor filters on, null for other functions; absent
    /// for a compiler form.
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub accessor_filter: Option<Value>,
    /// For a function: the surface whose items its accessor selects, null for other
    /// functions; absent for a compiler form.
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub accessor_surface: Option<Value>,
    /// Where Python's compiler placed it.
    pub allowed_uses: Vec<String>,
    /// Whether the item is deprecated.
    pub deprecated: bool,
    /// What it does.
    pub description: String,
    /// The item's id.
    pub id: String,
    /// The number of receivers before the dot: 1 for a method, 0 for a function.
    pub implicit_receiver_count: u32,
    /// For a function: whether a Messages value other than the conversation, such as a split
    /// chunk, may call it as its method (`m.name(...)`); absent for a compiler form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages_method: Option<bool>,
    /// Its name; a method is `receiver.name`.
    pub name: String,
    /// Its parameters, in order.
    pub parameters: Vec<Parameter>,
    /// The canonical spelling of a deprecated item.
    pub replacement: Option<String>,
    /// The resource it needs: `model`, `score`, `completion` or `token`.
    pub resource_group: Option<String>,
    /// The type it returns.
    pub return_type: String,
    /// One line.
    pub summary: String,
    /// The construct that spells it, when not a call.
    pub syntax: Option<String>,
}

impl Callable {
    /// The method's name without its receiver, or the function's name.
    #[must_use]
    pub fn short_name(&self) -> &str {
        self.name.rsplit('.').next().unwrap_or(&self.name)
    }

    /// The receiver a method is written on, such as `model` for `model.score`.
    #[must_use]
    pub fn receiver(&self) -> Option<&str> {
        (self.implicit_receiver_count > 0)
            .then(|| self.name.split_once('.').map(|(receiver, _)| receiver))
            .flatten()
    }

    /// The signature as the catalog publishes it: optional parameters written by name follow
    /// a `*`.
    #[must_use]
    pub fn signature(&self) -> String {
        let mut rendered: Vec<String> = Vec::new();
        for parameter in &self.parameters {
            let mut value = String::new();
            if parameter.variadic {
                value.push('*');
            }
            let _ = write!(
                value,
                "{}: {}",
                parameter.name,
                parameter.accepted_types.join(" | ")
            );
            if !parameter.required && !parameter.variadic {
                if !rendered.iter().any(|part| part == "*") && !parameter.by_position() {
                    rendered.push("*".to_owned());
                }
                let _ = write!(value, " = {}", python_json(&parameter.default));
            }
            rendered.push(value);
        }
        format!(
            "{}({}) -> {}",
            self.name,
            rendered.join(", "),
            self.return_type
        )
    }

    /// The parameter named `name`.
    #[must_use]
    pub fn parameter(&self, name: &str) -> Option<&Parameter> {
        self.parameters
            .iter()
            .find(|parameter| parameter.name == name)
    }
}

/// A key that is present, whether its value is null or a string.
fn present<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(deserializer).map(Some)
}

/// A value as Python's `json.dumps` writes it with its default separators.
fn python_json(value: &Value) -> String {
    match value {
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(python_json).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(entries) => format!(
            "{{{}}}",
            entries
                .iter()
                .map(|(key, value)| format!(
                    "{}: {}",
                    Value::String(key.clone()),
                    python_json(value)
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    }
}

/// One parameter of a callable.
#[derive(Debug, Deserialize, Serialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the published parameter record has these independent flags"
)]
#[serde(deny_unknown_fields)]
pub struct Parameter {
    /// The types it accepts, as catalog type names.
    pub accepted_types: Vec<String>,
    /// The literal values it accepts; empty when any value of its type fits.
    pub allowed_values: Vec<Value>,
    /// Its default.
    pub default: Value,
    /// Whether it takes a field of the conversation only.
    pub field_only: bool,
    /// Whether it must be written as a literal ("written directly", S-F-32).
    pub literal_only: bool,
    /// The largest value it accepts.
    pub maximum: Option<Value>,
    /// The smallest value it accepts.
    pub minimum: Option<Value>,
    /// Its name.
    pub name: String,
    /// Whether an optional parameter is written by position rather than by name.
    pub positional: bool,
    /// Whether an optional parameter accepts either a positional or a named argument.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub positional_or_named: bool,
    /// Whether it must be given.
    pub required: bool,
    /// Whether it takes any number of values.
    pub variadic: bool,
}

impl Parameter {
    /// Whether a call writes this parameter by position: a required one, a variadic one, and
    /// an optional one that accepts positional arguments.
    #[must_use]
    pub fn by_position(&self) -> bool {
        self.required || self.variadic || self.positional || self.positional_or_named
    }
}

/// A surface.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Surface {
    /// Where Python's compiler placed it.
    pub allowed_uses: Vec<String>,
    /// What it holds.
    pub description: String,
    /// `event` for a surface of the event stream, `static` for one of the request.
    pub domain: String,
    /// Each field of its items.
    pub field_details: Vec<Field>,
    /// The field names of its items.
    pub fields: Vec<String>,
    /// The item's id.
    pub id: String,
    /// Whether it is a model input.
    pub model_input: bool,
    /// Its name.
    pub name: String,
    /// Its public type.
    pub public_type: String,
    /// One line.
    pub summary: String,
}

impl Surface {
    /// The field named `name` of this surface's items.
    #[must_use]
    pub fn field(&self, name: &str) -> Option<&Field> {
        self.field_details.iter().find(|field| field.name == name)
    }
}

/// A field of a surface's items.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Field {
    /// Whether the field is a deprecated spelling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deprecated: Option<bool>,
    /// What it holds.
    pub description: String,
    /// Its name.
    pub name: String,
    /// The canonical field of a deprecated one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replacement: Option<String>,
    /// Its type, as a catalog type name.
    #[serde(rename = "type")]
    pub ty: String,
}

impl Catalog {
    /// Every function and compiler form called by name, such as `user_said` or `len`.
    pub fn functions(&self) -> impl Iterator<Item = &Callable> {
        self.callables()
            .filter(|callable| callable.implicit_receiver_count == 0)
    }

    /// The function or compiler form `name`, called without a receiver.
    #[must_use]
    pub fn function(&self, name: &str) -> Option<&Callable> {
        self.functions().find(|callable| callable.name == name)
    }

    /// The method `name` written on `receiver` (`model`, `messages`, `string` or `text`).
    #[must_use]
    pub fn method(&self, receiver: &str, name: &str) -> Option<&Callable> {
        self.callables()
            .find(|callable| callable.receiver() == Some(receiver) && callable.short_name() == name)
    }

    /// The function or compiler form whose id is `id`, such as `function:extract`.
    #[must_use]
    pub fn callable(&self, id: &str) -> Option<&Callable> {
        self.callables().find(|callable| callable.id == id)
    }

    /// The surface `name`.
    #[must_use]
    pub fn surface(&self, name: &str) -> Option<&Surface> {
        self.items.iter().find_map(|item| match item {
            Item::Surface(surface) if surface.name == name => Some(surface),
            _ => None,
        })
    }

    /// Every surface.
    pub fn surfaces(&self) -> impl Iterator<Item = &Surface> {
        self.items.iter().filter_map(|item| match item {
            Item::Surface(surface) => Some(surface),
            _ => None,
        })
    }

    /// The rejected spelling that calls `name`, when the catalog lists one.
    #[must_use]
    pub fn rejected_call(&self, name: &str) -> Option<&RejectedSpelling> {
        self.rejected_spellings
            .iter()
            .find(|row| row.rejected_call.as_deref() == Some(name))
    }

    /// Every rejected spelling that calls `name`, in catalog order.
    pub fn rejected_calls<'s>(
        &'s self,
        name: &'s str,
    ) -> impl Iterator<Item = &'s RejectedSpelling> {
        self.rejected_spellings
            .iter()
            .filter(move |row| row.rejected_call.as_deref() == Some(name))
    }

    /// The names a call may be suggested as: every callable's and every surface's.
    pub fn callable_and_surface_names(&self) -> impl Iterator<Item = &str> {
        self.callables()
            .map(|callable| callable.name.as_str())
            .chain(self.surfaces().map(|surface| surface.name.as_str()))
    }

    /// Every rejected spelling the parser stops at the token `spelling`, in catalog order.
    pub fn rejected_tokens<'s>(
        &'s self,
        spelling: &'s str,
    ) -> impl Iterator<Item = &'s RejectedSpelling> {
        self.rejected_spellings
            .iter()
            .filter(move |row| row.rejected_token.as_deref() == Some(spelling))
    }

    /// The spelling of every token of the grammar, such as `not`, `and` or `condition:`.
    pub fn token_spellings(&self) -> impl Iterator<Item = &str> {
        self.items.iter().filter_map(|item| match item {
            Item::Token(token) => Some(token.spelling.as_str()),
            _ => None,
        })
    }

    /// Whether `spelling` is a token of the grammar, such as `not` or `and`.
    #[must_use]
    pub fn is_token(&self, spelling: &str) -> bool {
        self.items
            .iter()
            .any(|item| matches!(item, Item::Token(token) if token.spelling == spelling))
    }

    /// Whether the catalog has the deprecated spelling `id`.
    #[must_use]
    pub fn has_deprecated_spelling(&self, id: &str) -> bool {
        self.deprecated_spellings.iter().any(|row| row.id == id)
    }

    fn callables(&self) -> impl Iterator<Item = &Callable> {
        self.items.iter().filter_map(|item| match item {
            Item::CompilerForm(callable) | Item::Function(callable) => Some(callable),
            _ => None,
        })
    }

    /// Checks what the type checker relies on: ids are unique and sorted, every type name
    /// parses, and every callable's parameters bind by position before by name.
    fn validate(&self) {
        let mut ids: BTreeMap<&str, usize> = BTreeMap::new();
        for item in &self.items {
            *ids.entry(item.id()).or_default() += 1;
        }
        assert!(ids.values().all(|count| *count == 1), "catalog ids repeat");
        assert!(
            self.items
                .windows(2)
                .all(|pair| pair[0].id() < pair[1].id()),
            "catalog items are sorted by id"
        );
        for callable in self.callables() {
            assert!(
                parse_type(&callable.return_type).is_some(),
                "{}: return type {}",
                callable.id,
                callable.return_type
            );
            for parameter in &callable.parameters {
                for name in &parameter.accepted_types {
                    assert!(parse_type(name).is_some(), "{}: type {name}", callable.id);
                }
            }
        }
        for surface in self.surfaces() {
            for field in &surface.field_details {
                assert!(
                    parse_type(&field.ty).is_some(),
                    "{}: {}",
                    surface.id,
                    field.ty
                );
            }
        }
    }
}

/// A catalog type name, parsed: one or more alternatives joined by `|`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeName {
    /// `boolean`.
    Boolean,
    /// `integer`.
    Integer,
    /// `number`: an integer or a float.
    Number,
    /// `string`.
    String,
    /// `null`.
    Null,
    /// `object`: a JSON value of the input.
    Object,
    /// `collection`, or `collection<item>`.
    Collection(Option<Box<TypeName>>),
    /// `model_input`: messages a model reads.
    ModelInput,
    /// `model_reference`: `model("alias")`.
    ModelReference,
    /// `text_reference`: `text_ref("name")`.
    TextReference,
    /// `string_variable`: a declared `$string`.
    StringVariable,
    /// A record of the conversation: `message`, `tool_call`, `tool_response`,
    /// `tool_definition`, `span`, `token_window` or `char_window`.
    Record(&'static str),
    /// `a | b`.
    Union(Vec<TypeName>),
}

const RECORDS: [&str; 7] = [
    "message",
    "tool_call",
    "tool_response",
    "tool_definition",
    "span",
    "token_window",
    "char_window",
];

/// Parses a catalog type name such as `collection<span>` or `string | null`.
#[must_use]
pub fn parse_type(name: &str) -> Option<TypeName> {
    let alternatives: Vec<&str> = name.split('|').map(str::trim).collect();
    if alternatives.len() > 1 {
        return alternatives
            .into_iter()
            .map(parse_type)
            .collect::<Option<Vec<_>>>()
            .map(TypeName::Union);
    }
    let name = alternatives[0];
    if let Some(inner) = name
        .strip_prefix("collection<")
        .and_then(|rest| rest.strip_suffix('>'))
    {
        return parse_type(inner).map(|inner| TypeName::Collection(Some(Box::new(inner))));
    }
    Some(match name {
        "boolean" => TypeName::Boolean,
        "integer" => TypeName::Integer,
        "number" => TypeName::Number,
        "string" => TypeName::String,
        "null" => TypeName::Null,
        "object" => TypeName::Object,
        "collection" => TypeName::Collection(None),
        "model_input" => TypeName::ModelInput,
        "model_reference" => TypeName::ModelReference,
        "text_reference" => TypeName::TextReference,
        "string_variable" => TypeName::StringVariable,
        record => TypeName::Record(RECORDS.into_iter().find(|known| *known == record)?),
    })
}

/// The sentence naming the fix for the rejected spellings `records` (Python's
/// `rejection_guidance`), with no closing period: each row is an example to follow, never the
/// text to substitute.
#[must_use]
pub fn rejection_guidance(records: &[&RejectedSpelling]) -> String {
    let examples: Vec<(&str, &str)> = records
        .iter()
        .filter_map(|record| {
            record
                .replacement
                .as_deref()
                .map(|replacement| (replacement, record.source_form.as_str()))
        })
        .collect();
    if let Some((declaration, condition)) = examples.iter().find_map(|(replacement, _)| {
        replacement
            .strip_prefix("strings: ")
            .and_then(|rest| rest.split_once(" condition: "))
    }) {
        let test = condition
            .rsplit_once(" where ")
            .map_or(condition, |(_, test)| test);
        return format!("Declare `{declaration}` under `strings:` and test `{test}`");
    }
    if !examples.is_empty() {
        let shown: Vec<String> = examples
            .iter()
            .map(|(replacement, form)| format!("`{replacement}` for `{form}`"))
            .collect();
        return format!(
            "Write {}; apply it to this rule's own operands",
            shown.join(", or ")
        );
    }
    let forms: Vec<String> = records
        .iter()
        .map(|record| format!("`{}`", record.source_form))
        .collect();
    format!(
        "Quarry does not support {}; the language reference lists the supported form",
        forms.join(" or ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_catalog_loads_and_names_its_callables() {
        let catalog = catalog();
        assert_eq!(
            catalog
                .function("user_said")
                .map(Callable::signature)
                .as_deref(),
            Some("user_said(text: string, *, case_sensitive: boolean = false) -> boolean")
        );
        assert_eq!(
            catalog.method("model", "score").map(|m| m.name.as_str()),
            Some("model.score")
        );
        assert!(
            catalog
                .surface("tool_calls")
                .and_then(|s| s.field("response"))
                .is_some()
        );
    }

    #[test]
    fn type_names_parse() {
        assert_eq!(
            parse_type("tool_response | null"),
            Some(TypeName::Union(vec![
                TypeName::Record("tool_response"),
                TypeName::Null
            ]))
        );
        assert_eq!(parse_type("collection<thing>"), None);
    }
}
