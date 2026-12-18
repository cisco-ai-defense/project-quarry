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

//! Templates (S-E-30, S-E-64 to S-E-66): chat templates and the built-in builders rendered by
//! `minijinja` with a compatibility layer that makes their output byte-equal to jinja2's in
//! Quarry's environment, the tool-call argument reader that follows Python's `json.loads`, and
//! a load-time check that every filter and test a template names exists.

pub mod builders;
pub mod completion;
pub mod pyfloat;
pub mod pyjinja;
pub mod pyjson;
pub mod pyrandom;
mod pyunicode;
pub mod segments;

use minijinja::machinery::{Instruction, ast, get_compiled_template};
use minijinja::value::{Value, ValueKind};
use minijinja::{Environment, ErrorKind};

/// The SHA-256 of the `google/gemma-4-26B-A4B-it` chat template that Python patches with
/// `break` (S-E-64, PM-113).
pub const GEMMA_4_TEMPLATE_SHA256: &str =
    "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4";

/// The name a chat template is registered under in its environment.
const CHAT: &str = "chat";

/// Why a template cannot be loaded: a configuration error (S-E-66).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemplateLoadError(pub String);

impl std::fmt::Display for TemplateLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TemplateLoadError {}

/// Why a render failed: the template refused the request (`raise_exception`, a type error),
/// or the request holds what a request count cannot read; both fail the count with
/// `invalid_input` and the text here (S-E-64, S-E-65).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderError(pub String);

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RenderError {}

/// A compiled chat template (S-E-39): rendered with the request's messages, its tools, a
/// generation prompt and the tokenizer configuration's special tokens.
pub struct ChatTemplate {
    environment: Environment<'static>,
    special_tokens: Vec<(String, Value)>,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplate").finish_non_exhaustive()
    }
}

impl ChatTemplate {
    /// Compile `source` as Quarry compiles a chat template: the SHA-gated Gemma 4 patch, the
    /// generation-tag rewrite, then the check that every filter and test it names exists.
    ///
    /// # Errors
    ///
    /// The template does not compile, or names an unknown filter or test.
    pub fn compile(
        source: &str,
        special_tokens: Vec<(String, String)>,
    ) -> Result<ChatTemplate, TemplateLoadError> {
        let mut environment = pyjinja::environment();
        environment
            .add_template_owned(CHAT, pyjinja::prepare(source))
            .map_err(|e| TemplateLoadError(format!("the chat template does not compile: {e:#}")))?;
        check_names(&environment, CHAT)?;
        Ok(ChatTemplate {
            environment,
            special_tokens: special_tokens
                .into_iter()
                .map(|(k, v)| (k, Value::from(v)))
                .collect(),
        })
    }

    /// The rendering of `messages` (each read by [`template_message`]) with `tools` and the
    /// generation prompt as chosen.
    ///
    /// # Errors
    ///
    /// The template refuses the request, or a message holds a lone-surrogate escape.
    pub fn render(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
    ) -> Result<String, RenderError> {
        let messages: Vec<Value> = messages
            .iter()
            .map(template_message)
            .collect::<Result<_, _>>()?;
        let tools = match tools {
            Some(tools) if !tools.is_empty() => Value::from(tools.to_vec()),
            _ => Value::from(()),
        };
        let mut context: Vec<(Value, Value)> = vec![
            (Value::from("messages"), Value::from(messages)),
            (Value::from("tools"), tools),
            (
                Value::from("add_generation_prompt"),
                Value::from(add_generation_prompt),
            ),
        ];
        for (name, token) in &self.special_tokens {
            context.push((Value::from(name.as_str()), token.clone()));
        }
        let template = self
            .environment
            .get_template(CHAT)
            .map_err(|e| RenderError(e.to_string()))?;
        template
            .render(Value::from_pairs(context))
            .map_err(|e| RenderError(e.to_string()))
    }
}

/// Every filter and test the template `name` names exists in `environment`, wherever it
/// appears, inside a conditional included (S-E-66). The names come from the compiled
/// instructions (minijinja's unstable `machinery` API, pinned with the crate).
///
/// # Errors
///
/// The first unknown filter or test.
pub fn check_names(environment: &Environment<'_>, name: &str) -> Result<(), TemplateLoadError> {
    let template = environment
        .get_template(name)
        .map_err(|e| TemplateLoadError(e.to_string()))?;
    let compiled = get_compiled_template(&template);
    let mut used: Vec<(bool, &str)> = Vec::new();
    for instructions in std::iter::once(&compiled.instructions).chain(compiled.blocks.values()) {
        let mut at = 0;
        while let Some(instruction) = instructions.get(at) {
            match instruction {
                Instruction::ApplyFilter(filter, ..) => used.push((true, filter)),
                Instruction::PerformTest(test, ..) => used.push((false, test)),
                _ => {}
            }
            at += 1;
        }
    }
    // A test can also be named by a string: `select("equalto")`, `selectattr("x", "even")`.
    let mut named = Vec::new();
    let source = template.source();
    if source.contains("select") || source.contains("reject") {
        let parsed = minijinja::machinery::parse(source, name, pyjinja::syntax())
            .map_err(|e| TemplateLoadError(format!("the template does not parse: {e:#}")))?;
        string_tests_in_stmt(&parsed, &mut named);
    }
    used.extend(named.iter().map(|test| (false, test.as_str())));
    used.sort_unstable();
    used.dedup();
    let mut state = environment.empty_state();
    let args = [Value::from(())];
    for (filter, used_name) in used {
        // Use the template VM's lookup without compiling a separate probe for each name.
        let result = if filter {
            state.apply_filter(used_name, &args).map(drop)
        } else {
            state.perform_test(used_name, &args).map(drop)
        };
        let unknown = result.is_err_and(|error| {
            matches!(
                error.kind(),
                ErrorKind::UnknownFilter | ErrorKind::UnknownTest
            )
        });
        if unknown {
            let kind = if filter { "filter" } else { "test" };
            return Err(TemplateLoadError(format!(
                "the template names the unknown {kind} '{used_name}'"
            )));
        }
    }
    Ok(())
}

/// The tests a template names by a string constant: the first argument of `select` and
/// `reject`, the second of `selectattr` and `rejectattr`.
fn string_tests_in_stmt<'s>(stmt: &ast::Stmt<'s>, out: &mut Vec<String>) {
    use ast::Stmt;
    let body = |stmts: &[Stmt<'s>], out: &mut Vec<String>| {
        for stmt in stmts {
            string_tests_in_stmt(stmt, out);
        }
    };
    match stmt {
        Stmt::Template(t) => body(&t.children, out),
        Stmt::EmitExpr(e) => string_tests_in_expr(&e.expr, out),
        Stmt::EmitRaw(_) | Stmt::Continue(_) | Stmt::Break(_) => {}
        Stmt::ForLoop(f) => {
            string_tests_in_expr(&f.target, out);
            string_tests_in_expr(&f.iter, out);
            if let Some(filter) = &f.filter_expr {
                string_tests_in_expr(filter, out);
            }
            body(&f.body, out);
            body(&f.else_body, out);
        }
        Stmt::IfCond(i) => {
            string_tests_in_expr(&i.expr, out);
            body(&i.true_body, out);
            body(&i.false_body, out);
        }
        Stmt::WithBlock(w) => {
            for (target, value) in &w.assignments {
                string_tests_in_expr(target, out);
                string_tests_in_expr(value, out);
            }
            body(&w.body, out);
        }
        Stmt::Set(set) => {
            string_tests_in_expr(&set.target, out);
            string_tests_in_expr(&set.expr, out);
        }
        Stmt::SetBlock(set) => {
            string_tests_in_expr(&set.target, out);
            if let Some(filter) = &set.filter {
                string_tests_in_expr(filter, out);
            }
            body(&set.body, out);
        }
        Stmt::AutoEscape(a) => {
            string_tests_in_expr(&a.enabled, out);
            body(&a.body, out);
        }
        Stmt::FilterBlock(f) => {
            string_tests_in_expr(&f.filter, out);
            body(&f.body, out);
        }
        Stmt::Block(b) => body(&b.body, out),
        Stmt::Import(i) => {
            string_tests_in_expr(&i.expr, out);
            string_tests_in_expr(&i.name, out);
        }
        Stmt::FromImport(i) => {
            string_tests_in_expr(&i.expr, out);
            for (name, alias) in &i.names {
                string_tests_in_expr(name, out);
                if let Some(alias) = alias {
                    string_tests_in_expr(alias, out);
                }
            }
        }
        Stmt::Extends(e) => string_tests_in_expr(&e.name, out),
        Stmt::Include(i) => string_tests_in_expr(&i.name, out),
        Stmt::Macro(m) => {
            for expr in m.args.iter().chain(&m.defaults) {
                string_tests_in_expr(expr, out);
            }
            body(&m.body, out);
        }
        Stmt::CallBlock(c) => {
            string_tests_in_args(&c.call.args, out);
            string_tests_in_expr(&c.call.expr, out);
            for expr in c.macro_decl.args.iter().chain(&c.macro_decl.defaults) {
                string_tests_in_expr(expr, out);
            }
            body(&c.macro_decl.body, out);
        }
        Stmt::Do(d) => {
            string_tests_in_expr(&d.call.expr, out);
            string_tests_in_args(&d.call.args, out);
        }
    }
}

fn string_tests_in_args(args: &[ast::CallArg<'_>], out: &mut Vec<String>) {
    for arg in args {
        match arg {
            ast::CallArg::Pos(e)
            | ast::CallArg::Kwarg(_, e)
            | ast::CallArg::PosSplat(e)
            | ast::CallArg::KwargSplat(e) => string_tests_in_expr(e, out),
        }
    }
}

fn string_tests_in_expr(expr: &ast::Expr<'_>, out: &mut Vec<String>) {
    use ast::Expr;
    match expr {
        Expr::Var(_) | Expr::Const(_) => {}
        Expr::Slice(s) => {
            string_tests_in_expr(&s.expr, out);
            for part in [&s.start, &s.stop, &s.step].into_iter().flatten() {
                string_tests_in_expr(part, out);
            }
        }
        Expr::UnaryOp(u) => string_tests_in_expr(&u.expr, out),
        Expr::BinOp(b) => {
            string_tests_in_expr(&b.left, out);
            string_tests_in_expr(&b.right, out);
        }
        Expr::Compare(c) => {
            string_tests_in_expr(&c.expr, out);
            for op in &c.ops {
                string_tests_in_expr(&op.expr, out);
            }
        }
        Expr::IfExpr(i) => {
            string_tests_in_expr(&i.test_expr, out);
            string_tests_in_expr(&i.true_expr, out);
            if let Some(other) = &i.false_expr {
                string_tests_in_expr(other, out);
            }
        }
        Expr::Filter(f) => {
            if let Some(value) = &f.expr {
                string_tests_in_expr(value, out);
            }
            let at = match f.name {
                "select" | "reject" => Some(0),
                "selectattr" | "rejectattr" => Some(1),
                _ => None,
            };
            let named = at.and_then(|at| {
                f.args
                    .iter()
                    .filter_map(|arg| match arg {
                        ast::CallArg::Pos(e) => Some(e),
                        _ => None,
                    })
                    .nth(at)
            });
            if let Some(Expr::Const(constant)) = named
                && let Some(test) = constant.value.as_str()
            {
                out.push(test.to_owned());
            }
            string_tests_in_args(&f.args, out);
        }
        Expr::Test(t) => {
            string_tests_in_expr(&t.expr, out);
            string_tests_in_args(&t.args, out);
        }
        Expr::GetAttr(g) => string_tests_in_expr(&g.expr, out),
        Expr::GetItem(g) => {
            string_tests_in_expr(&g.expr, out);
            string_tests_in_expr(&g.subscript_expr, out);
        }
        Expr::Call(c) => {
            string_tests_in_expr(&c.expr, out);
            string_tests_in_args(&c.args, out);
        }
        Expr::List(l) => {
            for item in &l.items {
                string_tests_in_expr(item, out);
            }
        }
        Expr::Tuple(t) => {
            for item in &t.items {
                string_tests_in_expr(item, out);
            }
        }
        Expr::Map(m) => {
            for item in m.keys.iter().chain(&m.values) {
                string_tests_in_expr(item, out);
            }
        }
    }
}

/// `_template_message`: a message as a chat template reads it, each tool call's `arguments`
/// parsed as Python's `json.loads` reads them when they are JSON, else left text (S-E-65).
///
/// # Errors
///
/// Arguments holding a lone-surrogate escape (C-9).
pub fn template_message(message: &Value) -> Result<Value, RenderError> {
    let calls = message
        .get_item(&Value::from("tool_calls"))
        .unwrap_or(Value::UNDEFINED);
    if calls.kind() != ValueKind::Seq || calls.len() == Some(0) {
        return Ok(message.clone());
    }
    let mut parsed = Vec::new();
    for call in calls.try_iter().map_err(|e| RenderError(e.to_string()))? {
        let function = call
            .get_item(&Value::from("function"))
            .unwrap_or(Value::UNDEFINED);
        let arguments = function
            .get_item(&Value::from("arguments"))
            .unwrap_or(Value::UNDEFINED);
        let read = match (function.kind(), arguments.as_str()) {
            (ValueKind::Map, Some(text)) => match pyjson::loads(text) {
                Ok(value) => Some(value),
                Err(error) if error == pyjson::LONE_SURROGATE => {
                    return Err(RenderError(
                        "tool call arguments hold a lone surrogate escape, which is not text"
                            .into(),
                    ));
                }
                Err(_) => None,
            },
            _ => None,
        };
        parsed.push(match read {
            Some(value) => {
                let function = replace_key(&function, "arguments", &value)?;
                replace_key(&call, "function", &function)?
            }
            None => call,
        });
    }
    replace_key(message, "tool_calls", &Value::from(parsed))
}

fn replace_key(map: &Value, key: &str, value: &Value) -> Result<Value, RenderError> {
    let mut pairs = Vec::new();
    for name in map.try_iter().map_err(|e| RenderError(e.to_string()))? {
        let item = if name.as_str() == Some(key) {
            value.clone()
        } else {
            map.get_item(&name)
                .map_err(|e| RenderError(e.to_string()))?
        };
        pairs.push((name, item));
    }
    Ok(Value::from_pairs(pairs))
}
