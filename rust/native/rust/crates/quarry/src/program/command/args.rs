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

//! The command line accepts long
//! options by any unique prefix and with `=value`, short options with an attached value,
//! `--` before operands, usage errors with status 2 and `-h` with status 0.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::PathBuf;

use crate::foundation::process::PerProcess;
use crate::foundation::quoting::py_repr_str;

/// How an argument takes values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A flag, set or not.
    Flag,
    /// An option with one value.
    Value,
    /// An option with an optional value, this one when it is written alone.
    Optional(&'static str),
    /// Operands, any number.
    Operands,
}

/// One argument of a command.
#[derive(Clone, Debug)]
pub struct Arg {
    dest: &'static str,
    short: Option<&'static str>,
    long: Option<&'static str>,
    kind: Kind,
    required: bool,
    choices: &'static [&'static str],
    metavar: &'static str,
    help: &'static str,
}

const fn arg(
    dest: &'static str,
    short: Option<&'static str>,
    long: Option<&'static str>,
    kind: Kind,
    help: &'static str,
) -> Arg {
    Arg {
        dest,
        short,
        long,
        kind,
        required: false,
        choices: &[],
        metavar: "",
        help,
    }
}

const HELP: Arg = arg(
    "help",
    Some("-h"),
    Some("--help"),
    Kind::Flag,
    "show this help message and exit",
);

impl Arg {
    fn required(mut self) -> Arg {
        self.required = true;
        self
    }

    fn choices(mut self, choices: &'static [&'static str]) -> Arg {
        self.choices = choices;
        self
    }

    fn metavar(mut self, metavar: &'static str) -> Arg {
        self.metavar = metavar;
        self
    }

    /// The argument as an error names it: `-c/--config`, or the operand's name.
    fn display(&self) -> String {
        match (self.short, self.long) {
            (Some(short), Some(long)) => format!("{short}/{long}"),
            (Some(name), None) | (None, Some(name)) => name.to_owned(),
            (None, None) => self.dest.to_owned(),
        }
    }

    fn value_name(&self) -> String {
        if !self.choices.is_empty() {
            return format!("{{{}}}", self.choices.join(","));
        }
        if !self.metavar.is_empty() {
            return self.metavar.to_owned();
        }
        self.dest.to_uppercase()
    }

    /// The argument in a usage line.
    fn usage(&self) -> String {
        let name = self.short.or(self.long).unwrap_or(self.dest);
        let text = match self.kind {
            Kind::Flag => name.to_owned(),
            Kind::Value => format!("{name} {}", self.value_name()),
            Kind::Optional(_) => format!("{name} [{}]", self.value_name()),
            Kind::Operands => return format!("[{} ...]", self.dest),
        };
        if self.required {
            text
        } else {
            format!("[{text}]")
        }
    }

    /// The argument's spellings in a help listing.
    fn invocation(&self) -> String {
        if self.kind == Kind::Operands {
            return self.dest.to_owned();
        }
        let names: Vec<&str> = self.short.iter().chain(self.long.iter()).copied().collect();
        match self.kind {
            Kind::Flag => names.join(", "),
            Kind::Value => names
                .iter()
                .map(|name| format!("{name} {}", self.value_name()))
                .collect::<Vec<_>>()
                .join(", "),
            Kind::Optional(_) => names
                .iter()
                .map(|name| format!("{name} [{}]", self.value_name()))
                .collect::<Vec<_>>()
                .join(", "),
            Kind::Operands => unreachable!("handled above"),
        }
    }
}

/// A subcommand.
#[derive(Clone, Debug)]
pub struct Command {
    name: &'static str,
    help: &'static str,
    args: Vec<Arg>,
}

impl Command {
    fn optionals(&self) -> impl Iterator<Item = &Arg> {
        std::iter::once(&HELP).chain(self.args.iter().filter(|arg| arg.kind != Kind::Operands))
    }

    /// Every spelling of the command's options, as argparse's `_option_string_actions` keys.
    fn option_strings(&self) -> Vec<&'static str> {
        self.optionals()
            .flat_map(|arg| arg.short.into_iter().chain(arg.long))
            .collect()
    }
}

/// The commands, in the order help lists them.
#[must_use]
#[expect(clippy::too_many_lines, reason = "one argument after another")]
pub fn commands() -> Vec<Command> {
    use Kind::{Flag, Operands, Optional, Value};
    let config = arg(
        "config",
        Some("-c"),
        Some("--config"),
        Value,
        "Path to YAML configuration file (controls rules, models, timeouts, and limits)",
    );
    let recursive = arg(
        "recursive",
        None,
        Some("--recursive"),
        Flag,
        "Read rule files in subdirectories",
    );
    vec![
        Command {
            name: "scan",
            help: "Scan conversations with rules",
            args: vec![
                config.clone().required(),
                arg(
                    "target",
                    Some("-t"),
                    Some("--target"),
                    Value,
                    "Target JSON file or directory to scan",
                )
                .required(),
                arg(
                    "recursive",
                    None,
                    Some("--recursive"),
                    Flag,
                    "Recursively scan directories",
                ),
                arg(
                    "output_format",
                    Some("-o"),
                    Some("--output-format"),
                    Value,
                    "Output format (default: human)",
                )
                .choices(&["human", "json", "csv"]),
                arg(
                    "output",
                    None,
                    Some("--output"),
                    Value,
                    "Write json or csv results to the specified file instead of stdout",
                ),
                arg("verbose", Some("-v"), Some("--verbose"), Flag, "Verbose output"),
                arg(
                    "show_timing",
                    None,
                    Some("--show-timing"),
                    Flag,
                    "Show per-rule execution timing",
                ),
                arg(
                    "validate_only",
                    None,
                    Some("--validate-only"),
                    Flag,
                    "Deprecated: run `check` instead",
                ),
                arg(
                    "explain",
                    None,
                    Some("--explain"),
                    Optional("full"),
                    "Explain every rule's atoms (full, the default), or only each match's minimal support (support)",
                )
                .choices(&["full", "support"]),
                arg(
                    "no_limits",
                    None,
                    Some("--no-limits"),
                    Flag,
                    "Disable safety limits (for testing)",
                ),
                arg(
                    "batch",
                    None,
                    Some("--batch"),
                    Flag,
                    "Process JSON files as arrays of conversations (one conversation per array element)",
                ),
            ],
        },
        Command {
            name: "check",
            help: "Check rules for performance and quality warnings without scanning",
            args: vec![config.clone().required(), recursive.clone()],
        },
        Command {
            name: "compile",
            help: "Load and compile the configured rules",
            args: vec![
                config.clone().required(),
                recursive.clone(),
                arg(
                    "output",
                    Some("-o"),
                    Some("--output"),
                    Value,
                    "Write the compiled policy archive to this file",
                ),
            ],
        },
        Command {
            name: "hash",
            help: "Print each rule's SHA-256 hashes",
            args: vec![
                arg("paths", None, None, Operands, "Rule files or directories"),
                arg(
                    "config",
                    Some("-c"),
                    Some("--config"),
                    Value,
                    "YAML configuration whose rules to compile and hash",
                ),
                recursive,
            ],
        },
        Command {
            name: "spec",
            help: "Print the language catalog (spec.json)",
            args: vec![
                arg(
                    "output",
                    Some("-o"),
                    Some("--output"),
                    Value,
                    "Write the catalog to this file",
                )
                .metavar("PATH"),
                arg(
                    "check",
                    None,
                    Some("--check"),
                    Flag,
                    "Exit 1 when the file given with --output differs from the catalog",
                ),
            ],
        },
    ]
}

/// A parsed command line.
#[derive(Debug)]
pub struct Parsed {
    /// The command's name.
    pub command: &'static str,
    values: BTreeMap<&'static str, Vec<String>>,
    flags: BTreeSet<&'static str>,
}

impl Parsed {
    /// Whether flag `dest` is set.
    pub fn flag(&self, dest: &str) -> bool {
        self.flags.contains(dest)
    }

    /// The last value of option `dest`.
    pub fn value(&self, dest: &str) -> Option<&str> {
        self.values
            .get(dest)
            .and_then(|values| values.last())
            .map(String::as_str)
    }

    /// The value of option `dest` as a path.
    pub fn path(&self, dest: &str) -> Option<PathBuf> {
        self.value(dest).map(PathBuf::from)
    }

    /// The operands of `dest`, as paths.
    pub fn paths(&self, dest: &str) -> Vec<PathBuf> {
        self.values.get(dest).map_or_else(Vec::new, |values| {
            values.iter().map(PathBuf::from).collect()
        })
    }
}

/// A command line that ends before a command runs: help, or a usage error.
#[derive(Debug)]
pub struct Exit {
    /// The status.
    pub status: u8,
    /// What goes to standard output.
    pub out: String,
    /// The usage printed for a rejected invocation.
    pub usage: String,
    /// The usage error, without its output prefix.
    pub err: String,
}

/// Detect the requested JSON mode even if some other argument prevents parsing.
pub(crate) fn requests_json(commands: &[Command], args: &[String]) -> bool {
    let Some((name, args)) = args.split_first() else {
        return false;
    };
    let Some(scan) = commands
        .iter()
        .find(|command| command.name == name && name == "scan")
    else {
        return false;
    };
    args.iter()
        .take_while(|arg| arg.as_str() != "--")
        .enumerate()
        .filter(|(_, arg)| arg.starts_with('-'))
        .filter_map(|(index, arg)| {
            option_actions(scan, arg, &mut Vec::new())
                .ok()?
                .into_iter()
                .find_map(|(option, value)| {
                    (option.dest == "output_format")
                        .then(|| value.or_else(|| args.get(index + 1).map(String::as_str)))
                })
        })
        .last()
        .flatten()
        == Some("json")
}

fn top_usage(program: &str, commands: &[Command]) -> String {
    let names: Vec<&str> = commands.iter().map(|command| command.name).collect();
    format!("usage: {program} [-h] {{{}}} ...\n", names.join(","))
}

/// The top-level help, which the command line prints with no command (status 1) or `-h`.
#[must_use]
pub fn help(program: &str, commands: &[Command], banner: &str) -> String {
    let mut text = top_usage(program, commands);
    let _ = writeln!(text, "{banner}");
    let names: Vec<&str> = commands.iter().map(|command| command.name).collect();
    text.push_str("positional arguments:\n");
    let _ = writeln!(text, "  {{{}}}", names.join(","));
    text.push_str("                        Available commands\n");
    for command in commands {
        let _ = writeln!(text, "    {:<20}{}", command.name, command.help);
    }
    text.push_str("\noptions:\n  -h, --help            show this help message and exit\n");
    let _ = write!(
        text,
        "\nExamples:\n  # Scan conversations with rules\n  {program} scan -c config.yaml -t conversations/\n\n  # Scan batch files (arrays of conversations)\n  {program} scan -c config.yaml -t dataset/ --batch\n\n  # Check rules without scanning\n  {program} check -c config.yaml\n"
    );
    text
}

// argparse uses shutil.get_terminal_size() and leaves two columns clear.
fn usage_width() -> usize {
    std::env::var("COLUMNS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|columns| *columns != 0)
        .or_else(terminal_columns)
        .unwrap_or(80)
        .saturating_sub(2)
}

#[cfg(unix)]
fn terminal_columns() -> Option<usize> {
    let columns = usize::from(
        rustix::termios::tcgetwinsize(std::io::stdout())
            .ok()?
            .ws_col,
    );
    (columns != 0).then_some(columns)
}

#[cfg(not(unix))]
fn terminal_columns() -> Option<usize> {
    None
}

fn usage(program: &str, command: &Command) -> String {
    let width = usage_width();
    let mut text = format!("usage: {program} {}", command.name);
    let column = text.chars().count();
    let mut parts: Vec<_> = command.optionals().map(Arg::usage).collect();
    let operand_at = parts.len();
    parts.extend(
        command
            .args
            .iter()
            .filter(|arg| arg.kind == Kind::Operands)
            .map(Arg::usage),
    );
    let parts_width: usize = parts.iter().map(|part| part.chars().count() + 1).sum();
    if column + parts_width <= width {
        usage_lines(&mut text, &parts, column, 0, width);
    } else if column <= width - width.div_ceil(4) {
        let indent = column + 1;
        usage_lines(&mut text, &parts[..operand_at], column, indent, width);
        usage_lines(&mut text, &parts[operand_at..], 0, indent, width);
    } else {
        let indent = "usage: ".len();
        text.push('\n');
        if indent + parts_width - 1 <= width {
            usage_lines(&mut text, &parts, 0, indent, width);
        } else {
            usage_lines(&mut text, &parts[..operand_at], 0, indent, width);
            usage_lines(&mut text, &parts[operand_at..], 0, indent, width);
        }
    }
    text
}

fn usage_lines(
    text: &mut String,
    parts: &[String],
    mut column: usize,
    indent: usize,
    width: usize,
) {
    for part in parts {
        let part_width = part.chars().count();
        if column == 0 || column + 1 + part_width > width {
            if column != 0 {
                text.push('\n');
            }
            let _ = write!(text, "{:indent$}", "");
            column = indent;
        } else {
            text.push(' ');
            column += 1;
        }
        text.push_str(part);
        column += part_width;
    }
    if !parts.is_empty() {
        text.push('\n');
    }
}

fn command_help(program: &str, command: &Command) -> String {
    let mut text = usage(program, command);
    let _ = writeln!(text, "\n{}", command.help);
    let operands: Vec<&Arg> = command
        .args
        .iter()
        .filter(|arg| arg.kind == Kind::Operands)
        .collect();
    if !operands.is_empty() {
        text.push_str("\npositional arguments:\n");
        for arg in operands {
            let _ = writeln!(text, "  {:<22}{}", arg.invocation(), arg.help);
        }
    }
    text.push_str("\noptions:\n");
    for arg in command.optionals() {
        let invocation = arg.invocation();
        if invocation.len() > 20 {
            let _ = writeln!(text, "  {invocation}\n                        {}", arg.help);
        } else {
            let _ = writeln!(text, "  {invocation:<22}{}", arg.help);
        }
    }
    text
}

fn error(usage: &str, message: &str) -> Exit {
    Exit {
        status: 2,
        out: String::new(),
        usage: usage.to_owned(),
        err: message.to_owned(),
    }
}

/// Whether argparse reads `token` as an option rather than a value, given the parser's
/// option spellings `options` (`_parse_optional`): it starts with `-`, and it is an option's
/// spelling; or, longer than `-`, it is one before `=`, or names one by a prefix (or a short
/// option with its value attached); or else it is neither a negative number, which no option
/// of these parsers looks like, nor holds a space.
fn is_option(token: &str, options: &[&str]) -> bool {
    if !token.starts_with('-') {
        return false;
    }
    if options.contains(&token) {
        return true;
    }
    if token.len() == 1 {
        return false;
    }
    let prefix = token.split_once('=').map_or(token, |(prefix, _)| prefix);
    if options.contains(&prefix) {
        return true;
    }
    // `_get_option_tuples`: a `--` spelling is read by its prefix before `=`; a single-dash
    // one also by its first two characters, a short option with its value attached.
    let short = token
        .char_indices()
        .nth(2)
        .map_or(token, |(end, _)| &token[..end]);
    let named = options
        .iter()
        .any(|option| option.starts_with(prefix) || (!token.starts_with("--") && *option == short));
    if named {
        return true;
    }
    !negative_number(token) && !token.contains(' ')
}

/// Whether `token` looks like a negative number to argparse (`_negative_number_matcher`,
/// `^-\d+$|^-\d*\.\d+$`, where `\d` is any Unicode decimal digit and `$` also matches before
/// a final newline).
fn negative_number(token: &str) -> bool {
    static MATCHER: PerProcess<regex::Regex> = PerProcess::new();
    MATCHER
        .get(|| regex::Regex::new(r"\A-(?:\d+|\d*\.\d+)\n?\z").expect("the pattern compiles"))
        .is_match(token)
}

/// Parses `args`, the command line after the program name: none when no command is given.
///
/// # Errors
///
/// The [`Exit`] of `-h`, or of a usage error.
pub fn parse(
    program: &str,
    version: &str,
    commands: &[Command],
    args: &[String],
) -> Result<Option<Parsed>, Exit> {
    let usage_top = top_usage(program, commands);
    let Some(first) = args.first() else {
        return Ok(None);
    };
    if first == "-h" || first == "--help" {
        return Err(Exit {
            status: 0,
            out: help(program, commands, ""),
            usage: String::new(),
            err: String::new(),
        });
    }
    if first == "--version" {
        return Err(Exit {
            status: 0,
            out: format!("{program} {version}\n"),
            usage: String::new(),
            err: String::new(),
        });
    }
    if is_option(first, &["-h", "--help", "--version"]) {
        return Err(error(
            &usage_top,
            &format!("unrecognized arguments: {}", args.join(" ")),
        ));
    }
    let Some(command) = commands.iter().find(|command| command.name == first) else {
        let names: Vec<String> = commands
            .iter()
            .map(|command| format!("'{}'", command.name))
            .collect();
        return Err(error(
            &usage_top,
            &format!(
                "argument command: invalid choice: '{first}' (choose from {})",
                names.join(", ")
            ),
        ));
    };
    parse_command(program, &usage_top, command, &args[1..]).map(Some)
}

/// Resolves a token into actions before any of them run. In a short cluster a trailing
/// value option can fail even when an earlier flag would print help.
fn option_actions<'a>(
    command: &'a Command,
    token: &'a str,
    unrecognized: &mut Vec<String>,
) -> Result<Vec<(&'a Arg, Option<&'a str>)>, String> {
    let mut actions = Vec::new();
    if token.starts_with("--") {
        let (name, attached) = token
            .split_once('=')
            .map_or((token, None), |(name, value)| (name, Some(value)));
        let exact = command.optionals().find(|arg| arg.long == Some(name));
        let arg = if exact.is_some() {
            exact
        } else {
            let mut matching = command
                .optionals()
                .filter(|arg| arg.long.is_some_and(|long| long.starts_with(name)));
            let first = matching.next();
            if let (Some(first), Some(second)) = (first, matching.next()) {
                let names: Vec<_> = [first, second]
                    .into_iter()
                    .chain(matching)
                    .filter_map(|arg| arg.long)
                    .collect();
                return Err(format!(
                    "ambiguous option: {token} could match {}",
                    names.join(", ")
                ));
            }
            first
        };
        if let Some(arg) = arg {
            if let (Kind::Flag, Some(value)) = (arg.kind, attached) {
                return Err(ignored_value(arg, value));
            }
            actions.push((arg, attached));
        } else {
            unrecognized.push(token.to_owned());
        }
        return Ok(actions);
    }

    let mut cluster = &token[1..];
    while let Some(letter) = cluster.chars().next() {
        let (short, tail) = cluster.split_at(letter.len_utf8());
        let Some(arg) = command
            .optionals()
            .find(|arg| arg.short.and_then(|name| name.strip_prefix('-')) == Some(short))
        else {
            unrecognized.push(format!("-{cluster}"));
            break;
        };
        let explicit = tail.strip_prefix('=');
        match (arg.kind, explicit) {
            (Kind::Flag, Some(value)) => return Err(ignored_value(arg, value)),
            (Kind::Flag, None) if tail.starts_with('-') => return Err(ignored_value(arg, tail)),
            (Kind::Flag, None) => {
                actions.push((arg, None));
                cluster = tail;
            }
            _ => {
                let attached = explicit.or_else(|| (!tail.is_empty()).then_some(tail));
                actions.push((arg, attached));
                break;
            }
        }
    }
    Ok(actions)
}

fn ignored_value(arg: &Arg, value: &str) -> String {
    format!(
        "argument {}: ignored explicit argument {}",
        arg.display(),
        py_repr_str(value)
    )
}

/// Supplies a trailing option's value when it has none attached to its spelling: the next
/// token when argparse reads it as a value, never `--`.
fn following_value<'a>(
    arg: &Arg,
    options: &[&str],
    args: &'a [String],
    at: &mut usize,
) -> Result<Option<&'a str>, String> {
    if arg.kind == Kind::Flag {
        return Ok(None);
    }
    let next = args
        .get(*at)
        .map(String::as_str)
        .filter(|next| *next != "--" && !is_option(next, options));
    if let (Kind::Optional(constant), None) = (arg.kind, next) {
        return Ok(Some(constant));
    }
    let next = next.ok_or_else(|| format!("argument {}: expected one argument", arg.display()))?;
    *at += 1;
    Ok(Some(next))
}

fn parse_command(
    program: &str,
    usage_top: &str,
    command: &Command,
    args: &[String],
) -> Result<Parsed, Exit> {
    let usage = usage(program, command);
    let options = command.option_strings();
    let fail = |message: String| error(&usage, &message);
    let mut parsed = Parsed {
        command: command.name,
        values: BTreeMap::new(),
        flags: BTreeSet::new(),
    };
    let operands = command.args.iter().find(|arg| arg.kind == Kind::Operands);
    let mut unrecognized = Vec::new();
    let mut only_operands = false;
    let mut at = 0;
    while at < args.len() {
        let token = &args[at];
        at += 1;
        if token == "--" && !only_operands {
            only_operands = true;
            // A command without operands leaves `--` and every token after it unconsumed.
            if operands.is_none() {
                unrecognized.push(token.clone());
            }
            continue;
        }
        if only_operands || !is_option(token, &options) {
            match operands {
                Some(arg) => parsed
                    .values
                    .entry(arg.dest)
                    .or_default()
                    .push(token.clone()),
                None => unrecognized.push(token.clone()),
            }
            continue;
        }
        let mut actions = option_actions(command, token, &mut unrecognized).map_err(fail)?;
        if let Some((arg, value @ None)) = actions.last_mut() {
            *value = following_value(arg, &options, args, &mut at).map_err(fail)?;
        }
        for (arg, value) in actions {
            if arg.dest == HELP.dest {
                return Err(Exit {
                    status: 0,
                    out: command_help(program, command),
                    usage: String::new(),
                    err: String::new(),
                });
            }
            if let Some(value) = value {
                if !arg.choices.is_empty() && !arg.choices.contains(&value) {
                    let choices: Vec<_> = arg
                        .choices
                        .iter()
                        .map(|choice| py_repr_str(choice))
                        .collect();
                    return Err(fail(format!(
                        "argument {}: invalid choice: {} (choose from {})",
                        arg.display(),
                        py_repr_str(value),
                        choices.join(", ")
                    )));
                }
                parsed
                    .values
                    .entry(arg.dest)
                    .or_default()
                    .push(value.to_owned());
            } else {
                parsed.flags.insert(arg.dest);
            }
        }
    }
    let missing: Vec<String> = command
        .args
        .iter()
        .filter(|arg| arg.required && !parsed.values.contains_key(arg.dest))
        .map(Arg::display)
        .collect();
    if !missing.is_empty() {
        return Err(fail(format!(
            "the following arguments are required: {}",
            missing.join(", ")
        )));
    }
    if !unrecognized.is_empty() {
        // The top-level parser reports what the command left.
        return Err(error(
            usage_top,
            &format!("unrecognized arguments: {}", unrecognized.join(" ")),
        ));
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|arg| (*arg).to_owned()).collect()
    }

    #[test]
    fn options_read_as_argparse_reads_them() {
        let commands = commands();
        let parsed = parse(
            "quarry",
            "2.0.0a1",
            &commands,
            &strings(&[
                "scan",
                "-cconf.yaml",
                "--targ=t.json",
                "--output",
                "f",
                "-o",
                "json",
                "--explain",
            ]),
        )
        .expect("parses")
        .expect("a command");
        assert_eq!(parsed.value("config"), Some("conf.yaml"));
        assert_eq!(parsed.value("target"), Some("t.json"));
        assert_eq!(parsed.value("output_format"), Some("json"));
        assert_eq!(parsed.value("explain"), Some("full"));
        let ambiguous = parse(
            "quarry",
            "2.0.0a1",
            &commands,
            &strings(&["scan", "-c", "c", "-t", "t", "--ou", "x"]),
        )
        .expect_err("--ou is ambiguous");
        assert_eq!(ambiguous.status, 2);
        assert!(
            ambiguous
                .err
                .contains("ambiguous option: --ou could match --output-format, --output")
        );
        let missing = parse(
            "quarry",
            "2.0.0a1",
            &commands,
            &strings(&["scan", "-c", "c"]),
        )
        .expect_err("-t is required");
        assert!(
            missing
                .err
                .ends_with("the following arguments are required: -t/--target")
        );
        let choice = parse(
            "quarry",
            "2.0.0a1",
            &commands,
            &strings(&["scan", "-c", "c", "-t", "t", "-o", "xml"]),
        )
        .expect_err("xml is no format");
        assert!(
            choice
                .err
                .contains("invalid choice: 'xml' (choose from 'human', 'json', 'csv')")
        );
        assert!(
            parse("quarry", "2.0.0a1", &commands, &[])
                .expect("no command")
                .is_none()
        );
        let hash = parse(
            "quarry",
            "2.0.0a1",
            &commands,
            &strings(&["hash", "a.rule", "--", "-b.rule"]),
        )
        .expect("parses")
        .expect("a command");
        assert_eq!(
            hash.paths("paths"),
            vec![PathBuf::from("a.rule"), PathBuf::from("-b.rule")]
        );
    }
}
