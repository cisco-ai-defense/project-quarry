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

//! The `quarry` command line: `compile`, `check`, `scan`, `hash` and
//! `spec`, written once as [`main`]. The `quarry` binary calls it with no extensions, and
//! `quarry._native` calls it for the `quarry` console script with the Python extension
//! registry attached.

#![forbid(unsafe_code)]

mod args;
mod format;
mod out;
mod pack;
mod record;
mod report;
mod scan;

use crate::foundation::failure_type::FailureType;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

use crate::config::{ModelConfig, RateLimit};
use crate::eval::evidence::Level;
use crate::services::effect::Transport;
use crate::template::pyjson::write_str;

use crate::foundation::os_error::python_os_error;

use self::args::Parsed;
use self::out::Out;

/// What a host adds to the engine's built-in providers: a transport for an application
/// alias or an override for an alias that would otherwise use the scan's host finder.
pub trait Extensions {
    /// The transport of `alias`, an application adapter's, or None when the host has none
    /// for it, so that the engine resolves the alias (`program::services`); `limits` gives an
    /// upstream model's `llm_rate_limits` settings (S-E-29). The default has none.
    ///
    /// # Errors
    ///
    /// The message of the configuration error the load fails with.
    fn transport(
        &self,
        _alias: &str,
        _model: &ModelConfig,
        _limits: &dyn Fn(&str) -> RateLimit,
    ) -> Result<Option<Transport>, String> {
        Ok(None)
    }

    /// The fix the command offers for an alias a rule calls whose adapter neither the build
    /// nor this host serves, appended to the load's error; the default offers none.
    fn unserved_remedy(&self) -> Option<&'static str> {
        None
    }

    /// Whether the user interrupted the run, which the command checks between files and
    /// between a batch file's conversations. Once true it stays true.
    fn interrupted(&self) -> bool {
        false
    }

    /// Runs one conversation through the loaded program.
    ///
    /// # Errors
    /// A native scan error such as cancellation or an unavailable runtime.
    fn scan(
        &self,
        program: &crate::program::Program,
        input: &crate::services::json::Json,
        options: &mut crate::engine::ScanOptions,
    ) -> Result<crate::engine::ScanReport, crate::engine::ScanError> {
        program.scan(input, options)
    }

    /// Emits deprecation warning `message` (S-F-43) and returns true, or returns false for
    /// the command to print it to standard error.
    ///
    /// # Errors
    ///
    /// Why the host's warning filters turned the warning into an error, which fails the load.
    fn deprecated(&self, _message: &str) -> Result<bool, String> {
        Ok(false)
    }
}

/// The pure-Rust binary's extensions: none, so an alias of an adapter that is neither built
/// in nor the host's fails the load with a configuration error (C-120), which
/// points to the `quarry` command, where Python adapters run.
pub struct NoExtensions;

impl Extensions for NoExtensions {
    fn unserved_remedy(&self) -> Option<&'static str> {
        Some(
            "the quarry binary runs only built-in adapters, so run an application adapter \
             through the quarry command",
        )
    }
}

/// Python's `quarry.cli.format_results`: the report of `results`, each a Python
/// `ScanResult`'s fields as JSON (`record::FileResult::from_json`), in `format` (`human`,
/// `json` or `csv`), as `quarry scan` writes it. `rules` are the loaded public rules the human
/// report names, and `total_rules` the count it prints.
///
/// # Errors
///
/// A result that is not such JSON, an unknown format, or a human usage total that overflows.
pub fn format_report(
    results: &str,
    format: &str,
    rules: &[crate::program::RuleInfo],
    total_rules: usize,
    show_timing: bool,
    explain: bool,
) -> Result<String, String> {
    let parsed =
        crate::services::json::Json::parse(results, false).map_err(|error| error.to_string())?;
    format_report_value(&parsed, format, rules, total_rules, show_timing, explain)
}

/// Formats the report's parsed values, keeping exact integers from the Python bridge.
///
/// # Errors
///
/// An invalid report, an unsupported format, or a count outside the JSON writer's range.
pub fn format_report_value(
    parsed: &crate::services::json::Json,
    format: &str,
    rules: &[crate::program::RuleInfo],
    total_rules: usize,
    show_timing: bool,
    explain: bool,
) -> Result<String, String> {
    if let Some(fault) = parsed.fault(127) {
        return Err(format!("invalid report JSON: {fault:?}"));
    }
    let crate::services::json::Json::Array(results) = parsed else {
        return Err("results must be a JSON array".to_owned());
    };
    let results = results
        .iter()
        .map(|value| record::FileResult::from_json(&out::Out::ordered_json(value)?))
        .collect::<Result<Vec<_>, _>>()?;
    match format {
        "json" => format::json(&results),
        "csv" => Ok(format::csv(&results, explain)),
        "human" => format::Human {
            rules,
            total_rules,
            show_timing,
            explain,
        }
        .render(&results, false)
        .map_err(|error| error.to_string()),
        other => Err(format!(
            "unknown output format {other:?}; use human, json or csv"
        )),
    }
}

/// Exit statuses (S-G-76, `scan`'s fail-closed statuses).
const EXIT_CLEAN: u8 = 0;
const EXIT_MATCH: u8 = 1;
const EXIT_INCOMPLETE: u8 = 2;

fn banner(version: &str) -> String {
    format!(
        "\n               v{version}\n╔────────────────────╗\n│░█▀█░█░█░█▀▀░█░█░█▀▄│\n│░█▀█░█░█░█░█░█░█░█▀▄│\n│░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀░▀│\n╚────────────────────╝\n   AI detection DSL\n"
    )
}

/// The streams a command writes to, and the first write that failed.
struct Io<'a> {
    out: &'a mut dyn Write,
    err: &'a mut dyn Write,
    failed: Option<std::io::Error>,
    json_errors: bool,
    notes: String,
}

impl Io<'_> {
    fn out(&mut self, text: &str) {
        let written = self
            .out
            .write_all(text.as_bytes())
            .and_then(|()| self.out.flush());
        if let Err(error) = written {
            self.failed.get_or_insert(error);
        }
    }

    fn error(&mut self, code: FailureType, message: &str) {
        let line = if self.json_errors {
            serde_json::json!({"code": code.as_str(), "message": message}).to_string()
        } else {
            format!("quarry: error[{code}]: {message}")
        };
        self.write_err(&format!("{line}\n"));
    }

    fn err(&mut self, text: &str) {
        if self.json_errors {
            self.notes.push_str(text);
        } else {
            self.write_err(text);
        }
    }

    fn write_err(&mut self, text: &str) {
        let written = self
            .err
            .write_all(text.as_bytes())
            .and_then(|()| self.err.flush());
        if let Err(error) = written {
            self.failed.get_or_insert(error);
        }
    }
}

/// Runs the command line `argv` (the program name first) and returns its exit status.
/// `version` is the package version that `requires_quarry` is checked against and the banner
/// prints. No panic leaves it: a defect that panics anywhere in the command ends it with
/// the registered `internal` diagnostic and exit 2.
pub fn main(
    argv: &[String],
    version: &str,
    extensions: &dyn Extensions,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> u8 {
    let mut io = Io {
        out,
        err,
        failed: None,
        json_errors: false,
        notes: String::new(),
    };
    let ran = catch_unwind(AssertUnwindSafe(|| run(argv, version, extensions, &mut io)));
    let status = ran.unwrap_or_else(|panic| {
        io.error(
            FailureType::Internal,
            &format!(
                "{} failed inside the engine: {}",
                program(argv),
                crate::foundation::panic::panic_text(&*panic)
            ),
        );
        EXIT_INCOMPLETE
    });
    if status != EXIT_INCOMPLETE && io.failed.is_none() && !io.notes.is_empty() {
        let notes = std::mem::take(&mut io.notes);
        io.write_err(&notes);
    }
    // A report that could not be written is no report (exit 2), whatever the scan found.
    match io.failed.take() {
        Some(error) => {
            io.error(
                FailureType::FileWrite,
                &format!("Failed to write output: {error}"),
            );
            EXIT_INCOMPLETE
        }
        None => status,
    }
}

/// The name the command was invoked by: `argv`'s first item's file name, else `quarry`.
fn program(argv: &[String]) -> String {
    argv.first()
        .and_then(|first| Path::new(first).file_name())
        .map_or_else(
            || "quarry".to_owned(),
            |name| name.to_string_lossy().into_owned(),
        )
}

fn run(argv: &[String], version: &str, extensions: &dyn Extensions, io: &mut Io<'_>) -> u8 {
    let program = program(argv);
    let commands = args::commands();
    let parsed = match args::parse(
        &program,
        version,
        &commands,
        argv.get(1..).unwrap_or_default(),
    ) {
        Ok(parsed) => parsed,
        Err(args::Exit {
            status,
            out,
            usage,
            err,
        }) => {
            io.out(&out);
            if !err.is_empty() {
                io.json_errors = args::requests_json(&commands, argv.get(1..).unwrap_or_default());
                if !io.json_errors {
                    io.err(&usage);
                }
                io.error(FailureType::InvalidInput, &err);
            }
            return status;
        }
    };
    let Some(parsed) = parsed else {
        io.out(&args::help(&program, &commands, &banner(version)));
        return EXIT_INCOMPLETE;
    };
    io.json_errors = parsed.value("output_format") == Some("json");
    match parsed.command {
        "scan" => scan_command(&parsed, &program, version, extensions, io),
        "check" => check_command(&parsed, false, version, extensions, io),
        "hash" => hash_command(&parsed, version, extensions, io),
        "compile" => compile_command(&parsed, version, extensions, io),
        "spec" => spec_command(&parsed, io),
        other => unreachable!("the parser returns only known commands, not {other}"),
    }
}

/// A loaded pack and its configuration.
struct Loaded {
    program: crate::program::Program,
    /// The configuration the pack loaded under, which an archive records (S-F-39).
    configuration: crate::config::Configuration,
}

/// The configured pack, loaded. The command line is its process's host, so the
/// configuration's `model_cache` bounds the result cache (S-H-10). Each deprecated rule
/// spelling is a warning (S-F-43).
fn load(
    config: &Path,
    recursive: bool,
    no_limits: bool,
    analyze: bool,
    version: &str,
    extensions: &dyn Extensions,
    io: &mut Io<'_>,
) -> Result<Loaded, Failure> {
    let mut configuration =
        pack::configuration(config).map_err(|message| Failure::config(&message))?;
    if no_limits {
        configuration.limits.enforce_limits = false;
    }
    let version = pack::version(version)
        .map_err(|message| Failure::scanner(FailureType::VersionDigits, &message))?;
    let sources = pack::pack_sources(&configuration, recursive)
        .map_err(|message| Failure::scanner(FailureType::FileRead, &message))?;
    let program = pack::load(&configuration, &sources, analyze, version, extensions)
        .map_err(|(code, message)| Failure::scanner(code, &message))?;
    let messages = program.warnings().iter().map(ToString::to_string);
    for message in messages {
        if !extensions
            .deprecated(&message)
            .map_err(|message| Failure::scanner(FailureType::Configuration, &message))?
        {
            io.err(&format!("DeprecationWarning: {message}\n"));
        }
    }
    Ok(Loaded {
        program,
        configuration,
    })
}

/// The internal error of a load that gave no public rule. A load from rule sources never
/// gives one: a source without a public rule fails to parse, a private rule needs a public
/// owner (S-G-20) and a value an importer (S-F-19). The check keeps a scan of no rule from
/// passing.
const NO_PUBLIC_RULES: &str = "The rules loaded no public rule";

/// Why a pack did not load.
struct Failure {
    code: FailureType,
    message: String,
}

impl Failure {
    fn config(message: &str) -> Self {
        Self {
            code: FailureType::Configuration,
            message: format!("Failed to load config: {message}"),
        }
    }

    fn scanner(code: FailureType, message: &str) -> Self {
        Self {
            code,
            message: format!("Failed to initialize scanner: {message}"),
        }
    }

    fn report(&self, io: &mut Io<'_>) -> u8 {
        io.error(self.code, &self.message);
        EXIT_INCOMPLETE
    }
}

fn check_command(
    parsed: &Parsed,
    no_limits: bool,
    version: &str,
    extensions: &dyn Extensions,
    io: &mut Io<'_>,
) -> u8 {
    let config = parsed.path("config").expect("check requires --config");
    let loaded = match load(
        &config,
        parsed.flag("recursive"),
        no_limits,
        true,
        version,
        extensions,
        io,
    ) {
        Ok(loaded) => loaded,
        Err(failure) => return failure.report(io),
    };
    if loaded.program.rules.is_empty() {
        io.error(FailureType::Configuration, NO_PUBLIC_RULES);
        return EXIT_INCOMPLETE;
    }
    let (text, status) = report::report(
        &loaded
            .program
            .check_rules()
            .expect("check retains authored syntax"),
    );
    io.out(&text);
    status
}

#[expect(
    clippy::too_many_lines,
    reason = "the scan stages each have their own error handling"
)]
fn scan_command(
    parsed: &Parsed,
    program: &str,
    version: &str,
    extensions: &dyn Extensions,
    io: &mut Io<'_>,
) -> u8 {
    if parsed.flag("validate_only") {
        // The deprecated spelling of `check`: the same report and status (S-G-76), named by
        // the command the user ran.
        io.err(&format!(
            "DeprecationWarning: `scan --validate-only` is deprecated; run `{program} check -c \
             CONFIG` instead\n"
        ));
        return check_command(parsed, parsed.flag("no_limits"), version, extensions, io);
    }
    let format = parsed.value("output_format").unwrap_or("human");
    let output = parsed.path("output");
    if output.is_some() && format == "human" {
        io.error(
            FailureType::InvalidInput,
            "--output is only supported with json or csv output formats",
        );
        return EXIT_INCOMPLETE;
    }
    let banner = format!("{}\n", banner(version));
    if format == "human" {
        io.out(&banner);
    } else {
        io.err(&banner);
    }
    let config = parsed.path("config").expect("scan requires --config");
    let recursive = parsed.flag("recursive");
    let loaded = match load(
        &config,
        recursive,
        parsed.flag("no_limits"),
        false,
        version,
        extensions,
        io,
    ) {
        Ok(loaded) => loaded,
        Err(failure) => return failure.report(io),
    };
    if loaded.program.rules.is_empty() {
        io.error(FailureType::Configuration, NO_PUBLIC_RULES);
        return EXIT_INCOMPLETE;
    }
    let program = loaded.program;
    let verbose = parsed.flag("verbose");
    if verbose {
        let names: Vec<String> = program
            .rules
            .iter()
            .map(|rule| python_str(&rule.name))
            .collect();
        io.err(&format!(
            "[STATUS] Loaded {} rules: [{}]\n",
            program.rules.len(),
            names.join(", ")
        ));
        if let Some(timeout) = program.limits.rule_timeout {
            io.err(&format!(
                "[CONFIG] Rule timeout: {}s\n",
                python_float(timeout.as_secs_f64())
            ));
        }
    }
    let explain = match parsed.value("explain") {
        None => None,
        Some("support") => Some(Level::Support),
        Some(_) => Some(Level::Full),
    };
    let mut diagnostics = Vec::new();
    let scanner = scan::Scanner {
        program: &program,
        batch: parsed.flag("batch"),
        explain,
        extensions,
    };
    let target = crate::foundation::files::python_path(
        parsed.value("target").expect("scan requires --target"),
    );
    let mut results = Vec::new();
    let mut scan_file = |file: &Path, io: &mut Io<'_>| {
        if verbose {
            io.err(&format!("[STATUS] Scanning file: {}\n", file.display()));
        }
        let result = scanner.file(file, verbose.then_some(&mut diagnostics));
        if verbose {
            for line in diagnostics.drain(..) {
                io.err(&line);
            }
            for name in &result.rule_matches {
                io.err(&format!("[MATCH] Rule matched: name=\"{name}\"\n"));
            }
        }
        result
    };
    let target_ok = (|| {
        if target.is_file() {
            results.push(scan_file(&target, io));
        } else if target.is_dir() {
            let mut files = match crate::foundation::files::walk(
                &target,
                ".json",
                recursive,
                crate::foundation::os_error::os_error,
            ) {
                Ok(files) => files,
                Err(message) => {
                    io.error(FailureType::FileRead, &message.to_string());
                    return false;
                }
            };
            files.sort_by_key(|path| path_key(path));
            if files.is_empty() {
                io.error(
                    FailureType::FileRead,
                    &format!("No JSON files found in {}", target.display()),
                );
                return false;
            }
            let human = format == "human";
            for file in files {
                let name = file
                    .file_name()
                    .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
                let line = format!("├─ {name}\n");
                if human {
                    io.out(&line);
                } else {
                    io.err(&line);
                }
                if extensions.interrupted() {
                    break;
                }
                results.push(scan_file(&file, io));
            }
        } else {
            io.error(
                FailureType::FileRead,
                &format!("Target not found: {}", target.display()),
            );
            return false;
        }
        true
    })();
    if let Err(error) = program.flush_result_cache() {
        if matches!(error, crate::services::shared::TierError::Application(_)) {
            io.error(FailureType::Internal, &error.to_string());
            return EXIT_INCOMPLETE;
        }
        crate::services::shared::report_flush(&error);
    }
    if !target_ok {
        return EXIT_INCOMPLETE;
    }
    if extensions.interrupted() {
        io.error(FailureType::Cancelled, "Scan interrupted");
        return EXIT_INCOMPLETE;
    }
    let report = match format {
        "json" => format::json(&results),
        "csv" => Ok(format::csv(&results, explain.is_some())),
        _ => format::Human {
            rules: &program.rules,
            total_rules: program.rules.len(),
            show_timing: parsed.flag("show_timing"),
            explain: explain.is_some(),
        }
        .render(&results, !parsed.flag("batch"))
        .map_err(|error| format!("Failed to format scan results: {error}")),
    };
    let text = match report {
        Ok(text) => text,
        Err(error) => {
            io.error(FailureType::Internal, &error);
            return EXIT_INCOMPLETE;
        }
    };
    match output {
        Some(path) => {
            if path.is_dir() {
                io.error(
                    FailureType::FileWrite,
                    &format!("Output path is a directory: {}", path.display()),
                );
                return EXIT_INCOMPLETE;
            }
            let written = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .map_or(Ok(()), std::fs::create_dir_all)
                .and_then(|()| std::fs::write(&path, &text));
            if let Err(error) = written {
                io.error(
                    FailureType::FileWrite,
                    &format!(
                        "Failed to write output file {}: {}",
                        path.display(),
                        python_os_error(&error)
                    ),
                );
                return EXIT_INCOMPLETE;
            }
            io.err(&format!("Results written to {}\n", path.display()));
        }
        None => io.out(&format!("{text}\n")),
    }
    if results.iter().any(|result| !result.is_complete()) {
        return EXIT_INCOMPLETE;
    }
    if results.iter().any(|result| !result.rule_matches.is_empty()) {
        EXIT_MATCH
    } else {
        EXIT_CLEAN
    }
}

/// A path's parts, which `PurePath` orders by.
fn path_key(path: &Path) -> Vec<String> {
    path.components()
        .map(|part| part.as_os_str().to_string_lossy().into_owned())
        .collect()
}

fn hash_command(
    parsed: &Parsed,
    version: &str,
    extensions: &dyn Extensions,
    io: &mut Io<'_>,
) -> u8 {
    let paths = parsed.paths("paths");
    let config = parsed.path("config");
    if config.is_none() == paths.is_empty() {
        io.error(FailureType::InvalidInput, "Give rule paths or --config");
        return EXIT_INCOMPLETE;
    }
    if let Some(config) = config {
        return config_hashes(&config, parsed.flag("recursive"), version, extensions, io);
    }
    let hashes = (|| {
        let version =
            pack::version(version).map_err(|message| (FailureType::VersionDigits, message))?;
        let files = pack::rule_files(&paths, parsed.flag("recursive"), 0)
            .map_err(|message| (FailureType::Configuration, message))?;
        let sources =
            pack::sources(&files, &[]).map_err(|message| (FailureType::FileRead, message))?;
        crate::load::rule_sha256(&sources, &version).map_err(|error| {
            (
                FailureType::public_code(error.error_type()),
                pack::message(&error),
            )
        })
    })();
    match hashes {
        Ok(hashes) => {
            let value = Out::Map(
                hashes
                    .into_iter()
                    .map(|(name, digest)| {
                        (
                            name,
                            Out::Map(vec![("rule_sha256".to_owned(), Out::Str(digest))]),
                        )
                    })
                    .collect(),
            );
            io.out(&format!("{}\n", value.pretty()));
            EXIT_CLEAN
        }
        Err((code, message)) => {
            io.error(code, &message);
            EXIT_INCOMPLETE
        }
    }
}

/// `hash --config`: each public rule of the configured pack, in load order, with its three
/// identities as `RuleIdentity.to_dict()` gives them (S-G-20, S-F-37).
fn config_hashes(
    config: &Path,
    recursive: bool,
    version: &str,
    extensions: &dyn Extensions,
    io: &mut Io<'_>,
) -> u8 {
    let loaded = match load(config, recursive, false, false, version, extensions, io) {
        Ok(loaded) => loaded,
        Err(failure) => return failure.report(io),
    };
    let program = &loaded.program;
    let value = Out::Map(
        program
            .rules
            .iter()
            .map(|rule| {
                let identity = program.identity(rule.index);
                let slots = program.rule_parameters(rule.index);
                let schema = parameter_schema_sha256(
                    slots
                        .iter()
                        .map(|slot| (slot.name.as_str(), slot.kind.as_str(), slot.binding)),
                );
                (
                    rule.name.clone(),
                    Out::Map(vec![
                        ("rule_sha256".to_owned(), Out::Str(identity.rule_sha256)),
                        ("parameter_schema_sha256".to_owned(), Out::Str(schema)),
                        (
                            "compiled_sha256".to_owned(),
                            Out::Str(identity.compiled_sha256),
                        ),
                    ]),
                )
            })
            .collect(),
    );
    io.out(&format!("{}\n", value.pretty()));
    EXIT_CLEAN
}

/// The SHA-256 of the JSON encoding of a parameter schema. The slots are a list of
/// `{"name", "type", "binding"}` objects, keys in that order, compact and ASCII-escaped.
fn parameter_schema_sha256<'a>(slots: impl Iterator<Item = (&'a str, &'a str, &'a str)>) -> String {
    let mut text = String::from("[");
    for (at, (name, kind, binding)) in slots.enumerate() {
        if at > 0 {
            text.push(',');
        }
        text.push_str("{\"name\":");
        write_str(name, true, &mut text);
        text.push_str(",\"type\":");
        write_str(kind, true, &mut text);
        text.push_str(",\"binding\":");
        write_str(binding, true, &mut text);
        text.push('}');
    }
    text.push(']');
    crate::foundation::digests::sha256_hex(text.as_bytes())
}

fn compile_command(
    parsed: &Parsed,
    version: &str,
    extensions: &dyn Extensions,
    io: &mut Io<'_>,
) -> u8 {
    let config = parsed.path("config").expect("compile requires --config");
    let loaded = match load(
        &config,
        parsed.flag("recursive"),
        false,
        false,
        version,
        extensions,
        io,
    ) {
        Ok(loaded) => loaded,
        Err(failure) => return failure.report(io),
    };
    let program = &loaded.program;
    if program.rules.is_empty() {
        io.error(FailureType::Configuration, NO_PUBLIC_RULES);
        return EXIT_INCOMPLETE;
    }
    if let Some(output) = parsed.path("output") {
        return write_archives(program, &loaded.configuration, &output, io);
    }
    for rule in &program.rules {
        io.out(&format!("compiled {} ({})\n", rule.name, rule.source));
    }
    io.out(&format!("Compiled {} rules\n", program.rules.len()));
    EXIT_CLEAN
}

/// `compile --output DIR`: each public rule's compiled policy archive (S-F-36), written to
/// `DIR/<name>.json`, the rule name with each character other than an ASCII letter, digit,
/// `.`, `_` or `-` written as `_`. The directory is made when missing. A rule with
/// policy-bound parameters needs their values, which the command line has no way to give,
/// so it fails the command, as two names that write one file do (file names that differ only
/// in ASCII case count as one, as a case-insensitive file system stores them); nothing is
/// written then.
fn write_archives(
    program: &crate::program::Program,
    configuration: &crate::config::Configuration,
    output: &Path,
    io: &mut Io<'_>,
) -> u8 {
    let mut archives: Vec<(&str, PathBuf, String)> = Vec::with_capacity(program.rules.len());
    let mut files: Vec<String> = Vec::with_capacity(program.rules.len());
    for rule in &program.rules {
        let file: String = rule
            .name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let path = output.join(format!("{file}.json"));
        let folded = file.to_ascii_lowercase();
        if let Some(at) = files.iter().position(|taken| *taken == folded) {
            io.error(
                FailureType::Configuration,
                &format!(
                    "Rules '{}' and '{}' would both be written to {}",
                    archives[at].0,
                    rule.name,
                    path.display()
                ),
            );
            return EXIT_INCOMPLETE;
        }
        files.push(folded);
        match program.archive(configuration, rule.index, &serde_json::Map::new()) {
            Ok(written) => archives.push((rule.name.as_str(), path, written.text)),
            Err(message) => {
                io.error(
                    FailureType::Configuration,
                    &format!("Rule '{}' cannot be archived: {message}", rule.name),
                );
                return EXIT_INCOMPLETE;
            }
        }
    }
    if let Err(error) = std::fs::create_dir_all(output) {
        io.error(
            FailureType::FileWrite,
            &format!("{}: {}", output.display(), python_os_error(&error)),
        );
        return EXIT_INCOMPLETE;
    }
    for (name, path, text) in &archives {
        if let Err(error) = std::fs::write(path, text) {
            io.error(
                FailureType::FileWrite,
                &format!("{}: {}", path.display(), python_os_error(&error)),
            );
            return EXIT_INCOMPLETE;
        }
        io.out(&format!("compiled {name} -> {}\n", path.display()));
    }
    io.out(&format!("Compiled {} rules\n", archives.len()));
    EXIT_CLEAN
}

fn spec_command(parsed: &Parsed, io: &mut Io<'_>) -> u8 {
    let spec = language_spec();
    let Some(path) = parsed.path("output") else {
        if parsed.flag("check") {
            io.error(FailureType::InvalidInput, "--check requires -o PATH");
            return EXIT_INCOMPLETE;
        }
        io.out(&spec);
        return EXIT_CLEAN;
    };
    if parsed.flag("check") {
        return match std::fs::read_to_string(&path) {
            Ok(written) if written == spec => EXIT_CLEAN,
            Ok(_) => {
                io.err(&format!(
                    "{} is out of date with the catalog; run `quarry spec -o {}`\n",
                    path.display(),
                    path.display()
                ));
                1
            }
            Err(error) => {
                io.error(
                    FailureType::FileRead,
                    &format!("{}: {}", path.display(), python_os_error(&error)),
                );
                EXIT_INCOMPLETE
            }
        };
    }
    match std::fs::write(&path, spec) {
        Ok(()) => EXIT_CLEAN,
        Err(error) => {
            io.error(
                FailureType::FileWrite,
                &format!("{}: {}", path.display(), python_os_error(&error)),
            );
            EXIT_INCOMPLETE
        }
    }
}

/// `text` as Python's `repr` of a `str` writes it.
fn python_str(text: &str) -> String {
    crate::foundation::quoting::python_repr(text)
}

/// `value` as Python's `str` of a `float` writes it: `60.0`, `0.5`.
fn python_float(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e16 {
        format!("{value:.1}")
    } else {
        format!("{value}")
    }
}

/// Missing credentials for the route selected for this alias.
#[must_use]
pub fn model_credential(
    config: &crate::config::Configuration,
    alias: &str,
) -> Option<(&'static str, Vec<String>)> {
    let model = config.models.get(alias)?;
    let route = crate::providers::registry::route(model)?;
    let variable = |default: &str| {
        let section =
            crate::providers::registry::Section::new(alias, route.adapter, model.provider.as_ref())
                .ok()?;
        let named = section.text("api_key_env").ok()?;
        Some(named.unwrap_or_else(|| default.to_owned()))
    };
    let missing_key = |name: String| {
        crate::providers::auth::key(&name)
            .err()
            .map(|_| ("env", vec![name]))
    };
    let api_key = |default| variable(default).and_then(missing_key);
    match route.adapter {
        "bedrock" => Some(("aws_profile", Vec::new())),
        "openai" => api_key("OPENAI_API_KEY"),
        "anthropic" => crate::providers::registry::missing_anthropic_credentials(alias, model)
            .ok()?
            .map(|names| ("env", names)),
        "gemini" => api_key("GEMINI_API_KEY"),
        "openai_compatible" => route
            .api_key_env
            .and_then(|variable| missing_key(variable.to_owned())),
        _ => None,
    }
}

/// The same language catalog used by the spec command.
#[must_use]
pub fn language_spec() -> String {
    crate::foundation::catalog::spec_json()
}

/// Discover command inputs, applying the rule-file policy for .rule files.
///
/// # Errors
///
/// Reports the directory or entry that could not be read.
pub fn files_under(
    directory: &Path,
    suffix: &str,
    recursive: bool,
) -> Result<Vec<PathBuf>, crate::foundation::files::WalkError> {
    if suffix == ".rule" {
        crate::foundation::files::walk_rule_files(directory, recursive)
    } else {
        crate::foundation::files::walk(
            directory,
            suffix,
            recursive,
            crate::foundation::os_error::os_error,
        )
    }
}
