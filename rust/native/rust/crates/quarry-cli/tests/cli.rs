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

//! CLI checks, scan exit statuses, and JSON output through `quarry::program::command::main`.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use quarry::config::{ModelConfig, RateLimit};
use quarry::services::call::Call;
use quarry::services::effect::Answering;
use quarry::services::effect::Provider;
use quarry::services::effect::Reply;
use quarry::services::effect::Transport;
use quarry::services::effect::Usage;

struct Run {
    status: u8,
    out: String,
    err: String,
}

fn quarry(args: &[&str]) -> Run {
    quarry_with(args, &quarry::program::command::NoExtensions)
}

fn quarry_with(args: &[&str], extensions: &dyn quarry::program::command::Extensions) -> Run {
    let mut line = vec!["quarry".to_owned()];
    line.extend(args.iter().map(|arg| (*arg).to_owned()));
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let status = quarry::program::command::main(&line, "2.0.0a1", extensions, &mut out, &mut err);
    Run {
        status,
        out: String::from_utf8(out).expect("UTF-8 output"),
        err: String::from_utf8(err).expect("UTF-8 errors"),
    }
}

/// A fresh directory under the test target's temporary folder, removed when dropped.
struct Folder(PathBuf);

impl std::ops::Deref for Folder {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A fresh directory holding `files`, each name relative to it.
fn folder(name: &str, files: &[(&str, &str)]) -> Folder {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("quarry-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("a temporary directory");
    for (file, text) in files {
        let at = path.join(file);
        if let Some(parent) = at.parent() {
            std::fs::create_dir_all(parent).expect("a parent directory");
        }
        std::fs::write(at, text).expect("a written file");
    }
    Folder(path)
}

fn config(dir: &Path, rules: &[&str]) -> String {
    let listed: Vec<String> = rules
        .iter()
        .map(|rule| format!("  - {}", dir.join(rule).display()))
        .collect();
    let path = dir.join("config.yaml");
    std::fs::write(
        &path,
        format!("config_version: 3\nrules:\n{}\n", listed.join("\n")),
    )
    .expect("a written config");
    path.display().to_string()
}

const GREET: &str = "rule \"Greet\"\ncondition:\n    user_said(\"hello\")\n";
const CONTRA: &str = "rule \"Contra\"\ncondition:\n    any m in user_messages where m.content == \"a\" and m.content contains \"b\"\n";
const COUNT: &str =
    "rule \"Cnt\"\ncondition:\n    count(user_messages) == 1 and user_said(\"hi\")\n";

#[test]
fn check_reports_each_rule_and_blocks_only_on_blocking_warnings() {
    let dir = folder(
        "check",
        &[
            ("greet.rule", GREET),
            ("contra.rule", CONTRA),
            ("cnt.rule", COUNT),
        ],
    );

    // Greet alone: no warning; the deprecated spelling prints the same report and names
    // `quarry check` on standard error.
    let greet = config(&dir, &["greet.rule"]);
    let checked = quarry(&["check", "-c", &greet]);
    assert_eq!(checked.status, 0, "{}", checked.err);
    assert!(checked.out.contains("● Greet"));
    assert!(checked.out.contains("  Complexity: LOW\n"));
    assert!(
        checked
            .out
            .contains("Total warnings: 0\nAll rules passed validation\n")
    );
    let deprecated = quarry(&["scan", "-c", &greet, "-t", "unread.json", "--validate-only"]);
    assert_eq!(deprecated.status, 0);
    assert!(deprecated.out.ends_with(&checked.out));
    assert!(
        deprecated
            .err
            .contains("run `quarry check -c CONFIG` instead")
    );

    // A condition that never holds blocks.
    let contra = config(&dir, &["greet.rule", "contra.rule"]);
    let checked = quarry(&["check", "-c", &contra]);
    assert_eq!(checked.status, 1);
    assert!(checked.out.contains("Total warnings: 1\n"));
    assert!(checked.out.contains(
        "  [HIGH] Contra: no nonempty user, assistant, or system conversation message matches in the supported content model"
    ));

    // A deprecated spelling is listed and does not block.
    let count = config(&dir, &["cnt.rule"]);
    let checked = quarry(&["check", "-c", &count]);
    assert_eq!(checked.status, 0);
    assert!(
        checked
            .out
            .contains("Total warnings: 1\nNo blocking warnings\n")
    );
    assert!(
        checked
            .out
            .contains("[LOW] Cnt: line 3: `count(user_messages)`")
    );

    // A configuration that does not load exits 2.
    let missing = quarry(&["check", "-c", &dir.join("none.yaml").display().to_string()]);
    assert_eq!(missing.status, 2);
    assert!(
        missing
            .err
            .starts_with("quarry: error[configuration]: Failed to load config: [Errno 2]")
    );
}

#[test]
fn a_rule_that_does_not_load_names_its_file_line_and_column() {
    let dir = folder(
        "load-error",
        &[
            (
                "len.rule",
                "rule \"Len\"\ncondition:\n    len(user_messages)\n",
            ),
            (
                "section.rule",
                "rule \"Section\"\ncondition:\n    any w in memory.writes where w.key == \"x\"\n",
            ),
        ],
    );
    for (file, code, expected) in [
        (
            "len.rule",
            "compile",
            "Rule 'Len' ({}, line 3, column 5) does not compile: len() returns integer and cannot \
             be used as a bare condition",
        ),
        (
            "section.rule",
            "configuration",
            "Rule 'Section' ({}, line 3, column 14): Unknown input memory.writes; configured \
             inputs: none",
        ),
    ] {
        let run = quarry(&["check", "-c", &config(&dir, &[file])]);
        assert_eq!(run.status, 2, "{}", run.err);
        let path = dir.join(file).display().to_string();
        assert_eq!(
            run.err,
            format!(
                "quarry: error[{code}]: Failed to initialize scanner: {}\n",
                expected.replacen("{}", &path, 1)
            )
        );
    }
}

#[test]
fn scan_exit_status_and_json_fields_follow_the_results() {
    let dir = folder(
        "scan",
        &[
            ("greet.rule", GREET),
            (
                "hello.json",
                r#"{"messages": [{"role": "user", "content": "hello"}]}"#,
            ),
            (
                "bye.json",
                r#"{"messages": [{"role": "user", "content": "bye"}]}"#,
            ),
            ("broken.json", r#"{"messages": ["#),
        ],
    );
    let config = config(&dir, &["greet.rule"]);
    let target = |file: &str| dir.join(file).display().to_string();

    let matched = quarry(&[
        "scan",
        "-c",
        &config,
        "-t",
        &target("hello.json"),
        "-o",
        "json",
    ]);
    assert_eq!(matched.status, 1, "{}", matched.err);
    let value: serde_json::Value = serde_json::from_str(&matched.out).expect("JSON output");
    let result = &value[0];
    let keys: Vec<&str> = result
        .as_object()
        .expect("an object")
        .keys()
        .map(String::as_str)
        .collect();
    let mut expected = vec![
        "batch_size",
        "complete",
        "completion_state",
        "error",
        "error_code",
        "evaluation_error_types",
        "evaluation_errors",
        "evaluation_warnings",
        "failure_types",
        "failures",
        "file",
        "matched_children",
        "matches",
        "model_usage",
        "model_usage_summary",
        "models_called",
        "scan_error_type",
        "scan_time",
        "skipped_rules",
        "timed_out_rules",
        "timings",
        "truncation_info",
        "validation_error",
        "was_truncated",
    ];
    expected.sort_unstable();
    assert_eq!(keys, expected);
    assert_eq!(result["failures"], serde_json::json!([]));
    assert!(result["batch_size"].is_null());
    assert_eq!(result["matches"], serde_json::json!([{"rule": "Greet"}]));
    assert_eq!(result["completion_state"], "complete");
    assert!(matched.err.contains("AI detection DSL"));

    let clean = quarry(&[
        "scan",
        "-c",
        &config,
        "-t",
        &target("bye.json"),
        "-o",
        "csv",
    ]);
    assert_eq!(clean.status, 0);
    assert!(
        clean
            .out
            .starts_with("file,rule,scan_time,error,captures,output,completion_state,")
    );

    let broken = quarry(&[
        "scan",
        "-c",
        &config,
        "-t",
        &target("broken.json"),
        "-o",
        "json",
    ]);
    assert_eq!(broken.status, 2);
    let value: serde_json::Value = serde_json::from_str(&broken.out).expect("JSON output");
    // A malformed JSON target reports its parse error as a validation failure.
    assert_eq!(value[0]["completion_state"], "invalid");
    assert!(
        value[0]["validation_error"]
            .as_str()
            .is_some_and(|error| error.ends_with("line 1 column 15 (char 14)"))
    );
}

#[test]
fn scan_rejects_invalid_arguments() {
    let dir = folder("usage", &[("greet.rule", GREET)]);
    let config = config(&dir, &["greet.rule"]);
    let target = |file: &str| dir.join(file).display().to_string();

    let usage = quarry(&["scan", "-c", &config]);
    assert_eq!(usage.status, 2);
    assert!(usage.err.ends_with(
        "quarry: error[invalid_input]: the following arguments are required: -t/--target\n"
    ));
    let human = quarry(&[
        "scan",
        "-c",
        &config,
        "-t",
        &target("hello.json"),
        "--output",
        "x",
    ]);
    assert_eq!(human.status, 2);
    assert_eq!(
        human.err,
        "quarry: error[invalid_input]: --output is only supported with json or csv output formats\n"
    );
}

#[test]
fn hash_prints_each_public_rules_source_hash() {
    let dir = folder("hash", &[("greet.rule", GREET)]);
    let hashed = quarry(&["hash", &dir.display().to_string()]);
    assert_eq!(hashed.status, 0, "{}", hashed.err);
    let value: serde_json::Value = serde_json::from_str(&hashed.out).expect("JSON output");
    let digest = value["Greet"]["rule_sha256"].as_str().expect("a digest");
    assert_eq!(digest.len(), 64);
    let neither = quarry(&["hash"]);
    assert_eq!(neither.status, 2);
    assert!(
        neither
            .err
            .contains("quarry: error[invalid_input]: Give rule paths or --config")
    );
}

#[test]
fn hash_normalizes_physical_line_endings_in_rule_files() {
    let source = "rule \"r\"\nstrings:\n    $a = \"x\ry\" regex\ncondition:\n    any m in messages where $a in m.content\n";
    let dir = folder("hash-rule-newline", &[("cr.rule", source)]);
    let path = dir.join("cr.rule");
    let filename = path.to_str().expect("test path is text");
    let cr = quarry(&["hash", filename]);
    std::fs::write(&path, source.replace('\r', "\n")).expect("rewrite test rule");
    let lf = quarry(&["hash", filename]);
    assert_eq!(lf.status, 2);
    assert!(lf.err.starts_with(&format!(
        "quarry: error[syntax]: Failed to parse rule '<unknown>' from '{filename}': "
    )));
    assert_eq!((cr.status, cr.err), (lf.status, lf.err));
}

#[test]
fn hash_config_and_compile_output_read_the_compiled_rules() {
    let judged = "rule \"Judged\"\nparameters:\n    threshold: number policy\n    note: text\ncondition:\n    model(\"m\").score(messages, params.note) > params.threshold\n";
    let dir = folder(
        "hash-config",
        &[("greet.rule", GREET), ("judged.rule", judged)],
    );
    let path = dir.join("config.yaml");
    std::fs::write(
        &path,
        format!(
            "config_version: 3\nrules:\n  - {}\n  - {}\nmodels:\n  m:\n    model: openai/gpt-4o-mini\n    score:\n      input: {{builder: constitution, boundary_seed: 7}}\n      output: {{answer_tokens: {{negative: \"0\", positive: \"1\"}}}}\n",
            dir.join("greet.rule").display(),
            dir.join("judged.rule").display()
        ),
    )
    .expect("a written config");
    let pack = path.display().to_string();
    let hashed = quarry(&["hash", "-c", &pack]);
    assert_eq!(hashed.status, 0, "{}", hashed.err);
    let value: serde_json::Value = serde_json::from_str(&hashed.out).expect("JSON output");
    let judged_hashes = &value["Judged"];
    assert_eq!(
        (
            judged_hashes["rule_sha256"].as_str(),
            judged_hashes["parameter_schema_sha256"].as_str(),
        ),
        (
            Some("9f1cd5d85b3fc1230e9a56474e25a13b9749bece2c6963c94e90be0454c296a5"),
            Some("43c43652df80f00214dab4571f512c13c8bac6bc6cc81ac67629b077e0f0efab"),
        )
    );
    // A rule without parameters hashes the empty schema, `[]`.
    assert_eq!(
        value["Greet"]["parameter_schema_sha256"].as_str(),
        Some("4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945")
    );
    assert_eq!(
        value["Greet"]["compiled_sha256"].as_str().map(str::len),
        Some(64)
    );

    // The policy-bound threshold has no value on the command line, so nothing is written.
    let out = dir.join("compiled");
    let refused = quarry(&["compile", "-c", &pack, "-o", &out.display().to_string()]);
    assert_eq!(refused.status, 2);
    assert!(
        refused.err.contains("Rule 'Judged' cannot be archived"),
        "{}",
        refused.err
    );
    assert!(!out.exists());

    let greet = config(&dir, &["greet.rule"]);
    let compiled = quarry(&["compile", "-c", &greet, "-o", &out.display().to_string()]);
    assert_eq!(compiled.status, 0, "{}", compiled.err);
    let archive: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out.join("Greet.json")).expect("the written archive"),
    )
    .expect("a JSON archive");
    assert_eq!(
        (archive["kind"].as_str(), archive["rule"]["name"].as_str()),
        (Some("quarry.compiled-policy"), Some("Greet"))
    );
    assert_eq!(
        archive["compiled_sha256"], value["Greet"]["compiled_sha256"],
        "the archive records the compiled form `hash -c` reports"
    );
}

/// `compile -o` writes each character of a name outside `[A-Za-z0-9._-]` as `_`, and refuses
/// two names whose files differ only in ASCII case, which a case-insensitive file system
/// stores as one, before writing anything.
#[test]
fn compile_output_names_files_and_refuses_a_case_only_collision() {
    let spaced = "rule \"Greet me/now\"\ncondition:\n    user_said(\"hi\")\n";
    let lower = "rule \"greet\"\ncondition:\n    user_said(\"hey\")\n";
    let dir = folder(
        "compile-names",
        &[
            ("greet.rule", GREET),
            ("spaced.rule", spaced),
            ("lower.rule", lower),
        ],
    );
    let out = dir.join("compiled");
    let named = config(&dir, &["greet.rule", "spaced.rule"]);
    let compiled = quarry(&["compile", "-c", &named, "-o", &out.display().to_string()]);
    assert_eq!(compiled.status, 0, "{}", compiled.err);
    assert!(out.join("Greet_me_now.json").is_file(), "{}", compiled.out);

    let clashing = dir.join("clashing");
    let both = config(&dir, &["greet.rule", "lower.rule"]);
    let refused = quarry(&[
        "compile",
        "-c",
        &both,
        "-o",
        &clashing.display().to_string(),
    ]);
    assert_eq!(refused.status, 2, "{}", refused.out);
    assert!(
        refused
            .err
            .contains("Rules 'Greet' and 'greet' would both be written to"),
        "{}",
        refused.err
    );
    assert!(!clashing.exists());
}

/// `check`'s Warning Summary lines, in order.
fn summary(out: &str) -> Vec<&str> {
    out.split_once("Warning Summary:\n")
        .map_or_else(Vec::new, |(_, rest)| {
            rest.lines()
                .filter(|line| line.starts_with("  ["))
                .collect()
        })
}

fn checked(dir: &Path, rule: &str) -> Run {
    let config = config(dir, &[rule]);
    quarry(&["check", "-c", &config])
}

const DEEP: &str = "any a in messages where any b in messages where any c in messages where any d in messages where d.content contains \"y\"";

#[test]
fn check_reaches_group_members_in_comprehensions_and_public_calls() {
    let dir = folder(
        "validate-child-edges",
        &[
            (
                "nested.rule",
                r#"private rule "Child"
condition:
    user_said("a") before user_said("b")
rule "Nested"
imports:
    flag = "Child"
condition:
    any m in user_messages where m.content contains "anchor" and (1 of (flag))
"#,
            ),
            (
                "call.rule",
                r#"private rule "Depth"
metadata:
    category = "flag"
condition:
    any a in messages where any b in messages where any c in messages where c.content contains "anchor"
private rule "Other"
metadata:
    category = "flag"
condition:
    user_said("other")
rule "Callee"
imports:
    flag = category "flag"
condition:
    1 of (flag)
rule "Caller"
imports:
    pi = "Callee"
condition:
    pi(messages)
"#,
            ),
        ],
    );
    for (source, warning) in [
        (
            "nested.rule",
            "  [MEDIUM] Nested: Unbounded 'after' operator detected -> Use 'after(within: N)' to limit timeline scan distance",
        ),
        (
            "call.rule",
            "  [HIGH] Caller: Nested comprehension depth 4 exceeds recommended limit -> Flatten nested comprehensions or use intermediate variables",
        ),
    ] {
        let result = checked(&dir, source);
        assert_eq!(
            (result.status, summary(&result.out)),
            (1, vec![warning]),
            "{source}: {}{}",
            result.out,
            result.err
        );
    }

    // A four-level call fanout (clean leaf, zero warnings) expands to 2^40 unmemoized callee
    // visits, so validating it requires memoizing callee conditions and omitting non-warning
    // events.
    let mut wide = "c(messages)".to_owned();
    for _ in 0..10 {
        wide = format!("({wide} and {wide})");
    }
    let dag = format!(
        "rule \"R0\"\ncondition:\n    user_said(\"ok\")\n\
         rule \"R1\"\nimports:\n    c = \"R0\"\ncondition:\n    {wide}\n\
         rule \"R2\"\nimports:\n    c = \"R1\"\ncondition:\n    {wide}\n\
         rule \"R3\"\nimports:\n    c = \"R2\"\ncondition:\n    {wide}\n\
         rule \"R4\"\nimports:\n    c = \"R3\"\ncondition:\n    {wide}\n"
    );
    let dag_dir = folder("validate-call-dag", &[("dag.rule", &dag)]);
    let dag_result = checked(&dag_dir, "dag.rule");
    assert_eq!(
        (dag_result.status, summary(&dag_result.out)),
        (0, Vec::<&str>::new()),
        "{}{}",
        dag_result.out,
        dag_result.err
    );
}

#[test]
fn check_validates_linked_rules() {
    let nested = |name: &str| {
        format!(
            "  [HIGH] {name}: Nested comprehension depth 4 exceeds recommended limit -> Flatten nested comprehensions or use intermediate variables"
        )
    };
    let unbounded = |name: &str| {
        format!(
            "  [MEDIUM] {name}: Unbounded 'after' operator detected -> Use 'after(within: N)' to limit timeline scan distance"
        )
    };
    let dir = folder(
        "validate",
        &[
            (
                "plain.rule",
                &format!("rule \"Plain\"\ncondition:\n    {DEEP}\n"),
            ),
            (
                "owner.rule",
                &format!(
                    "private rule \"c1\"\nmetadata:\n    category = \"flag\"\ncondition:\n    {DEEP}\nprivate rule \"c2\"\nmetadata:\n    category = \"flag\"\ncondition:\n    user_said(\"z\")\nrule \"Owner\"\nimports:\n    flag = category \"flag\"\nconversation:\n    user_messages\ncondition:\n    any of (flag)\n"
                ),
            ),
            (
                "bare.rule",
                &format!(
                    "private rule \"c1\"\ncondition:\n    {DEEP}\nrule \"Bare\"\nimports:\n    c = \"c1\"\ncondition:\n    c\n"
                ),
            ),
            (
                "vars.rule",
                "rule \"Vars\"\nvariables:\n    seq = user_said(\"a\") before user_said(\"b\")\ncondition:\n    seq and (seq or user_said(\"c\"))\n",
            ),
            (
                "regex.rule",
                "rule \"Regex\"\ncondition:\n    any m in messages where m.content ~ \"a\\\\b\"\n",
            ),
            (
                "flows.rule",
                "rule \"Flows\"\ncondition:\n    (user_said(\"a\") before user_said(\"b\")) and (user_said(\"c\") before(within: 2) user_said(\"d\")) and (user_said(\"e\") before(within: 2) user_said(\"f\")) and (user_said(\"g\") before(within: 2) user_said(\"h\")) and (user_said(\"i\") before(within: 2) user_said(\"j\")) and (user_said(\"k\") before(within: 2) user_said(\"l\"))\n",
            ),
        ],
    );

    // Three comprehensions around the innermost: no warning.
    let plain = checked(&dir, "plain.rule");
    assert_eq!(plain.status, 0, "{}{}", plain.out, plain.err);
    // A child is checked inside its owner's conversation, one comprehension deeper, with or
    // without a `conversation:` block.
    let owner = checked(&dir, "owner.rule");
    assert_eq!(owner.status, 1);
    assert_eq!(summary(&owner.out), [nested("Owner")]);
    let bare = checked(&dir, "bare.rule");
    assert_eq!(bare.status, 1);
    assert_eq!(summary(&bare.out), [nested("Bare")]);
    // A variable is checked at each use.
    let vars = checked(&dir, "vars.rule");
    assert_eq!(vars.status, 1);
    assert_eq!(summary(&vars.out), [unbounded("Vars"), unbounded("Vars")]);
    // The linter checks the regex as written, before the regex engine reads its escapes.
    let regex = checked(&dir, "regex.rule");
    assert_eq!(regex.status, 1);
    assert_eq!(
        summary(&regex.out),
        [
            "  [MEDIUM] Regex: The regex `a\\\\b` in `~` writes `\\\\`, which matches a literal backslash -> Write `a\\b`; Quarry passes a regex to the engine as written, so write each backslash once"
        ]
    );
    let flows = checked(&dir, "flows.rule");
    assert_eq!(flows.status, 1);
    assert_eq!(
        summary(&flows.out),
        [
            unbounded("Flows"),
            "  [HIGH] Flows: Rule contains 6 flow operators (after/right_after) -> Consider consolidating flow checks or splitting into multiple rules".to_owned(),
        ]
    );
}

#[test]
fn check_visits_before_operands_in_python_warning_order() {
    let source = r#"private rule "a"
condition:
    (any m in user_messages where m.content ~ "aleft\\b") before(within: 2) (any m in user_messages where m.content ~ "aright\\b")
private rule "b"
condition:
    (any m in user_messages where m.content ~ "bleft\\b") right_before (any m in user_messages where m.content ~ "bright\\b")
private rule "c"
condition:
    user_said("plain")
rule "FlowOrder"
imports:
    a = "a"
    b = "b"
    c = "c"
condition:
    2 of (a, b, c)
"#;
    let dir = folder("validate-flow-order", &[("flow.rule", source)]);
    let result = checked(&dir, "flow.rule");
    assert_eq!(result.status, 1, "{}{}", result.out, result.err);
    assert_eq!(
        summary(&result.out),
        [
            "aright", "aleft", "bright", "bleft", "aright", "aleft", "bright", "bleft"
        ]
        .map(|pattern| inline_regex_warning("FlowOrder", pattern))
    );
}

#[test]
fn check_resolves_named_groups_once_in_written_order_above_cutoff() {
    // C(92, 2) = 4,186, so validation checks each named child once above the cutoff.
    let markers = [91, 17, 0];
    let mut source = String::new();
    for index in 0..92 {
        let condition = if markers.contains(&index) {
            format!(r#"any m in user_messages where m.content ~ "tag{index}\\b""#)
        } else {
            format!("user_said(\"child{index}\")")
        };
        let _ = writeln!(
            source,
            "private rule \"r{index}\"\ncondition:\n    {condition}"
        );
    }
    source.push_str("rule \"Wide\"\nimports:\n");
    for index in 0..92 {
        let _ = writeln!(source, "    a{index} = \"r{index}\"");
    }
    let aliases = [91, 17, 91, 0]
        .into_iter()
        .chain((0..92).filter(|index| !markers.contains(index)))
        .chain([17])
        .map(|index| format!("a{index}"))
        .collect::<Vec<_>>();
    let _ = writeln!(source, "condition:\n    2 of ({})", aliases.join(", "));

    let dir = folder("validate-named-groups", &[("wide.rule", &source)]);
    let result = checked(&dir, "wide.rule");
    assert_eq!(result.status, 1, "{}{}", result.out, result.err);
    assert_eq!(
        summary(&result.out),
        markers.map(|index| inline_regex_warning("Wide", &format!("tag{index}")))
    );
}

fn inline_regex_warning(rule: &str, pattern: &str) -> String {
    format!(
        r"  [MEDIUM] {rule}: The regex `{pattern}\\b` in `~` writes `\\`, which matches a literal backslash -> Write `{pattern}\b`; Quarry passes a regex to the engine as written, so write each backslash once"
    )
}

#[test]
fn check_validates_n_of_groups_as_a_linear_fold() {
    use std::fmt::Write as _;

    // `N of` over groups is an n-ary fold with no combinatorial limit (C(30, 15) =
    // 155,117,520). Validating must check each child once rather than expanding combinations.
    let mut clean = String::from(
        "private rule \"c0\"\nmetadata:\n    category = \"flag\"\ncondition:\n    user_said(\"a0\") before(within: 2) user_said(\"b0\")\n",
    );
    for i in 1..30 {
        let _ = writeln!(
            clean,
            "private rule \"c{i}\"\nmetadata:\n    category = \"flag\"\ncondition:\n    user_said(\"k{i}\")"
        );
    }
    clean.push_str(
        "rule \"Count\"\nimports:\n    flag = category \"flag\"\ncondition:\n    15 of (flag)\n",
    );

    let mut warned = format!(
        "private rule \"w0\"\nmetadata:\n    category = \"flag\"\ncondition:\n    {DEEP}\n"
    );
    for i in 1..30 {
        let _ = writeln!(
            warned,
            "private rule \"w{i}\"\nmetadata:\n    category = \"flag\"\ncondition:\n    user_said(\"w{i}\")"
        );
    }
    warned.push_str(
        "rule \"CountWarn\"\nimports:\n    flag = category \"flag\"\ncondition:\n    15 of (flag)\n",
    );

    let parity = concat!(
        "private rule \"f0\"\nmetadata:\n    category = \"flag\"\ncondition:\n",
        "    user_said(\"a0\") before(within: 2) user_said(\"b0\")\n",
        "private rule \"f1\"\nmetadata:\n    category = \"flag\"\ncondition:\n",
        "    user_said(\"a1\") before(within: 2) user_said(\"b1\")\n",
        "private rule \"f2\"\nmetadata:\n    category = \"flag\"\ncondition:\n",
        "    user_said(\"a2\") before(within: 2) user_said(\"b2\")\n",
        "rule \"CountParity\"\nimports:\n    flag = category \"flag\"\ncondition:\n",
        "    2 of (flag)\n",
    );

    let dir = folder(
        "validate-n-of",
        &[
            ("clean.rule", &clean),
            ("warned.rule", &warned),
            ("parity.rule", parity),
        ],
    );

    let ok = checked(&dir, "clean.rule");
    assert_eq!(ok.status, 0, "{}{}", ok.out, ok.err);
    assert!(ok.out.contains("Total warnings: 0\n"), "{}", ok.out);

    let bad = checked(&dir, "warned.rule");
    assert_eq!(bad.status, 1, "{}{}", bad.out, bad.err);
    assert_eq!(
        summary(&bad.out),
        [
            "  [HIGH] CountWarn: Nested comprehension depth 4 exceeds recommended limit -> Flatten nested comprehensions or use intermediate variables"
        ]
    );

    // `2 of (flag)` streams `a,b,a,c,b,c`. The six flows trigger the blocking warning.
    let flows = checked(&dir, "parity.rule");
    assert_eq!(flows.status, 1, "{}{}", flows.out, flows.err);
    assert_eq!(
        summary(&flows.out),
        [
            "  [HIGH] CountParity: Rule contains 6 flow operators (after/right_after) -> Consider consolidating flow checks or splitting into multiple rules"
        ]
    );
}

#[test]
fn check_reports_constant_verdicts_anchors_and_captures() {
    let dir = folder(
        "quality",
        &[
            (
                "taut.rule",
                "rule \"Taut\"\ncondition:\n    len(user_messages) >= 0\n",
            ),
            (
                "broad.rule",
                "rule \"Broad\"\ncondition:\n    has_tool(\"delete_file\")\n",
            ),
            // An empty needle never holds, so its negation holds and the rule can match.
            (
                "empty.rule",
                "rule \"Empty\"\ncondition:\n    any m in user_messages where m.content == \"a\" and not (m.content contains \"\")\n",
            ),
            (
                "empty2.rule",
                "rule \"Empty2\"\ncondition:\n    any m in user_messages where m.content == \"\" and m.content contains \"\"\n",
            ),
            (
                "bind.rule",
                "rule \"Bind\"\nstrings:\n    $e = \"[a-z]+@[a-z]+\" regex\ncondition:\n    any m in user_messages where ($e in m.content as v or m.content contains v)\n",
            ),
        ],
    );
    let taut = checked(&dir, "taut.rule");
    assert_eq!(taut.status, 1);
    assert_eq!(
        summary(&taut.out),
        [
            "  [HIGH] Taut: Rule 'Taut' has a condition that is always true for complete scans (tautology). -> Add a condition that checks a message, tool call, or other detection signal."
        ]
    );
    let broad = checked(&dir, "broad.rule");
    assert_eq!(broad.status, 0);
    assert_eq!(
        summary(&broad.out),
        [
            "  [MEDIUM] Broad: Rule 'Broad' has no specific event or message-content anchor. -> Add a tool-call, flow, or message-content predicate to identify the behavior."
        ]
    );
    let empty = checked(&dir, "empty.rule");
    assert_eq!(empty.status, 0, "{}", empty.out);
    assert!(empty.out.contains("Total warnings: 0\n"));
    let empty2 = checked(&dir, "empty2.rule");
    assert_eq!(empty2.status, 1);
    assert!(
        empty2.out.contains("in the supported content model"),
        "{}",
        empty2.out
    );
    // The `or` holds exactly when its bind does.
    let bind = checked(&dir, "bind.rule");
    assert!(
        bind.out
            .contains("reads its captured value only under `or` beside the capture's bind"),
        "{}{}",
        bind.out,
        bind.err
    );
}

#[test]
fn check_accepts_a_cache_and_match_budget() {
    let dir = folder("settings", &[("greet.rule", GREET)]);
    let write = |name: &str, extra: &str| {
        let path = dir.join(name);
        std::fs::write(
            &path,
            format!(
                "config_version: 3\nrules:\n  - {}\n{extra}",
                dir.join("greet.rule").display()
            ),
        )
        .expect("a written config");
        path.display().to_string()
    };
    let cache = write("cache.yaml", "cache: {ttl_seconds: 60, max_bytes: 4096}\n");
    let cached = quarry(&["check", "-c", &cache]);
    assert_eq!(cached.status, 0, "{}", cached.err);
    let budget = write("budget.yaml", "limits:\n  match_work: {}\n");
    let budgeted = quarry(&["check", "-c", &budget]);
    assert_eq!(budgeted.status, 0, "{}", budgeted.err);
}

#[test]
fn the_deprecated_validate_only_names_the_command_the_user_ran() {
    let dir = folder("invoked", &[("greet.rule", GREET)]);
    // Run as `quarry`, the deprecated spelling names `quarry check`.
    let greet = config(&dir, &["greet.rule"]);
    let line: Vec<String> = [
        "/usr/local/bin/quarry",
        "scan",
        "-c",
        &greet,
        "-t",
        "unread.json",
        "--validate-only",
    ]
    .map(str::to_owned)
    .into();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let status = quarry::program::command::main(
        &line,
        "2.0.0a1",
        &quarry::program::command::NoExtensions,
        &mut out,
        &mut err,
    );
    assert_eq!(status, 0);
    assert!(String::from_utf8(err).expect("UTF-8 errors").starts_with(
        "DeprecationWarning: `scan --validate-only` is deprecated; run `quarry check -c \
             CONFIG` instead\n"
    ));
}

#[test]
fn scan_reports_batches_and_directories() {
    let hello = r#"{"messages": [{"role": "user", "content": "hello"}]}"#;
    let bye = r#"{"messages": [{"role": "user", "content": "bye"}]}"#;
    let dir = folder(
        "report",
        &[
            ("greet.rule", GREET),
            ("d/b.json", hello),
            ("d/a.json", bye),
            ("d/sub/c.json", hello),
            (
                "batch.json",
                r#"[{"messages": [{"role": "user", "content": "hello"}]}, {"messages": [{"role": "user", "content": "x"}]}]"#,
            ),
        ],
    );
    let config = config(&dir, &["greet.rule"]);
    let target = |file: &str| dir.join(file).display().to_string();

    // A batch file produces one result with matches grouped by conversation.
    let batch = quarry(&[
        "scan",
        "-c",
        &config,
        "-t",
        &target("batch.json"),
        "--batch",
        "-o",
        "json",
    ]);
    assert_eq!(batch.status, 1, "{}", batch.err);
    let value: serde_json::Value = serde_json::from_str(&batch.out).expect("JSON output");
    assert_eq!(value.as_array().map(Vec::len), Some(1));
    assert_eq!(
        value[0]["matches"],
        serde_json::json!([{"rule": "conv_1:Greet"}])
    );

    // A directory lists its files in name order, without recursing unless asked.
    let flat = quarry(&["scan", "-c", &config, "-t", &target("d")]);
    assert_eq!(flat.status, 1);
    // The human report prints its banner and file lines on standard output.
    assert!(flat.out.contains("├─ a.json\n├─ b.json\n"), "{}", flat.out);
    assert!(!flat.out.contains("c.json"));
    let deep = quarry(&[
        "scan",
        "-c",
        &config,
        "-t",
        &target("d"),
        "--recursive",
        "-o",
        "json",
    ]);
    let value: serde_json::Value = serde_json::from_str(&deep.out).expect("JSON output");
    assert_eq!(value.as_array().map(Vec::len), Some(3));
}

/// A batch refuses a parameterized rule per conversation, as `DSLScanner` does, so each
/// conversation reports the refusal. An empty batch reports its own error first.
#[test]
fn a_batch_refuses_a_parameterized_rule_per_conversation() {
    let judged = "rule \"Bound\"\nparameters:\n    threshold: number\ncondition:\n    model(\"m\").score(messages, \"x\") > params.threshold\n";
    let dir = folder(
        "batch-parameters",
        &[
            ("bound.rule", judged),
            (
                "batch.json",
                r#"[{"messages": [{"role": "user", "content": "a"}]}, {"messages": [{"role": "user", "content": "b"}]}]"#,
            ),
            ("empty.json", "[]"),
        ],
    );
    let path = dir.join("config.yaml");
    std::fs::write(
        &path,
        format!(
            "config_version: 3\nrules:\n  - {}\nmodels:\n  m:\n    model: openai/gpt-4o-mini\n    score:\n      input: {{builder: constitution, boundary_seed: 7}}\n      output: {{answer_tokens: {{negative: \"0\", positive: \"1\"}}}}\n",
            dir.join("bound.rule").display()
        ),
    )
    .expect("a written config");
    let config = path.display().to_string();
    let scan = |file: &str| {
        let target = dir.join(file).display().to_string();
        let run = quarry(&[
            "scan", "-c", &config, "-t", &target, "--batch", "-o", "json",
        ]);
        let value: serde_json::Value = serde_json::from_str(&run.out).expect("JSON output");
        value[0].clone()
    };
    let reason = "invalid conversation: parameterized rules require CompiledPolicy";
    let batch = scan("batch.json");
    assert_eq!(
        batch["evaluation_errors"],
        serde_json::json!({"conv_1": reason, "conv_2": reason}),
        "{batch}"
    );
    assert_eq!(batch["validation_error"], serde_json::Value::Null);
    assert_eq!(batch["completion_state"].as_str(), Some("incomplete"));
    let empty = scan("empty.json");
    assert_eq!(
        empty["validation_error"].as_str(),
        Some("Batch must contain at least one conversation")
    );
    assert_eq!(empty["completion_state"].as_str(), Some("invalid"));
}

/// A zero match budget stops the binding when enforced and lets it match when unenforced.
#[test]
fn a_configured_match_budget_holds_on_the_command_line() {
    let pack = "private rule \"Flag\"\nmetadata:\n    category = \"flag\"\ncondition: user_said(\"attack\")\n\nrule \"S\"\nimports:\n    flag = category \"flag\"\ncondition: any of (flag)\n";
    let dir = folder(
        "match-budget",
        &[
            ("s.rule", pack),
            (
                "attack.json",
                r#"{"messages": [{"role": "user", "content": "attack"}]}"#,
            ),
        ],
    );
    let scan = || {
        let path = dir.join("config.yaml");
        std::fs::write(
            &path,
            format!(
                "config_version: 3\nrules:\n  - {}\nlimits:\n  match_work: {{base_bytes: 0, bytes_per_char: 0, cap_bytes: 0}}\n",
                dir.join("s.rule").display()
            ),
        )
        .expect("a written config");
        let target = dir.join("attack.json").display().to_string();
        let run = quarry(&[
            "scan",
            "-c",
            &path.display().to_string(),
            "-t",
            &target,
            "-o",
            "json",
        ]);
        let value: serde_json::Value = serde_json::from_str(&run.out).expect("JSON output");
        value[0].clone()
    };
    let enforced = scan();
    assert_eq!(enforced["matches"], serde_json::json!([]), "{enforced}");
    assert!(
        enforced["evaluation_errors"].get("S").is_some(),
        "{enforced}"
    );
}

#[test]
fn scan_explains_and_times() {
    let dir = folder(
        "explain",
        &[
            ("greet.rule", GREET),
            (
                "d/b.json",
                r#"{"messages": [{"role": "user", "content": "hello"}]}"#,
            ),
            (
                "bye.json",
                r#"{"messages": [{"role": "user", "content": "bye"}]}"#,
            ),
            (
                "nan.json",
                r#"{"messages": [{"role": "user", "content": NaN}]}"#,
            ),
        ],
    );
    let config = config(&dir, &["greet.rule"]);
    let target = |file: &str| dir.join(file).display().to_string();

    // An explained non-match carries its explanation in every format.
    let json = quarry(&[
        "scan",
        "-c",
        &config,
        "-t",
        &target("bye.json"),
        "--explain",
        "-o",
        "json",
    ]);
    assert_eq!(json.status, 0, "{}", json.err);
    let value: serde_json::Value = serde_json::from_str(&json.out).expect("JSON output");
    let explanation = &value[0]["explanations"][0];
    assert_eq!(explanation["rule_name"], "Greet");
    assert_eq!(explanation["matched"], false);
    // Only the presence of atoms matters here.
    assert!(
        explanation["atoms"]
            .as_array()
            .is_some_and(|atoms| !atoms.is_empty())
    );
    let csv = quarry(&[
        "scan",
        "-c",
        &config,
        "-t",
        &target("bye.json"),
        "--explain",
        "-o",
        "csv",
    ]);
    assert_eq!(csv.status, 0);
    assert!(
        csv.out
            .contains(r#""{""rule_name"":""Greet"",""matched"":false"#),
        "{}",
        csv.out
    );
    let human = quarry(&[
        "scan",
        "-c",
        &config,
        "-t",
        &target("bye.json"),
        "--explain",
    ]);
    assert_eq!(human.status, 0);
    assert!(human.out.contains("Greet"), "{}", human.out);

    let timed = quarry(&[
        "scan",
        "-c",
        &config,
        "-t",
        &target("d/b.json"),
        "--show-timing",
    ]);
    assert_eq!(timed.status, 1);
    assert!(timed.out.contains("Rule Performance"), "{}", timed.out);
}

#[test]
fn scan_writes_files_rejects_nan_and_reports_progress() {
    let dir = folder(
        "output",
        &[
            ("greet.rule", GREET),
            (
                "d/b.json",
                r#"{"messages": [{"role": "user", "content": "hello"}]}"#,
            ),
            (
                "nan.json",
                r#"{"messages": [{"role": "user", "content": NaN}]}"#,
            ),
        ],
    );
    let config = config(&dir, &["greet.rule"]);
    let target = |file: &str| dir.join(file).display().to_string();

    // `--output` writes the report to a file and prints nothing.
    let written = dir.join("out.json");
    let to_file = quarry(&[
        "scan",
        "-c",
        &config,
        "-t",
        &target("d/b.json"),
        "-o",
        "json",
        "--output",
        &written.display().to_string(),
    ]);
    assert_eq!(to_file.status, 1, "{}", to_file.err);
    assert_eq!(to_file.out, "");
    let value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&written).expect("the written report"))
            .expect("JSON output");
    assert_eq!(value[0]["matches"], serde_json::json!([{"rule": "Greet"}]));

    // NaN in the input makes the JSON file invalid.
    let nan = quarry(&[
        "scan",
        "-c",
        &config,
        "-t",
        &target("nan.json"),
        "-o",
        "json",
    ]);
    assert_eq!(nan.status, 2);
    let value: serde_json::Value = serde_json::from_str(&nan.out).expect("JSON output");
    assert_eq!(value[0]["completion_state"], "invalid");

    // Verbose output includes progress lines without a log prefix.
    let verbose = quarry(&[
        "scan",
        "-c",
        &config,
        "-t",
        &target("d/b.json"),
        "-v",
        "-o",
        "json",
    ]);
    assert_eq!(verbose.status, 1);
    for line in [
        "[STATUS] Loaded 1 rules: ['Greet']\n".to_owned(),
        format!("[STATUS] Scanning file: {}\n", target("d/b.json")),
        "[MATCH] Rule matched: name=\"Greet\"\n".to_owned(),
    ] {
        assert!(verbose.err.contains(&line), "{line} in {}", verbose.err);
    }
}

#[cfg(unix)]
#[test]
fn scan_skips_symlinked_directories() {
    let hello = r#"{"messages": [{"role": "user", "content": "hello"}]}"#;
    let dir = folder(
        "links",
        &[
            ("greet.rule", GREET),
            ("d/a.json", hello),
            ("real/b.json", hello),
        ],
    );
    std::os::unix::fs::symlink(dir.join("real"), dir.join("d/link")).expect("a symlink");
    let config = config(&dir, &["greet.rule"]);
    let run = quarry(&[
        "scan",
        "-c",
        &config,
        "-t",
        &dir.join("d").display().to_string(),
        "--recursive",
        "-o",
        "json",
    ]);
    let value: serde_json::Value = serde_json::from_str(&run.out).expect("JSON output");
    assert_eq!(value.as_array().map(Vec::len), Some(1), "{}", run.out);
}

struct Interrupted;

impl quarry::program::command::Extensions for Interrupted {
    fn interrupted(&self) -> bool {
        true
    }
}

struct Broken;

impl std::io::Write for Broken {
    fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
        Err(std::io::Error::other("disk full"))
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn scan_exits_two_when_interrupted_or_its_report_cannot_be_written() {
    let dir = folder(
        "stop",
        &[
            ("greet.rule", GREET),
            (
                "hello.json",
                r#"{"messages": [{"role": "user", "content": "hello"}]}"#,
            ),
        ],
    );
    let config = config(&dir, &["greet.rule"]);
    let target = dir.join("hello.json").display().to_string();
    let stopped = quarry_with(
        &["scan", "-c", &config, "-t", &target, "-o", "json"],
        &Interrupted,
    );
    assert_eq!(stopped.status, 2);
    let diagnostic: serde_json::Value = serde_json::from_str(&stopped.err).unwrap();
    assert_eq!(diagnostic["code"], "cancelled");

    let line: Vec<String> = ["quarry", "scan", "-c", &config, "-t", &target, "-o", "json"]
        .iter()
        .map(|arg| (*arg).to_owned())
        .collect();
    let mut err = Vec::new();
    let status = quarry::program::command::main(
        &line,
        "2.0.0a1",
        &quarry::program::command::NoExtensions,
        &mut Broken,
        &mut err,
    );
    assert_eq!(status, 2);
    let diagnostic: serde_json::Value = serde_json::from_slice(&err).unwrap();
    assert_eq!(diagnostic["code"], "file_write");
    assert_eq!(diagnostic["message"], "Failed to write output: disk full");
}

/// Extensions with a defect that panics the command between files.
struct Defective;

impl quarry::program::command::Extensions for Defective {
    fn interrupted(&self) -> bool {
        panic!("a defect in the extension")
    }
}

#[test]
fn a_panic_in_the_command_exits_two_with_its_error() {
    let dir = folder(
        "panic",
        &[
            ("greet.rule", GREET),
            (
                "hello.json",
                r#"{"messages": [{"role": "user", "content": "hello"}]}"#,
            ),
        ],
    );
    let config = config(&dir, &["greet.rule"]);
    let target = dir.join("hello.json").display().to_string();
    let run = quarry_with(
        &["scan", "-c", &config, "-t", &target, "-o", "json"],
        &Defective,
    );
    assert_eq!(run.status, 2);
    let diagnostic: serde_json::Value = serde_json::from_str(&run.err).unwrap();
    assert_eq!(
        diagnostic,
        serde_json::json!({
            "code": "internal",
            "message": "quarry failed inside the engine: a defect in the extension",
        })
    );
}

#[test]
fn spec_writes_and_checks_the_catalog_and_odd_options_fail_cleanly() {
    let dir = folder("spec", &[]);
    let path = dir.join("spec.json").display().to_string();
    assert_eq!(quarry(&["spec", "-o", &path]).status, 0);
    assert_eq!(quarry(&["spec", "-o", &path, "--check"]).status, 0);
    std::fs::write(&path, "{}").expect("a stale spec");
    let stale = quarry(&["spec", "-o", &path, "--check"]);
    assert_eq!(stale.status, 1);
    assert!(stale.err.contains("is out of date with the catalog"));
    let omitted = quarry(&["spec", "--check"]);
    assert_eq!(omitted.status, 2);
    assert!(omitted.err.starts_with("quarry: error[invalid_input]:"));

    // A short option of a multi-byte character is a usage error, not a panic.
    assert_eq!(quarry(&["scan", "-é"]).status, 2);
}

#[test]
fn hash_matches_expected_rule_digests() {
    let owner = format!(
        "private rule \"c1\"\nmetadata:\n    category = \"flag\"\ncondition:\n    {DEEP}\nprivate rule \"c2\"\nmetadata:\n    category = \"flag\"\ncondition:\n    user_said(\"z\")\nrule \"Owner\"\nimports:\n    flag = category \"flag\"\nconversation:\n    user_messages\ncondition:\n    any of (flag)\n"
    );
    let cases = [
        (
            "plain",
            GREET,
            vec![(
                "Greet",
                "4d8de7b32a340fb2d712d3268ff1dfbf405405e057490cae07d2eec8ea98caed",
            )],
        ),
        (
            "owner",
            owner.as_str(),
            vec![(
                "Owner",
                "27572b5d82d92469d1197955de51b8b4b8991b986ce83661579018d093dd6eca",
            )],
        ),
        (
            "value",
            "private value \"v\"\nvalue:\n    user_messages\nrule \"UsesValue\"\nimports:\n    v = \"v\"\ncondition:\n    any m in v where m.content contains \"q\"\n",
            vec![(
                "UsesValue",
                "c0ac8c0c3727599438b9ff9801827a9e23a6560fde29c640e0c5de93654c7aee",
            )],
        ),
        (
            "callee",
            "rule \"Callee\"\ncondition:\n    user_said(\"k\")\nrule \"Caller\"\nimports:\n    callee = \"Callee\"\ncondition:\n    callee(user_messages)\n",
            vec![
                (
                    "Callee",
                    "bc57317a2b95bfaa4ca75ce88d65722a4d6703207086f0bdefe6e79d2572b9b7",
                ),
                (
                    "Caller",
                    "aad43ee2b3495c7335a10f2fb669669bd1bc76cf21c8fd7c7fe7192fc2d95325",
                ),
            ],
        ),
        // A rule that reads a value and calls a public rule.
        (
            "both",
            "private value \"v\"\nvalue:\n    user_messages\nrule \"Callee\"\ncondition:\n    user_said(\"k\")\nrule \"Both\"\nimports:\n    v = \"v\"\n    callee = \"Callee\"\ncondition:\n    callee(v) and any m in v where m.content contains \"q\"\n",
            vec![
                (
                    "Callee",
                    "795848705e2a6af0f0f11ff2a76d8a155f359959669be67d6638a45954ca9be2",
                ),
                (
                    "Both",
                    "c8147fed7e3316c35dbb3fbd58517943f648e3b0530e944ff2f19c872cf0d6e2",
                ),
            ],
        ),
    ];
    for (name, text, expected) in cases {
        let dir = folder(&format!("digest-{name}"), &[("r.rule", text)]);
        let hashed = quarry(&["hash", &dir.join("r.rule").display().to_string()]);
        assert_eq!(hashed.status, 0, "{name}: {}", hashed.err);
        let value: serde_json::Value = serde_json::from_str(&hashed.out).expect("JSON output");
        for (rule, digest) in expected {
            assert_eq!(value[rule]["rule_sha256"], digest, "{name}: {rule}");
        }
    }
}

/// The CLI scans conversations at the configured input limit. Inputs above the limit are
/// invalid and produce an error in both text and JSON reports with exit status 2.
#[test]
fn an_input_bound_holds_on_the_command_line() {
    let dir = folder(
        "input-bound",
        &[
            ("greet.rule", GREET),
            (
                "two.json",
                r#"{"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]}"#,
            ),
        ],
    );
    let target = dir.join("two.json").display().to_string();
    let bounded = |limit: u32| {
        let path = dir.join(format!("bounded-{limit}.yaml"));
        std::fs::write(
            &path,
            format!(
                "config_version: 3\nrules:\n  - {}\nlimits:\n  max_message_items: {limit}\n",
                dir.join("greet.rule").display()
            ),
        )
        .expect("a written config");
        path.display().to_string()
    };
    let at = quarry(&["scan", "-c", &bounded(2), "-t", &target, "-o", "json"]);
    assert_eq!(at.status, 1, "{}", at.err);
    let reason = "conversation exceeds configured safety limits: max_message_items: conversation has \
                  2 messages; limit is 1. The conversation is not truncated or partially \
                  skipped to fit; raise the limit(s) above if this input is legitimately large.";
    let past = quarry(&["scan", "-c", &bounded(1), "-t", &target, "-o", "json"]);
    assert_eq!(past.status, 2, "{}", past.err);
    let value: serde_json::Value = serde_json::from_str(&past.out).expect("JSON output");
    assert_eq!(value[0]["completion_state"].as_str(), Some("invalid"));
    assert_eq!(value[0]["validation_error"].as_str(), Some(reason));
    assert_eq!(
        value[0]["error"].as_str(),
        Some(format!("Conversation validation error: {reason}").as_str())
    );
    let human = quarry(&["scan", "-c", &bounded(1), "-t", &target]);
    assert_eq!(human.status, 2);
    assert!(
        human.out.contains(&format!(
            "[INVALID] {target}\n  - invalid conversation: {reason}\n"
        )),
        "{}",
        human.out
    );
}

/// A parameterized rule scanned without values is invalid with the parameters' error and
/// its type, as the engine refuses it for every entry point.
#[test]
fn a_parameterized_rule_is_refused_with_its_type() {
    let dir = folder(
        "parameters",
        &[
            (
                "bound.rule",
                "rule \"Bound\"\nparameters:\n    t: number\ncondition:\n    len(user_messages) > params.t\n",
            ),
            (
                "one.json",
                r#"{"messages": [{"role": "user", "content": "a"}]}"#,
            ),
        ],
    );
    let config = config(&dir, &["bound.rule"]);
    let target = dir.join("one.json").display().to_string();
    let run = quarry(&["scan", "-c", &config, "-t", &target, "-o", "json"]);
    assert_eq!(run.status, 2, "{}", run.err);
    let value: serde_json::Value = serde_json::from_str(&run.out).expect("JSON output");
    assert_eq!(value[0]["completion_state"].as_str(), Some("invalid"));
    assert_eq!(
        value[0]["error"].as_str(),
        Some("Parameter validation error: parameterized rules require CompiledPolicy")
    );
    assert_eq!(
        value[0]["validation_error"].as_str(),
        Some("parameterized rules require CompiledPolicy")
    );
    assert_eq!(value[0]["error_code"].as_str(), Some("invalid_parameters"));
    assert_eq!(
        value[0]["scan_error_type"].as_str(),
        Some("invalid_parameters")
    );
    assert_eq!(value[0]["failure_types"], serde_json::json!({}));
}

/// An alias a rule calls that no transport serves fails the load with exit status 2, naming
/// it: an adapter that is neither built in nor registered, and a `litellm` model of an
/// unrouted prefix.
#[test]
fn an_alias_no_transport_serves_fails_the_load() {
    let dir = folder(
        "unserved",
        &[(
            "judge.rule",
            "rule \"J\"\ncondition: model(\"j\").complete(messages).content = \"x\"\n",
        )],
    );
    for (model, expected) in [
        (
            "adapter: openia\n    model: gpt-4o",
            "Inference model 'j' uses unregistered adapter 'openia'; the quarry binary runs \
             only built-in adapters, so run an application adapter through the quarry command",
        ),
        (
            "model: groq/llama-3.1-8b-instant",
            "Inference model 'j' model 'groq/llama-3.1-8b-instant' names LiteLLM provider \
             'groq/', and this version of Quarry calls only openai/, azure/, anthropic/, \
             gemini/, vertex_ai/, bedrock/, hosted_vllm/ and openrouter/ models and bare OpenAI \
             and Anthropic model names; write the model with one of these prefixes, or set \
             adapter: openai_compatible with the provider's endpoint",
        ),
    ] {
        let path = dir.join("config.yaml");
        std::fs::write(
            &path,
            format!(
                "config_version: 3\nrules:\n  - {}\nmodels:\n  j:\n    {model}\n",
                dir.join("judge.rule").display()
            ),
        )
        .expect("a written config");
        let run = quarry(&["check", "-c", &path.display().to_string()]);
        assert_eq!(run.status, 2, "{}", run.out);
        assert_eq!(
            run.err,
            format!("quarry: error[configuration]: Failed to initialize scanner: {expected}\n")
        );
    }
}

#[test]
fn only_referenced_builtin_aliases_prepare_provider_settings() {
    let dir = folder(
        "route-settings",
        &[(
            "local.rule",
            "rule \"Local\"\ncondition: user_said(\"x\")\n",
        )],
    );
    let rule = dir.join("local.rule");
    let path = dir.join("config.yaml");
    std::fs::write(
        &path,
        format!(
            "config_version: 3\nrules: [{}]\nmodels:\n  unused:\n    adapter: vllm\n    model: x\n",
            rule.display()
        ),
    )
    .expect("a written config");
    let config = path.display().to_string();
    let run = quarry(&["check", "-c", &config]);
    assert_eq!(run.status, 0, "{}", run.err);

    std::fs::write(
        &rule,
        "rule \"Remote\"\ncondition: model(\"unused\").complete(messages).content == \"x\"\n",
    )
    .expect("the rule now references the alias");
    let run = quarry(&["check", "-c", &config]);
    assert_eq!(run.status, 2, "{}", run.out);
    assert!(run.err.contains("endpoint"), "{}", run.err);
}

#[test]
fn a_cli_extension_can_supply_a_span_reader() {
    use quarry::services::json::Json;
    use quarry::services::value::{Place, Value};

    struct Finder;

    impl quarry::program::command::Extensions for Finder {
        fn transport(
            &self,
            alias: &str,
            _model: &ModelConfig,
            _limits: &dyn Fn(&str) -> RateLimit,
        ) -> Result<Option<Transport>, String> {
            assert_eq!(alias, "f");
            Ok(Some(Transport::Provider(Arc::new(Self))))
        }
    }

    impl Provider for Finder {
        fn call(&self, call: &Call) -> Answering {
            assert_eq!(call.op, "spans");
            Box::pin(std::future::ready(Reply::value(
                Value::Json(
                    Json::parse("[[0,0,1,1,null]]", false).expect("message span"),
                    Place::Built,
                ),
                Usage::default(),
            )))
        }
    }

    let dir = folder(
        "finder-override",
        &[
            (
                "finder.rule",
                "rule \"Finder\"\ncondition: len(model(\"f\").spans(messages)) == 1\n",
            ),
            (
                "input.json",
                r#"{"messages":[{"role":"user","content":"x"}]}"#,
            ),
        ],
    );
    let config = dir.join("config.yaml");
    std::fs::write(
        &config,
        format!(
            "config_version: 3\nrules: [{}]\nmodels:\n  f:\n    adapter: cli_test_finders\n    \
             model: phone_number\n    spans: {{output: {{category: PHONE}}}}\n",
            dir.join("finder.rule").display()
        ),
    )
    .expect("a written config");
    let run = quarry_with(
        &[
            "scan",
            "-c",
            config.to_str().expect("a UTF-8 path"),
            "-t",
            dir.join("input.json").to_str().expect("a UTF-8 path"),
            "-o",
            "json",
        ],
        &Finder,
    );
    assert_eq!(run.status, 1, "{}\n{}", run.err, run.out);
    let report: serde_json::Value = serde_json::from_str(&run.out).expect("JSON output");
    assert_eq!(
        report[0]["matches"],
        serde_json::json!([{"rule": "Finder"}])
    );
    assert_eq!(report[0]["completion_state"], "complete");
}

#[test]
fn batch_usage_keeps_exact_counts_until_json_serialization() {
    struct UsageProvider;

    impl quarry::program::command::Extensions for UsageProvider {
        fn transport(
            &self,
            _alias: &str,
            _model: &ModelConfig,
            _limits: &dyn Fn(&str) -> RateLimit,
        ) -> Result<Option<Transport>, String> {
            Ok(Some(Transport::Provider(Arc::new(Self))))
        }
    }

    impl Provider for UsageProvider {
        fn call(&self, _call: &Call) -> Answering {
            Box::pin(std::future::ready(Reply::value(
                quarry::services::value::Value::Float(0.75),
                Usage {
                    input_tokens: u64::MAX,
                    ..Usage::default()
                },
            )))
        }
    }

    let dir = folder(
        "batch-usage",
        &[
            (
                "score.rule",
                "rule \"S\"\ncondition: model(\"j\").score(messages, \"policy\") > 0.5\n",
            ),
            (
                "individual/first.json",
                r#"[{"messages":[{"role":"user","content":"first file"}]}]"#,
            ),
            (
                "individual/second.json",
                r#"[{"messages":[{"role":"user","content":"second file"}]}]"#,
            ),
            (
                "batch.json",
                r#"[{"messages":[{"role":"user","content":"first"}]},{"messages":[{"role":"user","content":"second"}]}]"#,
            ),
            (
                "files/first.json",
                r#"{"messages":[{"role":"user","content":"file first"}]}"#,
            ),
            (
                "files/second.json",
                r#"{"messages":[{"role":"user","content":"file second"}]}"#,
            ),
        ],
    );
    let config = dir.join("config.yaml");
    std::fs::write(
        &config,
        format!(
            "rules: [{}]\nmodels:\n  j:\n    adapter: cli_test_usage\n    model: usage-model\n    \
             score:\n      input: {{builder: constitution, boundary_seed: 1}}\n      \
             output: {{answer_tokens: {{positive: \"1\", negative: \"0\"}}}}\n",
            dir.join("score.rule").display(),
        ),
    )
    .expect("a written config");
    let scan = |input: &str, options: &[&str]| {
        let input = dir.join(input);
        let mut argv = vec![
            "scan",
            "-c",
            config.to_str().expect("a UTF-8 path"),
            "-t",
            input.to_str().expect("a UTF-8 path"),
        ];
        argv.extend_from_slice(options);
        quarry_with(&argv, &UsageProvider)
    };
    let run = scan("batch.json", &["--batch", "-o", "json"]);
    assert_eq!((run.status, run.out.as_str()), (2, ""));
    let diagnostic: serde_json::Value = serde_json::from_str(&run.err).unwrap();
    assert_eq!(diagnostic["code"], "internal");
    assert_eq!(diagnostic["message"], "Integer exceeds 64-bit range");

    let human = scan("individual", &["--batch"]);
    assert_eq!((human.status, human.err.as_str()), (1, ""));
    assert!(
        human
            .out
            .lines()
            .any(|line| line.trim().starts_with("Input tokens")
                && line.ends_with("36,893,488,147,419,103,230")),
        "{}",
        human.out
    );

    let files = scan("files", &[]);
    assert_eq!(files.status, 2);
    assert_eq!(
        files.err,
        "quarry: error[internal]: Failed to format scan results: Model usage total for alias \"j\" exceeds the maximum unsigned 64-bit count for input_tokens\n"
    );
    assert!(!files.out.contains("Scan Summary"));
}

/// A loopback server that answers every request with HTTP 401, as a provider rejects a bad
/// key; its address, for an `openai_compatible` endpoint.
fn rejecting_server() -> String {
    use std::io::{BufRead, BufReader, Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback port");
    let address = listener.local_addr().expect("its address");
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut reader = BufReader::new(stream.try_clone().expect("a stream"));
            let mut length = 0;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap_or(0);
                }
            }
            let mut body = vec![0; length];
            let _ = reader.read_exact(&mut body);
            let reply = r#"{"error": {"message": "Incorrect API key provided", "type": "invalid_request_error"}}"#;
            let _ = write!(
                stream,
                "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                reply.len()
            );
        }
    });
    format!("http://{address}/v1")
}

/// A pack of a composed rule `S`, which matches `attack.json` and `batch.json`, and a rule
/// `J`, whose model call the provider rejects: its folder and configuration file.
fn rejected_pack() -> (Folder, String) {
    let pack = "private rule \"Flag\"\nmetadata:\n    category = \"flag\"\ncondition: user_said(\"attack\")\n\nrule \"S\"\nimports:\n    flag = category \"flag\"\ncondition: any of (flag)\n";
    let judge = "rule \"J\"\ncondition: model(\"j\").complete(messages).content = \"x\"\n";
    let dir = folder(
        "rejected",
        &[
            ("s.rule", pack),
            ("j.rule", judge),
            (
                "attack.json",
                r#"{"messages": [{"role": "user", "content": "attack"}]}"#,
            ),
            (
                "batch.json",
                r#"[{"messages": [{"role": "user", "content": "attack"}]}]"#,
            ),
        ],
    );
    let path = dir.join("config.yaml");
    std::fs::write(
        &path,
        format!(
            "config_version: 3\nrules:\n  - {}\n  - {}\nmodels:\n  j:\n    adapter: openai_compatible\n    model: rejected\n    endpoint: \"{}\"\n",
            dir.join("s.rule").display(),
            dir.join("j.rule").display(),
            rejecting_server()
        ),
    )
    .expect("a written config");
    (dir, path.display().to_string())
}

/// A rule whose model call the provider rejects is reported with its type and message in
/// every format, and a composed rule's members found true are its `matched_children`
/// (error strategy fix 5: the human report's `R (<type>): <message>` lines, and the type
/// fields and children `ScanResult.to_dict()` holds in JSON and CSV).
#[test]
fn a_failed_rule_reports_its_type_and_message_in_every_format() {
    let (dir, config) = rejected_pack();
    let target = dir.join("attack.json").display().to_string();
    let scan = |format: &str| {
        let run = quarry(&["scan", "-c", &config, "-t", &target, "-o", format]);
        assert_eq!(run.status, 2, "{}{}", run.out, run.err);
        run.out
    };
    let message = "Inference model 'j' was rejected by the provider (HTTP 401): the server's \
                   credentials are missing, expired, invalid, or not allowed to use this model";

    let human = scan("human");
    let report = human
        .split_once("[INCOMPLETE]")
        .map(|(_, report)| report)
        .expect("an incomplete file");
    assert_eq!(
        report.trim_end(),
        format!(
            " {target}\n  - J (authentication): {message}\n  Partial matches (not an \
             authoritative decision): S"
        )
    );

    let text = scan("json");
    // Error and completion fields appear in this order.
    let places: Vec<Option<usize>> = [
        "evaluation_warnings",
        "error_code",
        "evaluation_error_types",
        "failure_types",
        "scan_error_type",
        "model_usage",
    ]
    .iter()
    .map(|key| text.find(&format!("\"{key}\":")))
    .collect();
    assert!(
        places.iter().all(Option::is_some) && places.is_sorted(),
        "{text}"
    );
    let json: serde_json::Value = serde_json::from_str(&text).expect("JSON output");
    let result = &json[0];
    assert_eq!(
        result["evaluation_errors"],
        serde_json::json!({"J": message})
    );
    assert_eq!(
        result["evaluation_error_types"],
        serde_json::json!({"J": "authentication"})
    );
    assert_eq!(
        result["failure_types"],
        serde_json::json!({"J": "authentication"})
    );
    assert_eq!(result["error_code"], serde_json::Value::Null);
    assert_eq!(result["scan_error_type"], serde_json::Value::Null);
    let children = serde_json::json!({"S": [{"rule": "Flag", "group": "flag", "metadata": {}}]});
    assert_eq!(result["matched_children"], children);

    // A batch labels each conversation's children and types.
    let batch = dir.join("batch.json").display().to_string();
    let run = quarry(&["scan", "-c", &config, "-t", &batch, "--batch", "-o", "json"]);
    let json: serde_json::Value = serde_json::from_str(&run.out).expect("JSON output");
    assert_eq!(
        (
            &json[0]["matched_children"]["conv_1:S"],
            &json[0]["failure_types"]
        ),
        (
            &children["S"],
            &serde_json::json!({"conv_1:J": "authentication"})
        )
    );

    let csv = scan("csv");
    let mut lines = csv.lines();
    assert!(
        lines.next().is_some_and(|header| header.ends_with(
            ",matched,error_code,evaluation_error_types,failure_types,scan_error_type,matched_children"
        )),
        "{csv}"
    );
    let row = lines.next().expect("the match's row");
    assert!(
        row.ends_with(
            r#",true,,"{""J"":""authentication""}","{""J"":""authentication""}",,"{""S"":[{""rule"":""Flag"",""group"":""flag"",""metadata"":{}}]}""#
        ),
        "{row}"
    );
}

/// The scans of a tree whose `rules/locked`, `t/locked` and `locked.json` have mode 000, with
/// a rule link `linked/gone.rule` that leads nowhere and a directory `t/x.json`: each run
/// `scan -c <config naming rules> -t <target> -o json [--recursive]`, then the tree's
/// path. `None` when this user reads a mode-000 directory (root).
#[cfg(unix)]
fn locked_scans(name: &str, runs: &[(&str, &str, bool)]) -> Option<(Vec<Run>, Folder)> {
    use std::os::unix::fs::PermissionsExt;
    let chmod = |path: &Path, mode: u32| {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
            .expect("a mode change");
    };
    let hello = r#"{"messages": [{"role": "user", "content": "hello"}]}"#;
    let dir = folder(
        name,
        &[
            ("rules/greet.rule", GREET),
            ("rules/locked/more.rule", GREET),
            ("linked/greet.rule", GREET),
            ("t/a.json", hello),
            ("t/locked/b.json", hello),
            ("t/x.json/c.txt", ""),
            ("locked.json", hello),
        ],
    );
    std::os::unix::fs::symlink(dir.join("missing.rule"), dir.join("linked/gone.rule"))
        .expect("a symlink");
    let locked = ["rules/locked", "t/locked", "locked.json"];
    for path in locked {
        chmod(&dir.join(path), 0o000);
    }
    let blocks = std::fs::read_dir(dir.join("t/locked")).is_err();
    let runs = runs
        .iter()
        .filter(|_| blocks)
        .map(|(rules, target, recursive)| {
            let config = dir.join("config.yaml");
            std::fs::write(
                &config,
                format!(
                    "config_version: 3\nrules:\n  - {}\n",
                    dir.join(rules).display()
                ),
            )
            .expect("a written config");
            let (config, target) = (
                config.display().to_string(),
                dir.join(target).display().to_string(),
            );
            let mut args = vec!["scan", "-c", &config, "-t", &target, "-o", "json"];
            if *recursive {
                args.push("--recursive");
            }
            quarry(&args)
        })
        .collect();
    for path in locked {
        chmod(&dir.join(path), 0o755);
    }
    if !blocks {
        eprintln!("skipped: a mode-000 directory is readable by this user (root)");
        return None;
    }
    Some((runs, dir))
}

#[cfg(unix)]
#[test]
fn rule_discovery_skips_unavailable_entries_and_target_discovery_reports_them() {
    let Some((runs, dir)) = locked_scans(
        "unreadable-directory",
        &[
            ("rules", "t/a.json", true),
            ("linked", "t/a.json", false),
            ("rules/greet.rule", "t", true),
        ],
    ) else {
        return;
    };
    for run in &runs[..2] {
        assert_eq!(run.status, 1, "{}", run.err);
        let results: serde_json::Value = serde_json::from_str(&run.out).expect("JSON output");
        assert_eq!(
            (
                &results[0]["completion_state"],
                &results[0]["matches"][0]["rule"]
            ),
            (&serde_json::json!("complete"), &serde_json::json!("Greet"))
        );
    }
    let run = &runs[2];
    assert_eq!((run.status, run.out.as_str()), (2, ""), "{}", run.err);
    let locked = dir.join("t/locked").display().to_string();
    let diagnostic: serde_json::Value = serde_json::from_str(&run.err).unwrap();
    assert_eq!(diagnostic["code"], "file_read");
    assert_eq!(
        diagnostic["message"],
        format!("Cannot read directory: [Errno 13] Permission denied: '{locked}'")
    );
}

#[cfg(unix)]
#[test]
fn an_unreadable_target_file_is_an_incomplete_scan_naming_it() {
    let Some((runs, dir)) = locked_scans(
        "unreadable-file",
        &[
            ("rules/greet.rule", "locked.json", false),
            ("rules/greet.rule", "t", false),
        ],
    ) else {
        return;
    };
    let at = |path: &str| dir.join(path).display().to_string();
    // An unreadable target and a directory listed as `x.json` give Python's OSError
    // result without attempting to parse JSON.
    assert_eq!(
        (runs[0].status, runs[1].status),
        (2, 2),
        "{}{}",
        runs[0].err,
        runs[1].err
    );
    let file: serde_json::Value = serde_json::from_str(&runs[0].out).expect("JSON");
    let listed: serde_json::Value = serde_json::from_str(&runs[1].out).expect("JSON");
    assert_eq!(listed[0]["completion_state"], "complete");
    for (result, path, reason) in [
        (&file[0], "locked.json", "[Errno 13] Permission denied"),
        (&listed[1], "t/x.json", "[Errno 21] Is a directory"),
    ] {
        let reason = format!("{reason}: '{}'", at(path));
        assert_eq!(
            [
                &result["completion_state"],
                &result["error_code"],
                &result["validation_error"],
                &result["error"],
            ],
            [
                &serde_json::json!("incomplete"),
                &serde_json::json!("file_read"),
                &serde_json::Value::Null,
                &serde_json::json!(reason),
            ],
        );
    }
}

#[test]
fn a_bare_command_prints_the_help_and_exits_two() {
    let run = quarry(&[]);
    assert_eq!(run.status, 2);
    assert!(run.out.contains("scan"), "{}", run.out);
}

const SCAN_USAGE: &str = concat!(
    "usage: quarry scan [-h] -c CONFIG -t TARGET [--recursive]\n",
    "                   [-o {human,json,csv}] [--output OUTPUT] [-v]\n",
    "                   [--show-timing] [--validate-only]\n",
    "                   [--explain [{full,support}]] [--no-limits] [--batch]\n",
);
const HASH_USAGE: &str = "usage: quarry hash [-h] [-c CONFIG] [--recursive] [paths ...]\n";

#[test]
fn malformed_help_flags_report_full_usage_and_the_original_value() {
    for (command, usage, flag, diagnostic) in [
        (
            "scan",
            SCAN_USAGE,
            "-h=x",
            "argument -h/--help: ignored explicit argument 'x'",
        ),
        (
            "scan",
            SCAN_USAGE,
            "-hv=x",
            "argument -v/--verbose: ignored explicit argument 'x'",
        ),
        (
            "scan",
            SCAN_USAGE,
            "-hc",
            "argument -c/--config: expected one argument",
        ),
        (
            "scan",
            SCAN_USAGE,
            "--help=it's",
            r#"argument -h/--help: ignored explicit argument "it's""#,
        ),
        (
            "hash",
            HASH_USAGE,
            "--=x",
            "ambiguous option: --=x could match --help, --config, --recursive",
        ),
        (
            "hash",
            HASH_USAGE,
            "--help=\\path\n",
            r"argument -h/--help: ignored explicit argument '\\path\n'",
        ),
        (
            "check",
            "usage: quarry check [-h] -c CONFIG [--recursive]\n",
            "-h=",
            "argument -h/--help: ignored explicit argument ''",
        ),
        (
            "compile",
            "usage: quarry compile [-h] -c CONFIG [--recursive] [-o OUTPUT]\n",
            "--hel=x",
            "argument -h/--help: ignored explicit argument 'x'",
        ),
        (
            "spec",
            "usage: quarry spec [-h] [-o PATH] [--check]\n",
            "-h=x",
            "argument -h/--help: ignored explicit argument 'x'",
        ),
    ] {
        let run = quarry(&[command, flag]);
        let expected = format!("{usage}quarry: error[invalid_input]: {diagnostic}\n");
        assert_eq!(
            (run.status, run.out.as_str(), run.err),
            (2, "", expected),
            "{command} {flag:?}"
        );
    }
}

#[test]
fn a_commands_help_lists_its_operands_and_options_and_exits_zero() {
    let expected = [
        SCAN_USAGE,
        "\n\
         Scan conversations with rules\n\
         \n\
         options:\n  \
         -h, --help            show this help message and exit\n  \
         -c CONFIG, --config CONFIG\n                        \
         Path to YAML configuration file (controls rules, models, timeouts, and limits)\n  \
         -t TARGET, --target TARGET\n                        \
         Target JSON file or directory to scan\n  \
         --recursive           Recursively scan directories\n  \
         -o {human,json,csv}, --output-format {human,json,csv}\n                        \
         Output format (default: human)\n  \
         --output OUTPUT       Write json or csv results to the specified file instead of stdout\n  \
         -v, --verbose         Verbose output\n  \
         --show-timing         Show per-rule execution timing\n  \
         --validate-only       Deprecated: run `check` instead\n  \
         --explain [{full,support}]\n                        \
         Explain every rule's atoms (full, the default), or only each match's minimal support \
         (support)\n  \
         --no-limits           Disable safety limits (for testing)\n  \
         --batch               Process JSON files as arrays of conversations (one conversation \
         per array element)\n",
    ].concat();
    for flag in ["--help", "--he", "-hx", "-vh", "-hv"] {
        let run = quarry(&["scan", flag]);
        assert_eq!(
            (run.status, run.out.as_str(), run.err.as_str()),
            (0, expected.as_str(), ""),
            "{flag}"
        );
    }
    for command in ["hash", "check", "compile", "spec"] {
        let canonical = quarry(&[command, "--help"]);
        assert_eq!((canonical.status, canonical.err.as_str()), (0, ""));
        assert!(
            canonical
                .out
                .starts_with(&format!("usage: quarry {command} "))
        );
        let short = quarry(&[command, "-hh"]);
        assert_eq!(
            (short.status, short.out, short.err.as_str()),
            (0, canonical.out, ""),
            "{command}"
        );
    }
    let run = quarry(&["--help"]);
    assert_eq!(run.status, 0, "{}", run.err);
    assert!(
        run.out.starts_with(
            "usage: quarry [-h] {scan,check,compile,hash,spec} ...\n\npositional arguments:\n  \
             {scan,check,compile,hash,spec}\n                        Available commands\n    \
             scan                Scan conversations with rules\n"
        ),
        "{}",
        run.out
    );
    assert!(
        run.out
            .contains("\nExamples:\n  # Scan conversations with rules\n")
    );
}

#[test]
fn check_warns_on_a_paid_check_read_in_both_polarities() {
    let rule = "rule \"Both\"\ncondition:\n    model(\"m\").score(messages, \"x\") > 0.8 or \
                (user_said(\"hi\") and model(\"m\").score(messages, \"x\") < 0.2)\n";
    let dir = folder("polarity", &[("both.rule", rule)]);
    let path = dir.join("config.yaml");
    std::fs::write(
        &path,
        format!(
            "config_version: 3\nrules:\n  - {}\nmodels:\n  m:\n    model: openai/gpt-4o-mini\n    \
             score:\n      input: {{builder: constitution, boundary_seed: 7}}\n      output: \
             {{answer_tokens: {{negative: \"0\", positive: \"1\"}}}}\n",
            dir.join("both.rule").display()
        ),
    )
    .expect("a written config");
    let run = quarry(&["check", "-c", &path.display().to_string()]);
    assert_eq!(run.status, 0, "{}", run.err);
    assert!(
        run.out
            .contains("Total warnings: 1\nNo blocking warnings\n"),
        "{}",
        run.out
    );
    assert!(run.out.contains(
        "  [MEDIUM] Both: Rule 'Both' reads the paid check `model(\"m\").score(messages, \"x\")` in \
         both polarities: `model(\"m\").score(messages, \"x\") > 0.8` and \
         `model(\"m\").score(messages, \"x\") < 0.2`. -> Test the check's value in one direction \
         only; a failed check in a rule that reads it both ways can leave the verdict unknown when \
         every value of the check gives one verdict.\n"
    ));
}

/// The source graph of a rule whose condition writes most kinds of authored node.
fn source_graph_of_one_rule() -> serde_json::Value {
    use quarry::config::Configuration;
    use quarry::config::yaml::read_bytes;
    use quarry::load::{Profile, Source, Version};
    use quarry::program::Program;

    let text = "rule \"G\"\ncondition:\n    (user_said(\"a\") before(within:3) user_said(\"b\")) or \
                (not user_said(\"c\") and len([m for m in user_messages if m.content ~ \"x\"]) >= 2) \
                or any m in user_messages where m.role in [\"user\", \"tool\"] and m.content \
                contains \"d\" and messages[-1].role == \"user\" and len(user_messages) >= \
                (1 if user_said(\"e\") else -2.5)\n";
    let sources = [Source {
        name: "inline:0".to_owned(),
        text: text.to_owned(),
    }];
    let document = read_bytes(b"config_version: 3\n")
        .expect("YAML")
        .expect("a document");
    let config = Configuration::from_mapping(&document, Path::new("."), false)
        .expect("the configuration loads");
    let program = Program::load_with(
        &config,
        quarry::program::Input::Check(&sources),
        Version::parse("2.0.0a1").expect("a version"),
        Profile::Any,
        &|alias, _| panic!("no model is configured, {alias} is"),
        &quarry::program::Extensions::default(),
        &|_, _| None,
    )
    .expect("the rule loads");
    let graph = program.source_graphs().unwrap().remove(0);
    let graph = serde_json::to_value(graph).unwrap();
    assert_eq!(
        graph["graph_id"],
        format!(
            "G:{}",
            program.identity(program.rules[0].index).compiled_sha256
        )
    );
    graph
}

/// The node types and attributes of [`source_graph_of_one_rule`]'s graph, in preorder.
fn authored_nodes_in_preorder() -> Vec<(&'static str, serde_json::Value)> {
    use serde_json::json;

    vec![
        ("BinaryOp", json!({"operator": "or"})),
        ("FlowOp", json!({"operator": "before", "max_distance": 3})),
        ("FunctionCall", json!({"name": "user_said"})),
        ("Literal", json!({"value": "a"})),
        ("FunctionCall", json!({"name": "user_said"})),
        ("Literal", json!({"value": "b"})),
        ("BinaryOp", json!({"operator": "and"})),
        ("UnaryOp", json!({"operator": "not"})),
        ("FunctionCall", json!({"name": "user_said"})),
        ("Literal", json!({"value": "c"})),
        ("BinaryOp", json!({"operator": ">="})),
        ("FunctionCall", json!({"name": "len"})),
        ("FilterComprehension", json!({"variable": "m"})),
        ("Identifier", json!({"name": "user_messages"})),
        ("BinaryOp", json!({"operator": "~"})),
        ("FieldAccess", json!({"fields": [".content"]})),
        ("Identifier", json!({"name": "m"})),
        ("Literal", json!({"value": "x"})),
        ("Literal", json!({"value": 2})),
        ("AnyComprehension", json!({"variable": "m"})),
        ("Identifier", json!({"name": "user_messages"})),
        ("BinaryOp", json!({"operator": "and"})),
        ("BinaryOp", json!({"operator": "in"})),
        ("FieldAccess", json!({"fields": [".role"]})),
        ("Identifier", json!({"name": "m"})),
        ("Literal", json!({"value": ["user", "tool"]})),
        ("BinaryOp", json!({"operator": "contains"})),
        ("FieldAccess", json!({"fields": [".content"]})),
        ("Identifier", json!({"name": "m"})),
        ("Literal", json!({"value": "d"})),
        ("BinaryOp", json!({"operator": "=="})),
        ("FieldAccess", json!({"fields": ["[-1]", ".role"]})),
        ("Identifier", json!({"name": "messages"})),
        ("Literal", json!({"value": "user"})),
        ("BinaryOp", json!({"operator": ">="})),
        ("FunctionCall", json!({"name": "len"})),
        ("Identifier", json!({"name": "user_messages"})),
        ("Conditional", json!({})),
        ("Literal", json!({"value": 1})),
        ("FunctionCall", json!({"name": "user_said"})),
        ("Literal", json!({"value": "e"})),
        ("Literal", json!({"value": -2.5})),
    ]
}

#[test]
fn a_rules_source_graph_numbers_its_authored_nodes_in_preorder() {
    use serde_json::json;

    let graph = source_graph_of_one_rule();

    assert_eq!(
        [
            &graph["schema_version"],
            &graph["representation"],
            &graph["rule_name"],
            &graph["root"]
        ],
        [&json!(1), &json!("source_ast"), &json!("G"), &json!("n0")]
    );
    let nodes = graph["nodes"].as_array().expect("nodes");
    let shapes: Vec<(String, &str, &serde_json::Value)> = nodes
        .iter()
        .map(|node| {
            (
                node["id"].as_str().expect("an id").to_owned(),
                node["node_type"].as_str().expect("a type"),
                &node["attributes"],
            )
        })
        .collect();
    let expected = authored_nodes_in_preorder();
    let expected: Vec<(String, &str, &serde_json::Value)> = expected
        .iter()
        .enumerate()
        .map(|(at, (kind, attributes))| (format!("n{at}"), *kind, attributes))
        .collect();
    assert_eq!(shapes, expected);
    assert_eq!(
        nodes[1]["label"],
        "(user_said(\"a\") before(within:3) user_said(\"b\"))"
    );

    // Each of the eight checks is its own node's one atom and state; the root's subtree holds
    // all eight, and a comprehension owns none of its own.
    let atoms = |node: &serde_json::Value, field: &str| -> Vec<String> {
        node[field]
            .as_array()
            .expect("atom IDs")
            .iter()
            .map(|id| id.as_str().expect("an atom ID").to_owned())
            .collect()
    };
    let checks: Vec<usize> = (0..nodes.len())
        .filter(|at| !atoms(&nodes[*at], "atom_ids").is_empty())
        .collect();
    assert_eq!(checks, [2, 4, 8, 10, 22, 26, 30, 34]);
    for at in &checks {
        let own = atoms(&nodes[*at], "atom_ids");
        assert_eq!(own.len(), 1);
        assert_eq!(nodes[*at]["state_atom_id"], json!(own[0]));
    }
    let mut every: Vec<String> = checks
        .iter()
        .flat_map(|at| atoms(&nodes[*at], "atom_ids"))
        .collect();
    every.sort();
    assert_eq!(atoms(&nodes[0], "subtree_atom_ids"), every);
    assert_eq!(nodes[19]["state_atom_id"], serde_json::Value::Null);

    let edges: Vec<(&str, &str, &str)> = graph["edges"]
        .as_array()
        .expect("edges")
        .iter()
        .map(|edge| {
            (
                edge["source"].as_str().expect("a source"),
                edge["target"].as_str().expect("a target"),
                edge["role"].as_str().expect("a role"),
            )
        })
        .collect();
    assert_eq!(edges.len(), nodes.len() - 1);
    for edge in [
        ("n1", "n2", "left"),
        ("n1", "n4", "right"),
        ("n0", "n19", "operands[2]"),
        ("n12", "n13", "collection"),
        ("n12", "n14", "condition"),
        ("n15", "n16", "base"),
        ("n37", "n38", "then"),
        ("n37", "n39", "condition"),
        ("n37", "n41", "otherwise"),
    ] {
        assert!(edges.contains(&edge), "{edge:?} in {edges:?}");
    }
}

#[cfg(unix)]
#[test]
fn the_quarry_binary_refuses_an_argument_that_is_not_utf8_and_prints_its_version() {
    use std::os::unix::ffi::OsStrExt;

    let quarry = || std::process::Command::new(env!("CARGO_BIN_EXE_quarry"));
    let refused = quarry()
        .arg(std::ffi::OsStr::from_bytes(b"x\xff"))
        .output()
        .expect("the binary runs");
    assert_eq!(refused.status.code(), Some(2));
    assert_eq!(String::from_utf8_lossy(&refused.stdout), "");
    assert_eq!(
        String::from_utf8(refused.stderr).expect("UTF-8"),
        "quarry: error[invalid_input]: Argument is not valid UTF-8\n"
    );
    let version = quarry().arg("--version").output().expect("the binary runs");
    assert_eq!(version.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(version.stdout).expect("UTF-8"),
        format!(
            "quarry {}\n",
            env!("CARGO_PKG_VERSION").replace("-alpha.", "a")
        )
    );
}

/// `python` with every field a `ScanResult` can fill filled in.
fn filled(python: &serde_json::Value) -> serde_json::Value {
    use serde_json::json;

    let mut full = python.clone();
    for (field, value) in [
        ("rule_matches", json!(["Greet", "Judge"])),
        ("evaluation_errors", json!({"Slow": "rule timed out"})),
        ("evaluation_error_types", json!({"Slow": "rule_timeout"})),
        ("evaluation_warnings", json!(["a warning"])),
        ("timed_out_rules", json!(["Slow"])),
        ("skipped_rules", json!(["Skipped"])),
        ("rule_timings", json!({"Greet": 0.25, "Judge": 0.5})),
        (
            "model_usage",
            json!({"m": {"calls": 2, "input_tokens": 30, "output_tokens": 4}}),
        ),
        ("models_called", json!(["m"])),
        (
            "explanations",
            json!([{"rule_name": "Greet", "matched": true}]),
        ),
    ] {
        full[field] = value;
    }
    full
}

#[test]
fn a_python_scan_result_is_reported_as_quarry_scan_reports_its_own() {
    use serde_json::json;

    let dir = folder(
        "python-report",
        &[
            ("greet.rule", GREET),
            (
                "hello.json",
                r#"{"messages": [{"role": "user", "content": "hello"}]}"#,
            ),
        ],
    );
    let config = config(&dir, &["greet.rule"]);
    let target = dir.join("hello.json").display().to_string();
    let scanned = quarry(&["scan", "-c", &config, "-t", &target, "-o", "json"]);
    assert_eq!(scanned.status, 1, "{}", scanned.err);
    let scanned: serde_json::Value = serde_json::from_str(&scanned.out).expect("JSON output");

    // The expected scan result follows the Python `ScanResult` shape.
    let python = json!({
        "file": target,
        "rule_matches": ["Greet"],
        "scan_time": scanned[0]["scan_time"],
        "error": null,
        "validation_error": null,
        "error_code": null,
        "evaluation_errors": {},
        "evaluation_error_types": {},
        "evaluation_warnings": [],
        "timed_out_rules": [],
        "skipped_rules": [],
        "matched_children": {},
        "rule_timings": scanned[0]["timings"]["rules"],
        "outputs": {},
        "model_usage": {},
        "models_called": [],
        "explanations": [],
    });
    let reported = quarry::program::command::format_report(
        &format!("[{python}]"),
        "json",
        &[],
        1,
        false,
        false,
    )
    .expect("a report");
    let reported: serde_json::Value = serde_json::from_str(&reported).expect("JSON");
    assert_eq!(reported, scanned);

    // Every field a ScanResult can fill reaches the human report.
    let full = filled(&python);
    let human =
        quarry::program::command::format_report(&format!("[{full}]"), "human", &[], 3, true, true)
            .expect("a report");
    assert!(
        human.starts_with(
            "\nScan Summary\n  Total rules:              3\n  Files scanned:            1\n  \
             Files with matches:       1\n  Total rule matches:       2\n  \
             Invalid/incomplete files: 1\n"
        ),
        "{human}"
    );
    for line in [
        "  Requests sent                                    2\n",
        "  Input tokens                                    30\n",
        "  Output tokens                                    4\n",
        "  Models called: m\n",
        "  Judge                                   500.00     500.00       1  ",
        "  Greet                                   250.00     250.00       1  ",
    ] {
        assert!(human.contains(line), "{line:?} in {human}");
    }
    assert!(human.ends_with(&format!(
        "[INCOMPLETE] {target}\n  - Slow (rule_timeout): rule timed out\n  - rules timed out: \
         Slow\n  - rules skipped: Skipped\n  - evaluation was \
         limited\n  Partial matches (not an authoritative decision): Greet, Judge\n\n"
    )));
    let csv =
        quarry::program::command::format_report(&format!("[{full}]"), "csv", &[], 3, false, true)
            .expect("a report");
    let rows: Vec<&str> = csv.lines().collect();
    assert_eq!(rows.len(), 3, "{csv}");
    assert_eq!(
        rows[0],
        concat!(
            "file,rule,scan_time,error,captures,output,completion_state,validation_error,",
            "evaluation_errors,timed_out_rules,skipped_rules,evaluation_warnings,matched,",
            "error_code,evaluation_error_types,failure_types,scan_error_type,matched_children"
        )
    );
    assert!(rows[1].starts_with(&format!("{target},Greet,")));
    assert!(rows[2].starts_with(&format!("{target},Judge,")));
    for row in &rows[1..] {
        assert!(row.contains(",incomplete,,\"{\"\"Slow\"\":\"\"rule timed out\"\"}\","));
        assert!(row.ends_with(
            ",\"{\"\"Slow\"\":\"\"rule_timeout\"\",\"\"Skipped\"\":\"\"rule_skipped\"\"}\",,"
        ));
    }

    assert_eq!(
        quarry::program::command::format_report(&format!("[{full}]"), "xml", &[], 1, false, false),
        Err("unknown output format \"xml\"; use human, json or csv".to_owned())
    );
}
