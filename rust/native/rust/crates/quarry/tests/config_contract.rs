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

//! The configuration contract's text cases, S-G-56 to S-G-67, through `Configuration::from_yaml`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use quarry::config::{Configuration, ConfigurationError, LoadFailure, ModelConfig};
use serde_json::json;

/// A configuration file with `text`, in the test target's own directory.
fn file(text: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("config_contract");
    std::fs::create_dir_all(&dir).expect("a directory");
    let path = dir.join(format!("{}.yaml", NEXT.fetch_add(1, Ordering::Relaxed)));
    std::fs::write(&path, text).expect("written");
    path
}

fn load(text: &str) -> Result<Configuration, ConfigurationError> {
    match Configuration::from_yaml(&file(text)) {
        Ok(config) => Ok(config),
        Err(LoadFailure::Configuration(error)) => Err(error),
        Err(LoadFailure::NotFound(path)) => panic!("{} not found", path.display()),
        Err(LoadFailure::Read(error)) => panic!("fixture read: {error}"),
    }
}

fn fails(text: &str) -> ConfigurationError {
    load(text).expect_err("the configuration fails")
}

fn base(extra: &str) -> String {
    format!("config_version: 3\nrules: [hi.rule]\n{extra}")
}

fn model<'a>(config: &'a Configuration, name: &str) -> &'a ModelConfig {
    &config.models[name]
}

#[test]
fn operation_cost_errors_name_the_written_key() {
    for (costs, field) in [
        ("{cpu_default: 1}", "cpu_default"),
        (
            "{operations: {model.unknown: 1}}",
            "operations.model.unknown",
        ),
        ("{models: {missing: 1}}", "models.missing"),
        ("{models: {cls: {cost: 1}}}", "models.cls"),
        ("{pass_rates: {cls: 1.1}}", "pass_rates.cls"),
        (
            "{operations: {tokens.local: true}}",
            "operations.tokens.local",
        ),
    ] {
        let text = format!("models: {{cls: {{model: m}}}}\nschedule: {{costs: {costs}}}\n");
        assert_eq!(
            fails(&base(&text)).field,
            Some(format!("schedule.costs.{field}"))
        );
    }
}

#[test]
fn schedule_applies_to_the_engine() {
    let config = load(&base(
        "schedule: {mode: aggressive, window: 3, balanced_cutoff_ms: 25}\n",
    ))
    .unwrap();
    assert_eq!(
        config.schedule().mode,
        quarry::services::effect::Mode::Aggressive
    );
    assert_eq!(config.schedule().window, 3);
    assert!((config.schedule().balanced_cutoff_ms - 25.0).abs() < f64::EPSILON);
}

#[test]
fn retry_settings_fail_at_the_written_field() {
    for (retries, field) in [
        ("{default: {max_attempts: 0}}", "default.max_attempts"),
        (
            "{default: {min_delay_seconds: 0}}",
            "default.min_delay_seconds",
        ),
        (
            "{default: {min_delay_seconds: 1e-30}}",
            "default.min_delay_seconds",
        ),
        (
            "{default: {max_delay_seconds: -1}}",
            "default.max_delay_seconds",
        ),
        (
            "{judge: {max_delay_seconds: 0.1}}",
            "judge.max_delay_seconds",
        ),
        (
            "{judge: {budget_window_seconds: 61}}",
            "judge.budget_window_seconds",
        ),
        (
            "{judge: {budget_min_per_second: 2147483647}}",
            "judge.budget_min_per_second",
        ),
        (
            "{judge: {budget_retry_ratio: 1.1}}",
            "judge.budget_retry_ratio",
        ),
        (
            "{judge: {budget_retry_ratio: -0.1}}",
            "judge.budget_retry_ratio",
        ),
        ("{judge: {attempts: 5}}", "judge.attempts"),
        ("{mock/judge: {max_attempts: 5}}", "mock/judge"),
    ] {
        let text = format!("models: {{judge: {{model: mock/judge}}}}\nretries: {retries}\n");
        assert_eq!(fails(&base(&text)).field, Some(format!("retries.{field}")));
    }
}

#[test]
fn schedule_rejects_removed_alias_and_top_level_settings() {
    for (text, field) in [
        ("schedule: {mode: fast}\n", "schedule.mode"),
        ("schedule: {window: 0}\n", "schedule.window"),
        (
            "schedule: {speculative_ms: 25}\n",
            "schedule.speculative_ms",
        ),
        (
            "models: {cls: {model: m, model_calls: {schedule: {window: 2}}}}\n",
            "models.cls.model_calls",
        ),
    ] {
        assert_eq!(fails(&base(text)).field.as_deref(), Some(field));
    }
}

#[test]
fn s_g_56_loading_errors_name_their_field() {
    let error = fails(&base("foo: 1\n"));
    assert_eq!(error.message, "Configuration has unknown field: 'foo'");
    assert_eq!(
        error.details(),
        json!({"code": "configuration", "field": "foo"})
    );
    assert!(
        fails("")
            .message
            .starts_with("Empty or invalid YAML config: ")
    );
    assert_eq!(
        fails("config_version: 3\n").message,
        "Config must specify at least one Quarry rule path in 'rules' field"
    );
    assert!(
        fails("- a\n")
            .message
            .starts_with("Config must be a mapping: ")
    );
    assert!(matches!(
        Configuration::from_yaml(&PathBuf::from("/nonexistent/quarry.yaml")),
        Err(LoadFailure::NotFound(_))
    ));
}

#[test]
fn s_g_56_every_wrong_type_is_reported_at_once() {
    let error = fails(
        "config_version: 3\nrules: [hi.rule]\nlimits:\n  max_total_bytes: 50_000_000\n  \
         enforce: yes\n  rule_timeout_seconds: \"5\"\n",
    );
    assert!(
        error.message.contains("has 3 values to fix:"),
        "{}",
        error.message
    );
    let details = error.details();
    assert_eq!(details["field"], json!(null));
    assert_eq!(
        details["errors"],
        json!([
            {"field": "limits.max_total_bytes", "line": 4, "column": 20,
             "message": "max_total_bytes must be a non-negative integer, got '50_000_000'"},
            {"field": "limits.enforce", "line": 5, "column": 12,
             "message": "enforce must be true or false, got 'yes'"},
            {"field": "limits.rule_timeout_seconds", "line": 6, "column": 25,
             "message": "rule_timeout_seconds must be a number, got '5'"}
        ])
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one assertion per case line of S-G-57"
)]
fn s_g_57_plain_yaml_1_2() {
    let limit = |line: &str| load(&base(&format!("limits:\n  {line}\n")));
    let error = limit("max_total_bytes: 50_000_000").unwrap_err();
    assert_eq!(error.errors[0].field, "limits.max_total_bytes");
    assert_eq!((error.errors[0].line, error.errors[0].column), (4, 20));
    assert_eq!(
        limit("max_model_calls: 017")
            .unwrap()
            .limits
            .max_model_calls,
        17
    );
    assert_eq!(
        limit("max_model_calls: 0o17")
            .unwrap()
            .limits
            .max_model_calls,
        15
    );
    assert_eq!(
        limit("max_model_calls: 1:30").unwrap_err().message,
        "max_model_calls must be a non-negative integer, got '1:30'"
    );
    assert_eq!(
        limit("enforce: yes").unwrap_err().message,
        "enforce must be true or false, got 'yes'"
    );
    assert_eq!(
        limit("rule_timeout_seconds: 1e3")
            .unwrap()
            .limits
            .rule_timeout,
        Some(1000.0)
    );
    assert_eq!(
        limit("max_model_calls: 15").unwrap().limits.max_model_calls,
        15
    );
    assert_eq!(
        limit("rule_timeout_seconds: 1000.0")
            .unwrap()
            .limits
            .rule_timeout,
        Some(1000.0)
    );
    assert_eq!(
        limit("enforce: y").unwrap_err().message,
        "enforce must be true or false, got 'y'"
    );
    // A value's error names its dotted field, a list item by index, in the text and the field.
    let error = limit("rule_timeout_seconds: .inf").unwrap_err();
    assert!(
        error
            .message
            .ends_with("line 4 column 25, limits.rule_timeout_seconds: .inf is not a finite number; configuration numbers are finite"),
        "{}",
        error.message
    );
    assert_eq!(error.field.as_deref(), Some("limits.rule_timeout_seconds"));
    let error = load(&base("models:\n  j:\n    weights: [1, -.inf]\n")).unwrap_err();
    assert_eq!(
        error.field.as_deref(),
        Some("models.j.weights.1"),
        "{}",
        error.message
    );
    assert!(
        limit("max_model_calls: !!str 5")
            .unwrap_err()
            .message
            .contains("tags are not supported")
    );
    assert!(
        fails(&base("rules: [hi.rule]\n"))
            .message
            .contains("repeated key \"rules\"")
    );
    assert!(
        fails(&base("---\na: 1\n"))
            .message
            .contains("more than one document")
    );
    assert!(
        fails(&base(
            "model_templates:\n  t: &b {model: m}\nmodels:\n  a: {<<: *b}\n"
        ))
        .message
        .contains("merge keys")
    );
    let error = fails("%YAML 1.1\n---\nconfig_version: 3\nrules: [hi.rule]\n");
    assert_eq!(error.position, Some((1, 1)));
    assert!(
        error
            .message
            .ends_with("%YAML 1.1 is not YAML 1.2; remove the directive and write YAML 1.2")
    );
    assert!(
        fails("%TAG !x! tag:example.com,2026:\n---\nconfig_version: 3\nrules: [hi.rule]\n")
            .message
            .contains("%TAG")
    );
    let error = fails(&base("texts: {p: \"\\ud800\"}\n"));
    assert_eq!(error.position, Some((3, 12)), "{}", error.message);
    let config = load(&base(
        "models:\n  j:\n    model: m\n    score:\n      input: {boundary_seed: 1, request: \
         {max_tokens: 4_096}}\n      output: {answer_tokens: {negative: '0', positive: '1'}}\n",
    ))
    .unwrap();
    let request = model(&config, "j")
        .score
        .as_ref()
        .unwrap()
        .request
        .as_ref()
        .unwrap();
    assert_eq!(request.to_json(), r#"{"max_tokens":"4_096"}"#);
    let nested = |n: usize| {
        format!(
            "x: {}{}\nconfig_version: 3\nrules: [hi.rule]\n",
            "[".repeat(n),
            "]".repeat(n)
        )
    };
    assert_eq!(
        fails(&nested(127)).message,
        "Configuration has unknown field: 'x'"
    );
    let error = fails(&nested(128));
    assert_eq!(error.position, Some((1, 131)));
    assert!(error.message.ends_with("nests deeper than 128 levels"));
}

#[test]
fn s_g_58_typed_values() {
    for (text, field) in [
        ("limits: {enforce: \"true\"}\n", "limits.enforce"),
        (
            "limits: {rule_timeout_seconds: \"5\"}\n",
            "limits.rule_timeout_seconds",
        ),
        (
            "limits: {max_model_calls: null}\n",
            "limits.max_model_calls",
        ),
        (
            "models: {a: {model: m, windows: {unit: chars, size: null}}}\n",
            "models.a.windows.size",
        ),
    ] {
        assert_eq!(fails(&base(text)).field.as_deref(), Some(field));
    }
}

#[test]
fn s_g_59_top_level_defaults() {
    let config = load("rules: [hi.rule]\n").unwrap();
    assert_eq!(
        config
            .to_json()
            .get("config_version")
            .and_then(quarry::services::json::Json::as_i64),
        Some(3)
    );
    assert!(config.models.is_empty() && config.texts.is_empty());
    assert_eq!(
        config.schedule(),
        quarry::services::effect::ModelCalls {
            mode: quarry::services::effect::Mode::Balanced,
            window: 5,
            balanced_cutoff_ms: 50.0,
        }
    );
    assert_eq!(
        config.llm_rate_limits["default"],
        quarry::config::RateLimit {
            requests_per_interval: Some(quarry::foundation::numbers::Int::Small(60)),
            interval_seconds: 60.0,
            max_concurrent: Some(quarry::foundation::numbers::Int::Small(5))
        }
    );
    let cache = &config.model_cache;
    assert_eq!(
        (cache.ttl_seconds, cache.max_entries, cache.max_bytes),
        (43_200.0, 100_000, 536_870_912)
    );
    assert!(cache.tier.is_none());
}

#[test]
fn s_g_60_one_configuration_version() {
    let v2 = fails("config_version: 2\nrules: [hi.rule]\nlimits: {rule_timeout: null}\n");
    assert_eq!(
        v2.details(),
        json!({
            "code": "configuration",
            "field": "config_version",
            "reason": "migration_required",
        })
    );
    assert_eq!(
        v2.message,
        "Configuration version 2 requires migration to version 3"
    );
    assert_eq!(
        fails("config_version: 1\nrules: [hi.rule]\n").details()["reason"],
        "unsupported_version"
    );
}

#[test]
fn s_g_61_limits() {
    let limits = load(&base("limits: {match_work: {cap_bytes: 20}}\n"))
        .unwrap()
        .limits;
    let budget = limits.match_work.unwrap();
    assert_eq!(
        (budget.base_bytes, budget.bytes_per_char, budget.cap_bytes),
        (1_048_576, 65_536, 20)
    );
    assert_eq!(limits.max_model_calls, 256);
    for (text, reason, field) in [
        (
            "rule_timeout_seconds: null",
            "invalid_duration",
            "limits.rule_timeout_seconds",
        ),
        (
            "explore_timeout_seconds: 1e19",
            "invalid_duration",
            "limits.explore_timeout_seconds",
        ),
        (
            "max_total_bytes: 18446744073709551616",
            "count_overflow",
            "limits.max_total_bytes",
        ),
    ] {
        let error = fails(&base(&format!("limits: {{{text}}}\n")));
        assert_eq!(error.details()["reason"], reason);
        assert_eq!(error.details()["field"], field);
    }
}

#[test]
fn s_g_62_removed_keys() {
    for (text, field) in [
        ("max_total_bytes: 5\n", "max_total_bytes"),
        ("limits: {rule_timeout: 5}\n", "limits.rule_timeout"),
        (
            "limits: {fail_on_timeout: true}\n",
            "limits.fail_on_timeout",
        ),
        (
            "limits: {match_work: {rules: [r]}}\n",
            "limits.match_work.rules",
        ),
        ("model_templates: {}\n", "model_templates"),
        ("models: {a: {model: m, extends: t}}\n", "models.a.extends"),
        (
            "models: {a: {model: m, classify: {class_index: 0}}}\n",
            "models.a.classify.class_index",
        ),
    ] {
        assert_eq!(fails(&base(text)).field.as_deref(), Some(field));
    }
}

#[test]
fn s_g_63_environment_references() {
    // HOME stands in for the case's SEM_EP: a variable the test process always has.
    let home = std::env::var("HOME").expect("HOME is set");
    let config = load(&base("models: {a: {model: m, endpoint: \"${HOME}\"}}\n")).unwrap();
    assert_eq!(model(&config, "a").endpoint.as_deref(), Some(home.as_str()));
    let config = load(&base("models: {a: {model: m, endpoint: \"x${HOME}\"}}\n")).unwrap();
    assert_eq!(model(&config, "a").endpoint.as_deref(), Some("x${HOME}"));
    assert_eq!(
        fails(&base("models: {a: {model: \"${NOPE_UNSET_VAR}\"}}\n")).message,
        "Inference model 'a' references unset environment variable 'NOPE_UNSET_VAR'"
    );
}

#[test]
fn s_g_63_provider_settings_must_apply_to_the_alias() {
    let error = fails(&base(
        "models: {a: {model: openai/gpt-4o-mini, aws_profile: profile}}\n",
    ));
    assert_eq!(error.details()["field"], "models.a.aws_profile");
    assert_eq!(error.details()["reason"], "inapplicable_provider_field");
}

#[test]
fn s_g_65_texts() {
    assert_eq!(
        fails(&base("texts: {p: \"  \"}\n")).message,
        "Text resource 'p' is empty"
    );
    assert!(
        fails(&base("texts: {\"a b\": x}\n"))
            .message
            .starts_with("Invalid text resource name 'a b': ")
    );
    assert_eq!(
        load(&base("texts: {d: 2026-12-01}\n")).unwrap().texts["d"],
        "2026-12-01"
    );
    assert_eq!(
        load(&base("texts: {d: '2026-12-01'}\n")).unwrap().texts["d"],
        "2026-12-01"
    );
    let config = file(&base("texts: {p: {file: newlines.txt}}\n"));
    std::fs::write(
        config.with_file_name("newlines.txt"),
        b"first\r\nsecond\rthird\n",
    )
    .unwrap();
    assert_eq!(
        Configuration::from_yaml(&config).unwrap().texts["p"],
        "first\nsecond\nthird\n"
    );
}

#[test]
fn a_bad_text_resource_identifies_its_declaration_or_unreadable_file() {
    for (written, field, message) in [
        (
            "[]",
            "texts",
            "'texts' must be a mapping of name to the text or {file: path}",
        ),
        (
            "{policy: {}}",
            "texts.policy",
            "Text resource 'policy' must be the text, or a mapping with 'file'",
        ),
        (
            "{policy: {z: 1, a: 2}}",
            "texts.policy",
            "Text resource 'policy' has unsupported keys: a, z. Use the text directly, or a mapping with only 'file'",
        ),
        (
            "{policy: [line]}",
            "texts.policy",
            "Text resource 'policy' must be the text, or a mapping with 'file'",
        ),
    ] {
        assert_eq!(
            fails(&base(&format!("texts: {written}\n"))),
            ConfigurationError::at(field, message),
            "{written}",
        );
    }
    let name = format!("bad-utf8-resource-{}.txt", std::process::id());
    let config = file(&base(&format!("texts: {{policy: {{file: {name}}}}}\n")));
    let parent = config.parent().unwrap().canonicalize().unwrap();
    let resource = parent.join(name);
    let read = || match Configuration::from_yaml(&config) {
        Err(LoadFailure::Configuration(error)) => error,
        result => panic!("expected a configuration failure: {result:?}"),
    };
    assert_eq!(
        read(),
        ConfigurationError::at(
            "texts.policy.file",
            format!(
                "Text resource 'policy' file not found: {}",
                resource.display()
            ),
        ),
    );
    std::fs::write(&resource, [0xff]).unwrap();
    let error = read();
    std::fs::remove_file(&resource).unwrap();
    assert_eq!(
        error.message,
        format!(
            "Text resource 'policy' file unreadable: {}",
            resource.display()
        ),
    );
    assert_eq!(error.field.as_deref(), Some("texts.policy.file"));
}

#[test]
fn s_g_66_rate_limits() {
    let config = load(&base("models: {a: {model: openai/test}}\nrate_limits: {default: {max_concurrent: 2}, openai: {requests_per_minute: null}}\n")).unwrap();
    let provider = &config.llm_rate_limits["openai"];
    assert!(provider.requests_per_interval.is_none());
    assert_eq!(
        provider.max_concurrent,
        Some(quarry::foundation::numbers::Int::Small(2))
    );
    let error = fails(&base("rate_limits: {missing: {max_concurrent: 2}}\n"));
    assert_eq!(error.details()["reason"], "unknown_rate_limit_target");
    assert_eq!(error.details()["field"], "rate_limits.missing");
}

#[test]
fn s_g_67_model_cache() {
    let config = load(&base("cache: {ttl_seconds: 120, max_bytes: 4096}\n")).unwrap();
    assert_eq!(
        (config.model_cache.ttl_seconds, config.model_cache.max_bytes),
        (120.0, 4096)
    );
    let error = fails(&base("cache: {ttl_seconds: 1e30}\n"));
    assert_eq!(error.details()["reason"], "invalid_duration");
    assert_eq!(error.details()["field"], "cache.ttl_seconds");
}

#[test]
fn s_g_67_removed_cache_fields() {
    for field in ["dynamodb", "max_entries"] {
        assert_eq!(
            fails(&base(&format!("cache: {{{field}: 1}}\n"))).field,
            Some(format!("cache.{field}"))
        );
    }
}

#[test]
fn completion_schema_keeps_array_bounds_beyond_u64() {
    let schema = r#"{"type":"object","properties":{"x":{"type":"array","items":{"type":"string"},"maxItems":18446744073709551616}},"required":["x"],"additionalProperties":false}"#;
    let config = load(&base(&format!(
        "models:\n  c:\n    model: test\n    complete:\n      output:\n        response_schema: {schema}\n",
    )))
    .unwrap();
    let complete = model(&config, "c").complete.as_ref().unwrap();
    assert_eq!(complete.response_schema.as_deref(), Some(schema));
}

#[test]
fn malformed_completion_schemas_name_the_configuration_field_and_the_schema_path() {
    for (schema, detail) in [
        (
            json!({"type": "string"}),
            "must be an object schema (type: object) at /",
        ),
        (
            json!({"type": "object", "properties": {}}),
            "object at / needs at least one property",
        ),
        (
            json!({"type": "object", "properties": {"bad-name": {"type": "string"}}}),
            "property 'bad-name' at / is not a rule identifier",
        ),
        (
            json!({"type": "object", "properties": {"right_after": {"type": "string"}}}),
            "property 'right_after' at / is reserved by the rule grammar",
        ),
        (
            json!({"type": "object", "properties": {"x": {"type": "string"}}, "required": []}),
            "object at / must list every property in required",
        ),
        (
            json!({"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}),
            "object at / needs additionalProperties: false",
        ),
    ] {
        assert_completion_schema_error(&schema, detail);
    }
    for (property, detail) in [
        (
            json!({"type": "array", "minItems": 2, "maxItems": 1, "items": {"type": "string"}}),
            "minItems at /properties/x exceeds maxItems",
        ),
        (
            json!({"type": "array"}),
            "array at /properties/x needs items",
        ),
        (
            json!({"type": "array", "items": {"type": "string"}, "minItems": -1, "maxItems": true}),
            "minItems at /properties/x must be a non-negative integer",
        ),
        (
            json!({"type": "string", "minItems": true}),
            "'minItems' at /properties/x is not supported; supported here: description, enum, title, type",
        ),
        (
            json!({"type": "number", "minimum": 2, "maximum": 1}),
            "minimum at /properties/x exceeds maximum",
        ),
        (
            json!({"type": "string", "enum": ["safe", "safe"]}),
            "enum at /properties/x must list one or more distinct strings",
        ),
        (
            json!({"type": "string", "description": false}),
            "description at /properties/x must be a string",
        ),
        (
            json!({"type": "boolean", "minimum": 0}),
            "'minimum' at /properties/x is not supported; supported here: description, title, type",
        ),
        (
            json!({"const": "safe"}),
            "'const' at /properties/x is not supported; every schema needs a plain type",
        ),
    ] {
        let schema = json!({
            "type": "object",
            "properties": {"x": property},
            "required": ["x"],
            "additionalProperties": false,
        });
        assert_completion_schema_error(&schema, detail);
    }
}

#[test]
fn a_completion_schema_bound_holds_at_most_python_s_4300_decimal_digits() {
    // Python's YAML loader uses `int()` for decimal integers, which refuses more than
    // 4,300 digits. A leading zero selects octal, which has no digit limit.
    let read = |bound: &str| {
        let text = format!(
            "config_version: 3\nmodels:\n  c:\n    model: test\n    complete:\n      output:\n        response_schema:\n          type: object\n          properties:\n            x: {{type: array, items: {{type: string}}, maxItems: {bound}}}\n          required: [x]\n          additionalProperties: false\n",
        );
        quarry::config::yaml::read(&text)
    };
    let schema = |bound: &str| {
        let document = read(bound).unwrap().unwrap();
        Configuration::from_mapping(&document, std::path::Path::new("."), false)
            .unwrap()
            .models["c"]
            .complete
            .clone()
            .unwrap()
            .response_schema
            .unwrap()
    };
    let largest = format!("1{}", "0".repeat(4299));
    assert!(
        schema(&largest).contains(&format!(r#""maxItems":{largest}}}"#)),
        "a 4,300-digit bound loads"
    );
    assert!(
        schema(&format!("{}7", "0".repeat(4300))).contains(r#""maxItems":7}"#),
        "leading zeros are not counted"
    );
    let error = read(&format!("{largest}0")).unwrap_err();
    assert_eq!(
        (error.line, error.message.as_str()),
        (
            10,
            "Exceeds the limit (4300 digits) for integer string conversion: value has 4301 digits; use sys.set_int_max_str_digits() to increase the limit",
        ),
    );
}

fn assert_completion_schema_error(schema: &serde_json::Value, detail: &str) {
    let document = quarry::config::yaml::read(&format!(
        "config_version: 3\nmodels:\n  c:\n    model: test\n    complete:\n      output:\n        response_schema: {schema}\n",
    )).unwrap().unwrap();
    assert_eq!(
        Configuration::from_mapping(&document, std::path::Path::new("."), false).unwrap_err(),
        ConfigurationError::at(
            "models.c.complete.output.response_schema",
            format!("Inference model 'c' complete output response_schema {detail}"),
        ),
        "{schema}",
    );
}

#[test]
fn invalid_declared_input_facts_report_the_field_the_host_must_correct() {
    for (fact, path, detail) in [
        (
            "{type: integer, values: ['1']}",
            "values",
            " value '1' is not a integer",
        ),
        ("{type: number, values: [1, 1]}", "values", " values repeat"),
        (
            "{type: list, values: [1], items: integer}",
            "values",
            " values apply only to a scalar type",
        ),
        (
            "{type: list}",
            "items",
            " 'items' names a list's item type, and only a list's",
        ),
        (
            "{type: string, fields: {child: {type: string}}}",
            "fields",
            " 'fields' declares an object's fields, and only its",
        ),
        (
            "{type: object, fields: {}}",
            "fields",
            " fields must be a non-empty mapping",
        ),
        (
            "{type: object, fields: {child: {type: boolean, values: [0]}}}",
            "fields.child.values",
            ".child value 0 is not a boolean",
        ),
    ] {
        let text = format!("inputs: {{audit.log: {{single: true, facts: {{level: {fact}}}}}}}\n");
        let error = fails(&base(&text));
        assert_eq!(
            error,
            ConfigurationError::at(
                format!("inputs.audit.log.facts.level.{path}"),
                format!("Input 'audit.log' fact 'level'{detail}"),
            ),
            "{fact}",
        );
    }
}

#[test]
fn s_g_68_quarry_inference_sidecar_is_discovered_beside_the_rules() {
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("beside");
    let (one, two) = (root.join("r1"), root.join("r2"));
    let _ = std::fs::remove_dir_all(&root);
    for dir in [&one, &two] {
        std::fs::create_dir_all(dir).unwrap();
    }
    std::fs::write(one.join("p.txt"), "the policy").unwrap();
    std::fs::write(
        one.join("quarry_inference.yaml"),
        "config_version: 3\nrules: [elsewhere.rule]\ntexts: {p: {file: p.txt}}\n",
    )
    .unwrap();
    let config = quarry::config::inference_config_beside(std::slice::from_ref(&one))
        .unwrap()
        .expect("a configuration")
        .configuration;
    assert_eq!(config.rules_paths, vec![one.clone()]);
    assert_eq!(config.texts["p"], "the policy");
    // A rule file finds the one beside it; a directory without one finds none.
    std::fs::write(one.join("a.rule"), "").unwrap();
    assert!(
        quarry::config::inference_config_path(&[one.join("a.rule")])
            .unwrap()
            .is_some()
    );
    assert!(
        quarry::config::inference_config_path(std::slice::from_ref(&two))
            .unwrap()
            .is_none()
    );
    std::fs::write(two.join(quarry::config::INFERENCE_CONFIG_FILENAME), "- a\n").unwrap();
    assert!(
        quarry::config::inference_config_beside(std::slice::from_ref(&two))
            .unwrap_err()
            .message
            .ends_with("must be a mapping")
    );
    assert!(
        quarry::config::inference_config_path(&[one, two])
            .unwrap_err()
            .message
            .starts_with("Multiple quarry_inference.yaml files found")
    );
}

#[test]
fn s_e_63_a_score_request_cannot_set_what_the_transport_sends() {
    for route in [
        "adapter: openai, model: m",
        "adapter: openai_compatible, model: m",
        "adapter: azure_openai, model: m",
        "adapter: vllm, model: m",
        "model: openrouter/m",
        "adapter: anthropic, model: m",
        "adapter: vertex, model: claude-test",
        "adapter: vertex, model: custom, vertex: {publisher: anthropic}",
    ] {
        let config = base(&format!(
            "models:\n  j: {{{route}, score: {{input: {{builder: constitution_pair, boundary_seed: 7, \
             request: {{stream: false}}}}, output: {{answer_tokens: {{negative: ['0'], positive: ['1']}}}}}}}}\n"
        ));
        load(&config).unwrap_or_else(|err| panic!("{route}: {}", err.message));
    }
    let google = scoring_request("vertex", "{stream: false}");
    assert!(fails(&google).message.contains("stream"));
    for field in [
        "stream: true",
        "stream: 'false'",
        "stream: null",
        "stream_options: {}",
    ] {
        let error = fails(&scoring_request(
            "openai_compatible",
            &format!("{{{field}}}"),
        ));
        assert_eq!(error.field.as_deref(), Some("models.j.score.input.request"));
        assert!(
            error.message.contains("stream"),
            "{field}: {}",
            error.message
        );
    }
    assert!(load(&scoring_request("openai", "{max_completion_tokens: 2048}")).is_ok());
    assert_eq!(
        fails(&scoring_request("openai", "{messages: [], model: x}")).message,
        "Inference model 'j' score.input.request cannot set messages, model: adapter 'openai' \
         sends them from the alias's own settings"
    );
    let retry_fields = "{max_retries: 2, num_retries: 2, timeout: 2}";
    assert_eq!(
        fails(&scoring_request("openai", retry_fields)).message,
        "Inference model 'j' score.input.request cannot set max_retries, num_retries, timeout: \
         adapter 'openai' sends them from the alias's own settings"
    );
    assert!(load(&scoring_request("fake", retry_fields)).is_ok());
}

/// A configuration whose alias `j` of `adapter` scores with the request `request`.
fn scoring_request(adapter: &str, request: &str) -> String {
    base(&format!(
        "models:\n  j:\n    model: m\n    adapter: {adapter}\n    score:\n      input: \
         {{builder: constitution_pair, boundary_seed: 7, request: {request}}}\n      output: \
         {{answer_tokens: {{negative: ['0'], positive: ['1']}}}}\n"
    ))
}

/// The field and text of the load error of [`scoring_request`].
fn request_fault(adapter: &str, written: &str) -> (String, String) {
    let error = fails(&scoring_request(adapter, written));
    (error.field.unwrap_or_default(), error.message)
}

/// A non-mapping score request fails to load, naming the key (S-E-63).
#[test]
fn s_e_63_a_request_no_body_carries_fails_to_load() {
    let fault = request_fault;
    assert_eq!(
        fault("openai", "2048"),
        (
            "models.j.score.input.request".to_owned(),
            "Inference model 'j' score input request must be a mapping of argument names"
                .to_owned()
        )
    );
    assert!(load(&scoring_request("openai", "{max_tokens: '4096'}")).is_ok());
}

/// On Bedrock, a Converse setting that is not one Converse carries as written, or that is
/// written twice, fails to load naming the key (S-E-63).
#[test]
fn s_e_63_a_converse_setting_converse_cannot_carry_fails_to_load() {
    let fault = request_fault;
    // Each Bedrock request, the key below the alias its fault names, and the fault's text.
    let integer = "must be a positive integer of at most 2147483647, which Converse carries";
    let cases = [
        (
            "{max_tokens: '4096'}",
            "request.max_tokens",
            format!("{integer}, not text"),
        ),
        (
            "{maxTokens: 4294967296}",
            "request.maxTokens",
            format!("{integer}, not 4294967296"),
        ),
        (
            "{temperature: 1.0e300}",
            "request.temperature",
            "must be a number a 32-bit float holds, which Converse carries, not 1e+300".to_owned(),
        ),
        // A nonzero value a 32-bit float would round to 0 is refused, not sent as 0.
        (
            "{inferenceConfig: {temperature: 1.0e-50}}",
            "request.inferenceConfig.temperature",
            "must be a number a 32-bit float holds, which Converse carries, not 1e-50".to_owned(),
        ),
        (
            "{inferenceConfig: [1]}",
            "request.inferenceConfig",
            "must be a mapping of Converse inference settings (maxTokens, stopSequences, \
             temperature and topP), not a list"
                .to_owned(),
        ),
        (
            "{inferenceConfig: {topK: 5}}",
            "request.inferenceConfig.topK",
            "is not a Converse inference setting; they are maxTokens, stopSequences, temperature \
             and topP"
                .to_owned(),
        ),
        (
            "{inferenceConfig: {stopSequences: END}}",
            "request.inferenceConfig.stopSequences",
            "must be a list of text, not text".to_owned(),
        ),
        (
            "{maxTokens: 64, inferenceConfig: {maxTokens: 64}}",
            "request.maxTokens",
            "sets Converse's maxTokens again, which request.inferenceConfig.maxTokens already \
             sets; keep one"
                .to_owned(),
        ),
        (
            "{max_tokens: 64, maxTokens: 64}",
            "request.max_tokens",
            "sets Converse's maxTokens again, which request.maxTokens already sets; keep one"
                .to_owned(),
        ),
    ];
    for (written, key, text) in cases {
        assert_eq!(
            fault("bedrock", written),
            (
                format!("models.j.score.input.{key}"),
                format!("Inference model 'j' score.input.{key} {text}")
            ),
            "{written}"
        );
    }
    // The same settings, written once each, load.
    assert!(
        load(&scoring_request(
            "bedrock",
            "{inferenceConfig: {maxTokens: 4096, stopSequences: [END], temperature: 0.0}, \
             top_p: 0.5}"
        ))
        .is_ok()
    );
}

/// A reply budget is a positive integer of at most 2^31 - 1 tokens on a Bedrock route, the most
/// Converse carries, whether a score's request or its reasoning sets it, and one outside that
/// fails to load naming the key (S-E-63).
#[test]
fn s_e_63_a_bedrock_reply_budget_converse_cannot_carry_fails_to_load() {
    let input = |adapter: &str, written: &str| {
        base(&format!(
            "models:\n  j:\n    model: m\n    adapter: {adapter}\n    score:\n      input: \
             {{builder: constitution_pair, boundary_seed: 7, {written}}}\n      output: \
             {{answer_tokens: {{negative: ['0'], positive: ['1']}}}}\n"
        ))
    };
    let fault = |adapter: &str, written: &str| {
        let error = fails(&input(adapter, written));
        (error.field.unwrap_or_default(), error.message)
    };
    assert_eq!(
        fault("bedrock", "request: {inferenceConfig: {maxTokens: 0}}"),
        (
            "models.j.score.input.request.inferenceConfig.maxTokens".to_owned(),
            "Inference model 'j' score.input.request.inferenceConfig.maxTokens must be a positive \
             integer of at most 2147483647, which Converse carries, not 0"
                .to_owned()
        )
    );
    assert_eq!(
        fault("bedrock", "reasoning: {max_tokens: 2147483648}"),
        (
            "models.j.score.input.reasoning.max_tokens".to_owned(),
            "Inference model 'j' score input reasoning requires an integer 'max_tokens' of at \
             most 2147483647, which Converse carries"
                .to_owned()
        )
    );
    assert!(load(&input("bedrock", "reasoning: {max_tokens: 2147483647}")).is_ok());
    assert!(load(&input("openai", "reasoning: {max_tokens: 2147483648}")).is_ok());
}

/// A NaN or infinite number fails a configuration built from values, naming where it is, also
/// inside a provider section the adapter reads later (S-G-56); a YAML file cannot write one.
#[test]
fn s_g_56_a_configuration_holds_only_finite_numbers() {
    use quarry::config::{Node, Value};
    let entry = |key: &str, value: Value| (key.to_owned(), Node::new(value));
    let document = |number: Value| {
        Node::new(Value::Map(vec![
            entry("config_version", Value::int(3)),
            entry(
                "models",
                Value::Map(vec![entry(
                    "j",
                    Value::Map(vec![
                        entry("model", Value::Str("m".to_owned())),
                        entry("adapter", Value::Str("openai_compatible".to_owned())),
                        entry(
                            "openai_compatible",
                            Value::Map(vec![entry("headers", Value::Seq(vec![Node::new(number)]))]),
                        ),
                    ]),
                )]),
            ),
        ]))
    };
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    Configuration::from_mapping(&document(Value::Float(0.5)), &dir, false)
        .expect("a finite number loads");
    for (number, written) in [
        (f64::NAN, "nan"),
        (f64::INFINITY, "inf"),
        (-f64::INFINITY, "-inf"),
    ] {
        let error = Configuration::from_mapping(&document(Value::Float(number)), &dir, false)
            .expect_err("a non-finite number fails");
        assert_eq!(
            (error.field.as_deref(), error.message.as_str()),
            (
                Some("models.j.openai_compatible.headers.0"),
                format!(
                    "models.j.openai_compatible.headers.0: {written} is not a finite number; \
                     configuration numbers are finite"
                )
                .as_str()
            )
        );
        assert_eq!(
            error.details(),
            json!({"code": "configuration", "field": "models.j.openai_compatible.headers.0"})
        );
    }
    // An integer a Rust caller builds holds canonical decimal digits, or fails at its field.
    let assert_bad_int = |error: ConfigurationError, field: &str, digits: &str| {
        let expected = format!(
            "{field}: the integer {digits:?} is not canonical decimal digits; \
             configuration integers are written in decimal digits with no leading zero"
        );
        assert_eq!(
            (error.field.as_deref(), error.message.as_str()),
            (Some(field), expected.as_str())
        );
    };
    for digits in ["NaN", "0001"] {
        let error =
            Configuration::from_mapping(&document(Value::Int(digits.to_owned())), &dir, false)
                .expect_err("non-canonical integer fails");
        assert_bad_int(error, "models.j.openai_compatible.headers.0", digits);
    }
    let map = |items: &[(&str, Value)]| {
        Value::Map(items.iter().map(|(k, v)| entry(k, v.clone())).collect())
    };
    let bad = Value::Int("0001".to_owned());
    let fact = map(&[
        ("type", Value::Str("integer".to_owned())),
        ("values", Value::Seq(vec![Node::new(bad)])),
    ]);
    let decl = Node::new(map(&[
        ("single", Value::Bool(true)),
        ("facts", map(&[("code", fact)])),
    ]));
    assert_bad_int(
        quarry::config::input_declaration("meta.info", &decl)
            .expect_err("input declaration rejects non-canonical integer"),
        "inputs.meta.info.facts.code.values.0",
        "0001",
    );
}

#[test]
fn s_g_56_type_faults_include_alias_strings() {
    let error = fails(&base(
        "limits: {rule_timeout_seconds: yes}\nmodels: {a: {model: 5}}\n",
    ));
    let fields: Vec<&str> = error
        .errors
        .iter()
        .map(|fault| fault.field.as_str())
        .collect();
    assert_eq!(
        fields,
        vec!["limits.rule_timeout_seconds", "models.a.model"]
    );
}

#[test]
fn s_g_57_document_and_line_break_errors() {
    let error = fails("config_version: 3\nrules: [hi.rule]\n---\nother: 1\n");
    assert_eq!(error.position, Some((3, 1)));
    assert!(
        error.message.contains("more than one document"),
        "{}",
        error.message
    );
    // A CR alone breaks a line, so the directive is on its own line.
    let error = fails("%YAML 1.1\r---\rconfig_version: 3\rrules: [hi.rule]\r");
    assert!(
        error.message.contains("%YAML 1.1 is not YAML 1.2"),
        "{}",
        error.message
    );
    // Multibyte UTF-8 before a single-quoted `\ud800` must not mis-slice a later double-quoted
    // scalar by character index into the earlier bytes.
    let valid_multibyte = "\
config_version: 3
rules: [hi.rule]
models:
  a:
    model: \"日日日日日日日日日日日日日日日日日日日日\"
  b:
    model: '\\ud800'
  c:
    model: \"012345678901234567890123456789\"
";
    assert!(
        load(valid_multibyte).is_ok(),
        "valid double-quoted scalar after multibyte UTF-8 and literal \\ud800 must load"
    );
    // Chained aliases must respect MAX_DEPTH rather than building a deeper tree.
    let open = "[".repeat(50);
    let close = "]".repeat(50);
    let deep_aliases =
        format!("a: &a1 {open}1{close}\nb: &a2 {open}*a1{close}\nc: {open}*a2{close}\n");
    let error = quarry::config::yaml::read(&deep_aliases)
        .expect_err("chained aliases past MAX_DEPTH must fail");
    assert!(
        error.message.contains("nests deeper than"),
        "{}",
        error.message
    );
}

#[test]
fn s_g_58_numbers_compare_exactly() {
    // A seed of any size seeds the boundary as Python's `random.seed` does.
    let config = load(&base(
        "models:\n  j:\n    model: m\n    score:\n      input: {builder: constitution, \
         boundary_seed: 1361129467683753853853498429727072845829}\n      output: \
         {answer_tokens: {negative: '0', positive: '1'}}\n",
    ))
    .unwrap();
    let seed = &model(&config, "j").score.as_ref().unwrap().boundary_seed;
    assert_eq!(
        quarry::template::pyrandom::boundary_of_decimal(seed).as_deref(),
        Some("OPFGR")
    );
}

#[test]
fn s_e_57_an_unknown_cutter_lists_the_available_presets() {
    let error = fails(&base(
        "models: {w: {model: m, tokens: {adapter: fake}, windows: {unit: tokens, size: 8, \
         cutter: unknown}}}\n",
    ));
    assert_eq!(error.field.as_deref(), Some("models.w.windows.cutter"));
    assert_eq!(
        error.message,
        "Inference model 'w' windows cutter must be one of: last_message, \
         framed_last_turn (without one, Quarry cuts plain windows)"
    );
}
