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

//! Denial-of-service and resource limits through the public API
//! (`docs/security/RESOURCE_LIMITS.md`): each limit fails closed with a typed error, or the
//! scan completes within the stated heap or work bound. The heap is measured by a
//! counting global allocator: the high-water mark of live heap bytes above the case's start.
//! The cases run one at a time in this binary, so no other test's allocations reach the mark.

#![allow(
    unsafe_code,
    reason = "the counting allocator implements GlobalAlloc, whose methods forward to System"
)]

use std::alloc::GlobalAlloc;
use std::alloc::Layout;
use std::alloc::System;
use std::cell::Cell;
use std::fmt::Write as _;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::Once;
use std::sync::PoisonError;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Duration;
use std::time::Instant;

use quarry::config::Configuration;
use quarry::config::yaml::read_bytes;
use quarry::engine::ScanError;
use quarry::engine::ScanHandle;
use quarry::engine::ScanLimits;
use quarry::engine::ScanOptions;
use quarry::engine::ScanReport;
use quarry::engine::TestQueue;
use quarry::engine::Verdict;
use quarry::engine::fake::FakeModels;
use quarry::engine::fake::FakeProvider;
use quarry::foundation::pools::set_threads;
use quarry::load::LoadError;
use quarry::load::Source;
use quarry::load::Version;
use quarry::pattern::interrupt::INTERVAL;
use quarry::pattern::interrupt::enter;
use quarry::pattern::interrupt::observe_checkpoints;
use quarry::pattern::interrupt::observe_wait_slices;
use quarry::pattern::interrupt::take_interrupted;
use quarry::program::Profile;
use quarry::program::Program;
use quarry::services::cache::Bounds;
use quarry::services::cache::Tier1;
use quarry::services::cached_reply::RetainedReply;
use quarry::services::call::CallKey;
use quarry::services::effect::Admission;
use quarry::services::effect::Reply;
use quarry::services::effect::Transport;
use quarry::services::effect::Usage;
use quarry::services::json::Json;
use quarry::services::value::Text;
use quarry::services::value::Value;

/// Live heap bytes, and their high-water mark.
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

struct Counting;

fn grew(bytes: usize) {
    let live = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK.fetch_max(live, Ordering::Relaxed);
}

// SAFETY: every method forwards to `System` with the caller's arguments unchanged, so the
// caller's contract is System's; the counters are atomics and never touch the memory.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged.
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            grew(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged.
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            grew(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged.
        unsafe { System.dealloc(pointer, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged.
        let moved = unsafe { System.realloc(pointer, layout, size) };
        if !moved.is_null() {
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
            grew(size);
        }
        moved
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// One test at a time: the counter is process-wide, so a test's setup running beside another's
/// case would count in that case's heap.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

const MIB: usize = 1024 * 1024;

/// Runs the case and counts its peak heap above the starting live allocation.
fn measured<T>(name: &str, case: impl FnOnce() -> T) -> (T, usize) {
    let start = LIVE.load(Ordering::Relaxed);
    PEAK.store(start, Ordering::Relaxed);
    let value = case();
    let heap = PEAK.load(Ordering::Relaxed).saturating_sub(start);
    eprintln!("{name}: {} KiB", heap / 1024);
    (value, heap)
}

fn within_heap(heap: usize, mebibytes: usize) {
    assert!(heap <= mebibytes * MIB, "{heap} bytes over {mebibytes} MiB");
}

/// The allocator's own accounting, and the only test here small enough for Miri, which checks
/// its `unsafe` forwarding (docs/security/UNSAFE.md).
#[test]
fn the_counting_allocator_follows_live_and_peak_bytes() {
    let _serial = serial();
    let ((), cost) = measured("allocator", || {
        let mut grown: Vec<u8> = Vec::with_capacity(1000);
        grown.extend(std::iter::repeat_n(7u8, 1000));
        grown.reserve_exact(3000);
        let zeroed = vec![0u64; 512];
        assert_eq!((grown[999], zeroed[511]), (7, 0));
    });
    // The harness may free its own memory during the case, so only the zeroed buffer, the
    // larger of the two live at once, is a sure lower bound.
    assert!(cost >= 4096, "{cost:?}");
    assert!(cost < 64 * 1024, "{cost:?}");
}

fn config(yaml: &str) -> Configuration {
    let document = read_bytes(yaml.as_bytes())
        .expect("YAML")
        .expect("a document");
    Configuration::from_mapping(&document, Path::new("."), false).expect("the configuration loads")
}

fn init_threads() {
    static INIT: Once = Once::new();
    INIT.call_once(|| set_threads(1).expect("no scan has started"));
}

fn load_with(yaml: &str, rules: &str) -> Result<Program, LoadError> {
    init_threads();
    let source = Source {
        name: "inline:0".to_owned(),
        text: rules.to_owned(),
    };
    Program::load(
        &config(yaml),
        &[source],
        Version::parse("2.0.0a1").expect("a version"),
        Profile::Any,
        &|alias, _| panic!("no model is configured, {alias} is"),
    )
}

fn load(rules: &str) -> Result<Program, LoadError> {
    load_with("config_version: 3\n", rules)
}

#[test]
fn direct_scan_limits_reject_the_same_ranges_as_configuration() {
    let _serial = serial();
    let program = load("rule \"R\"\ncondition: true\n").expect("the rule loads");
    let input = one_message("text");
    for (written, limits) in [
        (
            "max_nesting_depth: 12016",
            ScanLimits {
                inputs: quarry::services::conversation::Limits {
                    max_nesting_depth: 12016,
                    ..Default::default()
                },
                ..ScanLimits::default()
            },
        ),
        (
            "max_nesting_depth: 0",
            ScanLimits {
                inputs: quarry::services::conversation::Limits {
                    max_nesting_depth: 0,
                    ..Default::default()
                },
                ..ScanLimits::default()
            },
        ),
        (
            "max_model_calls: 0",
            ScanLimits {
                max_model_calls: Some(0),
                ..ScanLimits::default()
            },
        ),
        (
            "max_comprehension_items: 0",
            ScanLimits {
                inputs: quarry::services::conversation::Limits {
                    max_comprehension_size: Some(0),
                    ..Default::default()
                },
                ..ScanLimits::default()
            },
        ),
        (
            "rule_timeout_seconds: 0",
            ScanLimits {
                rule_timeout: Some(Duration::ZERO),
                ..ScanLimits::default()
            },
        ),
        (
            "explore_timeout_seconds: 0",
            ScanLimits {
                explore_timeout: Some(Duration::ZERO),
                ..ScanLimits::default()
            },
        ),
    ] {
        let yaml = format!("config_version: 3\nlimits: {{{written}}}\n");
        let document = read_bytes(yaml.as_bytes()).unwrap().unwrap();
        let expected = Configuration::from_mapping(&document, Path::new("."), false)
            .expect_err("configuration refuses the limit");
        let options = ScanOptions {
            limits,
            ..ScanOptions::default()
        };
        let error = program.scan(&input, &options).expect_err(written);
        assert_eq!(error.error_type(), "configuration", "{written}");
        assert_eq!(error.to_string(), expected.message, "{written}");
        assert_eq!(
            error,
            ScanError::Configuration(Box::new(expected)),
            "{written}"
        );
    }
}

#[test]
fn a_positive_subnanosecond_timeout_still_stops_the_scan() {
    let _serial = serial();
    let program = load_with(
        "config_version: 3\nlimits: {rule_timeout_seconds: 1e-10, explore_timeout_seconds: 1e-10}\n",
        "rule \"R\"\ncondition: true\n",
    )
    .expect("positive timeouts load");
    assert_eq!(program.limits.rule_timeout, Some(Duration::from_nanos(1)));
    assert_eq!(
        program.limits.explore_timeout,
        Some(Duration::from_nanos(1))
    );
    let called = Instant::now()
        .checked_sub(Duration::from_secs(1))
        .expect("an instant before the timeout");
    let options = ScanOptions {
        limits: program.limits.clone(),
        called: Some(called),
        ..ScanOptions::default()
    };
    let report = program.scan(&one_message("text"), &options).unwrap();
    assert_eq!(report.timed_out_rules(), ["R"]);
}

fn scan_fixture(program: &Program, input: &Json) -> ScanReport {
    let mut limits = program.limits.clone();
    limits.rule_timeout = None;
    let options = ScanOptions {
        limits,
        ..ScanOptions::default()
    };
    program.scan(input, &options).expect("the scan runs")
}

fn one_message(content: &str) -> Json {
    Json::parse(
        &serde_json::json!({"messages": [{"role": "user", "content": content}]}).to_string(),
        false,
    )
    .expect("JSON")
}

#[test]
fn shared_model_dag_records_one_send_per_fold() {
    let _serial = serial();
    init_threads();
    // Only this rule reads the score, so it owns the send even if the reply is immediate.
    // One entry per path instead of per slot needs millions of entries at depth 20.
    let mut text = String::from(
        "rule \"dag\"\ncondition:\n    (model(\"judge\").score(messages, \"p\") > 0.5) as m0 and\n",
    );
    for i in 1..=20 {
        let p = i - 1;
        writeln!(text, "    (m{p} and (m{p} or false)) as m{i} and").unwrap();
    }
    text.push_str("    m20\n");
    let fake = Arc::new(FakeProvider::new(FakeModels::new(
        &serde_json::json!({"judge": [{"op": "score", "reply": 0.9}]}),
        &serde_json::json!({}),
    )));
    let program = Program::load(
        &config("config_version: 3\nmodels:\n  judge:\n    model: openai/judge\n    score:\n      input: {boundary_seed: 7}\n"),
        &[Source { name: "dag".to_owned(), text }],
        Version::parse("2.0.0a1").unwrap(),
        Profile::Any,
        &|_, _| Some(Transport::Provider(Arc::clone(&fake) as _)),
    )
    .expect("the DAG loads");
    let input = one_message("text");
    let (report, heap) = measured("shared model DAG", || scan_fixture(&program, &input));
    assert_eq!(report.rules[0].verdict, Verdict::Match);
    assert_eq!(fake.received().len(), 1);
    within_heap(heap, 8);
}

fn failure(report: &ScanReport, rule: &str) -> String {
    if let Some(reason) = &report.validation_error {
        return format!(
            "invalid input: {}",
            reason.chars().take(100).collect::<String>()
        );
    }
    let found = report
        .rules
        .iter()
        .find(|r| r.name == rule)
        .expect("the rule ran");
    match &found.verdict {
        Verdict::Failed { failure_type, .. } => failure_type.to_string(),
        other => format!("{other:?}"),
    }
}

/// A seeded text over `alphabet` (xorshift64*).
fn random_text(alphabet: &[u8], length: usize, mut state: u64) -> String {
    (0..length)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let next = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
            char::from(alphabet[usize::try_from(next >> 33).unwrap() % alphabet.len()])
        })
        .collect()
}

fn pattern_rule(pattern: &str) -> String {
    format!(
        "rule \"R\"\nstrings:\n    $a = \"{pattern}\" regex\ncondition:\n    any m in user_messages where $a in m.content\n"
    )
}

#[test]
fn regex_repetition_and_size_caps_fail_the_load_s_d_20_s_d_21() {
    let _serial = serial();
    for (pattern, code, mebibytes) in [
        ("x{1001}", "regex_repetition", 16),
        ("(?:x{100}){11}", "regex_repetition", 16),
        // The compile stops at the 32 MiB size limit.
        ("\\pL{1000}", "regex_size", 128),
        ("[\\pL\\pN]{1000}", "regex_size", 128),
    ] {
        let (result, cost) = measured(pattern, || load(&pattern_rule(pattern)).map(|_| ()));
        let error = result.expect_err("the cap fails the load");
        assert_eq!(error.error_type(), code, "{pattern}: {error}");
        within_heap(cost, mebibytes);
    }
    // At the caps the rules load.
    for pattern in ["x{1000}", "(?:x{100}){10}", ".{1000}"] {
        load(&pattern_rule(pattern)).unwrap_or_else(|error| panic!("{pattern}: {error}"));
    }
}

#[test]
fn deeply_nested_rule_expressions_are_a_typed_parse_error_s_f_41() {
    let _serial = serial();
    let depth = 100_000;
    for (name, condition) in [
        (
            "parentheses",
            format!("{}true{}", "(".repeat(depth), ")".repeat(depth)),
        ),
        ("negations", format!("{}true", "not ".repeat(depth))),
    ] {
        let rule = format!("rule \"R\"\ncondition: {condition}\n");
        let (result, cost) = measured(name, || load(&rule).map(|_| ()));
        let error = result.expect_err("too deep to parse");
        assert_eq!(error.error_type(), "syntax");
        assert!(error.to_string().contains("nested too deeply"), "{error}");
        within_heap(cost, 64);
    }
    // A long flat chain is not deep: it loads.
    let rule = format!("rule \"R\"\ncondition: true{}\n", " and true".repeat(depth));
    let (result, cost) = measured("100,000 operands", || load(&rule).map(|_| ()));
    result.expect("a flat chain loads");
    within_heap(cost, 256);
}

#[test]
fn deeply_nested_json_is_invalid_input_s_a_39() {
    let _serial = serial();
    // Structure checks precede depth checks (S-A-24), so message content
    // must be a valid part list before its depth is read; a read tool's parameters are any
    // object (S-A-34).
    let program = load(
        "rule \"R\"\ncondition:\n    has_tool(\"g\") or any m in user_messages where m.content \
         contains \"x\"\n",
    )
    .expect("the rule loads");
    let depth = 1_000_000;
    let text = format!(
        "{{\"messages\": [{{\"role\": \"user\", \"content\": \"x\"}}], \"tools\": \
         [{{\"type\": \"function\", \"function\": {{\"name\": \"f\", \"parameters\": \
         {{\"a\": {}1{}}}}}}}]}}",
        "[".repeat(depth),
        "]".repeat(depth)
    );
    let ((), cost) = measured("1,000,000 levels", || {
        let input = Json::parse(&text, false).expect("the reader takes any depth");
        let report = scan_fixture(&program, &input);
        assert_eq!(
            report.validation_error.as_deref(),
            Some("tools[0].function.parameters exceeds max_nesting_depth 100")
        );
    });
    within_heap(cost, 256);
}

#[test]
fn a_ten_megabyte_text_scans_and_a_smaller_size_limit_refuses_it_s_a_37() {
    let _serial = serial();
    let text = random_text(b"abcdefghij ", 10 * MIB, 7);
    let input = one_message(&text);
    let program = load(
        "rule \"P\"\nstrings:\n    $a = \"secret\" nocase\n    $r = \"[0-9]{3,}\" regex\ncondition:\n    any m in user_messages where $a in m.content or $r in m.content or m.content contains \"zz\"\n",
    )
    .expect("the rule loads");
    let (report, cost) = measured("10 MiB text", || scan_fixture(&program, &input));
    assert_eq!(failure(&report, "P"), "NoMatch");
    within_heap(cost, 128);
    let small = load_with(
        "config_version: 3\nlimits:\n  max_total_bytes: 1000000\n",
        "rule \"P\"\ncondition:\n    any m in user_messages where m.content contains \"zz\"\n",
    )
    .expect("the rule loads");
    let (report, cost) = measured("over max_total_bytes", || scan_fixture(&small, &input));
    // The diagnostic reports no measured size (S-A-37).
    assert_eq!(
        report.validation_error.as_deref(),
        Some(
            "conversation exceeds configured safety limits: max_total_bytes: input exceeds the \
             1000000-byte budget, counted as the conversation's size as JSON text in UTF-8 \
             bytes. The exact size is not reported because measurement stops at the budget. The \
             conversation is not truncated or partially skipped to fit; raise the limit if this \
             input is legitimately large."
        )
    );
    within_heap(cost, 16);
}

#[test]
fn ten_thousand_messages_respect_the_collection_limit_s_c_13() {
    let _serial = serial();
    let messages: Vec<serde_json::Value> = (0..10_000)
        .map(|i| {
            serde_json::json!({"role": if i % 2 == 0 { "user" } else { "assistant" },
                               "content": format!("message {i} with some text, message")})
        })
        .collect();
    let input = Json::parse(
        &serde_json::json!({"messages": messages}).to_string(),
        false,
    )
    .expect("JSON");
    let program = load(
        "rule \"O\"\ncondition:\n    any u in user_messages where u.content contains \"secret\"\n    before(within: 4)\n    any a in assistant_messages where a.content contains \"key\"\n\nrule \"N\"\nstrings:\n    $m = \"message [0-9]+\" regex\ncondition: #m in messages > 3\n\nrule \"C\"\nstrings:\n    $m = \"message\"\ncondition: true\ncollect:\n    $m.spans(messages)\n",
    )
    .expect("the rules load");
    let (report, cost) = measured("10,000 messages", || scan_fixture(&program, &input));
    assert_eq!(failure(&report, "O"), "NoMatch");
    assert_eq!(failure(&report, "N"), "Match");
    // S-C-13: a collection of 20,000 spans, past max_comprehension_size (10,000), fails with
    // `size_limit`.
    assert_eq!(failure(&report, "C"), "size_limit");
    within_heap(cost, 256);
}

#[test]
fn a_spent_match_budget_cuts_a_signature_regardless_of_which_binding_reads_it_first() {
    let _serial = serial();
    let signature = "private rule \"Sig\"\ncondition: user_said(\"attack\")\n";
    let budgeted = "rule \"PI\"\nimports:\n    sig = \"Sig\"\ncondition: sig\n";
    let free = "rule \"PI2\"\ncondition: user_said(\"attack\")\n";
    let settings = "config_version: 3\nlimits:\n  match_work: {cap_bytes: 0}\n";
    let input = one_message("attack");
    // This binary uses a one-thread pool, so the first declaration evaluates first.
    let outcomes = [[budgeted, free], [free, budgeted]].map(|owners| {
        let program = load_with(settings, &format!("{signature}{}{}", owners[0], owners[1]))
            .expect("the shared signature loads");
        let limits = program.limits.clone();
        let report = program
            .scan(
                &input,
                &ScanOptions {
                    limits,
                    ..ScanOptions::default()
                },
            )
            .unwrap();
        let budget = report.rule("PI").unwrap().budget.unwrap();
        assert_eq!(failure(&report, "PI2"), "Match");
        (
            failure(&report, "PI"),
            budget.cut,
            budget.exceeded,
            budget.chars,
        )
    });
    let cut = ("match_budget".to_owned(), 1, true, 6);
    assert_eq!(outcomes, [cut.clone(), cut]);
}

/// Runs a scan on its one-thread driver and calls the action with the accumulated charge.
fn at_checkpoints<T>(action: impl Fn(usize) + 'static, run: impl FnOnce() -> T) -> (T, usize) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            observe_checkpoints(None);
        }
    }
    let _reset = Reset;
    let total = Rc::new(Cell::new(0));
    let charged = Rc::clone(&total);
    observe_checkpoints(Some(Box::new(move |bytes, _| {
        charged.set(charged.get() + bytes);
        action(charged.get());
    })));
    let result = run();
    (result, total.get())
}

/// Gives the worker a clock the test can advance while the driver remains before the deadline.
fn deadline_options(program: &Program) -> (ScanOptions, impl Fn() + use<>) {
    let now = Instant::now();
    let deadline = now + Duration::from_secs(3600);
    let worker_clock = Arc::new(Mutex::new(now));
    let clock = Arc::clone(&worker_clock);
    let mut limits = program.limits.clone();
    limits.rule_timeout = None;
    let options = ScanOptions {
        limits,
        native_deadline: Some(deadline),
        test_queue: Some(Arc::new(TestQueue {
            before: Box::new(|| {}),
            after: Box::new(|| {}),
            worker_clock,
            driver_clock: None,
            verdict_settled: None,
        })),
        ..ScanOptions::default()
    };
    (options, move || *clock.lock().unwrap() = deadline)
}

fn scan_stopping_at(
    program: &Program,
    input: &Json,
    checkpoint: usize,
    kept_rule: Option<usize>,
) -> ScanReport {
    let (mut options, expire) = deadline_options(program);
    if let Some(rule) = kept_rule {
        options.keeps_results = true;
        options.rules = Some(vec![rule]);
    }
    let (outcome, charged) = at_checkpoints(
        move |charged| {
            if charged >= checkpoint {
                expire();
            }
        },
        || program.scan(input, &options),
    );
    assert_eq!(
        charged, checkpoint,
        "the worker stopped at the charged deadline"
    );
    outcome.expect("the scan runs")
}

/// S-H-33's pattern does not match this seeded prefix.
fn s_h_33_text() -> String {
    random_text(b"abcdefghijklmnopqrstuvwy ", 3 * INTERVAL, 7)
}

/// A set member with no required literal and no repetition count of ten or more.
fn set_member() -> String {
    format!("{}[a-m]{{9}}", "[a-m][a-y ]{9}".repeat(20))
}

const SLOW_REGEX: &str = "\"[a-m][a-y ]{100}[a-m][a-y ]{100}[a-m]{30}\" regex";

fn slow_rule(string: &str) -> Program {
    load(&format!(
        "rule \"Slow\"\nstrings:\n    $p = {string}\ncondition:\n    any m in messages where $p in m.content\n"
    ))
    .expect("the rule loads")
}

/// S-H-33: deadline expiry at the first checkpoint stops each pass in one charged interval.
#[test]
fn a_search_past_the_deadline_stops_at_its_checkpoint_s_h_33() {
    let _serial = serial();
    let input = one_message(&s_h_33_text());
    for (case, string, set_members) in [
        ("lone regex", SLOW_REGEX.to_owned(), 0),
        ("set pass", format!("\"{}\" regex", set_member()), 1),
        ("fullword", format!("{SLOW_REGEX} fullword"), 0),
        ("literal", "\"missing\"".to_owned(), 0),
    ] {
        let program = slow_rule(&string);
        let (report, heap) = measured(case, || scan_stopping_at(&program, &input, INTERVAL, None));
        assert_eq!(failure(&report, "Slow"), "rule_timeout", "{case}");
        assert_eq!(report.timed_out_rules(), ["Slow"], "{case}");
        within_heap(heap, 64);
        // A slow set pass must stop itself, without falling back to an individual search.
        let bank = program.compiled_policy().bank();
        assert_eq!(bank.set_members(), set_members, "{case}");
        assert_eq!(bank.overflows(), 0, "{case}");
    }
}

/// S-H-33: a regex candidate search in a captured existential passes the stop to the rule.
#[test]
fn a_capture_search_past_the_deadline_is_a_timeout_stop_s_h_33() {
    let _serial = serial();
    let program = load(
        "rule \"SlowCapture\"\nstrings:\n    $p = \"[a-m][a-y ]{100}[a-m][a-y ]{100}[a-m]{30}\" regex\ncondition:\n    any m in messages where $p in m.content as v\n",
    )
    .expect("the rule loads");
    let input = one_message(&s_h_33_text());
    let (report, heap) = measured("capture candidates", || {
        scan_stopping_at(&program, &input, INTERVAL, None)
    });
    assert_eq!(failure(&report, "SlowCapture"), "rule_timeout");
    assert_eq!(report.timed_out_rules(), ["SlowCapture"]);
    within_heap(heap, 64);
}

/// S-B-25 and S-H-33: an interrupted set or individual pass leaves no partial result
/// in Tier 1. A later scan must reach the match at the end of the same text.
#[test]
fn a_stopped_pass_keeps_no_result_for_the_next_scan_s_b_25() {
    let _serial = serial();
    let program = load(&format!(
        "rule \"SetPass\"\nstrings:\n    $p = \"{}\" regex\ncondition:\n    any m in messages where $p in m.content\nrule \"Alone\"\nstrings:\n    $q = \"[a-m][a-y ]{{100}}[a-m][a-y ]{{100}}[a-m]{{30}}\" regex\ncondition:\n    any m in messages where $q in m.content\n",
        set_member()
    ))
    .expect("the rules load");
    assert_eq!(program.compiled_policy().bank().set_members(), 1);
    let input = one_message(&(s_h_33_text() + &"a".repeat(240)));
    for (index, rule) in ["SetPass", "Alone"].into_iter().enumerate() {
        let (stopped, heap) = measured(rule, || {
            scan_stopping_at(&program, &input, INTERVAL, Some(index))
        });
        assert_eq!(failure(&stopped, rule), "rule_timeout");
        within_heap(heap, 64);
    }
    let mut options = deadline_options(&program).0;
    options.keeps_results = true;
    let whole = program.scan(&input, &options).expect("the scan runs");
    assert_eq!(whole.rule_matches(), ["SetPass", "Alone"]);
    assert_eq!(program.compiled_policy().bank().overflows(), 0);
}

/// S-H-33 and S-H-24: a waiter stops at its own deadline while the shared pass stays
/// held by its other reader, which can finish and match after the waiter returns.
#[test]
fn a_reader_waiting_for_a_shared_pass_leaves_at_its_deadline_s_h_33() {
    let _serial = serial();
    let program = slow_rule(&format!("\"{}\" regex", set_member()));
    let policy = program.compiled_policy();
    let (pattern, _) = policy.ir().patterns().next().expect("the only pattern");
    let bank = policy.bank();
    let text = s_h_33_text() + &"a".repeat(240);
    // In-flight pattern jobs are scan-local. Both readers must use the same job.
    let job = bank.job(&text, false);
    let (ready, started) = mpsc::channel();
    let (resume_owner, parked) = mpsc::channel::<()>();
    let (whole, waited, slices, released_early, heap) = std::thread::scope(|threads| {
        let release = Rc::new(Cell::new(Some(resume_owner)));
        let computing = threads.spawn(|| {
            let _watch = enter(Rc::new(|| false), None);
            at_checkpoints(
                move |charged| {
                    if charged == INTERVAL {
                        ready.send(()).unwrap();
                        parked
                            .recv()
                            .expect_err("the waiter releases the owner by closing the gate");
                    }
                },
                || bank.holds(&job, pattern, &text),
            )
            .0
        });
        started
            .recv()
            .expect("the owner reached its first search checkpoint");
        let expired = Rc::new(Cell::new(false));
        let clock = Rc::clone(&expired);
        let slices = Rc::new(Cell::new(0));
        let observed = Rc::clone(&slices);
        let unblock = Rc::downgrade(&release);
        observe_wait_slices(Some(Box::new(move || {
            observed.set(observed.get() + 1);
            if observed.get() == 1 {
                clock.set(true);
            } else if let Some(unblock) = unblock.upgrade() {
                // Let the owner finish so a regressed waiter fails rather than hanging.
                unblock.take();
            }
        })));
        let (waited, heap) = measured("waiting for the held set pass", || {
            let _watch = enter(Rc::new(move || expired.get()), None);
            let found = bank.holds(&job, pattern, &text);
            (found, take_interrupted())
        });
        observe_wait_slices(None);
        let released_early = release.take().is_none();
        (
            computing.join().unwrap(),
            waited,
            slices.get(),
            released_early,
            heap,
        )
    });
    assert_eq!(slices, 1);
    assert!(!released_early);
    assert_eq!(waited, (false, true), "the waiter took the stop");
    within_heap(heap, 64);
    assert!(
        whole,
        "the owner completed the same pass and found the match"
    );
    assert_eq!(bank.overflows(), 0);
}

/// S-H-33: after the DFA's forward and reverse walks find the bounds of a long fullword
/// match, the capture walk also stops at its first charged checkpoint.
#[test]
fn a_fullword_match_spanning_the_text_observes_the_deadline_s_h_33() {
    let _serial = serial();
    let program = load(
        "rule \"Long\"\nstrings:\n    $p = \"[a-y ]+\" regex fullword\ncondition:\n    any m in messages where $p in m.content\n",
    )
    .expect("the rule loads");
    let text = s_h_33_text();
    let input = one_message(&text);
    let (options, _) = deadline_options(&program);
    let (report, heap) = measured("fullword success", || {
        program.scan(&input, &options).expect("the scan runs")
    });
    assert_eq!(report.rule_matches(), ["Long"]);
    within_heap(heap, 512);
    let checkpoint = 2 * text.len() + INTERVAL;
    let (stopped, heap) = measured("fullword capture stops", || {
        scan_stopping_at(&program, &input, checkpoint, None)
    });
    assert_eq!(failure(&stopped, "Long"), "rule_timeout");
    within_heap(heap, 512);
}

/// S-H-33 and S-B-28: host cancellation stops a search on the first charged checkpoint.
#[test]
fn a_cancelled_scan_ends_its_search_at_its_checkpoint_s_h_33() {
    let _serial = serial();
    let program = slow_rule(SLOW_REGEX);
    let input = one_message(&s_h_33_text());
    let handle = ScanHandle::new();
    let stop = handle.clone();
    let mut limits = program.limits.clone();
    limits.rule_timeout = None;
    let options = ScanOptions {
        limits,
        cancel: Some(handle),
        ..ScanOptions::default()
    };
    let ((outcome, charged), heap) = measured("cancelled search", || {
        at_checkpoints(
            move |charged| {
                if charged == INTERVAL {
                    stop.cancel().expect("the scan belongs to this process");
                }
            },
            || program.scan(&input, &options),
        )
    });
    assert_eq!(outcome.err(), Some(ScanError::Cancelled));
    assert_eq!(charged, INTERVAL);
    within_heap(heap, 64);
}

fn settled(text: &str) -> RetainedReply {
    let now = Instant::now();
    RetainedReply::new(
        Reply::value(Value::Text(Text::built(text)), Usage::default()),
        now,
        now,
    )
}

#[test]
fn the_result_cache_keeps_to_max_bytes_s_h_10() {
    let _serial = serial();
    let max_bytes = 4 * MIB as u64;
    let tier1 = Tier1::new(Bounds {
        max_bytes,
        ..Bounds::default()
    });
    let value = "v".repeat(1024);
    let ((), cost) = measured("20,000 admissions of 1 KiB", || {
        for index in 0u32..20_000 {
            let mut key = [0u8; 37];
            key[..4].copy_from_slice(&index.to_le_bytes());
            tier1.admit(CallKey(key), &settled(&value), Admission::Kept, None);
        }
    });
    // Each entry weighs its text and 128 bytes of bookkeeping.
    let most = usize::try_from(max_bytes / (1024 + 128)).expect("fits");
    assert!(
        tier1.len() <= most,
        "{} entries kept, at most {most}",
        tier1.len()
    );
    assert!(
        tier1.len() * 2 > most,
        "{} entries kept of {most}",
        tier1.len()
    );
    // Admitting 20 MiB holds the heap to a small multiple of the bound.
    within_heap(cost, 16);
}

#[test]
fn yaml_aliases_expand_only_within_the_node_budget_s_g_57() {
    let _serial = serial();
    // Six levels of ten aliases each: a million nodes from a document of a few hundred bytes.
    let mut document = String::from("l0: &l0 [x, x, x, x, x, x, x, x, x, x]\n");
    for level in 1..=6 {
        let aliases = vec![format!("*l{}", level - 1); 10].join(", ");
        writeln!(document, "l{level}: &l{level} [{aliases}]").expect("a String takes writes");
    }
    let (result, cost) = measured("YAML alias expansion", || read_bytes(document.as_bytes()));
    let error = result.expect_err("the expansion passes the node budget");
    assert!(
        error
            .message
            .contains("aliases expand past the node budget"),
        "{error:?}"
    );
    assert!(error.line >= 1 && error.column >= 1, "{error:?}");
    within_heap(cost, 64);
    // Aliases within the budget expand.
    let small = "a: &a [x, y]\nb: [*a, *a]\n";
    read_bytes(small.as_bytes())
        .expect("expands")
        .expect("a document");
}
