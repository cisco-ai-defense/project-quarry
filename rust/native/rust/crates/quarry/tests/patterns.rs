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

//! Pattern-bank grouping and equivalence to individual searches. Long searches stay in process.

use std::sync::Arc;

use quarry::load::{Environment, Policy, Source, Version, load};
use quarry::pattern::compiled::Compiled;
use quarry::pattern::{Bank, Search};

#[test]
fn the_public_union_returns_sorted_distinct_ranges() {
    let ranges: Vec<(usize, usize)> =
        quarry::pattern::compiled::union(vec![(3, 7), (1, 4), (3, 7), (1, 5), (1, 4)]);

    assert_eq!(ranges, [(1, 4), (1, 5), (3, 7)]);
}

fn policy(strings: &[String], condition: &str) -> Policy {
    let mut body = String::new();
    for line in strings {
        body.push_str("    ");
        body.push_str(line);
        body.push('\n');
    }
    let text = format!("rule \"R\"\nstrings:\n{body}condition:\n    {condition}\n");
    let environment = Environment::empty(Version::parse("2.0.0a1").expect("a version"));
    load(
        &[Source {
            name: "inline:0".to_owned(),
            text,
        }],
        &environment,
    )
    .unwrap_or_else(|error| panic!("{error}"))
}

#[test]
fn set_admission_follows_python_set_admits() {
    // PM-36: a count to 10 or more, a repetition inside a repetition, a repetition over a
    // broad class and an anchored regex stay out; the others join.
    let strings: Vec<String> = [
        "abc",
        "a{10}",
        "(?:ab+)+",
        ".+x",
        "[^a]*b",
        "\\W+",
        "^abc",
        "a[0-9]{2,5}",
        "x|yz",
        "[\\W]+x",
        "[\\d\\S]+y",
        "(?-u:\\b)ab(?-u:\\b)",
    ]
    .iter()
    .enumerate()
    .map(|(index, pattern)| format!("$r{index} = \"{pattern}\" regex"))
    .collect();
    let policy = policy(
        &strings,
        "any m in user_messages where any of ($r*) in m.content",
    );
    // An ASCII word boundary keeps a regex in the set (S-D-15).
    assert_eq!(policy.bank().set_members(), 4);
}

/// A small deterministic generator, so the property runs the same cases every time.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, below: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(self.0 >> 33).expect("31 bits fit") % below
    }

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[self.next(items.len())]
    }
}

const ATOMS: [&str; 16] = [
    "a", "b", "ab", "\\d", "\\w", "[a-c]", "[^a]", ".", "\\s", "K", "é", "\u{130}", "x", "\\.",
    "_", "-",
];
const QUANTIFIERS: [&str; 7] = ["", "", "*", "+", "?", "{1,2}", "+?"];
const CHARS: [&str; 14] = [
    "a", "b", "c", "A", "K", "\u{212a}", "é", "\u{130}", " ", ".", "1", "-", "_", "x",
];

fn regex(rng: &mut Lcg) -> String {
    let mut out = String::new();
    for _ in 0..=rng.next(3) {
        out.push_str(rng.pick(&ATOMS));
        out.push_str(rng.pick(&QUANTIFIERS));
    }
    if rng.next(4) == 0 {
        out = format!("{out}|{}", rng.pick(&ATOMS));
    }
    out
}

#[test]
fn every_shortcut_gives_the_result_of_each_pattern_alone() {
    // S-D-36: the set pass, the literal pass and the required-literal guard skip only searches
    // whose result they prove.
    let mut rng = Lcg(7);
    for round in 0..40 {
        let mut strings = Vec::new();
        for index in 0..30 {
            let modifiers = match rng.next(6) {
                0 => " nocase",
                1 => " fullword",
                2 => " nocase fullword",
                _ => "",
            };
            let declaration = if rng.next(5) == 0 {
                let literal: String = (0..=rng.next(2)).map(|_| rng.pick(&CHARS)).collect();
                format!("$s{index} = \"{literal}\"{modifiers}")
            } else {
                format!("$s{index} = \"{}\" regex{modifiers}", regex(&mut rng))
            };
            strings.push(declaration);
        }
        let policy = policy(
            &strings,
            "any m in user_messages where any of ($s*) in m.content",
        );
        for _ in 0..25 {
            let length = rng.next(12);
            let text: String = (0..length).map(|_| rng.pick(&CHARS)).collect();
            let job = policy.bank().job(&text, true);
            for (id, pattern) in policy.ir().patterns() {
                let compiled = Compiled::new(pattern).expect("the string compiled at load");
                let mut alone = Vec::new();
                for search in &compiled.searches {
                    alone.extend(
                        search
                            .matches(
                                &text,
                                || Arc::new(quarry::pattern::fold::Lowered::new(&text)),
                                None,
                                None,
                            )
                            .expect("no stop is observed"),
                    );
                }
                let alone = quarry::pattern::compiled::union(alone);
                assert_eq!(
                    policy.bank().holds(&job, id, &text),
                    !alone.is_empty(),
                    "round {round}: {:?} in {text:?}",
                    pattern.patterns
                );
                assert_eq!(
                    policy.bank().sequence(&job, id, &text, None),
                    alone,
                    "round {round}: {:?} in {text:?}",
                    pattern.patterns
                );
                if let Some(cap) = (!alone.is_empty()).then(|| 1 + rng.next(alone.len())) {
                    assert_eq!(
                        policy.bank().sequence(&job, id, &text, Some(cap)).len(),
                        cap.min(alone.len())
                    );
                }
            }
        }
    }
}

#[test]
fn a_long_text_keeps_its_job_in_the_process() {
    // PM-46, PM-47: a text of 4,096 bytes or more keeps its completed pass results in Tier 1
    // (each Job itself is scan-local so Tier 1 holds only immutable completed results); a
    // shorter text or `keep = false` is not retained.
    let policy = policy(
        &[
            "$a = \"needle\"".to_owned(),
            "$b = \"n[a-z]+e\" regex".to_owned(),
        ],
        "any m in user_messages where $a in m.content or $b in m.content",
    );
    let cache = quarry::services::cache::Cache::new(quarry::services::cache::Bounds::default());
    let tier1 = cache.tier1();
    let (first, _) = policy.ir().patterns().next().expect("a string");

    let long = format!("{}needle", "x".repeat(5000));
    let job1 = policy.bank().job_in(&tier1, &long, true);
    let job2 = policy.bank().job_in(&tier1, &long, true);
    assert!(!Arc::ptr_eq(&job1, &job2));
    assert!(tier1.is_empty());
    assert!(policy.bank().holds(&job1, first, &long));
    assert_eq!(tier1.len(), 1);
    assert!(policy.bank().holds(&job2, first, &long));
    assert_eq!(tier1.len(), 1);

    let short = "a needle";
    assert!(
        policy
            .bank()
            .holds(&policy.bank().job_in(&tier1, short, true), first, short)
    );
    assert_eq!(tier1.len(), 1);

    let unkept_long = format!("{}needle", "y".repeat(5000));
    assert!(policy.bank().holds(
        &policy.bank().job_in(&tier1, &unkept_long, false),
        first,
        &unkept_long
    ));
    assert_eq!(tier1.len(), 1);
}

#[test]
fn a_regex_outside_the_set_is_guarded_by_its_required_literal() {
    // PM-41: `secret[0-9]{12}` stays out of the set (a count of 12), and its required literal
    // decides a text without it.
    let policy = policy(
        &["$k = \"secret[0-9]{12}\" regex".to_owned()],
        "any m in user_messages where $k in m.content",
    );
    assert_eq!(policy.bank().set_members(), 0);
    let (id, pattern) = policy.ir().patterns().next().expect("a string");
    let compiled = Compiled::new(pattern).expect("it compiles");
    let Search::Regex(regex) = &compiled.searches[0] else {
        panic!("a regex search");
    };
    assert_eq!(
        regex
            .shape
            .required
            .as_ref()
            .map(|needle| needle.text.as_str()),
        Some("secret")
    );
    let text = "no such word, 123456789012";
    assert!(
        !policy
            .bank()
            .holds(&policy.bank().job(text, true), id, text)
    );
    let text = "secret123456789012";
    assert!(
        policy
            .bank()
            .holds(&policy.bank().job(text, true), id, text)
    );
}

#[test]
fn a_valid_check_filters_only_its_own_string() {
    // S-D-12: `$a` and `$b` share a pattern, and only `$a` has a `valid` check, so reading one
    // never changes what the other finds, in either order and across policies that keep the
    // same long text's job.
    let strings = [
        "$a = \"[0-9]{9}\" regex valid \"aba_routing_number\"".to_owned(),
        "$b = \"[0-9]{9}\" regex".to_owned(),
    ];
    let both = policy(
        &strings,
        "any m in user_messages where $a in m.content or $b in m.content",
    );
    let plain = policy(
        &strings[1..],
        "any m in user_messages where $b in m.content",
    );
    let id = |policy: &Policy, valid: bool| {
        policy
            .ir()
            .patterns()
            .find(|(_, pattern)| pattern.valid.is_some() == valid)
            .map(|(id, _)| id)
            .expect("the string")
    };
    let (a, b) = (id(&both, true), id(&both, false));
    for text in [
        "id 123456789 here".to_owned(),
        format!("{} id 123456789", "x".repeat(5000)),
    ] {
        let job = both.bank().job(&text, true);
        assert_eq!(both.bank().sequence(&job, a, &text, None), Vec::new());
        assert!(both.bank().holds(&job, b, &text));
        let job = both.bank().job(&text, true);
        assert!(both.bank().holds(&job, b, &text));
        assert!(!both.bank().holds(&job, a, &text));
        let job = plain.bank().job(&text, true);
        assert!(plain.bank().holds(&job, id(&plain, false), &text));
    }
}

#[test]
fn a_set_pass_that_gives_up_leaves_every_result_as_searched_alone() {
    // PM-36: with a set cache too small for the texts, the pass gives up, the bank counts the
    // move, and every string still has the matches it has alone.
    let strings: Vec<String> = [
        "[a-c]x[a-c]",
        "b[a-z]c",
        "x[0-9a-f]{2,5}y",
        "q[a-z]+z",
        "(?:ab|cd)e",
        "k[^ ]m",
    ]
    .iter()
    .enumerate()
    .map(|(index, pattern)| format!("$r{index} = \"{pattern}\" regex"))
    .collect();
    let policy = policy(
        &strings,
        "any m in user_messages where any of ($r*) in m.content",
    );
    let bank = Bank::with_set_cache(policy.ir(), 0).expect("the bank builds");
    assert!(bank.set_members() > 0);
    let mut rng = Lcg(7);
    let alphabet = [
        "a", "b", "c", "x", "y", "q", "z", "e", "d", "k", "m", "0", "f", " ",
    ];
    for _ in 0..40 {
        let text: String = (0..2000).map(|_| rng.pick(&alphabet)).collect();
        let job = bank.job(&text, true);
        for (id, pattern) in policy.ir().patterns() {
            let compiled = Compiled::new(pattern).expect("the string compiled at load");
            let alone: Vec<_> = compiled.searches[0]
                .matches(
                    &text,
                    || Arc::new(quarry::pattern::fold::Lowered::new(&text)),
                    None,
                    None,
                )
                .expect("no stop is observed");
            assert_eq!(bank.holds(&job, id, &text), !alone.is_empty());
            assert_eq!(bank.sequence(&job, id, &text, None), alone);
        }
    }
    assert!(bank.overflows() > 0, "the pass gave up on some text");
}

#[test]
fn a_regex_nests_at_most_a_thousand_levels() {
    // S-D-14m, C-136: `a` inside 1,000 `(?:...)` groups loads and matches; inside 1,001 it is
    // `regex_syntax`.
    let nested = |depth: usize| format!("{}a{}", "(?:".repeat(depth), ")".repeat(depth));
    let deepest = policy(
        &[format!("$a = \"{}\" regex", nested(1000))],
        "any m in user_messages where $a in m.content",
    );
    let (id, _) = deepest.ir().patterns().next().expect("a string");
    assert!(
        deepest
            .bank()
            .holds(&deepest.bank().job("a", true), id, "a")
    );
    let text = format!(
        "rule \"R\"\nstrings:\n    $a = \"{}\" regex\ncondition:\n    any m in user_messages where $a in m.content\n",
        nested(1001)
    );
    let environment = Environment::empty(Version::parse("2.0.0a1").expect("a version"));
    let error = load(
        &[Source {
            name: "inline:0".to_owned(),
            text,
        }],
        &environment,
    )
    .expect_err("1,001 levels do not load");
    assert_eq!(error.code, Some("regex_syntax"), "{error}");
}

fn load_error(string: &str) -> quarry::load::LoadError {
    let text = format!(
        "rule \"R\"\nstrings:\n    {string}\ncondition:\n    any m in user_messages where $a in m.content\n"
    );
    let environment = Environment::empty(Version::parse("2.0.0a1").expect("a version"));
    load(
        &[Source {
            name: "inline:0".to_owned(),
            text,
        }],
        &environment,
    )
    .expect_err("the pattern does not load")
}

#[test]
fn a_pattern_the_crate_rejects_is_regex_syntax_with_the_crate_message() {
    // S-D-14: the crate's message, then the characters of the pattern it is about, counted in
    // code points.
    for (string, message) in [
        (
            r#"$a = "a{" regex"#,
            "unclosed counted repetition (characters 1..2)",
        ),
        (
            r#"$a = "é{" regex"#,
            "unclosed counted repetition (characters 1..2)",
        ),
        (
            r#"$a = "a(?=b)" regex"#,
            "look-around, including look-ahead and look-behind, is not supported",
        ),
        (r#"$a = "\Qa\E" regex"#, "unrecognized escape sequence"),
    ] {
        let error = load_error(string);
        assert_eq!(error.code, Some("regex_syntax"), "{string}: {error}");
        assert!(error.to_string().contains(message), "{string}: {error}");
    }
    // S-D-20: a count too large for the crate to read is over the cap.
    let error = load_error(r#"$a = "x{99999999999}" regex"#);
    assert_eq!(error.code, Some("regex_repetition"), "{error}");
}

const BOUNDARY_ATOMS: [&str; 14] = [
    "(?-u:\\b)",
    "(?-u:\\B)",
    "(?-u:\\<)",
    "(?-u:\\>)",
    "(?-u:\\b{start-half})",
    "a",
    "ab",
    "\\w",
    "\\s",
    "\\d",
    "é",
    "K",
    "[^a]",
    ".",
];
const UNICODE_CHARS: [&str; 12] = [
    "a", "b", "é", "K", "\u{212a}", "\u{17f}", "\u{a0}", " ", "\u{663}", "1", "-", "\u{3164}",
];

#[test]
fn a_regex_with_an_ascii_word_boundary_finds_what_the_crate_finds() {
    // S-D-15, S-D-28, PM-36: a regex with `(?-u:\b)` and its kin joins the set; its matches,
    // and `~` on it, are the crate's, on texts outside ASCII too, and a `fullword` one finds
    // what its search alone finds.
    let mut rng = Lcg(11);
    for round in 0..30 {
        let mut strings = Vec::new();
        let mut tildes = Vec::new();
        for index in 0..20 {
            let mut pattern = String::new();
            for _ in 0..=rng.next(4) {
                pattern.push_str(rng.pick(&BOUNDARY_ATOMS));
                pattern.push_str(rng.pick(&QUANTIFIERS));
            }
            let nocase = rng.next(3) == 0;
            let fullword = rng.next(4) == 0;
            let mut modifiers = String::new();
            if nocase {
                modifiers.push_str(" nocase");
            }
            if fullword {
                modifiers.push_str(" fullword");
            } else {
                // `~` reads a `regex` string without `fullword` (S-D-28).
                tildes.push(format!(" or m.content ~ $s{index}"));
            }
            strings.push(format!("$s{index} = \"{pattern}\" regex{modifiers}"));
        }
        let policy = policy(
            &strings,
            &format!(
                "any m in user_messages where (any of ($s*) in m.content{})",
                tildes.concat()
            ),
        );
        for _ in 0..25 {
            let length = rng.next(14);
            let text: String = (0..length).map(|_| rng.pick(&UNICODE_CHARS)).collect();
            let job = policy.bank().job(&text, true);
            for (id, string) in policy.ir().patterns() {
                let (pattern, nocase) = (&string.patterns[0], string.nocase);
                // `~` and `in` read one search; either may run first (S-D-7, S-D-28).
                let tilde_first = rng.next(2) == 0;
                let mut early = None;
                if !tilde_first {
                    early = Some(policy.bank().holds(&job, id, &text));
                }
                let found = if string.fullword {
                    let compiled = Compiled::new(string).expect("the string compiled at load");
                    let mut alone = Vec::new();
                    for search in &compiled.searches {
                        alone.extend(
                            search
                                .matches(
                                    &text,
                                    || Arc::new(quarry::pattern::fold::Lowered::new(&text)),
                                    None,
                                    None,
                                )
                                .expect("no stop is observed"),
                        );
                    }
                    quarry::pattern::compiled::union(alone)
                } else {
                    let crate_regex = regex::RegexBuilder::new(pattern)
                        .case_insensitive(nocase)
                        .build()
                        .expect("the dialect is the crate's");
                    assert_eq!(
                        policy.bank().tilde(&job, pattern, nocase, &text),
                        Ok(crate_regex.find(&text).is_some()),
                        "round {round}: {pattern:?} nocase {nocase} ~ {text:?}"
                    );
                    quarry::pattern::compiled::union(
                        crate_regex
                            .find_iter(&text)
                            .filter(|found| !found.is_empty())
                            .map(|found| (found.start(), found.end()))
                            .collect(),
                    )
                };
                assert_eq!(
                    early.unwrap_or_else(|| policy.bank().holds(&job, id, &text)),
                    !found.is_empty(),
                    "round {round}: {pattern:?} nocase {nocase} fullword {} in {text:?}",
                    string.fullword
                );
                assert_eq!(
                    policy.bank().sequence(&job, id, &text, None),
                    found,
                    "round {round}: {pattern:?} nocase {nocase} fullword {} in {text:?}",
                    string.fullword
                );
            }
        }
    }
}

fn load_text(text: String) -> Result<Policy, quarry::load::LoadError> {
    let environment = Environment::empty(Version::parse("2.0.0a1").expect("a version"));
    load(
        &[Source {
            name: "inline:0".to_owned(),
            text,
        }],
        &environment,
    )
}

#[test]
fn a_unicode_boundary_search_can_stop_inside_one_long_match() {
    use std::rc::Rc;

    use quarry::pattern::interrupt::{self, INTERVAL};
    use quarry::pattern::stepped::Halt;

    let search = quarry::pattern::compiled::tilde(r"\b(é+)β\b", false).unwrap();
    let long = "é".repeat(INTERVAL) + "β";
    let ranges = |text| search.matches(text, || unreachable!(), None, None);
    {
        let _scope = interrupt::enter(Rc::new(|| false), None);
        for text in ["éβ", long.as_str()] {
            assert_eq!(search.is_match(text), Ok(true));
            assert_eq!(ranges(text).unwrap(), [(0, text.len())]);
        }
    }
    // A single charge after the entire search is too late, even if it reports a stop.
    interrupt::observe_checkpoints(Some(Box::new(|bytes, _| assert_eq!(bytes, INTERVAL))));
    let _scope = interrupt::enter(Rc::new(|| true), None);
    assert_eq!(search.is_match(&long), Err(Halt::Stopped));
    assert!(interrupt::take_interrupted());
    assert!(ranges(&long).is_err());
    interrupt::observe_checkpoints(None);
}

#[test]
fn a_unicode_word_boundary_uses_the_unicode_word_class() {
    let loaded = policy(
        &[r#"$a = "\bcafé\b" regex"#.to_owned()],
        "any m in user_messages where $a in m.content or m.content ~ $a",
    );
    let (id, _) = loaded.ir().patterns().next().expect("a string");
    let bank = loaded.bank();
    let text = " ".repeat(quarry::pattern::interrupt::INTERVAL) + "café";
    let _scope = quarry::pattern::interrupt::enter(std::rc::Rc::new(|| false), None);
    assert_eq!(
        bank.tilde(&bank.job(&text, false), r"\bcafé\b", false, &text),
        Ok(true)
    );
    assert!(bank.holds(&bank.job("café", true), id, "café"));
    assert!(!bank.holds(&bank.job("caféine", true), id, "caféine"));
    // A `\b` inside a class is no boundary: the crate rejects the escape there. An escaped
    // backslash before `b` is the two characters.
    let error = load_error(r#"$a = "[\b]" regex"#);
    assert_eq!(error.code, Some("regex_syntax"), "{error}");
    assert!(
        !error.to_string().contains("Unicode word boundary"),
        "{error}"
    );
    let escaped = policy(
        &[r#"$a = "a\\b" regex"#.to_owned()],
        "any m in user_messages where $a in m.content",
    );
    let (id, _) = escaped.ir().patterns().next().expect("a string");
    let text = r"a\b";
    assert!(
        escaped
            .bank()
            .holds(&escaped.bank().job(text, true), id, text)
    );
}

#[test]
fn a_rule_lists_every_pattern_it_rejects() {
    // S-D-14 to S-D-21, S-D-38: one error names each rejected pattern, the strings first and
    // then each `~` regex.
    let error = load_text(
        "rule \"R\"\nstrings:\n    $look = \"a(?=b)\" regex\n    $cafe = \"\\bcafé\\b\" regex\ncondition:\n    any m in user_messages where any of ($look, $cafe) in m.content or m.content ~ \"x(?!y)\"\n"
            .to_owned(),
    )
    .expect_err("the patterns do not load");
    assert_eq!(error.code, Some("regex_syntax"), "{error}");
    let message = error.to_string();
    let at = |needle: &str| {
        message
            .find(needle)
            .unwrap_or_else(|| panic!("{needle} in {message}"))
    };
    assert!(at("$look: look-around") < at("~ operand: look-around"));
    assert!(!message.contains("$cafe:"));

    // Each rejected pattern of an array is its own line, in the array's order.
    let error = load_error(r#"$a = ["\Qx", "y", "a(?=b)"] regex"#);
    let message = error.to_string();
    let lines: Vec<&str> = message
        .lines()
        .filter(|line| line.trim_start().starts_with("$a:"))
        .collect();
    assert_eq!(lines.len(), 2, "{message}");
    assert!(lines[0].contains("unrecognized escape sequence"));
    assert!(lines[1].contains("look-around"));
}

#[test]
fn a_regex_in_parentheses_after_tilde_is_the_regex() {
    // S-D-28: the right side of `~` is a regex literal or a regex string, parentheses
    // around it included.
    let policy = policy(
        &[r#"$a = "d+g" regex"#.to_owned()],
        r#"any m in user_messages where m.content ~ (("ca+t")) or m.content ~ ($a)"#,
    );
    let job = policy.bank().job("a caat", true);
    assert_eq!(policy.bank().tilde(&job, "ca+t", false, "a caat"), Ok(true));
    let job = policy.bank().job("a ddg", true);
    assert_eq!(policy.bank().tilde(&job, "d+g", false, "a ddg"), Ok(true));
}

#[test]
fn an_ascii_boundary_and_fullword_differ_on_unicode_letters() {
    // S-D-38, S-D-15, S-D-9: `(?-u:\b)` reads every character outside ASCII as a non-word
    // character, so it holds between `t` and `é`; `fullword` reads Unicode letters as word
    // characters.
    let policy = policy(
        &[
            r#"$ascii = "(?-u:\b)cat(?-u:\b)" regex"#.to_owned(),
            r#"$word = "cat" fullword"#.to_owned(),
        ],
        "any m in user_messages where $ascii in m.content or $word in m.content",
    );
    let id = |regex: bool| {
        policy
            .ir()
            .patterns()
            .find(|(_, pattern)| pattern.regex == regex)
            .map(|(id, _)| id)
            .expect("the string")
    };
    let (ascii, word) = (id(true), id(false));
    let sequence = |id, text: &str| {
        let job = policy.bank().job(text, true);
        policy.bank().sequence(&job, id, text, None)
    };
    assert_eq!(sequence(ascii, "the cat sat"), vec![(4, 7)]);
    assert_eq!(sequence(word, "café cat"), vec![(6, 9)]);
    assert_eq!(sequence(word, "catégorie"), Vec::new());
    assert_eq!(sequence(ascii, "catégorie"), vec![(0, 3)]);
}

#[test]
fn fullword_keeps_class_intersection_within_its_neighbor_branch() {
    // S-D-10 and S-D-14: the intersection excludes `b`, and the other branch excludes `d`.
    let policy = policy(
        &[r#"$word = "cat" fullword before "[ab&&bc]|d""#.to_owned()],
        "any m in user_messages where $word in m.content",
    );
    let (id, _) = policy.ir().patterns().next().expect("the string");
    let text = "acat bcat dcat";
    let job = policy.bank().job(text, true);
    assert_eq!(policy.bank().sequence(&job, id, text, None), [(1, 4)]);
}

#[test]
fn fullword_uses_the_source_class_membership() {
    let cases = [
        ("before", "[:digit:]", "dcat 0cat", vec![(6, 9)]),
        ("before", "[a-z&&[^aeiou]]", "bcat acat", vec![(6, 9)]),
        ("before", r"[\u0061]", "acat bcat", vec![(6, 9)]),
        ("before", r"[\U00000061]", "acat bcat", vec![(6, 9)]),
        ("after", r"\u002e[ab]", "cat.a cat.c", vec![(6, 9)]),
        ("before", "[^^a]", "acat bcat ^cat", vec![(1, 4), (11, 14)]),
        (
            "after",
            r"\.[^^a]",
            "cat.a cat.b cat.^",
            vec![(0, 3), (12, 15)],
        ),
        (
            "after",
            r"\.[abc--bc]|\.d",
            "cat.a cat.b cat.d",
            vec![(6, 9)],
        ),
    ];
    let sequence = |end, spec, text| {
        let policy = policy(
            &[format!(r#"$word = "cat" fullword {end} "{spec}""#)],
            "any m in user_messages where $word in m.content",
        );
        let (id, _) = policy.ir().patterns().next().expect("the string");
        let job = policy.bank().job(text, false);
        policy.bank().sequence(&job, id, text, None)
    };
    for (end, spec, text, expected) in cases {
        assert_eq!(sequence(end, spec, text), expected, "{end} {spec}");
    }

    let source = regex::Regex::new(r"^(?:[ab~~bc]|a)$").expect("the source classes");
    let text = "cat.a cat.b cat.c";
    let expected: Vec<_> = text
        .match_indices("cat.")
        .filter(|(start, _)| !source.is_match(&text[start + 4..start + 5]))
        .map(|(start, _)| (start, start + 3))
        .collect();
    assert_eq!(sequence("after", r"\.[ab~~bc]|\.a", text), expected);
}

#[test]
fn a_fullword_neighbor_class_has_room_for_its_wrappers() {
    let spec = format!("[{}]", ["a"; 998].join("&&"));
    let policy = policy(
        &[format!(r#"$word = "cat" fullword before "{spec}""#)],
        "any m in user_messages where $word in m.content",
    );
    let (id, _) = policy.ir().patterns().next().expect("the string");
    let text = "acat bcat";
    let job = policy.bank().job(text, false);
    assert_eq!(policy.bank().sequence(&job, id, text, None), [(6, 9)]);
}

#[test]
fn fullword_preserves_extended_mode_trailing_comments() {
    let cases = [
        (
            r#"$word = "(?x)cat # trailing comment" regex fullword"#,
            "cats cat",
            vec![(5, 8)],
        ),
        (
            r#"$word = "(?x)cat|dog # across alternation" regex nocase fullword"#,
            "CATS DOG",
            vec![(5, 8)],
        ),
        (
            r#"$word = "(?x)cat|(?-x)dog#1" regex fullword"#,
            "dog#1 cat",
            vec![(0, 5), (6, 9)],
        ),
    ];
    for (decl, text, expected) in cases {
        let policy = policy(
            &[decl.to_owned()],
            "any m in user_messages where $word in m.content",
        );
        let (id, _) = policy.ir().patterns().next().expect("the string");
        let job = policy.bank().job(text, true);
        assert_eq!(
            policy.bank().sequence(&job, id, text, None),
            expected,
            "{decl}"
        );
    }
}

#[test]
fn a_stopped_set_pass_hands_its_place_to_the_reader_waiting_for_it_s_h_33() {
    // S-H-33, S-H-24: a shared pass belongs to its readers. A reader whose stop ends the set
    // pass while another waits for it hands over its place in the text, and the waiting
    // reader goes on from there instead of from the start.
    use quarry::pattern::interrupt::{self, INTERVAL};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    let policy = policy(
        &[
            "$a = \"[a-c][0-9][a-c]\" regex".to_owned(),
            "$b = \"[x-z][0-9][x-z]\" regex".to_owned(),
        ],
        "any m in user_messages where $a in m.content or $b in m.content",
    );
    let bank = policy.bank();
    assert_eq!(bank.set_members(), 2);
    let ids: Vec<_> = policy
        .ir()
        .patterns()
        .map(|(id, pattern)| (id, pattern.patterns[0].clone()))
        .collect();
    let a = ids
        .iter()
        .find(|(_, text)| text.starts_with("[a-c]"))
        .expect("$a")
        .0;
    let mut text = "ab ".repeat(16 * INTERVAL / 3);
    text.push_str("a1b");
    let job = bank.job(&text, false);
    let (started, waiting) = mpsc::channel();
    // The waiting reader's stop checks, and how many it had made when the other stopped: it
    // also asks for its stop between the slices of its wait.
    let resumed = Arc::new(AtomicUsize::new(0));
    let at_hand_over = Arc::new(AtomicUsize::new(0));
    std::thread::scope(|threads| {
        let (counted, marked) = (Arc::clone(&resumed), Arc::clone(&at_hand_over));
        let (job, text) = (&job, text.as_str());
        let stopping = threads.spawn(move || {
            let checks = std::cell::Cell::new(0usize);
            // The sender moves here, so a reader that never stops ends the other's wait.
            let started = started;
            let _scope = interrupt::enter(
                Rc::new(move || {
                    checks.set(checks.get() + 1);
                    if checks.get() < 8 {
                        return false;
                    }
                    // Eight intervals in: let the other reader start waiting, then stop.
                    let _ = started.send(());
                    std::thread::sleep(Duration::from_millis(200));
                    marked.store(counted.load(Ordering::SeqCst), Ordering::SeqCst);
                    true
                }),
                None,
            );
            let held = bank.holds(job, a, text);
            (held, interrupt::take_interrupted())
        });
        waiting.recv().expect("the first reader reaches its stop");
        let seen = Arc::clone(&resumed);
        let scope = interrupt::enter(
            Rc::new(move || {
                seen.fetch_add(1, Ordering::SeqCst);
                false
            }),
            None,
        );
        assert!(bank.holds(job, a, text), "the pass finds $a at the end");
        assert!(!interrupt::interrupted());
        drop(scope);
        assert_eq!(
            stopping.join().expect("the first reader returns"),
            (false, true),
            "the first reader's stop ended its read"
        );
        // The second reader walked the eight intervals after the first's place, not sixteen
        // (one more check may be the last of its wait).
        let walked = resumed.load(Ordering::SeqCst) - at_hand_over.load(Ordering::SeqCst);
        assert!(
            (8..=9).contains(&walked),
            "{walked} checks after the hand-over"
        );
    });
    assert_eq!(bank.overflows(), 0);
}

#[test]
fn stepped_non_boundary_empty_match_finds_overlapping_match_and_scans_linearly() {
    use quarry::pattern::interrupt::{self, INTERVAL};
    use std::cell::Cell;
    use std::rc::Rc;

    // 1. False negative in `Stepped::is_match`: a regex outside the bank's set (counted
    //    repetition >= 10) runs through `Stepped::is_match`. `Mode::Earliest` hits the
    //    non-char-boundary empty match inside 'é' before `xxxxxxxxxxéy` finishes, and
    //    advancing by 1 byte skips past the start of `xxxxxxxxxxéy`.
    let pattern = r"(?-u:\B)|(?:x ){10}xéy";
    let pat_policy = policy(
        &[format!(r#"$p = "{pattern}" regex"#)],
        "any m in user_messages where m.content ~ $p",
    );
    let mut text = "a ".repeat(INTERVAL);
    text.push_str("x x x x x x x x x x xéy");
    let job = pat_policy.bank().job(&text, false);
    {
        let _scope = interrupt::enter(Rc::new(|| false), None);
        assert_eq!(
            pat_policy.bank().tilde(&job, pattern, false, &text),
            Ok(true),
            "long text ending in '(?:x ){{10}}xéy' must match {pattern:?}"
        );
    }

    // 2. O(N^2) rescan in `Stepped::is_match` and `Stepped::find_at`: when a non-boundary
    //    empty match occurs near the end of a long text, advancing by 1 byte rescans the
    //    entire prefix on every byte.
    let empty_only = r"(?-u:\B)|z{10}";
    let policy_empty = policy(
        &[format!(r#"$p = "{empty_only}" regex"#)],
        "any m in user_messages where ($p in m.content or m.content ~ $p)",
    );
    let id = policy_empty.ir().patterns().next().expect("$p").0;
    let long = format!("a{}éa", " a".repeat(INTERVAL));
    let job_empty = policy_empty.bank().job(&long, false);

    let checks = Rc::new(Cell::new(0usize));
    let count_tilde = Rc::clone(&checks);
    let _scope = interrupt::enter(
        Rc::new(move || {
            let n = count_tilde.get() + 1;
            count_tilde.set(n);
            n > 32
        }),
        None,
    );
    assert_eq!(
        policy_empty
            .bank()
            .tilde(&job_empty, empty_only, false, &long),
        Ok(false),
        "no char-boundary match exists in {empty_only:?}"
    );
    assert!(
        !interrupt::take_interrupted(),
        "is_match exceeded linear scan budget ({} checks)",
        checks.get()
    );

    checks.set(0);
    assert!(
        !policy_empty.bank().holds(&job_empty, id, &long),
        "find_iter must not match {empty_only:?}"
    );
    assert!(
        !interrupt::take_interrupted(),
        "find_iter exceeded linear scan budget ({} checks)",
        checks.get()
    );

    // 3. Linear-time `is_match` when an earlier-starting branch stays alive to EOF while a
    //    later branch produces repeated non-boundary empty matches (would be O(N^2) under
    //    leftmost restarts).
    let suffix_pattern = r"aéa .*z{10}|(?-u:\B)";
    let suffix_policy = policy(
        &[format!(r#"$s = "{suffix_pattern}" regex"#)],
        &format!(r#"any m in user_messages where m.content ~ "{suffix_pattern}""#),
    );
    let mut suffix_text = "aéa ".repeat(INTERVAL / 2);
    suffix_text.push('a');
    let suffix_job = suffix_policy.bank().job(&suffix_text, false);
    checks.set(0);
    assert_eq!(
        suffix_policy
            .bank()
            .tilde(&suffix_job, suffix_pattern, false, &suffix_text),
        Ok(false),
        "no char-boundary match exists in {suffix_pattern:?}"
    );
    assert!(
        !interrupt::take_interrupted(),
        "is_match suffix fallback exceeded linear scan budget ({} checks)",
        checks.get()
    );
    let mut suffix_match = suffix_text;
    suffix_match.push_str("zzzzzzzzzz");
    let suffix_match_job = suffix_policy.bank().job(&suffix_match, false);
    checks.set(0);
    assert_eq!(
        suffix_policy
            .bank()
            .tilde(&suffix_match_job, suffix_pattern, false, &suffix_match),
        Ok(true),
        "char-boundary match at EOF must still be found for {suffix_pattern:?}"
    );
    assert!(
        !interrupt::take_interrupted(),
        "positive is_match suffix fallback exceeded linear scan budget ({} checks)",
        checks.get()
    );
}

#[test]
fn stepped_is_match_reports_a_match_before_the_texts_end() {
    use quarry::pattern::interrupt::{self, INTERVAL};
    use std::cell::Cell;
    use std::rc::Rc;

    // The count of 10 keeps the regex out of the bank's set, so the stepped walk answers. Its
    // match crosses the empty match inside `é` and ends before the text does, at the text's
    // start or late in it. The answer is `find`'s, outside a stop scope and inside one, where
    // the walk stays within a linear scan budget.
    let pattern = r"(?-u:\B)|(?:x ){10}xéy";
    let compiled = policy(
        &[format!(r#"$m = "{pattern}" regex"#)],
        &format!(r#"any m in user_messages where m.content ~ "{pattern}""#),
    );
    assert_eq!(compiled.bank().set_members(), 0);
    let short = "x x x x x x x x x x xéy a";
    let long = format!("{short}{}", " a".repeat(INTERVAL));
    let late = format!("{}{short}", "a ".repeat(INTERVAL));
    let regex = regex::Regex::new(pattern).expect("the pattern compiles");
    for (label, text) in [("short", short), ("long", &*long), ("late", &*late)] {
        assert!(regex.find(text).is_some(), "{label}");
        let job = compiled.bank().job(text, false);
        assert_eq!(
            compiled.bank().tilde(&job, pattern, false, text),
            Ok(true),
            "{label}, no stop scope"
        );
        let checks = Rc::new(Cell::new(0usize));
        let count = Rc::clone(&checks);
        let _scope = interrupt::enter(
            Rc::new(move || {
                let n = count.get() + 1;
                count.set(n);
                n > 8
            }),
            None,
        );
        assert_eq!(
            compiled.bank().tilde(&job, pattern, false, text),
            Ok(true),
            "{label}, in a stop scope"
        );
        assert!(
            !interrupt::take_interrupted(),
            "{label}: the walk exceeded a linear scan budget ({} checks)",
            checks.get()
        );
    }
}
