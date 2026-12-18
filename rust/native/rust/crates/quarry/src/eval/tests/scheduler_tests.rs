// Copyright 2026 Cisco Systems, Inc. and its affiliates
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write;
use std::sync::Arc;

use super::boolean_generator::{ALIASES, Rng, WORDS, generate, opaque_score, render, rule};
use crate::config::costs::Overrides;
use crate::engine::api::{
    BoundServices, Driver, ScanEnvironment, ScanRequest, prepare_with_costs, run_caller,
};
use crate::engine::{ScanOptions, Verdict};
use crate::foundation::fault::Fault;
use crate::load::compiled::CompiledProgram;
use crate::load::{Environment, Model, Source, Version, load};
use crate::services::cache::{Bounds, Cache};
use crate::services::call::{Call, CallKey};
use crate::services::effect::{
    Alias, Answering, Mode, ModelCalls, Provider, Reply, Services, Transport, Usage,
};
use crate::services::json::Json;
use crate::services::value::Value;

struct Scenario {
    rule: String,
    input: Json,
    inject_stop: bool,
}

fn scenario(rng: &mut Rng, index: usize) -> Scenario {
    let users: Vec<_> = (0..3).map(|_| WORDS[rng.below(WORDS.len())]).collect();
    let input = serde_json::json!({
        "messages": users.iter().map(|text| serde_json::json!({"role": "user", "content": text}))
            .collect::<Vec<_>>(),
    });
    let mut source = String::new();
    let expression = || String::from("model(\"bad\").classify(messages[0]) > 0.5");
    let condition = match index {
        0 => "len(messages) == 3".to_owned(),
        1 => "len(messages) == 2".to_owned(),
        2 | 3 => expression(),
        _ => match index % 4 {
            0 => {
                for part in 0..3 {
                    let condition = render(&generate(rng, 0, false));
                    let declaration =
                        format!("private rule \"part{part}\"\nmetadata:\n    category = \"vote\"");
                    writeln!(source, "{}", rule(&declaration, &condition)).unwrap();
                }
                format!("{} of (parts)", 1 + rng.below(3))
            }
            1 => {
                let op = ["before", "after", "until"][rng.below(3)];
                let left = render(&generate(rng, 2, true));
                let right = render(&generate(rng, 2, true));
                format!(
                    "(any m in user_messages where ({left})) {op} (any m in user_messages where ({right}))"
                )
            }
            2 => format!(
                "any m in user_messages where ({})",
                render(&generate(rng, 1, true))
            ),
            _ => render(&generate(rng, 0, false)),
        },
    };
    if source.is_empty() {
        source = rule("rule \"R\"", &condition);
    } else {
        writeln!(
            source,
            "rule \"R\"\nimports:\n    parts = category \"vote\"\ncondition:\n    {condition}"
        )
        .unwrap();
    }
    // Only the mandatory stop case injects a stop. Losing speculative branches may
    // legitimately be skipped by one scheduler, so their outcomes are ordinary faults.
    if index >= 4 {
        rng.below(4);
    }
    Scenario {
        rule: source,
        input: Json::parse(&input.to_string(), false).unwrap(),
        inject_stop: index == 3,
    }
}

struct GeneratedProvider {
    stop: bool,
    eager: bool,
}

impl Provider for GeneratedProvider {
    fn call(&self, call: &Call) -> Answering {
        let contents = call.input.contents();
        let [content] = contents.as_slice() else {
            panic!("generated a call without one message");
        };
        let answer = if self.eager {
            Ok(0.9)
        } else if self.stop && &*call.service == "bad" {
            Err(Fault::stop(
                crate::foundation::fault::StopKind::RuleTimeout,
                "injected stop",
            ))
        } else {
            opaque_score(&call.service, content.contains('a'))
        };
        let reply = match answer {
            Ok(score) => Reply::value(Value::Float(score), Usage::default()),
            Err(fault) => Reply::with_fault(fault, false),
        };
        Box::pin(async move { reply })
    }
}

fn load_scenario(text: String) -> Arc<CompiledProgram> {
    let mut environment = Environment::empty(Version::parse("2.0.0a1").unwrap());
    for alias in ALIASES {
        environment.models.insert(
            alias.into(),
            Model {
                operations: BTreeSet::from(["classify".into()]),
                response_schema: false,
                windowing: None,
                tokens: None,
            },
        );
    }
    let policy = load(
        &[Source {
            name: "inline:seeded-order".into(),
            text,
        }],
        &environment,
    )
    .unwrap_or_else(|error| panic!("{error}"));
    Arc::new(CompiledProgram::new(policy, BTreeMap::new()))
}

fn evaluate(
    scenario: &Scenario,
    program: &Arc<CompiledProgram>,
    costs: &Overrides,
    schedule: ModelCalls,
    eager: bool,
) -> (Verdict, HashSet<CallKey>) {
    let provider: Arc<dyn Provider> = Arc::new(GeneratedProvider {
        stop: scenario.inject_stop,
        eager,
    });
    let aliases = ALIASES
        .into_iter()
        .map(|alias| {
            (
                alias.into(),
                Alias::new(alias, Transport::Provider(Arc::clone(&provider))),
            )
        })
        .collect();
    let services = Services { aliases, schedule };
    let prepared = prepare_with_costs(
        Arc::clone(program),
        BoundServices::with_cache(services, Cache::new(Bounds::default())),
        costs,
    );
    let mut report = run_caller(
        &prepared,
        ScanRequest {
            input: &scenario.input,
            options: &ScanOptions::default(),
        },
        ScanEnvironment {
            driver: Driver::Caller {
                check_interrupt: None,
            },
            trace: None,
        },
    )
    .expect("generated scan");
    let [root] = report.rules.as_mut_slice() else {
        panic!("expected just the public rule R, got {:?}", report.rules);
    };
    let verdict = std::mem::replace(&mut root.verdict, Verdict::Skipped);
    (verdict, crate::engine::scan::take_logical_admissions())
}

#[test]
fn seeded_verdicts_agree_across_tables_and_modes() {
    const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut rng = Rng(SEED);
    let mut ratings = Rng(!SEED);
    let sequential = ModelCalls {
        mode: Mode::Cost,
        window: 1,
        balanced_cutoff_ms: 50.0,
    };
    let balanced = ModelCalls::default();
    let concurrent = ModelCalls {
        mode: Mode::Aggressive,
        window: 5,
        balanced_cutoff_ms: 50.0,
    };
    // Every generated call reads one of these three messages with one of these
    // aliases. Make all eager replies succeed so the strict sum reads every call.
    let calls = ALIASES
        .into_iter()
        .flat_map(|alias| {
            (0..3).map(move |at| format!(r#"model("{alias}").classify(messages[{at}])"#))
        })
        .collect::<Vec<_>>();
    let eager = load_scenario(rule(r#"rule "R""#, &format!("{} > 0", calls.join(" + "))));
    let mut observed = [false; 4];
    for index in 0..192 {
        let scenario = scenario(&mut rng, index);
        let program = load_scenario(scenario.rule.clone());
        let packaged = Overrides::default();
        let (eager_verdict, possible) = evaluate(&scenario, &eager, &packaged, concurrent, true);
        assert_eq!(eager_verdict, Verdict::Match);
        assert!(possible.len() >= ALIASES.len());
        let (want, _) = evaluate(&scenario, &program, &packaged, sequential, false);
        match &want {
            Verdict::Match => observed[0] = true,
            Verdict::NoMatch => observed[1] = true,
            Verdict::Failed { stop: false, .. } => observed[2] = true,
            Verdict::Failed { stop: true, .. } => observed[3] = true,
            Verdict::Skipped => {}
        }
        let equal = Overrides::with_alias_costs(ALIASES.into_iter().zip([1.0; ALIASES.len()]));
        let random = Overrides::with_alias_costs(ALIASES.into_iter().map(|alias| {
            let estimate = 1 + u32::try_from(ratings.below(100)).expect("a rating fits u32");
            (alias, f64::from(estimate))
        }));
        for (name, costs) in [
            ("packaged", &packaged),
            ("equal", &equal),
            ("random", &random),
        ] {
            for window in [sequential, balanced, concurrent] {
                let (verdict, admitted) = evaluate(&scenario, &program, costs, window, false);
                let context = || {
                    format!(
                        "seed {SEED:#x}, case {index}, {name}, {} W={}: {}",
                        window.mode.name(),
                        window.window,
                        scenario.rule
                    )
                };
                assert_eq!(verdict, want, "{}", context());
                assert!(admitted.is_subset(&possible), "{}", context());
            }
        }
    }
    assert_eq!(
        observed, [true; 4],
        "exercise both verdicts, errors and stops"
    );
}
