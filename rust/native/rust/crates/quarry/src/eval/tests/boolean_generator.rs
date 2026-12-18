// Copyright 2026 Cisco Systems, Inc. and its affiliates
// SPDX-License-Identifier: Apache-2.0

use crate::foundation::failure_type::FailureType;
use crate::foundation::fault::Fault;

/// A small deterministic generator, so the property test needs no crate.
pub(super) struct Rng(pub(super) u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub(super) fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % n as u64).expect("small")
    }
}

/// A condition shared by the rule renderer and the Lean fixture generator.
pub(super) enum Cond {
    /// `model("<alias>").classify(<subject>) > 0.5`, the subject a message index or the item.
    Paid(&'static str, Option<usize>),
    /// `messages[i].content contains "<w>"` or, over the item, `m.content contains "<w>"`.
    Pure(Option<usize>, &'static str),
    Not(Box<Cond>),
    And(Vec<Cond>),
    Or(Vec<Cond>),
    Any(Box<Cond>),
    All(Box<Cond>),
    Of(usize, Option<usize>),
}

pub(super) const WORDS: [&str; 3] = ["a", "b", "ab"];
pub(super) const ALIASES: [&str; 6] = ["hi", "lo", "bad", "m", "bad2", "r_unsupported"];

pub(super) fn generate(rng: &mut Rng, depth: usize, item: bool) -> Cond {
    let roll = rng.below(12);
    if depth >= 3 || !(4..10).contains(&roll) {
        let subject = if item && rng.below(2) == 0 {
            None
        } else {
            Some(rng.below(3))
        };
        return match roll {
            10 | 11 => Cond::Of(rng.below(5), subject),
            _ if rng.below(2) == 0 => Cond::Paid(ALIASES[rng.below(ALIASES.len())], subject),
            _ => Cond::Pure(subject, WORDS[rng.below(3)]),
        };
    }
    match roll {
        4 => Cond::Not(Box::new(generate(rng, depth + 1, item))),
        5 | 6 => Cond::And(
            (0..2 + rng.below(2))
                .map(|_| generate(rng, depth + 1, item))
                .collect(),
        ),
        7 | 8 => Cond::Or(
            (0..2 + rng.below(2))
                .map(|_| generate(rng, depth + 1, item))
                .collect(),
        ),
        _ if item => Cond::Not(Box::new(generate(rng, depth + 1, item))),
        _ if rng.below(2) == 0 => Cond::Any(Box::new(generate(rng, depth + 1, true))),
        _ => Cond::All(Box::new(generate(rng, depth + 1, true))),
    }
}

pub(super) fn render(cond: &Cond) -> String {
    let subject = |index: &Option<usize>| match index {
        Some(index) => format!("messages[{index}]"),
        None => "m".to_owned(),
    };
    match cond {
        Cond::Paid(alias, index) => {
            format!("model(\"{alias}\").classify({}) > 0.5", subject(index))
        }
        Cond::Pure(index, word) => format!("{}.content contains \"{word}\"", subject(index)),
        Cond::Not(inner) => format!("not ({})", render(inner)),
        Cond::And(parts) => parts
            .iter()
            .map(|p| format!("({})", render(p)))
            .collect::<Vec<_>>()
            .join(" and "),
        Cond::Or(parts) => parts
            .iter()
            .map(|p| format!("({})", render(p)))
            .collect::<Vec<_>>()
            .join(" or "),
        Cond::Any(body) => format!("any m in messages where ({})", render(body)),
        Cond::All(body) => format!("all m in messages where ({})", render(body)),
        Cond::Of(need, index) => {
            format!("{need} of ($a, $b, $ab) in {}.content", subject(index))
        }
    }
}

/// Supply the outcome of an individual model check.
pub(super) fn opaque_score(alias: &str, has_a: bool) -> Result<f64, Fault> {
    match alias {
        "hi" => Ok(0.9),
        "lo" => Ok(0.1),
        "m" => Ok(if has_a { 0.9 } else { 0.1 }),
        "bad" => Err(Fault::error(FailureType::InvalidOutput, "bad")),
        "bad2" => Err(Fault::error(FailureType::ProviderError, "bad2")),
        "r_unsupported" => Err(Fault::error(FailureType::Unsupported, "unsupported leaf")),
        "r_stop" => Err(Fault::stop(
            crate::foundation::fault::StopKind::ModelCallLimit,
            "stopped leaf",
        )),
        _ => panic!("unknown referee alias {alias}"),
    }
}

pub(super) fn rule(declaration: &str, condition: &str) -> String {
    format!(
        "{declaration}\nstrings:\n    $a = \"a\"\n    $b = \"b\"\n    $ab = \"ab\"\ncondition:\n    {condition}\n"
    )
}
