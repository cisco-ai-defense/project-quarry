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

//! The generated tables, compiled: each Python pattern in the forms the finders match it in,
//! and each region's metadata patterns, compiled when the finder is prepared.

use std::collections::{HashMap, hash_map::Entry};
use std::sync::OnceLock;

use regex::Regex;
use regex_automata::{MatchKind, meta, util::syntax};

use crate::data;
use crate::meta::{Desc, Meta};

/// The largest compiled program of one pattern: the matcher's candidate pattern spells its
/// Unicode digit classes out, which the default limit does not hold.
const SIZE_LIMIT: usize = 64 << 20;

fn compile(source: &str, unicode: bool) -> Regex {
    #[cfg(test)]
    COMPILATIONS.with_borrow_mut(|forms| forms.push((source.to_owned(), unicode)));
    regex::RegexBuilder::new(source)
        .unicode(unicode)
        .size_limit(SIZE_LIMIT)
        .build()
        .unwrap_or_else(|error| panic!("a generated pattern compiles: {error}"))
}

#[cfg(test)]
thread_local! {
    static COMPILATIONS: std::cell::RefCell<Vec<(String, bool)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The larger phone candidates reuse their idle search cache across workers.
fn compile_phone_candidate(source: &str) -> meta::Regex {
    #[cfg(test)]
    COMPILATIONS.with_borrow_mut(|forms| forms.push((source.to_owned(), true)));
    meta::Regex::builder()
        .syntax(syntax::Config::new().utf8(true))
        .configure(
            meta::Config::new()
                .match_kind(MatchKind::LeftmostFirst)
                .utf8_empty(true)
                .nfa_size_limit(Some(SIZE_LIMIT))
                .hybrid_cache_capacity(2 << 20)
                .pool_capacity(1),
        )
        .build(source)
        .unwrap_or_else(|error| panic!("a generated phone candidate compiles: {error}"))
}

/// The matching operation is part of a compiled regular expression's identity.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Form {
    Search,
    Anchored,
    Whole,
}

impl Form {
    fn compile(self, source: &str, unicode: bool) -> Regex {
        match self {
            Self::Search => compile(source, unicode),
            Self::Anchored => compile(&format!(r"\A(?:{source})"), unicode),
            Self::Whole => compile(&format!(r"\A(?:{source})\z"), unicode),
        }
    }
}

/// A load-only interner. Regex clones keep a shared compiled program and their own search
/// scratch. The map is dropped when preparation ends.
#[derive(Default)]
pub(crate) struct Preparer<'a> {
    regexes: HashMap<(&'static str, bool, Form), &'a Regex>,
}

impl<'a> Preparer<'a> {
    pub(crate) fn prepare(&mut self, pattern: &'a Forms, form: Form) {
        match self.regexes.entry((pattern.source, pattern.unicode, form)) {
            Entry::Occupied(entry) => {
                pattern.slot(form).get_or_init(|| (*entry.get()).clone());
            }
            Entry::Vacant(entry) => {
                entry.insert(pattern.regex(form));
            }
        }
    }
}

/// One converted Python pattern: searched, matched at a start, matched whole.
pub(crate) struct Forms {
    source: &'static str,
    unicode: bool,
    literal_digits: bool,
    search: OnceLock<Regex>,
    anchored: OnceLock<Regex>,
    whole: OnceLock<Regex>,
}

impl Forms {
    fn new(source: &'static str) -> Forms {
        Forms {
            source,
            unicode: true,
            literal_digits: false,
            search: OnceLock::new(),
            anchored: OnceLock::new(),
            whole: OnceLock::new(),
        }
    }

    /// Regional patterns read only the ASCII digits produced by phone normalization.
    fn regional(source: &'static str) -> Forms {
        Forms {
            unicode: false,
            ..Forms::new(source)
        }
    }

    fn regional_prefix(source: &'static str) -> Forms {
        Forms {
            literal_digits: source.bytes().all(|byte| byte.is_ascii_digit()),
            ..Forms::regional(source)
        }
    }

    fn slot(&self, form: Form) -> &OnceLock<Regex> {
        match form {
            Form::Search => &self.search,
            Form::Anchored => &self.anchored,
            Form::Whole => &self.whole,
        }
    }

    fn regex(&self, form: Form) -> &Regex {
        // A raw caller or an inherited program can reach a new process before an
        // alias load there. Keep the per-form fallback for that generation.
        self.slot(form)
            .get_or_init(|| form.compile(self.source, self.unicode))
    }

    /// `pattern.search`.
    pub(crate) fn search(&self) -> &Regex {
        self.regex(Form::Search)
    }

    /// `pattern.match`: anchored at the start.
    pub(crate) fn anchored(&self) -> &Regex {
        self.regex(Form::Anchored)
    }

    /// Strips a matched prefix. Decimal digits have no regex syntax.
    pub(crate) fn strip_prefix<'h>(&self, text: &'h str) -> Option<&'h str> {
        if self.literal_digits {
            return text.strip_prefix(self.source);
        }
        self.anchored().find(text).map(|found| &text[found.end()..])
    }

    /// `pattern.fullmatch`.
    pub(crate) fn whole(&self) -> &Regex {
        self.regex(Form::Whole)
    }
}

/// A region's metadata patterns in the forms the matcher reads.
pub(crate) struct RegionPatterns {
    /// Each description's national number pattern, matched whole.
    descs: [Option<Forms>; 11],
    /// Each format's pattern, matched whole, and its last leading-digits pattern, matched at
    /// the start.
    pub formats: Vec<(Forms, Option<Forms>)>,
    /// The international dialling prefix, matched at the start.
    pub international: Option<Forms>,
    /// The national prefix for parsing, matched at the start.
    pub prefix_parse: Option<Forms>,
    /// The region's leading digits, matched at the start.
    pub leading: Option<Forms>,
}

/// A region's or non-geographic code's metadata and its patterns.
pub(crate) struct Region {
    pub meta: &'static Meta,
    patterns: OnceLock<RegionPatterns>,
}

impl Region {
    fn new(meta: &'static Meta) -> Region {
        Region {
            meta,
            patterns: OnceLock::new(),
        }
    }

    /// The metadata's patterns and their matching forms.
    pub(crate) fn patterns(&self) -> &RegionPatterns {
        self.patterns.get_or_init(|| {
            let meta = self.meta;
            RegionPatterns {
                descs: std::array::from_fn(|index| {
                    meta.descs[index]
                        .as_ref()
                        .and_then(|desc: &Desc| desc.pattern)
                        .map(Forms::regional)
                }),
                formats: meta
                    .formats
                    .iter()
                    .map(|format| {
                        (
                            Forms::regional(format.pattern),
                            format.leading_digits.map(Forms::regional),
                        )
                    })
                    .collect(),
                international: meta.international_prefix.map(Forms::regional_prefix),
                prefix_parse: meta.national_prefix_for_parsing.map(Forms::regional_prefix),
                leading: meta.leading_digits.map(Forms::regional),
            }
        })
    }

    /// Whether `national` matches description `index` whole (`_match_national_number`).
    pub(crate) fn matches_national(&self, national: &str, index: usize) -> bool {
        self.patterns().descs[index]
            .as_ref()
            .is_some_and(|pattern| pattern.whole().is_match(national))
    }
}

/// Everything the phone and IBAN finders read, built once for a process.
pub(crate) struct Tables {
    patterns: HashMap<&'static str, Forms>,
    regions: HashMap<&'static str, Region>,
    nongeo: HashMap<u16, Region>,
    code_regions: HashMap<u16, &'static [&'static str]>,
    keypad: HashMap<char, u8>,
    iban_formats: HashMap<&'static str, Forms>,
    phone_candidates: [OnceLock<meta::Regex>; 2],
    phone_ready: OnceLock<()>,
    iban_ready: OnceLock<()>,
}

impl Tables {
    pub(crate) fn new() -> Tables {
        let nongeo = data::NONGEO
            .iter()
            .map(|meta| (meta.country_code, Region::new(meta)))
            .collect();
        Tables {
            patterns: data::PATTERNS
                .iter()
                .map(|(name, source)| (*name, Forms::new(source)))
                .collect(),
            regions: data::REGIONS
                .iter()
                .map(|meta| (meta.id, Region::new(meta)))
                .collect(),
            nongeo,
            code_regions: data::CODE_REGIONS.iter().copied().collect(),
            keypad: data::KEYPAD
                .iter()
                .filter_map(|(point, digit)| char::from_u32(*point).map(|c| (c, *digit)))
                .collect(),
            iban_formats: data::IBAN_FORMATS
                .iter()
                .map(|(country, source)| (*country, Forms::new(source)))
                .collect(),
            phone_candidates: std::array::from_fn(|_| OnceLock::new()),
            phone_ready: OnceLock::new(),
            iban_ready: OnceLock::new(),
        }
    }

    /// The converted Python pattern `name`.
    pub(crate) fn pattern(&self, name: &str) -> &Forms {
        self.patterns
            .get(name)
            .unwrap_or_else(|| panic!("no generated pattern {name}"))
    }

    /// The phone candidate search for the alphabet the caller has selected.
    pub(crate) fn phone_candidate(&self, ascii: bool) -> &meta::Regex {
        self.phone_candidates[usize::from(ascii)].get_or_init(|| {
            let name = if ascii {
                "candidate_ascii"
            } else {
                "candidate"
            };
            compile_phone_candidate(self.pattern(name).source)
        })
    }

    /// The metadata of region `code`, upper case.
    pub(crate) fn region(&self, code: &str) -> Option<&Region> {
        self.regions.get(code)
    }

    /// The metadata of a non-geographic country code.
    pub(crate) fn nongeo(&self, code: u16) -> Option<&Region> {
        self.nongeo.get(&code)
    }

    /// The regions of country code `code`, main region first.
    pub(crate) fn code_regions(&self, code: u16) -> Option<&'static [&'static str]> {
        self.code_regions.get(&code).copied()
    }

    /// The keypad digit of a vanity character.
    pub(crate) fn keypad(&self, c: char) -> Option<u8> {
        self.keypad.get(&c).copied()
    }

    /// The IBAN format of `country`, matched at the start.
    pub(crate) fn iban_format(&self, country: &str) -> Option<&Regex> {
        self.iban_formats.get(country).map(Forms::anchored)
    }

    pub(crate) fn prepare_iban(&self) {
        self.iban_ready.get_or_init(|| {
            let mut preparer = Preparer::default();
            for format in self.iban_formats.values() {
                preparer.prepare(format, Form::Anchored);
            }
        });
    }

    pub(crate) fn prepare_phone(&self) {
        self.phone_ready
            .get_or_init(|| crate::phone::prepare(self, &mut Preparer::default()));
    }

    pub(crate) fn prepare_regions<'a>(&'a self, defaults: &[&str], preparer: &mut Preparer<'a>) {
        // Only numbers in the default country are checked against its print formats.
        let formatting: Vec<_> = defaults
            .iter()
            .filter_map(|name| self.region(name))
            .filter_map(|region| {
                self.code_regions(region.meta.country_code)?
                    .first()
                    .copied()
            })
            .collect();
        for region in self.regions.values().chain(self.nongeo.values()) {
            let patterns = region.patterns();
            for desc in patterns.descs.iter().flatten() {
                preparer.prepare(desc, Form::Whole);
            }
            if formatting.contains(&region.meta.id) {
                for (format, leading) in &patterns.formats {
                    preparer.prepare(format, Form::Whole);
                    if let Some(leading) = leading {
                        preparer.prepare(leading, Form::Anchored);
                    }
                }
            }
            if self
                .code_regions(region.meta.country_code)
                .is_some_and(|codes| codes.len() > 1)
                && let Some(leading) = &patterns.leading
            {
                preparer.prepare(leading, Form::Anchored);
            }
            if let Some(international) = &patterns.international
                && !international.literal_digits
            {
                preparer.prepare(international, Form::Anchored);
            }
            if let Some(prefix) = &patterns.prefix_parse
                && (!prefix.literal_digits || region.meta.national_prefix_transform_rule.is_some())
            {
                preparer.prepare(prefix, Form::Anchored);
            }
        }
    }
}

/// Whether `c` is in the sorted inclusive `runs`.
pub(crate) fn in_runs(runs: &[(u32, u32)], c: char) -> bool {
    let point = u32::from(c);
    let at = runs.partition_point(|(_, last)| *last < point);
    runs.get(at).is_some_and(|(first, _)| *first <= point)
}

/// `unicodedata.digit(c)`.
pub(crate) fn digit_value(c: char) -> Option<u8> {
    let point = u32::from(c);
    data::DIGIT_VALUES
        .binary_search_by_key(&point, |(p, _)| *p)
        .ok()
        .map(|at| data::DIGIT_VALUES[at].1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preparing_an_alias_compiles_its_forms_before_search() {
        let finders = crate::Finders::new();
        let count = || COMPILATIONS.with_borrow(Vec::len);
        let start = count();
        let cold = crate::Finders::new();
        assert_eq!(
            cold.find("iban_code", "Review the invoice.", &mut || true),
            Some(Err(crate::Stopped)),
        );
        assert_eq!(count(), start);
        assert_eq!(finders.prepare("iban_code"), Some(()));
        let iban = count();
        assert_eq!(iban - start, data::IBAN_FORMATS.len());
        let account = "NO93 8601 1117 947";
        assert_eq!(
            finders.find("iban_code", account, &mut || false),
            Some(Ok(vec![(0, account.len())])),
        );
        assert_eq!(count(), iban);
        assert_eq!(finders.prepare("phone_number"), Some(()));
        let phone = count();
        assert!(phone - iban >= data::PATTERNS.len());
        let unique = COMPILATIONS.with_borrow(|forms| {
            forms[iban..phone]
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
        });
        assert_eq!(phone - iban, unique);
        assert_eq!(finders.prepare("phone_number"), Some(()));
        let number = "Call (202) 555-0145.";
        assert_eq!(
            finders.find("phone_number", number, &mut || false),
            Some(Ok(vec![(5, 19)])),
        );
        assert_eq!(count(), phone);
    }

    #[test]
    fn digit_values_are_pythons() {
        assert_eq!(digit_value('7'), Some(7));
        assert_eq!(digit_value('²'), Some(2));
        assert_eq!(digit_value('٣'), Some(3));
        assert_eq!(digit_value('a'), None);
        assert!(in_runs(data::CURRENCY, '$'));
        assert!(!in_runs(data::CURRENCY, '%'));
        assert!(in_runs(data::LATIN_LETTERS, 'é'));
        assert!(!in_runs(data::LATIN_LETTERS, 'я'));
    }
}
