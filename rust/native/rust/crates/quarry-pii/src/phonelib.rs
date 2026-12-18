// Copyright 2026 Cisco Systems, Inc. and its affiliates
// Copyright (C) 2009-2011 The Libphonenumber Authors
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

//! A port of the python-phonenumbers 8.13.55 functions the matcher reads at leniency VALID:
//! `parse`, `is_valid_number`, `is_number_match` against a string, and their helpers,
//! statement for statement from `phonenumberutil.py` (see `data/NOTICE`). Strings are sliced
//! at the byte offsets of their own matches; lengths that Python compares are code-point counts.

use std::borrow::Cow;
use std::collections::HashMap;
use std::rc::Rc;

use regex::Regex;

use crate::compiled::{Form, Forms, Preparer, Region, Tables, digit_value};
use crate::meta::{GENERAL, KNOWN_TYPES, MOBILE};
use crate::tables::{WORD, within};

const MIN_LENGTH_FOR_NSN: usize = 2;
const MAX_LENGTH_FOR_NSN: usize = 17;
const MAX_LENGTH_COUNTRY_CODE: usize = 3;
const MAX_INPUT_STRING_LENGTH: usize = 250;

const RFC3966_PHONE_CONTEXT: &str = ";phone-context=";
const RFC3966_PREFIX: &str = "tel:";
const RFC3966_ISDN_SUBADDRESS: &str = ";isub=";
pub(crate) const REGION_CODE_FOR_NON_GEO: &str = "001";
pub(crate) const UNKNOWN_REGION: &str = "ZZ";

/// `CountryCodeSource`.
const SOURCE_UNSPECIFIED: u8 = 0;
const SOURCE_WITH_PLUS_SIGN: u8 = 1;
const SOURCE_WITH_IDD: u8 = 5;
const SOURCE_WITHOUT_PLUS_SIGN: u8 = 10;
const SOURCE_FROM_DEFAULT_COUNTRY: u8 = 20;

/// How many texts' parse prefixes a search keeps before it drops them all.
pub(crate) const KEPT: usize = 4096;

/// A `NumberParseException`'s type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParseError {
    InvalidCountryCode,
    NotANumber,
    TooShortAfterIdd,
    TooShortNsn,
    TooLong,
}

/// The fields of a `PhoneNumber` the matcher reads.
#[derive(Clone, Debug, Default)]
struct PhoneNumber {
    country_code: u16,
    national: u64,
    /// Set only when not empty, as `parse` sets it.
    extension: Option<String>,
    italian_leading_zero: bool,
    leading_zeros: Option<usize>,
    raw_input: String,
    source: u8,
}

/// What `parse` reads of a text before its region: the national number with its extension
/// stripped, the extension, where a leading plus ends, and the normalized digits of the
/// number after the plus and of the whole number.
#[derive(Debug, Default)]
struct Prefix {
    error: Option<ParseError>,
    national: String,
    extension: String,
    plus: Option<usize>,
    after_plus: String,
    whole_digits: String,
}

/// `ValidationResult` of `_test_number_length`.
#[derive(Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::enum_variant_names,
    reason = "python-phonenumbers' ValidationResult names"
)]
enum Length {
    IsPossible,
    IsPossibleLocalOnly,
    TooShort,
    InvalidLength,
    TooLong,
}

/// `MatchType`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MatchType {
    NotANumber,
    NoMatch,
    ShortNsnMatch,
    NsnMatch,
    ExactMatch,
}

pub(crate) fn prepare<'a>(tables: &'a Tables, preparer: &mut Preparer<'a>) {
    for name in ["valid_start_char", "capturing_digit", "extension"] {
        preparer.prepare(tables.pattern(name), Form::Search);
    }
    for name in ["lead", "plus_chars"] {
        preparer.prepare(tables.pattern(name), Form::Anchored);
    }
    for name in [
        "valid_phone_number",
        "valid_phone_number_ascii",
        "valid_alpha_phone",
        "rfc3966_global_number_digits",
        "rfc3966_domainname",
    ] {
        preparer.prepare(tables.pattern(name), Form::Whole);
    }
}

/// The library for one search: the tables, and the region-independent first steps of `parse`
/// for each text it parsed, which every region's parse of it repeats.
pub(crate) struct Lib<'t> {
    pub tables: &'t Tables,
    ascii_viability: bool,
    prefixes: HashMap<String, Rc<Prefix>>,
}

fn chars(text: &str) -> usize {
    text.chars().count()
}

/// Whether `text` has more than [`MAX_INPUT_STRING_LENGTH`] code points, which `parse`
/// always rejects as [`ParseError::TooLong`].
pub(crate) fn exceeds_max_input_length(text: &str) -> bool {
    text.len() > MAX_INPUT_STRING_LENGTH * 4
        || (text.len() > MAX_INPUT_STRING_LENGTH
            && text.chars().nth(MAX_INPUT_STRING_LENGTH).is_some())
}

/// `normalize_digits_only`: each character's `unicodedata.digit` value.
pub(crate) fn normalize_digits_only(number: &str) -> String {
    number
        .chars()
        .filter_map(digit_value)
        .map(|digit| char::from(b'0' + digit))
        .collect()
}

fn first_match(pattern: &Regex, text: &str) -> Option<(usize, usize)> {
    pattern.find(text).map(|found| (found.start(), found.end()))
}

/// `_UNWANTED_END_CHAR_PATTERN` finds the trailing run outside Python's alphanumeric
/// set and `#`. A final newline belongs to that same run.
pub(crate) fn trim_unwanted_end(text: &str) -> &str {
    text.trim_end_matches(|c| c != '#' && (c == '_' || !within(WORD, c)))
}

impl<'t> Lib<'t> {
    pub(crate) fn new(tables: &'t Tables, ascii_viability: bool) -> Lib<'t> {
        Lib {
            tables,
            ascii_viability,
            prefixes: HashMap::new(),
        }
    }

    /// The start and end of the pattern's first match in `text`.
    pub(crate) fn search(&self, name: &str, text: &str) -> Option<(usize, usize)> {
        first_match(self.tables.pattern(name).search(), text)
    }

    /// The start and end of the pattern's match at the start of `text`.
    pub(crate) fn match_start(&self, name: &str, text: &str) -> Option<(usize, usize)> {
        first_match(self.tables.pattern(name).anchored(), text)
    }

    pub(crate) fn fullmatch(&self, name: &str, text: &str) -> bool {
        self.tables.pattern(name).whole().is_match(text)
    }

    /// The matcher's `_trim_after_first_match`.
    pub(crate) fn trim_after<'a>(&self, name: &str, text: &'a str) -> &'a str {
        match self.search(name, text) {
            Some((start, _)) => &text[..start],
            None => text,
        }
    }

    fn region(&self, name: &str) -> Option<&'t Region> {
        self.tables.region(name)
    }

    fn region_or_code(&self, code: u16, region: &str) -> Option<&'t Region> {
        if region == REGION_CODE_FOR_NON_GEO {
            self.tables.nongeo(code)
        } else {
            self.region(region)
        }
    }

    /// `region_code_for_country_code`.
    pub(crate) fn region_for_code(&self, code: u16) -> &'static str {
        match self.tables.code_regions(code) {
            Some([first, ..]) => first,
            _ => UNKNOWN_REGION,
        }
    }

    /// The region-independent steps of `parse` for `number`, kept for the search.
    fn prefix(&mut self, number: &str) -> Rc<Prefix> {
        if let Some(found) = self.prefixes.get(number) {
            return Rc::clone(found);
        }
        let mut found = Prefix::default();
        if chars(number) > MAX_INPUT_STRING_LENGTH {
            found.error = Some(ParseError::TooLong);
        } else {
            match self.build_national_number(number) {
                Err(error) => found.error = Some(error),
                Ok(national) if !self.is_viable(&national) => {
                    found.error = Some(ParseError::NotANumber);
                }
                Ok(national) => {
                    let (extension, national) = self.strip_extension(&national);
                    extension.clone_into(&mut found.extension);
                    national.clone_into(&mut found.national);
                    if let Some((_, end)) = self.match_start("plus_chars", &found.national) {
                        found.plus = Some(end);
                        found.after_plus = self.normalize(&found.national[end..]);
                    }
                    found.whole_digits = self.normalize(&found.national);
                }
            }
        }
        if self.prefixes.len() >= KEPT {
            self.prefixes.clear();
        }
        let found = Rc::new(found);
        self.prefixes.insert(number.to_owned(), Rc::clone(&found));
        found
    }

    /// `_extract_possible_number`.
    fn extract_possible_number<'a>(&self, number: &'a str) -> &'a str {
        let Some((start, _)) = self.search("valid_start_char", number) else {
            return "";
        };
        let number = trim_unwanted_end(&number[start..]);
        self.trim_after("second_number_start", number)
    }

    /// `_is_viable_phone_number`.
    fn is_viable(&self, number: &str) -> bool {
        let pattern = if self.ascii_viability && number.is_ascii() {
            "valid_phone_number_ascii"
        } else {
            "valid_phone_number"
        };
        chars(number) >= MIN_LENGTH_FOR_NSN && self.fullmatch(pattern, number)
    }

    /// `_normalize`: a vanity number's keypad digits, or every digit's ASCII digit.
    fn normalize(&self, number: &str) -> String {
        if self.fullmatch("valid_alpha_phone", number) {
            number
                .chars()
                .filter_map(|c| self.tables.keypad(c))
                .map(char::from)
                .collect()
        } else {
            normalize_digits_only(number)
        }
    }

    /// `is_valid_number`.
    fn is_valid(&self, number: &PhoneNumber) -> bool {
        let Some(region) = self.region_code_for_number(number) else {
            return false;
        };
        let Some(meta) = self.region_or_code(number.country_code, region) else {
            return false;
        };
        if region != REGION_CODE_FOR_NON_GEO
            && self
                .region(region)
                .is_none_or(|own| number.country_code != own.meta.country_code)
        {
            return false;
        }
        number_type_known(&national_significant_number(number), meta)
    }

    /// `region_code_for_number`.
    fn region_code_for_number(&self, number: &PhoneNumber) -> Option<&'static str> {
        let regions = self.tables.code_regions(number.country_code)?;
        if let [only] = regions {
            return Some(only);
        }
        let national = national_significant_number(number);
        for name in regions {
            let Some(region) = self.region(name) else {
                continue;
            };
            if let Some(leading) = &region.patterns().leading {
                if leading.anchored().is_match(&national) {
                    return Some(name);
                }
            } else if number_type_known(&national, region) {
                return Some(name);
            }
        }
        None
    }

    /// `_extract_country_code`.
    fn extract_country_code<'a>(&self, number: &'a str) -> (u16, &'a str) {
        if number.is_empty() || number.starts_with('0') {
            return (0, number);
        }
        for end in 1..=number.len().min(MAX_LENGTH_COUNTRY_CODE) {
            let Some(code) = number.get(..end).and_then(|head| head.parse::<u16>().ok()) else {
                continue;
            };
            if self.tables.code_regions(code).is_some() {
                return (code, &number[end..]);
            }
        }
        (0, number)
    }

    /// `_maybe_extract_country_code` of the prefix's national number, or, with `after_plus`,
    /// of what follows its leading plus.
    fn maybe_extract_country_code(
        &self,
        prefix: &Prefix,
        after_plus: bool,
        region: Option<&Region>,
        keep_raw: bool,
        out: &mut PhoneNumber,
    ) -> Result<(u16, String), ParseError> {
        let number = match (after_plus, prefix.plus) {
            (true, Some(plus)) => &prefix.national[plus..],
            _ => prefix.national.as_str(),
        };
        if number.is_empty() {
            return Ok((0, String::new()));
        }
        let (source, full) = if prefix.plus.is_some() && !after_plus {
            (SOURCE_WITH_PLUS_SIGN, prefix.after_plus.as_str())
        } else {
            let digits = if after_plus {
                &prefix.after_plus
            } else {
                &prefix.whole_digits
            };
            let international = region.and_then(|region| region.patterns().international.as_ref());
            self.strip_idd(digits, international)
        };
        if keep_raw {
            out.source = source;
        }
        if source != SOURCE_FROM_DEFAULT_COUNTRY {
            if chars(full) <= MIN_LENGTH_FOR_NSN {
                return Err(ParseError::TooShortAfterIdd);
            }
            let (code, rest) = self.extract_country_code(full);
            if code != 0 {
                out.country_code = code;
                return Ok((code, rest.to_owned()));
            }
            return Err(ParseError::InvalidCountryCode);
        } else if let Some(region) = region {
            let own = region.meta.country_code.to_string();
            if let Some(potential) = full.strip_prefix(own.as_str()) {
                let potential =
                    strip_national_prefix(potential, region).unwrap_or(Cow::Borrowed(potential));
                if (!region.matches_national(full, GENERAL)
                    && region.matches_national(&potential, GENERAL))
                    || test_length(full, region) == Length::TooLong
                {
                    if keep_raw {
                        out.source = SOURCE_WITHOUT_PLUS_SIGN;
                    }
                    out.country_code = region.meta.country_code;
                    return Ok((region.meta.country_code, potential.into_owned()));
                }
            }
        }
        out.country_code = 0;
        Ok((0, String::new()))
    }

    /// The rest of `_maybe_strip_i18n_prefix_and_normalize` for a number with no leading plus,
    /// already normalized to ASCII digits.
    fn strip_idd<'h>(&self, number: &'h str, idd: Option<&Forms>) -> (u8, &'h str) {
        let Some(rest) = idd
            .filter(|_| !number.is_empty())
            .and_then(|prefix| prefix.strip_prefix(number))
        else {
            return (SOURCE_FROM_DEFAULT_COUNTRY, number);
        };
        if let Some((start, end)) = self.search("capturing_digit", rest)
            && normalize_digits_only(&rest[start..end]) == "0"
        {
            return (SOURCE_FROM_DEFAULT_COUNTRY, number);
        }
        (SOURCE_WITH_IDD, rest)
    }

    /// `_maybe_strip_extension`. Each of the extension pattern's branches needs a character no
    /// plain number holds (a label's letter, `;`, `#` or `~` of any width), so a number of
    /// ASCII digits and plain punctuation is not searched.
    fn strip_extension<'a>(&self, number: &'a str) -> (&'a str, &'a str) {
        if number.chars().all(|c| "0123456789 +-./()[]".contains(c)) {
            return ("", number);
        }
        if let Some(found) = self.tables.pattern("extension").search().captures(number) {
            let start = found.get(0).map_or(0, |whole| whole.start());
            if self.is_viable(&number[..start])
                && let Some(group) = found.iter().skip(1).flatten().next()
            {
                return (group.as_str(), &number[..start]);
            }
        }
        ("", number)
    }

    /// `_build_national_number_for_parsing`.
    fn build_national_number(&self, number: &str) -> Result<String, ParseError> {
        let index = number.find(RFC3966_PHONE_CONTEXT);
        let context = index.map(|index| {
            let start = index + RFC3966_PHONE_CONTEXT.len();
            let rest = number.get(start..).unwrap_or("");
            match rest.find(';') {
                Some(end) => &rest[..end],
                None => rest,
            }
        });
        let Some((index, context)) = index.zip(context) else {
            let mut national = self.extract_possible_number(number);
            if let Some(isdn) = national.find(RFC3966_ISDN_SUBADDRESS).filter(|at| *at > 0) {
                national = &national[..isdn];
            }
            return Ok(national.to_owned());
        };
        if context.is_empty()
            || !(self.fullmatch("rfc3966_global_number_digits", context)
                || self.fullmatch("rfc3966_domainname", context))
        {
            return Err(ParseError::NotANumber);
        }
        let mut national = String::new();
        if context.starts_with('+') {
            national.push_str(context);
        }
        let start = number
            .find(RFC3966_PREFIX)
            .map_or(0, |prefix| prefix + RFC3966_PREFIX.len());
        if start <= index {
            national.push_str(&number[start..index]);
        }
        if let Some(isdn) = national.find(RFC3966_ISDN_SUBADDRESS).filter(|at| *at > 0) {
            national.truncate(isdn);
        }
        Ok(national)
    }

    /// `phonenumbers.parse(number, region, keep_raw_input=keep_raw)`, with `None` for no
    /// region and `check_region` its `_check_region`.
    fn parse(
        &mut self,
        number: &str,
        region: Option<&str>,
        keep_raw: bool,
        check_region: bool,
    ) -> Result<PhoneNumber, ParseError> {
        let mut out = PhoneNumber::default();
        let prefix = self.prefix(number);
        if let Some(error) = prefix.error {
            return Err(error);
        }
        // `_check_region_for_parsing` reads the national number before its extension is
        // stripped, which starts with a plus exactly when the stripped one does.
        let valid_region = region.is_some_and(|region| self.region(region).is_some());
        if check_region && !valid_region && prefix.plus.is_none() {
            return Err(ParseError::InvalidCountryCode);
        }
        if keep_raw {
            number.clone_into(&mut out.raw_input);
        }
        if !prefix.extension.is_empty() {
            out.extension = Some(prefix.extension.clone());
        }
        let mut meta = region.and_then(|region| self.region(region));
        let (code, mut normalized) =
            match self.maybe_extract_country_code(&prefix, false, meta, keep_raw, &mut out) {
                Ok(found) => found,
                Err(ParseError::InvalidCountryCode) if prefix.plus.is_some() => {
                    let found =
                        self.maybe_extract_country_code(&prefix, true, meta, keep_raw, &mut out)?;
                    if found.0 == 0 {
                        return Err(ParseError::InvalidCountryCode);
                    }
                    found
                }
                Err(error) => return Err(error),
            };
        if code != 0 {
            let number_region = self.region_for_code(code);
            if Some(number_region) != region {
                meta = self.region_or_code(code, number_region);
            }
        } else {
            normalized.push_str(&prefix.whole_digits);
            if region.is_some() {
                // Python reads `metadata.country_code` of `None` here: an `AttributeError`
                // that the region check above leaves no way to reach.
                out.country_code = meta
                    .ok_or(ParseError::InvalidCountryCode)?
                    .meta
                    .country_code;
            } else if keep_raw {
                out.source = SOURCE_UNSPECIFIED;
            }
        }
        if chars(&normalized) < MIN_LENGTH_FOR_NSN {
            return Err(ParseError::TooShortNsn);
        }
        if let Some(meta) = meta
            && let Some(potential) = strip_national_prefix(&normalized, meta)
            && !matches!(
                test_length(&potential, meta),
                Length::TooShort | Length::IsPossibleLocalOnly | Length::InvalidLength
            )
        {
            normalized = potential.into_owned();
        }
        let length = chars(&normalized);
        if length < MIN_LENGTH_FOR_NSN {
            return Err(ParseError::TooShortNsn);
        }
        if length > MAX_LENGTH_FOR_NSN {
            return Err(ParseError::TooLong);
        }
        let bytes = normalized.as_bytes();
        if bytes.len() > 1 && bytes[0] == b'0' {
            out.italian_leading_zero = true;
            let mut zeros = 1;
            while zeros < bytes.len() - 1 && bytes[zeros] == b'0' {
                zeros += 1;
            }
            if zeros != 1 {
                out.leading_zeros = Some(zeros);
            }
        }
        out.national = normalized
            .parse::<u64>()
            .map_err(|_| ParseError::NotANumber)?;
        Ok(out)
    }

    /// `is_number_match(number, text)` with a parsed first number.
    fn number_match_os(&mut self, first: &PhoneNumber, text: &str) -> MatchType {
        match self.parse(text, Some(UNKNOWN_REGION), false, true) {
            Ok(second) => return number_match_oo(first, &second),
            Err(ParseError::InvalidCountryCode) => {}
            Err(_) => return MatchType::NotANumber,
        }
        let region = self.region_for_code(first.country_code);
        let second = if region == UNKNOWN_REGION {
            self.parse(text, None, false, false)
        } else {
            self.parse(text, Some(region), false, true)
        };
        let Ok(second) = second else {
            return MatchType::NotANumber;
        };
        let found = number_match_oo(first, &second);
        if region != UNKNOWN_REGION && found == MatchType::ExactMatch {
            return MatchType::NsnMatch;
        }
        found
    }

    /// The matcher's `_contains_only_valid_x_chars`.
    fn only_valid_x_chars(&mut self, number: &PhoneNumber, candidate: &str) -> bool {
        let points: Vec<(usize, char)> = candidate.char_indices().collect();
        let mut index = 0;
        while index + 1 < points.len() {
            let c = points[index].1;
            if c == 'x' || c == 'X' {
                let next = points[index + 1].1;
                if next == 'x' || next == 'X' {
                    index += 1;
                    let rest = &candidate[points[index].0..];
                    if self.number_match_os(number, rest) != MatchType::NsnMatch {
                        return false;
                    }
                } else if number.extension.as_deref()
                    != Some(normalize_digits_only(&candidate[points[index].0..]).as_str())
                {
                    return false;
                }
            }
            index += 1;
        }
        true
    }

    /// The matcher's `_is_national_prefix_present_if_required`.
    fn national_prefix_present_if_required(&self, number: &PhoneNumber) -> bool {
        if number.source != SOURCE_FROM_DEFAULT_COUNTRY {
            return true;
        }
        let Some(region) = self.region(self.region_for_code(number.country_code)) else {
            return true;
        };
        let national = national_significant_number(number);
        let patterns = region.patterns();
        for (format, (full, lead)) in region.meta.formats.iter().zip(&patterns.formats) {
            if lead
                .as_ref()
                .is_some_and(|lead| !lead.anchored().is_match(&national))
            {
                continue;
            }
            if !full.whole().is_match(&national) {
                continue;
            }
            if !format.has_national_prefix_rule
                || format.optional_when_formatting
                || format.first_group_only
            {
                return true;
            }
            let raw = normalize_digits_only(&number.raw_input);
            return strip_national_prefix(&raw, region).is_some();
        }
        true
    }

    /// Whether `parse(candidate, region, keep_raw_input=True)` succeeds and the matcher's
    /// `_verify` at leniency VALID passes: the region-dependent half of `_parse_and_verify`;
    /// and whether the answer is every region's. It is when the parse read the country code
    /// after the candidate's plus: the region then decides neither the parse, which skips its
    /// region check and dialling prefix, nor the checks, which read the number's own region.
    pub(crate) fn valid(&mut self, candidate: &str, region: &str) -> (bool, bool) {
        let Ok(number) = self.parse(candidate, Some(region), true, true) else {
            return (false, false);
        };
        let valid = self.is_valid(&number)
            && self.only_valid_x_chars(&number, candidate)
            && self.national_prefix_present_if_required(&number);
        (valid, number.source == SOURCE_WITH_PLUS_SIGN)
    }
}

/// `national_significant_number`.
fn national_significant_number(number: &PhoneNumber) -> String {
    let mut national = String::new();
    if number.italian_leading_zero {
        for _ in 0..number.leading_zeros.unwrap_or(1) {
            national.push('0');
        }
    }
    national.push_str(&number.national.to_string());
    national
}

/// `_is_number_matching_desc` of description `index`.
fn matches_desc(national: &str, region: &Region, index: usize) -> bool {
    let Some(desc) = &region.meta.descs[index] else {
        return false;
    };
    if !desc.lengths.is_empty() && !desc.lengths.contains(&length_u8(national)) {
        return false;
    }
    region.matches_national(national, index)
}

/// A code-point length as the possible lengths hold it; past `u8` no length matches.
fn length_u8(text: &str) -> u8 {
    u8::try_from(chars(text)).unwrap_or(u8::MAX)
}

/// `_number_type_helper(...) != UNKNOWN`.
fn number_type_known(national: &str, region: &Region) -> bool {
    if !matches_desc(national, region, GENERAL) {
        return false;
    }
    if KNOWN_TYPES
        .iter()
        .any(|index| matches_desc(national, region, *index))
    {
        return true;
    }
    !region.meta.same_mobile_and_fixed_line && matches_desc(national, region, MOBILE)
}

/// `_test_number_length` for the UNKNOWN type: the general description's lengths.
fn test_length(national: &str, region: &Region) -> Length {
    let Some(general) = region.meta.descs[GENERAL]
        .as_ref()
        .filter(|desc| !desc.lengths.is_empty())
    else {
        return Length::InvalidLength;
    };
    let possible = general.lengths;
    let length = chars(national);
    if general
        .local_lengths
        .iter()
        .any(|local| usize::from(*local) == length)
    {
        return Length::IsPossibleLocalOnly;
    }
    let minimum = usize::from(possible[0]);
    let maximum = usize::from(possible[possible.len() - 1]);
    if minimum == length {
        Length::IsPossible
    } else if minimum > length {
        Length::TooShort
    } else if maximum < length {
        Length::TooLong
    } else if possible[1..].iter().any(|p| usize::from(*p) == length) {
        Length::IsPossible
    } else {
        Length::InvalidLength
    }
}

/// `_maybe_strip_national_prefix_carrier_code` without the carrier code.
fn strip_national_prefix<'h>(number: &'h str, region: &Region) -> Option<Cow<'h, str>> {
    let prefix = region.patterns().prefix_parse.as_ref()?;
    if number.is_empty() {
        return None;
    }
    let national = if let Some(rule) = region.meta.national_prefix_transform_rule {
        let found = prefix.anchored().captures(number)?;
        let groups = found.len() - 1;
        let end = found.get(0).map_or(0, |whole| whole.end());
        if found.get(groups).is_some() {
            let mut transformed = String::new();
            let mut rule = rule.chars().peekable();
            while let Some(c) = rule.next() {
                if c == '\\'
                    && let Some(group) = rule.peek().and_then(|next| next.to_digit(10))
                {
                    rule.next();
                    if let Some(text) = usize::try_from(group).ok().and_then(|g| found.get(g)) {
                        transformed.push_str(text.as_str());
                    }
                    continue;
                }
                transformed.push(c);
            }
            transformed.push_str(&number[end..]);
            Cow::Owned(transformed)
        } else {
            Cow::Borrowed(&number[end..])
        }
    } else {
        Cow::Borrowed(prefix.strip_prefix(number)?)
    };
    if region.matches_national(number, GENERAL) && !region.matches_national(&national, GENERAL) {
        return None;
    }
    Some(national)
}

/// `PhoneNumber` equality after `_copy_core_fields_only`, with the country codes given.
fn core_equal(a: &PhoneNumber, b: &PhoneNumber, a_code: u16, b_code: u16) -> bool {
    let zeros = |n: &PhoneNumber| n.italian_leading_zero.then(|| n.leading_zeros.unwrap_or(1));
    a_code == b_code
        && a.national == b.national
        && a.extension == b.extension
        && a.italian_leading_zero == b.italian_leading_zero
        && zeros(a) == zeros(b)
}

/// `_is_number_match_OO`.
fn number_match_oo(a: &PhoneNumber, b: &PhoneNumber) -> MatchType {
    if let (Some(x), Some(y)) = (&a.extension, &b.extension)
        && x != y
    {
        return MatchType::NoMatch;
    }
    let suffix = || {
        let (x, y) = (a.national.to_string(), b.national.to_string());
        x.ends_with(&y) || y.ends_with(&x)
    };
    if a.country_code != 0 && b.country_code != 0 {
        if core_equal(a, b, a.country_code, b.country_code) {
            return MatchType::ExactMatch;
        }
        if a.country_code == b.country_code && suffix() {
            return MatchType::ShortNsnMatch;
        }
        return MatchType::NoMatch;
    }
    if core_equal(a, b, b.country_code, b.country_code) {
        return MatchType::NsnMatch;
    }
    if suffix() {
        return MatchType::ShortNsnMatch;
    }
    MatchType::NoMatch
}
