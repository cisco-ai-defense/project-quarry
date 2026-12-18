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

//! Quarry's PII finders and the checks of `valid "name"`.

#![forbid(unsafe_code)]

pub mod checks;
mod compiled;
#[rustfmt::skip]
#[allow(clippy::all, clippy::pedantic)]
mod data;
mod email;
mod iban;
mod meta;
mod phone;
mod phonelib;
mod tables;

pub use meta::{PatternString, Unless};

/// The python-phonenumbers version whose metadata and matcher the phone finder copies.
pub const PHONENUMBERS_VERSION: &str = data::PHONENUMBERS;

/// The builder a pattern finder's alias reads: every message the rule passes, joined by
/// U+3002, which no pattern matches.
pub const PATTERN_FINDER_BUILDER: &str = data::PATTERN_FINDER_BUILDER;

/// The finders that search the whole text sent, sorted.
pub const TEXT_FINDERS: [&str; 2] = ["iban_code", "phone_number"];

/// The declared strings of pattern finder `name`, in its rule's order.
#[must_use]
pub fn pattern_finder(name: &str) -> Option<&'static [PatternString]> {
    data::PATTERN_FINDERS
        .iter()
        .find(|(finder, _)| *finder == name)
        .map(|(_, strings)| *strings)
}

/// Every finder's name, sorted: the text finders and the pattern finders.
#[must_use]
pub fn finder_names() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = data::PATTERN_FINDERS
        .iter()
        .map(|(name, _)| *name)
        .chain(TEXT_FINDERS)
        .collect();
    names.sort_unstable();
    names
}

/// A search its caller stopped, such as at a passed deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stopped;

/// The phone and IBAN finders. A prepared family shares its compiled forms across threads.
pub struct Finders {
    tables: compiled::Tables,
}

impl Default for Finders {
    fn default() -> Self {
        Finders::new()
    }
}

impl Finders {
    /// The finders, with nothing compiled yet.
    #[must_use]
    pub fn new() -> Finders {
        Finders {
            tables: compiled::Tables::new(),
        }
    }

    /// Compiles the forms reached by the named finder. An unknown finder returns `None`.
    pub fn prepare(&self, name: &str) -> Option<()> {
        match name {
            "phone_number" => self.tables.prepare_phone(),
            "iban_code" => self.tables.prepare_iban(),
            _ => return None,
        }
        Some(())
    }

    /// The text finder `name`'s byte ranges of `text`, each once, sorted; `None` for a name
    /// that is no text finder. `stopped` is asked between candidates, and its `true` stops
    /// the search.
    ///
    /// # Errors
    ///
    /// [`Stopped`] when `stopped` stopped the search.
    pub fn find(
        &self,
        name: &str,
        text: &str,
        stopped: &mut dyn FnMut() -> bool,
    ) -> Option<Result<Vec<(usize, usize)>, Stopped>> {
        match name {
            "phone_number" => Some(phone::find(&self.tables, text, stopped)),
            "iban_code" => Some(iban::find(&self.tables, text, stopped)),
            _ => None,
        }
    }
}

/// The checks `valid` names, sorted.
pub const CHECKS: [&str; 10] = [
    "aba_routing_number",
    "credit_card_number",
    "email",
    "ip_address",
    "it_drivers_license_number",
    "jp_drivers_license_number",
    "medical_license_number",
    "nhs_number",
    "uae_passport_number",
    "us_ssn",
];

/// The check `name`, which keeps a match whose text it accepts.
#[must_use]
pub fn check(name: &str) -> Option<fn(&str) -> bool> {
    Some(match name {
        "aba_routing_number" => checks::aba_routing_number,
        "credit_card_number" => checks::credit_card_number,
        "email" => checks::email,
        "ip_address" => checks::ip_address,
        "it_drivers_license_number" => checks::it_drivers_license_number,
        "jp_drivers_license_number" => checks::jp_drivers_license_number,
        "medical_license_number" => checks::medical_license_number,
        "nhs_number" => checks::nhs_number,
        "uae_passport_number" => checks::uae_passport_number,
        "us_ssn" => checks::us_ssn,
        _ => return None,
    })
}
