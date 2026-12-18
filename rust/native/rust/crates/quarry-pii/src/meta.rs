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

//! The shapes of the generated tables (`data.rs`): python-phonenumbers' metadata and the
//! pattern finders' declared strings.

/// A `PhoneNumberDesc`: the national number pattern and the possible lengths.
#[derive(Debug)]
pub(crate) struct Desc {
    pub pattern: Option<&'static str>,
    pub lengths: &'static [u8],
    pub local_lengths: &'static [u8],
}

/// A `NumberFormat`, as the matcher's national-prefix check reads it.
#[derive(Debug)]
pub(crate) struct Format {
    pub pattern: &'static str,
    /// The last of its leading-digits patterns.
    pub leading_digits: Option<&'static str>,
    pub has_national_prefix_rule: bool,
    pub optional_when_formatting: bool,
    pub first_group_only: bool,
}

/// The descriptions of a region's metadata, in the generator's `TYPES` order.
pub(crate) const GENERAL: usize = 0;
pub(crate) const FIXED_LINE: usize = 1;
pub(crate) const MOBILE: usize = 2;
/// The number types `_number_type_helper` reads before the mobile type, in its order.
pub(crate) const KNOWN_TYPES: [usize; 9] = [4, 3, 5, 7, 6, 8, 9, 10, FIXED_LINE];

/// One region's or non-geographic country code's `PhoneMetadata`.
#[derive(Debug)]
pub(crate) struct Meta {
    pub id: &'static str,
    pub country_code: u16,
    pub international_prefix: Option<&'static str>,
    pub national_prefix_for_parsing: Option<&'static str>,
    pub national_prefix_transform_rule: Option<&'static str>,
    pub leading_digits: Option<&'static str>,
    pub same_mobile_and_fixed_line: bool,
    pub formats: &'static [Format],
    /// General, fixed line, mobile, toll free, premium rate, shared cost, personal number,
    /// `VoIP`, pager, UAN, voicemail.
    pub descs: [Option<Desc>; 11],
}

/// A filter of a pattern finder's string: a match is dropped when `pattern` matches the text
/// from `left` characters before the match to `right` after it, in its message.
#[derive(Debug)]
pub struct Unless {
    /// The rule's name of the filter string.
    pub name: &'static str,
    /// Its regex.
    pub pattern: &'static str,
    /// Characters read before the match.
    pub left: usize,
    /// Characters read after it.
    pub right: usize,
}

/// One declared string of a pattern finder's rule: a `regex fullword` string with its
/// neighbors, its check and the filters its rule drops its matches by.
#[derive(Debug)]
pub struct PatternString {
    /// The string's name, without `$`.
    pub name: &'static str,
    /// Its regex.
    pub pattern: &'static str,
    /// Its `before` spec.
    pub before: &'static str,
    /// Its `after` spec.
    pub after: &'static str,
    /// Its `valid` check.
    pub check: Option<&'static str>,
    /// The filters of its matches.
    pub unless: &'static [Unless],
}
