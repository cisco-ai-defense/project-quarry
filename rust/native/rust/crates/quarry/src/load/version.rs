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

//! PEP 440 versions and the `requires_quarry` requirement (S-F-4, S-F-5).

use std::cmp::Ordering;
use std::fmt::{self, Write as _};

use super::{ErrorClass, Issue, LoadError};
use crate::foundation::numbers::Int;
use crate::foundation::numbers::decimal_digit_limit;
use crate::template::pyjinja::py_isspace;

const ZERO: Int = Int::Small(0);

/// A PEP 440 version, ordered as PEP 440 orders versions (so `2.0.0a1 < 2.0.0`).
#[derive(Clone, Debug)]
pub struct Version {
    text: String,
    epoch: Int,
    release: Vec<Int>,
    /// `(phase, number)`: `a` 0, `b` 1, `rc` 2.
    pre: Option<(u8, Int)>,
    post: Option<Int>,
    dev: Option<Int>,
    /// The local segments after `+`, lowercased (PEP 440 local version label).
    local: Option<Vec<Local>>,
}

/// One segment of a local version label: a number orders above any text (PEP 440).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Local {
    Text(String),
    Number(Int),
}

impl Local {
    fn parse(part: &str) -> Result<Local, LoadError> {
        if is_digits(part) {
            number(part).map(Local::Number)
        } else {
            Ok(Local::Text(part.to_owned()))
        }
    }
}

impl Version {
    /// Parses a PEP 440 version, as `packaging.version.Version` reads one: an optional
    /// `v`, an epoch, a release, a pre-release, a post-release and a development release,
    /// with PEP 440's alternative spellings, and a local label after `+`, ordered as
    /// `packaging` orders it.
    #[must_use]
    pub fn parse(text: &str) -> Option<Version> {
        Self::parse_checked(text).ok().flatten()
    }

    // Validate the whole endpoint before converting any component, as packaging does.
    fn parse_checked(text: &str) -> Result<Option<Version>, LoadError> {
        let lower = text.trim_matches(py_isspace).to_ascii_lowercase();
        let (public, local) = match lower.split_once('+') {
            Some((public, local)) => (public, Some(local)),
            None => (lower.as_str(), None),
        };
        if local.is_some_and(|local| {
            local.is_empty()
                || !local
                    .split(['.', '-', '_'])
                    .all(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_alphanumeric()))
        }) {
            return Ok(None);
        }
        let mut rest = public.strip_prefix('v').unwrap_or(public);
        let mut epoch = "0";
        if let Some((head, tail)) = rest.split_once('!') {
            if !is_digits(head) {
                return Ok(None);
            }
            epoch = head;
            rest = tail;
        }
        let release_end = rest
            .find(|c: char| !(c.is_ascii_digit() || c == '.'))
            .unwrap_or(rest.len());
        let (release_text, mut rest) = rest.split_at(release_end);
        // A `.` after the release separates the next segment, as in `1.0.a1`; nothing
        // else follows it (`1.` and `1.-1` are not versions).
        let release_text = match release_text.strip_suffix('.') {
            Some(release) if rest.starts_with(|c: char| c.is_ascii_alphabetic()) => release,
            Some(_) => return Ok(None),
            None => release_text,
        };
        if release_text.split('.').any(str::is_empty) {
            return Ok(None);
        }
        let mut pre = None;
        let mut post = None;
        let mut dev = None;
        if let Some((phase, number, tail)) = segment(
            rest,
            &[
                ("alpha", 0),
                ("a", 0),
                ("beta", 1),
                ("b", 1),
                ("preview", 2),
                ("pre", 2),
                ("rc", 2),
                ("c", 2),
            ],
        ) {
            pre = Some((phase, number));
            rest = tail;
        }
        if let Some((_, number, tail)) = segment(rest, &[("post", 0), ("rev", 0), ("r", 0)]) {
            post = Some(number);
            rest = tail;
        } else if let Some(tail) = rest.strip_prefix('-') {
            let end = tail
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(tail.len());
            if end > 0 {
                post = Some(&tail[..end]);
                rest = &tail[end..];
            }
        }
        if let Some((_, number, tail)) = segment(rest, &[("dev", 0)]) {
            dev = Some(number);
            rest = tail;
        }
        if !rest.is_empty() {
            return Ok(None);
        }
        let epoch = number(epoch)?;
        let release = release_text
            .split('.')
            .map(number)
            .collect::<Result<_, _>>()?;
        let pre = pre
            .map(|(phase, digits)| number(digits).map(|number| (phase, number)))
            .transpose()?;
        let post = post.map(number).transpose()?;
        let dev = dev.map(number).transpose()?;
        let local = local
            .map(|label| {
                label
                    .split(['.', '-', '_'])
                    .map(Local::parse)
                    .collect::<Result<_, _>>()
            })
            .transpose()?;
        Ok(Some(Version {
            text: text.to_owned(),
            epoch,
            release,
            pre,
            post,
            dev,
            local,
        }))
    }

    /// The version as `packaging`'s `str(Version(...))` writes it: lowercase, each segment
    /// in its canonical spelling, the local label joined by `.`.
    #[must_use]
    pub fn normalized(&self) -> String {
        let mut out = String::new();
        if self.epoch != ZERO {
            let _ = write!(out, "{}!", self.epoch.text());
        }
        let release: Vec<String> = self.release.iter().map(Int::text).collect();
        out.push_str(&release.join("."));
        if let Some((phase, number)) = &self.pre {
            out.push_str(["a", "b", "rc"][usize::from(*phase)]);
            out.push_str(&number.text());
        }
        if let Some(number) = &self.post {
            let _ = write!(out, ".post{}", number.text());
        }
        if let Some(number) = &self.dev {
            let _ = write!(out, ".dev{}", number.text());
        }
        if let Some(local) = &self.local {
            let parts: Vec<String> = local
                .iter()
                .map(|part| match part {
                    Local::Text(text) => text.clone(),
                    Local::Number(number) => number.text(),
                })
                .collect();
            out.push('+');
            out.push_str(&parts.join("."));
        }
        out
    }

    fn key(&self) -> OrderKey {
        let mut release = self.release.clone();
        while release.len() > 1 && release.last() == Some(&ZERO) {
            release.pop();
        }
        // packaging's ordering: a dev release of a final version sorts before its
        // pre-releases; no pre-release sorts after every pre-release.
        let pre = match (&self.pre, &self.post, &self.dev) {
            (None, None, Some(_)) => (0, ZERO),
            (Some((phase, number)), _, _) => (1 + phase, number.clone()),
            _ => (9, ZERO),
        };
        let post = self.post.clone().map_or((0, ZERO), |number| (1, number));
        let dev = self.dev.clone().map_or((1, ZERO), |number| (0, number));
        (
            self.epoch.clone(),
            release,
            pre,
            post,
            dev,
            self.local.clone(),
        )
    }
}

/// An optional separator, one of `names`, an optional separator and an optional number.
fn segment<'a>(text: &'a str, names: &[(&str, u8)]) -> Option<(u8, &'a str, &'a str)> {
    let text = text.strip_prefix(['.', '-', '_']).unwrap_or(text);
    let (name, phase) = names.iter().find(|(name, _)| text.starts_with(name))?;
    let rest = &text[name.len()..];
    let rest = rest.strip_prefix(['.', '-', '_']).unwrap_or(rest);
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    let number = if end == 0 { "0" } else { &rest[..end] };
    Some((*phase, number, &rest[end..]))
}

fn is_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}

fn number(text: &str) -> Result<Int, LoadError> {
    if let Some(message) = decimal_digit_limit(text.len()) {
        return Err(LoadError::new(ErrorClass::VersionDigits, message));
    }
    Ok(Int::parse(text).expect("PEP 440 syntax guarantees decimal digits"))
}

/// A version's place in PEP 440's order: epoch, release without trailing zeros, then the
/// pre-release, post-release and development release as ordered pairs, then the local
/// label, where no label orders first.
type OrderKey = (
    Int,
    Vec<Int>,
    (u8, Int),
    (u8, Int),
    (u8, Int),
    Option<Vec<Local>>,
);

impl PartialEq for Version {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl Eq for Version {}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Version {
    fn cmp(&self, other: &Self) -> Ordering {
        self.key().cmp(&other.key())
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

/// A `requires_quarry` declaration: an inclusive lower bound and an optional exclusive upper
/// bound.
#[derive(Clone, Debug)]
pub struct Requirement {
    /// `>=` this.
    pub lower: Version,
    /// `<` this.
    pub upper: Option<Version>,
}

pub(crate) const REQUIREMENT_KEY: &str = "requires_quarry";

/// Check one rule's metadata for source admission or archive verification.
pub(crate) fn check_requirement(
    source: &str,
    rule: &str,
    written: Option<&str>,
    version: &Version,
) -> Result<Result<Option<Requirement>, Issue>, LoadError> {
    let Some(declaration) = written else {
        return Ok(Ok(None));
    };
    let reason = match Requirement::parse_checked(declaration)? {
        None => "invalid_requirement",
        Some(requirement) if *version < requirement.lower => "runtime_below_minimum",
        Some(requirement)
            if requirement
                .upper
                .as_ref()
                .is_some_and(|upper| version >= upper) =>
        {
            "runtime_at_or_above_upper_bound"
        }
        Some(requirement) => return Ok(Ok(Some(requirement))),
    };
    Ok(Err(Issue {
        source: source.to_owned(),
        rule: rule.to_owned(),
        declaration: declaration.to_owned(),
        running_version: version.to_string(),
        reason,
    }))
}

impl Requirement {
    /// Parses exactly `>=LOWER` or `>=LOWER,<UPPER` with `LOWER < UPPER` (S-F-4).
    #[must_use]
    pub fn parse(declaration: &str) -> Option<Requirement> {
        Self::parse_checked(declaration).ok().flatten()
    }

    pub(crate) fn parse_checked(declaration: &str) -> Result<Option<Requirement>, LoadError> {
        let Some(bounds) = declaration.strip_prefix(">=") else {
            return Ok(None);
        };
        let (lower, upper) = match bounds.split_once(",<") {
            Some((lower, upper)) => (lower, Some(upper)),
            None => (bounds, None),
        };
        let invalid = |text: &str| text.is_empty() || text.contains(|c| c == ',' || py_isspace(c));
        if invalid(lower) || upper.is_some_and(invalid) {
            return Ok(None);
        }
        let Some(lower) = Version::parse_checked(lower)? else {
            return Ok(None);
        };
        let upper = match upper {
            Some(upper) => {
                let Some(upper) = Version::parse_checked(upper)? else {
                    return Ok(None);
                };
                Some(upper)
            }
            None => None,
        };
        if upper.as_ref().is_some_and(|upper| lower >= *upper) {
            return Ok(None);
        }
        Ok(Some(Requirement { lower, upper }))
    }

    /// The requirement both `self` and `other` state: the greatest lower bound and the least
    /// upper bound (S-F-5).
    #[must_use]
    pub fn intersect(&self, other: &Requirement) -> Requirement {
        let lower = if other.lower > self.lower {
            other.lower.clone()
        } else {
            self.lower.clone()
        };
        let upper = match (&self.upper, &other.upper) {
            (Some(a), Some(b)) => Some(if b < a { b.clone() } else { a.clone() }),
            (Some(a), None) => Some(a.clone()),
            (None, b) => b.clone(),
        };
        Requirement { lower, upper }
    }
}

impl Requirement {
    /// The requirement with each bound as `packaging` writes it, as Python records a linked
    /// rule's requirement (S-F-5).
    #[must_use]
    pub fn normalized(&self) -> String {
        let mut out = format!(">={}", self.lower.normalized());
        if let Some(upper) = &self.upper {
            out.push_str(",<");
            out.push_str(&upper.normalized());
        }
        out
    }
}

impl fmt::Display for Requirement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, ">={}", self.lower)?;
        if let Some(upper) = &self.upper {
            write!(f, ",<{upper}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(text: &str) -> Version {
        Version::parse(text).unwrap()
    }

    #[test]
    fn versions_order_as_pep_440_orders_them() {
        assert!(v("2.0.0a1") < v("2.0.0"));
        assert!(v("2.0.0.dev1") < v("2.0.0a1"));
        assert_eq!(v("2.0"), v("2.0.0"));
        assert!(v("2.0.0") < v("2.0.0.post1"));
        assert!(v("1.0rc1") < v("1.0"));
        assert!(Version::parse("~=2.0").is_none());
        // `packaging` rejects a trailing dot and orders local labels.
        assert!(Version::parse("1.").is_none());
        assert!(Version::parse("1.-1").is_none());
        assert_eq!(v("1.0.a1"), v("1.0a1"));
        assert!(v("1.0+a") < v("1.0+z"));
        assert!(v("1.0") < v("1.0+a"));
        assert!(v("1.0+a") < v("1.0+1"));
        assert_eq!(v("2.0.0A1").normalized(), "2.0.0a1");
        assert_eq!(v("1.0-r2.DEV3+Ab-1").normalized(), "1.0.post2.dev3+ab.1");
    }

    #[test]
    fn requirements_parse_exactly() {
        assert!(Requirement::parse(">=2.0.0").is_some());
        assert!(Requirement::parse(">=1.0,<9").is_some());
        assert!(Requirement::parse(">=9,<1").is_none());
        assert!(Requirement::parse("~=2.0").is_none());
        assert!(Requirement::parse(">= 2.0").is_none());
        let joined = Requirement::parse(">=2.0.0a1")
            .unwrap()
            .intersect(&Requirement::parse(">=1.0,<9").unwrap());
        assert_eq!(joined.to_string(), ">=2.0.0a1,<9");
    }
}
