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

//! JSON in response schemas, with exact canonical decimals.

use std::cmp::Ordering;

use indexmap::IndexMap;

use super::{Json, JsonString, Output, PYTHON_INT_DIGITS, Scalar, StringToken, read};
use crate::foundation::numbers::Int;

/// Significant digits and a decimal power. Zero has one representation.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Decimal {
    digits: String,
    power: i64,
    negative: bool,
}

impl Decimal {
    fn read(text: &str) -> Option<Self> {
        let (mantissa, exponent) = match text.split_once(['e', 'E']) {
            Some((mantissa, exponent)) => (mantissa, exponent.parse::<i64>().ok()?),
            None => (text, 0),
        };
        let (negative, mantissa) = mantissa
            .strip_prefix('-')
            .map_or((false, mantissa), |s| (true, s));
        let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let count = whole.len().checked_add(fraction.len())?;
        if count > PYTHON_INT_DIGITS {
            return None;
        }
        let mut digits = String::with_capacity(count);
        digits.push_str(whole);
        digits.push_str(fraction);
        let significant = digits.trim_start_matches('0');
        if significant.is_empty() {
            return Some(Self {
                digits: "0".into(),
                power: 0,
                negative: false,
            });
        }
        let trimmed = significant.trim_end_matches('0');
        let power = exponent
            .checked_sub(i64::try_from(fraction.len()).ok()?)?
            .checked_add(i64::try_from(significant.len() - trimmed.len()).ok()?)?;
        // Bound both the retained coefficient and any expansion into an integer.
        let limit = i64::try_from(PYTHON_INT_DIGITS).ok()?;
        if power < -limit || power.checked_add(i64::try_from(trimmed.len()).ok()?)? > limit {
            return None;
        }
        Some(Self {
            digits: trimmed.into(),
            power,
            negative,
        })
    }

    pub(crate) fn is_integer(&self) -> bool {
        self.power >= 0
    }

    pub(crate) fn from_json(value: &Json) -> Option<Self> {
        match value {
            Json::Int(value) => Self::read(&value.text()),
            Json::Float(value) if value.is_finite() => Self::read(&value.to_string()),
            _ => None,
        }
    }

    fn magnitude(&self) -> i64 {
        self.power + i64::try_from(self.digits.len()).expect("bounded coefficient")
    }

    pub(crate) fn compare(&self, other: &Self) -> Ordering {
        if self.negative != other.negative {
            return other.negative.cmp(&self.negative);
        }
        let order = match (self.digits == "0", other.digits == "0") {
            (false, false) => self
                .magnitude()
                .cmp(&other.magnitude())
                .then_with(|| self.digits.cmp(&other.digits)),
            (left, right) => right.cmp(&left),
        };
        if self.negative {
            order.reverse()
        } else {
            order
        }
    }

    pub(crate) fn as_f64(&self) -> Option<f64> {
        let sign = if self.negative { "-" } else { "" };
        let value = format!("{sign}{}e{}", self.digits, self.power)
            .parse::<f64>()
            .ok()?;
        (value.is_finite() && (value != 0.0 || self.digits == "0")).then_some(value)
    }

    fn into_json(self) -> Option<Json> {
        if self.is_integer() {
            let mut written = String::new();
            if self.negative {
                written.push('-');
            }
            written.push_str(&self.digits);
            written.extend(std::iter::repeat_n('0', usize::try_from(self.power).ok()?));
            return Int::parse(&written).map(Json::Int);
        }
        self.as_f64().map(Json::Float)
    }
}

/// A decoded reply value before schema validation.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ModelJson {
    Null,
    Bool(bool),
    Number(Decimal),
    String(String),
    Array(Vec<Self>),
    Object(IndexMap<String, Self>),
}

impl ModelJson {
    pub(crate) fn parse(text: &str) -> Option<Self> {
        read(text, false, &mut ModelTree).ok()
    }

    pub(crate) fn into_json(self) -> Option<Json> {
        Some(match self {
            Self::Null => Json::Null,
            Self::Bool(flag) => Json::Bool(flag),
            Self::Number(number) => return number.into_json(),
            Self::String(text) => Json::from(text),
            Self::Array(items) => Json::Array(
                items
                    .into_iter()
                    .map(Self::into_json)
                    .collect::<Option<Vec<_>>>()?
                    .into(),
            ),
            Self::Object(fields) => Json::Object(
                fields
                    .into_iter()
                    .map(|(key, value)| Some((JsonString::new(&key), value.into_json()?)))
                    .collect::<Option<Vec<_>>>()?
                    .into(),
            ),
        })
    }
}

struct ModelTree;

impl<'a> Output<'a> for ModelTree {
    type Value = ModelJson;
    type Key = String;
    type Error = ();

    fn scalar(&mut self, scalar: Scalar<'a>, depth: usize) -> Result<ModelJson, ()> {
        if depth > 128 {
            return Err(());
        }
        Ok(match scalar {
            Scalar::Null => ModelJson::Null,
            Scalar::Bool(value) => ModelJson::Bool(value),
            Scalar::String(text) if !text.lone_surrogate => {
                ModelJson::String(text.text.into_owned())
            }
            Scalar::Integer(text) | Scalar::Float(text) => {
                ModelJson::Number(Decimal::read(text).ok_or(())?)
            }
            _ => return Err(()),
        })
    }

    fn key(&mut self, key: StringToken<'a>, depth: usize) -> Result<String, ()> {
        if depth > 128 || key.lone_surrogate {
            return Err(());
        }
        Ok(key.text.into_owned())
    }

    fn array(&mut self, items: Vec<ModelJson>, depth: usize) -> Result<ModelJson, ()> {
        (depth <= 128).then_some(ModelJson::Array(items)).ok_or(())
    }

    fn object(&mut self, entries: Vec<(String, ModelJson)>, depth: usize) -> Result<ModelJson, ()> {
        if depth > 128 {
            return Err(());
        }
        Ok(ModelJson::Object(entries.into_iter().collect()))
    }
}
