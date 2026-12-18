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

//! Coordinates and annotations shared by input and span readers.

use std::sync::Arc;

use serde_json::{Value as J, json};

/// How a span's offsets were placed (S-G-18).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Precision {
    /// Found in the text it names.
    Exact,
    /// Mapped from a derived text in proportion.
    Interpolated,
    /// The whole segment a derived match lies in.
    Enclosing,
}

impl Precision {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Precision::Exact => "exact",
            Precision::Interpolated => "interpolated",
            Precision::Enclosing => "enclosing",
        }
    }
}

/// A value class's construction error (S-G-16 to S-G-18): Python's `TypeError` or
/// `ValueError`, with its message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Invalid {
    /// A wrong type.
    Type(&'static str),
    /// A wrong value.
    Value(&'static str),
}

/// A score in [0, 1] (S-G-16).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score(f64);

impl Score {
    /// `Score(value)`: a finite number in [0, 1], stored as a float.
    ///
    /// # Errors
    ///
    /// `ValueError` for a value out of range or not finite.
    pub fn new(value: f64) -> Result<Score, Invalid> {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(Invalid::Value("score must be a finite number from 0 to 1"));
        }
        Ok(Score(value))
    }

    /// The value.
    #[must_use]
    pub fn value(self) -> f64 {
        self.0
    }

    /// `to_dict()`.
    #[must_use]
    pub fn to_json(self) -> J {
        json!({"value": self.0})
    }
}

/// What a span adapter returns (S-G-17): a range of one message's text.
#[derive(Clone, Debug, PartialEq)]
pub struct MessageSpan {
    /// The message's index.
    pub message_index: usize,
    /// The start, in code points.
    pub start: usize,
    /// The end, in code points.
    pub end: usize,
    /// The adapter's score.
    pub score: Option<Score>,
    /// The adapter's label.
    pub label: Option<Arc<str>>,
}

impl MessageSpan {
    /// `MessageSpan(message_index, start, end, score, label)`.
    ///
    /// # Errors
    ///
    /// `ValueError` when `end` is not after `start`; `TypeError` for an empty label.
    pub fn new(
        message_index: usize,
        start: usize,
        end: usize,
        score: Option<Score>,
        label: Option<&str>,
    ) -> Result<MessageSpan, Invalid> {
        if end <= start {
            return Err(Invalid::Value("span end must be greater than start"));
        }
        if label.is_some_and(str::is_empty) {
            return Err(Invalid::Type("span label must be a non-empty string"));
        }
        Ok(MessageSpan {
            message_index,
            start,
            end,
            score,
            label: label.map(Arc::from),
        })
    }
}

/// The input item a span's text belongs to (S-G-18): an item of a list section by its id, or
/// a single section (`item` `None`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InputText {
    /// The section, `namespace.section`.
    pub input: Arc<str>,
    /// The item's id.
    pub item: Option<Arc<str>>,
}
