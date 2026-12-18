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

//! Immutable operations. A model mapping supplies owned strings and an extension borrows literals.

/// How to render a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Render<T> {
    /// Escape the role and content as JSON.
    Json,
    /// Strip the named opening and closing tags from the escaped record.
    Strip(T),
    /// Render evidence with the model's seeded boundary, including tool calls.
    Evidence,
}

/// How to charge framing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Separator<T> {
    /// A fixed token count per record.
    Fixed(u16),
    /// Count this text once per record.
    Each(T),
    /// Count this text only between records.
    Between(T),
}

/// How to fit overlong records.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Fit {
    /// Search the ordinary boundary list.
    Longest,
    /// Interpolate at token ranks using the measured blank record.
    Ranked,
    /// Cut the escaped JSON body, reserving this many tokens for the joins.
    Escaped(u16),
}

/// A record measure and its cut policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct RecordPlan<T> {
    /// Record formatting operation.
    pub render: Render<T>,
    /// Omit a JSON record with an empty role or content.
    pub skip_empty: bool,
    /// Record framing.
    pub separator: Separator<T>,
    /// Include boundaries immediately after whitespace.
    pub after_space: bool,
    /// Long-record search.
    pub fit: Fit,
}

impl<T: AsRef<str>> RecordPlan<T> {
    /// Check the preconditions of optimized searches before reading any messages.
    /// # Errors
    /// The operations do not have compatible framing or rendering.
    pub fn validate(&self) -> Result<(), &'static str> {
        if matches!(&self.render, Render::Strip(tag) if tag.as_ref().is_empty()) {
            return Err("strip requires a nonempty tag");
        }
        if matches!(&self.separator, Separator::Each(s) | Separator::Between(s) if s.as_ref().is_empty())
        {
            return Err("a counted separator must be nonempty");
        }
        if self.skip_empty && matches!(self.render, Render::Evidence) {
            return Err("evidence can contain calls with empty content");
        }
        match self.fit {
            Fit::Longest => Ok(()),
            Fit::Ranked
                if !self.skip_empty
                    && matches!(
                        (&self.render, &self.separator),
                        (Render::Evidence, Separator::Between(_))
                            | (Render::Json | Render::Strip(_), Separator::Fixed(_))
                    ) =>
            {
                Ok(())
            }
            Fit::Escaped(_)
                if self.skip_empty
                    && matches!(
                        (&self.render, &self.separator),
                        (Render::Json, Separator::Each(_))
                    ) =>
            {
                Ok(())
            }
            _ => Err("incompatible record rendering, separator and fit"),
        }
    }

    /// Own the strings when binding a plan to an alias.
    #[must_use]
    pub fn owned(&self) -> RecordPlan<String> {
        RecordPlan {
            render: match &self.render {
                Render::Json => Render::Json,
                Render::Strip(tag) => Render::Strip(tag.as_ref().to_owned()),
                Render::Evidence => Render::Evidence,
            },
            separator: match &self.separator {
                Separator::Fixed(n) => Separator::Fixed(*n),
                Separator::Each(text) => Separator::Each(text.as_ref().to_owned()),
                Separator::Between(text) => Separator::Between(text.as_ref().to_owned()),
            },
            skip_empty: self.skip_empty,
            after_space: self.after_space,
            fit: self.fit,
        }
    }
}
