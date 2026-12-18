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

//! What an alias's configuration says about its tokens, read once when the configuration
//! loads: who counts and encodes (S-E-38), its margins (S-E-39), how its windows are cut and
//! rendered (S-E-55 to S-E-60), and how a split measures a chunk as the alias sends it
//! (S-E-44). The engine cuts windows and splits with it; hosts only answer the calls it makes.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::remote::CountSource;
use super::split::{RequestForm, TextForm};
use super::{LocalTokenizer, Margins, TokenError};
use crate::config::ModelConfig;
use crate::extension;
use crate::extension::Cutter;
use crate::extension::builders::AliasBuilders;
use crate::foundation::process::PerProcess;
use crate::providers::request::Prepared;

/// Who makes an alias's counts and encodings.
#[derive(Clone, Debug)]
pub enum Counter {
    /// A declared local tokenizer: every count, encoding and cut in process.
    Local(Arc<LocalTokenizer>),
    /// The alias's call-shaped counts and encodings (S-E-38, S-E-50). A pinned
    /// host tokenizer computes the answers locally using the same request form.
    Calls,
    /// A tokenize endpoint: request counts only, each a call of the alias.
    Remote,
}

/// An alias's `windows` settings (S-E-55, S-E-57, S-E-60).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Windows {
    /// Whether the unit is tokens; otherwise code points.
    pub tokens: bool,
    /// `size`.
    pub size: usize,
    /// `overlap`.
    pub overlap: usize,
    /// The cutter.
    pub cutter: Cutter,
}

impl Windows {
    fn for_model(alias: &ModelConfig) -> Result<Option<Self>, TokenError> {
        alias
            .windows
            .as_ref()
            .map(|windows| -> Result<Windows, TokenError> {
                Ok(Windows {
                    tokens: windows.unit == "tokens",
                    size: count(windows.size, "size")?,
                    overlap: count(windows.overlap, "overlap")?,
                    cutter: windows
                        .plan
                        .or_else(|| Cutter::named(windows.cutter.as_deref()))
                        .ok_or_else(|| {
                            TokenError::configuration(format!(
                                "windows cutter {:?} is no preset",
                                windows.cutter
                            ))
                        })?,
                })
            })
            .transpose()
    }
}

/// How a split measures a chunk as the alias sends it (S-E-44).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sent {
    /// A text-sending score builder: the sum of the messages' blocks.
    Texts(TextForm),
    /// The messages as a request of this form.
    Request(RequestForm),
}

/// An alias's tokens, windows and split measure.
#[derive(Clone, Debug)]
pub struct AliasTokens {
    /// Who counts and encodes; `None` without a `tokens` section.
    pub counter: Option<Counter>,
    /// Where the counts come from, as the configuration declares it.
    pub source: Option<CountSource>,
    /// The configured width proof for the host's tokenizer.
    pub host_width: Option<usize>,
    /// Whether this alias checked the tokenizer asset against its revision.
    pub(crate) pinned_tokenizer: Option<Arc<LocalTokenizer>>,
    /// The tokenizer model name the host count callback receives.
    pub(crate) host_tokenizer: Option<Arc<str>>,
    /// The configured `tokens.model` override, when present, for `models_called`.
    pub(crate) tokenizer_model: Option<Arc<str>>,
    /// An explicitly configured host tokenizer revision, when present.
    pub(crate) host_tokenizer_revision: Option<Arc<str>>,
    host_byte_bound: Option<Arc<PerProcess<AtomicBool>>>,
    /// The margins a local request count adds.
    pub margins: Margins,
    /// The windows, when the alias declares them.
    pub windows: Option<Windows>,
    /// Whether the cut adds the starting message's role away from the head.
    pub(crate) role_prefix: bool,
    /// The full windowing identity (`crate::services::windowing::windowing`) used to reject incompatible
    /// token cuts before dispatch (S-E-56).
    pub windowing: Option<Arc<str>>,
    /// The builder its windows are rendered by: its classify input builder, else its spans
    /// one, else the JSON rendering (S-E-33, S-E-55).
    pub window_builder: String,
    /// What a split measures a chunk by.
    pub sent: Sent,
    /// Adapter split geometry does not prove the size of a separately rendered score prompt.
    pub(crate) split_measure: Option<Sent>,
    /// `classify.input.builder`, which a trimmed classification is measured by (S-E-52).
    pub classify_builder: Option<String>,
    /// `spans.input.builder`, which renders a spans read's input (S-E-9) and measures a
    /// trimmed one (S-E-52).
    pub spans_builder: Option<String>,
    /// `spans.output.category`: the category of the spans it reports, which a collection of
    /// them carries (S-G-19).
    pub spans_category: Option<Arc<str>>,
    pub(crate) spans_class_index: Option<usize>,
    /// The head a classification reads (`classify.output.class_index`).
    pub class_index: usize,
    /// Each operation that sets `<op>.input.max_input_tokens`, with it: the most tokens its input
    /// may hold as the call sends it, counted by the alias's tokenizer (S-E-24).
    pub input_limits: Vec<(&'static str, usize)>,
    /// How the alias's requests are built, which an input limit counts the call by.
    pub request: Arc<Prepared>,
}

fn count(value: i64, what: &str) -> Result<usize, TokenError> {
    usize::try_from(value)
        .map_err(|_| TokenError::configuration(format!("windows {what} {value} is negative")))
}

fn input_limits(alias: &ModelConfig) -> Vec<(&'static str, usize)> {
    [
        (
            "score",
            alias.score.as_ref().and_then(|s| s.max_input_tokens),
        ),
        (
            "classify",
            alias.classify.as_ref().and_then(|c| c.max_input_tokens),
        ),
        (
            "spans",
            alias.spans.as_ref().and_then(|s| s.max_input_tokens),
        ),
        (
            "complete",
            alias.complete.as_ref().and_then(|c| c.max_input_tokens),
        ),
    ]
    .into_iter()
    .filter_map(|(operation, most)| {
        most.and_then(|most| usize::try_from(most).ok())
            .map(|most| (operation, most))
    })
    .collect()
}

impl AliasTokens {
    pub(crate) fn score_source_tokenizer(&self) -> Option<Arc<LocalTokenizer>> {
        if self.request.counts_score_source_text() {
            self.pinned_tokenizer.clone()
        } else {
            None
        }
    }

    pub(crate) fn window_tokenizer_identity(&self, ids: bool) -> Option<[u8; 32]> {
        if let Some(pinned) = self.pinned_tokenizer.as_deref() {
            return Some(pinned.identity());
        }
        let model = self.host_tokenizer.as_deref()?;
        let revision = self.host_tokenizer_revision.as_deref()?;
        let kind = if ids {
            "window-host-tokenizer-ids-v1"
        } else {
            "window-host-tokenizer-v1"
        };
        Some(super::cache::key(
            kind,
            [0; 32],
            &[model.as_bytes(), revision.as_bytes()],
        ))
    }

    /// Whether this alias counts or encodes through a call (S-E-38).
    pub(crate) fn counts_by_call(&self) -> bool {
        self.pinned_tokenizer.is_none()
            && matches!(self.counter, Some(Counter::Calls | Counter::Remote))
    }

    /// The tokens of `alias`; a local tokenizer is loaded here, when the configuration loads
    /// (S-E-66).
    ///
    /// # Errors
    ///
    /// `configuration` for a tokenizer that cannot be loaded, a tokens section the count
    /// source refuses, or windows settings out of range.
    pub fn of(alias: &ModelConfig) -> Result<AliasTokens, TokenError> {
        let source = CountSource::of(alias)?;
        let counter = match &source {
            None => None,
            Some(CountSource::Local { .. }) => Self::local(alias)?.map(Counter::Local),
            Some(CountSource::Remote { .. }) => Some(Counter::Remote),
            Some(CountSource::Host | CountSource::Adapter(_)) => Some(Counter::Calls),
        };
        let windows = Windows::for_model(alias)?;
        let window_builder = alias
            .classify
            .as_ref()
            .and_then(|classify| classify.input_builder.clone())
            .or_else(|| alias.spans.as_ref().and_then(|s| s.input_builder.clone()))
            .unwrap_or_else(|| "json_render".to_owned());
        let tokenizer_model = alias
            .tokens
            .as_ref()
            .and_then(|tokens| tokens.model.as_deref())
            .map(Arc::from);
        let pinned_tokenizer = alias.tokens.as_ref().and_then(|tokens| {
            tokens
                .pinned_tokenizer
                .as_ref()
                .map(|tokenizer| Arc::clone(&tokenizer.0))
        });
        let host_tokenizer =
            (pinned_tokenizer.is_none() && matches!(&source, Some(CountSource::Host))).then(|| {
                tokenizer_model
                    .clone()
                    .unwrap_or_else(|| Arc::from(alias.model.as_str()))
            });
        // A registered text adapter uses summed request counts, but its identity is
        // supplied by its bound transport. Never opt it into model-only host cut keys.
        let source = match &source {
            Some(CountSource::Adapter(name))
                if extension::adapter(name).is_some_and(|adapter| {
                    adapter.bind.is_some() && adapter.counting == extension::Counting::Texts
                }) =>
            {
                Some(CountSource::Host)
            }
            _ => source,
        };
        let registered = alias
            .score
            .as_ref()
            .and_then(crate::config::ScoreConfig::registered_plan);
        let has_registered = registered.is_some();
        let sent = sent(alias, registered)?;
        let split_measure = match alias.score.as_ref().and_then(|score| score.split.clone()) {
            Some(plan) => Some(self::sent(alias, Some(plan))?),
            None => has_registered.then(|| sent.clone()),
        };
        Ok(AliasTokens {
            counter,
            source,
            host_width: None,
            pinned_tokenizer,
            host_tokenizer,
            tokenizer_model,
            host_tokenizer_revision: alias
                .tokens
                .as_ref()
                .and_then(|tokens| tokens.revision.as_deref())
                .map(Arc::from),
            host_byte_bound: None,
            margins: alias
                .tokens
                .as_ref()
                .map_or_else(Margins::default, Margins::of_alias),
            windows,
            role_prefix: alias
                .windows
                .as_ref()
                .is_some_and(|windows| windows.role_prefix),
            windowing: crate::services::windowing::windowing(alias).map(Arc::from),
            window_builder,
            sent,
            split_measure,
            classify_builder: alias
                .classify
                .as_ref()
                .and_then(|classify| classify.input_builder.clone()),
            spans_builder: alias.spans.as_ref().and_then(|s| s.input_builder.clone()),
            spans_category: alias.category.as_deref().map(Arc::from),
            spans_class_index: alias
                .spans
                .as_ref()
                .and_then(|spans| usize::try_from(spans.class_index?).ok()),
            class_index: alias
                .classify
                .as_ref()
                .and_then(|classify| usize::try_from(classify.class_index).ok())
                .unwrap_or(0),
            input_limits: input_limits(alias),
            request: Arc::new(Prepared::of(alias, &alias.model).map_err(|error| {
                TokenError::configuration(error.cause.unwrap_or_else(|| error.code.to_owned()))
            })?),
        })
    }

    pub(crate) fn with_byte_bound(mut self, claimed: bool) -> Self {
        self.host_byte_bound =
            (claimed && self.host_tokenizer.is_some()).then(|| Arc::new(PerProcess::new()));
        self
    }

    pub(crate) fn host_byte_bound(&self) -> bool {
        self.host_byte_bound.is_some()
    }

    /// The first binding in this process to observe this alias's rejected claim.
    pub(crate) fn first_rejected_byte_bound(&self) -> bool {
        self.host_byte_bound.as_ref().is_some_and(|warned| {
            !warned
                .get(AtomicBool::default)
                .swap(true, Ordering::Relaxed)
        })
    }

    /// Prepare a declared Hugging Face tokenizer and verify it serves its count form.
    ///
    /// # Errors
    ///
    /// Invalid Hugging Face settings or unreadable tokenizer files.
    pub fn local(alias: &ModelConfig) -> Result<Option<Arc<LocalTokenizer>>, TokenError> {
        let Some(tokens) = alias
            .tokens
            .as_ref()
            .filter(|tokens| tokens.adapter == "hf_tokenizer")
        else {
            return Ok(None);
        };
        if tokens.endpoint.is_some() {
            return Err(TokenError::configuration(
                "tokens adapter hf_tokenizer reads no endpoint",
            ));
        }
        if tokens
            .count_field
            .as_deref()
            .is_some_and(|field| field != "count")
        {
            return Err(TokenError::configuration(
                "tokens adapter hf_tokenizer answers a count as 'count': set output.count: count",
            ));
        }
        if let Some(tokenizer) = &tokens.pinned_tokenizer {
            return Ok(Some(Arc::clone(&tokenizer.0)));
        }
        let Some(CountSource::Local { model, revision }) = CountSource::of(alias)? else {
            unreachable!("hf_tokenizer resolves to a local count source");
        };
        LocalTokenizer::load(&model, revision.as_deref()).map(Some)
    }

    /// These tokens, the alias's requests built with the builders `host` registered for it
    /// (S-E-30).
    #[must_use]
    pub fn with_builders(self, host: AliasBuilders) -> AliasTokens {
        AliasTokens {
            request: Arc::new((*self.request).clone().with_builders(host)),
            ..self
        }
    }

    /// `<operation>.input.max_input_tokens`, when the alias sets it.
    #[must_use]
    pub fn input_limit(&self, operation: &str) -> Option<usize> {
        self.input_limits
            .iter()
            .find(|(limited, _)| *limited == operation)
            .map(|(_, most)| *most)
    }
}

/// What a split of `alias` measures (S-E-44): a score builder's rendering if it scores (the text
/// form the extension gives its builder), else a completion request if it completes, else the
/// messages as a request.
fn sent(
    alias: &ModelConfig,
    plan: Option<extension::RecordPlan<String>>,
) -> Result<Sent, TokenError> {
    let boundary = |seed: &str| {
        crate::template::pyrandom::boundary_of_decimal(seed).ok_or_else(|| {
            TokenError::configuration(format!("score boundary_seed {seed} is not an integer"))
        })
    };
    if let Some(score) = &alias.score {
        let builder = score.message_builder.as_str();
        if let Some(plan) = plan {
            let fence = if matches!(plan.render, extension::Render::Evidence) {
                boundary(&score.boundary_seed)?
            } else {
                String::new()
            };
            return Ok(Sent::Texts(TextForm::bind(plan, fence)?));
        }
        return Ok(match builder {
            "constitution_pair" => Sent::Texts(TextForm::evidence(boundary(&score.boundary_seed)?)),
            "constitution" => Sent::Request(RequestForm::Evidence(boundary(&score.boundary_seed)?)),
            _ => Sent::Request(RequestForm::Wire),
        });
    }
    Ok(Sent::Request(if alias.complete.is_some() {
        RequestForm::Completion
    } else {
        RequestForm::Wire
    }))
}
