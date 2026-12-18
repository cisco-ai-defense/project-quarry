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

//! Identity of a model's tokenizer window configuration.

use crate::config::ModelConfig;

/// The identity of a model's windows includes the
/// model that reads them (adapter, model, endpoint, revision), its tokenizer, the input
/// builder its windows are rendered by (its classify builder, else its spans one) and its
/// `windows` settings. `None` for a model without windows.
#[must_use]
pub fn windowing(model: &ModelConfig) -> Option<String> {
    let windows = model.windows.as_ref()?;
    let tokenizer = model.tokens.as_ref().map(|tokens| {
        (
            tokens.adapter.as_str(),
            tokens.model.as_deref().unwrap_or(&model.model),
            tokens.endpoint.as_deref(),
            tokens.revision.as_deref(),
            tokens.sha256.as_deref().map(str::to_ascii_lowercase),
        )
    });
    let builder = match (&model.classify, &model.spans) {
        (Some(classify), _) => classify.input_builder.as_deref(),
        (None, Some(spans)) => spans.input_builder.as_deref(),
        (None, None) => None,
    };
    Some(format!(
        "{tokenizer:?}|{}|{}|{:?}|{:?}|{:?}|{:?}|{windows:?}|{builder:?}",
        model.adapter, model.model, model.endpoint, model.revision, model.region, model.aws_profile,
    ))
}
