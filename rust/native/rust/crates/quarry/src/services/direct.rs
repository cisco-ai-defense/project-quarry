// Copyright 2026 Cisco Systems, Inc. and its affiliates
// SPDX-License-Identifier: Apache-2.0

//! Direct model reads and their detached replies.

use std::sync::Arc;

use crate::foundation::fault::Refusal;
use crate::services::effect::Kept;
use crate::services::json::Json;

/// One inference backend's retry budgets. Forked children start with an empty budget.
#[doc(hidden)]
#[derive(Default)]
pub struct RetryBudgets(crate::foundation::process::PerProcess<quarry_retry::Retrier>);

impl RetryBudgets {
    pub(crate) fn endpoint(
        &self,
        key: Arc<str>,
        policy: quarry_retry::BudgetPolicy,
    ) -> quarry_retry::Endpoint {
        self.0
            .get(quarry_retry::Retrier::default)
            .endpoint(key, policy)
    }
}

/// Parameters for a direct read. The prepared policy selects the alias and operation.
#[derive(Clone, Default)]
pub struct DirectRequest {
    /// Ordered message indexes within the supplied conversation, when the caller selected a view.
    pub selection: Option<Vec<usize>>,
    /// Additional message indexes used as split context.
    pub context: Vec<usize>,
    /// An explicit score constitution.
    pub constitution: Option<String>,
    /// The span reader's validated threshold.
    pub threshold: Option<f64>,
    /// Split limit and overlap.
    pub split: Option<(i64, i64)>,
    /// Whether offered tools belong to this request.
    pub tools: bool,
    /// Whether the classifier reader needs the whole reply instead of a configured head.
    pub raw_classifier: bool,
    /// An explicit override for the completion reader's byte bound.
    pub completion_limit: Option<Option<u64>>,
}

/// The detached reply from a direct model binding.
pub enum DirectAnswer {
    /// An SDK record with bounded numeric fields.
    Value(serde_json::Value),
    /// A completion's wire content, including arbitrary-precision decoded JSON.
    Completion(Json),
    /// A typed refusal from the model.
    Refusal(Arc<Refusal>),
    /// The adapter's classifier payload without conversion through a numeric head.
    Classifier(Kept),
}
