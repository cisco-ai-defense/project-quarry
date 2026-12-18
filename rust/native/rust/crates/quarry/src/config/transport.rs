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

//! Provider HTTP timing defaults and deployment overrides.

use crate::foundation::process::PerProcess;
use std::time::{Duration, Instant};

use super::{ConfigurationError, Node, Result, Value, mapping, shipped};

/// The timeouts used to construct a provider's HTTP client.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TransportConfig {
    /// How long HTTP pool connections may stay idle.
    pub http_pool_idle: Duration,
    /// The maximum idle time between Bedrock response bytes.
    pub bedrock_stream_idle: Duration,
    /// Maximum time for a metadata request during authentication.
    pub auth_metadata: Duration,
    /// Maximum time for a token exchange during authentication.
    pub auth_token: Duration,
}

const FIELDS: &[&str] = &[
    "http_pool_idle_seconds",
    "bedrock_stream_idle_seconds",
    "auth_metadata_timeout_seconds",
    "auth_token_timeout_seconds",
];

impl Default for TransportConfig {
    fn default() -> Self {
        static SETTINGS: PerProcess<TransportConfig> = PerProcess::new();
        *SETTINGS.get(|| TransportConfig::resolve(None).expect("valid shipped transport settings"))
    }
}

pub(super) fn positive_duration(value: &Node) -> Option<Duration> {
    match &value.value {
        Value::Int(value) => value.parse::<f64>().ok(),
        Value::Float(value) => Some(*value),
        _ => None,
    }
    .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
    .filter(|duration| !duration.is_zero() && Instant::now().checked_add(*duration).is_some())
}

impl TransportConfig {
    pub(super) fn resolve(node: Option<&Node>) -> Result<Self> {
        if let Some(node) = node {
            mapping(node, "transport", "transport", FIELDS)?;
        }
        let duration = |key| {
            let value = node
                .and_then(|node| node.get(key))
                .or_else(|| shipped("transport").get(key))
                .expect("shipped transport field");
            positive_duration(value).ok_or_else(|| {
                let field = format!("transport.{key}");
                ConfigurationError::at(
                    &field,
                    format!("{field} must be a positive representable duration"),
                )
                .with_reason(super::Reason::InvalidDuration)
            })
        };
        Ok(Self {
            http_pool_idle: duration(FIELDS[0])?,
            bedrock_stream_idle: duration(FIELDS[1])?,
            auth_metadata: duration(FIELDS[2])?,
            auth_token: duration(FIELDS[3])?,
        })
    }

    pub(super) fn to_json(self) -> serde_json::Value {
        let durations = [
            self.http_pool_idle,
            self.bedrock_stream_idle,
            self.auth_metadata,
            self.auth_token,
        ];
        serde_json::Value::Object(
            FIELDS
                .iter()
                .zip(durations)
                .map(|(&name, value)| (name.to_owned(), serde_json::json!(value.as_secs_f64())))
                .collect(),
        )
    }
}
