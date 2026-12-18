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

//! Environment settings shared by configuration validation and the OTLP exporter.

use std::env;
use std::time::Duration;

use http::{HeaderName, HeaderValue};
use opentelemetry_sdk::trace::Sampler;

pub(super) fn validate_environment() -> Result<(), &'static str> {
    if let Some(disabled) = environment_value("OTEL_SDK_DISABLED")?
        && !disabled.eq_ignore_ascii_case("true")
        && !disabled.eq_ignore_ascii_case("false")
    {
        return Err("OTEL_SDK_DISABLED");
    }
    match environment_value("OTEL_TRACES_EXPORTER")?.as_deref() {
        Some("otlp") => {
            Settings::read()?;
            Ok(())
        }
        Some("" | "none") | None => Ok(()),
        _ => Err("OTEL_TRACES_EXPORTER"),
    }
}

fn environment_value(field: &'static str) -> Result<Option<String>, &'static str> {
    match env::var(field) {
        Ok(value) => Ok(Some(value)),
        Err(env::VarError::NotPresent) => Ok(None),
        Err(env::VarError::NotUnicode(_)) => Err(field),
    }
}

fn setting(
    specific: &'static str,
    general: &'static str,
) -> Result<Option<(&'static str, String)>, &'static str> {
    for field in [specific, general] {
        if let Some(value) = environment_value(field)?.filter(|value| !value.is_empty()) {
            return Ok(Some((field, value)));
        }
    }
    Ok(None)
}

fn endpoint() -> Result<reqwest::Url, &'static str> {
    let (field, endpoint) = setting(
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
    )?
    .unwrap_or_else(|| {
        (
            "OTEL_EXPORTER_OTLP_ENDPOINT",
            String::from("http://localhost:4318"),
        )
    });
    let mut url = reqwest::Url::parse(&endpoint).map_err(|_| field)?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
    {
        return Err(field);
    }
    if field != "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT" {
        url.set_path(&format!("{}/v1/traces", url.path().trim_end_matches('/')));
    }
    Ok(url)
}

fn sampler() -> Result<Sampler, &'static str> {
    let name =
        environment_value("OTEL_TRACES_SAMPLER")?.unwrap_or_else(|| "parentbased_always_on".into());
    let ratio = || {
        environment_value("OTEL_TRACES_SAMPLER_ARG")?
            .and_then(|arg| arg.parse::<f64>().ok())
            .filter(|ratio| (0.0..=1.0).contains(ratio))
            .map(Sampler::TraceIdRatioBased)
            .ok_or("OTEL_TRACES_SAMPLER_ARG")
    };
    let parent = |sampler| Sampler::ParentBased(Box::new(sampler));
    match name.as_str() {
        "always_on" => Ok(Sampler::AlwaysOn),
        "always_off" => Ok(Sampler::AlwaysOff),
        "traceidratio" => ratio(),
        "parentbased_always_on" => Ok(parent(Sampler::AlwaysOn)),
        "parentbased_always_off" => Ok(parent(Sampler::AlwaysOff)),
        "parentbased_traceidratio" => ratio().map(parent),
        _ => Err("OTEL_TRACES_SAMPLER"),
    }
}

fn validate_headers() -> Result<(), &'static str> {
    for field in [
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
        "OTEL_EXPORTER_OTLP_HEADERS",
    ] {
        let Some(headers) = environment_value(field)? else {
            continue;
        };
        for header in headers.split_terminator(',') {
            let (name, value) = header.split_once('=').ok_or(field)?;
            let value = percent_encoding::percent_decode_str(value.trim())
                .decode_utf8()
                .map_err(|_| field)?;
            HeaderName::from_bytes(name.trim().as_bytes()).map_err(|_| field)?;
            if value.is_empty() || HeaderValue::from_str(&value).is_err() {
                return Err(field);
            }
        }
        break;
    }
    Ok(())
}

pub(super) struct Settings {
    pub(super) timeout: Duration,
    pub(super) sampler: Sampler,
    pub(super) endpoint: reqwest::Url,
    pub(super) service_name: String,
}

impl Settings {
    pub(super) fn read() -> Result<Self, &'static str> {
        if let Some((field, value)) = setting(
            "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
            "OTEL_EXPORTER_OTLP_PROTOCOL",
        )? && value != "http/protobuf"
        {
            return Err(field);
        }
        for field in [
            "OTEL_EXPORTER_OTLP_TRACES_COMPRESSION",
            "OTEL_EXPORTER_OTLP_COMPRESSION",
        ] {
            if environment_value(field)?.is_some() {
                return Err(field);
            }
        }
        validate_headers()?;
        let timeout = setting(
            "OTEL_EXPORTER_OTLP_TRACES_TIMEOUT",
            "OTEL_EXPORTER_OTLP_TIMEOUT",
        )?
        .map_or(Ok(Duration::from_secs(10)), |(field, value)| {
            value
                .parse::<u64>()
                .ok()
                .filter(|&ms| ms > 0)
                .map(Duration::from_millis)
                .ok_or(field)
        })?;
        Ok(Self {
            timeout,
            sampler: sampler()?,
            endpoint: endpoint()?,
            service_name: environment_value("OTEL_SERVICE_NAME")?
                .filter(|name| !name.is_empty())
                .map_or_else(
                    || "quarry".to_owned(),
                    |name| name.chars().take(64).collect(),
                ),
        })
    }
}
