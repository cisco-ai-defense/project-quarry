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

//! A bounded span handoff and OTLP exporter on the effects runtime.

use std::env;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use opentelemetry::KeyValue;
use opentelemetry::trace::{SpanId, TraceId, TracerProvider as _};
use opentelemetry_http::{Bytes, HttpClient, HttpError, Request, Response};
use opentelemetry_otlp::{Protocol, WithExportConfig as _, WithHttpConfig as _};
use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceResponse;
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::trace::{IdGenerator, SdkTracer, SdkTracerProvider, SpanData, SpanExporter};
use prost::Message as _;
use tokio::sync::mpsc;

use crate::foundation::process::PerProcess;
use crate::services::root::root;
use crate::services::telemetry::Capture;

use super::settings::Settings;

const QUEUE: usize = 256;
const BATCH: usize = 64;

type Trace = Vec<SpanData>;

pub(super) struct Pipeline {
    pub(super) tracer: SdkTracer,
    sender: mpsc::Sender<Trace>,
    delivery: Arc<Delivery>,
}

impl Pipeline {
    pub(super) fn submit(&self, trace: Trace) {
        let count = trace.len() as u64;
        if count != 0
            && (trace.iter().any(|span| !span.span_context.is_valid())
                || self.sender.try_send(trace).is_err())
        {
            self.delivery.dropped.fetch_add(count, Ordering::Relaxed);
        }
    }
}

#[derive(Debug, Default)]
struct Delivery {
    dropped: AtomicU64,
    rejected: AtomicU64,
}

type Activation = OnceLock<Option<Pipeline>>;
static ACTIVE: PerProcess<Option<Activation>> = PerProcess::new();

pub(super) fn active() -> Option<&'static Activation> {
    ACTIVE
        .get(|| {
            (env::var("OTEL_TRACES_EXPORTER").as_deref() == Ok("otlp")
                && !env::var("OTEL_SDK_DISABLED")
                    .is_ok_and(|value| value.eq_ignore_ascii_case("true")))
            .then(OnceLock::new)
        })
        .as_ref()
}

pub(super) fn pipeline(active: &'static Activation) -> Option<&'static Pipeline> {
    active
        .get_or_init(|| match configure() {
            Ok(pipeline) => Some(pipeline),
            Err(setting) => {
                eprintln!("Quarry tracing could not start ({setting})");
                None
            }
        })
        .as_ref()
}

fn configure() -> Result<Pipeline, &'static str> {
    let Settings {
        timeout,
        sampler,
        endpoint,
        service_name,
    } = Settings::read()?;
    let client = crate::providers::http::client().map_err(|_| "HTTP client")?;
    let delivery = Arc::new(Delivery::default());
    let mut exporter = opentelemetry_otlp::SpanExporter::builder()
        .with_http()
        .with_protocol(Protocol::HttpBinary)
        .with_endpoint(endpoint.as_str())
        .with_timeout(timeout)
        .with_http_client(SharedClient(client.clone(), Arc::clone(&delivery)))
        .build()
        .map_err(|_| "OTLP exporter settings")?;
    let resource = Resource::builder_empty()
        .with_attributes([
            KeyValue::new("service.name", service_name),
            KeyValue::new("telemetry.sdk.language", "rust"),
            KeyValue::new("telemetry.sdk.name", "opentelemetry"),
        ])
        .build();
    exporter.set_resource(&resource);
    let (sender, receiver) = mpsc::channel(QUEUE / (crate::services::telemetry::CHILDREN + 1));
    root().runtime().map_err(|_| "effects runtime")?.spawn(send(
        exporter,
        receiver,
        timeout,
        Arc::clone(&delivery),
    ));
    let tracer = SdkTracerProvider::builder()
        .with_sampler(sampler)
        .with_id_generator(OsIds::default())
        .with_resource(resource)
        .with_span_processor(Capture)
        .build()
        .tracer("quarry");
    Ok(Pipeline {
        tracer,
        sender,
        delivery,
    })
}

// OTel's default thread-local generator would continue the parent's sequence in a fork.
#[derive(Debug, Default)]
struct OsIds(AtomicBool);

impl IdGenerator for OsIds {
    fn new_trace_id(&self) -> TraceId {
        TraceId::from_bytes(self.random_id())
    }

    fn new_span_id(&self) -> SpanId {
        SpanId::from_bytes(self.random_id())
    }
}

impl OsIds {
    fn random_id<const N: usize>(&self) -> [u8; N] {
        let mut id = [0; N];
        loop {
            if getrandom::fill(&mut id).is_err() {
                if !self.0.swap(true, Ordering::Relaxed) {
                    eprintln!("Quarry tracing could not generate a trace identifier");
                }
                // The SDK API has no error return. The processor discards invalid IDs.
                return [0; N];
            }
            if id.iter().any(|&byte| byte != 0) {
                return id;
            }
        }
    }
}

async fn send(
    exporter: opentelemetry_otlp::SpanExporter,
    mut receiver: mpsc::Receiver<Trace>,
    timeout: Duration,
    delivery: Arc<Delivery>,
) {
    let mut batch = Vec::with_capacity(BATCH);
    let mut next = receiver.recv().await;
    let mut warned = (false, false);
    while let Some(first) = next.take() {
        batch.extend(first);
        let until = tokio::time::Instant::now() + Duration::from_millis(250);
        while batch.len() < BATCH {
            let Ok(Some(trace)) = tokio::time::timeout_at(until, receiver.recv()).await else {
                break;
            };
            if batch.len() + trace.len() > BATCH {
                next = Some(trace);
                break;
            }
            batch.extend(trace);
        }
        let spans = std::mem::replace(&mut batch, Vec::with_capacity(BATCH));
        let count = spans.len() as u64;
        if !matches!(
            tokio::time::timeout(timeout, exporter.export(spans)).await,
            Ok(Ok(()))
        ) {
            delivery.dropped.fetch_add(count, Ordering::Relaxed);
        }
        let dropped = delivery.dropped.load(Ordering::Relaxed);
        let rejected = delivery.rejected.load(Ordering::Relaxed);
        if (dropped != 0 && !warned.0) || (rejected != 0 && !warned.1) {
            eprintln!(
                "Quarry tracing could not deliver all spans (dropped: {dropped}, rejected: {rejected})"
            );
            warned = (dropped != 0, rejected != 0);
        }
        if next.is_none() {
            next = receiver.recv().await;
        }
    }
}

#[derive(Debug)]
struct SharedClient(reqwest::Client, Arc<Delivery>);

#[async_trait::async_trait]
impl HttpClient for SharedClient {
    async fn send_bytes(&self, request: Request<Bytes>) -> Result<Response<Bytes>, HttpError> {
        let (parts, body) = request.into_parts();
        let mut response = self
            .0
            .request(parts.method, parts.uri.to_string())
            .headers(parts.headers)
            .body(body)
            .send()
            .await?;
        let mut reply = Response::builder().status(response.status());
        if let Some(headers) = reply.headers_mut() {
            headers.clone_from(response.headers());
        }
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await? {
            if chunk.len() > (64 * 1024usize).saturating_sub(body.len()) {
                return Err("OTLP response too large".into());
            }
            body.extend_from_slice(&chunk);
        }
        if response.status().is_success()
            && let Some(partial) =
                ExportTraceServiceResponse::decode(body.as_slice())?.partial_success
            && let Ok(rejected) = u64::try_from(partial.rejected_spans)
        {
            self.1.rejected.fetch_add(rejected, Ordering::Relaxed);
        }
        Ok(reply.body(Bytes::from(body))?)
    }
}
