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

//! The contract for the cross-process result store.

use crate::foundation::failure_type::FailureType;
use std::fmt;
use std::future::Future;
use std::io::Write;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::foundation::fault::ApplicationError;

use super::call::{CallKey, KEY_PREFIX};

pub(crate) const REPLY_VERSION: u8 = 3;

/// A failure at the shared cache boundary. The backend determines whether it is a
/// recoverable cache fault or a failure that an application tier exposes to the reader.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TierError {
    /// The transport could not connect or send the request.
    Transport,
    /// The operation exceeded its configured bound.
    Timeout,
    /// The store returned an invalid item or frame.
    InvalidFrame,
    /// An item or the write queue exceeded its size budget.
    Capacity,
    /// The queue closed before the operation completed.
    Closed,
    /// A registered application tier raised an exception.
    Application(ApplicationError),
    /// The reading binding reached its deadline or was cancelled.
    Stopped(crate::foundation::fault::Fault),
}

impl fmt::Display for TierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::Transport => "transport failed",
            Self::Timeout => "timed out",
            Self::InvalidFrame => "invalid item or frame",
            Self::Capacity => "capacity exceeded",
            Self::Closed => "queue closed",
            Self::Application(error) => error.message(),
            Self::Stopped(fault) => &fault.message,
        };
        f.write_str(message)
    }
}

impl std::error::Error for TierError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Application(error) => Some(error.exception()),
            _ => None,
        }
    }
}

impl TierError {
    pub(crate) fn timed_out(&self) -> bool {
        matches!(self, Self::Timeout) || matches!(self, Self::Application(error) if error.timed_out)
    }

    pub(crate) fn into_fault(self) -> crate::foundation::fault::Fault {
        match self {
            Self::Application(error) => error.fault(),
            Self::Stopped(fault) => fault,
            error => {
                crate::foundation::fault::Fault::error(FailureType::Internal, error.to_string())
            }
        }
    }
}

/// An asynchronous operation owned by a tier.
pub type TierFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// A compressed store value with its external expiry, if the store reports one.
pub struct Frame {
    /// Compressed bytes in the store.
    pub bytes: Vec<u8>,
    /// Whole epoch seconds after which the value is no longer current.
    pub expires: Option<u64>,
}

impl Frame {
    /// Whether this frame has reached the store's expiry time.
    #[must_use]
    pub fn is_current(&self) -> bool {
        self.expires.is_none_or(|expires| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .is_ok_and(|elapsed| elapsed.as_secs() < expires)
        })
    }
}

/// The result of one point lookup in a shared store.
pub type ReadResult = Result<Option<Frame>, TierError>;

/// A process-local handle to a store shared by distinct Quarry processes.
pub trait SharedTier: Send + Sync {
    /// Whether store calls run application callbacks with caller-owned failures.
    fn application_callbacks(&self) -> bool {
        false
    }

    /// The estimated wall time of a point lookup, when the backend can supply it.
    fn estimated_read_latency(&self) -> Option<Duration> {
        None
    }

    /// Reads the frame for this content key. A missing or expired entry returns `None`.
    fn get(&self, key: CallKey) -> TierFuture<'_, ReadResult>;

    /// Reads several independent keys in request order.
    fn get_many(&self, keys: Vec<CallKey>) -> TierFuture<'_, Vec<ReadResult>> {
        Box::pin(async move {
            let mut found = Vec::with_capacity(keys.len());
            for key in keys {
                found.push(self.get(key).await);
            }
            found
        })
    }

    /// Establishes the connection before the first read when a host starts a configured cache.
    fn start(&self) -> TierFuture<'_, Result<(), TierError>> {
        Box::pin(async { Ok(()) })
    }

    /// Queues a frame for writing.
    ///
    /// # Errors
    ///
    /// The frame exceeds the store's capacity or the write queue is unavailable.
    fn put(&self, key: CallKey, frame: Vec<u8>) -> Result<(), TierError>;

    /// Waits for pending writes within the tier's flush deadline.
    fn flush(&self) -> TierFuture<'_, Result<(), TierError>>;
}

/// An owned store handle shared by the readers of one process generation.
pub type Tier = Arc<dyn SharedTier>;
pub(crate) use crate::services::shared_reads::{FrameRead, current_watch, read_frame, read_frames};

pub(crate) mod reply;

/// A detached JSON adapter payload held alongside a reply read from the shared cache.
pub(crate) struct SharedKept(pub String);

#[cfg(feature = "aws")]
pub(crate) mod dynamodb;

const MAX_DECODED_BYTES: usize = 32 << 20;

pub(crate) fn encode(value: &impl serde::Serialize) -> Result<Vec<u8>, TierError> {
    let mut frame = Vec::new();
    let mut encoder = brotli::CompressorWriter::new(&mut frame, 8192, 5, 22);
    serde_json::to_writer(&mut encoder, value).map_err(|_| TierError::InvalidFrame)?;
    encoder.flush().map_err(|_| TierError::InvalidFrame)?;
    drop(encoder);
    Ok(frame)
}

fn decompress(frame: &[u8]) -> Result<Vec<u8>, TierError> {
    use brotli::{BrotliDecompressStream, BrotliResult, BrotliState, HeapAlloc};
    let mut state = BrotliState::new_strict(
        HeapAlloc::default(),
        HeapAlloc::default(),
        HeapAlloc::default(),
    );
    let mut available = frame.len();
    let mut consumed = 0;
    let mut total = 0;
    let mut buffer = [0; 8192];
    let mut decoded = Vec::new();
    loop {
        let mut capacity = buffer.len();
        let mut written = 0;
        let result = BrotliDecompressStream(
            &mut available,
            &mut consumed,
            frame,
            &mut capacity,
            &mut written,
            &mut buffer,
            &mut total,
            &mut state,
        );
        if decoded.len() + written > MAX_DECODED_BYTES {
            return Err(TierError::Capacity);
        }
        decoded.extend_from_slice(&buffer[..written]);
        match result {
            BrotliResult::NeedsMoreOutput => {}
            BrotliResult::ResultSuccess if consumed == frame.len() => break,
            _ => return Err(TierError::InvalidFrame),
        }
    }
    Ok(decoded)
}

/// The cold estimate for an unmeasured store. KI-129 exercises 5 ms and 75 ms point reads.
pub(crate) const COLD_READ_LATENCY: Duration = Duration::from_millis(5);

/// Add point-read latency observations to a tier once per cache process generation.
pub(crate) fn measured(tier: Tier) -> Tier {
    Arc::new(MeasuredTier {
        tier,
        estimate_ns: AtomicU64::new(0),
    })
}

struct MeasuredTier {
    tier: Tier,
    /// Zero until the first completed read. Thereafter, an exponentially weighted mean.
    estimate_ns: AtomicU64,
}

impl SharedTier for MeasuredTier {
    fn application_callbacks(&self) -> bool {
        self.tier.application_callbacks()
    }

    fn estimated_read_latency(&self) -> Option<Duration> {
        self.tier.estimated_read_latency().or_else(|| {
            let estimate = self.estimate_ns.load(Ordering::Relaxed);
            (estimate != 0).then_some(Duration::from_nanos(estimate))
        })
    }

    fn get(&self, key: CallKey) -> TierFuture<'_, ReadResult> {
        if self.tier.estimated_read_latency().is_some() {
            return self.tier.get(key);
        }
        Box::pin(async move {
            let started = Instant::now();
            let result = self.tier.get(key).await;
            if result.is_ok() {
                let sample = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                let _ =
                    self.estimate_ns
                        .try_update(Ordering::Relaxed, Ordering::Relaxed, |previous| {
                            Some(if previous == 0 {
                                sample.max(1)
                            } else {
                                previous
                                    .saturating_sub(previous / 4)
                                    .saturating_add(sample / 4)
                            })
                        });
            }
            result
        })
    }

    fn get_many(&self, keys: Vec<CallKey>) -> TierFuture<'_, Vec<ReadResult>> {
        self.tier.get_many(keys)
    }

    fn start(&self) -> TierFuture<'_, Result<(), TierError>> {
        self.tier.start()
    }

    fn put(&self, key: CallKey, frame: Vec<u8>) -> Result<(), TierError> {
        self.tier.put(key, frame)
    }

    fn flush(&self) -> TierFuture<'_, Result<(), TierError>> {
        self.tier.flush()
    }
}

static FAILURES: AtomicU64 = AtomicU64::new(0);
static LAST_REPORT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn report(operation: &str, error: &TierError) {
    FAILURES.fetch_add(1, Ordering::Relaxed);
    let Ok(elapsed) = SystemTime::now().duration_since(UNIX_EPOCH) else {
        return;
    };
    let now = elapsed.as_secs();
    let previous = LAST_REPORT.load(Ordering::Relaxed);
    if now.saturating_sub(previous) >= 60
        && LAST_REPORT
            .compare_exchange(previous, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        let _ = writeln!(
            std::io::stderr().lock(),
            "Shared result cache {operation} {error}"
        );
    }
}

/// Reports a failed flush without changing a host's scan results (S-H-16).
pub fn report_flush(error: &TierError) {
    report("flush", error);
}

pub(crate) fn get_frame(read: ReadResult) -> ReadResult {
    match read {
        Ok(frame) => Ok(frame.filter(Frame::is_current)),
        Err(error @ TierError::Application(_)) => Err(error),
        Err(error) => {
            report("read", &error);
            Ok(None)
        }
    }
}

pub(crate) fn decompressed_bytes(frame: &Frame) -> Option<Vec<u8>> {
    if !frame.is_current() {
        return None;
    }
    match decompress(&frame.bytes) {
        Ok(value) => Some(value),
        Err(error) => {
            report("read", &error);
            None
        }
    }
}

pub(crate) fn decompressed<T: serde::de::DeserializeOwned>(frame: &Frame) -> Option<T> {
    serde_json::from_slice(&decompressed_bytes(frame)?)
        .inspect_err(|_| report("read", &TierError::InvalidFrame))
        .ok()
}

pub(crate) fn put(
    tier: &Tier,
    key: CallKey,
    value: &impl serde::Serialize,
) -> Result<bool, TierError> {
    finish_write(encode(value).and_then(|frame| tier.put(key, frame)))
}

pub(crate) fn finish_write(result: Result<(), TierError>) -> Result<bool, TierError> {
    match result {
        Ok(()) => Ok(true),
        Err(error @ TierError::Application(_)) => Err(error),
        Err(error) => {
            report("write", &error);
            Ok(false)
        }
    }
}

pub(crate) fn key(domain: &[u8], parts: &[&[u8]]) -> CallKey {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(domain);
    for part in parts {
        hash.update((part.len() as u64).to_be_bytes());
        hash.update(part);
    }
    let mut key = [0u8; 37];
    key[..5].copy_from_slice(KEY_PREFIX);
    key[5..].copy_from_slice(&hash.finalize());
    CallKey(key)
}
