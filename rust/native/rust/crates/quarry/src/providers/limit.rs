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

//! Rate limits (S-E-29): one rolling window and one concurrency semaphore per upstream model
//! string, shared by the aliases and scans using the same limiter. Each
//! attempt takes one ticket and holds one slot while it runs; an attempt whose ticket frees
//! only after its call's deadline fails at once instead of waiting.
//!
//! A ticket is recorded only when the same attempt can take a concurrency slot. A waiting
//! attempt never reserves a ticket or holds a slot while waiting for the window to roll.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use indexmap::IndexMap;
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};

use crate::config::RateLimit;
use crate::foundation::numbers::Int;
use crate::foundation::process::PerProcess;

/// The settings `llm_rate_limits` gives upstream model `model` (S-E-29): its exact entry, or
/// the entry of its provider prefix, or `default`.
#[must_use]
pub fn settings_of(limits: &IndexMap<String, RateLimit>, model: &str) -> RateLimit {
    let prefix = model
        .split_once('/')
        .map(|(prefix, _)| prefix.to_lowercase());
    limits
        .get(model)
        .or_else(|| prefix.and_then(|prefix| limits.get(&prefix)))
        .or_else(|| limits.get("default"))
        .cloned()
        .unwrap_or(RateLimit {
            requests_per_interval: None,
            interval_seconds: 60.0,
            max_concurrent: None,
        })
}

/// One upstream model's rolling window and semaphore.
#[derive(Debug)]
pub struct Limit {
    bucket: Option<Bucket>,
    slots: Option<Arc<Semaphore>>,
}

/// A bounded rolling window of actual admissions.
#[derive(Debug)]
struct Bucket {
    capacity: usize,
    interval: Duration,
    admitted: Mutex<VecDeque<Instant>>,
    returned: Notify,
}

fn now() -> Instant {
    tokio::time::Instant::now().into_std()
}

impl Bucket {
    /// Returns the wait until a ticket is available. Only a caller with a slot records it.
    fn ticket(
        &self,
        deadline: Option<Instant>,
        has_slot: bool,
    ) -> Result<(Duration, Instant), Refused> {
        let mut admitted = self.admitted.lock().unwrap_or_else(PoisonError::into_inner);
        let at = now();
        let expired = |&sent: &Instant| at.saturating_duration_since(sent) >= self.interval;
        if admitted.front().is_some_and(expired) {
            let count = admitted.partition_point(expired);
            drop(admitted.drain(..count));
        }
        let wait = if admitted.len() == self.capacity {
            self.interval
                .saturating_sub(at.saturating_duration_since(admitted[0]))
        } else {
            Duration::ZERO
        };
        if deadline.is_some_and(|deadline| deadline.saturating_duration_since(at) <= wait) {
            return Err(Refused::PastDeadline);
        }
        if wait.is_zero() && has_slot {
            admitted.push_back(at);
        }
        Ok((wait, at))
    }
}

/// An attempt's admission: its slot, held until the attempt ends.
#[derive(Debug)]
pub struct Admitted {
    _slot: Option<OwnedSemaphorePermit>,
    pub(super) ticket: Option<Instant>,
}

/// Why an attempt was not admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// Its ticket frees only after the call's deadline.
    PastDeadline,
}

impl Limit {
    fn new(Key(requests, interval_bits, concurrent): Key) -> Limit {
        let bucket = requests.map(|requests| Bucket {
            capacity: usize::try_from(requests.max(1)).unwrap_or(usize::MAX),
            interval: Duration::try_from_secs_f64(f64::from_bits(interval_bits).max(0.0))
                .unwrap_or(Duration::MAX),
            admitted: Mutex::default(),
            returned: Notify::new(),
        });
        // A semaphore holds at most `MAX_PERMITS` slots, far more than any number of calls in
        // flight, so a larger `max_concurrent` is that many: no limit in effect.
        let slots = concurrent.map(|slots| {
            Arc::new(Semaphore::new(
                usize::try_from(slots.max(1)).map_or(Semaphore::MAX_PERMITS, |slots| {
                    slots.min(Semaphore::MAX_PERMITS)
                }),
            ))
        });
        Limit { bucket, slots }
    }

    /// Takes a ticket and a slot together, waiting until both are available before `deadline`.
    ///
    /// # Errors
    ///
    /// [`Refused::PastDeadline`] when the ticket or slot is not available before `deadline`.
    pub async fn admit(&self, deadline: Option<Instant>) -> Result<Admitted, Refused> {
        loop {
            if deadline.is_some_and(|deadline| now() >= deadline) {
                return Err(Refused::PastDeadline);
            }
            let slot = self.slot(deadline).await?;
            let Some(bucket) = &self.bucket else {
                if deadline.is_some_and(|deadline| now() >= deadline) {
                    return Err(Refused::PastDeadline);
                }
                return Ok(Admitted {
                    _slot: slot,
                    ticket: None,
                });
            };
            let returned = bucket.returned.notified();
            let (wait, ticket) = bucket.ticket(deadline, true)?;
            if wait.is_zero() {
                return Ok(Admitted {
                    _slot: slot,
                    ticket: Some(ticket),
                });
            }
            drop(slot);
            tokio::select! {
                () = tokio::time::sleep(wait) => {}
                () = returned => {}
            }
        }
    }

    // Retry budget admission occurs after this reservation. A request denied there did
    // not use its ticket. Equal timestamps have the same rolling-window boundary.
    pub(super) fn return_ticket(&self, ticket: Instant) {
        if let Some(bucket) = &self.bucket {
            let mut admitted = bucket
                .admitted
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Ok(index) = admitted.binary_search(&ticket) {
                admitted.remove(index);
                drop(admitted);
                bucket.returned.notify_waiters();
            }
        }
    }

    /// Checks the rolling window without reserving throughput or concurrency.
    #[must_use]
    pub fn cannot_admit_by(&self, deadline: Instant) -> bool {
        self.bucket
            .as_ref()
            .is_some_and(|bucket| bucket.ticket(Some(deadline), false).is_err())
    }

    async fn slot(
        &self,
        deadline: Option<Instant>,
    ) -> Result<Option<OwnedSemaphorePermit>, Refused> {
        let Some(slots) = &self.slots else {
            return Ok(None);
        };
        if let Ok(slot) = Arc::clone(slots).try_acquire_owned() {
            return Ok(Some(slot));
        }
        let acquire = Arc::clone(slots).acquire_owned();
        if let Some(deadline) = deadline {
            // A full rate window can already rule out admission even if a slot opens sooner.
            if let Some(bucket) = &self.bucket {
                bucket.ticket(Some(deadline), false)?;
            }
            Ok(
                tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), acquire)
                    .await
                    .map_err(|_| Refused::PastDeadline)?
                    .ok(),
            )
        } else {
            Ok(acquire.await.ok())
        }
    }
}

type Limits = Mutex<HashMap<(String, Key), Arc<Limit>>>;

/// The settings as a map key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key(Option<u64>, u64, Option<u64>);

impl From<&RateLimit> for Key {
    fn from(settings: &RateLimit) -> Self {
        let bounded = |count: &Int| {
            (!count.is_negative() && !matches!(count, Int::Small(0)))
                .then(|| count.to_u64().unwrap_or(u64::MAX))
        };
        Key(
            settings.requests_per_interval.as_ref().and_then(bounded),
            settings.interval_seconds.to_bits(),
            settings.max_concurrent.as_ref().and_then(bounded),
        )
    }
}

/// The model buckets shared by one inference backend, rebuilt after a fork.
pub struct Limiter(Option<PerProcess<Limits>>);

static DEFAULT: PerProcess<Limits> = PerProcess::new();

impl Limiter {
    /// An empty limiter with no tickets or slots in use.
    #[must_use]
    pub const fn new() -> Self {
        Self(Some(PerProcess::new()))
    }

    /// Shares the default buckets used by standalone transports.
    #[must_use]
    pub const fn process_wide() -> Self {
        Self(None)
    }

    /// This limiter's bucket for `model` under `settings` in the current process.
    #[must_use]
    pub fn for_model(&self, model: &str, settings: &RateLimit) -> Arc<Limit> {
        let key = Key::from(settings);
        let limits = self
            .0
            .as_ref()
            .unwrap_or(&DEFAULT)
            .get(|| Mutex::new(HashMap::new()));
        let mut limits = limits.lock().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(
            limits
                .entry((model.to_owned(), key))
                .or_insert_with(|| Arc::new(Limit::new(key))),
        )
    }
}

impl Default for Limiter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use std::future::{Future as _, poll_fn};
    use std::task::Poll;

    use super::*;

    fn clock() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .start_paused(true)
            .build()
            .unwrap()
    }

    #[test]
    fn settings_follow_the_exact_then_prefix_then_default_order() {
        let mut limits = IndexMap::new();
        let of = |requests| RateLimit {
            requests_per_interval: Some(Int::Small(requests)),
            interval_seconds: 60.0,
            max_concurrent: Some(Int::Small(1)),
        };
        limits.insert("default".to_owned(), of(60));
        limits.insert("openai".to_owned(), of(10));
        limits.insert("openai/gpt-4o".to_owned(), of(5));
        let requests = |model| settings_of(&limits, model).requests_per_interval;
        assert_eq!(requests("openai/gpt-4o"), Some(Int::Small(5)));
        assert_eq!(requests("OpenAI/gpt-5"), Some(Int::Small(10)));
        assert_eq!(requests("gpt-5"), Some(Int::Small(60)));
    }

    #[test]
    fn a_concurrency_past_the_semaphore_maximum_admits_without_limit() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("runtime");
        let limit = Limit::new(Key(None, 60.0f64.to_bits(), Some(1 << 61)));
        let admitted = runtime.block_on(limit.admit(None));
        assert!(admitted.is_ok());
    }

    #[test]
    fn a_ticket_past_the_deadline_fails_at_once() {
        let limit = Limit::new(Key(Some(1), 60.0f64.to_bits(), Some(1)));
        clock().block_on(async {
            let deadline = Some(now() + Duration::from_secs(1));
            let _first = limit.admit(deadline).await.unwrap();
            let mut next = std::pin::pin!(limit.admit(deadline));
            poll_fn(|cx| {
                assert!(matches!(
                    next.as_mut().poll(cx),
                    Poll::Ready(Err(Refused::PastDeadline))
                ));
                Poll::Ready(())
            })
            .await;
        });
    }

    fn limit(requests: u64, interval_seconds: f64) -> Limit {
        Limit::new(Key(Some(requests), interval_seconds.to_bits(), None))
    }

    #[test]
    fn a_full_window_reopens_only_when_an_admission_expires() {
        let limit = limit(3, 0.3);
        clock().block_on(async {
            for _ in 0..3 {
                assert!(limit.admit(None).await.is_ok());
            }
            let deadline = now() + Duration::from_millis(299);
            assert_eq!(
                limit.admit(Some(deadline)).await.unwrap_err(),
                Refused::PastDeadline
            );
            tokio::time::advance(Duration::from_millis(300)).await;
            assert!(limit.admit(None).await.is_ok());
        });
    }

    #[test]
    fn an_interval_too_long_for_nanoseconds_keeps_its_rate() {
        // Two requests per 40,000,000,000 seconds (about 1,268 years).
        let limit = limit(2, 4e10);
        clock().block_on(async {
            assert!(limit.admit(None).await.is_ok());
            assert!(limit.admit(None).await.is_ok());
            let deadline = Some(now() + Duration::from_secs(3600));
            assert_eq!(
                limit.admit(deadline).await.unwrap_err(),
                Refused::PastDeadline
            );
        });
    }

    #[test]
    fn an_expired_slot_wait_leaves_the_second_ticket_for_the_next_caller() {
        let limit = Limit::new(Key(Some(2), 60.0f64.to_bits(), Some(1)));
        clock().block_on(async {
            let first = limit.admit(None).await.unwrap();
            let deadline = Some(now() + Duration::from_secs(1));
            let mut expired = std::pin::pin!(limit.admit(deadline));
            poll_fn(|cx| {
                assert!(expired.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            tokio::time::advance(Duration::from_secs(1)).await;
            assert_eq!(expired.await.unwrap_err(), Refused::PastDeadline);
            drop(first);

            let deadline = Some(now() + Duration::from_secs(1));
            drop(limit.admit(deadline).await.unwrap());
            assert_eq!(
                limit.admit(deadline).await.unwrap_err(),
                Refused::PastDeadline
            );
        });
    }

    #[test]
    fn concurrent_admits_take_only_the_capacity_during_one_window() {
        let limit = Arc::new(limit(4, 1.0));
        let admitted = clock().block_on(async {
            let deadline = Some(now() + Duration::from_millis(500));
            let tasks: Vec<_> = (0..64)
                .map(|_| {
                    let limit = Arc::clone(&limit);
                    tokio::spawn(async move { limit.admit(deadline).await.is_ok() })
                })
                .collect();
            let mut admitted = 0;
            for task in tasks {
                admitted += usize::from(task.await.unwrap());
            }
            admitted
        });
        assert_eq!(admitted, 4);
    }
}
