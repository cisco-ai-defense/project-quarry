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

//! Replay decisions, backoff, and retry send budgets for deadline-bound operations.

use std::collections::HashMap;
use std::future::Future;
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use backon::{BackoffBuilder, ExponentialBackoff, ExponentialBuilder};
use tokio::time::Instant;
use tower::retry::budget::{Budget, TpsBudget};

/// The resolved policy of a logical operation and its upstream retry budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RetryPolicy {
    /// Total attempts, including the initial send.
    pub max_attempts: NonZeroU32,
    /// Initial exponential backoff before jitter.
    pub min_delay: Duration,
    /// Maximum locally generated delay, before applying a provider's hint.
    pub max_delay: Duration,
    /// The budget that admits upstream resends.
    pub budget: BudgetPolicy,
}

impl RetryPolicy {
    /// Encodes every resolved setting for identifying concurrent work.
    #[must_use]
    pub fn identity(self) -> [u8; 64] {
        let mut key = [0; 64];
        key[..4].copy_from_slice(&self.max_attempts.get().to_le_bytes());
        key[4..20].copy_from_slice(&self.min_delay.as_nanos().to_le_bytes());
        key[20..36].copy_from_slice(&self.max_delay.as_nanos().to_le_bytes());
        key[36..52].copy_from_slice(&self.budget.window.as_nanos().to_le_bytes());
        key[52..56].copy_from_slice(&self.budget.min_per_second.to_le_bytes());
        key[56..].copy_from_slice(&self.budget.ratio_bits.to_le_bytes());
        key
    }
}

/// Settings that identify one shared upstream retry budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BudgetPolicy {
    window: Duration,
    min_per_second: u32,
    ratio_bits: u64,
}

impl BudgetPolicy {
    /// Tower accepts windows from one to sixty seconds and reserves below `i32::MAX`.
    /// Quarry caps the retry ratio at one.
    #[must_use]
    pub fn new(window: Duration, min_per_second: u32, ratio: f64) -> Option<Self> {
        ((Duration::from_secs(1)..=Duration::from_secs(60)).contains(&window)
            && min_per_second < i32::MAX.cast_unsigned()
            && (0.0..=1.0).contains(&ratio))
        .then_some(Self {
            window,
            min_per_second,
            ratio_bits: (ratio + 0.0).to_bits(),
        })
    }

    /// The duration that incoming traffic contributes to the budget.
    #[must_use]
    pub const fn window(self) -> Duration {
        self.window
    }

    /// The reserved retries per second.
    #[must_use]
    pub const fn min_per_second(self) -> u32 {
        self.min_per_second
    }

    /// The retry credit per initial send.
    #[must_use]
    pub const fn ratio(self) -> f64 {
        f64::from_bits(self.ratio_bits)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Tower accepts the validated ratio as f32"
    )]
    fn build(self) -> TpsBudget {
        TpsBudget::new(self.window, self.min_per_second, self.ratio() as f32)
    }
}

/// The caller's classification of an attempt failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetryClass {
    /// Temporary unavailability.
    Transient,
    /// Upstream throttling.
    Throttled,
    /// A failure that waiting cannot resolve.
    Terminal,
}

/// A failed attempt with the evidence needed to decide whether to replay it.
pub struct AttemptFailure<E> {
    /// The original error, returned unchanged if the retry stops.
    pub error: E,
    /// The classification supplied by the caller.
    pub class: RetryClass,
    /// Whether the upstream can safely receive the request again.
    pub replay_safe: bool,
    /// Whether the upstream suppressed retries.
    pub suppressed: bool,
    /// The minimum wait requested by the upstream.
    pub hint: Option<Duration>,
}

/// Why the last failure could not be retried.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// The failure is terminal.
    Terminal,
    /// The upstream requested that the call stop.
    Suppressed,
    /// The upstream may have processed the request.
    NotReplaySafe,
    /// No deadline limits the duration of the logical call.
    NoDeadline,
    /// The attempt cap was reached.
    RetriesExhausted,
    /// The endpoint's budget could not pay for the retry.
    RetryBudgetExhausted,
    /// The upstream's hint does not fit in the remaining time.
    HintPastDeadline,
    /// The scheduled retry or its admission exceeded the deadline.
    Deadline,
}

impl StopReason {
    /// Validate a projected reason received across a language boundary.
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        [
            Self::NotReplaySafe,
            Self::RetriesExhausted,
            Self::RetryBudgetExhausted,
            Self::HintPastDeadline,
        ]
        .into_iter()
        .find(|reason| reason.code() == Some(code))
    }

    /// The optional public reason attached to the original failure code.
    #[must_use]
    pub const fn code(self) -> Option<&'static str> {
        match self {
            Self::NotReplaySafe => Some("not_replay_safe"),
            Self::RetriesExhausted => Some("retries_exhausted"),
            Self::RetryBudgetExhausted => Some("retry_budget_exhausted"),
            Self::HintPastDeadline => Some("hint_past_deadline"),
            Self::Terminal | Self::Suppressed | Self::NoDeadline | Self::Deadline => None,
        }
    }
}

/// The result of considering a completed failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decision {
    /// Wait until this instant before asking the transport to retry.
    Retry(Instant),
    /// Stop, optionally with the time at which the retry would have been ready.
    Stop(StopReason, Option<Instant>),
}

/// The policy state of one logical operation.
struct RetryState {
    policy: RetryPolicy,
    attempts: u32,
    delays: Option<ExponentialBackoff>,
}

impl RetryState {
    /// Begin one operation under its resolved policy.
    #[must_use]
    const fn new(policy: RetryPolicy) -> Self {
        Self {
            policy,
            attempts: 1,
            delays: None,
        }
    }

    /// Number of the current attempt, starting at one.
    #[must_use]
    const fn attempt(&self) -> u32 {
        self.attempts
    }

    /// Decide whether to retry the current failure. Budget admission happens at the send.
    fn decide<E>(
        &mut self,
        failure: &AttemptFailure<E>,
        now: Instant,
        deadline: Option<Instant>,
    ) -> Decision {
        let stop = |reason| Decision::Stop(reason, None);
        if failure.class == RetryClass::Terminal {
            return stop(StopReason::Terminal);
        }
        if !failure.replay_safe {
            return stop(StopReason::NotReplaySafe);
        }
        if failure.suppressed {
            return stop(StopReason::Suppressed);
        }
        let Some(deadline) = deadline else {
            return stop(StopReason::NoDeadline);
        };
        let Some(delay) = self
            .delays
            .get_or_insert_with(|| backoff(self.policy).build())
            .next()
        else {
            return stop(StopReason::RetriesExhausted);
        };
        let delay = delay.min(self.policy.max_delay);
        let remaining = deadline.saturating_duration_since(now);
        let hint = failure.hint.unwrap_or_default();
        let wait = delay.max(hint);
        if wait >= remaining {
            let reason = if failure.hint.is_some() && hint >= remaining {
                StopReason::HintPastDeadline
            } else {
                StopReason::Deadline
            };
            return Decision::Stop(reason, now.checked_add(wait));
        }
        self.attempts += 1;
        Decision::Retry(now + wait)
    }
}

fn backoff(policy: RetryPolicy) -> ExponentialBuilder {
    ExponentialBuilder::default()
        .with_min_delay(policy.min_delay)
        .with_max_delay(policy.max_delay)
        .with_max_times((policy.max_attempts.get() - 1) as usize)
        .with_jitter()
}

/// A transport's attempt outcome. The transport owns cancellation of in-progress attempts.
pub enum Attempt<T, E> {
    /// The operation has a result.
    Done(T),
    /// An ordinary failure the policy can consider.
    Failed(AttemptFailure<E>),
    /// The attempt ended at the operation or caller deadline.
    Late(T),
    /// The transport has acknowledged cancellation.
    Cancelled,
    /// The retry could not acquire its send credit.
    BudgetExhausted(T),
}

/// An operation stopped with a completed failure.
pub struct Stopped<E> {
    /// The last completed failure.
    pub error: E,
    /// The policy decision that stopped the operation.
    pub reason: StopReason,
    /// When a retry would have been ready if a deadline had allowed it.
    pub retry_at: Option<Instant>,
    /// The number of completed failures.
    pub failures: u32,
}

/// The result of running an operation through the retry policy.
pub enum Outcome<T, E> {
    /// The transport returned a result.
    Done(T),
    /// A completed failure stopped the operation.
    Stopped(Stopped<E>),
    /// A deadline ended an attempt, with the previous failure if there was a retry.
    Late(T, Option<Stopped<E>>),
    /// The operation was cancelled.
    Cancelled,
}

/// Retry instrumentation owned by the caller.
pub trait RetryObserver<E> {
    /// A guard held for the duration of a backoff sleep.
    type Waiting;
    /// A transport completed a failed attempt.
    fn failed(&self, failure: &AttemptFailure<E>);
    /// The policy scheduled a retry at a later instant.
    fn waiting(&self) -> Self::Waiting;
}

/// A family's retry driver and endpoint budgets.
#[derive(Default)]
pub struct Retrier {
    budgets: Mutex<HashMap<(Arc<str>, BudgetPolicy), Endpoint>>,
}

impl Retrier {
    /// Resolve an endpoint once during transport construction.
    #[must_use]
    pub fn endpoint(&self, key: Arc<str>, policy: BudgetPolicy) -> Endpoint {
        let mut budgets = self
            .budgets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        budgets
            .entry((key, policy))
            .or_insert_with(|| Endpoint(Arc::new(Mutex::new(policy.build()))))
            .clone()
    }

    /// Run attempts and backoff under one deadline. The cancel future interrupts backoff.
    /// While an attempt is running the caller handles cancellation and joins its transport.
    pub async fn run<T, E, F>(
        policy: RetryPolicy,
        deadline: Option<Instant>,
        cancel: impl Future<Output = ()>,
        observer: &impl RetryObserver<E>,
        mut attempt: impl FnMut(u32) -> F,
    ) -> Outcome<T, E>
    where
        F: Future<Output = Attempt<T, E>>,
    {
        let mut state = RetryState::new(policy);
        let mut previous: Option<Stopped<E>> = None;
        let mut cancel = std::pin::pin!(cancel);
        loop {
            let failure = match attempt(state.attempt()).await {
                Attempt::Done(value) => return Outcome::Done(value),
                Attempt::Late(value) => return Outcome::Late(value, previous),
                Attempt::Cancelled => return Outcome::Cancelled,
                Attempt::BudgetExhausted(value) => {
                    let Some(mut stopped) = previous else {
                        return Outcome::Done(value);
                    };
                    stopped.reason = StopReason::RetryBudgetExhausted;
                    return Outcome::Stopped(stopped);
                }
                Attempt::Failed(failure) => failure,
            };
            observer.failed(&failure);
            let failures = state.attempt();
            let retry_at = match state.decide(&failure, Instant::now(), deadline) {
                Decision::Retry(at) => at,
                Decision::Stop(reason, retry_at) => {
                    return Outcome::Stopped(Stopped {
                        error: failure.error,
                        reason,
                        retry_at,
                        failures,
                    });
                }
            };
            {
                let _waiting = observer.waiting();
                tokio::select! {
                    biased;
                    () = &mut cancel => return Outcome::Cancelled,
                    () = tokio::time::sleep_until(retry_at) => {}
                }
            }
            let mut stopped = Stopped {
                error: failure.error,
                reason: StopReason::Deadline,
                retry_at: None,
                failures,
            };
            let now = Instant::now();
            if deadline.is_some_and(|deadline| now >= deadline) {
                stopped.retry_at = Some(now);
                return Outcome::Stopped(stopped);
            }
            previous = Some(stopped);
        }
    }
}

/// A handle to the retry budget shared by one backend's upstream endpoint.
#[derive(Clone)]
pub struct Endpoint(Arc<Mutex<TpsBudget>>);

impl Endpoint {
    /// Pay for a retry just before resending. Serializes Tower's balance check and debit.
    #[must_use]
    pub fn withdraw(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .withdraw()
    }

    /// Credit one physical first send.
    pub fn deposit(&self) {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .deposit();
    }
}

/// Read the first valid hint in provider precedence. All durations are compared with a
/// monotonic deadline by the policy before being added to its clock.
#[must_use]
pub fn parse_hint(headers: &http::HeaderMap, now: SystemTime) -> Option<Duration> {
    let header = |name| headers.get(name)?.to_str().ok().map(str::trim);
    for name in ["retry-after-ms", "x-amz-retry-after"] {
        if let Some(ms) = header(name).and_then(|text| text.parse().ok()) {
            return Some(Duration::from_millis(ms));
        }
    }
    let after = header("retry-after")?;
    if let Ok(seconds) = after.parse() {
        return Some(Duration::from_secs(seconds));
    }
    let date = httpdate::parse_http_date(after).ok()?;
    Some(date.duration_since(now).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_policy() -> RetryPolicy {
        RetryPolicy {
            max_attempts: NonZeroU32::new(3).unwrap(),
            min_delay: Duration::from_millis(250),
            max_delay: Duration::from_secs(2),
            budget: BudgetPolicy::new(Duration::from_secs(10), 1, 0.2).unwrap(),
        }
    }

    fn transient(hint: Option<Duration>) -> AttemptFailure<()> {
        AttemptFailure {
            error: (),
            class: RetryClass::Transient,
            replay_safe: true,
            suppressed: false,
            hint,
        }
    }

    #[test]
    fn capped_exponential_waits_fit_the_deadline() {
        let now = Instant::now();
        let deadline = Some(now + Duration::from_secs(10));
        let mut state = RetryState {
            delays: Some(backoff(test_policy()).with_jitter_seed(42).build()),
            ..RetryState::new(test_policy())
        };
        for base in [250, 500] {
            let Decision::Retry(at) = state.decide(&transient(None), now, deadline) else {
                panic!("expected retry");
            };
            let millis = (at - now).as_millis();
            assert!((base..base * 2).contains(&millis));
        }
        assert_eq!(
            state.decide(&transient(None), now, deadline),
            Decision::Stop(StopReason::RetriesExhausted, None)
        );
    }

    #[test]
    fn provider_hint_is_a_minimum_and_large_hints_do_not_overflow() {
        let mut headers = http::HeaderMap::new();
        headers.insert(
            "retry-after",
            http::HeaderValue::from_static("Thu, 01 Jan 1970 00:00:04 GMT"),
        );
        headers.insert("x-amz-retry-after", http::HeaderValue::from_static("3000"));
        headers.insert("retry-after-ms", http::HeaderValue::from_static("2000"));
        let now = Instant::now();
        for (name, seconds) in [
            ("retry-after-ms", 2),
            ("x-amz-retry-after", 3),
            ("retry-after", 4),
        ] {
            let hint = parse_hint(&headers, SystemTime::UNIX_EPOCH);
            let wait = Duration::from_secs(seconds);
            assert_eq!(hint, Some(wait));
            assert_eq!(
                RetryState::new(test_policy()).decide(
                    &transient(hint),
                    now,
                    Some(now + wait + Duration::from_secs(1))
                ),
                Decision::Retry(now + wait)
            );
            headers.remove(name);
        }
        assert!(matches!(
            RetryState::new(test_policy()).decide(&transient(Some(Duration::MAX)), now, Some(now)),
            Decision::Stop(StopReason::HintPastDeadline, _)
        ));
    }

    #[test]
    fn sustained_failures_exhaust_only_their_endpoint_budget() {
        let retrier = Retrier::default();
        let endpoint = retrier.endpoint("upstream-a".into(), test_policy().budget);
        endpoint.deposit();
        for _ in 0..10 {
            assert!(endpoint.withdraw());
        }
        assert!(
            !retrier
                .endpoint("upstream-a".into(), test_policy().budget)
                .withdraw()
        );
        let different_reserve = BudgetPolicy::new(Duration::from_secs(10), 2, 0.2).unwrap();
        assert!(
            retrier
                .endpoint("upstream-a".into(), different_reserve)
                .withdraw()
        );
        assert!(
            retrier
                .endpoint("upstream-b".into(), test_policy().budget)
                .withdraw()
        );
    }
}
