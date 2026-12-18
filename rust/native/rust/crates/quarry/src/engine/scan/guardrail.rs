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

//! Source-text accounting for accepted score reads. The consuming binding owns its
//! count; the prompt-keyed reply carries only inference results.

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::eval::value::TextBytes;
use crate::foundation::cancel::Cancel;
use crate::foundation::key_hash::KeyHasher;
use crate::services::cache::Tier1;
use crate::services::call::{Call, Payload};
use crate::services::stop::StopView;
use crate::tokens::LocalTokenizer;
use crate::tokens::cache::{Key, ScanPins, with_scan_pins};

#[cfg(feature = "fakes")]
use super::ScoreCountEvent;
use super::{Launch, first_on, lock};

pub(in crate::engine) struct Input {
    pub(in crate::engine) digest: Key,
    texts: Vec<TextBytes>,
}

impl Input {
    pub(in crate::engine) fn of(score: &Call) -> Option<Self> {
        let messages = match &score.input {
            Payload::List(messages) => messages.as_slice(),
            message => std::slice::from_ref(message),
        };
        let mut digest = KeyHasher::new();
        let texts: Vec<_> = messages
            .iter()
            .filter_map(|message| match message {
                Payload::Message { role, content, .. }
                    if !role.is_empty() && !content.is_empty() =>
                {
                    digest.update(content.digest_ref());
                    Some(content.clone())
                }
                _ => None,
            })
            .collect();
        (!texts.is_empty()).then(|| Self {
            digest: digest.finish(),
            texts,
        })
    }
}

type CountResult = Option<(Instant, usize)>;
type CountSender = tokio::sync::watch::Sender<CountResult>;
type QueuedLocalCount = Box<dyn FnOnce(&Cancel) + Send>;

/// The local counts owned by one scan, keyed by alias and ordered source texts.
pub(super) type Counts = HashMap<(Arc<str>, Key), Arc<Work>>;

pub(super) struct Work {
    cancel: Cancel,
    result: tokio::sync::watch::Receiver<CountResult>,
    queued: Mutex<Option<QueuedLocalCount>>,
}

impl Work {
    pub(super) fn cancel(&self) {
        self.cancel.cancel();
        // If the CPU worker has not taken ownership, completing here needs no pool turn.
        drop(lock(&self.queued).take());
    }

    pub(super) async fn wait(&self) {
        let mut result = self.result.clone();
        while result.changed().await.is_ok() {}
    }
}

/// Acceptance lives in the binding's ledger. Its deadline is independent of the count's.
pub(in crate::engine) struct Read {
    deadline: Option<Instant>,
    work: Arc<Work>,
}

impl Read {
    pub(in crate::engine) fn tokens(&self) -> Option<usize> {
        let (finished, tokens) = (*self.work.result.borrow())?;
        self.deadline
            .is_none_or(|at| finished < at)
            .then_some(tokens)
    }

    pub(in crate::engine) fn pending(&self) -> bool {
        self.work.result.has_changed().is_ok()
    }

    pub(super) async fn wait_until_deadline(&self, runtime: &tokio::runtime::Handle) {
        let _ = first_on(
            runtime,
            self.work.wait(),
            self.work.cancel.cancelled(),
            self.deadline,
        )
        .await;
    }
}

impl Launch {
    pub(in crate::engine) fn counts_guardrail_source(&self, call: &Call) -> bool {
        call.op == "score"
            && self
                .score_source_tokenizers
                .as_ref()
                .is_some_and(|tokenizers| tokenizers.contains_key(call.service.as_ref()))
    }

    pub(in crate::engine) fn start_guardrail_count(
        &self,
        alias: &Arc<str>,
        input: Input,
        deadline: Option<Instant>,
    ) -> Option<Arc<Read>> {
        let tokenizer = self.score_source_tokenizers.as_ref()?.get(alias.as_ref())?;
        let key = (Arc::clone(alias), input.digest);
        let mut work = lock(&self.guardrail_work);
        let work = work.as_mut()?;
        // A binding doing its final fold may still read a job already registered before its
        // deadline. Its report filters the finish timestamp independently of other readers.
        let count = match work.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => Arc::clone(entry.get()),
            std::collections::hash_map::Entry::Vacant(entry)
                if !self.stop.is_cancelled() && deadline.is_none_or(|at| Instant::now() < at) =>
            {
                Arc::clone(
                    entry.insert(
                        self.start_local_guardrail_count(Arc::clone(tokenizer), input.texts),
                    ),
                )
            }
            std::collections::hash_map::Entry::Vacant(_) => return None,
        };
        #[cfg(feature = "fakes")]
        if let Some(observe) = &self.on_score_count {
            observe(ScoreCountEvent::Reader);
        }
        Some(Arc::new(Read {
            deadline,
            work: count,
        }))
    }

    fn start_local_guardrail_count(
        &self,
        tokenizer: Arc<LocalTokenizer>,
        texts: Vec<TextBytes>,
    ) -> Arc<Work> {
        let (sender, result) = tokio::sync::watch::channel(None);
        let job = LocalCount {
            sender,
            tokenizer,
            texts,
            tier1: self.cache.tier1(),
            work: Arc::clone(&self.work),
            scan_stop: self.stop.clone(),
        };
        let work = Arc::new(Work {
            cancel: Cancel::following(&self.stop),
            result,
            queued: Mutex::new(Some(Box::new(move |cancel| job.run(cancel)))),
        });
        let queued = Arc::clone(&work);
        #[cfg(feature = "fakes")]
        let on_score_count = self.on_score_count.clone();
        self.pool.spawn(move || {
            #[cfg(feature = "fakes")]
            if let Some(observe) = on_score_count {
                observe(ScoreCountEvent::Worker);
            }
            let job = lock(&queued.queued).take();
            if let Some(job) = job {
                job(&queued.cancel);
            }
        });
        work
    }
}

struct LocalCount {
    sender: CountSender,
    tokenizer: Arc<LocalTokenizer>,
    texts: Vec<TextBytes>,
    tier1: Arc<Tier1>,
    work: Arc<AtomicU64>,
    scan_stop: Cancel,
}

impl LocalCount {
    fn run(self, cancel: &Cancel) {
        let began = crate::foundation::clock::work_cpu();
        let count = catch_unwind(AssertUnwindSafe(|| {
            local_count(&self.tokenizer, &self.texts, self.tier1, cancel.clone())
        }));
        let finished = Instant::now();
        // Teardown also signals `cancel` when the binding's deadline passes. An on-time
        // encode still publishes using its finish timestamp; an externally stopped scan
        // discards a count it was still computing.
        let cancelled = self.scan_stop.is_cancelled();
        let cpu = crate::foundation::clock::work_cpu().saturating_sub(began);
        self.work.fetch_add(
            u64::try_from(cpu.as_nanos()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        if let Ok(Some(count)) = count
            && !cancelled
        {
            self.sender.send_replace(Some((finished, count)));
        }
    }
}

fn local_count(
    tokenizer: &LocalTokenizer,
    texts: &[TextBytes],
    tier1: Arc<Tier1>,
    cancel: Cancel,
) -> Option<usize> {
    let watch = StopView {
        cancelled: Some(cancel),
        ..StopView::default()
    };
    // Keep exact counts in the scan's Tier 1. This CPU read does not contact a shared store.
    let pins = Arc::new(ScanPins::new(tier1));
    with_scan_pins(&pins, || {
        texts.iter().try_fold(0usize, |total, text| {
            if watch.stopped().is_some() {
                return None;
            }
            total.checked_add(
                tokenizer
                    .text_count_cached(text, text.digest_ref(), &watch)
                    .ok()?,
            )
        })
    })
}
