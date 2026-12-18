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

//! Outstanding store reads and their results belong to the scan dispatcher.

use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::hash_map::Entry;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::Weak;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use super::Inbox;
use super::Launch;
use super::Message;
use super::lock;
use crate::foundation::cancel::Cancel;
use crate::foundation::fault::Fault;
use crate::services::call::CallKey;
use crate::services::flight::Flights;
use crate::services::flight::Joined;
use crate::services::flight::Read as FlightRead;
use crate::services::shared::Tier;
use crate::services::shared::TierError;
use crate::services::shared::get_frame;
use crate::services::shared_reads::FrameRead;
use crate::services::shared_reads::SharedRead;
use crate::services::stop::StopView;

enum Read {
    Pending(HashMap<usize, Arc<Inbox>>),
    Ready(FrameRead),
}

#[derive(Default)]
struct State {
    entries: HashMap<CallKey, Read>,
    waiting: HashSet<usize>,
    tasks: Vec<tokio::task::AbortHandle>,
}

pub(super) struct Reads {
    runtime: tokio::runtime::Handle,
    flights: Arc<Flights<CallKey, FrameRead>>,
    state: Mutex<State>,
}

impl Reads {
    fn new(runtime: &tokio::runtime::Handle, flights: Arc<Flights<CallKey, FrameRead>>) -> Self {
        Self {
            runtime: runtime.clone(),
            flights,
            state: Mutex::default(),
        }
    }

    pub(super) fn begin(&self, binding: usize) {
        lock(&self.state).waiting.remove(&binding);
    }

    pub(super) fn waits(&self, binding: usize) -> bool {
        lock(&self.state).waiting.contains(&binding)
    }

    pub(super) fn close(&self) {
        for task in lock(&self.state).tasks.drain(..) {
            task.abort();
        }
    }

    fn complete(&self, keys: Vec<CallKey>, answers: impl Iterator<Item = FrameRead>) {
        let mut waiters = HashMap::new();
        {
            let mut state = lock(&self.state);
            for (key, result) in keys.into_iter().zip(answers) {
                if let Some(Read::Pending(readers)) = state.entries.insert(key, Read::Ready(result))
                {
                    waiters.extend(readers);
                }
            }
        }
        for (binding, inbox) in waiters {
            inbox.send(Message::CacheRead { binding });
        }
    }
}

impl Drop for Reads {
    fn drop(&mut self) {
        self.close();
    }
}

struct Completion {
    reads: Weak<Reads>,
    keys: Vec<CallKey>,
}

impl Drop for Completion {
    fn drop(&mut self) {
        if !self.keys.is_empty()
            && let Some(reads) = self.reads.upgrade()
        {
            reads.complete(
                std::mem::take(&mut self.keys),
                std::iter::repeat_with(|| {
                    get_frame(Err(TierError::Closed)).map(|frame| frame.map(Arc::new))
                }),
            );
        }
    }
}

#[derive(Clone)]
pub(crate) struct Scope {
    pub(super) launch: Arc<Launch>,
    pub(super) watch: StopView,
    pub(super) inbox: Arc<Inbox>,
    pub(super) binding: usize,
}

impl SharedRead for Scope {
    fn stop(&self) -> &StopView {
        &self.watch
    }

    fn waits(&self) -> bool {
        self.launch
            .cache_reads
            .get()
            .is_some_and(|reads| reads.waits(self.binding))
    }

    fn requested(&self, key: CallKey) -> bool {
        self.launch
            .cache_reads
            .get()
            .is_some_and(|reads| lock(&reads.state).entries.contains_key(&key))
    }

    fn lookup(
        &self,
        tier: &Tier,
        keys: &[CallKey],
        batch: bool,
    ) -> Result<Vec<FrameRead>, TierError> {
        if let Some(stop) = self.watch.stopped() {
            return Err(TierError::Stopped(stop));
        }
        // Only a shared frame lookup, reached after a local miss, starts the reader.
        let store_reads = self.launch.cache_reads.get_or_init(|| {
            Arc::new(Reads::new(
                &self.launch.runtime,
                self.launch.cache.frame_reads(),
            ))
        });
        let mut state = lock(&store_reads.state);
        let mut ready = Vec::with_capacity(keys.len());
        let mut missing = Vec::new();
        for &key in keys {
            let read = match state.entries.entry(key) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    missing.push(key);
                    entry.insert(Read::Pending(HashMap::new()))
                }
            };
            match read {
                Read::Ready(result) => ready.push(
                    result
                        .clone()
                        .map(|frame| frame.filter(|frame| frame.is_current())),
                ),
                Read::Pending(waiters) => {
                    waiters.insert(self.binding, Arc::clone(&self.inbox));
                }
            }
        }
        if ready.len() == keys.len() {
            return Ok(ready);
        }
        state.waiting.insert(self.binding);
        if !missing.is_empty() {
            let mut completion = Completion {
                reads: Arc::downgrade(store_reads),
                keys: missing,
            };
            let tier = Arc::clone(tier);
            let flights = Arc::clone(&store_reads.flights);
            let trace = self.launch.trace.clone();
            let elapsed = trace
                .as_ref()
                .and_then(|trace| trace.wait(crate::services::telemetry::Wait::SharedCache));
            let task = store_reads.runtime.spawn(async move {
                let answers = fetch(&flights, &tier, &completion.keys, batch, trace.as_ref()).await;
                drop(elapsed);
                if let Some(reads) = completion.reads.upgrade() {
                    reads.complete(std::mem::take(&mut completion.keys), answers.into_iter());
                }
            });
            state.tasks.push(task.abort_handle());
        }
        Err(TierError::Stopped(Fault::waiting_for_local_work()))
    }
}

async fn fetch(
    flights: &Arc<Flights<CallKey, FrameRead>>,
    tier: &Tier,
    keys: &[CallKey],
    batch: bool,
    trace: Option<&Arc<crate::services::telemetry::ScanTrace>>,
) -> Vec<FrameRead> {
    let mut answers = vec![Ok(None); keys.len()];
    let mut missing: Vec<_> = keys.iter().copied().enumerate().collect();
    while !missing.is_empty() {
        let mut started = Vec::new();
        let mut joined = Vec::new();
        for (index, key) in missing.drain(..) {
            match flights.join_async(&key, |_| false).await {
                Joined::Start(start, reader) => {
                    started.push((key, start));
                    joined.push((index, key, reader));
                }
                Joined::Wait(reader) => joined.push((index, key, reader)),
                Joined::Busy(_) => unreachable!("join_async resolves teardown"),
            }
        }
        if !started.is_empty() {
            // The batch stays live while a reader in any scan still needs one of its keys.
            let cancel = Cancel::default();
            let live = Arc::new(AtomicUsize::new(started.len()));
            for (_, start) in &started {
                let cancel = cancel.clone();
                let live = Arc::clone(&live);
                start.on_cancel(move || {
                    if live.fetch_sub(1, Ordering::AcqRel) == 1 {
                        cancel.cancel();
                    }
                });
            }
            let tier = Arc::clone(tier);
            let trace = trace.cloned();
            tokio::spawn(async move {
                let request = async {
                    if batch {
                        tier.get_many(started.iter().map(|(key, _)| *key).collect())
                            .await
                    } else {
                        vec![tier.get(started[0].0).await]
                    }
                };
                let super::Ended::Done(found) =
                    super::first(request, cancel.cancelled(), None).await
                else {
                    return;
                };
                let mut found = found.into_iter();
                for (_, start) in started {
                    let result = found.next().unwrap_or(Err(TierError::InvalidFrame));
                    if let Some(trace) = &trace
                        && result.as_ref().is_err_and(TierError::timed_out)
                    {
                        trace.limit(
                            crate::foundation::failure_type::FailureType::RuleTimeout,
                            Some(crate::foundation::fault::FaultReason::SharedCacheTimeout),
                            None,
                            "shared_cache",
                        );
                    }
                    let frame = get_frame(result).map(|frame| frame.map(Arc::new));
                    start.complete(frame);
                }
            });
        }
        for (index, key, reader) in joined {
            match reader.wait_async().await {
                FlightRead::Done(frame) => answers[index] = frame,
                FlightRead::Abandoned => missing.push((index, key)),
                FlightRead::TimedOut => unreachable!("the scan owns the wait deadline"),
            }
        }
    }
    answers
}
