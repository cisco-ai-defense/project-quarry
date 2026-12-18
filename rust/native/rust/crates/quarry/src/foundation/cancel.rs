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

//! A cancellation signal with a race-free async wait.

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::sync::Notify;

/// A single cancellation signal. Call tracking is owned by the caller.
#[derive(Debug, Default)]
pub(crate) struct CancelSignal {
    set: AtomicBool,
    notify: Notify,
}

impl CancelSignal {
    pub(crate) fn cancel(&self) {
        self.set.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.set.load(Ordering::SeqCst)
    }

    /// Waits until the signal is set.
    pub(crate) async fn cancelled(&self, upstream: Option<&Self>) {
        if let Some(upstream) = upstream {
            let mut local = std::pin::pin!(self.wait_set());
            let mut upstream = std::pin::pin!(upstream.wait_set());
            std::future::poll_fn(|context| {
                if local.as_mut().poll(context).is_ready()
                    || upstream.as_mut().poll(context).is_ready()
                {
                    std::task::Poll::Ready(())
                } else {
                    std::task::Poll::Pending
                }
            })
            .await;
        } else {
            self.wait_set().await;
        }
    }

    async fn wait_set(&self) {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }
}

/// A stop signal shared by a scan and its workers.
#[derive(Clone, Debug, Default)]
pub struct Cancel(Arc<State>);

#[derive(Debug, Default)]
struct State {
    signal: CancelSignal,
    upstream: Option<Arc<State>>,
}

impl Cancel {
    /// Creates an independent stop signal.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Observes both the parent signal and a local stop without a relay task.
    pub(crate) fn following(parent: &Self) -> Self {
        Self(Arc::new(State {
            upstream: Some(Arc::clone(parent.0.upstream.as_ref().unwrap_or(&parent.0))),
            ..State::default()
        }))
    }

    /// Sets the local signal and wakes affected waiters.
    pub fn cancel(&self) {
        self.0.signal.cancel();
    }

    /// Whether the local or upstream signal is set.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.0.signal.is_cancelled() || self.upstream().is_some_and(CancelSignal::is_cancelled)
    }

    /// Waits until the local or upstream signal is set.
    pub async fn cancelled(&self) {
        self.0.signal.cancelled(self.upstream()).await;
    }

    fn upstream(&self) -> Option<&CancelSignal> {
        self.0.upstream.as_ref().map(|state| &state.signal)
    }
}
