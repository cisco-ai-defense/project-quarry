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

//! The shared-cache read scope and blocking wait.

use std::cell::RefCell;
use std::sync::Arc;

use super::call::CallKey;
use super::shared::{Frame, Tier, TierError};
use super::stop::StopView;

pub(crate) type FrameRead = Result<Option<Arc<Frame>>, TierError>;

pub(crate) trait SharedRead: Send + Sync {
    fn stop(&self) -> &StopView;
    fn waits(&self) -> bool;
    fn requested(&self, key: CallKey) -> bool;
    fn lookup(
        &self,
        tier: &Tier,
        keys: &[CallKey],
        batch: bool,
    ) -> Result<Vec<FrameRead>, TierError>;
}

type Scope = Arc<dyn SharedRead>;

thread_local! {
    static ACTIVE: RefCell<Option<Scope>> = const { RefCell::new(None) };
}

pub(crate) fn current() -> Option<Scope> {
    ACTIVE.with(|active| active.borrow().clone())
}

pub(crate) fn current_watch() -> Option<StopView> {
    ACTIVE.with(|active| active.borrow().as_ref().map(|scope| scope.stop().clone()))
}

pub(crate) fn binding_waits() -> bool {
    ACTIVE.with(|active| active.borrow().as_ref().is_some_and(|scope| scope.waits()))
}

pub(crate) fn requested(key: CallKey) -> bool {
    ACTIVE.with(|active| {
        active
            .borrow()
            .as_ref()
            .is_some_and(|scope| scope.requested(key))
    })
}

pub(crate) fn with_scope<T>(scope: Scope, work: impl FnOnce() -> T) -> T {
    struct Reset(Option<Scope>);
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.with(|active| active.replace(self.0.take()));
        }
    }
    let _reset = Reset(ACTIVE.with(|active| active.replace(Some(scope))));
    work()
}

pub(crate) fn read_frame(tier: &Tier, key: CallKey) -> FrameRead {
    current()
        .ok_or(TierError::Closed)?
        .lookup(tier, &[key], false)?
        .pop()
        .expect("one requested frame")
}

pub(crate) fn read_frames(tier: &Tier, keys: &[CallKey]) -> Result<Vec<FrameRead>, TierError> {
    current().ok_or(TierError::Closed)?.lookup(tier, keys, true)
}
