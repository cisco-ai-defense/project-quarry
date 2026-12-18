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

//! Process generations (S-H-35 to S-H-37): a forked child is a
//! new generation, detected by an atomic read of the process ID, and every piece of state
//! that holds locks or threads is kept per generation, so a child builds its own and never
//! acquires, releases or drops what it inherited.
//!
//! The generation and the process ID it belongs to share one atomic word, so every thread of a
//! child that enters at once agrees on the child's generation. A [`PerProcess`] value is a
//! chain of slots, one per generation, each built on first use; the slots of earlier
//! generations are only read in a child, and the child's slot starts empty. A link is a
//! pointer set by one compare-and-swap, never a blocking init, so a child that finds a link a
//! parent thread was still setting at the fork sees it unset and sets its own. Inherited slot
//! values stay alive until the child exits, even when it drops the owner of the chain (S-H-36).
//! A chain has no fixed length, so a process may fork through Quarry any number of times.

use std::sync::OnceLock;

use once_cell::race::OnceBox;

use super::generation::generation;

/// One generation's slot and the link to the next generation's.
struct Node<T> {
    value: OnceLock<Owned<T>>,
    next: OnceBox<Node<T>>,
}

impl<T> Node<T> {
    const fn new() -> Node<T> {
        Node {
            value: OnceLock::new(),
            next: OnceBox::new(),
        }
    }
}

/// A value built once per process generation, on first use.
pub struct PerProcess<T> {
    first: Node<T>,
}

impl<T> PerProcess<T> {
    /// No value built yet.
    #[must_use]
    pub const fn new() -> PerProcess<T> {
        PerProcess { first: Node::new() }
    }

    /// This generation's value, built by `build` on its first use in this process.
    pub fn get(&self, build: impl FnOnce() -> T) -> &T {
        let mut node = &self.first;
        let generation = generation();
        for _ in 0..generation {
            // A link takes no lock: an unset one, including one a parent thread was setting at
            // the fork, is set here, and of two threads setting it at once one box is kept.
            node = node.next.get_or_init(|| Box::new(Node::new()));
        }
        node.value
            .get_or_init(|| Owned::in_generation(build(), generation))
    }
}

/// An owned value whose destructor runs only in the process that acquired it.
pub(crate) struct Owned<T> {
    value: Option<T>,
    generation: usize,
}

impl<T> Owned<T> {
    pub(crate) fn new(value: T) -> Self {
        Self::in_generation(value, generation())
    }

    fn in_generation(value: T, generation: usize) -> Self {
        Self {
            value: Some(value),
            generation,
        }
    }
}

impl<T> std::ops::Deref for Owned<T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.value.as_ref().expect("the value lives until drop")
    }
}

impl<T> Drop for Owned<T> {
    fn drop(&mut self) {
        if generation() != self.generation {
            std::mem::forget(self.value.take());
        }
    }
}

/// A value built in one process generation that each forked child replaces with a clone of
/// its own, made at the child's first use. A regex's clone shares its compiled program and
/// holds a new, empty scratch pool, so a child never takes or returns scratch through a pool
/// whose lock a parent thread may have held at the fork (S-H-35).
pub struct Cloned<T> {
    built: Owned<T>,
    children: PerProcess<T>,
}

impl<T: Clone> Cloned<T> {
    /// `value`, used as it is in this generation.
    #[must_use]
    pub fn new(value: T) -> Cloned<T> {
        Cloned {
            built: Owned::new(value),
            children: PerProcess::new(),
        }
    }

    /// The value this generation uses: the one built, or in a child its own clone of it.
    pub fn get(&self) -> &T {
        if generation() == self.built.generation {
            &self.built
        } else {
            self.children.get(|| self.built.clone())
        }
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for Cloned<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.built.fmt(formatter)
    }
}

impl<T> Default for PerProcess<T> {
    fn default() -> PerProcess<T> {
        PerProcess::new()
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for PerProcess<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PerProcess")
            .field("generation", &generation())
            .finish_non_exhaustive()
    }
}
