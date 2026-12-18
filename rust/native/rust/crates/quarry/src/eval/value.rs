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

//! The shared text backing for Quarry values.

use std::any::Any;
use std::borrow::Borrow;
use std::hash::{Hash, Hasher};
use std::ops::{Deref, Range};
use std::sync::{Arc, OnceLock};

use once_cell::race::OnceBox;
use yoke::{Yoke, erased::ErasedArcCart};

use crate::foundation::ir::NodeId;
use crate::foundation::key_hash::{KeyHasher, text_digest};
use crate::services::value::Key;

/// Immutable UTF-8 and its lazy result-cache digest. Clones share the same owner.
#[derive(Clone)]
pub struct TextBytes(Arc<SharedText>);

struct SharedText {
    storage: TextStorage,
    // End of each part in the existing joined text, in byte offsets.
    part_ends: Box<[usize]>,
    digest: OnceLock<[u8; 32]>,
}

enum TextStorage {
    Native(Arc<str>),
    Backed(Box<BackedText>),
    Prefixed(Box<PrefixedText>),
    WholeCharWindow(Box<(TextBytes, CharWindowSource)>),
}

struct PrefixedText {
    text: String,
    native: OnceBox<Arc<str>>,
    prefix_bytes: usize,
    input: TextBytes,
}

/// The input and builder a whole character window was rendered from.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CharWindowSource {
    pub(crate) node: NodeId,
    pub(crate) input: Key,
    pub(crate) builder: String,
}

struct BackedText {
    text: Yoke<&'static str, ErasedArcCart>,
    native: OnceBox<Arc<str>>,
    source: Option<TextSource>,
    chars: Option<usize>,
}

#[derive(Clone)]
struct TextSource {
    owner: Arc<dyn Any + Send + Sync>,
    points: Range<usize>,
    whole: bool,
}

/// Returns the substring of `text` covering code-point range `start..end`, clamped to `text`.
pub(crate) fn slice_char_range(text: &str, start: usize, end: usize) -> &str {
    if start >= end {
        return "";
    }
    if text.is_ascii() {
        let start = start.min(text.len());
        let end = end.min(text.len());
        return &text[start..end];
    }
    let mut indices = text.char_indices();
    let Some((start_byte, _)) = indices.nth(start) else {
        return "";
    };
    let end_byte = indices
        .nth(end - start - 1)
        .map_or(text.len(), |(byte, _)| byte);
    &text[start_byte..end_byte]
}

impl TextBytes {
    pub(crate) fn retained_bytes(&self) -> u64 {
        use crate::foundation::arc_bytes;

        let storage = match &self.0.storage {
            TextStorage::Native(text) => arc_bytes(text.as_ref()),
            TextStorage::Backed(text) => {
                // An erased backing owner cannot report its capacity. Include the exposed
                // text and a reference-count header without materializing a native copy.
                size_of_val(text.as_ref()) as u64
                    + arc_bytes(*text.text.get())
                    + text.native.get().map_or(0, |native| {
                        size_of::<Arc<str>>() as u64 + arc_bytes(native.as_ref())
                    })
            }
            TextStorage::Prefixed(text) => {
                size_of_val(text.as_ref()) as u64
                    + text.text.capacity() as u64
                    + text.input.retained_bytes()
                    + text.native.get().map_or(0, |native| {
                        size_of::<Arc<str>>() as u64 + arc_bytes(native.as_ref())
                    })
            }
            TextStorage::WholeCharWindow(window) => {
                size_of_val(window.as_ref()) as u64
                    + window.0.retained_bytes()
                    + window.1.builder.capacity() as u64
            }
        };
        arc_bytes(self.0.as_ref()) + size_of_val(self.0.part_ends.as_ref()) as u64 + storage
    }

    pub(crate) fn whole_char_window(&self, source: CharWindowSource) -> Self {
        Self(Arc::new(SharedText {
            storage: TextStorage::WholeCharWindow(Box::new((self.clone(), source))),
            part_ends: Box::default(),
            digest: OnceLock::new(),
        }))
    }

    pub(crate) fn char_window_source(&self) -> Option<&CharWindowSource> {
        match &self.0.storage {
            TextStorage::WholeCharWindow(window) => Some(&window.1),
            _ => None,
        }
    }

    pub(crate) fn joined(bytes: String, part_ends: Vec<usize>) -> Self {
        Self(Arc::new(SharedText {
            storage: TextStorage::Native(Arc::from(bytes)),
            part_ends: part_ends.into(),
            digest: OnceLock::new(),
        }))
    }

    /// Keeps the owner's first UTF-8 view alive without copying its text.
    #[must_use]
    pub fn from_owner(owner: impl AsRef<str> + Send + Sync + 'static) -> Self {
        Self::backed(
            Yoke::attach_to_cart(Arc::new(owner), |owner| owner.as_ref()).erase_arc_cart(),
            None,
            None,
        )
    }

    /// Keeps the owner's UTF-8 view and its known code-point count.
    #[doc(hidden)]
    #[must_use]
    pub fn from_counted_owner(
        owner: impl AsRef<str> + Send + Sync + 'static,
        chars: usize,
    ) -> Self {
        Self::backed(
            Yoke::attach_to_cart(Arc::new(owner), |owner| owner.as_ref()).erase_arc_cart(),
            None,
            Some(chars),
        )
    }

    /// An exact host input and the UTF-8 view used by this scan.
    #[must_use]
    pub fn from_input(owner: impl AsRef<str> + Send + Sync + 'static, points: usize) -> Self {
        let owner = Arc::new(owner);
        let text =
            Yoke::attach_to_cart(Arc::clone(&owner), |owner| owner.as_ref()).erase_arc_cart();
        Self::backed(
            text,
            Some(TextSource {
                owner,
                points: 0..points,
                whole: true,
            }),
            None,
        )
    }

    fn backed(
        text: Yoke<&'static str, ErasedArcCart>,
        source: Option<TextSource>,
        chars: Option<usize>,
    ) -> Self {
        Self(Arc::new(SharedText {
            storage: TextStorage::Backed(Box::new(BackedText {
                text,
                native: OnceBox::new(),
                source,
                chars,
            })),
            part_ends: Box::default(),
            digest: OnceLock::new(),
        }))
    }

    /// The host input, and the point range when this text is a slice of it.
    #[must_use]
    pub fn input_source<T: Any>(&self) -> Option<(&T, Option<Range<usize>>)> {
        let TextStorage::Backed(text) = &self.0.storage else {
            return None;
        };
        let source = text.source.as_ref()?;
        Some((
            source.owner.downcast_ref()?,
            (!source.whole).then(|| source.points.clone()),
        ))
    }

    /// The input's known code-point length when it has already been read.
    #[must_use]
    pub fn input_points(&self) -> Option<usize> {
        match &self.0.storage {
            TextStorage::Backed(text) => Some(text.source.as_ref()?.points.len()),
            _ => None,
        }
    }

    /// A rendering with a short prefix and a verbatim input suffix. The rendered bytes
    /// still own the request key. The host may assemble them from its original string.
    pub(crate) fn with_prefix(text: String, input: Self) -> Self {
        let Some(prefix) = text.strip_suffix(&*input) else {
            return text.into();
        };
        if prefix.is_empty() {
            return input;
        }
        if prefix.len() > 64 {
            return text.into();
        }
        let prefix_bytes = prefix.len();
        Self(Arc::new(SharedText {
            storage: TextStorage::Prefixed(Box::new(PrefixedText {
                text,
                native: OnceBox::new(),
                prefix_bytes,
                input,
            })),
            part_ends: Box::default(),
            digest: OnceLock::new(),
        }))
    }

    /// The literal prefix and caller text of a rendering assembled at the host.
    #[must_use]
    pub fn prefixed_input(&self) -> Option<(&str, &Self)> {
        let TextStorage::Prefixed(text) = &self.0.storage else {
            return None;
        };
        Some((&text.text[..text.prefix_bytes], &text.input))
    }

    /// Preserve the input behind a contiguous slice with known byte and code-point ranges.
    pub(crate) fn input_slice(&self, bytes: Range<usize>, points: Range<usize>) -> Option<Self> {
        let TextStorage::Backed(text) = &self.0.storage else {
            return None;
        };
        let mut source = text.source.clone()?;
        if points.end > source.points.len() || points.start > points.end {
            return None;
        }
        self.get(bytes.clone())?;
        if bytes == (0..self.len()) {
            return Some(self.clone());
        }
        source.points = source.points.start + points.start..source.points.start + points.end;
        source.whole = false;
        Some(Self::backed(
            text.text.map_project_cloned(|text, _| &text[bytes]),
            Some(source),
            None,
        ))
    }

    pub(crate) fn char_count(&self) -> usize {
        if let TextStorage::WholeCharWindow(window) = &self.0.storage {
            return window.0.char_count();
        }
        if let TextStorage::Backed(text) = &self.0.storage
            && let Some(chars) = text
                .source
                .as_ref()
                .map(|source| source.points.len())
                .or(text.chars)
        {
            return chars;
        }
        if self.is_ascii() {
            self.len()
        } else {
            self.chars().count()
        }
    }

    /// The native allocation for consumers that need an `Arc<str>`.
    #[must_use]
    pub fn as_arc(&self) -> &Arc<str> {
        match &self.0.storage {
            TextStorage::Native(text) => text,
            TextStorage::Prefixed(text) => text
                .native
                .get_or_init(|| Box::new(Arc::from(text.text.as_str()))),
            TextStorage::Backed(text) => text
                .native
                .get_or_init(|| Box::new(Arc::from(*text.text.get()))),
            TextStorage::WholeCharWindow(window) => window.0.as_arc(),
        }
    }

    /// SHA-256 of the exact UTF-8 bytes.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        *self.digest_ref()
    }

    pub(crate) fn digest_ref(&self) -> &[u8; 32] {
        if let TextStorage::WholeCharWindow(window) = &self.0.storage {
            return window.0.digest_ref();
        }
        self.0.digest.get_or_init(|| {
            if self.0.part_ends.is_empty() {
                return text_digest(self);
            }
            let mut hash = KeyHasher::new();
            let bytes = self.as_bytes();
            let mut start = 0;
            for &end in &self.0.part_ends {
                hash.update(&bytes[start..end]);
                start = end;
            }
            hash.update(&bytes[start..]);
            hash.finish()
        })
    }
}

impl Deref for TextBytes {
    type Target = str;

    fn deref(&self) -> &str {
        match &self.0.storage {
            TextStorage::Native(text) => text,
            TextStorage::Prefixed(text) => &text.text,
            TextStorage::Backed(text) => text.text.get(),
            TextStorage::WholeCharWindow(window) => &window.0,
        }
    }
}

impl Borrow<str> for TextBytes {
    fn borrow(&self) -> &str {
        self
    }
}

impl std::fmt::Debug for TextBytes {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&**self, out)
    }
}

impl std::fmt::Display for TextBytes {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.write_str(self)
    }
}

impl PartialEq for TextBytes {
    fn eq(&self, other: &Self) -> bool {
        let left: &str = self;
        let right: &str = other;
        std::ptr::eq(left, right) || left == right
    }
}

impl Eq for TextBytes {}

impl Hash for TextBytes {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (**self).hash(state);
    }
}

impl From<Arc<str>> for TextBytes {
    fn from(bytes: Arc<str>) -> Self {
        Self(Arc::new(SharedText {
            storage: TextStorage::Native(bytes),
            part_ends: Box::default(),
            digest: OnceLock::new(),
        }))
    }
}

impl From<String> for TextBytes {
    fn from(bytes: String) -> Self {
        Self::from(Arc::<str>::from(bytes))
    }
}

impl From<&str> for TextBytes {
    fn from(bytes: &str) -> Self {
        Self::from(Arc::<str>::from(bytes))
    }
}
