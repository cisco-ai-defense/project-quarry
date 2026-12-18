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

//! The cover proof of the fit checks (S-E-44): a block counts at least the fewest pieces that
//! spell it, each piece a vocabulary string or one unit (a code point, or a byte on a
//! byte-level tokenizer). It holds on the tokenizers whose every token spells its range: a BPE
//! model without a subword prefix or suffix, a normalizer that replaces one character by one,
//! pre-tokenizers that only split, every unit landing in some token, and added tokens that
//! strip nothing. Every encoding of the block is then such a spelling, and the bound is the
//! fewest of them. Blocks of one cut differ only where its candidates end, so a block is
//! spelled again only past what it shares with the cut's previous block.

use serde_json::Value as Json;
use std::collections::HashMap;
use std::sync::Arc;
use tokenizers::Model;

use super::tokenizer::Parts;
use crate::foundation::process::PerProcess;

/// A tokenizer's cover: how its model spells text, and its vocabulary as a trie, built when a
/// cover is first read in a process generation, so a forked child that inherits the tokenizer
/// never waits on a build a parent thread had in progress (S-H-35).
pub(crate) struct Cover {
    /// The normalizer's replacements, in order.
    replacements: Vec<(char, char)>,
    /// Whether the model spells bytes in GPT-2's byte alphabet.
    byte_level: bool,
    /// The normalizer removes the literal separator before the pre-tokenizer sees it.
    ascii_seams: bool,
    trie: PerProcess<Option<Trie>>,
}

/// The normalizer's replacements, in order, when it only replaces one character by one.
fn replacements(normalizer: Option<&Json>) -> Option<Vec<(char, char)>> {
    let Some(normalizer) = normalizer else {
        return Some(Vec::new());
    };
    let single = |v: &Json| {
        let mut chars = v.as_str()?.chars();
        let c = chars.next()?;
        chars.next().is_none().then_some(c)
    };
    match normalizer["type"].as_str() {
        Some("Replace") => Some(vec![(
            single(&normalizer["pattern"]["String"])?,
            single(&normalizer["content"])?,
        )]),
        Some("Sequence") => {
            let mut all = Vec::new();
            for part in normalizer["normalizers"].as_array()? {
                all.extend(replacements(Some(part))?);
            }
            Some(all)
        }
        _ => None,
    }
}

/// Whether a pre-tokenizer only splits, adding and dropping nothing, and whether it is
/// byte-level.
fn only_splits(pre: &Json) -> Option<bool> {
    match pre["type"].as_str() {
        Some("Split") => (pre["behavior"] != "Removed").then_some(false),
        Some("ByteLevel") => (pre["add_prefix_space"] != true).then_some(true),
        Some("Sequence") => {
            let mut byte_level = false;
            for part in pre["pretokenizers"].as_array()? {
                byte_level |= only_splits(part)?;
            }
            Some(byte_level)
        }
        _ => None,
    }
}

impl Cover {
    /// The cover of a tokenizer whose width W is proved (so every unit lands in a token), when
    /// its tokens spell their ranges. `parts` are the tokenizer's serialized model, normalizer
    /// and pre-tokenizer.
    pub(crate) fn derive(
        tokenizer: &tokenizers::Tokenizer,
        parts: &Parts,
        width: Option<usize>,
    ) -> Option<Cover> {
        width?;
        let model = &parts.model;
        let affix = |v: &Json| v.as_str().is_some_and(|s| !s.is_empty());
        if model["type"] != "BPE"
            || affix(&model["continuing_subword_prefix"])
            || affix(&model["end_of_word_suffix"])
        {
            return None;
        }
        if tokenizer
            .get_added_tokens_decoder()
            .values()
            .any(|t| t.lstrip || t.rstrip)
        {
            return None;
        }
        let replacements = replacements(parts.normalizer.as_ref())?;
        let byte_level = match &parts.pre {
            None => false,
            Some(pre) => only_splits(pre)?,
        };
        // A byte-level model spells the normalized text's bytes, whose positions are the
        // text's only when nothing is replaced.
        if byte_level && !replacements.is_empty() {
            return None;
        }
        let ascii_seams = matches!(replacements.as_slice(), [(from, to)]
        if from != to
            && parts.pre.as_ref().is_some_and(|pre| {
                pre["type"] == "Split"
                    && pre["invert"] == false
                    && pre["pattern"]["String"].as_str().is_some_and(|s| s.starts_with(*from) && s.chars().count() == 1)
            }))
            && model["dropout"].is_null()
            && model["ignore_merges"] != true;
        Some(Cover {
            replacements,
            byte_level,
            ascii_seams,
            trie: PerProcess::new(),
        })
    }

    fn map(&self, c: char) -> char {
        self.replacements
            .iter()
            .fold(c, |c, &(from, to)| if c == from { to } else { c })
    }

    /// The replacement that leaves no literal pre-tokenizer separators.
    pub(super) fn removed_separator(&self) -> Option<(char, char)> {
        self.ascii_seams.then(|| self.replacements[0])
    }

    /// How the model spells `text`, unit by unit.
    fn spelled(&self, text: &str) -> String {
        if self.byte_level {
            text.bytes()
                .map(super::tokenizer::byte_level_char)
                .collect()
        } else {
            text.chars().map(|c| self.map(c)).collect()
        }
    }

    /// The vocabulary trie: every vocabulary string, and every added token as written and as
    /// the model spells it (an added token is matched before normalizing, or after). None
    /// when its nodes do not fit 32-bit indices.
    fn trie(&self, tokenizer: &tokenizers::Tokenizer) -> Option<&Trie> {
        self.trie
            .get(|| {
                let vocab = tokenizer.get_model().get_vocab();
                let added = tokenizer.get_added_vocabulary();
                let added_by_id = added.get_added_tokens_decoder();
                let seams = self.seams_from_vocab(tokenizer, &vocab);
                let mut strings: Vec<String> = vocab.into_keys().collect();
                strings.extend(added.get_vocab().keys().cloned());
                for token in added_by_id.values() {
                    strings.push(self.spelled(&token.content));
                    strings.push(token.content.clone());
                }
                Trie::new(strings, seams)
            })
            .as_ref()
    }

    /// The small seam table for fitting host request texts without building the count trie.
    pub(super) fn seams_from_vocab(
        &self,
        tokenizer: &tokenizers::Tokenizer,
        vocab: &HashMap<String, u32>,
    ) -> Option<Arc<CandidateSeams>> {
        if !self.ascii_seams {
            return None;
        }
        let added = tokenizer.get_added_vocabulary();
        let by_id = added.get_added_tokens_decoder();
        // A merge uses IDs. Aliases for an ID could give it a different spelling from the
        // text it consumes. The added-token flags must describe every recognized spelling.
        if added.get_vocab().len() != by_id.len()
            || !added.get_vocab().iter().all(|(spelling, id)| {
                by_id
                    .get(id)
                    .is_some_and(|token| token.content == *spelling)
            })
        {
            return None;
        }
        let mut ids: Vec<_> = vocab.values().copied().collect();
        ids.sort_unstable();
        if ids.windows(2).any(|pair| pair[0] == pair[1]) {
            return None;
        }
        let stable = (0u8..128).fold(0u128, |mask, byte| {
            let c = char::from(byte);
            let mut utf8 = [0; 4];
            let text: &str = c.encode_utf8(&mut utf8);
            if self.map(c) == c && vocab.contains_key(text) {
                mask | (1 << byte)
            } else {
                mask
            }
        });
        let normalized: Vec<_> = by_id
            .values()
            .map(|token| self.spelled(&token.content))
            .collect();
        let spellings = vocab
            .keys()
            .chain(added.get_vocab().keys())
            .chain(by_id.values().map(|token| &token.content))
            .chain(&normalized);
        Some(CandidateSeams::new(spellings, stable))
    }

    pub(super) fn candidate_seams(
        &self,
        tokenizer: &tokenizers::Tokenizer,
    ) -> Option<&Arc<CandidateSeams>> {
        if !self.ascii_seams {
            return None;
        }
        self.trie(tokenizer)?.seams.as_ref()
    }

    /// The fewest pieces that spell `block`, a count no encoding of it undercuts. It is
    /// spelled from the end where it shares more of its end than of its start with the memo's
    /// block, else from the start, and again only past what it shares when the memo holds
    /// that direction. None when the vocabulary has no trie.
    pub(crate) fn bound(
        &self,
        tokenizer: &tokenizers::Tokenizer,
        block: &str,
        memo: &mut CoverMemo,
    ) -> Option<usize> {
        let trie = self.trie(tokenizer)?;
        let n = block.len();
        let old = memo.text.as_bytes();
        let boundary = |at: usize| self.byte_level || block.is_char_boundary(at);
        let mut prefix = shared(old, block.as_bytes(), false);
        while !boundary(prefix) {
            prefix -= 1;
        }
        let mut suffix = shared(old, block.as_bytes(), true);
        while !boundary(n - suffix) {
            suffix -= 1;
        }
        let fewest = if prefix > suffix {
            let reused = if memo.forward.is_empty() { 0 } else { prefix };
            memo.backward.clear();
            self.forward(trie, block, reused, &mut memo.forward)
        } else {
            let reused = if memo.backward.is_empty() { 0 } else { suffix };
            memo.forward.clear();
            self.backward(trie, block, reused, &mut memo.backward)
        };
        memo.text.clear();
        memo.text.push_str(block);
        Some(fewest as usize)
    }

    /// Each byte where a piece starting at byte `at` can end, in order: the end of its first
    /// unit, a piece whether or not the vocabulary spells it, then the end of each longer
    /// vocabulary string spelled from `at`.
    fn each_end(&self, trie: &Trie, block: &str, at: usize, mut found: impl FnMut(usize)) {
        let mut node = 0u32;
        // Whether the walk goes on past the unit `c`, which ends at byte `end`.
        let mut step = |c: char, end: usize, first: bool| {
            let child = trie.child(node, c);
            if first || child.is_some_and(|child| trie.terminal[child as usize]) {
                found(end);
            }
            if let Some(child) = child {
                node = child;
            }
            child.is_some()
        };
        if self.byte_level {
            for (i, b) in block.as_bytes()[at..].iter().enumerate() {
                if !step(super::tokenizer::byte_level_char(*b), at + i + 1, i == 0) {
                    break;
                }
            }
        } else {
            let mut end = at;
            for (i, c) in block[at..].chars().enumerate() {
                end += c.len_utf8();
                if !step(self.map(c), end, i == 0) {
                    break;
                }
            }
        }
    }

    /// The fewest pieces from the start: `fewest[i]` spells the bytes before `i`; entries up
    /// to `reused` are kept from the memo's block, which shares them.
    fn forward(&self, trie: &Trie, block: &str, reused: usize, fewest: &mut Vec<u32>) -> u32 {
        let n = block.len();
        fewest.truncate(reused + 1);
        fewest.resize(n + 1, u32::MAX);
        fewest[0] = 0;
        // A piece that starts before `reused` can end past it: the longest spans `depth` units
        // of at most 4 bytes.
        let mut at = reused.saturating_sub(4 * trie.depth);
        while !(self.byte_level || block.is_char_boundary(at)) {
            at -= 1;
        }
        while at < n {
            let here = fewest[at];
            let mut next = None;
            self.each_end(trie, block, at, |end| {
                next.get_or_insert(end);
                if end > reused {
                    fewest[end] = fewest[end].min(here.saturating_add(1));
                }
            });
            at = next.unwrap_or(n);
        }
        fewest[n]
    }

    /// The fewest pieces from the end: `fewest[k]` spells the last `k` bytes; entries up to
    /// `reused` are kept from the memo's block, which shares them.
    fn backward(&self, trie: &Trie, block: &str, reused: usize, fewest: &mut Vec<u32>) -> u32 {
        let n = block.len();
        fewest.truncate(reused + 1);
        fewest.resize(n + 1, u32::MAX);
        fewest[0] = 0;
        let mut at = n - reused;
        while at > 0 {
            at -= 1;
            if !(self.byte_level || block.is_char_boundary(at)) {
                continue;
            }
            let mut least = u32::MAX;
            self.each_end(trie, block, at, |end| {
                least = least.min(fewest[n - end].saturating_add(1));
            });
            fewest[n - at] = least;
        }
        fewest[n]
    }
}

/// A seam between two unchanged, known ASCII symbols. If neither vocabulary strings nor
/// added tokens contain their adjacent pair, no merge or added-token match can cross it.
/// Known symbols also stop fused unknowns. The normalizer replaces the pre-tokenizer's
/// separator, so pre-tokenization does not affect either side.
#[derive(Debug, PartialEq)]
pub(crate) struct CandidateSeams([u128; 128]);

impl CandidateSeams {
    fn new<'s>(strings: impl Iterator<Item = &'s String>, stable: u128) -> Arc<Self> {
        let mut pairs = [0; 128];
        for (left, rights) in pairs.iter_mut().enumerate() {
            if (1 << left) & stable != 0 {
                *rights = stable;
            }
        }
        for pair in strings.flat_map(|s| s.as_bytes().windows(2)) {
            if pair.is_ascii() {
                pairs[usize::from(pair[0])] &= !(1 << pair[1]);
            }
        }
        Arc::new(Self(pairs))
    }

    pub(super) fn find(&self, text: &str, keep_start: bool) -> Option<usize> {
        let mut candidates = text.as_bytes().windows(2).enumerate();
        let seam = |(index, pair): (usize, &[u8])| {
            (pair.is_ascii() && (self.0[usize::from(pair[0])] & (1 << pair[1])) != 0)
                .then_some(index + 1)
        };
        if keep_start {
            candidates.rev().find_map(seam)
        } else {
            candidates.find_map(seam)
        }
    }

    /// `cap` seams separate at least `cap + 1` tokens: no token can cross a seam,
    /// including a fused unknown, and each resulting run contains a known symbol.
    pub(super) fn exceeds(&self, text: &str, cap: usize) -> bool {
        let mut left = cap.max(1);
        for pair in text.as_bytes().windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if (a | b) < 128 && self.0[usize::from(a)] & (1 << b) != 0 {
                left -= 1;
                if left == 0 {
                    return true;
                }
            }
        }
        false
    }

    /// Divide a normalized model run into independent blocks for the original BPE model.
    pub(super) fn blocks<'a>(
        &'a self,
        mut rest: &'a str,
        target: usize,
    ) -> impl Iterator<Item = &'a str> {
        std::iter::from_fn(move || {
            if rest.is_empty() {
                return None;
            }
            let end = if rest.len() > 2 * target {
                let start = rest.ceil_char_boundary(target);
                self.find(&rest[start..], false)
                    .map_or(rest.len(), |at| start + at)
            } else {
                rest.len()
            };
            let (block, next) = rest.split_at(end);
            rest = next;
            Some(block)
        })
    }
}

/// How many bytes `a` and `b` share at their start, or at their end with `from_end`: compared
/// 64 bytes at a time while they agree, then byte by byte.
fn shared(a: &[u8], b: &[u8], from_end: bool) -> usize {
    let n = a.len().min(b.len());
    let (a, b) = if from_end {
        (&a[a.len() - n..], &b[b.len() - n..])
    } else {
        (&a[..n], &b[..n])
    };
    let mut same = 0;
    if from_end {
        while same + 64 <= n && a[n - same - 64..n - same] == b[n - same - 64..n - same] {
            same += 64;
        }
        same + a[..n - same]
            .iter()
            .rev()
            .zip(b[..n - same].iter().rev())
            .take_while(|(x, y)| x == y)
            .count()
    } else {
        while same + 64 <= n && a[same..same + 64] == b[same..same + 64] {
            same += 64;
        }
        same + a[same..]
            .iter()
            .zip(&b[same..])
            .take_while(|(x, y)| x == y)
            .count()
    }
}

/// What the cover proof keeps between the blocks of one cut: the tokenizer that filled it, the
/// last block spelled and its fewest pieces from the start (`forward[i]`, the bytes before
/// `i`) or from the end (`backward[k]`, the last `k` bytes), the other left empty.
#[derive(Debug, Default)]
pub struct CoverMemo {
    /// The `tokenizer.json` digest of the tokenizer whose vocabulary filled it.
    owner: Option<[u8; 32]>,
    text: String,
    forward: Vec<u32>,
    backward: Vec<u32>,
}

impl CoverMemo {
    /// Empties the memo when a tokenizer other than `owner` filled it, so no entry spelled
    /// with another vocabulary is reused.
    pub(crate) fn claim(&mut self, owner: [u8; 32]) {
        if self.owner != Some(owner) {
            *self = CoverMemo {
                owner: Some(owner),
                ..CoverMemo::default()
            };
        }
    }
}

/// A trie of strings: node 0 is the root, the children of a node are consecutive nodes in
/// label order.
struct Trie {
    labels: Vec<char>,
    first: Vec<u32>,
    count: Vec<u32>,
    terminal: Vec<bool>,
    /// The longest string, in units.
    depth: usize,
    seams: Option<Arc<CandidateSeams>>,
}

impl Trie {
    /// The trie of `strings`; None when its nodes do not fit 32-bit indices.
    fn new(mut strings: Vec<String>, seams: Option<Arc<CandidateSeams>>) -> Option<Trie> {
        strings.retain(|s| !s.is_empty());
        // Byte order is code-point order.
        strings.sort_unstable();
        strings.dedup();
        let depth = strings.iter().map(|s| s.chars().count()).max().unwrap_or(0);
        let mut trie = Trie {
            labels: vec!['\0'],
            first: Vec::new(),
            count: Vec::new(),
            terminal: Vec::new(),
            depth,
            seams,
        };
        // Breadth first, each node a range of the sorted strings sharing its prefix, which
        // ends at the same byte in all of them, so a node's children are numbered together.
        let mut ranges = vec![(0usize, strings.len(), 0usize)];
        let mut node = 0;
        let next = |s: &str, at: usize| s[at..].chars().next().unwrap_or('\0');
        while node < ranges.len() {
            let (low, high, at) = ranges[node];
            let ends_here = low < high && strings[low].len() == at;
            trie.terminal.push(ends_here);
            trie.first.push(u32::try_from(ranges.len()).ok()?);
            let mut i = low + usize::from(ends_here);
            while i < high {
                let c = next(&strings[i], at);
                let mut j = i + 1;
                while j < high && next(&strings[j], at) == c {
                    j += 1;
                }
                trie.labels.push(c);
                ranges.push((i, j, at + c.len_utf8()));
                i = j;
            }
            trie.count
                .push(u32::try_from(ranges.len()).ok()? - trie.first[node]);
            node += 1;
        }
        Some(trie)
    }

    /// The child of `node` labelled `c`. Every node index fits 32 bits, as `new` checked.
    fn child(&self, node: u32, c: char) -> Option<u32> {
        let first = self.first[node as usize] as usize;
        let labels = &self.labels[first..first + self.count[node as usize] as usize];
        let index = first + labels.binary_search(&c).ok()?;
        u32::try_from(index).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cover(strings: &[&str]) -> (Cover, Trie) {
        let cover = Cover {
            replacements: vec![(' ', '\u{2581}')],
            byte_level: false,
            ascii_seams: false,
            trie: PerProcess::new(),
        };
        let trie =
            Trie::new(strings.iter().map(|s| (*s).to_owned()).collect(), None).expect("a trie");
        (cover, trie)
    }

    #[test]
    fn the_fewest_pieces_from_either_end_agree_and_reuse_what_blocks_share() {
        let (cover, trie) = cover(&["ab", "abc", "bcd", "\u{2581}a", "é"]);
        let fewest = |text: &str| {
            let (mut f, mut b) = (Vec::new(), Vec::new());
            let forward = cover.forward(&trie, text, 0, &mut f);
            let backward = cover.backward(&trie, text, 0, &mut b);
            assert_eq!(forward, backward, "{text}");
            forward
        };
        assert_eq!(fewest("abcd"), 2);
        assert_eq!(fewest(" abcé"), 3);
        assert_eq!(fewest("xyz"), 3);
        assert_eq!(fewest(""), 0);
        // Reusing a shared start or end gives what a fresh spelling gives.
        let texts = [
            "abcd abc",
            "xabcd abc",
            "abcd abcd",
            "abcd ab",
            "é abcd abc",
        ];
        for first in texts {
            for second in texts {
                let mut forward = Vec::new();
                cover.forward(&trie, first, 0, &mut forward);
                let prefix = first
                    .bytes()
                    .zip(second.bytes())
                    .take_while(|(a, b)| a == b)
                    .count();
                let mut prefix = prefix.min(second.len());
                while !second.is_char_boundary(prefix) {
                    prefix -= 1;
                }
                assert_eq!(
                    cover.forward(&trie, second, prefix, &mut forward),
                    fewest(second)
                );
                let mut backward = Vec::new();
                cover.backward(&trie, first, 0, &mut backward);
                let mut suffix = first
                    .bytes()
                    .rev()
                    .zip(second.bytes().rev())
                    .take_while(|(a, b)| a == b)
                    .count();
                while !second.is_char_boundary(second.len() - suffix) {
                    suffix -= 1;
                }
                assert_eq!(
                    cover.backward(&trie, second, suffix, &mut backward),
                    fewest(second)
                );
            }
        }
    }
}
