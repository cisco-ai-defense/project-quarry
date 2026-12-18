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

//! A declared local tokenizer (S-E-38 to S-E-40): a Hugging Face `tokenizer.json` with its
//! chat template, loaded once per file and shared by every alias that declares it, with the
//! seam check of Python's `_count_boundaries`, the width W of the fit checks' width proof and
//! the cover of their cover proof, and counts cached per rendered block.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(feature = "fakes")]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, Ordering};

use aho_corasick::{AhoCorasick, AhoCorasickKind, MatchKind};
use minijinja::value::{Value, ValueKind};
use serde::de::{IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::Value as Json;
use sha2::{Digest, Sha256};
use tokenizers::Model as _;
use tokenizers::models::ModelWrapper;
use tokenizers::processors::PostProcessorWrapper;

mod model;

use super::answered::Answers;
use super::cache::{self, Slot};
use super::cover::{CandidateSeams, Cover, CoverMemo};
use super::{TokenError, waited};
use crate::foundation::key_hash::text_digest;
use crate::foundation::once::OnceMap;
use crate::foundation::once::Unfilled;
use crate::foundation::process::PerProcess;
use crate::services::stop::StopView;
use crate::template::ChatTemplate;

/// One token encoding of a text: the IDs with the special tokens the tokenizer adds, and each
/// token's code-point range, `(0, 0)` for an added special token (S-E-39).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoding {
    /// Token IDs.
    pub ids: Vec<u32>,
    /// Code-point ranges.
    pub offsets: Vec<(usize, usize)>,
}

/// One-to-one normalization of a flat BPE sequence and its constant template tokens.
struct FlatBpe {
    replacement: (char, char),
    prefix: Vec<u32>,
    suffix: Vec<u32>,
}

enum FlatChunk<'a> {
    Specials(&'a [u32]),
    Marker(u32, &'a str),
    Model(&'a str, Vec<tokenizers::Token>),
}

impl FlatBpe {
    fn new(tokenizer: &tokenizers::Tokenizer, replacement: (char, char)) -> Option<Self> {
        const MAX_TEMPLATE_EDGE: usize = 32;
        let mut prefix = Vec::new();
        let mut suffix = Vec::new();
        if let Some(processor) = tokenizer.get_post_processor() {
            let processor = serde_json::to_value(processor).ok()?;
            let mut output = &mut prefix;
            // The seam proof requires one A. Read the template's literal tokens without
            // invoking a processor that may refer to an undefined special token.
            for part in processor["single"].as_array()? {
                if part["Sequence"]["id"] == "A" {
                    output = &mut suffix;
                } else {
                    let name = part["SpecialToken"]["id"].as_str()?;
                    let token = &processor["special_tokens"][name];
                    let ids = token["ids"].as_array()?;
                    // Leave large expansions to the processor when an encode uses them.
                    if ids.len() > MAX_TEMPLATE_EDGE - output.len()
                        || ids.len() != token["tokens"].as_array()?.len()
                    {
                        return None;
                    }
                    for id in ids {
                        output.push(u32::try_from(id.as_u64()?).ok()?);
                    }
                }
            }
        }
        Some(Self {
            replacement,
            prefix,
            suffix,
        })
    }
}

/// An immutable, SHA-pinned tokenizer used for counts and encodings of individual texts.
#[derive(Clone, Debug)]
pub(crate) struct PinnedTokenizer(pub(crate) Arc<LocalTokenizer>);

impl PartialEq for PinnedTokenizer {
    fn eq(&self, other: &Self) -> bool {
        self.0.identity == other.0.identity
    }
}

#[derive(Clone, Copy)]
enum FileMode {
    Local,
    Pinned,
}

/// The character offsets of a byte encoding. An offset falls in its containing code
/// point. The endpoint after the last byte falls one code point after that byte.
fn character_offsets(text: &str, offsets: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let ascii = text.is_ascii();
    let mut points = Vec::new();
    if !ascii {
        points.reserve_exact(text.len());
        for (index, character) in text.chars().enumerate() {
            points.extend(std::iter::repeat_n(index, character.len_utf8()));
        }
    }
    let point = |byte| {
        if ascii {
            (byte < text.len()).then_some(byte)
        } else {
            points.get(byte).copied()
        }
    };
    offsets
        .iter()
        .map(|&(start, end)| {
            let Some(first) = point(start) else {
                return (start, end);
            };
            let last = point(end).unwrap_or_else(|| point(end - 1).map_or(first + 2, |at| at + 1));
            (first, last)
        })
        .collect()
}

/// Translate ordered model-byte ranges through a one-to-one normalizer. Bytes of a
/// fallback token inside a multibyte scalar cover the whole original code point.
fn append_flat_encoding(
    text: &str,
    tokens: Vec<tokenizers::Token>,
    origin: usize,
    encoding: &mut Encoding,
) -> usize {
    encoding.ids.reserve(tokens.len());
    encoding.offsets.reserve(tokens.len());
    if text.is_ascii() {
        for token in tokens {
            let (first, past) = token.offsets;
            encoding.ids.push(token.id);
            encoding.offsets.push((origin + first, origin + past));
        }
        return text.len();
    }
    // The BPE model's byte ranges are disjoint and ordered. A byte fallback can place
    // successive bytes in the same code point, so the character cursor can stay still.
    let (mut at, mut position) = (0, 0);
    let mut point = |byte| {
        let byte = text.floor_char_boundary(byte);
        position += text[at..byte].chars().count();
        at = byte;
        position
    };
    for token in tokens {
        let (first, past) = token.offsets;
        encoding.ids.push(token.id);
        encoding
            .offsets
            .push((origin + point(first), origin + point(past - 1) + 1));
    }
    point(text.len())
}

/// A tokenizer: a declared local tokenizer file, or the counts and encodings that calls of the
/// alias make (the host's or an application adapter's, S-E-38), read from what they answered.
pub struct LocalTokenizer {
    source: String,
    digest: [u8; 32],
    identity: [u8; 32],
    engine: Engine,
    template: Option<ChatTemplate>,
    seam: Option<AhoCorasick>,
    width: Option<usize>,
    cover: Option<Cover>,
    pub(super) pinned_seams: Option<Arc<CandidateSeams>>,
    flat: Option<FlatBpe>,
    word_floor: bool,
    counts_code_points: bool,
    /// The texts encoded and their bytes, for the tests' and benchmarks' encode counts.
    #[cfg(feature = "fakes")]
    encoded: [AtomicU64; 2],
}

/// What encodes and counts.
enum Engine {
    /// The tokenizer file, here.
    Local(Box<tokenizers::Tokenizer>),
    /// Calls of the alias: what they answered so far.
    Calls(Arc<Answers>),
}

/// The parts of a tokenizer the load-time proofs read (the seam check, the width W and the
/// cover): the model's settings, and the normalizer and pre-tokenizer as the crate writes them.
pub(super) struct Parts {
    pub(super) model: Json,
    pub(super) normalizer: Option<Json>,
    pub(super) pre: Option<Json>,
}

impl Parts {
    /// None when a part does not serialize, which leaves every proof off. The model is its
    /// type and BPE settings, the fields the crate writes before the vocabulary, built here:
    /// the crate writes a `WordPiece`, `WordLevel` or `BPE` vocabulary by walking every id up
    /// to the largest, so one id far past the vocabulary's size (666,666,666 in a three-token
    /// file) would cost gigabytes and minutes, and the proofs read neither vocabulary nor
    /// merges from it.
    fn of(tokenizer: &tokenizers::Tokenizer) -> Option<Parts> {
        let model = match tokenizer.get_model() {
            ModelWrapper::BPE(bpe) => serde_json::json!({
                "type": "BPE",
                "dropout": bpe.dropout,
                "unk_token": bpe.unk_token,
                "continuing_subword_prefix": bpe.continuing_subword_prefix,
                "end_of_word_suffix": bpe.end_of_word_suffix,
                "fuse_unk": bpe.fuse_unk,
                "byte_fallback": bpe.byte_fallback,
                "ignore_merges": bpe.ignore_merges,
            }),
            ModelWrapper::WordPiece(_) => serde_json::json!({"type": "WordPiece"}),
            ModelWrapper::WordLevel(_) => serde_json::json!({"type": "WordLevel"}),
            ModelWrapper::Unigram(_) => serde_json::json!({"type": "Unigram"}),
        };
        Some(Parts {
            model,
            normalizer: tokenizer
                .get_normalizer()
                .map(serde_json::to_value)
                .transpose()
                .ok()?,
            pre: tokenizer
                .get_pre_tokenizer()
                .map(serde_json::to_value)
                .transpose()
                .ok()?,
        })
    }
}

impl std::fmt::Debug for LocalTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalTokenizer")
            .field("source", &self.source)
            .field("seam", &self.seam.is_some())
            .field("width", &self.width)
            .field("cover", &self.cover.is_some())
            .finish_non_exhaustive()
    }
}

/// The Hugging Face cache's hub directory: `HF_HUB_CACHE`, else `HF_HOME/hub`, else
/// `~/.cache/huggingface/hub`. Tokenizers are read from it or from local paths only; nothing
/// is downloaded.
fn hub_cache() -> PathBuf {
    if let Some(path) = std::env::var_os("HF_HUB_CACHE") {
        return PathBuf::from(path);
    }
    if let Some(home) = std::env::var_os("HF_HOME") {
        return PathBuf::from(home).join("hub");
    }
    let home = std::env::var_os("HOME").map_or_else(PathBuf::new, PathBuf::from);
    home.join(".cache/huggingface/hub")
}

/// The directory a tokenizer is read from: a local `tokenizer.json`, a directory holding one,
/// or a Hub repository's cached snapshot at `revision` (a commit, or a branch or tag the
/// cache's `refs` name; the default branch when None).
fn files(model: &str, revision: Option<&str>) -> Result<(PathBuf, PathBuf), String> {
    let path = crate::config::expand_user(model);
    if path.exists() {
        if revision.is_some() {
            return Err(format!(
                "revision names a Hub revision, but model is the local path {model}"
            ));
        }
        let tokenizer = if path.is_dir() {
            path.join("tokenizer.json")
        } else {
            path.clone()
        };
        if !tokenizer.is_file() {
            return Err(format!("model {model} holds no tokenizer.json"));
        }
        let directory = tokenizer
            .parent()
            .map_or_else(PathBuf::new, Path::to_path_buf);
        return Ok((tokenizer, directory));
    }
    let repository = hub_cache().join(format!("models--{}", model.replace('/', "--")));
    let revision = revision.unwrap_or("main");
    let commit = if revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()) {
        revision.to_owned()
    } else {
        std::fs::read_to_string(repository.join("refs").join(revision))
            .map(|text| text.trim().to_owned())
            .map_err(|_| {
                format!(
                    "model {model} is neither a local tokenizer nor a Hub repository cached at \
                     revision {revision}"
                )
            })?
    };
    let directory = repository.join("snapshots").join(&commit);
    let tokenizer = directory.join("tokenizer.json");
    if !tokenizer.is_file() {
        return Err(format!(
            "model {model} is neither a local tokenizer nor a Hub repository cached at revision \
             {revision}"
        ));
    }
    Ok((tokenizer, directory))
}

/// The parts a tokenizer file must validate before the dependency reads it.
#[derive(serde::Deserialize)]
struct CheckedFile<'a> {
    #[serde(borrow)]
    model: Option<CheckedModel<'a>>,
    /// Read only so that a decoder the JSON reader refuses (invalid UTF-8, a lone surrogate,
    /// a number past `f64`'s range, nesting past its depth limit) refuses the file: the
    /// crate's decoder reader panics on any such error (`decoders/mod.rs`, `expect`).
    #[serde(default, rename = "decoder")]
    _decoder: Option<Json>,
}

#[derive(serde::Deserialize)]
struct CheckedModel<'a> {
    #[serde(borrow, default)]
    vocab: VocabKeys<'a>,
    #[serde(borrow, default)]
    merges: Option<Vec<Merge<'a>>>,
    #[serde(default)]
    continuing_subword_prefix: Option<String>,
}

/// A string of the file, borrowed when it holds no escape.
#[derive(serde::Deserialize)]
struct Text<'a>(#[serde(borrow)] Cow<'a, str>);

/// The keys of a vocabulary object. A Unigram list is validated one token at a time.
#[derive(Default)]
struct VocabKeys<'a>(Option<HashSet<Cow<'a, str>>>);

// Each decoded byte adds a node to the Unigram trie. The dependency clones and drops
// its nodes recursively, so bound the trie depth before constructing it.
const MAX_UNIGRAM_TRIE_DEPTH: usize = 1024;

impl<'de: 'a, 'a> serde::Deserialize<'de> for VocabKeys<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Keys<'a>(std::marker::PhantomData<&'a ()>);
        impl<'de: 'a, 'a> Visitor<'de> for Keys<'a> {
            type Value = VocabKeys<'a>;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a vocabulary")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut keys = HashSet::new();
                while let Some(Text(key)) = map.next_key()? {
                    map.next_value::<IgnoredAny>()?;
                    keys.insert(key);
                }
                Ok(VocabKeys(Some(keys)))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while let Some((Text(token), _)) = seq.next_element::<(Text<'a>, IgnoredAny)>()? {
                    if token.len() > MAX_UNIGRAM_TRIE_DEPTH {
                        return Err(serde::de::Error::custom(format_args!(
                            "Unigram trie depth exceeds {MAX_UNIGRAM_TRIE_DEPTH} bytes"
                        )));
                    }
                }
                Ok(VocabKeys(None))
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                Ok(VocabKeys(None))
            }
        }
        deserializer.deserialize_any(Keys(std::marker::PhantomData))
    }
}

/// One merge as the builder reads it: two tokens, or the legacy line `"a b"`; anything else is
/// the builder's own error.
enum Merge<'a> {
    Pair(Cow<'a, str>, Cow<'a, str>),
    Line(Cow<'a, str>),
    Other,
}

impl<'de: 'a, 'a> serde::Deserialize<'de> for Merge<'a> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct One<'a>(std::marker::PhantomData<&'a ()>);
        impl<'de: 'a, 'a> Visitor<'de> for One<'a> {
            type Value = Merge<'a>;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a merge")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let a = seq.next_element::<Text<'a>>()?;
                let b = seq.next_element::<Text<'a>>()?;
                let more = seq.next_element::<IgnoredAny>()?.is_some();
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(match (a, b, more) {
                    (Some(Text(a)), Some(Text(b)), false) => Merge::Pair(a, b),
                    _ => Merge::Other,
                })
            }
            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                line: &'de str,
            ) -> Result<Self::Value, E> {
                Ok(Merge::Line(Cow::Borrowed(line)))
            }
            fn visit_str<E: serde::de::Error>(self, line: &str) -> Result<Self::Value, E> {
                Ok(Merge::Line(Cow::Owned(line.to_owned())))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(Merge::Other)
            }
            fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(Merge::Other)
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(Merge::Other)
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(Merge::Other)
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(Merge::Other)
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                Ok(Merge::Other)
            }
        }
        deserializer.deserialize_any(One(std::marker::PhantomData))
    }
}

/// Validate the file's merges before the BPE builder reads them. Return whether the file
/// explicitly defines an empty merge table.
///
/// The builder (tokenizers 0.23.2, `models/bpe/model.rs`) copies each merge of two known
/// tokens into a buffer as long as the longest vocabulary entry, dropping
/// `continuing_subword_prefix`'s length from the second: a second token shorter than the
/// prefix, or a merge longer than the buffer, panics, and a prefix length that ends inside
/// a character of the second token makes an invalid `str`. A merge naming an unknown token
/// is the builder's own error, so it is left to the builder. A file this check cannot read is
/// refused, never passed on unchecked: the builder skips fields this reader would refuse, so
/// a refusal here is not one there. A decoder the JSON reader refuses is refused as well,
/// since the crate's decoder reader panics on it.
fn check_tokenizer_file(bytes: &[u8]) -> Result<bool, String> {
    let file: CheckedFile<'_> = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
    let Some(model) = file.model else {
        return Ok(false);
    };
    let (Some(vocab), Some(merges)) = (model.vocab.0, model.merges) else {
        return Ok(false);
    };
    if merges.is_empty() {
        return Ok(true);
    }
    let prefix = model
        .continuing_subword_prefix
        .as_deref()
        .map_or(0, str::len);
    let longest = vocab.iter().map(|key| key.len()).max().unwrap_or(0);
    let pairs = merges.iter().filter_map(|merge| match merge {
        Merge::Pair(a, b) => Some((a.as_ref(), b.as_ref())),
        // The legacy spelling, "a b"; other lines are the builder's own error.
        Merge::Line(line) if !line.starts_with("#version") => line.split_once(' '),
        Merge::Line(_) | Merge::Other => None,
    });
    for (index, (a, b)) in pairs.enumerate() {
        if !vocab.contains(a) || !vocab.contains(b) {
            continue;
        }
        let fits = b.len() >= prefix
            && b.is_char_boundary(prefix)
            && a.len() + b.len() - prefix <= longest;
        if !fits {
            return Err(format!(
                "merge {index} ({a:?}, {b:?}) does not fit its continuing_subword_prefix and \
                 vocabulary"
            ));
        }
    }
    Ok(false)
}

/// The special tokens a tokenizer configuration names (its `*_token` keys), as text
/// (`_special_tokens`).
fn special_tokens(config: &Json) -> Vec<(String, String)> {
    let Some(entries) = config.as_object() else {
        return Vec::new();
    };
    entries
        .iter()
        .filter(|(name, _)| name.ends_with("_token"))
        .filter_map(|(name, value)| {
            let text = match value {
                Json::Object(token) => token.get("content").and_then(Json::as_str),
                other => other.as_str(),
            }?;
            Some((name.clone(), text.to_owned()))
        })
        .collect()
}

/// The seam check (S-E-40): the added-token markers, matched
/// leftmost-longest, when a cut right after one leaves every piece's encoding unchanged.
fn seam(tokenizer: &tokenizers::Tokenizer, parts: &Parts) -> Option<AhoCorasick> {
    let model = &parts.model;
    let deterministic = match model["type"].as_str() {
        Some("WordLevel") => true,
        Some("BPE") => model["dropout"].is_null(),
        _ => false,
    };
    if !deterministic || tokenizer.get_encode_special_tokens() {
        return None;
    }
    if !matches!(
        parts.pre.as_ref().and_then(|p| p["type"].as_str()),
        Some("Split" | "Whitespace")
    ) {
        return None;
    }
    if let Some(processor) = tokenizer.get_post_processor() {
        let processor = serde_json::to_value(processor).ok()?;
        let sequences: Vec<&Json> = processor["single"]
            .as_array()
            .map_or_else(Vec::new, |parts| {
                parts
                    .iter()
                    .filter_map(|part| part.get("Sequence"))
                    .map(|s| &s["id"])
                    .collect()
            });
        if processor["type"] != "TemplateProcessing" || sequences != [&Json::from("A")] {
            return None;
        }
    }
    let added: Vec<tokenizers::AddedToken> =
        tokenizer.get_added_tokens_decoder().into_values().collect();
    if added.is_empty()
        || added
            .iter()
            .any(|t| t.content.is_empty() || t.normalized || t.single_word || t.lstrip || t.rstrip)
    {
        return None;
    }
    let markers: Vec<String> = added.into_iter().map(|t| t.content).collect();
    AhoCorasick::builder()
        .match_kind(MatchKind::LeftmostLongest)
        .kind(Some(AhoCorasickKind::DFA))
        .build(&markers)
        .ok()
}

/// A `WordLevel` tokenizer that always emits one token for each isolated word.
fn word_floor(tokenizer: &tokenizers::Tokenizer, parts: &Parts) -> bool {
    let ModelWrapper::WordLevel(model) = tokenizer.get_model() else {
        return false;
    };
    let Some(pre) = parts.pre.as_ref() else {
        return false;
    };
    let isolates_words = pre["type"] == "WhitespaceSplit"
        || pre["type"] == "Split"
            && pre["behavior"] == "Isolated"
            && pre["invert"].as_bool() == Some(false)
            && pre["pattern"]["Regex"] == r"\s*\S+";
    isolates_words
        && parts.normalizer.is_none()
        && tokenizer.get_post_processor().is_none()
        && tokenizer.get_added_tokens_decoder().is_empty()
        && model.token_to_id(&model.unk_token).is_some()
}

fn identity_processor(tokenizer: &tokenizers::Tokenizer) -> bool {
    match tokenizer.get_post_processor() {
        None => true,
        Some(PostProcessorWrapper::Template(template)) => serde_json::to_value(template)
            .ok()
            .and_then(|value| value["single"].as_array().cloned())
            .is_some_and(
                |parts| matches!(parts.as_slice(), [part] if part["Sequence"]["id"] == "A"),
            ),
        _ => false,
    }
}

/// Whether a normalizer replaces one character by one character.
fn one_to_one(normalizer: &Json) -> bool {
    match normalizer["type"].as_str() {
        Some("Replace") => {
            let single = |v: &Json| v.as_str().is_some_and(|s| s.chars().count() == 1);
            single(&normalizer["pattern"]["String"]) && single(&normalizer["content"])
        }
        Some("Sequence") => normalizer["normalizers"]
            .as_array()
            .is_some_and(|all| all.iter().all(one_to_one)),
        _ => false,
    }
}
/// With no merges or other processing, a known scalar emits its vocabulary token and an
/// unknown scalar emits one unknown token. This also covers the empty input and specials.
fn counts_code_points(tokenizer: &tokenizers::Tokenizer) -> bool {
    let ModelWrapper::BPE(model) = tokenizer.get_model() else {
        return false;
    };
    model.continuing_subword_prefix.is_none()
        && model.end_of_word_suffix.is_none()
        && !model.fuse_unk
        && !model.byte_fallback
        && !model.ignore_merges
        && model
            .unk_token
            .as_deref()
            .is_some_and(|unk| model.token_to_id(unk).is_some())
        && tokenizer.get_added_vocabulary().get_vocab().is_empty()
        && tokenizer.get_normalizer().is_none()
        && tokenizer.get_pre_tokenizer().is_none()
        && tokenizer.get_post_processor().is_none()
        && tokenizer.get_padding().is_none()
        && tokenizer.get_truncation().is_none()
}

/// Whether a pre-tokenizer keeps every character, and whether it is byte-level.
fn keeps_everything(pre: &Json) -> (bool, bool) {
    match pre["type"].as_str() {
        Some("Split") => (pre["behavior"] != "Removed", false),
        Some("Metaspace") => (true, false),
        Some("ByteLevel") => (true, true),
        Some("Sequence") => pre["pretokenizers"]
            .as_array()
            .map_or((false, false), |all| {
                let parts: Vec<(bool, bool)> = all.iter().map(keeps_everything).collect();
                (parts.iter().all(|p| p.0), parts.iter().any(|p| p.1))
            }),
        _ => (false, false),
    }
}

/// The width W of the width proof (S-E-44), derived where it is proved: a BPE model whose
/// every code point lands in a token (byte fallback, or a byte-level pre-tokenizer), a
/// normalizer that replaces one character by one character, pre-tokenizers that drop nothing,
/// and no added token that strips adjacent whitespace (`lstrip`/`rstrip`, which collapses an
/// unbounded run of whitespace into one token). Then a token's code-point range is no wider
/// than its vocabulary string, and W is the longest string; None otherwise.
fn width(
    tokenizer: &tokenizers::Tokenizer,
    parts: &Parts,
) -> Option<(usize, HashMap<String, u32>)> {
    let model = &parts.model;
    if model["type"] != "BPE" {
        return None;
    }
    if tokenizer
        .get_added_tokens_decoder()
        .values()
        .any(|t| t.lstrip || t.rstrip)
    {
        return None;
    }
    if parts.normalizer.as_ref().is_some_and(|n| !one_to_one(n)) {
        return None;
    }
    let (keeps, byte_level) = parts.pre.as_ref().map_or((true, false), keeps_everything);
    let byte_fallback = model["byte_fallback"] == true;
    if !keeps || !(byte_fallback || byte_level) {
        return None;
    }
    let affix = |v: &Json| v.as_str().is_some_and(|s| !s.is_empty());
    let has_affix =
        affix(&model["continuing_subword_prefix"]) || affix(&model["end_of_word_suffix"]);
    // Every byte UTF-8 text can hold has a token, so no code point becomes the unknown token:
    // byte-level models need its byte character (when no subword affix changes non-initial or
    // final lookups), byte fallback its `<0xXX>` token, or, for an ASCII byte without affixes,
    // the character itself, which is then never cut into bytes. Otherwise an unknown code point
    // is one unknown token of one code point, unless `fuse_unk` joins a run of them into one
    // token of any width, or no unknown token exists and the code point is dropped; neither has
    // a width.
    let utf8_byte = |byte: u8| !matches!(byte, 0xC0 | 0xC1 | 0xF5..=0xFF);
    // Byte fallback and the unknown token are looked up by the BPE model, after the
    // added vocabulary has already been read.
    let model_vocab = tokenizer.get_model();
    let all_bytes = (0u8..=255).filter(|b| utf8_byte(*b)).all(|byte| {
        (!has_affix
            && byte_level
            && model_vocab
                .token_to_id(&byte_level_char(byte).to_string())
                .is_some())
            || (byte_fallback
                && (model_vocab
                    .token_to_id(&format!("<0x{byte:02X}>"))
                    .is_some()
                    || (!has_affix
                        && byte.is_ascii()
                        && model_vocab
                            .token_to_id(&char::from(byte).to_string())
                            .is_some())))
    });
    let unknown_is_one_point = model["fuse_unk"] != true
        && model["unk_token"]
            .as_str()
            .is_some_and(|unk| model_vocab.token_to_id(unk).is_some());
    if !all_bytes && !unknown_is_one_point {
        return None;
    }
    let vocab = tokenizer.get_model().get_vocab();
    let width = vocab
        .keys()
        .chain(tokenizer.get_added_vocabulary().get_vocab().keys())
        .map(|token| token.chars().count())
        .max()?
        .max(1);
    Some((width, vocab))
}

/// The character GPT-2's byte-level alphabet gives a byte (`bytes_to_unicode`).
pub(super) fn byte_level_char(byte: u8) -> char {
    let printable = matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    if printable {
        return char::from(byte);
    }
    // The other bytes take 256, 257, ... in byte order.
    let rank = (0u8..byte)
        .filter(|b| !matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF))
        .count();
    char::from_u32(256 + u32::try_from(rank).unwrap_or(0)).unwrap_or('\u{fffd}')
}

/// This process generation's loaded tokenizers by the model and revision that named them,
/// each loaded once (S-H-35).
static BY_NAME: PerProcess<Names> = PerProcess::new();
/// The loaded tokenizers by model and revision.
type Names = OnceMap<(String, Option<String>), Arc<LocalTokenizer>>;
/// The loaded tokenizers by identity, the digest of `tokenizer.json` and of the sidecars that
/// make its chat template and special tokens: two names of the same files share an instance.
static BY_IDENTITY: PerProcess<OnceMap<[u8; 32], Arc<LocalTokenizer>>> = PerProcess::new();

// Publish only the completed warm-up. A fork can safely inherit the true value, and
// concurrent calls can help complete the dependency's statics without a Quarry lock.
static DEPENDENCY_STATICS_READY: AtomicBool = AtomicBool::new(false);
static DEPENDENCY_STATICS_FORK_HOOK: AtomicBool = AtomicBool::new(false);

/// Called by the binding after installing a before-fork hook that warms these statics.
#[doc(hidden)]
pub fn defer_dependency_statics_to_fork_hook() {
    DEPENDENCY_STATICS_FORK_HOOK.store(true, Ordering::Release);
}

pub(crate) fn warm_dependency_statics_without_fork_hook() {
    // Rust embedders can warm the root before making concurrent tokenizer loads and forks.
    // The Python binding covers fork separately, so each tokenizer can touch only what it uses.
    if !DEPENDENCY_STATICS_FORK_HOOK.load(Ordering::Acquire) {
        warm_dependency_statics();
    }
}

/// Completes the `tokenizers` crate's process-wide lazy statics: the byte-level pre-tokenizer's
/// split regex and byte tables, the byte-level normalizer's table, the whitespace
/// pre-tokenizer's regex and the added vocabulary's four word and space regexes (tokenizers
/// 0.23.2). Every first encode reaches some of them, and a fork while another thread is inside
/// one's initialization would park the child's first encode for ever, so they are completed
/// before a Rust embedder uses local tokenizers or Python calls fork (S-H-35). The hook can wait
/// for a concurrent initialization because this work does not call back into Python.
pub fn warm_dependency_statics() {
    use tokenizers::normalizers::byte_level::ByteLevel as ByteLevelNormalizer;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;
    use tokenizers::{
        AddedToken, Decoder as _, NormalizedString, Normalizer as _, PreTokenizedString,
        PreTokenizer as _,
    };
    if DEPENDENCY_STATICS_READY.load(Ordering::Acquire) {
        return;
    }
    let text = "a <warm> b's 42";
    // Each result is discarded: only reaching the statics matters, and none of these fails on
    // this text.
    let mut split = PreTokenizedString::from(text);
    let _ = ByteLevel::default().pre_tokenize(&mut split);
    let _ = ByteLevel::default().decode_chain(vec!["\u{120}b".to_owned()]);
    let mut normalized = NormalizedString::from(text);
    let _ = ByteLevelNormalizer::new().normalize(&mut normalized);
    let mut words = PreTokenizedString::from(text);
    let _ = Whitespace.pre_tokenize(&mut words);
    // A word-only, stripped added token between two words reaches all four regexes.
    let mut tokenizer = tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::default());
    let _ = tokenizer.add_tokens([AddedToken::from("<warm>", false)
        .single_word(true)
        .lstrip(true)
        .rstrip(true)]);
    let _ = tokenizer.encode(text, false);
    DEPENDENCY_STATICS_READY.store(true, Ordering::Release);
}

/// An optional sidecar of a tokenizer directory: its text, None when it does not exist.
fn sidecar(directory: &Path, name: &str) -> Result<Option<String>, TokenError> {
    match std::fs::read_to_string(directory.join(name)) {
        Ok(text) => Ok(Some(text)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(TokenError::configuration(format!(
            "{} cannot be read: {error}",
            directory.join(name).display()
        ))),
    }
}

impl LocalTokenizer {
    pub(super) fn host_answers(&self) -> Option<&Answers> {
        match &self.engine {
            Engine::Calls(answers) if answers.is_host() => Some(answers),
            _ => None,
        }
    }

    /// The tokenizer `model` names at `revision`, loaded once per process and file and shared:
    /// two aliases that declare the same `tokenizer.json` read one instance.
    ///
    /// # Errors
    ///
    /// A `configuration` error: the files cannot be read, the tokenizer does not load, or its
    /// chat template does not compile or names an unknown filter or test (S-E-66).
    pub fn load(model: &str, revision: Option<&str>) -> Result<Arc<LocalTokenizer>, TokenError> {
        // Encodes run on the binding's thread, never on the tokenizers crate's global pool; the
        // setting is one atomic store, so every load makes it.
        tokenizers::utils::parallelism::set_parallelism(false);
        let key = (model.to_owned(), revision.map(str::to_owned));
        // A load is file reads and CPU on a live thread, so a wait for another thread's load
        // of the same name needs no deadline; a failed load leaves the name to the next caller.
        BY_NAME
            .get(OnceMap::default)
            .get_or_try_init(&key, None, || LocalTokenizer::load_files(model, revision))
            .map_err(Unfilled::failure)
    }

    /// The tokenizer `model` names at `revision`, read from its files, or the instance already
    /// loaded from the same files.
    fn load_files(model: &str, revision: Option<&str>) -> Result<Arc<LocalTokenizer>, TokenError> {
        let configuration = |message: String| TokenError::configuration(message);
        let (file, directory) = files(model, revision).map_err(configuration)?;
        let bytes = std::fs::read(&file).map_err(|e| {
            configuration(format!("tokenizer {} cannot be read: {e}", file.display()))
        })?;
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        let config = sidecar(&directory, "tokenizer_config.json")?;
        let template = sidecar(&directory, "chat_template.jinja")?;
        let identity: [u8; 32] = {
            let mut hash = Sha256::new();
            for part in [
                Some(&digest[..]),
                config.as_deref().map(str::as_bytes),
                template.as_deref().map(str::as_bytes),
            ] {
                match part {
                    None => hash.update(u64::MAX.to_le_bytes()),
                    Some(bytes) => {
                        hash.update((bytes.len() as u64).to_le_bytes());
                        hash.update(bytes);
                    }
                }
            }
            hash.finalize().into()
        };
        BY_IDENTITY
            .get(OnceMap::default)
            .get_or_try_init(&identity, None, || {
                LocalTokenizer::read(
                    model,
                    bytes,
                    (digest, identity),
                    config.as_deref(),
                    template,
                    FileMode::Local,
                )
                .map(Arc::new)
            })
            .map_err(Unfilled::failure)
    }

    /// A tokenizer read from the bytes of a `tokenizer.json` alone, uncached, as
    /// [`LocalTokenizer::load`] reads the file (the fuzz target `tokenizer_file`; tests only).
    ///
    /// # Errors
    ///
    /// The `configuration` error `load` gives for the same file.
    #[cfg(feature = "fakes")]
    pub fn from_file_bytes(bytes: &[u8]) -> Result<LocalTokenizer, TokenError> {
        let digest: [u8; 32] = Sha256::digest(bytes).into();
        LocalTokenizer::read(
            "<bytes>",
            bytes,
            (digest, digest),
            None,
            None,
            FileMode::Local,
        )
    }

    /// Load the exact bytes verified by the configuration reader, without sidecars.
    pub(crate) fn load_pinned(
        source: &str,
        bytes: Vec<u8>,
        sha256: [u8; 32],
    ) -> Result<PinnedTokenizer, TokenError> {
        tokenizers::utils::parallelism::set_parallelism(false);
        let identity = cache::key("pinned-texts-tokenizer-v1", sha256, &[]);
        BY_IDENTITY
            .get(OnceMap::default)
            .get_or_try_init(&identity, None, || {
                Self::read(
                    source,
                    bytes,
                    (identity, identity),
                    None,
                    None,
                    FileMode::Pinned,
                )
                .map(Arc::new)
            })
            .map(PinnedTokenizer)
            .map_err(Unfilled::failure)
    }

    /// The tokenizer of an alias whose counts and encodings are calls of the alias (S-E-38),
    /// named `source` in errors, reading what `answers` holds: it passes no seam check and has
    /// no cover or chat template. Its width, if configured, comes from the host. The
    /// tokenizer keeps no reads across scans, since each is a call the result cache keeps.
    #[must_use]
    pub fn by_calls(source: &str, answers: Arc<Answers>) -> LocalTokenizer {
        let digest: [u8; 32] = Sha256::digest(format!("calls:{source}")).into();
        let width = answers.source_width();
        LocalTokenizer {
            source: source.to_owned(),
            digest,
            identity: digest,
            engine: Engine::Calls(answers),
            template: None,
            seam: None,
            width,
            cover: None,
            pinned_seams: None,
            flat: None,
            word_floor: false,
            counts_code_points: false,
            #[cfg(feature = "fakes")]
            encoded: [AtomicU64::new(0), AtomicU64::new(0)],
        }
    }

    /// Whether its counts, encodings and cuts are kept across scans: a local tokenizer's are;
    /// a count made by a call is the call's, which the result cache keeps.
    #[must_use]
    pub fn caches(&self) -> bool {
        matches!(self.engine, Engine::Local(_))
    }

    pub(super) fn byte_bound_answers(&self) -> Option<&Answers> {
        match &self.engine {
            Engine::Calls(answers) if answers.byte_bound_enabled() => Some(answers),
            _ => None,
        }
    }

    fn read_tokenizer(
        source: &str,
        bytes: &[u8],
    ) -> Result<(tokenizers::Tokenizer, bool), TokenError> {
        let configuration = |message: String| TokenError::configuration(message);
        let empty_merges = check_tokenizer_file(bytes)
            .map_err(|cause| configuration(format!("tokenizer {source} does not load: {cause}")))?;
        // A file the tokenizers crate panics on is a configuration error, as its own errors
        // are, never a panic into the host.
        std::panic::catch_unwind(|| model::load(bytes))
            .map_err(|_| {
                configuration(format!(
                    "tokenizer {source} does not load: the tokenizers library panicked on it"
                ))
            })?
            .map(|tokenizer| (tokenizer, empty_merges))
            .map_err(|e| configuration(format!("tokenizer {source} does not load: {e}")))
    }

    fn read(
        source: &str,
        bytes: impl AsRef<[u8]>,
        (digest, identity): ([u8; 32], [u8; 32]),
        config: Option<&str>,
        template: Option<String>,
        mode: FileMode,
    ) -> Result<LocalTokenizer, TokenError> {
        warm_dependency_statics_without_fork_hook();
        let configuration = |message: String| TokenError::configuration(message);
        let (mut tokenizer, empty_merges) = Self::read_tokenizer(source, bytes.as_ref())?;
        drop(bytes);
        let pinned = matches!(mode, FileMode::Pinned);
        if pinned
            && matches!(tokenizer.get_model(), tokenizers::models::ModelWrapper::BPE(model)
            if model.dropout.is_some_and(|probability| probability != 0.0))
        {
            return Err(configuration(format!(
                "pinned tokenizer {source} uses BPE dropout"
            )));
        }
        tokenizer
            .with_truncation(None)
            .map_err(|e| configuration(e.to_string()))?;
        tokenizer.with_padding(None);
        // `json.loads(config_file.read_text())`: a configuration that is not JSON fails.
        let config: Json = match config {
            None => Json::Null,
            Some(text) => serde_json::from_str(text).map_err(|e| {
                configuration(format!(
                    "the tokenizer_config.json of tokenizer {source} is not JSON: {e}"
                ))
            })?,
        };
        let template_text = match template {
            Some(text) => Some(text),
            None => match config.get("chat_template") {
                None | Some(Json::Null) => None,
                Some(Json::String(text)) => Some(text.clone()),
                Some(_) => {
                    return Err(configuration(format!(
                        "tokenizer {source} names its chat templates by name; Quarry renders one \
                         template, from chat_template.jinja or a chat_template text"
                    )));
                }
            },
        };
        let template = match template_text {
            None => None,
            Some(text) => Some(
                ChatTemplate::compile(&text, special_tokens(&config)).map_err(|e| {
                    configuration(format!("the chat template of tokenizer {source}: {e}"))
                })?,
            ),
        };
        let parts = if tokenizer.get_truncation().is_none() && tokenizer.get_padding().is_none() {
            Parts::of(&tokenizer)
        } else {
            None
        };
        let width_proof = parts.as_ref().and_then(|p| width(&tokenizer, p));
        let width = width_proof.as_ref().map(|(width, _)| *width);
        let seam = parts.as_ref().and_then(|p| seam(&tokenizer, p));
        let cover = parts
            .as_ref()
            .and_then(|p| Cover::derive(&tokenizer, p, width));
        let pinned_seams = if pinned && seam.is_some() {
            cover
                .as_ref()
                .zip(width_proof.as_ref())
                .and_then(|(cover, (_, vocab))| cover.seams_from_vocab(&tokenizer, vocab))
        } else {
            None
        };
        drop(width_proof);
        let flat = pinned_seams
            .as_ref()
            .and_then(|_| cover.as_ref()?.removed_separator())
            .and_then(|replacement| FlatBpe::new(&tokenizer, replacement));
        Ok(LocalTokenizer {
            source: source.to_owned(),
            digest,
            identity,
            seam,
            word_floor: parts.as_ref().is_some_and(|p| word_floor(&tokenizer, p)),
            counts_code_points: empty_merges && counts_code_points(&tokenizer),
            cover,
            pinned_seams,
            flat,
            width,
            engine: Engine::Local(Box::new(tokenizer)),
            template,
            #[cfg(feature = "fakes")]
            encoded: [AtomicU64::new(0), AtomicU64::new(0)],
        })
    }

    /// Where it was read from.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The SHA-256 of its `tokenizer.json`, its identity in the keys of what reads only text:
    /// encodings, block and special counts, window cuts.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// The SHA-256 of its `tokenizer.json`, `tokenizer_config.json` and chat template: its
    /// identity in the keys of what a request rendering decides, split cuts and plans. Two
    /// revisions of one `tokenizer.json` with different chat templates or special tokens
    /// never share them.
    #[must_use]
    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    /// Whether it passes the seam check, so counts may be summed from marker-cut blocks.
    #[must_use]
    pub fn passes_seam_check(&self) -> bool {
        self.seam.is_some()
    }

    /// A proved seam for a candidate fit check. This does not change offset-bearing encodes.
    pub(super) fn candidate_seam(&self, text: &str, keep_start: bool) -> Option<usize> {
        let seams = match &self.engine {
            Engine::Local(_) => self
                .pinned_seams
                .as_ref()
                .or_else(|| self.local_candidate_seams()),
            Engine::Calls(answers) => answers.candidate_seams(),
        };
        seams?.find(text, keep_start)
    }

    pub(super) fn has_host_candidate_seams(&self) -> bool {
        matches!(&self.engine, Engine::Calls(answers) if answers.candidate_seams().is_some())
    }

    fn local_candidate_seams(&self) -> Option<&Arc<CandidateSeams>> {
        self.seam.as_ref()?;
        let Engine::Local(tokenizer) = &self.engine else {
            return None;
        };
        self.cover.as_ref()?.candidate_seams(tokenizer)
    }

    /// An exact seam for cutting an offset-bearing encoding. With no extra processor
    /// offsets, each side retains its ordered source offsets independently.
    pub(super) fn suffix_seams(&self) -> Option<&CandidateSeams> {
        let Engine::Local(tokenizer) = &self.engine else {
            return None;
        };
        let ModelWrapper::BPE(model) = tokenizer.get_model() else {
            return None;
        };
        if !identity_processor(tokenizer)
            || model
                .unk_token
                .as_ref()
                .is_some_and(|unk| model.token_to_id(unk).is_none())
        {
            return None;
        }
        self.pinned_seams
            .as_ref()
            .or_else(|| self.local_candidate_seams())
            .map(Arc::as_ref)
    }

    /// Constant template tokens have no source extent and the tail rank ignores them.
    pub(super) fn covering_suffix_seams(&self) -> Option<&CandidateSeams> {
        if let Engine::Calls(answers) = &self.engine {
            return answers.pinned_tokenizer()?.covering_suffix_seams();
        }
        if self.flat.is_some() {
            self.pinned_seams.as_deref()
        } else {
            self.suffix_seams()
        }
    }

    /// Whether the cover proof holds on it (S-E-44).
    #[must_use]
    pub fn has_cover(&self) -> bool {
        self.cover.is_some()
    }

    /// The cover bound of `block` (S-E-44): the fewest pieces, each a vocabulary string or one
    /// unit, that spell it, a count no encoding of it undercuts; None when the cover proof does
    /// not hold on this tokenizer. `memo` keeps the last block spelled, so a block that shares
    /// its start or its end with it is spelled again only where they differ; a memo another
    /// tokenizer filled is emptied first.
    pub fn cover_bound(&self, block: &str, memo: &mut CoverMemo) -> Option<usize> {
        let cover = self.cover.as_ref()?;
        let Engine::Local(tokenizer) = &self.engine else {
            return None;
        };
        memo.claim(self.digest);
        cover.bound(tokenizer, block, memo)
    }

    /// The cover bound of the block whose count key is `key`: kept in the count cache once
    /// spelled, so a block the proof settles (and so never encodes) is spelled once per cache
    /// lifetime, not once per check.
    pub(super) fn cover_floor(
        &self,
        key: &cache::Key,
        block: &str,
        memo: &mut CoverMemo,
    ) -> Option<usize> {
        self.cover.as_ref()?;
        let floor_key = cache::block_floor_key(self.digest, key);
        let tier1 = cache::active_tier1();
        let filling = match cache::count_slot(&tier1, &floor_key, true) {
            Slot::Found(found) => return Some(found),
            Slot::Fill(filling) => Some(filling),
            Slot::Busy(_) => None,
        };
        let fewest = self.cover_bound(block, memo)?;
        if let Some(filling) = filling {
            filling.count(fewest);
        }
        Some(fewest)
    }

    pub(super) fn has_word_floor(&self) -> bool {
        self.word_floor
    }

    /// Prove overflow from ASCII word starts at the beginning or after ASCII whitespace.
    /// The caller only needs a fit decision, so the remainder and the words' IDs stay unread.
    pub(super) fn words_exceed(&self, text: &str, cap: usize) -> bool {
        if !self.word_floor || text.len().div_ceil(2) <= cap {
            return false;
        }
        let mut words = 0;
        let mut boundary = true;
        for byte in text.bytes() {
            let space = byte.is_ascii_whitespace() || byte == b'\x0b';
            if boundary && !space && byte.is_ascii() {
                words += 1;
                if words > cap {
                    return true;
                }
            }
            boundary = space;
        }
        false
    }

    /// The texts this tokenizer encoded so far, and their bytes (tests and benchmarks only).
    #[cfg(feature = "fakes")]
    #[must_use]
    pub fn encoded(&self) -> (u64, u64) {
        (
            self.encoded[0].load(Ordering::Relaxed),
            self.encoded[1].load(Ordering::Relaxed),
        )
    }

    #[cfg(feature = "fakes")]
    fn encoding(&self, texts: &[&str]) {
        let bytes: usize = texts.iter().map(|t| t.len()).sum();
        self.encoded[0].fetch_add(texts.len() as u64, Ordering::Relaxed);
        self.encoded[1].fetch_add(bytes as u64, Ordering::Relaxed);
    }

    #[cfg(not(feature = "fakes"))]
    #[allow(clippy::unused_self)]
    fn encoding(&self, _texts: &[&str]) {}

    /// The local tokenizer emits one token covering each code point.
    pub(super) fn counts_code_points(&self) -> bool {
        self.counts_code_points
    }

    /// The proved width W, the most code points one token covers.
    #[must_use]
    pub fn width(&self) -> Option<usize> {
        self.width
    }

    /// The text counts of `texts`: tokens without special tokens (S-E-39), in one batch.
    ///
    /// # Errors
    ///
    /// The tokenizer fails, which no valid text makes it do.
    pub fn text_counts(&self, texts: &[&str]) -> Result<Vec<usize>, TokenError> {
        if self.counts_code_points {
            return Ok(texts.iter().map(|text| text.chars().count()).collect());
        }
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if let [text] = texts {
            return self.text_count(text).map(|count| vec![count]);
        }
        let tokenizer = match &self.engine {
            Engine::Local(tokenizer) => tokenizer,
            Engine::Calls(answers) => return answers.counts(texts),
        };
        if tokenizer.get_padding().is_some() {
            return texts.iter().map(|text| self.text_count(text)).collect();
        }
        self.encoding(texts);
        let encodings = tokenizer
            .encode_batch_fast(texts.to_vec(), false)
            .map_err(|e| TokenError::invalid_input(format!("tokenizer {}: {e}", self.source)))?;
        Ok(encodings.iter().map(tokenizers::Encoding::len).collect())
    }

    /// The text count of one text.
    ///
    /// # Errors
    ///
    /// As `text_counts`.
    pub fn text_count(&self, text: &str) -> Result<usize, TokenError> {
        match &self.engine {
            Engine::Local(tokenizer) => self.local_count(tokenizer, text, false),
            Engine::Calls(answers) => Ok(answers.counts(&[text])?[0]),
        }
    }

    /// An exact source-text count under the active Tier 1 cache, without special tokens.
    pub(crate) fn text_count_cached(
        &self,
        text: &str,
        digest: &cache::Key,
        watch: &StopView,
    ) -> Result<usize, TokenError> {
        let key = cache::block_count_digest_key(self.digest, digest);
        self.count_once_using(&key, true, Some(watch), || {
            if let Some(stop) = watch.stopped() {
                return Err(TokenError::from_stop(stop));
            }
            self.text_count(text)
        })
        .map(waited)
    }

    fn local_count(
        &self,
        tokenizer: &tokenizers::Tokenizer,
        text: &str,
        specials: bool,
    ) -> Result<usize, TokenError> {
        if self.counts_code_points {
            return Ok(text.chars().count());
        }
        self.encoding(&[text]);
        if let Some(count) = self.flat_count(tokenizer, text, specials, usize::MAX) {
            return count;
        }
        tokenizer
            .encode_fast(text, specials)
            .map(|encoding| encoding.len())
            .map_err(|e| TokenError::invalid_input(format!("tokenizer {}: {e}", self.source)))
    }

    fn flat_count(
        &self,
        tokenizer: &tokenizers::Tokenizer,
        text: &str,
        specials: bool,
        cap: usize,
    ) -> Option<Result<usize, TokenError>> {
        let mut count = 0;
        self.flat_chunks(tokenizer, text, specials, cap != usize::MAX, |chunk| {
            count += match chunk {
                FlatChunk::Specials(ids) => ids.len(),
                FlatChunk::Marker(..) => 1,
                FlatChunk::Model(_, tokens) => tokens.len(),
            };
            count <= cap
        })
        .map(|status| status.map(|()| count))
    }

    /// A flat block's exact count up to `cap`. Stop at the first independent model block
    /// that proves overflow. A partial total must never enter the exact-count cache.
    pub(super) fn flat_fit_count(
        &self,
        text: &str,
        cap: usize,
    ) -> Option<Result<usize, TokenError>> {
        let tokenizer = match &self.engine {
            Engine::Local(tokenizer) => tokenizer,
            Engine::Calls(answers) => {
                return answers.uncapped_tokenizer()?.flat_fit_count(text, cap);
            }
        };
        if text.len() < 4096 {
            return None;
        }
        self.flat.as_ref()?;
        let tier = cache::active_tier1();
        let key = cache::block_count_key(self.digest, text);
        if let Some(count) = cache::block_count(&tier, &key) {
            return Some(Ok(count));
        }
        // For a long record a seam walk can prove overflow more cheaply than BPE.
        if text.len() >= cap.saturating_mul(6)
            && self
                .pinned_seams
                .as_ref()
                .is_some_and(|seams| seams.exceeds(text, cap))
        {
            return Some(Ok(cap + 1));
        }
        self.flat_count(tokenizer, text, false, cap)
    }

    /// The seam proof admits raw, unrestricted added tokens, a one-to-one replacement
    /// that removes the pre-tokenizer's delimiter, and at most one sequence template.
    /// Read the same leftmost-longest matches and use the original BPE model on the
    /// normalized runs between them. Their code-point coordinates need no alignments.
    fn flat_chunks(
        &self,
        tokenizer: &tokenizers::Tokenizer,
        text: &str,
        specials: bool,
        stop_early: bool,
        mut emit: impl FnMut(FlatChunk<'_>) -> bool,
    ) -> Option<Result<(), TokenError>> {
        let flat = self.flat.as_ref().filter(|_| text.len() >= 4096)?;
        let seams = self.pinned_seams.as_ref()?;
        let markers = self.seam.as_ref()?;
        let model = tokenizer.get_model();
        let added = tokenizer.get_added_vocabulary().get_vocab();
        Some((|| {
            if specials && !emit(FlatChunk::Specials(&flat.prefix)) {
                return Ok(());
            }
            let (from, to) = flat.replacement;
            let mut buffer = [0; 4];
            let replacement = to.encode_utf8(&mut buffer);
            let mut run = |raw: &str, marker: Option<u32>| {
                if let Some(id) = marker {
                    return Ok(emit(FlatChunk::Marker(id, raw)));
                }
                let normalized = if raw.contains(from) {
                    Cow::Owned(raw.replace(from, replacement))
                } else {
                    Cow::Borrowed(raw)
                };
                for block in seams.blocks(&normalized, 128) {
                    let tokens = model.tokenize(block).map_err(|error| {
                        TokenError::invalid_input(format!("tokenizer {}: {error}", self.source))
                    })?;
                    if !emit(FlatChunk::Model(block, tokens)) {
                        return Ok(false);
                    }
                }
                Ok(true)
            };
            let mut scan_markers = |text: &str| -> Result<bool, TokenError> {
                let mut start = 0;
                for found in markers.find_iter(text) {
                    if !run(&text[start..found.start()], None)? {
                        return Ok(false);
                    }
                    let raw = &text[found.start()..found.end()];
                    let id = added.get(raw).copied().ok_or_else(|| {
                        TokenError::configuration(format!(
                            "tokenizer {} lost an added token",
                            self.source
                        ))
                    })?;
                    if !run(raw, Some(id))? {
                        return Ok(false);
                    }
                    start = found.end();
                }
                run(&text[start..], None)
            };
            if stop_early {
                // A proved seam also separates normalization and marker search. Normalize
                // a bounded run at a time, then stop before preparing the unread remainder.
                for block in seams.blocks(text, 8192) {
                    if !scan_markers(block)? {
                        return Ok(());
                    }
                }
            } else if !scan_markers(text)? {
                return Ok(());
            }
            if specials {
                let _ = emit(FlatChunk::Specials(&flat.suffix));
            }
            Ok(())
        })())
    }

    fn flat_encoding(
        &self,
        tokenizer: &tokenizers::Tokenizer,
        text: &str,
        specials: bool,
        offsets: bool,
    ) -> Option<Result<Encoding, TokenError>> {
        let mut result = Encoding {
            ids: Vec::new(),
            offsets: Vec::new(),
        };
        let mut point = 0;
        self.flat_chunks(tokenizer, text, specials, false, |chunk| {
            match chunk {
                FlatChunk::Specials(ids) => {
                    result.ids.extend_from_slice(ids);
                    if offsets {
                        result.offsets.resize(result.ids.len(), (0, 0));
                    }
                }
                FlatChunk::Marker(id, text) => {
                    result.ids.push(id);
                    if offsets {
                        let past = point + text.chars().count();
                        result.offsets.push((point, past));
                        point = past;
                    }
                }
                FlatChunk::Model(text, tokens) => {
                    if offsets {
                        point += append_flat_encoding(text, tokens, point, &mut result);
                    } else {
                        result.ids.extend(tokens.into_iter().map(|token| token.id));
                    }
                }
            }
            true
        })
        .map(|status| status.map(|()| result))
    }

    /// Count a local fit block with smaller BPE merge queues wherever the vocabulary proves
    /// that their boundaries are independent. This never supplies a cut's token offsets.
    fn fit_count(&self, text: &str) -> Result<usize, TokenError> {
        // Start looking for a proved boundary before the merge queue can grow large.
        const TARGET: usize = 160;
        let Engine::Local(tokenizer) = &self.engine else {
            return self.text_count(text);
        };
        let Some(cover) = self.cover.as_ref() else {
            return self.text_count(text);
        };
        let Some((separator, replacement)) = cover.removed_separator() else {
            return self.text_count(text);
        };
        if text.len() <= 2 * TARGET
            || self
                .seam
                .as_ref()
                .is_none_or(|markers| markers.is_match(text))
        {
            return self.text_count(text);
        }
        let Some(seams) = self
            .pinned_seams
            .as_ref()
            .or_else(|| cover.candidate_seams(tokenizer))
        else {
            return self.text_count(text);
        };
        let boundary = |block: &str| {
            if block.len() <= 2 * TARGET {
                return None;
            }
            let start = block.ceil_char_boundary(TARGET);
            seams.find(&block[start..], false).map(|at| start + at)
        };
        let Some(first) = boundary(text) else {
            return self.text_count(text);
        };
        self.encoding(&[text]);
        let mut utf8 = [0; 4];
        let replacement: &str = replacement.encode_utf8(&mut utf8);
        let count = |block: &str| {
            let normalized = block.replace(separator, replacement);
            // Added-token extraction found no marker, normalization leaves no separator,
            // and the proved post-processor emits the sequence once without specials.
            tokenizer
                .get_model()
                .tokenize(&normalized)
                .map(|tokens| tokens.len())
                .map_err(|e| TokenError::invalid_input(format!("tokenizer {}: {e}", self.source)))
        };
        let mut total = count(&text[..first])?;
        let mut rest = &text[first..];
        while let Some(at) = boundary(rest) {
            total = total.saturating_add(count(&rest[..at])?);
            rest = &rest[at..];
        }
        Ok(total.saturating_add(count(rest)?))
    }

    /// The encoding of `text` (S-E-39).
    ///
    /// # Errors
    ///
    /// The tokenizer fails, which no valid text makes it do.
    pub fn encode(&self, text: &str) -> Result<Encoding, TokenError> {
        let tokenizer = match &self.engine {
            Engine::Local(tokenizer) => tokenizer,
            Engine::Calls(answers) => return answers.encoding(text).map(Arc::unwrap_or_clone),
        };
        self.encoding(&[text]);
        if let Some(encoded) = self.flat_encoding(tokenizer, text, true, true) {
            return encoded;
        }
        // These processors only copy ranges or insert (0, 0), so converting after
        // processing is exact. A processor that trims offsets needs the library's
        // character offsets before it runs.
        let remap = matches!(
            tokenizer.get_post_processor(),
            None | Some(PostProcessorWrapper::Template(_))
        );
        let encoded = if remap {
            tokenizer.encode(text, true)
        } else {
            tokenizer.encode_char_offsets(text, true)
        }
        .map_err(|e| TokenError::invalid_input(format!("tokenizer {}: {e}", self.source)))?;
        Ok(Encoding {
            ids: encoded.get_ids().to_vec(),
            offsets: if remap {
                character_offsets(text, encoded.get_offsets())
            } else {
                encoded.get_offsets().to_vec()
            },
        })
    }

    pub(super) fn pinned_ids(&self, text: &str) -> Result<Arc<Vec<u32>>, TokenError> {
        let Engine::Local(tokenizer) = &self.engine else {
            unreachable!("a pinned tokenizer is local");
        };
        self.encoding(&[text]);
        if let Some(encoded) = self.flat_encoding(tokenizer, text, true, false) {
            return encoded.map(|encoded| Arc::new(encoded.ids));
        }
        tokenizer
            .encode_fast(text, true)
            .map(|encoding| Arc::new(encoding.get_ids().to_vec()))
            .map_err(|error| {
                TokenError::invalid_input(format!("tokenizer {}: {error}", self.source))
            })
    }

    /// The encoding of `text`, from the encoding cache (a spare entry for 300 s, plan Cache).
    ///
    /// # Errors
    ///
    /// As `encode`.
    pub fn encode_cached(&self, text: &str) -> Result<Arc<Encoding>, TokenError> {
        self.encode_cached_with_digest(text, true, || text_digest(text))
            .map(waited)
    }

    /// As [`LocalTokenizer::encode_cached`]; with `wait` false, `None` when another thread is
    /// encoding the text, so a parallel map skips it and waits for it only after storing its own
    /// (`tokens::at_once`).
    ///
    /// # Errors
    ///
    /// As `encode`.
    pub(super) fn encode_cached_with_digest(
        &self,
        text: &str,
        wait: bool,
        digest: impl FnOnce() -> cache::Key,
    ) -> Result<Option<Arc<Encoding>>, TokenError> {
        self.encode_cached_from(wait, digest, || text)
    }

    /// An encoding whose source key can be computed before rendering its text.
    /// The digest names the rendering and all its inputs.
    pub(super) fn encode_cached_from<T: AsRef<str>>(
        &self,
        wait: bool,
        digest: impl FnOnce() -> cache::Key,
        text: impl FnOnce() -> T,
    ) -> Result<Option<Arc<Encoding>>, TokenError> {
        if let Engine::Calls(answers) = &self.engine {
            return answers.encoding(text().as_ref()).map(Some);
        }
        let tier1 = cache::active_tier1();
        let filling = match cache::encoding_digest_slot(&tier1, self.digest, &digest(), wait) {
            Slot::Found(found) => return Ok(Some(found)),
            Slot::Fill(filling) => Some(filling),
            Slot::Busy(_) if !wait => return Ok(None),
            Slot::Busy(_) => None,
        };
        let encoding = Arc::new(self.encode(text().as_ref())?);
        if let Some(filling) = filling {
            filling.encoding(Arc::clone(&encoding));
        }
        Ok(Some(encoding))
    }

    /// A guardrail's complete escaped body can serve later cuts at different sizes.
    pub(super) fn encode_retained_from<T: AsRef<str>>(
        &self,
        digest: impl FnOnce() -> cache::Key,
        text: impl FnOnce() -> T,
    ) -> Result<Arc<Encoding>, TokenError> {
        if let Engine::Calls(answers) = &self.engine
            && let Some(identity) = answers.host_tokenizer_cache_identity()
        {
            let digest = digest();
            if let Some(found) = cache::encoding_digest(identity, &digest) {
                return Ok(found);
            }
            // The host scheduler owns the flight. A pending callback must never hold a
            // token-cache slot across a suspended evaluation.
            let encoding = answers.encoding(text().as_ref())?;
            let tier1 = cache::active_tier1();
            match cache::encoding_digest_slot(&tier1, identity, &digest, false) {
                Slot::Found(found) => return Ok(found),
                Slot::Fill(fill) => fill.encoding(Arc::clone(&encoding)),
                Slot::Busy(_) => {}
            }
            return Ok(encoding);
        }
        self.encode_cached_from(true, digest, text).map(waited)
    }

    /// The marker-cut blocks of `text`: the text cut right after every complete added-token
    /// marker, when the seam check passes; the whole text otherwise.
    #[must_use]
    pub fn blocks<'t>(&self, text: &'t str) -> Vec<&'t str> {
        let Some(markers) = &self.seam else {
            return vec![text];
        };
        let mut blocks = Vec::new();
        let mut start = 0;
        for found in markers.find_iter(text) {
            blocks.push(&text[start..found.end()]);
            start = found.end();
        }
        if start < text.len() || blocks.is_empty() {
            blocks.push(&text[start..]);
        }
        blocks
    }

    /// The end of the first `keep` text-covering tokens if a complete marker
    /// bounds the kept tokens and their successor (S-E-41).
    pub(super) fn marker_prefix_end(
        &self,
        text: &str,
        keep: usize,
    ) -> Result<Option<usize>, TokenError> {
        if keep == 0 {
            return Ok(Some(0));
        }
        let mut seams = self
            .seam
            .iter()
            .flat_map(|markers| {
                markers
                    .find_iter(text)
                    .take_while(|found| text.len() - found.start() >= markers.max_pattern_len())
                    .map(|found| found.end())
            })
            .peekable();
        let mut start = 0;
        let mut points = 0;
        let mut remaining = keep;
        let mut last = (0, 0);
        while let Some(mut end) = seams.next() {
            if start == end {
                continue;
            }
            // Group close markers into one encode. The byte target only controls work;
            // the marker seam, not the target, makes the offsets exact.
            let target = remaining.saturating_mul(4).max(2048);
            while seams.peek().is_some_and(|&next| next - start <= target) {
                end = seams.next().expect("a peeked seam");
            }
            let block = &text[start..end];
            let encoding = self.encode_cached(block)?;
            for &(low, high) in &encoding.offsets {
                if high <= low {
                    continue;
                }
                if remaining == 0 {
                    return Ok(Some(if points + low == last.0 {
                        last.0
                    } else {
                        last.1
                    }));
                }
                remaining -= 1;
                last = (points + low, points + high);
            }
            points += block.chars().count();
            start = end;
        }
        Ok(None)
    }

    /// The count of a rendering, with no special tokens added: the sum of its blocks' cached
    /// counts where the seam check passes, else its whole count (S-E-40). Either way the count
    /// is the same.
    ///
    /// # Errors
    ///
    /// As `text_counts`.
    pub fn rendering_count(&self, text: &str) -> Result<usize, TokenError> {
        self.rendering_count_with_digest(text, || text_digest(text))
    }

    pub(crate) fn rendering_count_with_digest(
        &self,
        text: &str,
        digest: impl FnOnce() -> cache::Key,
    ) -> Result<usize, TokenError> {
        let blocks = self.blocks(text);
        if self.caches() && blocks.len() == 1 {
            let key = cache::block_count_digest_key(self.digest, &digest());
            return Ok(
                self.block_counts_keyed(&blocks, &[key], |texts| self.text_counts(texts))?[0]
            );
        }
        Ok(self
            .block_counts(&blocks)?
            .into_iter()
            .fold(0, usize::saturating_add))
    }

    /// As [`Self::block_counts`], allowing host counts to stop past `cap`.
    pub(super) fn block_counts_up_to(
        &self,
        blocks: &[&str],
        cap: usize,
    ) -> Result<Vec<usize>, TokenError> {
        match &self.engine {
            Engine::Calls(answers) => answers.counts_up_to(blocks, cap),
            Engine::Local(_) => {
                let keys = cache::block_count_keys(self.digest, blocks);
                self.block_counts_keyed(blocks, &keys, |texts| {
                    texts.iter().map(|text| self.fit_count(text)).collect()
                })
            }
        }
    }

    /// Each block's count, from the block-count cache, the misses counted in one batch; each
    /// block's key is computed once. The batch holds the keys it fills while it encodes and
    /// waits for keys another thread fills only after storing its own, so it never waits
    /// while it holds a key.
    ///
    /// # Errors
    ///
    /// As `text_counts`.
    pub fn block_counts(&self, blocks: &[&str]) -> Result<Vec<usize>, TokenError> {
        if !self.caches() {
            return self.text_counts(blocks);
        }
        let keys = cache::block_count_keys(self.digest, blocks);
        self.block_counts_keyed(blocks, &keys, |texts| self.text_counts(texts))
    }

    fn block_counts_keyed(
        &self,
        blocks: &[&str],
        keys: &[cache::Key],
        measure: impl FnOnce(&[&str]) -> Result<Vec<usize>, TokenError>,
    ) -> Result<Vec<usize>, TokenError> {
        let tier1 = cache::active_tier1();
        if keys.len() == 1
            && let Some(count) = cache::block_count(&tier1, &keys[0])
        {
            return Ok(vec![count]);
        }
        let mut counts = cache::block_counts(&tier1, keys);
        if counts.iter().all(Option::is_some) {
            return Ok(counts.into_iter().map(Option::unwrap_or_default).collect());
        }
        let mut seen: HashMap<cache::Key, usize> = HashMap::new();
        let mut mine = Vec::new();
        let mut duplicates = Vec::new();
        let mut theirs = Vec::new();
        for (index, key) in keys.iter().enumerate() {
            if counts[index].is_some() {
                continue;
            }
            if let Some(&first) = seen.get(key) {
                duplicates.push((index, first));
                continue;
            }
            seen.insert(*key, index);
            match cache::count_slot(&tier1, key, false) {
                Slot::Found(count) => counts[index] = Some(count),
                Slot::Fill(filling) => mine.push((index, filling)),
                Slot::Busy(waiter) => theirs.push((index, waiter)),
            }
        }
        if !mine.is_empty() {
            let shared = cache::active_shared();
            if let Some(tier) = &shared {
                let names: Vec<_> = mine.iter().map(|(index, _)| keys[*index]).collect();
                let hits = cache::shared_counts(tier, &names)?;
                let mut missing = Vec::new();
                for ((index, filling), hit) in mine.into_iter().zip(hits) {
                    if let Some(count) = hit {
                        filling.count(count);
                        counts[index] = Some(count);
                    } else {
                        missing.push((index, filling));
                    }
                }
                mine = missing;
            }
            if !mine.is_empty() {
                let texts: Vec<&str> = mine.iter().map(|(i, _)| blocks[*i]).collect();
                let found = measure(&texts)?;
                for ((index, filling), count) in mine.into_iter().zip(found) {
                    filling.count(count);
                    counts[index] = Some(count);
                    if let Some(tier) = &shared {
                        cache::store_shared_count(tier, &keys[index], count)?;
                    }
                }
            }
        }
        let watch = cache::active_shared().and_then(|_| crate::services::shared::current_watch());
        for (index, waiter) in theirs {
            if let Some(waiter) = waiter {
                let value = if let Some(watch) = &watch {
                    waiter.wait_watching(watch).map_err(TokenError::from_stop)?
                } else {
                    waiter.wait()
                };
                if let Some(crate::services::cache::Tier1Value::TokenCount(count)) = value {
                    counts[index] = Some(count);
                    continue;
                }
            }
            counts[index] = Some(waited(self.count_once(
                &keys[index],
                blocks[index],
                true,
            )?));
        }
        for (index, first) in duplicates {
            counts[index] = counts[first];
        }
        Ok(counts.into_iter().map(Option::unwrap_or_default).collect())
    }

    /// One block's count by its key: cached, counted here, or, while another thread counts
    /// it, waited for (`wait`) or `None`.
    pub(super) fn count_once(
        &self,
        key: &cache::Key,
        block: &str,
        wait: bool,
    ) -> Result<Option<usize>, TokenError> {
        self.count_once_using(key, wait, None, || self.text_count(block))
    }

    fn count_once_using(
        &self,
        key: &cache::Key,
        wait: bool,
        watch: Option<&StopView>,
        count: impl FnOnce() -> Result<usize, TokenError>,
    ) -> Result<Option<usize>, TokenError> {
        if !self.caches() {
            return count().map(Some);
        }
        let tier1 = cache::active_tier1();
        let shared_watch = if watch.is_none() && wait && cache::active_shared().is_some() {
            crate::services::shared::current_watch()
        } else {
            None
        };
        let watch = watch.or(shared_watch.as_ref());
        let filling = loop {
            match cache::count_slot(&tier1, key, wait && watch.is_none()) {
                Slot::Found(count) => return Ok(Some(count)),
                Slot::Fill(filling) => break Some(filling),
                Slot::Busy(_) if !wait => return Ok(None),
                Slot::Busy(Some(waiter)) if watch.is_some() => {
                    let watch = watch.expect("a bounded cache wait");
                    let value = waiter.wait_watching(watch).map_err(TokenError::from_stop)?;
                    if let Some(crate::services::cache::Tier1Value::TokenCount(count)) = value {
                        return Ok(Some(count));
                    }
                }
                Slot::Busy(_) => break None,
            }
        };
        let shared = cache::active_shared();
        if let Some(tier) = &shared
            && let Some(count) = cache::shared_counts(tier, &[*key])?[0]
        {
            if let Some(filling) = filling {
                filling.count(count);
            }
            return Ok(Some(count));
        }
        let count = count()?;
        if let Some(filling) = filling {
            filling.count(count);
        }
        if let Some(tier) = &shared {
            cache::store_shared_count(tier, key, count)?;
        }
        Ok(Some(count))
    }

    /// One fit block's exact count, using the existing block-count cache. With `wait` false,
    /// return `None` while another thread counts it (`tokens::at_once`).
    ///
    /// # Errors
    ///
    /// As `text_counts`.
    pub(super) fn fit_count_with(
        &self,
        block: &str,
        wait: bool,
        digest: impl FnOnce() -> cache::Key,
    ) -> Result<Option<usize>, TokenError> {
        let key = cache::block_count_digest_key(self.digest, &digest());
        self.count_once_using(&key, wait, None, || self.fit_count(block))
    }

    /// The size of a text whose blocks are `blocks`, exact when it is at most `cap`; past the
    /// cap, a lower bound of the count that exceeds it. Decided by the proofs of S-E-44 before
    /// anything is encoded: cached counts and the width bound of uncounted blocks first, then,
    /// with a `cover` memo, the cover bound of the largest uncounted block, then counts in
    /// order, stopping once the counted sum and the remaining blocks' bounds pass the cap.
    /// Each block's key is computed once.
    ///
    /// # Errors
    ///
    /// As `text_counts`.
    pub fn sized(
        &self,
        blocks: &[&str],
        cap: usize,
        cover: Option<&mut CoverMemo>,
    ) -> Result<usize, TokenError> {
        self.sized_with(blocks, cap, cover, true).map(waited)
    }

    /// As [`LocalTokenizer::sized`]; with `wait` false, `None` when it reaches a block another
    /// thread is counting (`tokens::at_once`). The counts it made are kept.
    ///
    /// # Errors
    ///
    /// As `text_counts`.
    pub(crate) fn sized_with(
        &self,
        blocks: &[&str],
        cap: usize,
        cover: Option<&mut CoverMemo>,
        wait: bool,
    ) -> Result<Option<usize>, TokenError> {
        if self.counts_code_points {
            return Ok(Some(blocks.iter().fold(0usize, |count, block| {
                count.saturating_add(block.chars().count())
            })));
        }
        if !self.caches() {
            // Exact host counts can answer later fits at different caps. Use the capped
            // path when the configured width can prove a text exceeds the limit.
            let cap = if self.width.is_some() {
                cap
            } else {
                usize::MAX
            };
            return Ok(Some(self.block_counts_up_to(blocks, cap)?.iter().sum()));
        }
        let tier1 = cache::active_tier1();
        let mut known = 0usize;
        let mut lower = 0usize;
        let mut pending: Vec<(cache::Key, &str, usize)> = Vec::new();
        for block in blocks {
            let key = cache::block_count_key(self.digest, block);
            if let Some(count) = cache::block_count(&tier1, &key) {
                known = known.saturating_add(count);
            } else {
                let bound = self.width.map_or(0, |w| block.chars().count().div_ceil(w));
                lower += bound;
                pending.push((key, block, bound));
            }
        }
        if known.saturating_add(lower) > cap {
            return Ok(Some(known.saturating_add(lower)));
        }
        if let Some(memo) = cover
            && let Some((key, block, bound)) = pending.iter_mut().max_by_key(|(_, b, _)| b.len())
            && let Some(fewest) = self.cover_floor(key, block, memo)
            && fewest > *bound
        {
            lower += fewest - *bound;
            *bound = fewest;
            if known.saturating_add(lower) > cap {
                return Ok(Some(known.saturating_add(lower)));
            }
        }
        let mut total = known;
        for (key, block, bound) in pending {
            let Some(count) = self.count_once(&key, block, wait)? else {
                return Ok(None);
            };
            total = total.saturating_add(count);
            lower -= bound;
            if total.saturating_add(lower) > cap {
                return Ok(Some(total.saturating_add(lower)));
            }
        }
        Ok(Some(total))
    }

    /// Whether a text whose blocks are `blocks` counts at most `room` tokens, by [`sized`]'s
    /// proofs. The answer is the whole count's.
    ///
    /// # Errors
    ///
    /// As `text_counts`.
    ///
    /// [`sized`]: LocalTokenizer::sized
    pub fn fits(&self, blocks: &[&str], room: usize) -> Result<bool, TokenError> {
        if blocks.iter().any(|block| self.words_exceed(block, room)) {
            return Ok(false);
        }
        Ok(self.sized(blocks, room, None)? <= room)
    }

    /// The count of `text` with the special tokens the tokenizer adds, as a count-only encode
    /// gives it, from the count cache.
    ///
    /// # Errors
    ///
    /// As `text_counts`.
    pub fn special_count(&self, text: &str) -> Result<usize, TokenError> {
        self.special_count_with_digest(text, true, || text_digest(text))
            .map(waited)
    }

    /// As [`LocalTokenizer::special_count`]; with `wait` false, `None` when another thread is
    /// counting the text (`tokens::at_once`).
    ///
    /// # Errors
    ///
    /// As `text_counts`.
    pub(super) fn special_count_with_digest(
        &self,
        text: &str,
        wait: bool,
        digest: impl FnOnce() -> cache::Key,
    ) -> Result<Option<usize>, TokenError> {
        let tokenizer = match &self.engine {
            Engine::Local(tokenizer) => tokenizer,
            Engine::Calls(answers) => return Ok(Some(answers.encoding(text)?.ids.len())),
        };
        let tier1 = cache::active_tier1();
        let filling = match cache::special_count_digest_slot(&tier1, self.digest, &digest(), wait) {
            Slot::Found(found) => return Ok(Some(found)),
            Slot::Fill(filling) => Some(filling),
            Slot::Busy(_) if !wait => return Ok(None),
            Slot::Busy(_) => None,
        };
        let count = self.local_count(tokenizer, text, true)?;
        if let Some(filling) = filling {
            filling.count(count);
        }
        Ok(Some(count))
    }

    /// The rendering of a request by the chat template: the messages (each tool call's
    /// arguments read by S-E-65's reader), the tools, a generation prompt and the special
    /// tokens.
    ///
    /// # Errors
    ///
    /// `token_count_unavailable` for a request with media (S-E-42), `configuration` for a
    /// tokenizer with no chat template, `invalid_input` when the template refuses (S-E-64).
    pub fn render_request(
        &self,
        messages: &[Value],
        tools: &[Value],
    ) -> Result<String, TokenError> {
        if messages.iter().any(holds_media) {
            return Err(TokenError::new(
                "token_count_unavailable",
                format!(
                    "Tokenizer {} cannot count a request that carries media",
                    self.source
                ),
            ));
        }
        let Some(template) = &self.template else {
            return Err(TokenError::configuration(format!(
                "tokenizer {} publishes no chat template, which a count of a request renders",
                self.source
            )));
        };
        template.render(messages, Some(tools), true).map_err(|e| {
            TokenError::invalid_input(format!(
                "The chat template of tokenizer {} refused the request: {e}",
                self.source
            ))
        })
    }

    /// The request count (S-E-39): the rendering's tokens, plus `margin` once and
    /// `margin_per_message` for each message.
    ///
    /// # Errors
    ///
    /// As `render_request`.
    pub fn request_count(
        &self,
        messages: &[Value],
        tools: &[Value],
        margins: Margins,
    ) -> Result<usize, TokenError> {
        let rendering = self.render_request(messages, tools)?;
        self.rendering_count(&rendering)?
            .checked_add(margins.of(messages.len())?)
            .ok_or_else(overflow)
    }
}

/// The margins a local request count adds (S-E-39): `tokens.margin` once (default 100) and
/// `tokens.margin_per_message` for each message (default 10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Margins {
    /// Once per request.
    pub once: usize,
    /// Per message.
    pub per_message: usize,
}

impl Default for Margins {
    fn default() -> Margins {
        Margins {
            once: 100,
            per_message: 10,
        }
    }
}

impl Margins {
    /// An alias's margins: its `tokens` settings, else the defaults.
    #[must_use]
    pub fn of_alias(tokens: &crate::config::TokensConfig) -> Margins {
        let defaults = Margins::default();
        Margins {
            once: tokens
                .margin
                .and_then(|m| usize::try_from(m).ok())
                .unwrap_or(defaults.once),
            per_message: tokens
                .margin_per_message
                .and_then(|m| usize::try_from(m).ok())
                .unwrap_or(defaults.per_message),
        }
    }

    /// The margins of a request of `messages` messages.
    ///
    /// # Errors
    ///
    /// `invalid_input` when the margins overflow 64 bits.
    pub fn of(self, messages: usize) -> Result<usize, TokenError> {
        self.per_message
            .checked_mul(messages)
            .and_then(|m| m.checked_add(self.once))
            .ok_or_else(overflow)
    }
}

fn overflow() -> TokenError {
    TokenError::invalid_input("the request count, with its margins, overflows 64 bits")
}

/// Whether a message's content holds a part other than text.
fn holds_media(message: &Value) -> bool {
    let content = message
        .get_item(&Value::from("content"))
        .unwrap_or(Value::UNDEFINED);
    content.kind() == ValueKind::Seq
        && content.try_iter().is_ok_and(|mut parts| {
            parts.any(|part| {
                part.kind() == ValueKind::Map
                    && part
                        .get_item(&Value::from("type"))
                        .ok()
                        .and_then(|t| t.as_str().map(|s| s != "text"))
                        .unwrap_or(true)
            })
        })
}

#[cfg(test)]
mod pinned_oracle {
    use std::fmt::Write as _;

    use super::*;

    #[derive(serde::Deserialize)]
    struct Fixture {
        name: String,
        cases: Vec<Case>,
    }

    #[derive(serde::Deserialize)]
    struct Case {
        text: String,
        repeat: usize,
        count: usize,
        ids: String,
        offsets: String,
    }

    fn digest<const N: usize>(bytes: impl IntoIterator<Item = [u8; N]>) -> String {
        let mut hash = Sha256::new();
        for word in bytes {
            hash.update(word);
        }
        let mut hex = String::with_capacity(64);
        for byte in hash.finalize() {
            write!(hex, "{byte:02x}").expect("writing to a String");
        }
        hex
    }

    #[test]
    fn pinned_tokenizer_matches_python_encoding_bytes() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let fixtures: Vec<Fixture> = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/pinned_tokenizer_oracle.json"
        )))
        .expect("valid Python 0.23.2 fixture");
        for fixture in fixtures {
            let bytes = std::fs::read(path.join(&fixture.name).join("tokenizer.json"))
                .expect("tokenizer fixture");
            let sha256 = Sha256::digest(&bytes).into();
            let tokenizer = LocalTokenizer::load_pinned(&fixture.name, bytes, sha256)
                .expect("valid pin")
                .0;
            for (index, case) in fixture.cases.into_iter().enumerate() {
                let text = case.text.repeat(case.repeat);
                let encoded = tokenizer.encode(&text).expect("encoding");
                let where_at = format!("{} input {index}", fixture.name);
                assert_eq!(
                    digest(encoded.ids.iter().map(|id| id.to_le_bytes())),
                    case.ids,
                    "{where_at}: ID bytes"
                );
                assert_eq!(
                    digest(
                        encoded
                            .offsets
                            .iter()
                            .flat_map(|&(start, end)| [start as u64, end as u64])
                            .map(u64::to_le_bytes)
                    ),
                    case.offsets,
                    "{where_at}: offset bytes"
                );
                assert_eq!(
                    tokenizer
                        .pinned_ids(&text)
                        .expect("ID-only encoding")
                        .as_ref(),
                    &encoded.ids,
                    "{where_at}: IDs-only bytes"
                );
                assert_eq!(
                    tokenizer.text_count(&text).expect("count without specials"),
                    case.count,
                    "{where_at}"
                );
            }
        }
    }
}

#[cfg(all(test, feature = "fakes"))]
mod tests {
    use std::io::{BufReader, Read as _};
    use std::sync::Barrier;

    use super::*;
    use crate::tokens::split::{
        self, Anchor, CutKeep, Measure, Read, SplitMessage, SplitSettings, TextForm,
    };

    #[test]
    #[ignore = "requires an encoding oracle directory in QUARRY_PIN_PARITY_DIR"]
    fn pinned_tokenizer_matches_release_encoding_bytes() {
        type Oracle = Vec<(PathBuf, Vec<(String, usize, usize)>)>;
        let root =
            PathBuf::from(std::env::var_os("QUARRY_PIN_PARITY_DIR").expect("oracle directory"));
        let groups: Oracle = serde_json::from_slice(
            &std::fs::read(root.join("manifest.json")).expect("oracle manifest"),
        )
        .expect("valid manifest");
        assert!(
            groups.iter().any(|(_, samples)| !samples.is_empty()),
            "oracle manifest has no text samples"
        );
        for (asset, samples) in groups {
            let bytes = std::fs::read(&asset).expect("tokenizer asset");
            let sha256 = Sha256::digest(&bytes).into();
            let tokenizer = LocalTokenizer::load_pinned("oracle asset", bytes, sha256)
                .expect("valid pin")
                .0;
            for (name, tokens, count) in samples {
                let text =
                    std::fs::read_to_string(root.join(format!("{name}.txt"))).expect("case text");
                let encoded = tokenizer.encode(&text).expect("encoding");
                assert_eq!(encoded.ids.len(), tokens, "{name}: ID count");
                assert_eq!(
                    tokenizer.pinned_ids(&text).expect("IDs").as_ref(),
                    &encoded.ids,
                    "{name}: IDs-only encoding"
                );
                assert_eq!(
                    tokenizer.text_count(&text).expect("count"),
                    count,
                    "{name}: count without special tokens"
                );
                let file =
                    std::fs::File::open(root.join(format!("{name}.bin"))).expect("oracle bytes");
                let mut oracle = BufReader::new(file);
                let mut id = [0; 4];
                for (at, expected) in encoded.ids.into_iter().enumerate() {
                    oracle.read_exact(&mut id).expect("oracle ID");
                    assert_eq!(expected.to_le_bytes(), id, "{name}: ID {at}");
                }
                let mut offset = [0; 8];
                for (at, expected) in encoded
                    .offsets
                    .into_iter()
                    .flat_map(|(a, b)| [a, b])
                    .enumerate()
                {
                    oracle.read_exact(&mut offset).expect("oracle offset");
                    assert_eq!(
                        (expected as u64).to_le_bytes(),
                        offset,
                        "{name}: offset {at}"
                    );
                }
                assert_eq!(oracle.read(&mut offset).expect("end of oracle file"), 0);
            }
        }
    }

    /// A tokenizer of one token per character whose cache keys no other test shares: `name`
    /// makes its digest.
    fn characters(name: &str) -> Arc<LocalTokenizer> {
        let mut vocab = serde_json::Map::new();
        vocab.insert("[UNK]".into(), 0.into());
        for (id, c) in (' '..='~').enumerate() {
            vocab.insert(c.to_string(), (id + 1).into());
        }
        let tokenizer = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "."},
                              "behavior": "Isolated", "invert": false},
            "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"}
        });
        let digest: [u8; 32] = Sha256::digest(name.as_bytes()).into();
        Arc::new(
            LocalTokenizer::read(
                name,
                tokenizer.to_string().as_bytes(),
                (digest, digest),
                None,
                None,
                FileMode::Local,
            )
            .expect("loads"),
        )
    }

    /// How much smaller the two-thread tests' texts are under Miri, where the full ones did
    /// not finish in 50 minutes each on the AWS build node; the cache and the cuts behave
    /// alike at either size.
    const MIRI_SHRINK: usize = if cfg!(miri) { 10 } else { 1 };

    /// `work` on two threads at once.
    fn at_once<T: Send>(work: impl Fn() -> T + Sync) -> (T, T) {
        let barrier = Barrier::new(2);
        std::thread::scope(|scope| {
            let both = [(); 2].map(|()| {
                scope.spawn(|| {
                    barrier.wait();
                    work()
                })
            });
            let [a, b] = both.map(|thread| thread.join().expect("a reader"));
            (a, b)
        })
    }

    #[test]
    fn two_threads_counting_one_cold_block_encode_it_once() {
        let tokenizer = characters("one cold block");
        let block = "abcdefgh".repeat(8 * 1024 / MIRI_SHRINK);
        let (a, b) = at_once(|| tokenizer.block_counts(&[&block]).expect("counts"));
        assert_eq!((a, b), (vec![block.len()], vec![block.len()]));
        assert_eq!(tokenizer.encoded().0, 1, "one encode for both");
    }

    #[test]
    fn two_threads_splitting_one_cold_conversation_make_each_cut_and_plan_once() {
        let texts: Vec<String> = (0..6)
            .map(|i| {
                format!(
                    "{i} {}",
                    "words of a long message ".repeat(80 / MIRI_SHRINK)
                )
            })
            .collect();
        let input: Vec<SplitMessage<'_>> = texts
            .iter()
            .map(|text| SplitMessage {
                role: "user",
                text,
                cuttable: true,
                wire: Value::from_pairs([
                    ("role", Value::from("user")),
                    ("content", Value::from(text.as_str())),
                ]),
            })
            .collect();
        let settings = SplitSettings {
            limit: 500 / MIRI_SHRINK,
            overlap: 0,
            anchor: Anchor::End,
            cut_keep: CutKeep::None,
            most: None,
        };
        // A whole read makes a plan; a bounded one makes cuts and counts only.
        for read in [Read::All, Read::Newest(2)] {
            let alone = characters(&format!("split alone {read:?}"));
            let measure = Measure::Texts(
                Arc::clone(&alone),
                TextForm::bind(
                    crate::extension::RecordPlan {
                        render: crate::extension::Render::Json,
                        skip_empty: true,
                        separator: crate::extension::Separator::Each(", ".to_owned()),
                        after_space: true,
                        fit: crate::extension::Fit::Escaped(2),
                    },
                    String::new(),
                )
                .unwrap(),
            );
            let expected = split::split(&input, &[], &measure, settings, read)
                .expect("splits")
                .chunks;
            let wanted = match read {
                Read::Newest(n) => expected.len() == n,
                _ => expected.len() > input.len(),
            };
            assert!(
                wanted,
                "{read:?}: messages are cut, {} chunks",
                expected.len()
            );
            let shared = characters(&format!("split shared {read:?}"));
            let measure = Measure::Texts(
                Arc::clone(&shared),
                TextForm::bind(
                    crate::extension::RecordPlan {
                        render: crate::extension::Render::Json,
                        skip_empty: true,
                        separator: crate::extension::Separator::Each(", ".to_owned()),
                        after_space: true,
                        fit: crate::extension::Fit::Escaped(2),
                    },
                    String::new(),
                )
                .unwrap(),
            );
            let (a, b) = at_once(|| {
                split::split(&input, &[], &measure, settings, read)
                    .expect("splits")
                    .chunks
            });
            assert_eq!((&a, &b), (&expected, &expected), "{read:?}");
            assert_eq!(
                shared.encoded(),
                alone.encoded(),
                "{read:?}: both threads together encode what one alone does"
            );
        }
    }
}
