// Copyright 2026 Cisco Systems, Inc. and its affiliates
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::de::IgnoredAny;
use serde::{Deserialize, Deserializer};
use serde_json::value::RawValue;
use tokenizers::models::{ModelWrapper, TrainerWrapper, bpe::BPE};
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::processors::PostProcessorWrapper;
use tokenizers::{DecoderWrapper, Model, NormalizerWrapper, Token, Tokenizer, TokenizerImpl};

type LoadingTokenizer = TokenizerImpl<
    DirectModel,
    NormalizerWrapper,
    PreTokenizerWrapper,
    PostProcessorWrapper,
    DecoderWrapper,
>;

/// A model built from the tokenizer file's bytes. Keep the library's tokenizer envelope and
/// model implementations while avoiding the generic JSON tree the tagged model reader creates.
#[derive(Debug)]
struct DirectModel(ModelWrapper);

impl<'de> Deserialize<'de> for DirectModel {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // Only standard tagged BPE takes the direct path. The full tokenizer reader
        // preserves legacy layouts, duplicate-field handling, and the JSON depth limit.
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct BpeFields<'a> {
            #[serde(rename = "type")]
            kind: &'a str,
            dropout: Option<IgnoredAny>,
            #[serde(rename = "unk_token")]
            _unk_token: Option<IgnoredAny>,
            #[serde(rename = "continuing_subword_prefix")]
            _continuing_subword_prefix: Option<IgnoredAny>,
            #[serde(rename = "end_of_word_suffix")]
            _end_of_word_suffix: Option<IgnoredAny>,
            #[serde(rename = "fuse_unk")]
            _fuse_unk: Option<IgnoredAny>,
            #[serde(rename = "byte_fallback")]
            _byte_fallback: Option<IgnoredAny>,
            #[serde(rename = "ignore_merges")]
            _ignore_merges: Option<IgnoredAny>,
            #[serde(rename = "vocab")]
            _vocab: IgnoredAny,
            #[serde(rename = "merges")]
            _merges: IgnoredAny,
        }

        let raw = <&RawValue>::deserialize(deserializer)?;
        let source = raw.get();
        let fields =
            serde_json::from_str::<BpeFields<'_>>(source).map_err(serde::de::Error::custom)?;
        // The tagged model reader parses dropout through f64 before narrowing to f32.
        // Preserve that rounding for every explicit number, even one that becomes zero.
        if fields.kind != "BPE" || fields.dropout.is_some() {
            return Err(serde::de::Error::custom(
                "model requires the tokenizer reader",
            ));
        }
        let mut model = serde_json::from_str::<BPE>(source).map_err(serde::de::Error::custom)?;
        model.resize_cache(0);
        Ok(Self(ModelWrapper::BPE(model)))
    }
}

impl From<DirectModel> for ModelWrapper {
    fn from(loaded: DirectModel) -> Self {
        loaded.0
    }
}

pub(super) fn load(bytes: &[u8]) -> tokenizers::Result<Tokenizer> {
    if let Ok(tokenizer) = serde_json::from_slice::<LoadingTokenizer>(bytes) {
        return Ok(tokenizer.into());
    }
    // Keep the upstream diagnostic for invalid files. Its reader also owns any
    // tolerated legacy input the direct reader cannot represent.
    let mut tokenizer = Tokenizer::from_bytes(bytes)?;
    let mut model = tokenizer.get_model().clone();
    disable_word_cache(&mut model);
    tokenizer.with_model(model);
    Ok(tokenizer)
}

fn disable_word_cache(model: &mut ModelWrapper) {
    // Tier 1 owns the tokenizer's cross-scan results.
    model.clear_cache();
    model.resize_cache(0);
}

impl Model for DirectModel {
    type Trainer = TrainerWrapper;

    fn tokenize(&self, text: &str) -> tokenizers::Result<Vec<Token>> {
        self.0.tokenize(text)
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.0.id_to_token(id)
    }

    fn get_vocab(&self) -> HashMap<String, u32> {
        self.0.get_vocab()
    }

    fn get_vocab_size(&self) -> usize {
        self.0.get_vocab_size()
    }

    fn save(&self, folder: &Path, prefix: Option<&str>) -> tokenizers::Result<Vec<PathBuf>> {
        self.0.save(folder, prefix)
    }

    fn get_trainer(&self) -> Self::Trainer {
        self.0.get_trainer()
    }
}
