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

//! File-backed tokenizer limits.

use quarry::tokens::LocalTokenizer;

#[test]
fn unigram_vocabulary_limit_counts_decoded_bytes() {
    let tokenizer = |count| {
        format!(
            r#"{{"model":{{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["a",-0.1],["{}",-1.0]]}}}}"#,
            r"\u00e9".repeat(count)
        )
    };
    let accepted = LocalTokenizer::from_file_bytes(tokenizer(512).as_bytes())
        .expect("a token of 1024 decoded bytes loads");
    assert_eq!(accepted.text_count("a").expect("the tokenizer counts"), 1);

    let Err(error) = LocalTokenizer::from_file_bytes(tokenizer(513).as_bytes()) else {
        panic!("a token of 1026 decoded bytes loaded");
    };
    assert_eq!(error.code, "configuration");
    assert!(error.message.contains("Unigram trie depth"), "{error:?}");
}
