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

//! The evidence redactor (S-D-37): before an excerpt of conversation text enters evidence,
//! each secret pattern, in order, replaces each of its matches with `«redacted»`, reading the
//! output of the one before. Each `\b` is written `(?-u:\b)`, the ASCII word boundary.

use regex_automata::meta::Regex;

use super::dialect;
use crate::foundation::process::PerProcess;

/// The secret patterns, in order: AWS access key IDs, JSON Web Tokens, private key headers
/// and hex strings of 32 or more digits.
const SECRETS: [&str; 4] = [
    r"(?-u:\b)(?:AKIA|ASIA)[0-9A-Z]{16}(?-u:\b)",
    r"(?-u:\b)eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+(?-u:\b)",
    r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
    r"(?-u:\b)[0-9a-fA-F]{32,}(?-u:\b)",
];

/// What a redacted match reads.
pub const REDACTED: &str = "«redacted»";

/// `text` with every secret pattern's matches replaced.
///
/// # Panics
///
/// Never: each secret pattern compiles.
#[must_use]
pub fn redact(text: &str) -> String {
    static COMPILED: PerProcess<Vec<Regex>> = PerProcess::new();
    let compiled = COMPILED.get(|| {
        SECRETS
            .iter()
            .map(|pattern| dialect::compile(pattern, false).expect("each secret pattern compiles"))
            .collect()
    });
    let mut out = text.to_owned();
    for regex in compiled {
        let mut matches = regex.find_iter(out.as_str()).peekable();
        if matches.peek().is_some() {
            let mut redacted = String::with_capacity(out.len());
            let mut last = 0;
            for found in matches {
                redacted.push_str(&out[last..found.start()]);
                redacted.push_str(REDACTED);
                last = found.end();
            }
            redacted.push_str(&out[last..]);
            out = redacted;
        }
    }
    out
}

/// The longest excerpt, in characters (S-G-37).
const EXCERPT: usize = 160;

/// The bytes a bounded excerpt first reads; the window doubles while the excerpt is short.
const WINDOW: usize = 1024;

/// The longest secret match that holds ASCII whitespace, a private key header, is shorter
/// than this many bytes; every other secret match holds none.
const HEADER_REACH: usize = 64;

/// An excerpt of one field's text (S-G-41): the text redacted whole, then newline, carriage
/// return and tab written as `\n`, `\r`, `\t`, then, past 160 characters, its first 159
/// followed by `…`.
///
/// It reads a bounded prefix of a long text: the prefix ends at an ASCII whitespace byte no
/// private key header starts within [`HEADER_REACH`] bytes before, which no secret match
/// crosses and at which every ASCII word boundary reads as at the text's end, so redacting
/// the prefix gives the start of the whole text's redaction. The prefix doubles until its
/// excerpt is cut, or is the whole text.
#[must_use]
pub fn excerpt(text: &str) -> String {
    excerpt_checked(text).0
}

/// Like [`excerpt`], also reporting whether redaction or the excerpt cap lost information from
/// `text` (plain control-character escaping is lossless).
#[must_use]
pub fn excerpt_checked(text: &str) -> (String, bool) {
    let mut window = WINDOW;
    let mut changed = false;
    loop {
        let Some(end) = boundary(text, window) else {
            let redacted = redact(text);
            changed |= redacted != text;
            let (out, cut) = written(&redacted);
            return (out, changed || cut);
        };
        let prefix = &text[..end];
        let redacted = redact(prefix);
        changed |= redacted != prefix;
        let (out, cut) = written(&redacted);
        if cut {
            return (out, true);
        }
        window = end.saturating_mul(2);
    }
}

/// The first byte at or past `from` where a prefix of `text` may end for [`excerpt`]: an
/// ASCII whitespace byte with no `-----BEGIN` in the [`HEADER_REACH`] bytes before it.
fn boundary(text: &str, from: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    (from..bytes.len()).find(|&at| {
        bytes[at].is_ascii_whitespace()
            && !bytes[at.saturating_sub(HEADER_REACH)..at]
                .windows(10)
                .any(|window| window == b"-----BEGIN")
    })
}

/// Redacted text with newline, carriage return and tab written out, and whether it was
/// longer than [`EXCERPT`] characters, in which case it is cut to its first 159 and `…`.
fn written(redacted: &str) -> (String, bool) {
    let mut out = String::new();
    let mut count = 0;
    for character in redacted.chars() {
        match character {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
        count += if matches!(character, '\n' | '\r' | '\t') {
            2
        } else {
            1
        };
        if count > EXCERPT {
            let mut cut: String = out.chars().take(EXCERPT - 1).collect();
            cut.push('…');
            return (cut, true);
        }
    }
    (out, false)
}

#[cfg(test)]
mod tests {
    use super::{excerpt, redact};

    #[test]
    fn excerpts_are_redacted_escaped_and_cut() {
        // S-G-41's cases.
        assert_eq!(
            excerpt("my key AKIAABCDEFGHIJKLMNOP\nnext"),
            "my key «redacted»\\nnext"
        );
        let long = format!("key {}", "x".repeat(200));
        assert_eq!(excerpt(&long), format!("key {}…", "x".repeat(155)));
        assert_eq!(
            excerpt(&format!(
                "key {} {}",
                "a".repeat(150),
                "0123456789abcdef".repeat(3)
            )),
            "key «redacted» «redacted»"
        );
        assert_eq!(
            excerpt("key eyJhbGciOi.eyJzdWIiOiIx.c2lnbmF0dXJl"),
            "key «redacted»"
        );
        assert_eq!(excerpt("key éAKIAABCDEFGHIJKLMNOP"), "key é«redacted»");
    }

    /// S-G-41's definition, read whole: the reference the bounded formatter must equal.
    fn whole(text: &str) -> String {
        let mut out = String::new();
        for character in redact(text).chars() {
            match character {
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                other => out.push(other),
            }
        }
        if out.chars().count() > 160 {
            let mut cut: String = out.chars().take(159).collect();
            cut.push('…');
            return cut;
        }
        out
    }

    #[test]
    fn a_bounded_excerpt_equals_whole_text_redaction() {
        // Texts past the first window whose secrets, private key headers, escapes and
        // whitespace fall around every place the formatter may cut, built from a fixed
        // sequence so each run reads the same texts.
        let pieces = [
            " ",
            "\n",
            "\t",
            "word",
            "é",
            "AKIAABCDEFGHIJKLMNOP",
            "0123456789abcdef0123456789abcdef",
            "eyJhbGciOi.eyJzdWIiOiIx.c2lnbmF0dXJl",
            "-----BEGIN RSA PRIVATE KEY-----",
            "-----BEGIN OPENSSH PRIVATE KEY-----",
            "x",
        ];
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        for _ in 0..400 {
            let mut text = String::new();
            let length = 900 + usize::try_from(state % 3000).expect("small");
            while text.len() < length {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let piece = pieces[usize::try_from(state % 11).expect("small")];
                // Long runs of one piece push a cut past the next whitespace.
                let times = 1 + usize::try_from((state >> 8) % 40).expect("small");
                text.push_str(&piece.repeat(if piece.len() == 1 { times } else { 1 }));
            }
            assert_eq!(excerpt(&text), whole(&text), "{text:?}");
        }
        // A header that ends just past the first window, and text with no whitespace.
        let header = format!(
            "{}-----BEGIN RSA PRIVATE KEY-----{}",
            "a".repeat(1010),
            "b ".repeat(200)
        );
        assert_eq!(excerpt(&header), whole(&header));
        let solid = "0".repeat(5000);
        assert_eq!(excerpt(&solid), whole(&solid));
        // Redaction shrinks each window's text below the cut, so the window grows.
        let shrinking = format!("{} ", "0123456789abcdef".repeat(40)).repeat(30);
        assert_eq!(excerpt(&shrinking), whole(&shrinking));
    }

    #[test]
    fn secrets_are_masked_as_s_d_37_writes() {
        assert_eq!(
            redact("my key AKIAABCDEFGHIJKLMNOP here"),
            "my key «redacted» here"
        );
        // S-D-37b: the boundary is ASCII, so a secret after a non-ASCII letter is masked.
        assert_eq!(redact("key éAKIAABCDEFGHIJKLMNOP"), "key é«redacted»");
        assert_eq!(
            redact("key 0123456789abcdef0123456789abcdef and 0123456789abcdef"),
            "key «redacted» and 0123456789abcdef"
        );
        assert_eq!(redact("-----BEGIN RSA PRIVATE KEY-----"), "«redacted»");
    }
}
