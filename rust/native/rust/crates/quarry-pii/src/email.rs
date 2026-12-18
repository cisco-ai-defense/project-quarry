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

//! The `email` check finds a domain under a public suffix in the list that tldextract 5.3.1
//! bundles. This crate embeds the same list (`data/public_suffix_list.dat`, SHA-256
//! `b69315c0...4a38`, Mozilla Public License 2.0). The match's text is read as tldextract's
//! `extract_str` reads a URL: its lenient host, dots of other scripts made ASCII, labels
//! lowercased and `xn--` labels matched against the canonical Punycode A-labels of the list's
//! non-ASCII public suffixes, then the longest public suffix, private domains left out; the
//! check holds when a non-empty domain label precedes the suffix.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;

use idna::punycode::{decode_to_string, encode_str};

/// The public suffix list tldextract 5.3.1 bundles.
const LIST: &str = include_str!("../data/public_suffix_list.dat");
/// Where the list's private domains begin.
const PRIVATE: &str = "// ===BEGIN PRIVATE DOMAINS===";
/// Label separators normalized to `.` by tldextract.
const DOTS: [char; 4] = ['.', '\u{3002}', '\u{ff0e}', '\u{ff61}'];

/// A node of the reversed-label trie.
#[derive(Default)]
struct Node {
    children: HashMap<String, Node>,
    end: bool,
}

/// The compiled public suffix trie and its canonical Punycode A-label lookup table.
///
/// Pre-indexing the list's ~468 non-ASCII labels once at startup keeps runtime lookups O(1)
/// and avoids running O(L^2) RFC 3492 Punycode decode/re-encode on untrusted oversized `xn--`
/// labels.
struct Trie {
    root: Node,
    puny_to_unicode: HashMap<String, String>,
    max_key_bytes: usize,
}

fn trie() -> &'static Trie {
    static TRIE: OnceLock<Trie> = OnceLock::new();
    TRIE.get_or_init(|| {
        let public = LIST.split(PRIVATE).next().unwrap_or("");
        let mut root = Node::default();
        let mut puny_to_unicode = HashMap::new();
        let mut max_key_bytes = 0usize;
        for line in public.lines() {
            let Some(suffix) = suffix_of(line) else {
                continue;
            };
            let mut node = &mut root;
            for label in suffix.split('.').rev() {
                max_key_bytes = max_key_bytes.max(label.len());
                let bare = label.strip_prefix('!').unwrap_or(label);
                if !bare.is_ascii()
                    && let Some(encoded) = encode_str(bare)
                    && !encoded.is_empty()
                    && !encoded.ends_with('-')
                    && decode_to_string(&encoded).as_deref() == Some(bare)
                {
                    let a_label = format!("xn--{encoded}");
                    max_key_bytes = max_key_bytes.max(a_label.len());
                    puny_to_unicode.insert(a_label, bare.to_owned());
                }
                node = node.children.entry(label.to_owned()).or_default();
            }
            node.end = true;
        }
        Trie {
            root,
            puny_to_unicode,
            max_key_bytes,
        }
    })
}

/// tldextract's `PUBLIC_SUFFIX_RE` on one line: `[.*!]*\w\S*` at its start.
fn suffix_of(line: &str) -> Option<&str> {
    let start = line.len() - line.trim_start_matches(['.', '*', '!']).len();
    let first = line[start..].chars().next()?;
    if !(first.is_alphanumeric() || first == '_') {
        return None;
    }
    let end = line.find(char::is_whitespace).unwrap_or(line.len());
    Some(&line[..end])
}

/// Python's `str.isspace`.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// tldextract's `lenient_netloc`.
fn netloc(url: &str) -> &str {
    let rest = schemeless(url);
    let rest = rest.split('/').next().unwrap_or("");
    let rest = rest.split('?').next().unwrap_or("");
    let rest = rest.split('#').next().unwrap_or("");
    let after = rest.rsplit('@').next().unwrap_or("");
    if after.starts_with('[')
        && let Some(close) = after.find(']')
    {
        return &after[..=close];
    }
    let host = after.split(':').next().unwrap_or("");
    host.trim_matches(is_space)
        .trim_end_matches(['.', '\u{3002}', '\u{ff0e}', '\u{ff61}'])
}

/// tldextract's `_schemeless_url`.
fn schemeless(url: &str) -> &str {
    match url.find("//") {
        Some(0) => &url[2..],
        Some(at)
            if at >= 2
                && url[..at].ends_with(':')
                && url[..at - 1]
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"+-.".contains(&b)) =>
        {
            &url[at + 2..]
        }
        _ => url,
    }
}

/// Whether tldextract finds a fully qualified domain name in `text`.
#[must_use]
pub fn has_fqdn(text: &str) -> bool {
    let raw_host = netloc(text);
    if raw_host.starts_with('[') && raw_host.ends_with(']') && raw_host.len() >= 4 {
        let inner = &raw_host[1..raw_host.len() - 1];
        if inner.contains(':') {
            let normalized: Cow<'_, str> = if inner.contains(['\u{3002}', '\u{ff0e}', '\u{ff61}']) {
                Cow::Owned(
                    inner
                        .chars()
                        .map(|c| match c {
                            '\u{3002}' | '\u{ff0e}' | '\u{ff61}' => '.',
                            other => other,
                        })
                        .collect(),
                )
            } else {
                Cow::Borrowed(inner)
            };
            if crate::checks::ip_address(&normalized) {
                return false;
            }
        }
    }

    let trie = trie();
    let mut node = &trie.root;
    let mut suffix_len = 0usize;
    let mut matched = 0usize;
    let mut any_non_empty = false;
    let mut suffix_non_empty = false;

    for label in raw_host.rsplit(DOTS) {
        if let Some(next) = lookup_child(trie, node, label) {
            matched += 1;
            any_non_empty |= !label.is_empty();
            node = next;
            if node.end {
                suffix_len = matched;
                suffix_non_empty = any_non_empty || matched >= 2;
            }
            continue;
        }
        if node.children.contains_key("*") {
            if has_exception(trie, node, label) {
                suffix_len = matched;
                suffix_non_empty = any_non_empty || matched >= 2;
            } else {
                suffix_len = matched + 1;
                suffix_non_empty = any_non_empty || !label.is_empty() || matched + 1 >= 2;
            }
            break;
        }
        break;
    }

    if suffix_len == 0 || !suffix_non_empty {
        return false;
    }
    raw_host
        .rsplit(DOTS)
        .nth(suffix_len)
        .is_some_and(|domain| !domain.is_empty())
}

/// Calls `f` with the normalized lookup key for `label` when `label` can possibly match a
/// public suffix entry or exception in `trie`, skipping oversized labels without allocating.
fn with_candidate_key<R>(trie: &Trie, label: &str, f: impl FnOnce(&str) -> R) -> Option<R> {
    if label.is_ascii() {
        if label.len() > trie.max_key_bytes {
            return None;
        }
        let mut stack = [0u8; 64];
        let lower: Cow<'_, str> = if label.len() <= stack.len() {
            for (dst, src) in stack[..label.len()].iter_mut().zip(label.bytes()) {
                *dst = src.to_ascii_lowercase();
            }
            Cow::Borrowed(std::str::from_utf8(&stack[..label.len()]).expect("ASCII"))
        } else {
            Cow::Owned(label.to_ascii_lowercase())
        };
        let key = if lower.starts_with("xn--") {
            trie.puny_to_unicode
                .get(lower.as_ref())
                .map_or(lower.as_ref(), String::as_str)
        } else {
            lower.as_ref()
        };
        return Some(f(key));
    }
    // Every UTF-8 code point is at most 4 bytes and lowercases to at least 1 byte, so a label
    // longer than `4 * max_key_bytes` cannot lowercase to any key in the trie or A-label map.
    if label.len() > trie.max_key_bytes.saturating_mul(4) {
        return None;
    }
    let lower = label.to_lowercase();
    let key = if lower.starts_with("xn--") {
        trie.puny_to_unicode
            .get(lower.as_str())
            .map_or(lower.as_str(), String::as_str)
    } else {
        lower.as_str()
    };
    Some(f(key))
}

fn lookup_child<'t>(trie: &'t Trie, node: &'t Node, label: &str) -> Option<&'t Node> {
    with_candidate_key(trie, label, |key| node.children.get(key)).flatten()
}

fn has_exception(trie: &Trie, node: &Node, label: &str) -> bool {
    with_candidate_key(trie, label, |key| {
        let mut stack = [0u8; 64];
        if key.len() < stack.len() {
            stack[0] = b'!';
            stack[1..=key.len()].copy_from_slice(key.as_bytes());
            let exc = std::str::from_utf8(&stack[..=key.len()]).expect("valid UTF-8");
            node.children.contains_key(exc)
        } else {
            node.children.contains_key(&format!("!{key}"))
        }
    })
    .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::has_fqdn;

    #[test]
    fn tldextract_extracts_public_suffixes_and_punycode() {
        assert!(has_fqdn("user@example.com"));
        assert!(has_fqdn("a@forums.bbc.co.uk"));
        assert!(!has_fqdn("user@localhost"));
        assert!(!has_fqdn("user@co.uk"));
        assert!(!has_fqdn("user@example.notatld"));
        assert!(has_fqdn("x@b\u{3002}com"));
        assert!(has_fqdn("x@site.xn--p1ai"));
        // The Unicode Kelvin sign lowercases to the ASCII k in this suffix's A-label.
        assert!(crate::checks::email("x@site.xn--\u{212a}prw13d"));
        assert!(!has_fqdn("x@xn--p1ai"));
        assert!(!has_fqdn("x@[::1]"));
        // Keep the closing bracket so a malformed host cannot expose a public suffix.
        assert!(!crate::checks::email("x@[broken:host\u{3002}com]"));
        assert!(has_fqdn("x@www.ck"));
        assert!(has_fqdn("x@x.xn--fiqs8s"));
        assert!(!has_fqdn("x@x.xn---fiqs8s"));
    }
}
