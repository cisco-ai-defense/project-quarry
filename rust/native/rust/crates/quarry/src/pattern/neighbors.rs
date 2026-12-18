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

//! The characters a `fullword` string keeps away from its matches (S-D-10).
//! Branches joined by `|` accept one or two characters, each a class, escape or plain
//! character. The character next to the match in a pair is one
//! character; a negated class shares an end only with pairs whose near character it does not
//! hold; the far characters after one near character join into one class. [`side`] checks a
//! spec and gives the regex text of each end's allowed neighbors, which the dialect compiles
//! (S-D-14 to S-D-21), retaining build failures in the shared regex store.

use regex_syntax::ast::{Ast, ErrorKind, LiteralKind};

use super::dialect;

const FORM: &str = "name characters to keep away from a match, each a class such as \
    `[A-Za-z0-9]`, an escape such as `\\d` or `\\.`, or a plain character, or two of them in a \
    row, joined by `|`";

/// The characters regex syntax reads outside a class.
const SYNTAX: &str = ".^$|()[]{}*+?\\";
/// The escapes that are classes; other escapes are one character.
const CLASS_ESCAPES: &str = "dDsSwWpP";

/// One end's forbidden neighbors, as the regex texts of what may stand there instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Side {
    /// One character neither forbidden alone nor the near character of a forbidden pair.
    neither: String,
    /// Each near character of a forbidden pair, once, with one character that does not
    /// complete any of its pairs.
    pairs: Vec<(String, String)>,
}

impl Side {
    /// What may stand just before a match, as a group that consumes it: the start of the
    /// text (when `at_start`), one allowed character, or a pair's near character after the
    /// start or after a character that does not complete the pair. The branches that consume
    /// less come first, so at one start the match that begins earliest wins.
    #[must_use]
    pub fn allowed_before(&self, at_start: bool) -> String {
        let mut branches = Vec::new();
        if at_start {
            branches.push("^".to_owned());
            branches.push(self.neither.clone());
            branches.extend(self.pairs.iter().map(|(near, _)| format!("^{near}")));
        } else {
            branches.push(self.neither.clone());
        }
        branches.extend(
            self.pairs
                .iter()
                .map(|(near, beyond)| format!("{beyond}{near}")),
        );
        format!("(?-i:{})", branches.join("|"))
    }

    /// What may stand just after a match: the end of the text, one allowed character, or a
    /// pair's near character followed by the end or a character that does not complete it.
    #[must_use]
    pub fn allowed_after(&self) -> String {
        let mut branches = vec!["$".to_owned(), self.neither.clone()];
        branches.extend(
            self.pairs
                .iter()
                .map(|(near, beyond)| format!("{near}(?:$|{beyond})")),
        );
        format!("(?-i:{})", branches.join("|"))
    }

    /// The pairs' branches of [`Side::allowed_before`] alone, or `None` for a side with no
    /// pair: a pair's near character after a character that does not complete it, which can
    /// be the last character of the match before, or, `at_start`, after the start of the
    /// text.
    #[must_use]
    pub fn pair_restart(&self, at_start: bool) -> Option<String> {
        if self.pairs.is_empty() {
            return None;
        }
        let branches: Vec<String> = self
            .pairs
            .iter()
            .map(|(near, beyond)| {
                if at_start {
                    format!("^{near}")
                } else {
                    format!("{beyond}{near}")
                }
            })
            .collect();
        Some(format!("(?-i:{})", branches.join("|")))
    }
}

/// Checks `spec`, the spec of `end` (`before` or `after`).
///
/// # Errors
///
/// What is wrong and what to write, as Python words it.
pub fn check(spec: &str, end: &str) -> Result<(), String> {
    side(spec, end).map(|_| ())
}

/// The forbidden neighbors `spec` names at `end` (`before` or `after`).
///
/// # Errors
///
/// What is wrong and what to write, as Python words it.
///
#[expect(
    clippy::too_many_lines,
    reason = "Python's `parse`, `_pairs` and `_neither` in their order, one pass"
)]
pub fn side(spec: &str, end: &str) -> Result<Side, String> {
    if spec.is_empty() {
        // C-47: an empty spec changes nothing.
        return Err(format!("`{end} \"\"` names no characters; {FORM}"));
    }
    let invalid = |error: dialect::DialectError| {
        format!(
            "`{end}` is not valid in the regex dialect: {}",
            error.message
        )
    };
    let parsed = dialect::parse_ast(spec).map_err(|error| match error.kind() {
        ErrorKind::ClassUnclosed => format!("`{end}` has a class with no closing `]`"),
        ErrorKind::EscapeUnrecognized => not_a_character(end, false),
        _ => invalid(dialect::parse_error(spec, &error)),
    })?;
    let branches = match &parsed {
        Ast::Alternation(branches) => branches.asts.as_slice(),
        node => std::slice::from_ref(node),
    };
    let mut singles = Vec::new();
    let mut written_pairs = Vec::new();
    for branch in branches {
        let nodes = match branch {
            Ast::Empty(_) => return Err(format!("`{end}` has an empty branch; {FORM}")),
            Ast::Concat(branch) => branch.asts.as_slice(),
            node => std::slice::from_ref(node),
        };
        let atoms = nodes
            .iter()
            .map(|node| atom(node, spec, end))
            .collect::<Result<Vec<_>, _>>()?;
        match atoms.as_slice() {
            [(one, _)] => singles.push(*one),
            [first, second] => {
                let ((near, character), (far, _)) = if end == "before" {
                    (second, first)
                } else {
                    (first, second)
                };
                let Some(character) = character else {
                    return Err(format!(
                        "`{end}`: in two characters in a row, the one next to the \
                         match must be one plain or escaped character, such as `\\.`"
                    ));
                };
                written_pairs.push((*character, *near, *far));
            }
            _ => {
                return Err(format!(
                    "`{end}`: a branch names at most two characters; {FORM}"
                ));
            }
        }
    }
    // Python's `_pairs`: each near character once, with the far characters after it; a pair
    // whose near character is forbidden alone adds nothing.
    let alone = if singles.is_empty() {
        None
    } else {
        Some(matcher(&singles.join("|")).map_err(invalid)?)
    };
    let mut nears: Vec<(char, &str, Vec<&str>)> = Vec::new();
    for (near_character, near, far) in written_pairs {
        if alone
            .as_ref()
            .is_some_and(|alone| alone.is_match(&near_character.to_string()))
        {
            continue;
        }
        // Pairs share a group by the character they name, however it is spelled (S-D-10:
        // `\x3a` and `:` are one character).
        match nears
            .iter_mut()
            .find(|(known, _, _)| *known == near_character)
        {
            Some((_, _, fars)) => fars.push(far),
            None => nears.push((near_character, near, vec![far])),
        }
    }
    let mut pairs = Vec::with_capacity(nears.len());
    for (_, near, fars) in &nears {
        let beyond = if let [far] = fars.as_slice() {
            negated(far)
        } else if fars.iter().all(|far| joinable(far)) {
            format!(
                "[^{}]",
                fars.iter().map(|far| inside_class(far)).collect::<String>()
            )
        } else {
            return Err(format!(
                "`{end}`: the far characters of a two-character branch cannot be joined; \
                 write them as one class"
            ));
        };
        pairs.push(((*near).to_owned(), beyond));
    }
    // Python's `_neither`: one character neither forbidden alone nor a near character.
    let members = singles
        .iter()
        .copied()
        .chain(nears.iter().map(|(_, near, _)| *near));
    let neither = if members.clone().all(joinable) {
        format!("[^{}]", members.map(inside_class).collect::<String>())
    } else if let [single] = singles.as_slice()
        && single.starts_with("[^")
    {
        let allowed = negated(single);
        let allowed_matcher = matcher(&allowed).map_err(invalid)?;
        // The allowed set less each pair's near character, which a class cannot subtract:
        // exact when none of them is in the set.
        let holds_near = nears
            .iter()
            .any(|(near, _, _)| allowed_matcher.is_match(&near.to_string()));
        if holds_near {
            return Err(negated_class_error());
        }
        allowed
    } else {
        return Err(negated_class_error());
    };
    let side = Side { neither, pairs };
    let pattern = if end == "after" {
        side.allowed_after()
    } else {
        side.allowed_before(true)
    };
    // The source uses NEST_LIMIT. Compilation gives generated boundaries WRAP_DEPTH.
    dialect::compile(&pattern, false).map_err(invalid)?;
    Ok(side)
}

fn negated_class_error() -> String {
    "a negated class such as `[^…]` cannot share an end with other characters, except pairs \
     whose character next to the match it does not hold"
        .to_owned()
}

/// A regex that holds for exactly the one-character texts `atoms` (joined by `|`) matches.
fn matcher(atoms: &str) -> Result<regex_automata::meta::Regex, dialect::DialectError> {
    let text = format!("^(?:{atoms})$");
    dialect::compile(&text, false)
}

/// One character `atom` does not match.
fn negated(atom: &str) -> String {
    if let Some(rest) = atom.strip_prefix("[^") {
        let escape = if rest.starts_with('^') { "\\" } else { "" };
        return format!("[{escape}{rest}");
    }
    if let Some(rest) = atom.strip_prefix('[') {
        return format!("[^{rest}");
    }
    let mut chars = atom.chars();
    if chars.next() == Some('\\')
        && let Some(letter) = chars.next()
        && CLASS_ESCAPES.contains(letter)
    {
        let swapped = if letter.is_ascii_lowercase() {
            letter.to_ascii_uppercase()
        } else {
            letter.to_ascii_lowercase()
        };
        return format!("\\{swapped}{}", chars.as_str());
    }
    format!("[^{}]", inside_class(atom))
}

/// `atom` as it is written inside a bracketed class (never a negated class).
/// Keep a nested class's brackets so its set operations stay within that class.
fn inside_class(atom: &str) -> String {
    if let Some(rest) = atom.strip_prefix("[:") {
        // A literal leading colon can start a POSIX class once the atom is nested.
        return format!("[\\:{rest}");
    }
    if atom.starts_with('\\') {
        return atom.to_owned();
    }
    if atom.len() == 1 && "]\\^-[&~".contains(atom) {
        return format!("\\{atom}");
    }
    atom.to_owned()
}

/// One allowed atom, retaining its source spelling and its literal value if it has one.
fn atom<'a>(node: &Ast, spec: &'a str, end: &str) -> Result<(&'a str, Option<char>), String> {
    let span = node.span();
    let written = &spec[span.start.offset..span.end.offset];
    match node {
        Ast::Literal(literal)
            if literal.kind != LiteralKind::Verbatim || !SYNTAX.contains(literal.c) =>
        {
            Ok((written, Some(literal.c)))
        }
        Ast::ClassBracketed(_) | Ast::ClassUnicode(_) | Ast::ClassPerl(_) => Ok((written, None)),
        _ => Err(not_a_character(end, written == ".")),
    }
}

fn not_a_character(end: &str, dot: bool) -> String {
    let hint = if dot { "; write `\\.` for a dot" } else { "" };
    format!("`{end}`: a branch contains an item that is not a character{hint}; {FORM}")
}

/// Whether `atom` can be written inside a bracketed class: anything but a negated class.
fn joinable(atom: &str) -> bool {
    !atom.starts_with("[^")
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{Side, check, dialect};
    use crate::load::{Environment, Source, Version, load};

    #[test]
    fn a_before_spec_that_exceeds_the_size_limit_keeps_its_error_for_later_loads() {
        // Each allowed branch has its own Unicode letter class followed by a distinct
        // character. Together the branches exceed the compiled regex size limit.
        let nears: Vec<String> = (0x4e00..0x4e00 + 1600)
            .map(|code| char::from_u32(code).expect("a character").to_string())
            .collect();
        let spec = nears
            .iter()
            .map(|near| format!("[^\\pL]{near}"))
            .collect::<Vec<_>>()
            .join("|");
        let pattern = Side {
            neither: format!("[^{}]", nears.concat()),
            pairs: nears
                .into_iter()
                .map(|near| (near, "[\\pL]".to_owned()))
                .collect(),
        }
        .allowed_before(true);
        let source = Source {
            name: "inline:0".to_owned(),
            text: format!(
                "rule \"R\"\nstrings:\n    $a = \"secret\" fullword before \"{spec}\"\ncondition:\n    any m in user_messages where $a in m.content\n"
            ),
        };
        let environment = Environment::empty(Version::parse("2.0.0a1").expect("a version"));
        let load_error =
            || load(std::slice::from_ref(&source), &environment).expect_err("the spec fails");
        let first = load_error();
        assert!(
            first
                .detail
                .contains("compiled regex exceeds the size limit"),
            "{first}"
        );
        let kept =
            dialect::compile_failure(pattern.clone(), false).expect("the spec failure is kept");
        assert_eq!(kept.code, "regex_size");
        assert_eq!(load_error().to_string(), first.to_string());
        let again = dialect::compile_failure(pattern, false).expect("the spec failure is reused");
        assert!(Arc::ptr_eq(&kept, &again));
    }

    #[test]
    fn specs_are_checked_as_python_checks_them() {
        assert!(check("[A-Za-z0-9._-]", "before").is_ok());
        assert!(check("[A-Za-z0-9_-]|\\.[A-Za-z0-9]", "after").is_ok());
        assert!(check("\\d\\.", "before").is_ok());
        assert!(check("[^a-z]|\\.x", "after").is_ok());
        assert_eq!(
            check("[a", "before"),
            Err("`before` has a class with no closing `]`".to_owned())
        );
        assert!(
            check("[^a]|b", "before")
                .unwrap_err()
                .starts_with("a negated class")
        );
        // `[^a]` allows `a`, which is not the pair's near character `.`; `[^\d]` allows the
        // digits, among them the pair's near character `1`, which it cannot subtract.
        assert!(check("[^a]|\\.x", "after").is_ok());
        assert!(check("[^[:alpha:]]|1x", "after").is_ok());
        assert!(
            check("[^\\d]|1x", "after")
                .unwrap_err()
                .starts_with("a negated class")
        );
        assert!(
            check("\\b", "before")
                .unwrap_err()
                .contains("an item that is not a character")
        );
        assert!(
            check("\\.[ab]|\\.[^c]", "after")
                .unwrap_err()
                .contains("cannot be joined")
        );
        assert!(
            check(".", "before")
                .unwrap_err()
                .contains("write `\\.` for a dot")
        );
        // `&` and `~` join a class escaped, and `\a` is the BEL character (S-D-10, S-D-14).
        assert!(check("&|&", "before").is_ok());
        assert!(check("~|x", "after").is_ok());
        assert!(check("\\a", "before").is_ok());
    }

    #[test]
    fn pairs_group_by_the_character_they_name() {
        // `\x3a` and `:` are one near character, so `a:` and `b:` are both kept away.
        let side = super::side("a\\x3a|b:", "before").expect("the spec is valid");
        assert_eq!(side.pairs.len(), 1);
    }
}
