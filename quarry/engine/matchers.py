# Copyright 2026 Cisco Systems, Inc. and its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared local primitive matchers.

Pure, synchronous predicate-extraction functions: given an explicit field value (or
values) and a pattern/modifier spec, each returns a boolean or scalar. These are the
leaf evaluators the DFA's atoms bind to — a matcher answers one boolean bit that
follows one guard transition. Matchers **never** see DFA state or rule logic;
composition, negation, flow, and counts are all handled by the guard graphs. They are
pure functions when no work observer is bound: no I/O or retained matching state.
An explicit observer can measure synchronous work and enforce its allowance.

Scope is exactly the local predicates the DSL exposes, with the regex semantics of
`quarry/cache/regex_cache.py` (RE2 search, case-insensitive when `nocase`).

Deliberately **not** included, because the grammar does not expose them:
  - `entropy` (per-char Shannon entropy gate)
  - `ratio` (character-class fraction gate)
  - `fuzzy` (bounded-Levenshtein token match)
  - `decode` (base64/hex/url decode-then-match) — quarry has base64 *pattern* encoding
    via the `base64` modifier, but not field decoding
  - `normalize` (homoglyph/leet/zerowidth de-obfuscation)
  - `near` / `order` (intra-field positional proximity)
  - `capability` (tool-capability tag classification)
These slot in as new `predicate` kinds when the DSL grows; the `AtomSpec` field set
(`quarry/engine/atoms.py`) already reserves `Cost.DECODE`/`MODEL`/`LLM`/`YARA` tiers and
the `predicate`/`string_semantics` carriers for them.

This standalone core has no scanner or safety imports. Optional scoped work observers
arrive through the engine interface; the default observer is absent. `regex` uses the stdlib `re` directly;
production injects an RE2 backend through the seam below, which narrows the accepted
grammar rather than changing how these functions compose. Matchers stay pure.
"""

from __future__ import annotations

import base64 as _base64
import heapq
import json
import re
from bisect import bisect_right
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby, repeat

from quarry.engine.local_work import measured_local_work
from quarry.engine.pattern_checks import (
    PatternCheck,
    PatternCheckError,
    check_names,
    copy_pattern_checks,
    encode_pattern_flags,
    parse_pattern_flags,
    run_pattern_check,
)


@dataclass(frozen=True)
class Modifiers:
    """String-matching modifiers, mirroring quarry's ``StringModifiers`` (R2.1).

    Semantics:
      - ``base64`` re-encodes the *pattern* to its base64 form before matching.
      - ``regex`` treats the (post-base64) pattern as a regex, unescaped.
      - ``fullword`` escapes the pattern and requires that no word character touches
        either end of the match (implies regex; see :func:`fullword_pattern`).
      - ``nocase`` folds case (regex: ``re.IGNORECASE``; literal: lowercase both sides).
    """

    nocase: bool = False
    fullword: bool = False
    base64: bool = False
    regex: bool = False
    checks: tuple[str, ...] = ()

    def __post_init__(self):
        check_names(self.checks)

    def to_flags(self) -> str:
        return encode_pattern_flags(
            "".join(
                "1" if bit else "0" for bit in (self.nocase, self.fullword, self.base64, self.regex)
            ),
            self.checks,
        )

    @classmethod
    def from_flags(cls, flags: str) -> Modifiers:
        """Read the four modifier bits carried by a compiled string set."""

        bits, checks = parse_pattern_flags(flags)
        return cls(*(bit == "1" for bit in bits), checks=checks)


NO_MODS = Modifiers()


# Matchers stay a pure CORE module: by default they use stdlib `re` directly, so the
# DFA/grounding path is deterministic and dependency-free. Quarry itself runs regex on RE2
# and only on RE2, so the scanner injects `quarry.safety.regex_backend.RE2_REGEX` (backed by
# `regex_cache`) — the seam is what lets one matcher implementation serve both the pure
# default and production without pulling the cache into the pure core.
# (Divergence note: RE2's grammar is a strict subset of the stdlib's and its `$`/`\b` differ,
# so the pure default accepts and matches slightly more than production does. Rules are
# gated at load time by the RE2 cache, so nothing reaches production on the wider grammar.)


class RegexBackend:
    """Pure default regex backend (stdlib ``re``).

    Operations:
      - ``search_match`` — first match object.
      - ``findall`` — occurrence list.
      - ``count`` — occurrence count (the pure default just delegates to ``findall`` so
        offline runs stay dependency-free).

    Injecting a subclass (see ``quarry.safety.regex_backend``) is how production swaps in RE2
    without the engine importing the cache or safety layer (engine-isolation invariant).
    """

    def __init__(self, *, pattern_checks: Mapping[str, PatternCheck] | None = None):
        self._pattern_checks = copy_pattern_checks(pattern_checks)

    @property
    def pattern_checks(self) -> Mapping[str, PatternCheck]:
        return getattr(self, "_pattern_checks", {})

    _pattern_check_control_errors: tuple[type[BaseException], ...] = ()

    def check_match(self, name: str, text: str) -> bool:
        predicates = self.pattern_checks
        predicate = predicates.get(name)
        if predicate is None:
            raise PatternCheckError(f"Pattern check '{name}' is unavailable")
        return run_pattern_check(
            predicate, name, text, control_errors=self._pattern_check_control_errors
        )

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        # A backend written for the old name would silently fall back to stdlib ``re`` for
        # capture enumeration, bypassing the backend's own safety.
        if hasattr(cls, "finditer_texts") and cls.iter_match_texts is RegexBackend.iter_match_texts:
            raise TypeError(
                f"{cls.__name__} overrides finditer_texts, which is now iter_match_texts "
                "(returning an iterator of match texts); rename the override"
            )

    def search_match(self, pattern: str, text: str, flags: int = 0) -> re.Match[str] | None:
        """Search for a match."""
        return re.search(pattern, text, flags)

    def findall(self, pattern: str, text: str, flags: int = 0) -> list:
        """Find all matches."""
        return re.compile(pattern, flags).findall(text)

    def iter_match_texts(self, pattern: str, text: str, flags: int = 0) -> Iterator[str]:
        """The matched substrings (``m.group(0)``) of every match, in order, lazily.

        Distinct from ``findall`` (which yields capture *groups*, not the whole match).
        Used by value-capture candidate enumeration; the RE2 backend overrides it so this
        path is linear too. The pattern compiles before returning, so an invalid
        pattern raises here rather than during iteration."""
        compiled = re.compile(pattern, flags)
        return (m.group(0) for m in compiled.finditer(text))

    def iter_match_spans(
        self, pattern: str, text: str, flags: int = 0
    ) -> Iterator[tuple[int, int]]:
        """Yield the offsets of each nonoverlapping regex match."""

        compiled = re.compile(pattern, flags)
        return (m.span() for m in compiled.finditer(text))

    def iter_accepted_literal_spans(
        self, literal: str, text: str, accept: Callable[[int, int], bool]
    ) -> Iterator[tuple[int, int]]:
        """Stream case-insensitive literal matches, consuming only accepted ranges."""
        if not literal:
            return
        compiled = re.compile(re.escape(literal), re.IGNORECASE)
        offset = 0
        while match := compiled.search(text, offset):
            start, stop = match.span()
            if accept(start, stop):
                yield start, stop
                offset = stop
            else:
                offset = start + 1

    def count(self, pattern: str, text: str, flags: int = 0) -> int:
        """Occurrence count. Default = ``len(findall)``; the RE2 backend overrides this so
        the count path streams matches instead of materializing them."""
        return len(self.findall(pattern, text, flags))

    def count_up_to(self, pattern: str, text: str, limit: int, flags: int = 0) -> int:
        """``min(count, limit)``. The default caps :meth:`count`, so an overriding backend's
        counting is kept; the RE2 backend stops at ``limit`` instead of counting the rest."""
        return min(self.count(pattern, text, flags), limit)


PURE_REGEX = RegexBackend()


_ASCII_WORD_CHAR = re.compile(r"[A-Za-z0-9_]")


def _edge_assertion(char: str) -> str:
    """``\\b`` beside a word character, ``\\B`` beside any other character.

    A plain ``\\b`` next to a non-word character asks for a word character on the other
    side, the opposite of a whole-word match: ``\\b--force\\b`` only matches inside
    ``x--forcey``. Word characters are ASCII, as in RE2's ``\\b`` and ``\\B``."""
    return r"\b" if _ASCII_WORD_CHAR.fullmatch(char) else r"\B"


def fullword_pattern(literal: str) -> str:
    """Regex for a non-empty ``literal`` as a whole word, with no word character directly
    before or after it. Uses only ``\\b`` and ``\\B`` (no lookaround), so RE2 accepts it."""
    return f"{_edge_assertion(literal[0])}{re.escape(literal)}{_edge_assertion(literal[-1])}"


@measured_local_work("prepare")
def apply_modifiers(pattern: str, mods: Modifiers = NO_MODS) -> tuple[str, bool]:
    """Return ``(effective_pattern, use_regex)`` — the exact transform quarry applies.

    Order matches quarry: base64-encode the pattern first, then regex passthrough, then
    fullword-wrap. ``nocase`` is applied at match time, not here.
    """
    modified = pattern
    if mods.base64:
        modified = _base64.b64encode(pattern.encode()).decode()
    if mods.regex:
        return modified, True
    if mods.fullword and modified:
        return fullword_pattern(modified), True
    return modified, False


def _regex_flags(mods: Modifiers) -> int:
    return re.IGNORECASE if mods.nocase else 0


@measured_local_work("match")
def match_contains(
    text: str, pattern: str, mods: Modifiers = NO_MODS, *, regex: RegexBackend = PURE_REGEX
) -> bool:
    """True if ``pattern`` occurs in ``text`` under ``mods``.

    Empty text or an empty pattern is a non-match, a fullword/regex/base64 pattern
    goes through the regex path, else a substring search (case-folded if ``nocase``).
    """
    if not text or not pattern:
        return False
    if mods.checks or (mods.fullword and not mods.regex):
        return next(accepted_match_spans(text, pattern, mods, regex=regex), None) is not None
    effective, use_regex = apply_modifiers(pattern, mods)
    if use_regex:
        return regex.search_match(effective, text, _regex_flags(mods)) is not None
    # A boolean check needs no offsets, so skip mapping them back to ``text``.
    if mods.nocase:
        return effective.lower() in text.lower()
    return effective in text


@measured_local_work("match")
def match_contains_any(
    text: str, patterns, mods: Modifiers = NO_MODS, *, regex: RegexBackend = PURE_REGEX
) -> bool:
    """True if ANY pattern in ``patterns`` matches (the ``contains_any`` list op)."""
    return any(match_contains(text, p, mods, regex=regex) for p in patterns)


@measured_local_work("match")
def _literal_word_boundary(text: str, start: int, stop: int) -> bool:
    """Observe each candidate, including long runs of rejected overlapping literals."""

    before = text[start - 1] if start else ""
    after = text[stop] if stop < len(text) else ""
    return not (before.isalnum() or before == "_" or after.isalnum() or after == "_")


@measured_local_work("prepare", iterator=True)
def _literal_spans(
    text: str, pattern: str, nocase: bool, *, fullword: bool = False
) -> Iterator[tuple[int, int]]:
    """Yield literal matches in source offsets, including Unicode case folding."""

    haystack, needle = (text.lower(), pattern.lower()) if nocase else (text, pattern)
    found = haystack.find(needle)
    if found == -1:
        return
    # U+0130 expands to two characters under lower(), so map any offsets back to text.
    expanded = tuple(match.start() + number for number, match in enumerate(re.finditer("İ", text)))

    def point(offset: int, *, end: bool) -> int:
        before = bisect_right(expanded, offset - 1)
        inside = before > 0 and offset == expanded[before - 1] + 1
        return offset - before + (1 if inside and end else 0)

    while found != -1:
        finish = found + len(needle)
        start, stop = (
            (point(found, end=False), point(finish, end=True))
            if len(haystack) != len(text)
            else (found, finish)
        )
        if fullword and not _literal_word_boundary(text, start, stop):
            # A rejected candidate consumes no match. Its overlap may be the
            # first literal with valid boundaries ("--" in "x---").
            found = haystack.find(needle, found + 1)
            continue
        yield start, stop
        found = haystack.find(needle, finish)


@measured_local_work("match", iterator=True)
def accepted_match_spans(
    text: str, pattern: str, mods: Modifiers = NO_MODS, *, regex: RegexBackend = PURE_REGEX
) -> Iterator[tuple[int, int]]:
    """Apply boundaries and host predicates to the same source ranges in every reader.

    As before, an explicit regex takes precedence over the literal-only fullword modifier.
    Unicode word characters are alphanumerics and underscore; offsets stay in source text.
    """
    if not mods.regex and (not text or not pattern):
        return
    boundary = mods.fullword and not mods.regex
    base = Modifiers(nocase=mods.nocase, base64=mods.base64, regex=mods.regex)
    effective, use_regex = apply_modifiers(pattern, base)
    if use_regex:
        spans = regex.iter_match_spans(effective, text, _regex_flags(mods))
    elif boundary and mods.nocase:
        spans = regex.iter_accepted_literal_spans(
            effective, text, lambda start, stop: _literal_word_boundary(text, start, stop)
        )
    else:
        spans = _literal_spans(text, effective, mods.nocase, fullword=boundary)
    for start, stop in spans:
        if mods.checks:
            matched = text[start:stop]
            if not all(regex.check_match(name, matched) for name in mods.checks):
                continue
        yield start, stop


@measured_local_work("prepare", iterator=True)
def match_spans(
    text: str, pattern: str, mods: Modifiers = NO_MODS, *, regex: RegexBackend = PURE_REGEX
) -> Iterator[tuple[int, int]]:
    """Yield each nonempty match with the same modifiers as a string predicate."""

    if not text or not pattern:
        return iter(())
    if mods.checks or (mods.fullword and not mods.regex):
        return (
            span
            for span in accepted_match_spans(text, pattern, mods, regex=regex)
            if span[1] > span[0]
        )
    effective, use_regex = apply_modifiers(pattern, mods)
    if use_regex:
        spans = regex.iter_match_spans(effective, text, _regex_flags(mods))
        return (span for span in spans if span[1] > span[0])
    return _literal_spans(text, effective, mods.nocase)


@measured_local_work("prepare", iterator=True)
def matching_patterns(
    text: str,
    patterns: Sequence[tuple[str, Modifiers]],
    *,
    regex: RegexBackend = PURE_REGEX,
) -> Iterator[tuple[tuple[int, int], tuple[int, ...]]]:
    """Yield distinct spans with the pattern indexes that matched each range."""

    streams = [
        zip(match_spans(text, pattern, mods, regex=regex), repeat(index))
        for index, (pattern, mods) in enumerate(patterns)
    ]
    for span, matched in groupby(heapq.merge(*streams), key=lambda pair: pair[0]):
        yield span, tuple(index for _, index in matched)


@measured_local_work("match")
def match_regex(
    text: str,
    pattern: str,
    nocase: bool = False,
    *,
    regex: RegexBackend = PURE_REGEX,
    checks: tuple[str, ...] = (),
) -> bool:
    """Boolean regex search — the ``~`` / ``matches`` operator semantics.

    Uses ``search`` (not fullmatch), matching quarry's ``regex_cache.search``. An invalid
    pattern raises ``re.error`` on the pure backend; on the RE2 path, rules are gated at
    load time, so an invalid pattern never reaches a scan."""
    if text is None or pattern is None:
        return False
    if checks:
        return (
            next(
                accepted_match_spans(
                    str(text),
                    str(pattern),
                    Modifiers(nocase=nocase, regex=True, checks=checks),
                    regex=regex,
                ),
                None,
            )
            is not None
        )
    return (
        regex.search_match(str(pattern), str(text), _regex_flags(Modifiers(nocase=nocase)))
        is not None
    )


@measured_local_work("match")
def _literal_span(text: str, literal: str, nocase: bool) -> tuple[int, int] | None:
    """Span of the first occurrence of ``literal`` in ``text``, as indices into ``text``.

    ``nocase`` searches ``text.lower()`` for ``literal.lower()``. Lower-casing can turn one
    character into several (``"İ".lower()`` is two code points), so an index into the
    lowered text is mapped back to the original character that produced it.
    """
    if not nocase:
        pos = text.find(literal)
        return (pos, pos + len(literal)) if pos != -1 else None
    lowered = text.lower()
    needle = literal.lower()
    pos = lowered.find(needle)
    if pos == -1:
        return None
    end = pos + len(needle)
    if len(lowered) == len(text):
        return pos, end
    # Walk ``text`` while tracking where each character's lowered form starts in
    # ``lowered``, and stop as soon as the match end is mapped, so nothing past
    # the match is visited or stored.
    start = 0
    offset = 0
    for index, char in enumerate(text):
        if offset >= end:
            return start, index
        width = len(char.lower())
        if offset <= pos < offset + width:
            start = index
        offset += width
    return start, len(text)


@measured_local_work("match")
def find_position(
    text: str, pattern: str, mods: Modifiers = NO_MODS, *, regex: RegexBackend = PURE_REGEX
) -> int | None:
    """First match position (an index into ``text``), or ``None``."""
    if not text or not pattern:
        return None
    if mods.checks or (mods.fullword and not mods.regex):
        span = next(accepted_match_spans(text, pattern, mods, regex=regex), None)
        return span[0] if span is not None else None
    effective, use_regex = apply_modifiers(pattern, mods)
    if use_regex:
        m = regex.search_match(effective, text, _regex_flags(mods))
        return m.start() if m else None
    span = _literal_span(text, effective, mods.nocase)
    return span[0] if span else None


@measured_local_work("match")
def count_occurrences(
    text: str,
    pattern: str,
    mods: Modifiers = NO_MODS,
    *,
    regex: RegexBackend = PURE_REGEX,
    limit: int | None = None,
) -> int:
    """Occurrence count, or ``limit`` once that many occur.

    The two paths differ: the regex path counts regex matches, the literal path uses
    ``str.count`` (non-overlapping).
    """
    if not text or not pattern:
        return 0
    if mods.checks or (mods.fullword and not mods.regex):
        if limit is not None and limit <= 0:
            return 0
        found = 0
        for _ in accepted_match_spans(text, pattern, mods, regex=regex):
            found += 1
            if limit is not None and found >= limit:
                break
        return found
    effective, use_regex = apply_modifiers(pattern, mods)
    if use_regex:
        if limit is not None:
            # Stop at ``limit``: counting the rest cannot change a comparison it decides.
            return regex.count_up_to(effective, text, limit, _regex_flags(mods))
        # Route through the backend's count() (streamed on RE2, in the safety layer) rather
        # than materializing findall() on the occurrence-count path.
        return regex.count(effective, text, _regex_flags(mods))
    search_text = text.lower() if mods.nocase else text
    search_pat = effective.lower() if mods.nocase else effective
    found = search_text.count(search_pat)
    return found if limit is None else min(found, limit)


@measured_local_work("match")
def extract_match(
    text: str, pattern: str, mods: Modifiers = NO_MODS, *, regex: RegexBackend = PURE_REGEX
) -> str | None:
    """The matched substring, or ``None`` (original casing preserved on the literal path)."""
    if not text or not pattern:
        return None
    if mods.checks or (mods.fullword and not mods.regex):
        span = next(accepted_match_spans(text, pattern, mods, regex=regex), None)
        return text[span[0] : span[1]] if span is not None else None
    effective, use_regex = apply_modifiers(pattern, mods)
    if use_regex:
        m = regex.search_match(effective, text, _regex_flags(mods))
        return m.group(0) if m else None
    span = _literal_span(text, effective, mods.nocase)
    return text[span[0] : span[1]] if span else None


_CMP = {
    "=": lambda a, b: a == b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    ">": lambda a, b: a > b,
    "<": lambda a, b: a < b,
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
}


@measured_local_work("match")
def compare(left, op: str, right) -> bool:
    """Relational/equality comparison. Raises ``ValueError`` on an unknown operator."""
    fn = _CMP.get(op)
    if fn is None:
        raise ValueError(f"unknown comparison operator {op!r}")
    return bool(fn(left, right))


@measured_local_work("match")
def match_length(text: str, op: str, n: float) -> bool:
    """``len(text) <op> n`` size gate."""
    return compare(len(text or ""), op, n)


_MISSING = object()


@measured_local_work("prepare")
def field_access(obj, path: str):
    """Traverse a dotted ``path`` into ``obj`` (dict/list/attr), returning the value or
    :data:`MISSING` if any segment is absent — preserving quarry's null-vs-missing
    distinction (a present ``None`` is returned as ``None``, an absent key is MISSING).

    Supports (mirroring quarry ``FieldAccess``):
      - dotted keys: ``arguments.command``
      - numeric segments as list/tuple indices: ``recipients.0.email``
      - ``*`` wildcard **as the last segment only**: returns all values of the current
        container — ``list(dict.values())`` for a dict, ``list(vars(obj).values())`` for
        an object (quarry raises if ``*`` is used mid-path; we mirror that as MISSING).
    """
    if not path:
        return obj
    cur = obj
    segments = field_parts(path)
    for i, seg in enumerate(segments):
        if seg == "*":
            if i != len(segments) - 1:
                return _MISSING
            if isinstance(cur, Mapping):
                return list(cur.values())
            if isinstance(cur, (list, tuple)):
                return list(cur)
            allowed = getattr(type(cur), "DSL_FIELDS", None)
            if allowed is not None:
                return [_step(cur, name) for name in sorted(allowed) if not name.startswith("_")]
            if hasattr(cur, "__dict__"):
                return [value for name, value in vars(cur).items() if not name.startswith("_")]
            return _MISSING
        cur = _step(cur, seg)
        if cur is _MISSING:
            return _MISSING
    return cur


@measured_local_work("prepare")
def _step(obj, seg: str):
    if isinstance(obj, Mapping):
        return obj.get(seg, _MISSING)
    if isinstance(obj, (list, tuple)):
        try:
            return obj[int(seg)]
        except (ValueError, IndexError):
            return _MISSING
    # Prepared value graphs use this same accessor. They must not gain access to frame
    # storage, Python internals, or a rewrite's original graph through private attributes.
    # JSON mapping keys, including underscore-prefixed keys, were handled above.
    if seg.startswith("_"):
        return _MISSING
    # Host value types opt into semantic field guards. JSON dictionaries were handled
    # above, and looking on the class avoids evaluating an instance descriptor here.
    guard = getattr(type(obj), "guard_read", None)
    if callable(guard):
        guard(obj, seg)
    allowed = getattr(obj, "_allowed_fields", None)
    if allowed is not None and seg not in allowed:
        return _MISSING
    attr = getattr(obj, seg, _MISSING)
    return attr


MISSING = _MISSING


@measured_local_work("prepare")
def field_parts(path: str) -> tuple[str, ...]:
    """Split a dotted field path while preserving escaped dots and backslashes."""

    parts: list[str] = []
    part: list[str] = []
    escaped = False
    for character in path:
        if escaped:
            part.append(character)
            escaped = False
        elif character == "\\":
            escaped = True
        elif character == ".":
            parts.append("".join(part))
            part = []
        else:
            part.append(character)
    if escaped:
        raise ValueError(f"field {path!r} ends in an escape")
    parts.append("".join(part))
    return tuple(parts)


@measured_local_work("prepare")
def value_texts(value, path: str = "") -> list[tuple[str, str]]:
    """Locate each scalar text of a nested JSON value at its own escaped path."""

    if value is _MISSING or value is None:
        return []
    if isinstance(value, str):
        return [(path, value)]
    if isinstance(value, bool):
        return [(path, "true" if value else "false")]
    if isinstance(value, int | float):
        return [(path, json.dumps(value))]
    if not isinstance(value, Mapping | list | tuple):
        return [(path, str(value))]
    items = (
        ((str(key).replace("\\", "\\\\").replace(".", "\\."), item) for key, item in value.items())
        if isinstance(value, Mapping)
        else ((str(index), item) for index, item in enumerate(value))
    )
    texts: list[tuple[str, str]] = []
    for segment, item in items:
        texts.extend(value_texts(item, f"{path}.{segment}" if path else segment))
    return texts


@measured_local_work("match")
def truth(value) -> bool:
    """The truth of ``value`` used as a test. A :data:`MISSING` value is false."""
    return value is not _MISSING and bool(value)


@measured_local_work("prepare")
def coerce_field_text(val) -> str | None:
    """Coerce an already-fetched field value to text, or ``None`` if missing or null.
    A list or tuple — from a ``*`` wildcard, an index, or a field whose own JSON value
    is an array — is joined so a downstream string matcher sees all elements."""
    if val is _MISSING or val is None:
        return None
    if isinstance(val, (list, tuple)):
        return "\n".join(str(v) for v in val)
    return str(val)


@measured_local_work("prepare")
def field_text(obj, path: str) -> str | None:
    """Field value coerced to text, or ``None`` if missing. A list (from ``*`` or an
    index) is joined so a downstream string matcher sees all elements."""
    return coerce_field_text(field_access(obj, path))
