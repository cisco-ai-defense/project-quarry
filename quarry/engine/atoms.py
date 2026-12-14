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

"""Atom model.

An :class:`AtomSpec` immutably describes a single boolean question about one event or
about the static environment — "does this event's field contain X?", "is this tool
defined?". Atoms are the leaves of the DFA: a rule's LTLf formula is built from atom
ids, and grounding (the oracle) answers each atom against a conversation.

Two properties matter here:

- **Content-derived id.** An atom's id is a structural hash of *what it asks*, not its
  object identity or position in a rule. So two rules that both ask "does a tool call's
  ``arguments.command`` contain ``sudo``?" mint the *same* id and share one spec — the
  basis for scan-local result deduplication across rules.
- **Interning.** :class:`AtomInterner` returns the same :class:`AtomSpec` object for
  equal content, so downstream passes can compare atoms by identity and cache by id.

This is a pure core module (no Quarry imports): an atom is a description, not a
grounding. How each ``predicate`` is actually evaluated (regex libraries, decode /
normalize transforms, detector routing) is the matcher layer's job; here we only carry
enough structure to intern and to type-check.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum

from quarry.engine.pattern_checks import check_names, parse_pattern_flags

# Separator for a match-position *operand group*: a single ``position``/``position_abs``
# operand can be a set of patterns (e.g. the wildcard ``@a*`` expands to every ``$a*``
# string), whose match position is the EARLIEST across the group. The group is encoded as
# a NUL-joined string in one ``patterns`` slot so it stays a plain hashable str (NUL never
# occurs in a real pattern); a single-pattern operand is just the pattern itself, keeping
# the encoding — and thus the atom id — identical to before for the common case.
POSITION_GROUP_SEP = "\x00"

# Separator for a CROSS-FIELD match-position operand (predicate ``position_cross``):
# ``@a in fieldA <op> @b in fieldB`` compares match positions taken from two DIFFERENT
# fields of the SAME event. Each of the two ``patterns`` slots is ``"<field>\x1f<group>"``
# — the operand's field path, then a NUL-joined pattern group (see POSITION_GROUP_SEP).
# (The single-field ``position`` predicate keeps its plain ``(groupA, groupB)`` encoding
# and its one ``value_expr_key`` field, so its atom ids are unchanged.)
POSITION_FIELD_SEP = "\x1f"


class AtomDomain(StrEnum):
    """Where an atom's question is asked."""

    EVENT = "event"
    STATIC = "static"


class Cost(StrEnum):
    """Relative grounding cost tier, cheapest first. Drives the executor's cheap-first
    ordering and skipping (a costly atom is grounded last, or skipped when it cannot
    change the verdict)."""

    PURE = "pure"
    DECODE = "decode"
    MODEL = "model"
    LLM = "llm"
    YARA = "yara"

    @property
    def rank(self) -> int:
        """Return the rank of the cost."""
        return _COST_RANK[self]

    @property
    def requires_external_service(self) -> bool:
        """Return whether grounding may cross the process's local evaluation boundary."""

        return self.rank >= _COST_RANK[Cost.MODEL]


_COST_RANK = {Cost.PURE: 0, Cost.DECODE: 1, Cost.MODEL: 2, Cost.LLM: 3, Cost.YARA: 4}


@dataclass(frozen=True, slots=True, weakref_slot=True)
class ModelExpression:
    """Validated model predicate evaluated before the DFA consumes its boolean result.

    The payload deliberately contains no DSL AST nodes. ``kind`` identifies a closed
    operation, ``value`` carries one scalar, and ``children`` contains its operands.
    Keeping the representation frozen and hashable makes the complete predicate part
    of an atom's structural identity without adding non-boolean values to the DFA.
    Weak references let optional request metadata name a live construction site without
    retaining its literal payload. They add no serialized field or expression operand.
    """

    kind: str
    value: str | int | float | bool | None = None
    children: tuple[ModelExpression, ...] = ()

    def content_key(self) -> tuple:
        """Return a stable recursive identity for atom hashing."""

        return self.kind, self.value, tuple(child.content_key() for child in self.children)

    @property
    def inputs(self) -> frozenset[str]:
        return frozenset({str(self.value)} if self.kind == "input_state" else ()).union(
            *(child.inputs for child in self.children)
        )

    @property
    def reads_messages(self) -> bool:
        return self.kind in {"messages", "message_view", "tool_calls", "system_prompt"} or any(
            child.reads_messages for child in self.children
        )

    @property
    def reads_tools(self) -> bool:
        return self.kind == "tools" or any(child.reads_tools for child in self.children)


MAX_MODEL_EXPRESSION_DEPTH = 64
MAX_MODEL_EXPRESSION_NODES = 10_000
MAX_MODEL_EXPRESSION_FANOUT = 256
MAX_CONSTRUCTED_MESSAGES = 256
MAX_CONSTRUCTED_TEXT_CHARACTERS = 1_000_000
MAX_CONSTRUCTED_TEXT_BYTES = 4_000_000
MAX_MESSAGE_MAP_ITEMS = 10_000
MAX_MESSAGE_MAP_CHARACTERS = 2_000_000


def is_message_group_expression(expression: ModelExpression) -> bool:
    """Whether a validated expression has the map-entry collection representation."""
    pending = [expression]
    while pending:
        node = pending.pop()
        if node.kind == "conditional":
            pending.extend(node.children[1:])
        elif node.kind == "slice":
            pending.append(node.children[0])
        elif node.kind != "message_map":
            return False
    return True


_MODEL_EXPRESSION_ARITIES: dict[str, tuple[int, int]] = {
    "absent": (0, 0),
    "add_message": (3, 3),
    "and": (2, 2),
    "as_messages": (1, 1),
    "binding": (0, 0),
    "call_texts": (1, 1),
    "call_count": (1, 1),
    "call_filter": (2, 2),
    "call_any": (2, 2),
    "call_all": (2, 2),
    "compare": (2, 2),
    "concat": (2, MAX_MODEL_EXPRESSION_FANOUT),
    "conditional": (3, 3),
    "extract_span": (4, 4),
    "extract_windows": (5, 5),
    "field": (1, 1),
    "field_text": (1, 1),
    "flatten_messages": (1, 1),
    "if_refused": (2, 2),
    "index": (1, 1),
    "input_message": (3, MAX_MODEL_EXPRESSION_FANOUT),
    "input_state": (0, 0),
    "join": (1, 1),
    "literal": (0, 0),
    "local_transform": (1, 1),
    "length": (1, 1),
    "map": (3, 3),
    "message": (2, 2),
    "message_map": (3, 3),
    "message_select": (2, 2),
    "message_view": (0, 0),
    "messages": (0, 0),
    "model_call": (0, 16),
    "model_transform": (1, 1),
    "not": (1, 1),
    "or": (2, 2),
    "outermost": (1, 1),
    "parameter": (0, 0),
    "place_of": (1, 1),
    "refused": (1, 1),
    "slice": (3, 3),
    "span_all": (2, 2),
    "span_any": (2, 2),
    "span_count": (1, 1),
    "span_covered": (2, 2),
    "span_filter": (3, 3),
    "span_text": (1, 1),
    "split_any": (2, 2),
    "string_compare": (2, 2),
    "string_patterns": (0, MAX_MODEL_EXPRESSION_FANOUT),
    "string_spans": (2, MAX_MODEL_EXPRESSION_FANOUT),
    "text_equals": (1, 1),
    "text_ref": (0, 0),
    "tools": (0, 0),
    "transform": (1, 1),
    "trim": (3, 5),
    "union": (2, 2),
    "view_spans": (1, 1),
    "+": (2, 2),
    "-": (2, 2),
    "*": (2, 2),
}
_NONE_VALUE_KINDS = frozenset(
    {
        "absent",
        "add_message",
        "and",
        "as_messages",
        "call_texts",
        "call_count",
        "concat",
        "conditional",
        "extract_span",
        "extract_windows",
        "field_text",
        "flatten_messages",
        "if_refused",
        "message",
        "length",
        "messages",
        "not",
        "or",
        "outermost",
        "place_of",
        "refused",
        "slice",
        "span_count",
        "span_covered",
        "union",
        "view_spans",
        "tools",
        "+",
        "-",
        "*",
    }
)


def validate_model_expression(expression: ModelExpression) -> None:
    """Reject malformed, cyclic, or excessively large model-expression graphs."""

    if not isinstance(expression, ModelExpression):
        raise TypeError("model expression root must be a ModelExpression")
    count = 0
    message_maps: list[ModelExpression] = []
    active: set[int] = set()
    stack: list[tuple[ModelExpression, int, bool]] = [(expression, 1, False)]
    while stack:
        node, depth, leaving = stack.pop()
        identity = id(node)
        if leaving:
            active.remove(identity)
            continue
        if identity in active:
            raise ValueError("model expression contains a cycle")
        if depth > MAX_MODEL_EXPRESSION_DEPTH:
            raise ValueError(f"model expression exceeds {MAX_MODEL_EXPRESSION_DEPTH} nested levels")
        count += 1
        if count > MAX_MODEL_EXPRESSION_NODES:
            raise ValueError(f"model expression exceeds {MAX_MODEL_EXPRESSION_NODES} nodes")
        if not isinstance(node.kind, str) or node.kind not in _MODEL_EXPRESSION_ARITIES:
            raise ValueError(f"unknown model expression kind {node.kind!r}")
        if node.value is not None and not isinstance(node.value, str | int | float | bool):
            raise TypeError("model expression values must be JSON scalars")
        if isinstance(node.value, float) and not math.isfinite(node.value):
            raise ValueError("model expression numbers must be finite")
        if not isinstance(node.children, tuple) or any(
            not isinstance(child, ModelExpression) for child in node.children
        ):
            raise TypeError("model expression children must be ModelExpression values")
        minimum, maximum = _MODEL_EXPRESSION_ARITIES[node.kind]
        if not minimum <= len(node.children) <= maximum:
            expected = str(minimum) if minimum == maximum else f"{minimum} through {maximum}"
            raise ValueError(f"model expression kind {node.kind!r} requires {expected} children")
        if len(node.children) > MAX_MODEL_EXPRESSION_FANOUT:
            raise ValueError(
                f"model expression exceeds {MAX_MODEL_EXPRESSION_FANOUT} children at one node"
            )
        if node.kind in _NONE_VALUE_KINDS and node.value is not None:
            raise TypeError(f"model expression kind {node.kind!r} requires a null value")
        if node.kind == "message_view" and node.value not in {
            "system_messages",
            "developer_messages",
            "user_messages",
            "assistant_messages",
            "tool_responses",
        }:
            raise ValueError(f"invalid message selector {node.value!r}")
        if node.kind in {
            "binding",
            "call_filter",
            "call_any",
            "call_all",
            "map",
            "message_map",
            "message_select",
            "parameter",
            "span_all",
            "span_any",
            "span_filter",
            "split_any",
        } and (not isinstance(node.value, str) or not node.value.isidentifier()):
            raise ValueError(f"invalid {node.kind} name {node.value!r}")
        if node.kind in {"input_message", "input_state"} and (
            not isinstance(node.value, str)
            or not all(part.isidentifier() for part in node.value.split("."))
        ):
            raise ValueError("model input surface name must have identifier segments")
        if node.kind in {"span_text", "string_spans"} and (
            not isinstance(node.value, str) or not node.value
        ):
            raise ValueError("model span expression requires a text selector")
        if node.kind == "text_ref" and (not isinstance(node.value, str) or not node.value):
            raise ValueError("model text reference name must be a non-empty string")
        if node.kind == "join" and not isinstance(node.value, str):
            raise TypeError("model join separator must be a string")
        if node.kind == "string_patterns":
            parse_pattern_flags(node.value)
        if (
            node.kind == "text_equals"
            and node.value is not None
            and not isinstance(node.value, str)
        ):
            raise TypeError("model text equality value must be a string or null")
        if node.kind in {"field", "span_text"}:
            parts = node.value.split(".") if isinstance(node.value, str) else ()
            if not parts or any(
                not part
                or (not part.isidentifier() and not (part == "*" and index == len(parts) - 1))
                for index, part in enumerate(parts)
            ):
                raise ValueError(f"invalid model field selector {node.value!r}")
        if node.kind == "string_spans":
            if not isinstance(node.value, str) or not node.value:
                raise ValueError("string span producer requires a nonempty name")
            if any(child.kind != "string_patterns" for child in node.children[1:]):
                raise ValueError("string span patterns must be declared string patterns")
        if node.kind == "input_message":
            names = node.value.split(".") if isinstance(node.value, str) else ()
            role, order, *parts = node.children
            fields = order.value.split("\x1f") if isinstance(order.value, str) else ()
            if len(names) != 2 or any(not name.isidentifier() for name in names):
                raise ValueError("located input section must be a namespaced name")
            if role.kind != "literal" or role.value not in {
                "system",
                "developer",
                "user",
                "assistant",
            }:
                raise ValueError("located input role must be a literal message role")
            if (
                order.kind != "literal"
                or not fields
                or any(not name.isidentifier() for name in fields)
                or len(set(fields)) != len(fields)
            ):
                raise ValueError("located input fields must have a unique declared order")
            if any(part.kind != "field" or part.value not in fields for part in parts):
                raise ValueError("located input parts must read declared content fields")
            if any(part.children != parts[0].children for part in parts[1:]):
                raise ValueError("located input parts must read one canonical item")
        if node.kind == "input_state":
            names = node.value.split(".") if isinstance(node.value, str) else ()
            if len(names) != 2 or any(not name.isidentifier() for name in names):
                raise ValueError("input state must name a declared section")
        if node.kind == "index" and (
            isinstance(node.value, bool) or not isinstance(node.value, int)
        ):
            raise TypeError("model expression index must be an integer")
        if node.kind == "compare" and node.value not in {"=", "!=", ">", "<", ">=", "<="}:
            raise ValueError(f"invalid model comparison {node.value!r}")
        if node.kind == "string_compare" and node.value not in {
            "contains",
            "in",
            "~",
            "matches",
        }:
            raise ValueError(f"invalid model string comparison {node.value!r}")
        if node.kind == "message_map":
            message_maps.append(node)

        active.add(identity)
        stack.append((node, depth, True))
        stack.extend((child, depth + 1, False) for child in reversed(node.children))

    # Ownership is checked per occurrence, after cycle/depth/size admission. A forged
    # graph cannot borrow another call's alias, operation, policy, tools or threshold.
    pending = [(expression, None, -1)]
    while pending:
        node, parent, position = pending.pop()
        if node.kind in {"call_count", "call_filter", "call_any", "call_all"}:
            source = node.children[0]
            while source.kind in {"slice", "call_filter"}:
                if source.kind == "slice" and any(
                    bound.kind != "literal"
                    or (bound.value is not None and type(bound.value) is not int)
                    for bound in source.children[1:]
                ):
                    raise ValueError("local call slices require literal integer bounds")
                source = source.children[0]
            if source.kind != "field" or source.value != "tool_calls":
                raise ValueError("a local call source must read message-owned tool_calls")
            if source.children[0].kind not in {"binding", "index", "model_call"}:
                raise ValueError("a local call source requires a message owner")
            predicates = list(node.children[1:])
            while predicates:
                predicate = predicates.pop()
                if predicate.kind == "literal":
                    if type(predicate.value) is not bool:
                        raise ValueError("a local call predicate must be Boolean")
                elif predicate.kind in {"and", "or", "not"} or predicate.kind == "conditional":
                    predicates.extend(predicate.children)
                elif predicate.kind not in {
                    "compare",
                    "string_compare",
                    "text_equals",
                    "field",
                    "index",
                    "refused",
                    "if_refused",
                    "call_any",
                    "call_all",
                }:
                    raise ValueError("a local call predicate must be Boolean")
            if (
                node.kind == "call_all"
                and node.children[0].kind != "call_filter"
                and model_expression_requires_model(node.children[1])
            ):
                raise ValueError("an unfiltered all call body cannot call a model")
        if node.kind == "trim":
            parts = node.value.split("\x1f") if type(node.value) is str else ()
            if (
                len(parts) != 4
                or not parts[0]
                or parts[1] not in {"score", "classify", "complete", "spans"}
                or parts[2] not in {"start", "end"}
                or parts[3] not in {"start", "none"}
            ):
                raise ValueError("invalid trim operation or selection settings")
            if (
                parent is None
                or parent.kind != "model_call"
                or position != 0
                or parent.value != "\x1f".join(parts[:2])
                or node.children[3:] != parent.children[1:]
            ):
                raise ValueError("trim must belong to its exact consuming model operation")
            minimum, maximum = {
                "score": (2, 3),
                "classify": (1, 2),
                "complete": (1, 2),
                "spans": (2, 2),
            }[parts[1]]
            if not minimum <= len(parent.children) <= maximum:
                raise ValueError("invalid consuming trim operation arguments")
            message_kinds = {
                "messages",
                "message_view",
                "message",
                "add_message",
                "as_messages",
                "flatten_messages",
                "concat",
                "slice",
                "message_select",
                "binding",
                "input_message",
                "index",
                "field",
                "conditional",
                "transform",
                "local_transform",
                "model_transform",
            }
            if node.children[0].kind not in message_kinds or (
                node.children[2].kind != "absent" and node.children[2].kind not in message_kinds
            ):
                raise ValueError("trim input and context require message expressions")
            if node.children[1].kind != "absent":
                validate_trim_size(node.children[1], parts[0])
        pending.extend((child, node, index) for index, child in enumerate(node.children))

    for mapped in message_maps:
        # Validate after the whole graph has passed its arity, cycle and size checks.
        # Prepared policies receive the same model-free-body contract as parsed rules.
        pending = list(mapped.children[1:])
        while pending:
            child = pending.pop()
            if child.kind in {"model_call", "split_any", "model_transform"}:
                raise ValueError("a message map cannot call a model in its filter or value")
            pending.extend(child.children)
        pending = [mapped.children[1]]
        while pending:
            predicate = pending.pop()
            if predicate.kind == "literal":
                if type(predicate.value) is not bool:
                    raise ValueError("a message map filter must be Boolean")
            elif predicate.kind in {"not", "and", "or", "conditional"}:
                pending.extend(predicate.children)
            elif predicate.kind not in {
                "compare",
                "string_compare",
                "text_equals",
                "field",
                "index",
            }:
                raise ValueError("a message map filter must be Boolean")
        pending = [mapped.children[2]]
        while pending:
            child = pending.pop()
            if child.kind == "conditional":
                pending.extend(child.children[1:])
            elif child.kind == "concat":
                pending.extend(child.children)
            elif child.kind in {"transform", "local_transform"}:
                pending.append(child.children[0])
            elif child.kind not in {
                "messages",
                "message_view",
                "message",
                "add_message",
                "message_select",
                "message_map",
                "as_messages",
                "flatten_messages",
                "binding",
                "slice",
                "field",
            }:
                raise ValueError("a message map must produce message values")

    pending = [expression]
    while pending:
        node = pending.pop()
        if node.kind in {"length", "flatten_messages"}:
            sources = [node.children[0]]
            while sources:
                source = sources.pop()
                if source.kind == "conditional":
                    sources.extend(source.children[1:])
                elif source.kind == "slice":
                    sources.append(source.children[0])
                elif node.kind == "length":
                    if source.kind != "message_map":
                        raise ValueError("map cardinality requires message-valued entries")
                elif source.kind not in {
                    "messages",
                    "message_view",
                    "message",
                    "add_message",
                    "message_map",
                    "message_select",
                    "as_messages",
                    "flatten_messages",
                    "binding",
                    "index",
                    "field",
                    "concat",
                    "transform",
                    "local_transform",
                    "model_transform",
                }:
                    raise ValueError("message conversion requires a message collection")
        pending.extend(node.children)

    # These predicates and per-item values have the same model-free contract when loaded
    # from a prepared policy as when compiled from source.
    pending = [expression]
    while pending:
        node = pending.pop()
        local = (
            node.children[1:]
            if node.kind == "map"
            else node.children[1:2]
            if node.kind == "message_select"
            else node.children[:1]
            if node.kind == "conditional"
            else ()
        )
        if any(model_expression_requires_model(child) for child in local):
            raise ValueError(f"a {node.kind} local predicate or value cannot call a model")
        pending.extend(node.children)


def model_expression_requires_model(expression: ModelExpression) -> bool:
    """Whether a validated expression can dispatch paid or remote work."""

    pending = [expression]
    while pending:
        node = pending.pop()
        if node.kind in {"model_call", "split_any", "model_transform", "trim"}:
            return True
        pending.extend(node.children)
    return False


def model_expression_local_candidates_only(
    expression: ModelExpression, aliases: frozenset[str]
) -> bool:
    """An ordering proof for explicit local spans, without granting local purity."""
    found = False
    pending = [expression]
    while pending:
        node = pending.pop()
        if node.kind == "model_call":
            if type(node.value) is not str:
                return False
            alias, _, operation = node.value.partition("\x1f")
            if alias not in aliases or operation != "spans":
                return False
            found = True
        elif node.kind in {"split_any", "model_transform", "trim"}:
            return False
        pending.extend(node.children)
    return found


def minimum_model_expression_cost(
    expression: ModelExpression, local_candidate_aliases: frozenset[str]
) -> Cost:
    """Classify the same lowered work at source compilation and policy loading."""
    if not model_expression_requires_model(expression):
        return Cost.PURE
    if model_expression_local_candidates_only(expression, local_candidate_aliases):
        return Cost.MODEL
    return Cost.LLM


def validate_trim_size(expression: ModelExpression, alias: str) -> None:
    """Only integer arithmetic and same-vocabulary written-text counts set a trim size."""
    pending = [expression]
    while pending:
        node = pending.pop()
        if node.kind == "literal" and type(node.value) is int:
            continue
        if node.kind in {"+", "-", "*"}:
            pending.extend(node.children)
            continue
        if (
            node.kind == "model_call"
            and node.value == alias + "\x1finput_tokens"
            and len(node.children) == 1
        ):
            texts = list(node.children)
            while texts:
                text = texts.pop()
                if text.kind not in {"message", "add_message", "literal", "text_ref", "parameter"}:
                    raise ValueError("trim token arithmetic requires written text")
                if text.kind == "literal" and type(text.value) is not str:
                    raise ValueError("trim token arithmetic requires written text")
                texts.extend(text.children)
            continue
        raise ValueError("trim size requires closed integer or written-text token arithmetic")


def validate_transform_expression_graph(
    expression: ModelExpression,
    *,
    maximum: int,
    validate_plan: Callable[[str], object],
    validate_reference: Callable[[str, bool], object] | None = None,
    additional_roots: tuple[ModelExpression, ...] = (),
) -> None:
    """Validate every transform occurrence across finalized model-expression roots.

    Shared DAG nodes count once per incoming occurrence, matching their serialized and
    evaluation shape. The active-path check rejects cycles without deduplicating siblings or
    resetting the aggregate transform budget between roots.
    """

    count = 0
    active: set[int] = set()
    stack: list[tuple[ModelExpression, bool]] = [
        (root, False) for root in reversed((expression, *additional_roots))
    ]
    while stack:
        node, leaving = stack.pop()
        identity = id(node)
        if leaving:
            active.remove(identity)
            continue
        if identity in active:
            raise ValueError("model expression contains a cycle")
        if node.kind in {"transform", "local_transform", "model_transform"}:
            count += 1
            if count > maximum:
                raise ValueError(
                    f"model expression exceeds {maximum} content transform applications"
                )
            if not isinstance(node.value, str):
                raise TypeError("compiled content transform must be a string")
            if node.kind == "transform":
                validate_plan(node.value)
            elif validate_reference is None:
                raise ValueError("adapter transforms require reference validation")
            else:
                validate_reference(node.value, node.kind == "model_transform")
        active.add(identity)
        stack.append((node, True))
        stack.extend((child, False) for child in reversed(node.children))


def validate_constructed_message_graph(
    expression: ModelExpression,
    *,
    additional_roots: tuple[ModelExpression, ...] = (),
) -> None:
    """Validate constructor occurrences, roles, and static text across finalized roots."""

    count = 0
    total_characters = 0
    total_bytes = 0
    active: set[int] = set()
    stack: list[tuple[ModelExpression, bool]] = [
        (root, False) for root in reversed((expression, *additional_roots))
    ]
    while stack:
        node, leaving = stack.pop()
        identity = id(node)
        if leaving:
            active.remove(identity)
            continue
        if identity in active:
            raise ValueError("model expression contains a cycle")
        if node.kind in {"message", "add_message"}:
            count += 1
            if count > MAX_CONSTRUCTED_MESSAGES:
                raise ValueError(
                    f"model expression exceeds {MAX_CONSTRUCTED_MESSAGES} constructed messages"
                )
            role_index = 0 if node.kind == "message" else 1
            content_index = role_index + 1
            role = node.children[role_index]
            if role.kind != "literal" or role.value not in {
                "system",
                "developer",
                "user",
                "assistant",
            }:
                raise ValueError(f"model expression kind {node.kind!r} has an invalid message role")
            content = node.children[content_index]
            if content.kind not in {
                "conditional",
                "extract_span",
                "extract_windows",
                "field",
                "if_refused",
                "join",
                "literal",
                "parameter",
                "text_ref",
            }:
                raise ValueError(f"model expression kind {node.kind!r} has invalid message content")
            if node.kind == "add_message" and node.children[0].kind not in {
                "message",
                "add_message",
            }:
                raise ValueError(
                    "model expression kind 'add_message' has an invalid constructor receiver"
                )
            if content.kind == "literal":
                if not isinstance(content.value, str):
                    raise TypeError("constructed message literal content must be a string")
                total_characters += len(content.value)
                if total_characters > MAX_CONSTRUCTED_TEXT_CHARACTERS:
                    raise ValueError(
                        "constructed input text exceeds "
                        f"{MAX_CONSTRUCTED_TEXT_CHARACTERS} characters"
                    )
                for character in content.value:
                    codepoint = ord(character)
                    if 0xD800 <= codepoint <= 0xDFFF:
                        raise ValueError("constructed message text must contain valid Unicode")
                    total_bytes += (
                        1
                        if codepoint <= 0x7F
                        else 2
                        if codepoint <= 0x7FF
                        else 3
                        if codepoint <= 0xFFFF
                        else 4
                    )
                    if total_bytes > MAX_CONSTRUCTED_TEXT_BYTES:
                        raise ValueError(
                            "constructed input text exceeds "
                            f"{MAX_CONSTRUCTED_TEXT_BYTES} UTF-8 bytes"
                        )
        active.add(identity)
        stack.append((node, True))
        stack.extend((child, False) for child in reversed(node.children))


@dataclass(frozen=True)
class StringSemantics:
    """How string matching behaves for an atom's predicate (the DSL string modifiers).

    Carries the Quarry ``StringModifiers`` surface plus decode / normalize
    pre-transforms. The matcher layer consumes these; here they are part of the atom's content identity so two atoms that match the
    same pattern with *different* semantics do not collide.
    """

    case_insensitive: bool = False
    fullword: bool = False
    base64: bool = False
    is_regex: bool = False
    decode: str = ""
    normalize: str = ""
    # "any" (match if any pattern hits) vs "all" (all must hit) for pattern lists.
    list_mode: str = "any"
    checks: tuple[str, ...] = ()

    def __post_init__(self):
        check_names(self.checks)

    def content_key(self) -> tuple:
        """Return the content key of the string semantics."""
        key = (
            self.case_insensitive,
            self.fullword,
            self.base64,
            self.is_regex,
            self.decode,
            self.normalize,
            self.list_mode,
        )
        return (*key, self.checks) if self.checks else key


@dataclass(frozen=True)
class AtomSpec:
    """An immutable boolean question about one event or the static environment.

    Fields:
        atom_id: content-derived structural hash (set by :func:`make_atom` /
            :class:`AtomInterner`; identical content -> identical id).
        domain: EVENT or STATIC.
        selector: for EVENT, the surface/kind the event must belong to (e.g.
            ``tool_calls``); for STATIC, the static collection name (e.g. ``tools``).
        value_expr_key: a canonical string key for the value being tested (the field
            path / function); the atom stores only this canonical key so it is a pure,
            hashable description.
        predicate: the test kind — contains / regex / equals / count / position /
            length / entropy / ratio / near / order / fuzzy / capability / classifier.
        patterns: the operands of the predicate (patterns, a capability tag, etc.).
        string_semantics: string-matching modifiers + transforms.
        op / number: comparator + numeric operand for scalar-gate predicates.
        cost: grounding cost tier.
        detector / detector_arg / class_index: external-backend routing (classifier).
        cache_policy: scan-local dedup key (defaults to the atom id).
        evidence_policy: what provenance to retain ("span" | "event" | "none").
        parameter_names: capture-binding parameter names, if this atom is
            value-parameterized (empty for ordinary atoms).
    """

    domain: AtomDomain
    selector: str
    value_expr_key: str
    predicate: str
    patterns: tuple[str, ...] = ()
    string_semantics: StringSemantics = field(default_factory=StringSemantics)
    op: str = ""
    number: float | None = None
    cost: Cost = Cost.PURE
    detector: str = ""
    detector_arg: str = ""
    class_index: int = 1
    # External-classifier decision threshold folded from a literal DSL arg (e.g.
    # ``model_scan(model, field, 0.72, 3)`` → 0.72). None = the function's own default
    # applies. Distinct from ``number`` (a folded DSL *comparator* operand) so the two
    # never conflate. Part of the content key so distinct thresholds are distinct atoms.
    threshold: float | None = None
    # Vestigial second detector literal (an explicit per-atom runtime model id). No DSL
    # function folds it, so it stays "". Retained in the content key (never
    # dropped) so every existing atom keeps its exact historical identity and dfa_hash.
    detector_model: str = ""
    # A second detector literal for ``llm_score`` — the constitution/policy text (or a
    # ``text_ref`` name) its rule scores the conversation against (e.g.
    # ``llm_score("model", "policy", conversation())``). ``detector_arg`` holds the model id,
    # so the constitution needs its own slot. Part of the content key so rules scoring against
    # different constitutions are distinct atoms.
    constitution: str = ""
    # True when ``constitution`` is a text_ref NAME (resolved from config.texts at scan time),
    # False when it is literal policy text. Part of the content key so a named ref and a
    # literal of the same string stay distinct atoms.
    constitution_is_ref: bool = False
    # Chunked scoring (``llm_chunk_reduce``): the per-chunk input-token budget folded from
    # ``llm_split_conversation(model, conversation(), N)``'s third argument. 0 = not a chunked
    # atom. Part of the content key: two rules scoring the same constitution under DIFFERENT
    # token budgets get different chunk boundaries, hence different verdicts, hence must not
    # intern to one atom.
    chunk_max_tokens: int = 0
    # How the per-chunk values reduce to the single number the comparator sees: "max" / "min"
    # (the quantifier forms — which one is correct depends on the comparator's direction, not
    # just on any/all) or "count" (the cardinality form, `count([c for c in … if …]) >= N`).
    # Empty = not chunked. In the content key for the same reason as ``chunk_max_tokens``.
    chunk_combine: str = ""
    # WHICH per-chunk scalar is reduced: "llm_score" (a constitution score) or
    # "llm_input_tokens" (a token count). Empty = not chunked. In the content key because two
    # atoms can otherwise agree on every other folded field — an ``llm_score`` atom with an
    # empty constitution and an ``llm_input_tokens`` atom — and must not intern together.
    chunk_scalar: str = ""
    # For ``chunk_combine="count"`` only: the PER-CHUNK threshold test whose satisfying chunks
    # are counted. The atom's own ``op``/``number`` are then the OUTER comparison against the
    # count (`>= 2`), so a cardinality atom carries two comparisons, not one. Empty/0.0 for the
    # max/min forms. In the content key: counting chunks above 0.9 is a different question from
    # counting chunks above 0.5 under an otherwise identical rule.
    chunk_inner_op: str = ""
    chunk_inner_number: float = 0.0
    evidence_policy: str = "span"
    parameter_names: tuple[str, ...] = ()
    # Per-surface ordinal constraint (from indexed access like ``user_messages[0]``):
    # the atom fires only at the event whose ordinal within ``selector`` equals this.
    # None = no positional constraint (any event on the surface).
    ordinal: int | None = None
    # Vestigial. A tool result is ONE canonical event on both the ``messages`` and
    # ``tool_responses`` surfaces, so there is no dual-surface reachability to disable and the
    # compiler never sets this — a ``tool_responses``↔``tool_responses`` flow already requires
    # two distinct response events. Retained (always False) in the content key so every existing
    # atom keeps its exact historical identity/dfa_hash rather than churning the whole corpus.
    no_pair_reachability: bool = False
    # Windowed-surface constraint (from a slice like ``messages[-4:]``): the atom fires only
    # at events whose ordinal within ``selector`` falls in the Python-style window
    # [slice_start:slice_stop), resolved against the surface size at grounding (negative
    # bounds count from the end). ``is_slice`` distinguishes an explicit window from "no
    # constraint"; it gates the window into the content key (below) so a sliced atom interns
    # distinctly WITHOUT perturbing the identity of every non-sliced atom.
    slice_start: int | None = None
    slice_stop: int | None = None
    is_slice: bool = False
    # Typed model-input selection for an inference op (llm_score / llm_input_tokens /
    # llm_complete): the conversation-valued rule argument.
    #
    # ``input_pipeline is None`` is the DEFAULT — ``conversation()``, the whole transcript WITH
    # the request's offered tools — so every existing atom keeps its exact historical
    # identity/dfa_hash. Any other value selects a Messages value (NO tools) and is an ORDERED
    # pipeline of steps applied left-to-right to the root ``Messages`` at grounding time:
    #   ``()``                        → the whole transcript (messages /
    #                                   conversation().messages), no tools
    #   ``(("role", "user_messages"),)`` → a role filter (user_messages / messages.user_messages)
    #   ``(("slice", a, b),)``        → a window (messages[a:b])
    #   chained, order-preserving     → e.g. slice-then-filter vs filter-then-slice differ, and
    #                                   cross-role chains (user→assistant) resolve to empty
    # ``message(...).add_message(...)`` constructed input uses ``constructed_input`` (below).
    # ``input_pipeline`` is gated into the content key whenever it is not None so a distinct
    # selection interns distinctly without perturbing the identity of a plain conversation() atom.
    input_pipeline: tuple[tuple, ...] | None = None
    # Constructed model input for ``llm_score``: a literal synthetic conversation built from a
    # ``message(role, content)[.add_message(...)]*`` chain in the rule. Empty = not constructed
    # (whole transcript or a window). Each turn is a ``(role, content)`` pair. Gated into the
    # content key below so a constructed-input atom interns distinctly WITHOUT perturbing the
    # identity of every non-constructed atom.
    constructed_input: tuple[tuple[str, str], ...] = ()
    # Dynamic constructed-content field paths, one per ``None`` (dynamic) turn in
    # ``constructed_input``, in slot order. Empty = no dynamic slot, OR exactly one dynamic slot
    # (which keeps its historical single-field representation via ``value_expr_key`` so its atom
    # identity is unchanged). Set only for TWO OR MORE dynamic slots, all of which must reference
    # the SAME event source; the oracle resolves each field off that source and the scanner fills
    # the slots in order. Gated into the content key below only when present.
    constructed_field_paths: tuple[str, ...] = ()
    # Closed model-expression payload. It is present only on the version 2 model-object
    # lowering and is evaluated by the scanner before the DFA sees one boolean value.
    model_expression: ModelExpression | None = None
    # Content-derived id; filled by make_atom(). Excluded from the content key so it
    # cannot affect its own hash.
    atom_id: str = ""

    def content_key(self) -> tuple:
        """The tuple that defines this atom's identity — everything *except* the id and
        the cache/evidence *policies* (which are annotations, not part of the question).
        Two atoms with the same content key ask the same boolean question."""
        key = (
            self.domain.value,
            self.selector,
            self.value_expr_key,
            self.predicate,
            self.patterns,
            self.string_semantics.content_key(),
            self.op,
            self.number,
            self.cost.value,
            self.detector,
            self.detector_arg,
            self.class_index,
            self.threshold,
            self.detector_model,
            self.constitution,
            self.constitution_is_ref,
            self.chunk_max_tokens,
            self.chunk_combine,
            self.chunk_scalar,
            self.chunk_inner_op,
            self.chunk_inner_number,
            self.parameter_names,
            self.ordinal,
            self.no_pair_reachability,
        )
        # Append the window ONLY for sliced atoms so non-sliced atoms keep their exact
        # historical identity (and every existing rule keeps its dfa_hash).
        if self.is_slice:
            key = (*key, "slice", self.slice_start, self.slice_stop)
        # A Messages selection (no tools) — any ordered role-filter/slice pipeline — is a
        # distinct model input from the default conversation(); fold it in only when present, so
        # a plain conversation() atom (input_pipeline is None) keeps its exact historical identity.
        if self.input_pipeline is not None:
            key = (*key, "input_pipeline", self.input_pipeline)
        if self.constructed_input:
            key = (*key, "constructed", self.constructed_input)
        # Multiple dynamic content field paths distinguish otherwise-identical constructed atoms;
        # gated only when present so a single-slot (or all-literal) atom keeps its identity.
        if self.constructed_field_paths:
            key = (*key, "constructed_fields", self.constructed_field_paths)
        if self.model_expression is not None:
            key = (*key, "model_expression", self.model_expression.content_key())
        return key


def _encode_content_key(key: tuple) -> str:
    """Canonical identity shared by atom IDs and the interner.

    Tuple equality alone conflates values such as ``True`` and ``1`` even though
    their JSON encodings (and therefore their atom IDs) differ.
    """
    return json.dumps(key, sort_keys=True, separators=(",", ":"), default=_json_default)


def _hash_content_key(key: tuple) -> str:
    """Deterministic short structural hash of an atom content key."""
    return _hash_encoded_content_key(_encode_content_key(key))


def _hash_encoded_content_key(encoded: str) -> str:
    """Hash a canonical content key without encoding it a second time."""
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    return f"atom_{digest[:16]}"


def _json_default(o):
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def is_per_tool_static(spec: AtomSpec) -> bool:
    """True for a genuine PER-TOOL existential atom (``any tool in tools where φ(tool)``).

    ``surface_count`` and ``tool_names_all`` atoms are whole-collection aggregates grounded
    once at the boot step. Routing either through the per-tool loop is wrong: it would
    ground a collection-wide predicate against one tool object. A conversation with
    ZERO tools would run the loop zero times and return no-match even when ``len(tools) < 1``
    should hold. Excluding the aggregate keeps per-tool grounding for real existentials only.
    """
    return (
        spec.domain is AtomDomain.STATIC
        and spec.selector == "tools"
        and spec.predicate not in {"surface_count", "tool_names_all", "tool_quantifier"}
    )


# Selector of an atom that tests a captured value itself (``"x" in v``): a static atom whose
# text is the value the capture runner binds.
CAPTURE_VALUE = "\x00capture_value"


def make_atom(**kwargs) -> AtomSpec:
    """Construct an :class:`AtomSpec` with a content-derived id.

    Any ``atom_id`` passed in is ignored; the id is always derived from the content so
    it is deterministic and collision-resistant across rules.
    """
    kwargs.pop("atom_id", None)
    spec = AtomSpec(**kwargs)
    atom_id = _hash_content_key(spec.content_key())
    # make_atom's callers pass explicit, correctly-typed fields; ty can't verify the merged
    # **dict unpack into the dataclass, so suppress the (false-positive) argument-type
    # diagnostics.
    return AtomSpec(**{**kwargs, "atom_id": atom_id})  # type: ignore


class AtomInterner:
    """Returns one canonical :class:`AtomSpec` per distinct content, across all rules.

    Interning is the mechanism behind cross-rule sharing: two rules asking the same
    question get the same object (and id), so the executor grounds it once per scan.
    """

    def __init__(self) -> None:
        self._by_key: dict[str, AtomSpec] = {}

    def intern(self, spec: AtomSpec) -> AtomSpec:
        """Intern the given atom spec."""
        content_key = spec.content_key()
        key = _encode_content_key(content_key)
        existing = self._by_key.get(key)
        if existing is not None:
            return existing
        canonical = spec if spec.atom_id else replace(spec, atom_id=_hash_encoded_content_key(key))
        self._by_key[key] = canonical
        return canonical

    def make(self, **kwargs) -> AtomSpec:
        """Build (with content id) and intern in one step."""
        return self.intern(make_atom(**kwargs))

    def __len__(self) -> int:
        return len(self._by_key)

    @property
    def specs(self) -> tuple[AtomSpec, ...]:
        """Return the specs of the atom interner."""
        return tuple(self._by_key.values())
