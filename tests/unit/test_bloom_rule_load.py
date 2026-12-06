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

"""Loading and admission of the ``bloom_hits_at_least`` rule condition."""

import pytest

from quarry.config import QuarryConfig
from quarry.dsl.parser import DSLParser
from quarry.engine.atoms import AtomDomain
from quarry.engine.compiler import compile_rule
from quarry.engine.witness import describe_atom
from quarry.integrations.resources import ResourcePreparationError
from quarry.policy import compile_policy
from quarry.policy_serialization import load_compiled_policy
from quarry.safety.quality import quality_warnings
from quarry.scanner import DSLScanner
from quarry.types.bloom import BloomFilter
from quarry.types.exceptions import RuleError
from tests.unit.bloom_reference import build_filter

RULE = r"""rule "Numbers"
strings:
    $candidate = "\b[0-9]{12}\b" regex
condition:
    bloom_hits_at_least(messages, $candidate, "individual_numbers", 3)
"""
CALL = 'bloom_hits_at_least(messages, $candidate, "individual_numbers", 3)'


def _config(rule=RULE, **filters):
    parsed = {name: BloomFilter.from_bytes(data) for name, data in filters.items()}
    return QuarryConfig(quarry_rule_texts=(rule,), config_version=2, bloom_filters=parsed)


def _with_condition(condition: str) -> str:
    return RULE.split("condition:")[0] + "condition:\n    " + condition + "\n"


def test_the_rule_loads_as_one_conversation_wide_atom():
    scanner = DSLScanner(_config(individual_numbers=build_filter([])))
    (spec,) = scanner.compiled_rules["Numbers"].atom_specs.values()
    assert (spec.domain, spec.selector, spec.predicate) == (
        AtomDomain.STATIC,
        "messages",
        "bloom_hits",
    )
    assert (spec.value_expr_key, spec.patterns, spec.op, spec.number) == (
        "bloom:default_fnv_1a:individual_numbers",
        (r"\b[0-9]{12}\b",),
        ">=",
        3.0,
    )
    assert spec.string_semantics.is_regex and spec.evidence_policy == "none"
    assert scanner.resource_requirements["bloom_filters"] == {"individual_numbers"}


def _atom(rule):
    scanner = DSLScanner(_config(rule, individual_numbers=build_filter([])))
    (spec,) = scanner.compiled_rules["Numbers"].atom_specs.values()
    return spec


def test_an_omitted_hash_name_is_the_upstream_default():
    omitted = _atom(RULE)
    explicit = _atom(RULE.replace(", 3)", ', 3, "default_fnv_1a")'))
    assert explicit == omitted
    assert explicit.atom_id == omitted.atom_id


def test_a_call_differing_only_in_hash_name_is_another_atom():
    fnv = _atom(RULE)
    sha = _atom(RULE.replace(", 3)", ', 3, "default_sha256")'))
    assert sha.value_expr_key == "bloom:default_sha256:individual_numbers"
    assert sha.atom_id != fnv.atom_id
    sha_call = CALL.replace(", 3)", ', 3, "default_sha256")')
    both = _with_condition(f"{CALL} and {sha_call}")
    scanner = DSLScanner(_config(both, individual_numbers=build_filter([])))
    keys = {spec.value_expr_key for spec in scanner.compiled_rules["Numbers"].atom_specs.values()}
    assert keys == {
        "bloom:default_fnv_1a:individual_numbers",
        "bloom:default_sha256:individual_numbers",
    }
    assert scanner.resource_requirements["bloom_filters"] == {"individual_numbers"}


def test_an_unknown_hash_name_lists_the_supported_names():
    with pytest.raises(RuleError, match="default_fnv_1a.*default_sha256"):
        DSLScanner(
            _config(RULE.replace(", 3)", ', 3, "md5")'), individual_numbers=build_filter([]))
        )


def test_an_unregistered_filter_fails_to_load():
    with pytest.raises(ResourcePreparationError, match="individual_numbers"):
        DSLScanner(_config(other=build_filter([])))


def test_an_unregistered_filter_named_with_a_hash_fails_to_load():
    rule = RULE.replace(", 3)", ', 3, "default_sha256")')
    with pytest.raises(ResourcePreparationError, match="individual_numbers"):
        DSLScanner(_config(rule, other=build_filter([])))


def test_a_rule_without_the_condition_requires_no_filter():
    scanner = DSLScanner(_config(_with_condition('user_said("x")')))
    assert scanner.resource_requirements["bloom_filters"] == set()


@pytest.mark.parametrize(
    "surface",
    [
        "messages",
        "user_messages",
        "assistant_messages",
        "system_messages",
        "developer_messages",
        "tool_responses",
    ],
)
def test_each_message_surface_is_accepted(surface):
    DSLScanner(
        _config(RULE.replace("(messages,", f"({surface},"), individual_numbers=build_filter([]))
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("(messages,", "(tool_calls,"),
        ("(messages,", "(messages[-2:],"),
        ("(messages,", "(messages[0],"),
        ("(messages,", "(system_prompt,"),
        ("$candidate,", '"[0-9]+",'),
        ("$candidate,", "$missing,"),
        ('" regex', '"'),
        ('" regex', '" regex nocase'),
        (r'"\b[0-9]{12}\b" regex', '["a", "b"] regex'),
        ('"individual_numbers"', "messages"),
        (", 3)", ", 0)"),
        (", 3)", ", -1)"),
        (", 3)", ", 10001)"),
        (", 3)", ", 2.5)"),
        (", 3)", ", true)"),
        (", 3)", ")"),
        (", 3)", ", 3, 4)"),
        (", 3)", ', 3, "default_md5")'),
        (", 3)", ', 3, "fnv_1a")'),
        (", 3)", ', 3, "DEFAULT_FNV_1A")'),
        (", 3)", ', 3, "")'),
        (", 3)", ", 3, messages)"),
        (", 3)", ", 3, $candidate)"),
        (", 3)", ', 3, "default_fnv_1a", "default_fnv_1a")'),
        ("bloom_hits_at_least(", 'user_said("x") before bloom_hits_at_least('),
    ],
)
def test_an_unsupported_shape_fails_to_load(old, new):
    assert old in RULE
    with pytest.raises(RuleError):
        DSLScanner(_config(RULE.replace(old, new), individual_numbers=build_filter([])))


def test_the_largest_threshold_compiles_and_round_trips():
    rule = RULE.replace(", 3)", ", 10000)")
    filters = {"individual_numbers": BloomFilter.from_bytes(build_filter(["000000000001"]))}
    runtime = QuarryConfig(config_version=2, bloom_filters=filters)
    policy = compile_policy(rule, runtime_config=runtime)
    loaded = load_compiled_policy(policy.to_bytes(), runtime_config=runtime)
    conversation = {"messages": [{"role": "user", "content": "000000000001"}]}
    for candidate in (policy, loaded):
        result = candidate.scan(conversation)
        assert result.is_complete and result.rule_matches == []


@pytest.mark.parametrize(
    "condition",
    [
        f"not {CALL}",
        f"not not {CALL}",
        f'user_said("x") and {CALL}',
        f"{CALL} or (len(messages) > 3 and not {CALL})",
        # A flow beside the session-wide condition, not reading it, is independent.
        f'{CALL} and user_said("x") before user_said("y")',
        f'(user_said("x") before user_said("y")) or {CALL}',
        f'(any m in user_messages where m.content contains "x") and {CALL}',
    ],
)
def test_boolean_composition_loads(condition):
    DSLScanner(_config(_with_condition(condition), individual_numbers=build_filter([])))


# The condition is allowed only under `and`, `or` and `not` from the rule's root: inside a
# comprehension, a called rule or an alias, its evaluation would be cited through the
# enclosing element's evidence (excerpts or message spans of candidate-bearing messages).
@pytest.mark.parametrize(
    "condition",
    [
        f"any m in user_messages where {CALL}",
        f"all m in user_messages where {CALL}",
        f'any m in user_messages where (m.content contains "x" and {CALL})',
        f'all m in user_messages where (m.content contains "x" or not {CALL})',
        f"count([m for m in user_messages if {CALL}]) > 0",
        f"any t in tools where {CALL}",
        f"{CALL} as hit and hit",
        # Without parentheses `and` belongs to the comprehension body.
        f'any m in user_messages where m.content contains "x" and {CALL}',
    ],
)
def test_the_condition_cannot_be_nested_below_a_root_boolean(condition):
    with pytest.raises(RuleError, match="bloom_hits_at_least"):
        DSLScanner(_config(_with_condition(condition), individual_numbers=build_filter([])))


# A count over the whole history cannot say how many hits had been seen by an earlier
# event, so the condition cannot be a temporal operand in any wrapping: it would read
# turns after the event being ordered.
@pytest.mark.parametrize(
    "condition",
    [
        f'user_said("x") before {CALL}',
        f'{CALL} before user_said("x")',
        f'user_said("x") after {CALL}',
        f'user_said("x") after(within:2) {CALL}',
        f'{CALL} until user_said("x")',
        f'user_said("x") until {CALL}',
        f'({CALL} or user_said("y")) before user_said("x")',
        f'any m in user_messages where (m.content contains "a" and {CALL}) before user_said("x")',
        f'user_said("x") before any m in user_messages where (m.content contains "a" or {CALL})',
        f'all m in user_messages where (m.content contains "a" or {CALL}) until user_said("x")',
        f'any m in user_messages where (m.content contains "a" before {CALL})',
        f'any m in user_messages where ((m.content contains "a" and {CALL}) before user_said("x"))',
        f'{CALL} as hit and (any m in user_messages where (m.content contains "a" and hit)) '
        'before user_said("x")',
    ],
)
def test_the_condition_cannot_be_a_temporal_operand(condition):
    with pytest.raises(RuleError, match="bloom_hits_at_least"):
        DSLScanner(_config(_with_condition(condition), individual_numbers=build_filter([])))


def _called(condition: str) -> str:
    return (
        RULE
        + f"""rule "Caller"
imports:
    counted = "Numbers"
condition:
    {condition}
"""
    )


@pytest.mark.parametrize(
    "condition",
    [
        "counted(messages)",
        "counted(user_messages)",
        "not counted(messages)",
        'user_said("x") and counted(messages)',
        'counted(messages) before user_said("x")',
        'user_said("x") until counted(messages)',
        'any m in user_messages where (m.content contains "a" and counted(messages)) '
        'before user_said("x")',
    ],
)
def test_a_called_rule_with_the_condition_is_rejected(condition):
    with pytest.raises(RuleError, match="bloom_hits_at_least"):
        DSLScanner(_config(_called(condition), individual_numbers=build_filter([])))


@pytest.mark.parametrize(
    "condition",
    [f"true or {CALL}", f"{CALL} or true", f"false and {CALL}", f"{CALL} and false"],
)
def test_a_folded_condition_still_needs_its_filter_configured(condition):
    rule = _with_condition(condition)
    DSLScanner(_config(rule, individual_numbers=build_filter([])))
    with pytest.raises(ResourcePreparationError, match="individual_numbers"):
        DSLScanner(_config(rule, other=build_filter([])))


def test_the_rule_has_no_quality_warning_and_a_readable_description():
    scanner = DSLScanner(_config(individual_numbers=build_filter([])))
    artifact = scanner.compiled_rules["Numbers"]
    assert quality_warnings(scanner.loaded_rules["Numbers"], artifact) == []
    (spec,) = artifact.atom_specs.values()
    assert describe_atom(spec) == (
        r'distinct Bloom hits of ["\b[0-9]{12}\b"] in messages against '
        '"individual_numbers" (default_fnv_1a) >= 3'
    )


def test_the_rule_compiles_without_a_registry():
    # Documentation examples compile through compile_rule alone
    # (tests/language/test_documented_rules.py), so the compiler does not check the name.
    assert compile_rule(DSLParser().parse(RULE)).ok
