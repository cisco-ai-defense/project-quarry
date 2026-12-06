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

"""Compiled policies pin the Bloom filters they read by digest and never embed them."""

import asyncio
import hashlib
from pathlib import Path

import orjson
import pytest

from quarry.config import QuarryConfig
from quarry.integrations.resources import ResourcePreparationError
from quarry.policy import compile_policy
from quarry.policy_serialization import load_compiled_policy
from quarry.types.bloom import BloomFilter
from tests.unit.bloom_reference import build_filter

RULE = r"""rule "Numbers"
strings:
    $candidate = "\b[0-9]{12}\b" regex
condition:
    bloom_hits_at_least(messages, $candidate, "individual_numbers", 3)
"""
A, B, C, D = "000000000001", "000000000002", "000000000003", "000000000004"
FILTER = build_filter([A, B, C, D])
OTHER = build_filter(["unrelated"])
KEY = b"k" * 32
BASELINE = Path(__file__).resolve().parents[1] / "fixtures/policies/legacy-baseline-policy.json"


def history(*turns):
    return {"messages": [{"role": "user", "content": text} for text in turns]}


def _runtime(data=FILTER, **others):
    filters = {"individual_numbers": BloomFilter.from_bytes(data)}
    filters.update({name: BloomFilter.from_bytes(raw) for name, raw in others.items()})
    return QuarryConfig(config_version=2, bloom_filters=filters)


def _document(rule=RULE, **kwargs):
    return orjson.loads(compile_policy(rule, runtime_config=_runtime(**kwargs)).to_bytes())


def test_a_policy_round_trips_and_keeps_its_verdicts():
    policy = compile_policy(RULE, runtime_config=_runtime())
    encoded = policy.to_bytes()
    document = orjson.loads(encoded)
    assert document["bloom_filters"] == {"individual_numbers": hashlib.sha256(FILTER).hexdigest()}
    assert FILTER[:-20].hex() not in encoded.hex()  # bits are not embedded
    loaded = load_compiled_policy(encoded, runtime_config=_runtime())
    assert loaded.to_bytes() == encoded and loaded.policy_digest == policy.policy_digest
    for conversation, expected in ((history(A, B, C), ["Numbers"]), (history(A, B, A), [])):
        for candidate in (policy, loaded):
            result = candidate.scan(conversation)
            result.raise_for_status()
            assert result.rule_matches == expected
    assert asyncio.run(loaded.scan_async(history(A, B, C))).rule_matches == ["Numbers"]


SHA_RULE = RULE.replace(", 3)", ', 3, "default_sha256")')
SHA_FILTER = build_filter([A, B, C, D], hash_name="default_sha256")


def test_a_policy_naming_a_hash_round_trips_and_keeps_its_verdicts():
    runtime = _runtime(SHA_FILTER)
    policy = compile_policy(SHA_RULE, runtime_config=runtime, evidence_key=KEY)
    encoded = policy.to_bytes()
    atom = _bloom_atom(orjson.loads(encoded))
    assert atom["value_expr_key"] == "bloom:default_sha256:individual_numbers"
    loaded = load_compiled_policy(encoded, runtime_config=runtime)
    assert loaded.to_bytes() == encoded and loaded.policy_digest == policy.policy_digest
    for candidate in (policy, loaded):
        assert candidate.scan(history(A, B, C)).rule_matches == ["Numbers"]
        assert candidate.scan(history(A, B, "000000000005")).rule_matches == []
    # The same file read with the other hash misses its members.
    fnv = compile_policy(RULE, runtime_config=runtime, evidence_key=KEY)
    assert fnv.scan(history(A, B, C)).rule_matches == []


def test_an_explicit_default_hash_compiles_to_the_same_atom():
    # The rule text, and so the source digest and the node label, differ; the atom does not.
    explicit = RULE.replace(", 3)", ', 3, "default_fnv_1a")')
    first = _document()
    second = orjson.loads(compile_policy(explicit, runtime_config=_runtime()).to_bytes())
    assert _bloom_atom(second) == _bloom_atom(first)
    assert second["bloom_filters"] == first["bloom_filters"]


def test_policies_differing_only_in_hash_name_differ_in_digest():
    first = compile_policy(RULE, runtime_config=_runtime(), evidence_key=KEY)
    second = compile_policy(SHA_RULE, runtime_config=_runtime(), evidence_key=KEY)
    assert second.policy_digest != first.policy_digest
    assert (
        orjson.loads(second.to_bytes())["bloom_filters"]
        == orjson.loads(first.to_bytes())["bloom_filters"]
    )


def test_only_the_filters_the_rule_reads_are_pinned():
    encoded = compile_policy(RULE, runtime_config=_runtime(other=OTHER)).to_bytes()
    assert set(orjson.loads(encoded)["bloom_filters"]) == {"individual_numbers"}
    assert OTHER[:-20].hex() not in encoded.hex()
    # An unrelated filter may be absent, added or changed at load time.
    for runtime in (_runtime(), _runtime(other=build_filter(["changed"]))):
        assert load_compiled_policy(encoded, runtime_config=runtime).to_bytes() == encoded


def test_load_rejects_a_runtime_without_the_filter():
    encoded = compile_policy(RULE, runtime_config=_runtime()).to_bytes()
    with pytest.raises(ValueError, match="individual_numbers"):
        load_compiled_policy(encoded, runtime_config=QuarryConfig(config_version=2))
    with pytest.raises(ValueError, match="individual_numbers"):
        load_compiled_policy(encoded)


def test_load_rejects_a_filter_whose_bytes_changed():
    encoded = compile_policy(RULE, runtime_config=_runtime()).to_bytes()
    with pytest.raises(ValueError, match="individual_numbers"):
        load_compiled_policy(encoded, runtime_config=_runtime(build_filter([A, B, C])))


def test_load_rejects_a_change_to_any_filter_the_rule_reads():
    second = CALL.replace("individual_numbers", "second")
    rule = RULE.replace(CALL, f"{CALL} or {second}")
    encoded = compile_policy(rule, runtime_config=_runtime(second=OTHER)).to_bytes()
    with pytest.raises(ValueError, match="second"):
        load_compiled_policy(encoded, runtime_config=_runtime(second=build_filter(["changed"])))


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d.pop("bloom_filters"),
        lambda d: d.update(bloom_filters={}),
        lambda d: d.update(bloom_filters=[]),
        lambda d: d["bloom_filters"].update(extra="0" * 64),
        lambda d: d["bloom_filters"].update(individual_numbers="not-a-digest"),
        lambda d: d["bloom_filters"].update(individual_numbers="A" * 64),
        lambda d: d["bloom_filters"].update(individual_numbers=7),
    ],
    ids=["missing", "empty", "array", "extra", "short", "uppercase", "number"],
)
def test_load_rejects_an_inconsistent_filter_record(edit):
    document = _document()
    edit(document)
    with pytest.raises(ValueError):
        load_compiled_policy(orjson.dumps(document), runtime_config=_runtime())


def test_load_rejects_a_filter_record_on_a_policy_that_reads_none():
    document = orjson.loads(
        compile_policy('rule "G"\ncondition:\n    user_said("hello")\n').to_bytes()
    )
    document["bloom_filters"] = {"individual_numbers": hashlib.sha256(FILTER).hexdigest()}
    with pytest.raises(ValueError, match="Bloom"):
        load_compiled_policy(orjson.dumps(document), runtime_config=_runtime())


def _bloom_atom(document):
    (atom,) = document["rule"]["artifact"]["atom_specs"]
    assert atom["predicate"] == "bloom_hits"
    return atom


@pytest.mark.parametrize(
    "edit",
    [
        lambda a: a.update(op="<"),
        lambda a: a.update(number=0.0),
        lambda a: a.update(number=-1.0),
        lambda a: a.update(number=2.5),
        lambda a: a.update(number=10001.0),
        lambda a: a.update(number=None),
        lambda a: a.update(patterns=[]),
        lambda a: a.update(patterns=["[0-9]+", "[a-z]+"]),
        lambda a: a.update(selector="tool_calls"),
        lambda a: a.update(domain="event"),
        lambda a: a.update(value_expr_key="bloom:"),
        lambda a: a.update(value_expr_key="bloom:individual_numbers"),
        lambda a: a.update(value_expr_key="bloom:default_md5:individual_numbers"),
        lambda a: a.update(value_expr_key="bloom::individual_numbers"),
        lambda a: a.update(value_expr_key="bloom:default_fnv_1a:"),
        lambda a: a.update(value_expr_key="field:content"),
        lambda a: a.update(evidence_policy="span"),
        lambda a: a["string_semantics"].update(case_insensitive=True),
        lambda a: a["string_semantics"].update(is_regex=False),
        lambda a: a.update(cost="llm"),
    ],
    ids=[
        "op",
        "zero",
        "negative",
        "fraction",
        "too-large",
        "no-number",
        "no-pattern",
        "two-patterns",
        "tool-calls",
        "event-domain",
        "empty-name",
        "no-hash",
        "unknown-hash",
        "empty-hash",
        "empty-filter-name",
        "not-bloom-key",
        "span-evidence",
        "nocase",
        "not-regex",
        "llm-cost",
    ],
)
def test_load_rejects_a_bloom_atom_the_compiler_cannot_produce(edit):
    document = _document()
    edit(_bloom_atom(document))
    with pytest.raises(ValueError):
        load_compiled_policy(orjson.dumps(document), runtime_config=_runtime())


def _compiled_with_bloom_atom(monkeypatch, **changes):
    """Compile RULE with the Bloom atom's fields changed before its ID, automaton and tree are
    built, so the document is self-consistent and only the loader's atom check can reject it."""
    import quarry.engine.compiler as compiler_module

    make_atom = compiler_module.make_atom

    def edited(**fields):
        if fields.get("predicate") == "bloom_hits":
            fields.update(changes)
        return make_atom(**fields)

    with monkeypatch.context() as patched:
        patched.setattr(compiler_module, "make_atom", edited)
        return compile_policy(RULE, runtime_config=_runtime(), evidence_key=KEY).to_bytes()


@pytest.mark.parametrize(
    "changes",
    [
        {"number": 1.5},
        {"number": 10001.0},
        {"patterns": ("[0-9]+", "[a-z]+")},
        {"evidence_policy": "span"},
    ],
    ids=["fraction", "too-large", "two-patterns", "span-evidence"],
)
def test_load_rejects_a_self_consistent_bloom_atom_the_compiler_cannot_produce(
    monkeypatch, changes
):
    load_compiled_policy(_compiled_with_bloom_atom(monkeypatch), runtime_config=_runtime())
    with pytest.raises(ValueError, match="Bloom"):
        load_compiled_policy(
            _compiled_with_bloom_atom(monkeypatch, **changes), runtime_config=_runtime()
        )


@pytest.mark.parametrize(
    "key",
    [
        "bloom:individual_numbers",
        "bloom:x",
        "bloom:default_md5:individual_numbers",
        "bloom::individual_numbers",
        "bloom:default_fnv_1a:",
    ],
)
def test_a_bloom_atom_key_is_checked_even_with_a_consistent_atom_id(key):
    # Editing a wire key also changes the content-derived atom id; rebuild the atom so
    # only the key check can reject it.
    import dataclasses

    from quarry.dsl.parser import DSLParser
    from quarry.engine.atoms import make_atom
    from quarry.engine.compiler import compile_rule
    from quarry.policy_serialization import _check_bloom_atoms

    artifact = compile_rule(DSLParser().parse(RULE)).artifact
    (spec,) = artifact.atom_specs.values()
    fields = {f.name: getattr(spec, f.name) for f in dataclasses.fields(spec)}
    edited = make_atom(**{**fields, "value_expr_key": key})
    tampered = dataclasses.replace(artifact, atom_specs={edited.atom_id: edited})
    with pytest.raises(ValueError, match="Bloom"):
        _check_bloom_atoms(tampered)
    _check_bloom_atoms(artifact)


def test_load_rejects_a_bloom_atom_whose_pattern_re2_cannot_compile():
    # Editing a wire pattern also changes its content-derived atom id, which the shape check
    # rejects first, so check a consistently compiled artifact directly. Rule loading
    # rejects this pattern; compile_rule alone does not validate regex.
    from quarry.dsl.parser import DSLParser
    from quarry.engine.compiler import compile_rule
    from quarry.policy_serialization import _check_bloom_atoms

    rule = RULE.replace(r"\b[0-9]{12}\b", "(?<=x)[0-9]+")
    artifact = compile_rule(DSLParser().parse(rule)).artifact
    with pytest.raises(ValueError, match="RE2"):
        _check_bloom_atoms(artifact)
    _check_bloom_atoms(compile_rule(DSLParser().parse(RULE)).artifact)


def test_load_rejects_a_called_rule_that_counts_bloom_hits(monkeypatch):
    # The compiler rejects this shape; a document built while that check was disabled
    # must not load either, since a called rule's evidence cites its selected messages.
    import quarry.engine.lower as lower_module

    source = (
        RULE
        + """rule "Caller"
imports:
    counted = "Numbers"
condition:
    counted(user_messages)
"""
    )
    monkeypatch.setattr(lower_module, "reject_nested_session_counts", lambda condition: None)
    encoded = compile_policy(source, entry_rule="Caller", runtime_config=_runtime()).to_bytes()
    monkeypatch.undo()
    with pytest.raises(ValueError, match="called rule"):
        load_compiled_policy(encoded, runtime_config=_runtime())


CALL = 'bloom_hits_at_least(messages, $candidate, "individual_numbers", 3)'
FOLDED = [f"true or {CALL}", f"{CALL} or true", f"false and {CALL}", f"{CALL} and false"]


@pytest.mark.parametrize("condition", FOLDED)
def test_a_folded_condition_round_trips_without_a_pin(condition):
    rule = RULE.replace(CALL, condition)
    policy = compile_policy(rule, runtime_config=_runtime(), evidence_key=KEY)
    encoded = policy.to_bytes()
    assert "bloom_filters" not in orjson.loads(encoded)
    expected = ["Numbers"] if condition.startswith(("true", CALL + " or")) else []
    # The executable artifact reads no filter, so reload needs none and ignores a changed one.
    for runtime in (None, QuarryConfig(config_version=2), _runtime(build_filter([A]))):
        loaded = load_compiled_policy(encoded, runtime_config=runtime)
        assert loaded.to_bytes() == encoded and loaded.policy_digest == policy.policy_digest
        assert loaded.scan(history(A, B, C)).rule_matches == expected
    # Admission still names the authored filter when compiling from source.
    with pytest.raises(ResourcePreparationError, match="individual_numbers"):
        compile_policy(rule, runtime_config=QuarryConfig(config_version=2))


@pytest.mark.parametrize("condition", [CALL, f"not {CALL}", f"{CALL} or len(messages) > 100"])
def test_a_reloaded_policy_exposes_no_candidate(condition):
    rule = RULE.replace(CALL, condition)
    encoded = compile_policy(rule, runtime_config=_runtime()).to_bytes()
    loaded = load_compiled_policy(encoded, runtime_config=_runtime())
    for conversation in (history(A, B, C), history(A, B, "000000000005")):
        for explain in (True, "support"):
            result = loaded.scan(conversation, explain=explain)
            exposed = repr(result) + repr([e.to_dict() for e in result.explanations or ()])
            assert not any(c in exposed for c in (A, B, C, "000000000005"))
    assert not any(c in repr(loaded.decision_tree()) for c in (A, B, C))


def test_the_filter_identity_is_part_of_the_policy_digest():
    first = compile_policy(RULE, runtime_config=_runtime(), evidence_key=KEY)
    second = compile_policy(RULE, runtime_config=_runtime(build_filter([A])), evidence_key=KEY)
    assert first.policy_digest != second.policy_digest
    unrelated = compile_policy(RULE, runtime_config=_runtime(other=OTHER), evidence_key=KEY)
    assert unrelated.policy_digest == first.policy_digest


def test_a_policy_without_a_filter_is_unchanged():
    encoded = compile_policy('rule "G"\ncondition:\n    user_said("hello")\n').to_bytes()
    assert "bloom_filters" not in orjson.loads(encoded)


def test_a_legacy_policy_keeps_its_bytes():
    # Recorded at 42f22b7, before the Bloom filter wire key existed.
    source = 'rule "Baseline Example"\ncondition:\n    user_said("example")\n'
    expected = BASELINE.read_bytes()
    for runtime in (None, _runtime(other=OTHER)):
        policy = compile_policy(source, runtime_config=runtime, evidence_key=b"q" * 32)
        assert policy.to_bytes() == expected
    assert load_compiled_policy(expected).to_bytes() == expected
