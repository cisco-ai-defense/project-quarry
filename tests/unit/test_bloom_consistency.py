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

"""Bloom filters in decision-report provenance and off-path explanation reasons."""

import asyncio
import hashlib

import pytest

import quarry.engine.oracle as oracle_module
from quarry.config import QuarryConfig
from quarry.decision_report import path_report, report_tree, scanner_digests
from quarry.policy import compile_policy
from quarry.policy_serialization import load_compiled_policy
from quarry.types.bloom import BloomFilter
from tests.unit.bloom_reference import build_filter
from tests.unit.test_bloom_filter import FIXTURES, GOLDENS, MANIFEST

A, B, C = "000000000001", "000000000002", "000000000003"
TWO = r"""rule "Numbers"
strings:
    $candidate = "\b[0-9]{12}\b" regex
condition:
    bloom_hits_at_least(messages, $candidate, "first", 1) or
    bloom_hits_at_least(messages, $candidate, "second", 1)
"""


def history(*turns):
    return {"messages": [{"role": "user", "content": text} for text in turns]}


def _runtime(first=(A,), second=(B,), unused=("x",)):
    return QuarryConfig(
        config_version=2,
        bloom_filters={
            "first": BloomFilter.from_bytes(build_filter(list(first))),
            "second": BloomFilter.from_bytes(build_filter(list(second))),
            "unused": BloomFilter.from_bytes(build_filter(list(unused))),
        },
    )


def _report(rule, runtime, conversation):
    """A scan's decision path as the plugin service reports it."""
    key = b"k" * 32
    policy = compile_policy(rule, runtime_config=runtime, evidence_key=key)
    (result,) = asyncio.run(policy.scan_many_async([conversation], decision_paths=True))
    scanner = policy._scanner
    (name,) = scanner.compiled_rules
    tree = report_tree(scanner.compiled_rules[name], scanner_digests(scanner, key))
    path = path_report(
        tree,
        (result.decision_paths or {}).get(name),
        matched=name in result.rule_matches,
        conversation=conversation,
        parameter_digest=result.parameter_digest,
        explain=False,
        explore_rate=0.0,
    )
    return result.rule_matches, path, policy.decision_tree()


def test_the_config_digest_covers_each_filter_a_rule_reads():
    conversation = history(C)
    base_matches, base, base_tree = _report(TWO, _runtime(), conversation)
    assert base_matches == []
    for changed in (_runtime(first=(C,)), _runtime(second=(C,))):
        matches, path, tree = _report(TWO, changed, conversation)
        assert matches == ["Numbers"]  # the same names now answer differently
        assert path["config_sha256"] != base["config_sha256"]
        assert tree == base_tree and path["tree_sha256"] == base["tree_sha256"]
    _, path, tree = _report(TWO, _runtime(unused=("y",)), conversation)
    assert path["config_sha256"] == base["config_sha256"] and tree == base_tree


def test_a_rule_without_a_filter_keeps_its_config_digest():
    rule = 'rule "G"\ncondition:\n    len(messages) > 0\n'
    _, plain, plain_tree = _report(rule, QuarryConfig(config_version=2), history(A))
    _, with_filters, tree = _report(rule, _runtime(), history(A))
    assert with_filters["config_sha256"] == plain["config_sha256"] and tree == plain_tree


def test_an_off_path_lookup_limit_is_an_exhausted_budget(monkeypatch):
    # The verdict needs only the first check; exploration then grounds the second, which
    # reaches the lookup limit: a local budget, not a model failure.
    rule = TWO.replace(
        'bloom_hits_at_least(messages, $candidate, "first", 1) or',
        "len(messages) > 0 and",
    )
    monkeypatch.setattr(oracle_module, "MAX_BLOOM_LOOKUPS", 1)
    policy = compile_policy(rule, runtime_config=_runtime(), evidence_key=b"k" * 32)
    conversation = history(f"{C} {A}")
    (result,) = asyncio.run(
        policy.scan_many_async([conversation], explain=True, decision_paths=True, explore_rate=1.0)
    )
    assert result.completion_state == "incomplete"  # the verdict needed the count
    rule = TWO.replace(
        'bloom_hits_at_least(messages, $candidate, "first", 1) or',
        "len(messages) > 100 and",
    )
    policy = compile_policy(rule, runtime_config=_runtime(), evidence_key=b"k" * 32)
    (result,) = asyncio.run(
        policy.scan_many_async([conversation], explain=True, decision_paths=True, explore_rate=1.0)
    )
    assert result.is_complete and result.rule_matches == []
    (evidence,) = result.explanations
    (atom,) = [a for a in evidence.to_dict()["atoms"] if "Bloom" in a["atom"]]
    assert (atom["status"], atom["reason"]) == ("unknown", "budget_exhausted")


@pytest.mark.parametrize("limit", [5])
def test_an_off_path_count_within_the_limit_is_explored(monkeypatch, limit):
    monkeypatch.setattr(oracle_module, "MAX_BLOOM_LOOKUPS", limit)
    rule = TWO.replace(
        'bloom_hits_at_least(messages, $candidate, "first", 1) or',
        "len(messages) > 100 and",
    )
    policy = compile_policy(rule, runtime_config=_runtime(), evidence_key=b"k" * 32)
    (result,) = asyncio.run(
        policy.scan_many_async([history(f"{C} {B}")], explain=True, explore_rate=1.0)
    )
    (evidence,) = result.explanations
    (atom,) = [a for a in evidence.to_dict()["atoms"] if "Bloom" in a["atom"]]
    assert atom["status"] == "satisfied" and atom["explored"]


def test_the_manifest_records_each_golden_file_and_its_producer():
    assert MANIFEST["producer"]["package"] == "pyprobables"
    assert MANIFEST["producer"]["version"] == "0.7.1"
    assert MANIFEST["producer"]["byteorder"] == "little"
    files = sorted(path.name for path in FIXTURES.glob("*.blm"))
    assert files == sorted(GOLDENS)
    for name, entry in GOLDENS.items():
        data = (FIXTURES / name).read_bytes()
        assert (hashlib.sha256(data).hexdigest(), len(data)) == (entry["sha256"], entry["size"])


@pytest.mark.parametrize("name", sorted(GOLDENS))
def test_the_reference_builder_reproduces_each_upstream_golden(name):
    entry = GOLDENS[name]
    rebuilt = build_filter(
        entry["members"],
        est_elements=entry["est_elements"],
        false_positive_rate=entry["false_positive_rate"],
        hash_name=entry["hash_name"],
    )
    assert rebuilt == (FIXTURES / name).read_bytes()


def test_the_config_digest_covers_the_hash_each_rule_reads():
    sha = TWO.replace('"second", 1)', '"second", 1, "default_sha256")')
    conversation = history(C)
    _, fnv_path, _ = _report(TWO, _runtime(), conversation)
    _, sha_path, _ = _report(sha, _runtime(), conversation)
    assert sha_path["config_sha256"] != fnv_path["config_sha256"]
    explicit = TWO.replace('"second", 1)', '"second", 1, "default_fnv_1a")')
    _, explicit_path, _ = _report(explicit, _runtime(), conversation)  # labels differ
    assert explicit_path["config_sha256"] == fnv_path["config_sha256"]


def test_one_file_read_with_both_hashes_answers_and_reports_each():
    fnv = 'bloom_hits_at_least(messages, $candidate, "first", 1)'
    sha = 'bloom_hits_at_least(messages, $candidate, "first", 1, "default_sha256")'
    head = TWO.split("condition:")[0] + "condition:\n    "
    runtime = _runtime()
    assert runtime.bloom_filters["first"].contains(A, "default_fnv_1a")
    assert not runtime.bloom_filters["first"].contains(A, "default_sha256")
    rule = head + f"{fnv} and not {sha}\n"
    conversation = history(A)
    compiled = compile_policy(rule, runtime_config=runtime, evidence_key=b"k" * 32)
    loaded = load_compiled_policy(compiled.to_bytes(), runtime_config=runtime)
    for policy in (compiled, loaded):
        for result in (policy.scan(conversation), asyncio.run(policy.scan_async(conversation))):
            assert result.is_complete and result.rule_matches == ["Numbers"]
    # The served configuration records the file once per hash it is read with.
    _, both, _ = _report(rule, runtime, conversation)
    for single in (fnv, sha):
        _, path, _ = _report(head + single + "\n", runtime, conversation)
        assert both["config_sha256"] != path["config_sha256"]
