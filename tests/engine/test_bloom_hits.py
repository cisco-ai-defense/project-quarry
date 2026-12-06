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

"""Grounding ``bloom_hits_at_least`` over the scanned conversation history."""

import asyncio
import json

import pytest
import yaml

import quarry.engine.oracle as oracle_module
import quarry.engine.pacing as pacing_module
from quarry.config import QuarryConfig
from quarry.engine import temporal as T
from quarry.engine.events import ConversationEvent, EvaluationInput, StaticEnvironment
from quarry.engine.flow_requirements import _static_values
from quarry.engine.oracle import (
    BOOT,
    BloomFilterUnavailable,
    BloomLookupLimitExceeded,
    Oracle,
)
from quarry.policy import compile_policy
from quarry.safety.limits import SafetyLimits
from quarry.safety.regex_backend import RE2_REGEX
from quarry.scanner import DSLScanner
from quarry.sdk import QuarryGuard
from quarry.types.bloom import BloomFilter
from quarry.types.exceptions import IncompleteScanError
from quarry.types.failures import ScanFailureCategory
from tests.unit.bloom_reference import build_filter
from tests.unit.test_bloom_filter import FIXTURES

RULE = r"""rule "Numbers"
strings:
    $candidate = "\b[0-9]{12}\b" regex
condition:
    bloom_hits_at_least(messages, $candidate, "individual_numbers", 3)
"""
A, B, C, D = "000000000001", "000000000002", "000000000003", "000000000004"
NEG = "000000000005"  # absent from the golden filter (Task 1 pins this)
FILTER = build_filter([A, B, C, D])


def scanner(rule=RULE, limits=None, data=FILTER):
    config = QuarryConfig(
        quarry_rule_texts=(rule,),
        config_version=2,
        bloom_filters={"individual_numbers": BloomFilter.from_bytes(data)},
    )
    return DSLScanner(config, limits=limits)


def history(*turns):  # each turn is one user message
    return {"messages": [{"role": "user", "content": text} for text in turns]}


class CallerAlerts:
    """What the spec asks of the caller. Test-local: Quarry has no such component."""

    def __init__(self):
        self.sent, self.seen = [], set()

    def observe(self, session, result):
        for rule in result.rule_matches if result.is_complete else ():
            if (session, rule) not in self.seen:
                self.seen.add((session, rule))
                self.sent.append((session, rule))


@pytest.mark.parametrize(
    ("golden", "argument"),
    [
        ("numbers-fnv.blm", ""),
        ("numbers-fnv.blm", ', "default_fnv_1a"'),
        ("numbers-sha256.blm", ', "default_sha256"'),
    ],
)
def test_an_upstream_export_is_scanned_with_its_hash(golden, argument):
    rule = RULE.replace(", 3)", f", 4{argument})")
    config = QuarryConfig(
        quarry_rule_texts=(rule,),
        config_version=2,
        bloom_filters={
            "individual_numbers": BloomFilter.from_bytes((FIXTURES / golden).read_bytes())
        },
    )
    s = DSLScanner(config)
    assert s.scan_data(history(f"{A} {B}", f"{C} and {D}")).rule_matches == ["Numbers"]
    result = s.scan_data(history(f"{A} {B} {C}"))
    assert result.is_complete and result.rule_matches == []


def test_an_empty_history_is_a_complete_miss():
    # An empty "messages" list is an input validation error before any rule runs.
    for conversation in (history(""), history("no numbers"), history("", "")):
        result = scanner(RULE.replace(", 3)", ", 1)")).scan_data(conversation)
        assert result.is_complete and result.rule_matches == []


def test_three_distinct_positives_in_one_message_match():
    assert scanner().scan_data(history(f"{A} {B} {C}")).rule_matches == ["Numbers"]


def test_a_growing_history_fires_one_alert_on_the_fourth_evaluation():
    s, alerts, turns, matched = scanner(), CallerAlerts(), [], []
    for text in (A, B, A, C, D):
        turns.append(f"number {text}")
        result = s.scan_data(history(*turns))
        result.raise_for_status()
        matched.append(bool(result.rule_matches))
        alerts.observe("s1", result)
    alerts.observe("s1", s.scan_data(history(*turns)))  # re-evaluation
    assert matched == [False, False, False, True, True]
    assert alerts.sent == [("s1", "Numbers")]
    other = s.scan_data(history(f"number {C}"))
    alerts.observe("s2", other)
    assert other.rule_matches == [] and alerts.sent == [("s1", "Numbers")]


def test_only_the_newest_turn_does_not_carry_earlier_positives():
    s = scanner()
    assert [bool(s.scan_data(history(t)).rule_matches) for t in (A, B, C)] == [False] * 3


def test_two_positives_and_a_negative_do_not_match():
    result = scanner().scan_data(history(f"{A} {NEG}", B, A))
    assert result.is_complete and result.rule_matches == []


def test_repeats_within_and_across_messages_count_once():
    assert scanner().scan_data(history(f"{A} {A} {B}", f"{B} {A}")).rule_matches == []


def test_distinct_means_exactly_equal_text():
    rule = RULE.replace(r"\b[0-9]{12}\b", "[A-Za-z]+").replace(", 3)", ", 2)")
    s = scanner(rule, data=build_filter(["a", "A"]))
    for conversation, expected in ((history("a", "A"), ["Numbers"]), (history("A", "A"), [])):
        result = s.scan_data(conversation)
        assert result.is_complete and result.rule_matches == expected


def test_candidates_are_looked_up_exactly_as_matched():
    rule = RULE.replace(r"\b[0-9]{12}\b", "[0-9]+").replace(", 3)", ", 1)")
    s = scanner(rule)
    assert s.scan_data(history("id 1")).rule_matches == []  # "1" is not "000000000001"
    assert s.scan_data(history(f"id {A}")).rule_matches == ["Numbers"]


def test_the_full_match_is_looked_up_not_a_capture_group():
    rule = RULE.replace(r"\b[0-9]{12}\b", "id=([0-9]{12})").replace(", 3)", ", 1)")
    assert scanner(rule).scan_data(history(f"id={A}")).rule_matches == []  # "id=0000..." absent


def test_only_the_selected_surface_is_searched():
    conversation = {
        "messages": [
            {"role": "user", "content": A},
            {"role": "assistant", "content": f"{B} {C}"},
        ]
    }
    assert scanner().scan_data(conversation).rule_matches == ["Numbers"]
    narrowed = scanner(RULE.replace("(messages,", "(user_messages,"))
    assert narrowed.scan_data(conversation).rule_matches == []


def test_text_parts_and_tool_results_are_searched():
    conversation = {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": f"{A} "}, {"type": "text", "text": B}],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": C},
        ]
    }
    assert scanner().scan_data(conversation).rule_matches == ["Numbers"]
    tool_only = scanner(RULE.replace("(messages,", "(tool_responses,").replace(", 3)", ", 1)"))
    assert tool_only.scan_data(conversation).rule_matches == ["Numbers"]


def test_text_parts_are_read_as_the_one_text_content_tests_read():
    # Parts are joined without a separator, as `m.content` reads them, so two adjacent
    # twelve-digit parts are one 24-digit text with no twelve-digit word in it.
    parts = [{"type": "text", "text": A}, {"type": "text", "text": B}]
    joined = {"messages": [{"role": "user", "content": parts}]}
    rule = RULE.replace(", 3)", ", 1)")
    assert scanner(rule).scan_data(joined).rule_matches == []
    content = RULE.replace(
        'bloom_hits_at_least(messages, $candidate, "individual_numbers", 3)',
        f'any m in messages where m.content contains "{A}{B}"',
    )
    assert scanner(content).scan_data(joined).rule_matches == ["Numbers"]


async def test_async_and_sync_entries_agree():
    s, conversation = scanner(), history(A, B, C)
    assert (await s.scan_data_async(conversation)).rule_matches == ["Numbers"]
    assert (await s.scan_data_async(history(A, B))).rule_matches == []


def test_the_guard_scans_a_filter_file_named_in_yaml(tmp_path):
    (tmp_path / "numbers.blm").write_bytes(FILTER)
    (tmp_path / "r.rule").write_text(RULE)
    (tmp_path / "config.yaml").write_text(
        yaml.dump(
            {
                "config_version": 2,
                "rules": [str(tmp_path / "r.rule")],
                "bloom_filters": {"individual_numbers": {"file": "numbers.blm"}},
            }
        )
    )
    guard = QuarryGuard(tmp_path / "config.yaml")
    assert [m["rule"] for m in guard.scan(history(A, B, C))] == ["Numbers"]
    assert asyncio.run(guard.scan_async(history(A, B))) == []


@pytest.mark.parametrize("version", [1, 2])
def test_both_configuration_versions_evaluate_the_rule(version):
    config = QuarryConfig(
        quarry_rule_texts=(RULE,),
        config_version=version,
        bloom_filters={"individual_numbers": BloomFilter.from_bytes(FILTER)},
    )
    assert DSLScanner(config).scan_data(history(f"{A} {B} {C}")).rule_matches == ["Numbers"]


def test_a_root_flow_beside_the_condition_is_independent():
    rule = RULE.replace(
        "bloom_hits_at_least(",
        'user_said("start") before user_said("stop") and bloom_hits_at_least(',
    )
    s = scanner(rule)
    # Positives after the flow still count: the condition is not ordered against it.
    assert s.scan_data(history("start", "stop", f"{A} {B} {C}")).rule_matches == ["Numbers"]
    assert s.scan_data(history("stop", "start", f"{A} {B} {C}")).rule_matches == []


def test_evidence_names_no_candidate_position_or_excerpt():
    result = scanner().scan_data(history(f"x {A}", f"y {B}", f"z {C}"), enable_explain=True)
    (evidence,) = result.explanations
    payload = evidence.to_dict()
    assert payload["matched"] and payload["witness"] == []
    (atom,) = payload["atoms"]
    assert (atom["status"], atom["true_positions"], atom["false_positions"], atom["excerpts"]) == (
        "satisfied",
        [],
        [],
        [],
    )
    assert not any(c in json.dumps(payload) for c in (A, B, C))
    assert result.rule_traces is None or not any(c in repr(result.rule_traces) for c in (A, B, C))


# Seven distinct negatives: with a cap of four lookups, 000000000005..08 are looked up and
# 000000000009 is the exact candidate the cap refuses.
NEGATIVES = " ".join(f"{n:012d}" for n in range(5, 12))
REFUSED = "000000000009"


def test_the_lookup_limit_makes_the_scan_incomplete(monkeypatch):
    monkeypatch.setattr(oracle_module, "MAX_BLOOM_LOOKUPS", 4)
    result = scanner().scan_data(history(NEGATIVES, f"{A} {B} {C}"), enable_explain=True)
    assert result.completion_state == "incomplete" and result.rule_matches == []
    assert [(f.category, f.rule_name) for f in result.failures] == [
        (ScanFailureCategory.EVALUATION_LIMIT, "Numbers")
    ]
    exposed = json.dumps(result.evaluation_errors) + repr(result.failures) + repr(result)
    exposed += repr(result.explanations)
    assert not any(c in exposed for c in (REFUSED, "000000000005", A))
    with pytest.raises(IncompleteScanError) as caught:
        result.raise_for_status()
    assert REFUSED not in str(caught.value)


def test_a_threshold_reached_before_the_limit_is_a_complete_match(monkeypatch):
    monkeypatch.setattr(oracle_module, "MAX_BLOOM_LOOKUPS", 4)
    result = scanner().scan_data(history(f"{A} {B} {C}", NEGATIVES))
    assert result.is_complete and result.rule_matches == ["Numbers"]


def test_a_repeated_positive_spends_no_lookup(monkeypatch):
    monkeypatch.setattr(oracle_module, "MAX_BLOOM_LOOKUPS", 3)
    result = scanner().scan_data(history(" ".join([A] * 50), B, C))
    assert result.is_complete and result.rule_matches == ["Numbers"]


def test_a_repeated_miss_spends_another_lookup(monkeypatch):
    # Only positives are remembered: a repeated negative is looked up again and counts
    # against the cap, so a cap of three is reached before the second positive.
    monkeypatch.setattr(oracle_module, "MAX_BLOOM_LOOKUPS", 3)
    rule = RULE.replace(", 3)", ", 2)")
    result = scanner(rule).scan_data(history(f"{NEG} {NEG} {A} {B}"))
    assert result.completion_state == "incomplete" and result.rule_matches == []
    assert [f.category for f in result.failures] == [ScanFailureCategory.EVALUATION_LIMIT]
    monkeypatch.setattr(oracle_module, "MAX_BLOOM_LOOKUPS", 4)
    assert scanner(rule).scan_data(history(f"{NEG} {NEG} {A} {B}")).rule_matches == ["Numbers"]


def test_a_negated_condition_is_incomplete_at_the_lookup_limit(monkeypatch):
    monkeypatch.setattr(oracle_module, "MAX_BLOOM_LOOKUPS", 1)
    rule = RULE.replace("bloom_hits_at_least(", "not bloom_hits_at_least(")
    result = scanner(rule).scan_data(history("000000000005 000000000006"))
    assert result.completion_state == "incomplete" and result.rule_matches == []


@pytest.mark.parametrize("entry", ["live-sync", "reloaded-async"])
def test_the_last_permitted_lookup_still_decides(monkeypatch, entry):
    # Spending the last lookup is not reaching the limit: only a candidate it refuses is.
    # Letters miss the numeric filter; the refused one is a marker no digest can contain.
    monkeypatch.setattr(oracle_module, "MAX_BLOOM_LOOKUPS", 1)
    rule = RULE.replace(r"\b[0-9]{12}\b", "[A-Z]+").replace(CALL, f"not {CALL}")

    def scan(conversation):
        if entry == "live-sync":
            return scanner(rule).scan_data(conversation, enable_explain=True)
        policy = _reloaded(rule)[1]
        return asyncio.run(policy.scan_async(conversation, explain=True))

    result = scan(history("MISS"))
    assert result.is_complete and result.rule_matches == ["Numbers"]
    result = scan(history("MISS", "SYNTHETICREFUSED"))
    assert result.completion_state == "incomplete" and result.rule_matches == []
    assert "SYNT" not in _exposed(result)  # not even a prefix of the refused candidate


def test_an_expired_rule_deadline_is_a_timeout_not_a_clean_scan():
    limits = SafetyLimits(rule_timeout=1e-9, inference_timeout=None)
    result = scanner(limits=limits).scan_data(history(A, B, C))
    assert result.completion_state == "incomplete" and result.timed_out_rules == ["Numbers"]


# Engine-level grounding, with test doubles for the filter, the deadline and the events.


def _spec(rule=RULE):
    (spec,) = scanner(rule).compiled_rules["Numbers"].atom_specs.values()
    return spec


def _events(*texts):
    return tuple(
        ConversationEvent(
            position=index,
            kind="message",
            surface_tags=frozenset({"messages", "user_messages"}),
            ordinals={"messages": index, "user_messages": index},
            source={"role": "user", "content": text},
            message_index=index,
            source_path=f"messages[{index}]",
        )
        for index, text in enumerate(texts)
    )


class CountingFilter:
    """A filter double that answers from ``members`` and records every lookup."""

    def __init__(self, members):
        self.members, self.lookups, self.hash_names = set(members), [], set()

    def contains(self, candidate, hash_name):
        self.lookups.append(candidate)
        self.hash_names.add(hash_name)
        return candidate in self.members


def _oracle(texts, bloom, **kwargs):
    env = StaticEnvironment(
        tools={}, system_prompt=None, bloom_filters={"individual_numbers": bloom}
    )
    return Oracle(static_env=env, regex_backend=RE2_REGEX, events=_events(*texts), **kwargs)


def test_a_filter_missing_at_scan_time_is_an_error_not_a_miss():
    env = StaticEnvironment(tools={}, system_prompt=None)
    with pytest.raises(BloomFilterUnavailable, match="individual_numbers"):
        Oracle(static_env=env).ground(_spec(), BOOT)
    with pytest.raises(BloomFilterUnavailable, match="individual_numbers"):
        Oracle().ground(_spec(), BOOT)


def test_sync_and_async_grounding_share_one_answer_and_cache():
    bloom = CountingFilter({A, B, C})
    oracle = _oracle([f"{A} {NEG}", f"{B} {A} {C} {D}"], bloom)
    assert asyncio.run(oracle.ground_async(_spec(), BOOT)).value is True
    assert bloom.lookups == [A, NEG, B, C]  # stops at the third distinct positive
    assert oracle.ground(_spec(), BOOT).value is True and len(bloom.lookups) == 4
    sync = _oracle([f"{A} {NEG}", f"{B} {A} {C} {D}"], CountingFilter({A, B, C}))
    assert sync.ground(_spec(), BOOT).value is True


def test_the_lookup_limit_refuses_the_next_distinct_candidate(monkeypatch):
    monkeypatch.setattr(oracle_module, "MAX_BLOOM_LOOKUPS", 4)
    bloom = CountingFilter({A, B, C})
    with pytest.raises(BloomLookupLimitExceeded) as caught:
        _oracle([NEGATIVES, f"{A} {B} {C}"], bloom).ground(_spec(), BOOT)
    assert bloom.lookups == [f"{n:012d}" for n in range(5, 9)]
    assert REFUSED not in str(caught.value) and "000000000005" not in str(caught.value)


@pytest.mark.parametrize("argument", ["", ', "default_sha256"'])
def test_the_lookup_names_the_rule_hash(argument):
    bloom = CountingFilter({A})
    rule = RULE.replace(", 3)", f", 1{argument})")
    assert _oracle([A], bloom).ground(_spec(rule), BOOT).value is True
    assert bloom.hash_names == {"default_sha256" if argument else "default_fnv_1a"}


LONG_RULE = RULE.replace(r"\b[0-9]{12}\b", "[0-9]+").replace(", 3)", ", 1)")


def test_a_candidate_at_the_length_limit_is_looked_up():
    at_limit = "7" * 1024
    bloom = CountingFilter({at_limit})
    assert _oracle([at_limit], bloom).ground(_spec(LONG_RULE), BOOT).value is True
    assert bloom.lookups == [at_limit]


def test_a_longer_candidate_is_a_limit_not_a_negative():
    too_long = "7" * 1025
    bloom = CountingFilter({too_long})
    with pytest.raises(BloomLookupLimitExceeded) as caught:
        _oracle([f"{NEG} {too_long} {A}"], bloom).ground(_spec(LONG_RULE), BOOT)
    assert bloom.lookups == [NEG]  # refused before the lookup, and before the next match
    assert too_long not in str(caught.value) and "1024" in str(caught.value)


def test_a_longer_candidate_makes_the_scan_incomplete():
    too_long = "7" * 1025
    result = scanner(LONG_RULE).scan_data(history(f"x {too_long}", A), enable_explain=True)
    assert result.completion_state == "incomplete" and result.rule_matches == []
    assert [(f.category, f.rule_name) for f in result.failures] == [
        (ScanFailureCategory.EVALUATION_LIMIT, "Numbers")
    ]
    exposed = json.dumps(result.evaluation_errors) + repr(result.failures) + repr(result)
    exposed += repr(result.explanations)
    assert "7" * 64 not in exposed


class _Ticker:
    """A task that counts how often the event loop runs it while grounding proceeds."""

    def __init__(self):
        self.ticks, self.done = 0, False

    async def run(self):
        while not self.done:
            self.ticks += 1
            await asyncio.sleep(0)


def _fairness(monkeypatch, texts, bloom, rule=RULE):
    monkeypatch.setattr(pacing_module, "INTERVAL", 0.0)  # every pause point is due

    async def main():
        ticker = _Ticker()
        task = asyncio.ensure_future(ticker.run())
        await asyncio.sleep(0)
        start = ticker.ticks
        value = (await _oracle(texts, bloom).ground_async(_spec(rule), BOOT)).value
        ticker.done = True
        await task
        return value, ticker.ticks - start

    return asyncio.run(main())


def test_async_grounding_yields_between_messages_without_matches(monkeypatch):
    value, ticks = _fairness(monkeypatch, ["no numbers here"] * 40, CountingFilter(()))
    assert value is False and ticks >= 40


def test_async_grounding_yields_on_repeated_matches(monkeypatch):
    bloom = CountingFilter({A})
    value, ticks = _fairness(monkeypatch, [" ".join([A] * 60)], bloom)
    assert value is False and bloom.lookups == [A] and ticks >= 60


def test_async_grounding_yields_on_empty_matches(monkeypatch):
    rule = RULE.replace(r"\b[0-9]{12}\b", "[0-9]*").replace(", 3)", ", 1)")
    bloom = CountingFilter(())
    value, ticks = _fairness(monkeypatch, ["x" * 50], bloom, rule)
    assert value is False and bloom.lookups == [] and ticks >= 50


class _ExpiresAfter:
    """A deadline double: ``time_left`` reaches zero once ``bloom`` made ``lookups`` lookups."""

    def __init__(self, bloom, lookups):
        self.bloom, self.lookups = bloom, lookups

    def __call__(self):
        return 0.0 if len(self.bloom.lookups) >= self.lookups else 1.0


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_threshold_reached_after_the_deadline_is_a_timeout(mode):
    bloom = CountingFilter({A, B, C})
    oracle = _oracle([f"{A} {B} {C}"], bloom, time_left=_ExpiresAfter(bloom, 3))
    with pytest.raises(TimeoutError):
        if mode == "sync":
            oracle.ground(_spec(), BOOT)
        else:
            asyncio.run(oracle.ground_async(_spec(), BOOT))


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_no_match_after_the_deadline_is_a_timeout(mode):
    bloom = CountingFilter(())
    oracle = _oracle([A, B, "none"], bloom, time_left=_ExpiresAfter(bloom, 2))
    with pytest.raises(TimeoutError):
        if mode == "sync":
            oracle.ground(_spec(), BOOT)
        else:
            asyncio.run(oracle.ground_async(_spec(), BOOT))


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_an_expired_deadline_stops_lookups_at_the_next_pause(mode, monkeypatch):
    monkeypatch.setattr(pacing_module, "INTERVAL", 0.0)
    bloom = CountingFilter(())
    oracle = _oracle([A, f"{B} {C}", D], bloom, time_left=_ExpiresAfter(bloom, 2))
    with pytest.raises(TimeoutError):
        if mode == "sync":
            oracle.ground(_spec(), BOOT)
        else:
            asyncio.run(oracle.ground_async(_spec(), BOOT))
    assert bloom.lookups == [A, B]  # C, in the same message, is never looked up


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_deadline_with_time_left_does_not_change_the_answer(mode):
    bloom = CountingFilter({A, B, C})
    oracle = _oracle([f"{A} {B} {C}"], bloom, time_left=lambda: 5.0)
    if mode == "sync":
        assert oracle.ground(_spec(), BOOT).value is True
    else:
        assert asyncio.run(oracle.ground_async(_spec(), BOOT)).value is True


def test_the_flow_preflight_leaves_the_count_unknown():
    bloom = CountingFilter({A, B, C})
    env = StaticEnvironment(
        tools={}, system_prompt=None, bloom_filters={"individual_numbers": bloom}
    )
    artifact = scanner().compiled_rules["Numbers"]
    (atom_id,) = artifact.atom_specs
    evaluation_input = EvaluationInput(static=env, events=_events(f"{A} {B} {C}"))
    _, static_value = _static_values(artifact, evaluation_input, RE2_REGEX, lambda: None)
    assert static_value(T.Atom(atom_id)) is None and bloom.lookups == []


def test_the_executor_gives_the_oracle_the_events_and_the_rule_deadline(monkeypatch):
    import quarry.engine.executor as executor_module
    from quarry.safety.timer import remaining_evaluation_time

    seen = []

    class Recording(Oracle):
        def __init__(self, *args, **kwargs):
            seen.append((len(kwargs.get("events", ())), kwargs.get("time_left")))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(executor_module, "Oracle", Recording)
    assert scanner().scan_data(history(A, B, C)).rule_matches == ["Numbers"]
    ((events, time_left),) = seen
    assert events == 3 and time_left is remaining_evaluation_time


CALL = 'bloom_hits_at_least(messages, $candidate, "individual_numbers", 3)'
SUPPORTED = [
    CALL,
    f"not {CALL}",
    f"{CALL} and len(messages) > 0",
    f"{CALL} or len(messages) > 100",
    f"not ({CALL} or len(messages) > 100)",
    f"len(messages) > 100 or not not {CALL}",
]


def _exposed(result) -> str:
    """Everything a scan result can show: explanations, decision paths, traces, errors."""
    return "\n".join(
        [
            json.dumps([evidence.to_dict() for evidence in result.explanations or ()]),
            repr(result.decision_paths),
            repr(result.rule_traces),
            json.dumps(result.evaluation_errors, default=str),
            repr(result),
        ]
    )


@pytest.mark.parametrize("condition", SUPPORTED)
@pytest.mark.parametrize("matching", [True, False])
def test_supported_compositions_expose_no_candidate(condition, matching):
    rule = RULE.replace(CALL, condition)
    conversation = history(f"x {A}", f"y {B}", f"z {C}" if matching else f"z {NEG}")
    runtime = QuarryConfig(
        config_version=2,
        bloom_filters={"individual_numbers": BloomFilter.from_bytes(FILTER)},
    )
    policy = compile_policy(rule, runtime_config=runtime)
    for explain in (True, "support"):
        results = [scanner(rule).scan_data(conversation, enable_explain=explain)]
        results += asyncio.run(
            policy.scan_many_async(
                [conversation],
                explain=explain,
                record_traces=True,
                decision_paths=True,
                explore_rate=1.0,
            )
        )
        for result in results:
            assert result.is_complete
            exposed = _exposed(result)
            assert not any(c in exposed for c in (A, B, C, NEG)), condition
            assert '"start"' not in exposed and "message_index" not in exposed


def test_non_bloom_rules_keep_their_excerpts():
    rule = RULE.replace(CALL, 'all m in user_messages where m.content contains "0000"')
    result = scanner(rule).scan_data(history(A, B), enable_explain=True)
    assert result.rule_matches == ["Numbers"] and A in _exposed(result)


# Structural siblings: they read no content, so in a rule with a Bloom count the support and
# atom evidence they produce must not quote the candidate-bearing messages.
STRUCTURAL = [
    f'{CALL} and (all m in messages where m.role == "user")',
    f'{CALL} and (any m in messages where m.role == "user")',
    f'{CALL} and (any m in messages[-1:] where m.role == "user")',
]


def _reloaded(rule):
    runtime = QuarryConfig(
        config_version=2,
        bloom_filters={"individual_numbers": BloomFilter.from_bytes(FILTER)},
    )
    from quarry.policy_serialization import load_compiled_policy

    compiled = compile_policy(rule, runtime_config=runtime)
    return compiled, load_compiled_policy(compiled.to_bytes(), runtime_config=runtime)


@pytest.mark.parametrize("condition", STRUCTURAL)
@pytest.mark.parametrize("explain", [True, "support"])
def test_a_structural_sibling_cites_support_without_quoting_it(condition, explain):
    rule = RULE.replace(CALL, condition)
    conversation = history(A, B, C)  # each message is only a candidate
    compiled, reloaded = _reloaded(rule)
    results = [scanner(rule).scan_data(conversation, enable_explain=explain)]
    for policy in (compiled, reloaded):
        results += asyncio.run(
            policy.scan_many_async(
                [conversation], explain=explain, record_traces=True, decision_paths=True
            )
        )
    for result in results:
        assert result.rule_matches == ["Numbers"]
        assert not any(c in _exposed(result) for c in (A, B, C)), condition
        (evidence,) = result.explanations
        steps = evidence.to_dict()["witness"]
        assert steps, "support positions are still cited"
        for step in steps:
            assert step["role"] == "user" and "messages[" in step["path"]
            assert step.get("excerpt") is None


def test_an_explicit_content_test_beside_the_count_keeps_its_excerpt():
    rule = RULE.replace(CALL, f'{CALL} and user_said("000000000003")')
    result = scanner(rule).scan_data(history(A, B, C), enable_explain=True)
    (evidence,) = result.explanations
    payload = evidence.to_dict()
    excerpts = [e["excerpt"] for atom in payload["atoms"] for e in atom["excerpts"]]
    assert C in excerpts  # the content test's own field excerpt is unchanged
    assert all(step.get("excerpt") is None for step in payload["witness"])


@pytest.mark.parametrize("explain", [True, "support"])
def test_non_bloom_witnesses_keep_their_excerpts(explain):
    rule = RULE.replace(CALL, 'all m in messages where m.role == "user"')
    result = scanner(rule).scan_data(history(A, B), enable_explain=explain)
    (evidence,) = result.explanations
    assert [step["excerpt"] for step in evidence.to_dict()["witness"]] == [A, B]
