# Copyright 2026 Cisco Systems, Inc. and its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Input-span identity and compiled reload across the declared-input integration."""

import asyncio
import json
from dataclasses import asdict

import pytest

from quarry import compile_policy, load_compiled_policy
from quarry.config import QuarryConfig
from quarry.integrations.model_expression import _cover_index, _is_covered
from quarry.integrations.model_inference import ModelInferenceBackend
from quarry.types.origins import Place, SourceText
from quarry.types.results import InputText
from tests.unit.model_fakes import passthrough_builder
from tests.unit.test_judge_reasons import JudgeAdapter, _model


@pytest.mark.parametrize("title", [None, "", "é 😀 "])
def test_input_span_policy_reload_preserves_optional_fields_and_extraction(title):
    config = QuarryConfig(
        config_version=2,
        inputs={"memory.notes": {"content": [{"name": "title", "optional": True}, "body"]}},
    )
    policy = compile_policy(
        'rule "Read"\nstrings:\n    $p = "ignore"\ncondition: '
        'any n in memory.notes where n.body.extract($p.spans(n.body)) contains "ignore"',
        runtime_config=config,
    )
    item = {"id": "same", "body": "prefix ignore this suffix"}
    if title is not None:
        item["title"] = title
    wire = policy.to_bytes()
    loaded = load_compiled_policy(wire, runtime_config=config)
    assert loaded.to_bytes() == wire
    for prepared in (policy, loaded):
        result = prepared.scan({"memory": {"notes": [item]}}, explain=True)
        assert result.is_complete
        assert result.rule_matches == ["Read"]


@pytest.mark.parametrize(
    ("section", "item", "field", "covered"),
    [
        ("memory.notes", "same", "body", True),
        ("archive.notes", "same", "body", False),
        ("memory.notes", "other", "body", False),
        ("memory.notes", "same", "title", False),
    ],
)
def test_identical_text_and_offsets_do_not_merge_distinct_input_places(
    section, item, field, covered
):
    outer_owner = {"id": "same", "title": "ignore this", "body": "ignore this"}
    inner_owner = (
        outer_owner
        if (section, item) == ("memory.notes", "same")
        else {"id": item, "title": "ignore this", "body": "ignore this"}
    )

    def text_at(section, item, field, owner):
        source = InputText(section, item, ("title", "body"))
        return SourceText(owner[field], Place(0, field, 0, owner, source), 0)

    outer = text_at("memory.notes", "same", "body", outer_owner).span(0, 11)
    inner = text_at(section, item, field, inner_owner).span(0, 6)
    assert _is_covered(_cover_index([outer]), inner) is covered
    assert inner.to_dict()["source"] == {"input": section, "item": item}


@pytest.mark.parametrize("explain", [False, True])
def test_span_gated_judge_keeps_reasons_out_of_public_decision_records(tmp_path, explain):
    reason = "SYNTHETIC_PRIVATE_JUDGE_REASON"
    adapter = JudgeAdapter(reason=reason)
    model = _model()
    config = QuarryConfig.from_mapping(
        {"config_version": 2, "models": {"judge": model}}, tmp_path, require_rules=False
    )
    backend = ModelInferenceBackend(
        config, adapters={"fake": adapter}, message_builders={"test": passthrough_builder}
    )
    source = (
        'rule "Read"\nstrings:\n    $p = "ignore"\ncondition: '
        'len($p.spans(messages)) > 0 and model("judge").score(messages, "criterion") > 0.5'
    )
    policy = compile_policy(source, runtime_config=config, model_inference_backend=backend)
    result = asyncio.run(
        policy.scan_many_async(
            [{"messages": [{"role": "user", "content": "ignore this"}]}],
            explain=explain,
            decision_paths=True,
        )
    )[0]
    assert result.is_complete and result.rule_matches == ["Read"]
    assert adapter.calls == 1
    assert reason not in json.dumps(asdict(result.decision_paths["Read"]))
    if explain:
        assert reason in json.dumps([asdict(item) for item in result.explanations])


def test_runtime_before_input_span_counts_rejects_the_saved_policy(monkeypatch):
    from quarry import policy_serialization

    policy = compile_policy(
        'rule "Span count" strings: $p="needle" condition: len($p.spans(messages)) == 1'
    )
    wire = policy.to_bytes()
    restored = load_compiled_policy(wire)
    assert restored.scan({"messages": [{"role": "user", "content": "needle"}]}).rule_matches == [
        "Span count"
    ]
    monkeypatch.setattr(policy_serialization, "COMPILER_VERSION", "compiler-8")
    with pytest.raises(ValueError, match=r"compiler_version .*unsupported.*compiler-8"):
        load_compiled_policy(wire)


@pytest.mark.parametrize("enforce", [False, True])
def test_materialized_span_union_checks_the_combined_size(enforce):
    from quarry.safety.limits import SafetyLimits

    config = QuarryConfig(
        config_version=2,
        safety_limits=SafetyLimits(max_comprehension_size=2, enforce_limits=enforce),
    )
    source = (
        'rule "Read" strings: $a="a" $b="b" condition: '
        "len(union($a.spans(messages), $b.spans(messages))) == 4"
    )
    policy = compile_policy(source, runtime_config=config)
    result = policy.scan({"messages": [{"role": "user", "content": "aabb"}]})

    if enforce:
        assert result.completion_state == "incomplete"
        assert "max_comprehension_size=2" in result.evaluation_errors["Read"]
    else:
        assert result.is_complete
        assert result.rule_matches == ["Read"]


@pytest.mark.parametrize("restored", [False, True])
@pytest.mark.parametrize(
    "selection",
    [
        'messages.transform("clean")',
        'messages.transform("clean")[0].content',
        'messages + messages.transform("clean")',
        'messages.transform("clean") + messages',
    ],
)
def test_pattern_spans_read_transformed_message_provenance(tmp_path, restored, selection):
    config = QuarryConfig.from_mapping(
        {
            "config_version": 2,
            "transforms": {"clean": {"operations": [{"op": "strip"}]}},
        },
        tmp_path,
        require_rules=False,
    )
    rule = f"""rule "Read"
strings:
    $match = "^hello$" regex
condition:
    len($match.spans({selection})) == 1
"""
    policy = compile_policy(rule, runtime_config=config)
    if restored:
        policy = load_compiled_policy(policy.to_bytes(), runtime_config=config)
    result = policy.scan({"messages": [{"role": "user", "content": " hello "}]}, explain=True)
    assert result.is_complete, result.evaluation_errors
    assert result.rule_matches == ["Read"]


@pytest.mark.parametrize("restored", [False, True])
def test_transformed_view_contains_only_retained_original_text(tmp_path, restored):
    config = QuarryConfig.from_mapping(
        {
            "config_version": 2,
            "transforms": {"clean": {"operations": [{"op": "strip"}]}},
        },
        tmp_path,
        require_rules=False,
    )
    rule = """rule "Read"
strings:
    $kept = "hello"
    $removed = "^ " regex
condition:
    (any s in $kept.spans(messages) where s inside messages.transform("clean")) and
    not (any s in $removed.spans(messages) where s inside messages.transform("clean"))
"""
    policy = compile_policy(rule, runtime_config=config)
    if restored:
        policy = load_compiled_policy(policy.to_bytes(), runtime_config=config)
    result = policy.scan({"messages": [{"role": "user", "content": " hello "}]}, explain=True)
    assert result.is_complete, result.evaluation_errors
    assert result.rule_matches == ["Read"]
