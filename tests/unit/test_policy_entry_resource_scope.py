# Copyright 2026 Cisco Systems, Inc. and its affiliates
# SPDX-License-Identifier: Apache-2.0

import pytest

from quarry import compile_policy, load_compiled_policy
from quarry.config import QuarryConfig
from quarry.scanner import DSLScanner
from quarry.types.exceptions import RuleValidationError


def test_entry_prepares_the_linked_rules_without_loading_an_unused_model():
    source = """
rule "Leaf" condition: user_said("amber")
rule "Entry" imports: leaf="Leaf" condition: leaf(user_messages)
rule "Unused" condition: model("unconfigured").score(messages, "unused") > 0.5
"""
    data = {"messages": [{"role": "user", "content": "amber"}]}
    policy = compile_policy(source, entry_rule="Entry")
    wire = policy.to_bytes()
    restored = load_compiled_policy(wire)
    for candidate in (policy, restored):
        result = candidate.scan(data)
        assert result.is_complete
        assert result.rule_matches == ["Entry"]
    assert restored.to_bytes() == wire


def test_selected_entry_ignores_an_unregistered_check_from_an_unused_rule():
    source = """
rule "Entry" condition: user_said("amber")
rule "Unused" strings: $unused = "red" check("other")
  condition: any m in messages where $unused in m.content
"""
    result = load_compiled_policy(compile_policy(source, entry_rule="Entry").to_bytes()).scan(
        {"messages": [{"role": "user", "content": "amber"}]}
    )
    assert result.is_complete
    assert result.rule_matches == ["Entry"]

    config = QuarryConfig(quarry_rule_texts=(source,), config_version=2)
    with pytest.raises(
        RuleValidationError, match=r"Rule 'Unused'.*unavailable pattern checks: other"
    ):
        DSLScanner(config)


def test_selected_entry_requires_a_named_check_used_by_a_called_helper():
    source = """
rule "Leaf" strings: $sample = "amber" check("registered")
  condition: any m in messages where $sample in m.content
rule "Entry" imports: leaf="Leaf" condition: leaf(user_messages)
"""
    with pytest.raises(RuleValidationError, match="unavailable pattern checks: registered"):
        compile_policy(source, entry_rule="Entry")

    registry = {"registered": lambda text: text == "amber"}
    policy = compile_policy(source, entry_rule="Entry", pattern_checks=registry)
    wire = policy.to_bytes()
    with pytest.raises(RuleValidationError, match="unavailable pattern checks: registered"):
        load_compiled_policy(wire)
    restored = load_compiled_policy(wire, pattern_checks=registry)
    data = {"messages": [{"role": "user", "content": "amber"}]}
    for candidate in (policy, restored):
        result = candidate.scan(data)
        assert result.is_complete
        assert result.rule_matches == ["Entry"]
