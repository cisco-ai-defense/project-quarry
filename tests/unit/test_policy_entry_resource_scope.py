# Copyright 2026 Cisco Systems, Inc. and its affiliates
# SPDX-License-Identifier: Apache-2.0

from quarry import compile_policy, load_compiled_policy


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
