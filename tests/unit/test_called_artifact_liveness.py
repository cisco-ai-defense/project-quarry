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

import pytest

from quarry import compile_policy, load_compiled_policy


@pytest.mark.parametrize(
    ("condition", "expected_matches"),
    [
        ("(2 of ($a) in system_prompt) and leaf(messages)", []),
        ("leaf(messages) and (2 of ($a) in system_prompt)", []),
        ("not (2 of ($a) in system_prompt) or leaf(messages)", ["Caller"]),
        ("leaf(messages) or not (2 of ($a) in system_prompt)", ["Caller"]),
        ("leaf(messages)", ["Caller"]),
        ("any m in messages where leaf(m)", ["Caller"]),
        ('any t in tools where t.name == "lookup" and leaf(messages)', ["Caller"]),
    ],
)
def test_public_rule_calls_round_trip_after_lowering(condition, expected_matches):
    source = f"""
rule "Leaf" condition: user_said("needle")
rule "Caller" imports: leaf = "Leaf" strings: $a = "a" condition: {condition}
"""
    data = {
        "messages": [
            {"role": "system", "content": "a"},
            {"role": "user", "content": "needle"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
            },
        ],
    }
    policy = compile_policy(source, entry_rule="Caller")
    live = policy.scan(data)
    assert live.is_complete
    assert live.rule_matches == expected_matches

    wire = policy.to_bytes()
    restored = load_compiled_policy(wire)
    assert restored.to_bytes() == wire
    reloaded = restored.scan(data)
    assert reloaded.is_complete
    assert reloaded.rule_matches == expected_matches
