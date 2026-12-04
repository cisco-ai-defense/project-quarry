# Copyright 2026 Cisco Systems, Inc. and its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Canonical tool argument ranges retain their explicit input owners."""

import pytest

from quarry.integrations.model_expression import _cover_index, _is_covered
from quarry.types.messages import Messages
from quarry.types.results import InputText, Span


def _call(raw, name="first"):
    return {"id": name, "type": "function", "function": {"name": "lookup", "arguments": raw}}


@pytest.mark.parametrize("whole_call", [False, True])
def test_containment_keeps_different_explicit_input_owners(whole_call):
    calls = [
        Messages.from_openai(
            [{"role": "assistant", "content": "", "tool_calls": [_call('{"q":"needle"}')]}]
        ).tool_calls[0]
        for _ in range(2)
    ]
    source = InputText("synthetic", "same", ("arguments.q",))
    first = Span(
        0, 0, 6, source=source, source_field="arguments.q", _whole_call=whole_call
    )._bind_to_source(calls[0])
    second = Span(0, 0, 6, source=source, source_field="arguments.q")._bind_to_source(calls[1])
    index = _cover_index((first,))
    assert _is_covered(index, first)
    assert not _is_covered(index, second)
