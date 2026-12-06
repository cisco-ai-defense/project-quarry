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

"""Rule text and provider diagnostics must not be copied into application logs."""

from __future__ import annotations

import re

import pytest
from loguru import logger

from quarry.cache.regex_cache import RegexCache
from tests.unit.model_fakes import model_entry, v2_scanner


@pytest.fixture
def captured_app_logs():
    records: list[str] = []
    sink_id = logger.add(lambda message: records.append(str(message)), format="{message} {extra}")
    try:
        yield records
    finally:
        logger.remove(sink_id)


def test_provider_exception_text_is_absent_from_scan_logs(tmp_path, captured_app_logs) -> None:
    sentinel = "SYNTHETIC_PRIVATE_PROVIDER_DIAGNOSTIC"

    class FailingAdapter:
        async def classify_messages(self, _config, _messages, _tools, *, timeout=None):
            raise RuntimeError(sentinel)

    scanner = v2_scanner(
        tmp_path,
        {"R": 'model("m").classify(messages) > 0.5'},
        {"m": model_entry(classify=0)},
        FailingAdapter(),
    )
    result = scanner.scan_data({"messages": [{"role": "user", "content": "hello"}]})

    assert result.completion_state == "incomplete"
    assert sentinel not in "\n".join(captured_app_logs)


def test_authored_regex_is_absent_from_rejection_logs(captured_app_logs) -> None:
    sentinel = "SYNTHETIC_PRIVATE_PATTERN"
    pattern = f"(?<={sentinel})x"

    with pytest.raises(re.error):
        RegexCache().compile(pattern)

    assert sentinel not in "\n".join(captured_app_logs)


def test_bloom_candidates_are_absent_from_scan_logs(captured_app_logs, monkeypatch) -> None:
    import quarry.engine.oracle as oracle_module
    from quarry.config import QuarryConfig
    from quarry.scanner import DSLScanner
    from quarry.types.bloom import BloomFilter
    from tests.unit.bloom_reference import build_filter

    a, b, c = "000000000001", "000000000002", "000000000003"
    refused = "000000000009"  # the candidate the lookup cap refuses below
    rule = (
        'rule "Numbers"\nstrings:\n    $candidate = "\\b[0-9]{12}\\b" regex\ncondition:\n'
        '    bloom_hits_at_least(messages, $candidate, "individual_numbers", 3)\n'
    )
    bloom_scanner = DSLScanner(
        QuarryConfig(
            quarry_rule_texts=(rule,),
            config_version=2,
            bloom_filters={"individual_numbers": BloomFilter.from_bytes(build_filter([a, b, c]))},
        ),
        verbose=True,
    )

    def history(*turns):
        return {"messages": [{"role": "user", "content": text} for text in turns]}

    for conversation in (history(a, b, c), history(a, b)):
        bloom_scanner.scan_data(conversation, enable_explain=True)
    monkeypatch.setattr(oracle_module, "MAX_BLOOM_LOOKUPS", 4)
    negatives = " ".join(f"{n:012d}" for n in range(5, 12))
    result = bloom_scanner.scan_data(history(negatives, a, b, c), enable_explain=True)

    assert result.completion_state == "incomplete"
    assert captured_app_logs
    assert not any(
        candidate in record
        for record in captured_app_logs
        for candidate in (a, b, c, refused, "000000000005")
    )


def test_an_over_length_bloom_candidate_is_absent_from_scan_logs(captured_app_logs) -> None:
    from quarry.config import QuarryConfig
    from quarry.scanner import DSLScanner
    from quarry.types.bloom import BloomFilter
    from tests.unit.bloom_reference import build_filter

    too_long = "SYNTHETICPRIVATE" * 65  # 1040 characters, over the 1024-character limit
    rule = (
        'rule "Long"\nstrings:\n    $candidate = "[A-Z]+" regex\ncondition:\n'
        '    bloom_hits_at_least(messages, $candidate, "f", 1, "default_sha256")\n'
    )
    bloom = BloomFilter.from_bytes(build_filter([too_long], hash_name="default_sha256"))
    scanner = DSLScanner(
        QuarryConfig(quarry_rule_texts=(rule,), config_version=2, bloom_filters={"f": bloom}),
        verbose=True,
    )
    result = scanner.scan_data(
        {"messages": [{"role": "user", "content": f"x {too_long}"}]}, enable_explain=True
    )

    assert result.completion_state == "incomplete"
    assert captured_app_logs
    assert not any("SYNTHETICPRIVATE" in record for record in captured_app_logs)
    assert "SYNTHETICPRIVATE" not in repr(result)
