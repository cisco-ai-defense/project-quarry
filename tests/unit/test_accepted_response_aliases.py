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

"""Model replies accepted by one scan remain available for its other aliases."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from quarry import compile_policy
from quarry.cache.async_cache import AsyncFunctionCache
from quarry.config import QuarryConfig
from quarry.integrations import model_inference as inference


@pytest.mark.asyncio
async def test_classifier_aliases_reuse_accepted_reply_rejected_by_process_cache(monkeypatch):
    class Adapter:
        calls = 0

        async def classify_messages(self, config, messages, tools, *, timeout=None):
            self.calls += 1
            index = self.calls / 10
            return SimpleNamespace(chunks=[SimpleNamespace(probabilities=[index, 1 - index])])

    adapter = Adapter()
    config = QuarryConfig.from_mapping(
        {
            "config_version": 2,
            "model_cache": {"max_bytes": 1},
            "models": {
                name: {
                    "adapter": "owned",
                    "model": "owned",
                    "classify": {"class_index": index},
                }
                for name, index in [("left", 0), ("right", 1)]
            },
        },
        Path("."),
        require_rules=False,
    )
    backend = inference.ModelInferenceBackend(config, adapters={"owned": adapter})
    policy = compile_policy(
        'rule "Both" condition: model("left").classify(messages) < 0.15'
        ' and model("right").classify(messages) > 0.85',
        runtime_config=config,
        model_inference_backend=backend,
    )
    cache = AsyncFunctionCache.expiring(max_entries=2, ttl_seconds=60, max_bytes=1)
    monkeypatch.setattr(inference, "result_cache", cache)
    data = {"messages": [{"role": "user", "content": "Sample input"}]}

    first = await policy.scan_async(data)
    assert adapter.calls == 1
    assert first.is_complete and first.rule_matches == ["Both"]
    assert not cache.store

    second = await policy.scan_async(data)
    assert adapter.calls == 2
    assert second.is_complete and not second.rule_matches
    assert not cache.store
