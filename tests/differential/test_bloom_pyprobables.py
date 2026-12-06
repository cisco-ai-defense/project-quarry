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

"""Opt-in live differential against pyprobables 0.7.1; skipped unless it is importable.

Quarry does not depend on pyprobables. Run on each platform to be supported, e.g.:

    uv run --with pyprobables==0.7.1 pytest tests/differential -p no:cacheprovider
"""

import random
import sys

import pytest

from quarry.types.bloom import BloomFilter, BloomFilterError

probables = pytest.importorskip("probables")
from probables.hashes import default_sha256  # noqa: E402

pytestmark = pytest.mark.skipif(sys.byteorder != "little", reason="little-endian exports only")
HASHES = {"default_fnv_1a": None, "default_sha256": default_sha256}
ALPHABET = "0123456789abcxyzéあ𠮷 -"


def test_the_installed_upstream_is_the_pinned_release():
    assert probables.__version__ == "0.7.1"


@pytest.mark.parametrize("hash_name", sorted(HASHES))
def test_every_upstream_export_reads_back_with_upstream_answers(hash_name):
    rng = random.Random(f"quarry-bloom-{hash_name}")
    checked = 0
    for _ in range(150):
        n = rng.randint(1, 400)
        fpr = rng.choice([rng.uniform(1e-9, 0.6), 10 ** rng.uniform(-9.5, -0.3)])
        try:
            upstream = probables.BloomFilter(
                est_elements=n, false_positive_rate=fpr, hash_function=HASHES[hash_name]
            )
        except Exception:  # upstream refuses this configuration, e.g. k == 0
            continue
        members = ["".join(rng.choices(ALPHABET, k=rng.randint(1, 16))) for _ in range(n)]
        for member in members:
            upstream.add(member)
        data = bytes(upstream)
        try:
            parsed = BloomFilter.from_bytes(data)
        except BloomFilterError:
            assert upstream.number_hashes > 32  # the only file Quarry refuses
            continue
        assert (parsed.bit_count, parsed.hash_count) == (
            upstream.number_bits,
            upstream.number_hashes,
        )
        probes = members + ["".join(rng.choices(ALPHABET, k=12)) for _ in range(200)]
        assert [parsed.contains(p, hash_name) for p in probes] == [
            upstream.check(p) for p in probes
        ]
        checked += 1
    assert checked > 100
