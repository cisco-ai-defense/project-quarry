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

"""Independent reference builder for pyprobables 0.7.1 ``BloomFilter.export`` files.

This module must not import anything from ``quarry``: it is the second, independent
statement of the file and hash layout that tests rely on. Its authority comes from the
upstream goldens in ``tests/fixtures/bloom``, which it must reproduce byte for byte
(``tests/unit/test_bloom_consistency.py``).

Layout: ``ceil(m / 8)`` body bytes, bit ``j`` at ``body[j // 8] & (1 << (j % 8))``, then a
little-endian ``QQf`` footer (estimated elements, elements added, false-positive rate).
"""

import hashlib
import math
import struct
from collections.abc import Iterable

FNV_1A = "default_fnv_1a"
SHA256 = "default_sha256"
FOOTER = struct.Struct("<QQf")


def sizing(est_elements: int, false_positive_rate: float) -> tuple[int, int]:
    """Upstream's bit count ``m`` and hash count ``k`` for a footer's two parameters."""
    fpr = struct.unpack("<f", struct.pack("<f", false_positive_rate))[0]
    m = math.ceil((-est_elements * math.log(fpr)) / 0.4804530139182)
    return m, int(round(0.6931471805599453 * m / est_elements))


def hashes(key: str | bytes, hash_name: str, k: int) -> list[int]:
    if hash_name == FNV_1A:
        values = []
        for seed in range(k):
            h = (14695981039346656037 + 31 * seed) % 2**64
            for unit in key if isinstance(key, bytes) else map(ord, key):
                h = ((h ^ unit) * 1099511628211) % 2**64
            values.append(h)
        return values
    if hash_name == SHA256:
        values, digest = [], key.encode("utf-8") if isinstance(key, str) else key
        for _ in range(k):
            digest = hashlib.sha256(digest).digest()
            values.append(int.from_bytes(digest[:8], "little"))
        return values
    raise ValueError(hash_name)


def build_filter(
    members: Iterable[str | bytes],
    *,
    est_elements: int = 100,
    false_positive_rate: float = 0.001,
    hash_name: str = FNV_1A,
) -> bytes:
    """The bytes upstream's ``export`` writes after adding ``members`` in order."""
    m, k = sizing(est_elements, false_positive_rate)
    body = bytearray((m + 7) // 8)
    added = 0
    for member in members:
        added += 1
        for h in hashes(member, hash_name, k):
            j = h % m
            body[j // 8] |= 1 << (j % 8)
    return bytes(body) + FOOTER.pack(est_elements, added, false_positive_rate)
