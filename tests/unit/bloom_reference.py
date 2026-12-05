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

"""Independent reference builder for Bloom filter files, format version 1.

This module must not import anything from ``quarry``: it is the second,
independent statement of the file and hash layout that tests rely on.
"""

import hashlib
import struct
from collections.abc import Iterable


def indexes(candidate: str, m: int, k: int) -> list[int]:
    d = hashlib.sha256(candidate.encode("utf-8")).digest()
    h1 = int.from_bytes(d[0:8], "little")
    h2 = int.from_bytes(d[8:16], "little") | 1
    return [((h1 + i * h2) & 0xFFFFFFFFFFFFFFFF) % m for i in range(k)]


def build_filter(members: Iterable[str], *, m: int = 256, k: int = 4) -> bytes:
    bits = bytearray(m // 8)
    for member in members:
        for j in indexes(member, m, k):
            bits[j >> 3] |= 1 << (j & 7)
    return b"QRYBLOOM" + bytes([1, 1]) + struct.pack("<H", k) + struct.pack("<Q", m) + bytes(bits)
