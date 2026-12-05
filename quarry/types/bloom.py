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

"""Versioned Bloom filter artifact, format version 1.

File layout (all integers little-endian), header followed by exactly ``m / 8`` bytes:

| Offset | Size  | Field                                    |
| ------ | ----- | ---------------------------------------- |
| 0      | 8     | magic ``QRYBLOOM``                       |
| 8      | 1     | format version = 1                       |
| 9      | 1     | hash layout = 1                          |
| 10     | 2     | ``k``, hash count, 1..32                 |
| 12     | 8     | ``m``, bit count, positive multiple of 8 |
| 20     | m / 8 | bit array                                |

Hash layout 1, for candidate string ``c``::

    d  = SHA-256(c encoded as UTF-8)
    h1 = little-endian u64 of d[0:8]
    h2 = little-endian u64 of d[8:16], bitwise OR 1
    index_i = ((h1 + i * h2) mod 2^64) mod m      for i = 0 .. k-1
    bit j is set  iff  body[j >> 3] & (1 << (j & 7)) != 0

``c`` is present iff all ``k`` bits are set. Error messages never contain file bytes
or candidate strings.
"""

import hashlib
from dataclasses import dataclass, field

BLOOM_MAGIC = b"QRYBLOOM"
BLOOM_FORMAT_VERSION = 1
BLOOM_HASH_SHA256_DOUBLE = 1
BLOOM_HEADER_BYTES = 20
MAX_BLOOM_HASHES = 32
MAX_BLOOM_FILTER_BYTES = 1 << 27

_U64_MASK = 0xFFFFFFFFFFFFFFFF


class BloomFilterError(ValueError):
    """A Bloom filter file is not a valid version 1 artifact."""


@dataclass(frozen=True, slots=True, init=False)
class BloomFilter:
    """A validated, immutable Bloom filter loaded from a version 1 file.

    ``from_bytes`` is the only constructor, so every instance's fields were derived from one
    validated file and ``sha256`` is that file's digest. The bit array is left out of ``repr``.
    """

    hash_count: int
    bit_count: int
    bits: bytes = field(repr=False)
    sha256: str

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError("BloomFilter is created only by BloomFilter.from_bytes")

    @classmethod
    def from_bytes(cls, data: bytes) -> "BloomFilter":
        """Parse and validate a whole filter file."""
        if type(data) is not bytes:
            raise BloomFilterError("Bloom filter data must be bytes")
        if len(data) < BLOOM_HEADER_BYTES:
            raise BloomFilterError("Bloom filter header is truncated")
        if data[0:8] != BLOOM_MAGIC:
            raise BloomFilterError("Bloom filter magic is not recognized")
        version = data[8]
        if version != BLOOM_FORMAT_VERSION:
            raise BloomFilterError(f"Bloom filter format version {version} is not supported")
        layout = data[9]
        if layout != BLOOM_HASH_SHA256_DOUBLE:
            raise BloomFilterError(f"Bloom filter hash layout {layout} is not supported")
        hash_count = int.from_bytes(data[10:12], "little")
        if not 1 <= hash_count <= MAX_BLOOM_HASHES:
            raise BloomFilterError(
                f"Bloom filter hash count {hash_count} must be between 1 and {MAX_BLOOM_HASHES}"
            )
        bit_count = int.from_bytes(data[12:20], "little")
        if bit_count <= 0 or bit_count % 8 != 0:
            raise BloomFilterError(
                f"Bloom filter bit count {bit_count} must be a positive multiple of 8"
            )
        if len(data) != BLOOM_HEADER_BYTES + bit_count // 8:
            raise BloomFilterError(f"Bloom filter length does not match bit count {bit_count}")
        if len(data) > MAX_BLOOM_FILTER_BYTES:
            raise BloomFilterError(
                f"Bloom filter length exceeds the limit of {MAX_BLOOM_FILTER_BYTES} bytes"
            )
        instance = object.__new__(cls)
        object.__setattr__(instance, "hash_count", hash_count)
        object.__setattr__(instance, "bit_count", bit_count)
        object.__setattr__(instance, "bits", data[BLOOM_HEADER_BYTES:])
        object.__setattr__(instance, "sha256", hashlib.sha256(data).hexdigest())
        return instance

    def contains(self, candidate: str) -> bool:
        """Return whether ``candidate`` tests positive (all ``k`` layout bits set)."""
        digest = hashlib.sha256(candidate.encode("utf-8", errors="surrogatepass")).digest()
        h1 = int.from_bytes(digest[0:8], "little")
        h2 = int.from_bytes(digest[8:16], "little") | 1
        m = self.bit_count
        bits = self.bits
        for i in range(self.hash_count):
            j = ((h1 + i * h2) & _U64_MASK) % m
            if not bits[j >> 3] & (1 << (j & 7)):
                return False
        return True
