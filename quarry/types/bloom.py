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

"""Bloom filter files written by pyprobables 0.7.1 ``BloomFilter.export``.

Quarry reads the file a stock ``probables.BloomFilter`` writes with ``export(path)`` or
``bytes(bloom)`` in pyprobables 0.7.1 (https://github.com/barrust/pyprobables, tag v0.7.1,
commit 7d567b6f660ae6939ad9e6fc3160d5bd0d56541f, MIT, Tyler Barrus) on a little-endian
host. This module is an independent reader; Quarry does not depend on pyprobables.

File layout: a body of ``ceil(m / 8)`` bytes, then a 20-byte footer ``<QQf``: estimated
elements ``n``, elements added (not interpreted), and the false-positive rate as a 32-bit
float. The file stores neither ``m`` nor ``k``; both are derived from the footer exactly as
upstream derives them::

    m = ceil(-n * ln(fpr) / 0.4804530139182)
    k = int(round(0.6931471805599453 * m / n))
    bit j is set  iff  body[j // 8] & (1 << (j % 8)) != 0

A candidate is present iff, for each of the ``k`` hash values ``h_i``, bit ``h_i mod m`` is
set. The two supported hash names are upstream's built-in functions:

* ``default_fnv_1a`` (upstream's default): ``h_i`` is 64-bit FNV-1a with offset basis
  ``14695981039346656037 + 31 * i`` over the candidate's code points, not its UTF-8 bytes.
* ``default_sha256``: ``d_0`` is the UTF-8 encoding, ``d_i = SHA-256(d_(i-1))`` and ``h_i``
  is the little-endian u64 of ``d_i[0:8]``. A candidate with no UTF-8 encoding (a lone
  surrogate) is absent: upstream cannot have added it.

Members must be added as ``str``: under ``default_fnv_1a`` a non-ASCII member added as
UTF-8 ``bytes`` is hashed differently and is not found by its text.

The file does not record which hash built it: a rule that names the wrong one gets silent
negatives. Only little-endian exports are supported, and a big-endian one is not
recognized as such. Because ``m`` is derived through the platform's ``log``, a producer
and reader whose ``log`` differs in the last place at a ``ceil`` boundary would disagree on
``m``; the exact length check catches that only when it crosses a byte boundary.

Quarry is stricter than upstream's loader: it refuses a body that is not exactly
``ceil(m / 8)`` bytes, a set padding bit, ``fpr`` outside ``(0, 1)`` and ``k`` outside
``1..32`` (``k`` is about ``log2(1 / fpr)``, so rates below about 1.7e-10 are refused).
Error messages never contain file bytes or candidate strings.
"""

import hashlib
import math
import struct
from dataclasses import dataclass, field

DEFAULT_BLOOM_HASH = "default_fnv_1a"
BLOOM_HASH_NAMES = (DEFAULT_BLOOM_HASH, "default_sha256")
MAX_BLOOM_HASHES = 32
MAX_BLOOM_FILTER_BYTES = 1 << 27
# Longest candidate a lookup accepts; FNV-1a costs k steps per code point.
MAX_BLOOM_CANDIDATE_CHARACTERS = 1024

_FOOTER = struct.Struct("<QQf")
_U64_MASK = 0xFFFFFFFFFFFFFFFF
# Interoperability constants from pyprobables 0.7.1 (probables/blooms/bloom.py, hashes.py).
_LN2_SQUARED = 0.4804530139182
_LN2 = 0.6931471805599453
_FNV_OFFSET = 14695981039346656037
_FNV_PRIME = 1099511628211


class BloomFilterError(ValueError):
    """Raised when Bloom filter data is malformed or outside Quarry's supported limits."""


def bloom_atom_key(filter_name: str, hash_name: str) -> str:
    """The ``value_expr_key`` of a ``bloom_hits`` atom: ``bloom:{hash_name}:{filter_name}``."""
    return f"bloom:{hash_name}:{filter_name}"


def parse_bloom_atom_key(key: str) -> tuple[str, str]:
    """Return ``(hash_name, filter_name)`` from an atom key :func:`bloom_atom_key` produces.

    Hash names contain no ``:``, so a filter name may. Raises ``ValueError`` for any other
    key, including an unsupported hash name or an empty filter name.
    """
    parts = key.split(":", 2)
    if len(parts) != 3 or parts[0] != "bloom" or parts[1] not in BLOOM_HASH_NAMES or not parts[2]:
        raise ValueError("not a Bloom filter atom key")
    return parts[1], parts[2]


@dataclass(frozen=True, slots=True, init=False)
class BloomFilter:
    """A validated, immutable Bloom filter loaded from one export file.

    ``from_bytes`` is the only constructor, so every instance's fields were derived from one
    validated file and ``sha256`` is that file's digest. The bit array is left out of ``repr``.
    The filter does not know its hash function; each lookup names it.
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
        if len(data) <= _FOOTER.size:
            raise BloomFilterError("Bloom filter file is truncated")
        if len(data) > MAX_BLOOM_FILTER_BYTES:
            raise BloomFilterError(
                f"Bloom filter length exceeds the limit of {MAX_BLOOM_FILTER_BYTES} bytes"
            )
        elements, _added, fpr = _FOOTER.unpack(data[-_FOOTER.size :])
        if elements < 1:
            raise BloomFilterError("Bloom filter estimated elements must be at least 1")
        if not (math.isfinite(fpr) and 0.0 < fpr < 1.0):
            raise BloomFilterError(
                "Bloom filter false positive rate must be greater than 0 and less than 1"
            )
        bit_count = math.ceil((-elements * math.log(fpr)) / _LN2_SQUARED)
        expected = (bit_count + 7) // 8 + _FOOTER.size
        if len(data) != expected:
            raise BloomFilterError(
                f"Bloom filter length {len(data)} does not match the {expected} bytes "
                f"its footer implies (bit count {bit_count})"
            )
        hash_count = int(round(_LN2 * bit_count / elements))
        if not 1 <= hash_count <= MAX_BLOOM_HASHES:
            raise BloomFilterError(
                f"Bloom filter hash count {hash_count} must be between 1 and {MAX_BLOOM_HASHES}"
            )
        bits = data[: -_FOOTER.size]
        if bits[-1] >> (bit_count % 8 or 8):
            raise BloomFilterError("Bloom filter padding bits after the last bit must be zero")
        instance = object.__new__(cls)
        object.__setattr__(instance, "hash_count", hash_count)
        object.__setattr__(instance, "bit_count", bit_count)
        object.__setattr__(instance, "bits", bits)
        object.__setattr__(instance, "sha256", hashlib.sha256(data).hexdigest())
        return instance

    def contains(self, candidate: str, hash_name: str) -> bool:
        """Return whether ``candidate`` tests positive under the named upstream hash.

        Hashes are computed one at a time and the lookup stops at the first clear bit; the
        answer equals upstream's ``check``. An unsupported ``hash_name`` raises ``ValueError``.
        """
        if hash_name == "default_fnv_1a":
            hashes = _fnv_1a(candidate, self.hash_count)
        elif hash_name == "default_sha256":
            try:
                data = candidate.encode("utf-8")
            except UnicodeEncodeError:  # carries the candidate; upstream cannot add it either
                return False
            hashes = _sha256_chain(data, self.hash_count)
        else:
            raise ValueError(f"unsupported Bloom filter hash {hash_name!r}")
        m = self.bit_count
        bits = self.bits
        for h in hashes:
            j = h % m
            if not bits[j >> 3] & (1 << (j & 7)):
                return False
        return True


def _fnv_1a(candidate: str, count: int):
    code_points = tuple(map(ord, candidate))
    for i in range(count):
        h = (_FNV_OFFSET + 31 * i) & _U64_MASK
        for unit in code_points:
            h = ((h ^ unit) * _FNV_PRIME) & _U64_MASK
        yield h


def _sha256_chain(data: bytes, count: int):
    for _ in range(count):
        data = hashlib.sha256(data).digest()
        yield int.from_bytes(data[:8], "little")
