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

"""Tests for the versioned Bloom filter artifact."""

import copy
import dataclasses
import struct

import pytest

import quarry.types.bloom as bloom_module
from quarry.types.bloom import BloomFilter, BloomFilterError
from tests.unit.bloom_reference import build_filter

GOLDEN = bytes.fromhex(
    "515259424c4f4f4d010104000001000000000000"
    "2000080080240008020000000000040000000001000401410000008020000010"
)  # m=256, k=4, members 000000000001..000000000004


def test_the_reference_builder_reproduces_the_golden_file():
    assert build_filter([f"{n:012d}" for n in range(1, 5)]) == GOLDEN


def test_a_golden_file_answers_membership():
    f = BloomFilter.from_bytes(GOLDEN)
    assert (f.hash_count, f.bit_count, len(f.bits)) == (4, 256, 32)
    assert f.sha256 == "33b9d75dd60bfec3ec28d830a52e2c7b19270a85f9682f8a600e7ce7d59bafea"
    assert all(f.contains(f"{n:012d}") for n in range(1, 5))
    assert not any(f.contains(f"{n:012d}") for n in range(5, 13))
    assert not f.contains("1")  # leading zeros are part of the string


@pytest.mark.parametrize(
    ("candidate", "m", "expected"),
    [
        ("000000000001", 1000, [951, 642, 717, 792, 867, 942, 17]),  # h1 + i*h2 wraps 2^64
        ("000000000002", 1000, [498, 923, 348, 389, 814, 239, 280]),  # raw h2 is even
        ("あ", 1000, [892, 799, 706, 229, 136, 43, 950]),  # UTF-8
        ("123456789012", 1024, [810, 765, 720, 675, 630, 585, 540]),
    ],
)
def test_exactly_the_layout_bits_decide_membership(candidate, m, expected):
    body = bytearray(m // 8)
    for j in expected:
        body[j >> 3] |= 1 << (j & 7)
    header = b"QRYBLOOM" + bytes([1, 1]) + struct.pack("<H", 7) + struct.pack("<Q", m)
    assert BloomFilter.from_bytes(header + bytes(body)).contains(candidate)
    for j in expected:  # clearing any one bit makes it absent
        cleared = bytearray(body)
        cleared[j >> 3] &= ~(1 << (j & 7)) & 0xFF
        assert not BloomFilter.from_bytes(header + bytes(cleared)).contains(candidate)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (GOLDEN[:19], "header"),
        (b"XRYBLOOM" + GOLDEN[8:], "magic"),
        (GOLDEN[:8] + b"\x02" + GOLDEN[9:], "format version"),
        (GOLDEN[:9] + b"\x02" + GOLDEN[10:], "hash layout"),
        (GOLDEN[:10] + struct.pack("<H", 0) + GOLDEN[12:], "hash count"),
        (GOLDEN[:10] + struct.pack("<H", 33) + GOLDEN[12:], "hash count"),
        (GOLDEN[:12] + struct.pack("<Q", 0) + GOLDEN[20:], "bit count"),
        (GOLDEN[:12] + struct.pack("<Q", 252) + GOLDEN[20:], "bit count"),
        (GOLDEN[:-1], "length"),
        (GOLDEN + b"\x00", "length"),
    ],
)
def test_an_invalid_file_is_rejected(data, message):
    with pytest.raises(BloomFilterError, match=message):
        BloomFilter.from_bytes(data)


def test_a_non_bytes_value_is_rejected():
    with pytest.raises(BloomFilterError):
        BloomFilter.from_bytes("QRYBLOOM")


def test_a_filter_can_only_be_created_from_validated_bytes():
    with pytest.raises(TypeError):
        BloomFilter(hash_count=0, bit_count=7, bits=b"", sha256="unrelated")
    with pytest.raises(TypeError):
        BloomFilter(4, 256, bytes(32), "0" * 64)


def test_a_parsed_filter_cannot_be_rebuilt_with_a_foreign_digest():
    parsed = BloomFilter.from_bytes(GOLDEN)
    with pytest.raises(TypeError):
        dataclasses.replace(parsed, sha256="0" * 64)
    with pytest.raises(dataclasses.FrozenInstanceError):
        parsed.sha256 = "0" * 64  # type: ignore[misc]


def test_a_copied_filter_keeps_its_validated_state():
    parsed = BloomFilter.from_bytes(GOLDEN)
    for clone in (copy.copy(parsed), copy.deepcopy(parsed)):
        assert clone == parsed
        assert clone.sha256 == parsed.sha256
        assert clone.contains("000000000001")


def test_the_representation_omits_the_bit_array():
    parsed = BloomFilter.from_bytes(GOLDEN)
    text = repr(parsed)
    assert "bits" not in text
    assert repr(parsed.bits) not in text
    assert parsed.sha256 in text


def test_the_whole_file_size_limit_is_exact(monkeypatch):
    monkeypatch.setattr(bloom_module, "MAX_BLOOM_FILTER_BYTES", len(GOLDEN))
    assert BloomFilter.from_bytes(GOLDEN).bit_count == 256
    monkeypatch.setattr(bloom_module, "MAX_BLOOM_FILTER_BYTES", len(GOLDEN) - 1)
    with pytest.raises(BloomFilterError, match="exceeds the limit"):
        BloomFilter.from_bytes(GOLDEN)
