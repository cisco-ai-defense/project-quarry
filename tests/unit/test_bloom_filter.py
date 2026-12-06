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

"""Tests for reading pyprobables 0.7.1 ``BloomFilter.export`` files."""

import copy
import dataclasses
import hashlib
import json
import struct
from pathlib import Path

import pytest

import quarry.types.bloom as bloom_module
from quarry.types.bloom import BloomFilter, BloomFilterError
from quarry.types.bloom_contract import (
    BLOOM_HASH_NAMES,
    DEFAULT_BLOOM_HASH,
    bloom_atom_key,
    parse_bloom_atom_key,
)
from tests.unit.bloom_reference import FOOTER, build_filter, sizing

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "bloom"
MANIFEST = json.loads((FIXTURES / "manifest.json").read_text(encoding="ascii"))
GOLDENS = {entry["file"]: entry for entry in MANIFEST["fixtures"]}
for entry in GOLDENS.values():  # rebuild upstream's (probe, answer) pairs; see MANIFEST["probes"]
    keys = dict.fromkeys([*entry["members"], *MANIFEST["probe_catalog"]])
    keys = [k for k in keys if entry["hash_name"] == "default_fnv_1a" or k != "\ud800"]
    assert set(entry["false_positives"]) <= set(keys) - set(entry["members"])
    entry["probes"] = [[k, k in entry["members"] or k in entry["false_positives"]] for k in keys]
NUMBERS = (FIXTURES / "numbers-fnv.blm").read_bytes()  # n=10, fpr=0.05: m=63, k=4
# A file with a leading magic header instead of a trailing footer (m=256, k=4).
MAGIC_HEADER = bytes.fromhex(
    "515259424c4f4f4d010104000001000000000000"
    "2000080080240008020000000000040000000001000401410000008020000010"
)


def golden(name: str) -> tuple[BloomFilter, dict]:
    return BloomFilter.from_bytes((FIXTURES / name).read_bytes()), GOLDENS[name]


def test_the_hash_names_are_upstream_built_ins_and_fnv_is_the_default():
    assert BLOOM_HASH_NAMES == ("default_fnv_1a", "default_sha256")
    assert DEFAULT_BLOOM_HASH == "default_fnv_1a"


@pytest.mark.parametrize("name", sorted(GOLDENS))
def test_an_upstream_golden_parses_to_its_recorded_shape(name):
    parsed, entry = golden(name)
    assert (parsed.bit_count, parsed.hash_count) == (entry["bit_count"], entry["hash_count"])
    assert len(parsed.bits) == (entry["bit_count"] + 7) // 8 == entry["size"] - 20
    assert parsed.sha256 == entry["sha256"]


@pytest.mark.parametrize("name", sorted(GOLDENS))
def test_an_upstream_golden_answers_every_probe_as_upstream_did(name):
    parsed, entry = golden(name)
    assert all(parsed.contains(member, entry["hash_name"]) for member in entry["members"])
    answers = [(probe, parsed.contains(probe, entry["hash_name"])) for probe, _ in entry["probes"]]
    assert answers == [tuple(pair) for pair in entry["probes"]]


def test_the_goldens_pin_a_false_positive():
    _, entry = golden("numbers-sha256.blm")
    assert [p for p, hit in entry["probes"] if hit and p not in entry["members"]]


@pytest.mark.parametrize("name", ["numbers-fnv.blm", "numbers-sha256.blm", "unicode-sha256.blm"])
def test_the_other_hash_name_reads_a_golden_differently(name):
    parsed, entry = golden(name)
    (other,) = set(BLOOM_HASH_NAMES) - {entry["hash_name"]}
    assert not all(parsed.contains(member, other) for member in entry["members"])


def test_fnv_hashes_code_points_not_utf8_bytes():
    as_text = BloomFilter.from_bytes(build_filter(["あ"]))
    as_bytes = BloomFilter.from_bytes(build_filter(["あ".encode()]))
    assert as_text.contains("あ", "default_fnv_1a")
    assert not as_bytes.contains("あ", "default_fnv_1a")


def test_a_lone_surrogate_is_hashed_by_fnv_and_absent_under_sha256():
    fnv, _ = golden("unicode-fnv.blm")
    assert fnv.contains("\ud800", "default_fnv_1a")
    saturated = BloomFilter.from_bytes(bytes([0xFF] * 12) + FOOTER.pack(10, 0, 0.01))
    assert saturated.bit_count == 96
    # Upstream cannot insert a str with no UTF-8 encoding, so it is never a member.
    assert saturated.contains("\ud800", "default_sha256") is False
    assert saturated.contains("a\udfff", "default_sha256") is False


def test_an_empty_filter_answers_negative_and_a_full_one_positive():
    empty, entry = golden("empty-fnv.blm")
    assert not any(empty.contains(p, h) for p, _ in entry["probes"] for h in BLOOM_HASH_NAMES)
    full = BloomFilter.from_bytes(bytes([0xFF] * 7) + b"\x7f" + FOOTER.pack(10, 0, 0.05))
    assert full.bit_count == 63
    encodable = [p for p, _ in entry["probes"] if p != "\ud800"]
    assert all(full.contains(p, h) for p in encodable for h in BLOOM_HASH_NAMES)


@pytest.mark.parametrize("hash_name", ["", "fnv_1a", "default_md5", "DEFAULT_FNV_1A", None])
def test_an_unknown_hash_name_is_an_error_not_a_fallback(hash_name):
    parsed, _ = golden("numbers-fnv.blm")
    with pytest.raises(ValueError, match="hash") as caught:
        parsed.contains("000000000001", hash_name)
    assert "000000000001" not in str(caught.value)


def _footer(n: int, fpr: float, body: bytes | None = None) -> bytes:
    m, _ = sizing(n, fpr)
    return (bytes((m + 7) // 8) if body is None else body) + FOOTER.pack(n, 0, fpr)


def _with_hashes(k: int) -> bytes:
    """A well-formed file whose footer derives exactly ``k`` hashes."""
    fpr = 2.0**-k
    for _ in range(200):
        _, derived = sizing(10, fpr)
        if derived == k:
            return _footer(10, fpr)
        fpr *= 2.0 ** (0.01 * (derived - k))
    raise AssertionError(k)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "truncated"),
        (NUMBERS[-20:], "truncated"),
        (_footer(10, 0.05)[:-20] + FOOTER.pack(0, 0, 0.05), "estimated elements"),
        (NUMBERS[:-20] + FOOTER.pack(10, 4, 0.0), "false positive rate"),
        (NUMBERS[:-20] + FOOTER.pack(10, 4, -0.0), "false positive rate"),
        (NUMBERS[:-20] + FOOTER.pack(10, 4, 1.0), "false positive rate"),
        (NUMBERS[:-20] + FOOTER.pack(10, 4, 1.5), "false positive rate"),
        (NUMBERS[:-20] + FOOTER.pack(10, 4, -0.05), "false positive rate"),
        (NUMBERS[:-20] + FOOTER.pack(10, 4, float("nan")), "false positive rate"),
        (NUMBERS[:-20] + FOOTER.pack(10, 4, float("inf")), "false positive rate"),
        (NUMBERS[:-20] + FOOTER.pack(10, 4, float("-inf")), "false positive rate"),
        (NUMBERS[:-21] + NUMBERS[-20:], "length"),
        (NUMBERS[:-20] + b"\x00" + NUMBERS[-20:], "length"),
        (NUMBERS + b"\x00", "length"),
        (NUMBERS[:-20] + FOOTER.pack(2**64 - 1, 4, 0.05), "length"),
        (_footer(10, 0.9), "hash count"),  # m=3, k=0: upstream refuses to build it
        (_with_hashes(33), "hash count"),
        (NUMBERS[:-21] + bytes([NUMBERS[-21] | 0x80]) + NUMBERS[-20:], "padding"),
        (MAGIC_HEADER, "does not match"),
        (NUMBERS[:-20] + struct.pack(">QQf", 10, 4, 0.05), "false positive rate"),  # big-endian
    ],
    ids=[
        "empty",
        "footer-only",
        "zero-elements",
        "fpr-zero",
        "fpr-negative-zero",
        "fpr-one",
        "fpr-above-one",
        "fpr-negative",
        "fpr-nan",
        "fpr-inf",
        "fpr-negative-inf",
        "body-short",
        "body-long",
        "trailing-byte",
        "huge-elements",
        "zero-hashes",
        "33-hashes",
        "pad-bit",
        "magic-header",
        "big-endian",
    ],
)
def test_an_invalid_file_is_rejected_without_quoting_it(data, message):
    with pytest.raises(BloomFilterError, match=message) as caught:
        BloomFilter.from_bytes(data)
    text = str(caught.value)
    assert data.hex() not in text or not data
    assert repr(data) not in text


def test_the_hash_count_bounds_are_inclusive():
    assert BloomFilter.from_bytes(_with_hashes(32)).hash_count == 32
    assert BloomFilter.from_bytes(_with_hashes(1)).hash_count == 1
    assert golden("k32-fnv.blm")[0].hash_count == 32


def test_an_upstream_ceil_boundary_uses_the_truncated_ln2_squared_constant():
    # A stock pyprobables 0.7.1 export of an empty BloomFilter(est_elements=166017,
    # false_positive_rate=<float32 bits 0x3da4f7d2>) is this zero body plus its footer; the
    # digest was recorded from upstream. math.log(2) ** 2 would derive m = 870376 and
    # refuse the file.
    fpr = struct.unpack("<f", struct.pack("<I", 0x3DA4F7D2))[0]
    data = bytes(108798) + struct.pack("<QQf", 166017, 0, fpr)
    assert hashlib.sha256(data).hexdigest() == (
        "9a550617e5945b112cc81d2254feaa8da470a2e1f87eee1ef2847aab4919584b"
    )
    parsed = BloomFilter.from_bytes(data)
    assert (parsed.bit_count, parsed.hash_count, len(data)) == (870377, 4, 108818)


def test_the_elements_added_field_is_not_interpreted():
    for added in (0, 4, 2**64 - 1):
        changed = BloomFilter.from_bytes(NUMBERS[:-20] + FOOTER.pack(10, added, 0.05))
        assert changed.bits == BloomFilter.from_bytes(NUMBERS).bits
        assert changed.contains("000000000001", "default_fnv_1a")


def test_a_non_bytes_value_is_rejected():
    for value in (bytearray(NUMBERS), memoryview(NUMBERS), NUMBERS.hex()):
        with pytest.raises(BloomFilterError, match="bytes"):
            BloomFilter.from_bytes(value)


def test_a_filter_can_only_be_created_from_validated_bytes():
    with pytest.raises(TypeError):
        BloomFilter(hash_count=0, bit_count=7, bits=b"", sha256="unrelated")
    with pytest.raises(TypeError):
        BloomFilter(4, 63, bytes(8), "0" * 64)


def test_a_parsed_filter_cannot_be_rebuilt_with_a_foreign_digest():
    parsed = BloomFilter.from_bytes(NUMBERS)
    with pytest.raises(TypeError):
        dataclasses.replace(parsed, sha256="0" * 64)
    with pytest.raises(dataclasses.FrozenInstanceError):
        parsed.sha256 = "0" * 64  # type: ignore[misc]


def test_a_copied_filter_keeps_its_validated_state():
    parsed = BloomFilter.from_bytes(NUMBERS)
    for clone in (copy.copy(parsed), copy.deepcopy(parsed)):
        assert clone == parsed
        assert clone.sha256 == parsed.sha256
        assert clone.contains("000000000001", "default_fnv_1a")


def test_the_representation_omits_the_bit_array():
    parsed = BloomFilter.from_bytes(NUMBERS)
    text = repr(parsed)
    assert "bits" not in text
    assert repr(parsed.bits) not in text
    assert parsed.sha256 in text


def test_the_whole_file_size_limit_is_exact(monkeypatch):
    monkeypatch.setattr(bloom_module, "MAX_BLOOM_FILTER_BYTES", len(NUMBERS))
    assert BloomFilter.from_bytes(NUMBERS).bit_count == 63
    monkeypatch.setattr(bloom_module, "MAX_BLOOM_FILTER_BYTES", len(NUMBERS) - 1)
    with pytest.raises(BloomFilterError, match="exceeds the limit"):
        BloomFilter.from_bytes(NUMBERS)


@pytest.mark.parametrize("filter_name", ["individual_numbers", "a.b-c", "x:y"])
@pytest.mark.parametrize("hash_name", BLOOM_HASH_NAMES)
def test_an_atom_key_names_the_hash_and_the_filter(hash_name, filter_name):
    key = bloom_atom_key(filter_name, hash_name)
    assert key == f"bloom:{hash_name}:{filter_name}"
    assert parse_bloom_atom_key(key) == (hash_name, filter_name)


@pytest.mark.parametrize(
    "key",
    [
        "bloom:individual_numbers",
        "bloom:x",
        "bloom:default_md5:x",
        "bloom::x",
        "bloom:default_fnv_1a:",
        "bloom:",
        "field:content",
        "default_fnv_1a:x",
    ],
)
def test_an_atom_key_the_compiler_cannot_produce_is_rejected(key):
    with pytest.raises(ValueError):
        parse_bloom_atom_key(key)
