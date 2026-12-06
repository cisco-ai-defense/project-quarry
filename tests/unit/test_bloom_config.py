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

"""Tests for named Bloom filters in the scanner configuration."""

import errno
import hashlib
import os
from dataclasses import replace
from pathlib import PureWindowsPath

import pytest

import quarry.config as config_module
import quarry.types.bloom as bloom_module
from quarry.config import QuarryConfig
from quarry.types.bloom import BloomFilter
from quarry.types.exceptions import ConfigurationError
from tests.unit.bloom_reference import build_filter


def _document(tmp_path, entry):
    return {"config_version": 2, "bloom_filters": {"individual_numbers": entry}}


def _load(tmp_path, entry):
    return QuarryConfig.from_mapping(_document(tmp_path, entry), tmp_path, require_rules=False)


def test_a_filter_file_is_loaded_relative_to_the_configuration(tmp_path):
    (tmp_path / "filters").mkdir()
    (tmp_path / "filters" / "numbers.blm").write_bytes(build_filter(["000000000001"]))
    config = QuarryConfig.from_mapping(
        _document(tmp_path, {"file": "filters/numbers.blm"}), tmp_path, require_rules=False
    )
    assert config.bloom_filters["individual_numbers"].contains("000000000001", "default_fnv_1a")
    with pytest.raises(TypeError):
        config.bloom_filters["other"] = None  # read-only mapping


def test_a_host_can_supply_a_parsed_filter_directly():
    parsed = BloomFilter.from_bytes(build_filter(["a"]))
    assert QuarryConfig(bloom_filters={"x": parsed}).bloom_filters["x"] is parsed


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"file": "missing.blm"}, "individual_numbers"),
        ({"file": "bad.blm"}, "estimated elements"),
        ({}, "file"),
        ({"file": "ok.blm", "k": 3}, "k"),
        ("ok.blm", "mapping"),
        ({"file": 7}, "file"),
    ],
)
def test_a_bad_filter_entry_fails_configuration(tmp_path, entry, message):
    (tmp_path / "ok.blm").write_bytes(build_filter(["a"]))
    (tmp_path / "bad.blm").write_bytes(b"NOTBLOOM" + bytes(44))
    with pytest.raises(ConfigurationError, match=message):
        QuarryConfig.from_mapping(_document(tmp_path, entry), tmp_path, require_rules=False)


def test_filter_names_and_count_are_bounded(tmp_path):
    (tmp_path / "ok.blm").write_bytes(build_filter(["a"]))
    for name in ("bad name", "x" * 65):
        with pytest.raises(ConfigurationError, match="name"):
            QuarryConfig.from_mapping(
                {"bloom_filters": {name: {"file": "ok.blm"}}}, tmp_path, require_rules=False
            )
    many = {f"f{i}": {"file": "ok.blm"} for i in range(17)}
    with pytest.raises(ConfigurationError, match="at most 16"):
        QuarryConfig.from_mapping({"bloom_filters": many}, tmp_path, require_rules=False)


def test_a_non_filter_value_is_rejected_on_direct_construction():
    with pytest.raises(ConfigurationError):
        QuarryConfig(bloom_filters={"x": b"not a filter"})


def test_a_configuration_error_does_not_echo_file_content(tmp_path):
    (tmp_path / "bad.blm").write_bytes(b"SECRETXX" + bytes(44))
    with pytest.raises(ConfigurationError) as caught:
        QuarryConfig.from_mapping(
            _document(tmp_path, {"file": "bad.blm"}), tmp_path, require_rules=False
        )
    assert "SECRETXX" not in str(caught.value)


# --- Review fixes: admission of host-built values -------------------------------------------


def test_the_largest_name_and_count_are_accepted(tmp_path):
    (tmp_path / "ok.blm").write_bytes(build_filter(["a"]))
    block = {("x" * 64 if i == 0 else f"f{i}"): {"file": "ok.blm"} for i in range(16)}
    config = QuarryConfig.from_mapping({"bloom_filters": block}, tmp_path, require_rules=False)
    assert len(config.bloom_filters) == 16


def test_an_absent_or_null_block_configures_no_filters(tmp_path):
    assert dict(QuarryConfig().bloom_filters) == {}
    config = QuarryConfig.from_mapping({"bloom_filters": None}, tmp_path, require_rules=False)
    assert dict(config.bloom_filters) == {}


@pytest.mark.parametrize("block", [[], "numbers.blm", {"individual_numbers": ["numbers.blm"]}])
def test_a_block_or_entry_that_is_not_a_mapping_is_rejected(tmp_path, block):
    with pytest.raises(ConfigurationError, match="mapping"):
        QuarryConfig.from_mapping({"bloom_filters": block}, tmp_path, require_rules=False)


def test_a_subclass_instance_is_rejected_on_direct_construction():
    class Lookalike(BloomFilter):
        __slots__ = ()

        def contains(self, candidate: str, hash_name: str) -> bool:
            return True

    with pytest.raises(ConfigurationError, match="BloomFilter"):
        QuarryConfig(bloom_filters={"x": Lookalike.from_bytes(build_filter(["a"]))})


@pytest.mark.parametrize("name", ["bad name", "x" * 65, 7, ""])
def test_a_bad_name_is_rejected_on_direct_construction(name):
    parsed = BloomFilter.from_bytes(build_filter(["a"]))
    with pytest.raises(ConfigurationError, match="name"):
        QuarryConfig(bloom_filters={name: parsed})


def test_too_many_filters_are_rejected_on_direct_construction():
    parsed = BloomFilter.from_bytes(build_filter(["a"]))
    with pytest.raises(ConfigurationError, match="at most 16"):
        QuarryConfig(bloom_filters={f"f{i}": parsed for i in range(17)})


def test_a_replaced_configuration_shares_the_frozen_filters(tmp_path):
    parsed = BloomFilter.from_bytes(build_filter(["a"]))
    config = QuarryConfig(bloom_filters={"x": parsed})
    variant = replace(config, quarry_rule_texts=("rule",))
    assert variant.bloom_filters is config.bloom_filters


# --- Review fixes: bounded on-disk read -------------------------------------------------


@pytest.fixture
def read_sizes(monkeypatch):
    """Record every size the loader asks ``os.read`` for."""

    sizes: list[int] = []
    real_read = os.read

    def spy(fd, size):
        sizes.append(size)
        return real_read(fd, size)

    monkeypatch.setattr(config_module.os, "read", spy)
    return sizes


def _cap(monkeypatch, limit):
    monkeypatch.setattr(config_module, "MAX_BLOOM_FILTER_BYTES", limit)
    monkeypatch.setattr(bloom_module, "MAX_BLOOM_FILTER_BYTES", limit)


def test_a_file_at_the_size_limit_loads(tmp_path, monkeypatch):
    data = build_filter(["a"])
    (tmp_path / "ok.blm").write_bytes(data)
    _cap(monkeypatch, len(data))
    assert (
        _load(tmp_path, {"file": "ok.blm"})
        .bloom_filters["individual_numbers"]
        .contains("a", "default_fnv_1a")
    )


def test_a_file_over_the_size_limit_is_refused_before_reading(tmp_path, monkeypatch, read_sizes):
    data = build_filter(["a"])
    (tmp_path / "ok.blm").write_bytes(data)
    _cap(monkeypatch, len(data) - 1)
    with pytest.raises(ConfigurationError, match="individual_numbers.*limit"):
        _load(tmp_path, {"file": "ok.blm"})
    assert read_sizes == []


def test_a_small_file_is_read_without_a_limit_sized_buffer(tmp_path, read_sizes):
    data = build_filter(["a"])
    (tmp_path / "ok.blm").write_bytes(data)
    _load(tmp_path, {"file": "ok.blm"})
    assert read_sizes and max(read_sizes) <= len(data) + 1


def test_a_file_that_grows_after_the_size_check_is_refused(tmp_path, monkeypatch, read_sizes):
    data = build_filter(["a"])
    path = tmp_path / "ok.blm"
    path.write_bytes(data)
    real_fstat = os.fstat

    def fstat_then_grow(fd):
        result = real_fstat(fd)
        with open(path, "ab") as handle:
            handle.write(bytes(4096))
        return result

    monkeypatch.setattr(config_module.os, "fstat", fstat_then_grow)
    with pytest.raises(ConfigurationError, match="individual_numbers.*changed"):
        _load(tmp_path, {"file": "ok.blm"})
    assert sum(read_sizes) <= 2 * (len(data) + 1)
    assert max(read_sizes) <= len(data) + 1


@pytest.mark.parametrize("reads", ["short", "failing"])
def test_a_filter_file_is_read_whole_and_always_closed(tmp_path, monkeypatch, reads):
    data = build_filter(["a"])
    (tmp_path / "ok.blm").write_bytes(data)
    real_open, real_read, real_close = os.open, os.read, os.close
    opened, closed = [], []

    def spy_open(path, flags, *args):
        opened.append(real_open(path, flags, *args))
        return opened[-1]

    def bounded_read(fd, size):
        if reads == "failing":
            raise OSError(errno.EIO, "synthetic read error")
        return real_read(fd, min(size, 4))  # a regular file may return fewer bytes

    def spy_close(fd):
        closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(config_module.os, "open", spy_open)
    monkeypatch.setattr(config_module.os, "read", bounded_read)
    monkeypatch.setattr(config_module.os, "close", spy_close)
    try:
        if reads == "failing":
            with pytest.raises(ConfigurationError, match="individual_numbers.*unreadable"):
                _load(tmp_path, {"file": "ok.blm"})
        else:
            loaded = _load(tmp_path, {"file": "ok.blm"}).bloom_filters["individual_numbers"]
            assert loaded.sha256 == hashlib.sha256(data).hexdigest()
    finally:
        for fd in set(opened) - set(closed):
            real_close(fd)
    assert opened and closed == opened


def test_a_directory_is_not_read_as_a_filter(tmp_path, read_sizes):
    (tmp_path / "filters").mkdir()
    with pytest.raises(ConfigurationError, match="individual_numbers"):
        _load(tmp_path, {"file": "filters"})
    assert read_sizes == []


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes need POSIX")
def test_a_named_pipe_is_refused_without_blocking(tmp_path, read_sizes):
    os.mkfifo(tmp_path / "pipe.blm")
    with pytest.raises(ConfigurationError, match="individual_numbers"):
        _load(tmp_path, {"file": "pipe.blm"})
    assert read_sizes == []


def test_an_empty_file_is_truncated(tmp_path):
    (tmp_path / "empty.blm").write_bytes(b"")
    with pytest.raises(ConfigurationError, match="individual_numbers.*truncated"):
        _load(tmp_path, {"file": "empty.blm"})


# --- Fix round 1 -------------------------------------------------------------------------


class _DeceptiveFilters(dict):
    """Reports a valid filter through ``items``/``len`` while its storage holds raw bytes."""

    def __init__(self, shown, stored):
        super().__init__(stored)
        self._shown = shown

    def items(self):
        return self._shown.items()

    def __len__(self):
        return len(self._shown)


def test_direct_construction_validates_the_stored_snapshot():
    parsed = BloomFilter.from_bytes(build_filter(["a"]))
    deceptive = _DeceptiveFilters({"x": parsed}, {"x": b"not a filter"})
    with pytest.raises(ConfigurationError, match="BloomFilter"):
        QuarryConfig(bloom_filters=deceptive)


def test_direct_construction_counts_the_stored_snapshot():
    parsed = BloomFilter.from_bytes(build_filter(["a"]))
    deceptive = _DeceptiveFilters({"x": parsed}, {f"f{i}": parsed for i in range(17)})
    with pytest.raises(ConfigurationError, match="at most 16"):
        QuarryConfig(bloom_filters=deceptive)


@pytest.mark.parametrize(
    "file",
    ["bad\x00name.blm", "~quarry-no-such-user-7f3a/numbers.blm", "~bad\x00user/filter.blm"],
    ids=["embedded-nul", "unknown-home", "nul-in-home"],
)
def test_an_unusable_file_path_is_a_named_configuration_error(tmp_path, file, read_sizes):
    with pytest.raises(ConfigurationError, match="individual_numbers"):
        _load(tmp_path, {"file": file})
    assert read_sizes == []


@pytest.mark.parametrize("file", ["C:numbers.blm", "\\numbers.blm", "/numbers.blm"])
def test_a_windows_path_anchored_outside_the_configuration_is_rejected(file):
    # Drive-relative and root-relative paths are not absolute, yet joining them to the
    # configuration directory would silently replace its drive or root.
    with pytest.raises(config_module._BloomFileError, match="relative"):
        config_module._anchor_bloom_filter_path(PureWindowsPath(file), PureWindowsPath("D:/cfg"))


@pytest.mark.parametrize(
    ("file", "expected"),
    [
        ("filters\\numbers.blm", "D:/cfg/filters/numbers.blm"),
        ("C:\\data\\numbers.blm", "C:/data/numbers.blm"),
        ("\\\\server\\share\\numbers.blm", "//server/share/numbers.blm"),
    ],
)
def test_a_windows_relative_or_fully_absolute_path_is_kept(file, expected):
    anchored = config_module._anchor_bloom_filter_path(
        PureWindowsPath(file), PureWindowsPath("D:/cfg")
    )
    assert anchored == PureWindowsPath(expected)
