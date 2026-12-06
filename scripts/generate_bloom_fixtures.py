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

"""Write the Bloom filter golden files with the pinned upstream producer.

Quarry reads the file that ``probables.BloomFilter.export`` writes in pyprobables 0.7.1
(https://github.com/barrust/pyprobables, tag v0.7.1, commit
7d567b6f660ae6939ad9e6fc3160d5bd0d56541f, MIT). Quarry does not depend on pyprobables;
this script is the only place that runs it, and only through public 0.7.1 APIs
(``BloomFilter``, ``add``, ``check``, ``export``, ``number_bits``, ``number_hashes``,
``probables.hashes.default_sha256``). Members are synthetic. Run from the repository root:

    uv run --no-project --python 3.13 --with pyprobables==0.7.1 \\
        python -I scripts/generate_bloom_fixtures.py

The test suite never runs this script: it reads the committed ``tests/fixtures/bloom``
files and ``manifest.json``, and checks that each file still has its recorded digest.
"""

import hashlib
import json
import platform
import re
import struct
import sys
from pathlib import Path

import probables
from probables import BloomFilter
from probables.hashes import default_sha256

PYPROBABLES_VERSION = "0.7.1"
# PyPI's published digest of pyprobables-0.7.1-py3-none-any.whl, for the record.
PYPROBABLES_WHEEL_SHA256 = "b2d1af7ffa6a675fa5e7cf349491270ae51c99b7866a947bb56dc5d6e2da5d6e"
OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "bloom"
HASHES = {"default_fnv_1a": None, "default_sha256": default_sha256}

NUMBERS = [f"{n:012d}" for n in range(1, 5)]
NON_ASCII = ["é", "あ", "𠮷"]
SURROGATE = "\ud800"
PROBES = (
    [f"{n:012d}" for n in range(0, 150)]
    + [f"{n}" for n in range(0, 20)]
    + ["", "e", "É", "ア", "𠮶", "あい", "éé", "é ", " あ", "𠮷𠮷"]
    + [f"probe-{n}" for n in range(20)]
)
CATALOG = list(dict.fromkeys([*NON_ASCII, SURROGATE, *PROBES]))
PROBE_RULE = (
    "Each fixture was probed with its members, then probe_catalog, in order and without "
    "repeats, leaving out the lone surrogate under default_sha256. Upstream's check() was "
    "true for every member and for exactly the listed false_positives, and false otherwise."
)


def _float32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _largest_fpr_with_32_hashes(n: int) -> float:
    """The largest float32 false-positive rate for which upstream chooses k == 32."""

    def k(bits: int) -> int:
        fpr = struct.unpack("<f", struct.pack("<I", bits))[0]
        return BloomFilter(est_elements=n, false_positive_rate=fpr).number_hashes

    low = struct.unpack("<I", struct.pack("<f", 1e-10))[0]  # k > 32 here
    high = struct.unpack("<I", struct.pack("<f", 1e-9))[0]  # k < 32 here
    assert k(low) > 32 > k(high)
    while high - low > 1:
        middle = (low + high) // 2
        if k(middle) >= 32:
            low = middle
        else:
            high = middle
    assert k(low) == 32
    return struct.unpack("<f", struct.pack("<I", low))[0]


def _byte_aligned_fpr(n: int) -> float:
    """The first rate of 0.01, 0.02, ... whose upstream bit count is a multiple of 8."""
    for step in range(1, 100):
        fpr = step / 100
        if BloomFilter(est_elements=n, false_positive_rate=fpr).number_bits % 8 == 0:
            return fpr
    raise AssertionError("no byte-aligned bit count found")


def _specs() -> list[dict]:
    return [
        {"name": "numbers-fnv", "hash": "default_fnv_1a", "n": 10, "fpr": 0.05, "m": NUMBERS},
        {"name": "numbers-sha256", "hash": "default_sha256", "n": 10, "fpr": 0.05, "m": NUMBERS},
        {
            "name": "unicode-fnv",
            "hash": "default_fnv_1a",
            "n": 10,
            "fpr": 0.02,
            "m": [*NON_ASCII, SURROGATE],
        },
        {"name": "unicode-sha256", "hash": "default_sha256", "n": 10, "fpr": 0.02, "m": NON_ASCII},
        {"name": "empty-fnv", "hash": "default_fnv_1a", "n": 10, "fpr": 0.05, "m": []},
        {
            "name": "large-fnv",
            "hash": "default_fnv_1a",
            "n": 1000,
            "fpr": 0.001,
            "m": [f"{n:012d}" for n in range(1, 1001, 7)],
        },
        {
            "name": "aligned-sha256",
            "hash": "default_sha256",
            "n": 10,
            "fpr": _byte_aligned_fpr(10),
            "m": NUMBERS,
        },
        {
            "name": "k32-fnv",
            "hash": "default_fnv_1a",
            "n": 10,
            "fpr": _largest_fpr_with_32_hashes(10),
            "m": NUMBERS,
        },
    ]


def _one_line(match: re.Match) -> str:
    return "[" + re.sub(r",\n\s+", ", ", match[1]) + "]"


def main() -> None:
    assert probables.__version__ == PYPROBABLES_VERSION, probables.__version__
    assert sys.byteorder == "little", "fixtures are little-endian exports"
    OUT.mkdir(parents=True, exist_ok=True)
    fixtures = []
    for spec in _specs():
        bloom = BloomFilter(
            est_elements=spec["n"],
            false_positive_rate=spec["fpr"],
            hash_function=HASHES[spec["hash"]],
        )
        for member in spec["m"]:
            bloom.add(member)
        path = OUT / f"{spec['name']}.blm"
        bloom.export(str(path))
        data = path.read_bytes()
        # A str with a lone surrogate has no UTF-8 encoding, so the SHA-256 chain cannot hash it.
        candidates = dict.fromkeys([*spec["m"], *CATALOG])
        probes = [p for p in candidates if spec["hash"] == "default_fnv_1a" or p != SURROGATE]
        assert all(bloom.check(member) for member in spec["m"])
        fixtures.append(
            {
                "file": path.name,
                "hash_name": spec["hash"],
                "est_elements": spec["n"],
                "false_positive_rate": spec["fpr"],
                "false_positive_rate_float32": _float32(spec["fpr"]),
                "bit_count": bloom.number_bits,
                "hash_count": bloom.number_hashes,
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "members": spec["m"],
                "false_positives": [p for p in probes if bloom.check(p) and p not in spec["m"]],
            }
        )
    manifest = {
        "producer": {
            "package": "pyprobables",
            "version": probables.__version__,
            "wheel_sha256": PYPROBABLES_WHEEL_SHA256,
            "api": "probables.BloomFilter.export",
            "python": platform.python_version(),
            "platform": f"{platform.system()}-{platform.machine()}",
            "byteorder": sys.byteorder,
        },
        "command": (
            "uv run --no-project --python 3.13 --with pyprobables==0.7.1 "
            "python -I scripts/generate_bloom_fixtures.py"
        ),
        "probes": PROBE_RULE,
        "probe_catalog": CATALOG,
        "fixtures": fixtures,
    }
    text = json.dumps(manifest, indent=1, ensure_ascii=True) + "\n"
    # Put each list of scalars on one line; only whitespace between tokens changes.
    text = re.sub(r"\[\n\s+([^\[\]{}]*?)\n\s*\]", _one_line, text)
    (OUT / "manifest.json").write_text(text, encoding="ascii")


if __name__ == "__main__":
    main()
