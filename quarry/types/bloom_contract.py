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

"""What the rule engine knows about Bloom filters: hash names, the candidate bound and the
``bloom_hits`` atom key.

Pure values and string helpers with no Quarry imports, so the engine, policy loading and
reports can use them without the file reader in :mod:`quarry.types.bloom`.
"""

# Upstream pyprobables 0.7.1 built-in hash function names; the first is upstream's default.
DEFAULT_BLOOM_HASH = "default_fnv_1a"
BLOOM_HASH_NAMES = (DEFAULT_BLOOM_HASH, "default_sha256")
# Longest candidate a lookup accepts; FNV-1a costs k steps per code point.
MAX_BLOOM_CANDIDATE_CHARACTERS = 1024
# Largest distinct-hit threshold `bloom_hits_at_least` accepts.
MAX_BLOOM_THRESHOLD = 10_000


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
