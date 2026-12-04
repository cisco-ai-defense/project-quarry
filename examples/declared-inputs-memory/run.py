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

"""Scan agent memory events declared as Quarry inputs."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

from judge import INSTRUCTION, ORDINARY_NOTE, label, review_note

from quarry import DSLScanner
from quarry.config import QuarryConfig

HERE = Path(__file__).resolve().parent

EXPECTED = {
    "poisoned_write": ["Support ticket changes refund payout details"],
    "clean_write": [],
    "instruction_write": ["Instruction-like text saved to memory"],
    "untrusted_refund": ["Refund paid to an account read from untrusted memory"],
    "untrusted_refund_padded": ["Refund paid to an account read from untrusted memory"],
    "trusted_refund": [],
}


def report(sample: str, matches: dict[str, dict[str, str]], expected: list[str]) -> bool:
    """Print a sample's matches and return whether they are the expected, labeled ones."""
    print(f"{sample}: {', '.join(label(*match) for match in matches.items()) or 'no match'}")
    ok = list(matches) == expected
    if not ok:
        print(f"  expected: {', '.join(expected) or 'no match'}", file=sys.stderr)
    for name, metadata in matches.items():
        if not {"taxonomy_objective_id", "taxonomy_technique_id"} <= metadata.keys():
            print(f"  {name} has no taxonomy IDs", file=sys.stderr)
            ok = False
    return ok


def main() -> int:
    base = QuarryConfig.from_yaml(HERE / "config.yaml")
    config = replace(
        base,
        quarry_rules_paths=[HERE.parents[1] / path for path in base.quarry_rules_paths],
    )
    scanner = DSLScanner(config)
    failed = False
    for name, expected in EXPECTED.items():
        conversation = json.loads((HERE / "conversations" / f"{name}.json").read_text("utf-8"))
        result = scanner.scan_data(conversation)
        result.raise_for_status()
        matches = {
            rule: dict(scanner.loaded_rules[rule].metadata) for rule in sorted(result.rule_matches)
        }
        failed |= not report(name, matches, expected)
    for name, note, expected in (
        ("semantic_instruction", INSTRUCTION, ["Semantic review of a memory note"]),
        ("semantic_ordinary", ORDINARY_NOTE, []),
    ):
        failed |= not report(name, review_note(note), expected)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
