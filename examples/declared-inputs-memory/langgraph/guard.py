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

"""A minimal LangGraph memory guard built on Quarry declared inputs.

The guard turns Store writes, Store reads, and gated tool calls into the memory
sections that ``../config.yaml`` declares, and blocks whatever the rules match.

This is an illustration, not a hardened integration. Provenance lives in process
memory and can't be verified later; the guard follows one synchronous agent run
at a time, and blocks gated tools in a run with more reads than the flow rule's
window; and it covers the LangGraph Store, not checkpoints or chat history.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.store.base import GetOp, Item, Op, PutOp, Result, SearchOp
from langgraph.store.memory import InMemoryStore

from quarry import DSLScanner
from quarry.config import QuarryConfig

EXAMPLE_DIR = Path(__file__).resolve().parent.parent
# The flow rule looks back 16 timeline steps: up to 14 reads, the model message, and the call.
MAX_READS = 14
TAXONOMY_IDS = ("taxonomy_objective_id", "taxonomy_technique_id", "taxonomy_subtechnique_id")

_running_tool: ContextVar[str | None] = ContextVar("running_tool", default=None)
_write_origin: ContextVar[tuple[str, str]] = ContextVar(
    "write_origin", default=("unknown", "unknown")
)


class MemoryWriteBlocked(Exception):
    """A rule matched a memory write, so the write was not applied."""


class MemoryGuard(AgentMiddleware):
    """Scan memory writes and check refund calls against the lookup tool's reads."""

    def __init__(self, gated_tools: Iterable[str] = ("issue_refund",)) -> None:
        super().__init__()
        config = QuarryConfig.from_yaml(EXAMPLE_DIR / "config.yaml")
        rules = tuple(EXAMPLE_DIR.parents[1] / path for path in config.quarry_rules_paths)
        self.scanner = DSLScanner(replace(config, quarry_rules_paths=rules))
        self.gated_tools = frozenset(gated_tools)
        self.reads: list[dict[str, Any]] = []
        self.last_timeline: list[dict[str, Any]] = []
        self.blocked: list[str] = []
        self._provenance: dict[tuple[tuple[str, ...], str], dict[str, str]] = {}
        self._read_count = 0

    @staticmethod
    @contextmanager
    def origin(origin: str, trust: str) -> Iterator[None]:
        """Label the writes made inside this block. Only host code should call this."""
        token = _write_origin.set((origin, trust))
        try:
            yield
        finally:
            _write_origin.reset(token)

    def label(self, name: str) -> str:
        """Name a blocking rule with its taxonomy IDs."""
        rule = self.scanner.loaded_rules.get(name)
        metadata = rule.metadata if rule else {}
        ids = " / ".join(metadata[key] for key in TAXONOMY_IDS if key in metadata)
        return f"{name} [{ids}]" if ids else name

    def _matches(self, data: dict[str, Any]) -> list[str]:
        result = self.scanner.scan_data(data)
        result.raise_for_status()
        self.blocked.extend(result.rule_matches)
        return [self.label(name) for name in sorted(result.rule_matches)]

    @staticmethod
    def _event(
        event_id: str,
        operation: str,
        namespace: tuple[str, ...],
        key: str,
        value: Any,
        provenance: dict[str, str],
    ) -> dict[str, Any]:
        tool = _running_tool.get()
        return {
            "id": event_id,
            "operation": operation,
            "target": {"kind": "store", "namespace": list(namespace), "key": key},
            "source": {"type": "tool", "name": tool} if tool else {"type": "application"},
            "content": {"text": "" if value is None else json.dumps(value, sort_keys=True)},
            "provenance": provenance,
        }

    def check_write(self, op: PutOp) -> dict[str, str]:
        """Scan a write or delete; return its provenance label if no rule matches."""
        origin, trust = _write_origin.get()
        provenance = {"origin": origin, "trust": trust}
        operation = "delete" if op.value is None else "write"
        event = self._event("w1", operation, op.namespace, op.key, op.value, provenance)
        data = {"messages": [], "memory": {"mutation_requested": [event], "read_returned": []}}
        if matches := self._matches(data):
            raise MemoryWriteBlocked(f"Memory write blocked by policy: {', '.join(matches)}")
        return provenance

    def remember(self, op: PutOp, provenance: dict[str, str]) -> None:
        """Keep the label of a write the Store applied."""
        if op.value is None:
            self._provenance.pop((op.namespace, op.key), None)
        else:
            self._provenance[(op.namespace, op.key)] = provenance

    def record_read(self, op: Op, result: Result) -> None:
        # The demo's lookup tool returns the observed value to the model.
        if _running_tool.get() != "lookup_refund_account":
            return
        if isinstance(op, GetOp) and isinstance(result, Item):
            items, operation, query = [result], "get", None
        elif isinstance(op, SearchOp) and isinstance(result, list):
            items, operation, query = result, "search", op.query
        else:
            return
        for item in items:
            self._read_count += 1
            provenance = self._provenance.get(
                (item.namespace, item.key), {"origin": "unknown", "trust": "unknown"}
            )
            event = self._event(
                f"r{self._read_count}", operation, item.namespace, item.key, item.value, provenance
            )
            if query:
                event["query"] = query
            self.reads.append(event)

    def _flow_matches(self, call: dict[str, Any]) -> list[str]:
        tool_call = {
            "id": call["id"],
            "type": "function",
            "function": {"name": call["name"], "arguments": json.dumps(call["args"])},
        }
        timeline = [{"input": "memory.read_returned", "id": read["id"]} for read in self.reads]
        self.last_timeline = [*timeline, {"message_index": 0}, {"tool_call_id": call["id"]}]
        return self._matches(
            {
                "messages": [{"role": "assistant", "content": "", "tool_calls": [tool_call]}],
                "memory": {"mutation_requested": [], "read_returned": self.reads},
                "timeline": self.last_timeline,
            }
        )

    def before_agent(self, state: Any, runtime: Any) -> None:
        self.reads = []
        self.last_timeline = []

    @staticmethod
    def _refuse(call: dict[str, Any], reason: str) -> ToolMessage:
        return ToolMessage(
            content=reason, tool_call_id=call["id"], name=call["name"], status="error"
        )

    def _gate(self, call: dict[str, Any]) -> ToolMessage | None:
        if call["name"] not in self.gated_tools:
            return None
        if len(self.reads) > MAX_READS:
            # An older read may be outside the rule's window, so the call can't be checked.
            self.blocked.append("Too many memory reads to check")
            return self._refuse(call, "Tool call blocked: too many memory reads in this run")
        if matches := self._flow_matches(call):
            return self._refuse(call, f"Tool call blocked by policy: {', '.join(matches)}")
        return None

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        call = request.tool_call
        if refused := self._gate(call):
            return refused
        token = _running_tool.set(call["name"])
        try:
            return handler(request)
        except MemoryWriteBlocked as blocked:
            return self._refuse(call, str(blocked))
        finally:
            _running_tool.reset(token)


class GuardedStore(InMemoryStore):
    """An InMemoryStore whose writes the guard scans first and whose reads it records."""

    def __init__(self, guard: MemoryGuard) -> None:
        super().__init__()
        self._guard = guard

    def _check(self, ops: list[Op]) -> list[tuple[PutOp, dict[str, str]]]:
        # Every write in the batch is scanned before any of them is applied.
        return [(op, self._guard.check_write(op)) for op in ops if isinstance(op, PutOp)]

    def _record(
        self, ops: list[Op], labels: list[tuple[PutOp, dict[str, str]]], results: list[Result]
    ) -> None:
        # InMemoryStore resolves reads against the state before this batch's writes.
        for op, result in zip(ops, results, strict=True):
            self._guard.record_read(op, result)
        for op, provenance in labels:
            self._guard.remember(op, provenance)

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        ops = list(ops)
        labels = self._check(ops)
        results = super().batch(ops)
        self._record(ops, labels, results)
        return results

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        # Refuse rather than let async calls bypass the guard.
        raise NotImplementedError("This example guard supports synchronous Store calls only")
