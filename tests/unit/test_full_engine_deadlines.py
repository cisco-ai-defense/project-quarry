# Copyright 2026 Cisco Systems, Inc. and its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Scan deadlines bound configured model work and preserve incomplete verdicts."""

from __future__ import annotations

import asyncio
import math
import threading
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import replace
from types import SimpleNamespace

import pytest

import quarry.scanner as scanner_module
from quarry.cache import async_cache as async_cache_module
from quarry.config import QuarryConfig
from quarry.integrations import model_usage, rate_limiter
from quarry.integrations.model_inference import ModelInferenceBackend
from quarry.safety import timer
from quarry.safety.limits import SafetyLimits
from quarry.safety.timer import QuarryTimeoutError
from quarry.scanner import DSLScanner
from tests.unit.model_fakes import classification

_MODEL_RULE = (
    'rule "m" condition: any msg in user_messages where model_scan("pi", msg.content, 0.5, 1)'
)
_FAST_RULE = 'rule "fast" condition: len(user_messages) > 0'
_ATTACK = {"messages": [{"role": "user", "content": "attack"}]}


@pytest.mark.parametrize("stage", ["chat", "inputs"])
@pytest.mark.parametrize("api", ["sync", "async"])
@pytest.mark.parametrize("fail_on_timeout", [False, True])
def test_preflight_timeouts_preserve_zero_call_telemetry(monkeypatch, stage, api, fail_on_timeout):
    import quarry.scanner as scanner_module

    scanner = DSLScanner(
        QuarryConfig(
            config_version=2,
            quarry_rule_texts=(_FAST_RULE,),
            safety_limits=SafetyLimits(rule_timeout=None, fail_on_timeout=fail_on_timeout),
        )
    )
    failure = QuarryTimeoutError("controlled preflight timeout")

    def expire(*_args, **_kwargs):
        raise failure

    if stage == "chat":
        monkeypatch.setattr(scanner_module, "validate_conversation", expire)
    else:
        monkeypatch.setattr(type(scanner.input_registry), "prepare", expire)

    def scan():
        if api == "sync":
            return scanner.scan_data(_ATTACK)
        return asyncio.run(scanner.scan_data_async(_ATTACK))

    if fail_on_timeout:
        with pytest.raises(QuarryTimeoutError, match="controlled preflight timeout") as raised:
            scan()
        assert raised.value is failure
        result = raised.value.scan_result
        assert result is not None
        assert raised.value.result is result
    else:
        result = scan()

    assert result.completion_state == "incomplete"
    assert result.error_category == "timeout"
    assert result.rule_matches == []
    assert result.rule_timings is None
    assert result.model_usage == {"calls": 0, "records": [], "truncated": False}
    assert math.isfinite(result.scan_time) and result.scan_time >= 0


class _SlowAdapter:
    """A configured provider fake with a fixed delay."""

    def __init__(self, delay: float):
        self.delay = delay
        self.calls = 0

    async def classify_messages(self, _config, _messages, _tools, *, timeout=None):
        self.calls += 1
        await asyncio.sleep(self.delay)
        return classification(0.02, 0.98)


def _scanner(tmp_path, *rules, adapter: _SlowAdapter, limits: SafetyLimits, limiter=None):
    config = QuarryConfig.from_mapping(
        {
            "config_version": 2,
            "models": {
                "pi": {
                    "adapter": "fake",
                    "model": "test-classifier",
                    "classify": {"class_index": 1},
                }
            },
        },
        tmp_path,
        require_rules=False,
    )
    config = replace(config, quarry_rule_texts=tuple(rules))
    backend = ModelInferenceBackend(config, adapters={"fake": adapter}, rate_limiter=limiter)
    return DSLScanner(config, model_inference_backend=backend, limits=limits)


@pytest.mark.parametrize(
    ("limits", "delay", "deadline", "timed_out", "reached_the_model"),
    [
        pytest.param(SafetyLimits(rule_timeout=0.05), 0.5, None, True, True, id="rule-timeout"),
        pytest.param(SafetyLimits(rule_timeout=5.0), 0.1, None, False, True, id="within-timeout"),
        pytest.param(
            SafetyLimits(rule_timeout=10.0), 1.0, 0.05, True, True, id="deadline-caps-timeout"
        ),
        pytest.param(SafetyLimits(), 1.0, 0.0, True, False, id="expired-deadline-calls-nothing"),
    ],
)
def test_slow_model_work_is_bounded_by_rule_and_scan_deadlines(
    tmp_path, limits, delay, deadline, timed_out, reached_the_model, monkeypatch
) -> None:
    now = 1024.0
    armed = []
    finished = threading.Event()

    def clock():
        return now

    class AdmittedAsyncio:
        def __init__(self, kind):
            self.kind = kind

        def timeout(self, seconds):
            owner = timer.current_evaluation_deadline()
            if owner is None:
                # A cache-owned provider attempt clears the starter's rule
                # context while retaining the supplied finite timeout budget.
                assert self.kind == "provider" and len(armed) == 2
                assert {item[0] for item in armed} == {"rule", "wait"}
                owner = armed[0][3]
            assert owner is not None and seconds == owner.expires_at - now
            # Arm a real timer only after admission, so scheduler delay before
            # provider dispatch cannot invalidate the reached-provider assertion.
            native = asyncio.timeout(None)
            armed.append((self.kind, asyncio.get_running_loop(), native, owner))
            return native

        def __getattr__(self, name):
            return getattr(asyncio, name)

    monkeypatch.setattr(timer, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(model_usage, "monotonic", clock)
    monkeypatch.setattr(rate_limiter, "monotonic", clock)
    monkeypatch.setattr(scanner_module, "asyncio", AdmittedAsyncio("rule"))
    monkeypatch.setattr(model_usage, "asyncio", AdmittedAsyncio("provider"))
    monkeypatch.setattr(async_cache_module, "asyncio", AdmittedAsyncio("wait"))

    class Admitted(_SlowAdapter):
        async def classify_messages(self, _config, messages, _tools, *, timeout=None):
            nonlocal now
            self.calls += 1
            assert reached_the_model
            assert len(armed) == 3 and {item[0] for item in armed} == {"rule", "provider", "wait"}
            _, loop, native, owner = next(item for item in armed if item[0] == "rule")
            assert owner.error_message == (
                "Scan deadline exceeded" if deadline is not None else "Rule m timeout"
            )
            try:
                if timed_out:
                    assert self.delay > owner.expires_at - now
                    now = owner.expires_at
                    loop.call_soon_threadsafe(native.reschedule, loop.time())
                    await asyncio.Future()
                now += self.delay
                assert now < owner.expires_at
                await asyncio.sleep(0)
                return classification(0.02, 0.98)
            finally:
                finished.set()

    adapter = Admitted(delay)
    scanner = _scanner(tmp_path, _MODEL_RULE, adapter=adapter, limits=limits)

    result = asyncio.run(scanner.scan_data_async(_ATTACK, deadline_seconds=deadline))

    assert (result.timed_out_rules or []) == (["m"] if timed_out else [])
    assert result.rule_matches == ([] if timed_out else ["m"])
    assert bool(adapter.calls) is reached_the_model
    if reached_the_model:
        assert finished.wait(3)
    else:
        assert not armed and not finished.is_set()


@pytest.mark.parametrize(
    ("rule_timeout", "deadline_seconds"),
    [(120.0, 60.0), (60.0, None)],
    ids=["scan-deadline", "rule-deadline"],
)
def test_deadline_caps_model_request_timeout(
    tmp_path, rule_timeout, deadline_seconds, monkeypatch
) -> None:
    # The runtime represents deadlines as absolute floats. At this clock origin
    # subtracting the clock from a 60-second deadline rounds slightly above 60.
    clock_start = math.nextafter(500.1, math.inf)

    def clock():
        return clock_start

    monkeypatch.setattr(timer, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(model_usage, "monotonic", clock)
    monkeypatch.setattr(rate_limiter, "monotonic", clock)

    class TimeoutAdapter(_SlowAdapter):
        async def classify_messages(self, config, messages, tools, *, timeout=None):
            self.received_timeout = timeout
            return await super().classify_messages(config, messages, tools, timeout=timeout)

    adapter = TimeoutAdapter(0)
    scanner = _scanner(
        tmp_path,
        _MODEL_RULE,
        adapter=adapter,
        limits=SafetyLimits(rule_timeout=rule_timeout, inference_timeout=None),
    )
    result = asyncio.run(scanner.scan_data_async(_ATTACK, deadline_seconds=deadline_seconds))

    assert result.rule_matches == ["m"]
    assert adapter.calls == 1
    expected = (clock_start + 60.0) - clock_start
    assert adapter.received_timeout == expected


def test_a_local_rule_completes_while_a_model_rule_times_out(tmp_path) -> None:
    scanner = _scanner(
        tmp_path,
        _MODEL_RULE,
        _FAST_RULE,
        adapter=_SlowAdapter(0.5),
        limits=SafetyLimits(rule_timeout=0.05),
    )

    result = asyncio.run(scanner.scan_data_async(_ATTACK))

    assert result.rule_matches == ["fast"]
    assert result.timed_out_rules == ["m"]


def test_concurrent_scans_have_isolated_timeouts(tmp_path, monkeypatch) -> None:
    budget = 0.3
    start = 1024.0
    scan_name = ContextVar("timeout_test_scan", default=None)
    times = {"slow": start, "fast": start}
    rule_timers = {}

    def clock():
        return times.get(scan_name.get(), start)

    class ControlledAsyncio:
        def __init__(self, *, rule=False):
            self.rule = rule

        def timeout(self, seconds):
            assert seconds == (start + budget) - start
            native = asyncio.timeout(None)
            if self.rule:
                rule_timers[scan_name.get()] = (
                    asyncio.get_running_loop(),
                    native,
                    timer.current_evaluation_deadline(),
                )
            return native

        def __getattr__(self, name):
            return getattr(asyncio, name)

    # Keep all three budgets finite while excluding real admission latency.
    monkeypatch.setattr(timer, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(model_usage, "monotonic", clock)
    monkeypatch.setattr(rate_limiter, "monotonic", clock)
    monkeypatch.setattr(scanner_module, "asyncio", ControlledAsyncio(rule=True))
    monkeypatch.setattr(model_usage, "asyncio", ControlledAsyncio())
    monkeypatch.setattr(async_cache_module, "asyncio", ControlledAsyncio())

    async def run_both():
        host_loop = asyncio.get_running_loop()
        both_admitted, release_fast, slow_closed = (asyncio.Event() for _ in range(3))
        admitted = set()

        class Admitted(_SlowAdapter):
            async def classify_messages(self, _config, messages, _tools, *, timeout=None):
                assert asyncio.get_running_loop() is host_loop
                name = messages[0]["content"].split()[-1]
                assert name == scan_name.get() and name not in admitted
                assert timeout == (start + budget) - start
                admitted.add(name)
                if admitted == {"slow", "fast"}:
                    both_admitted.set()
                if name == "slow":
                    try:
                        await asyncio.Future()
                    finally:
                        slow_closed.set()
                await release_fast.wait()
                return classification(0.02, 0.98)

        scanner = _scanner(
            tmp_path, _MODEL_RULE, adapter=Admitted(0), limits=SafetyLimits(rule_timeout=budget)
        )

        async def scan(name):
            token = scan_name.set(name)
            try:
                return await scanner.scan_data_async(
                    {"messages": [{"role": "user", "content": f"attack {name}"}]}
                )
            finally:
                scan_name.reset(token)

        async with asyncio.timeout(10), asyncio.TaskGroup() as tasks:
            slow = tasks.create_task(scan("slow"))
            fast = tasks.create_task(scan("fast"))
            await both_admitted.wait()
            loop, native, deadline = rule_timers["slow"]
            assert deadline is not None and loop is not host_loop
            times["slow"] = deadline.expires_at
            loop.call_soon_threadsafe(native.reschedule, loop.time())
            await slow
            assert native.expired() and slow_closed.is_set() and not fast.done()
            release_fast.set()
        assert not rule_timers["fast"][1].expired()
        return slow.result(), fast.result()

    slow, fast = asyncio.run(run_both())

    assert (slow.rule_matches, slow.timed_out_rules) == ([], ["m"])
    assert (fast.rule_matches, fast.timed_out_rules) == (["m"], None)
    assert slow.model_usage["calls"] == fast.model_usage["calls"] == 1


@pytest.mark.parametrize("api", ["sync", "async"])
@pytest.mark.parametrize(
    "admitted_rule_timeout",
    [1024.0, 1023.9750000000001],
    indirect=True,
    ids=["baseline-clock", "rounded-deadline"],
)
def test_fail_on_timeout_raises_with_partial_telemetry(
    tmp_path, api, admitted_rule_timeout
) -> None:
    adapter_for_scan, assert_expired = admitted_rule_timeout
    adapter = adapter_for_scan()
    scanner = _scanner(
        tmp_path,
        _MODEL_RULE,
        adapter=adapter,
        limits=SafetyLimits(rule_timeout=0.05, fail_on_timeout=True),
    )

    with pytest.raises(QuarryTimeoutError, match="Rule m timeout") as exc_info:
        if api == "sync":
            scanner.scan_data(_ATTACK)
        else:
            asyncio.run(scanner.scan_data_async(_ATTACK))

    partial = exc_info.value.scan_result
    assert str(exc_info.value) == "Rule m timeout"
    assert adapter.calls == partial.model_usage["calls"] == 1
    assert partial.model_usage["records"] == [{"model": "pi", "operation": "classify", "calls": 1}]
    assert partial.rule_timings["m"] >= 0.0
    assert_expired()


def test_expired_scan_deadline_raises_with_zero_predispatch_usage(tmp_path) -> None:
    adapter = _SlowAdapter(0.5)
    scanner = _scanner(
        tmp_path,
        _MODEL_RULE,
        adapter=adapter,
        limits=SafetyLimits(rule_timeout=5.0, fail_on_timeout=True),
    )

    with pytest.raises(QuarryTimeoutError, match="Scan deadline exceeded") as exc_info:
        asyncio.run(scanner.scan_data_async(_ATTACK, deadline_seconds=0))

    assert adapter.calls == 0
    assert exc_info.value.scan_result.model_usage == {
        "calls": 0,
        "records": [],
        "truncated": False,
    }


class _BlockingLimiter:
    def __init__(self) -> None:
        self.waiting = asyncio.Event()

    @asynccontextmanager
    async def limit(self, _model):
        self.waiting.set()
        await asyncio.Future()
        yield 0.0


def test_timeout_while_waiting_for_limiter_records_no_adapter_attempt(tmp_path) -> None:
    adapter = _SlowAdapter(0.0)
    limiter = _BlockingLimiter()
    scanner = _scanner(
        tmp_path,
        _MODEL_RULE,
        adapter=adapter,
        limits=SafetyLimits(rule_timeout=0.05, fail_on_timeout=True),
        limiter=limiter,
    )

    with pytest.raises(QuarryTimeoutError, match="Rule m timeout") as exc_info:
        asyncio.run(scanner.scan_data_async(_ATTACK))

    assert limiter.waiting.is_set()
    assert adapter.calls == 0
    assert exc_info.value.scan_result.model_usage["calls"] == 0


@pytest.fixture
def admitted_rule_timeout(monkeypatch, request):
    """Expire a real asyncio timer after the provider has started."""
    clock_start = getattr(request, "param", 1024.0)
    now = clock_start
    armed = []
    finished = threading.Event()

    class AdmittedTimeouts:
        def __init__(self, kind):
            self.kind = kind

        def timeout(self, seconds):
            owner = timer.current_evaluation_deadline()
            if owner is None:
                assert self.kind == "provider"
                owner = next(item[3] for item in armed if item[0] == "rule")
            assert seconds == owner.expires_at - now
            assert seconds == (clock_start + 0.05) - clock_start
            # This case requires post-dispatch telemetry. Keep scheduling before
            # admission outside its synthetic clock, then expire a native timer.
            native = asyncio.timeout(None)
            armed.append((self.kind, asyncio.get_running_loop(), native, owner))
            return native

        def __getattr__(self, name):
            return getattr(asyncio, name)

    monkeypatch.setattr(timer, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(model_usage, "monotonic", lambda: now)
    monkeypatch.setattr(rate_limiter, "monotonic", lambda: now)
    monkeypatch.setattr(scanner_module, "asyncio", AdmittedTimeouts("rule"))
    monkeypatch.setattr(model_usage, "asyncio", AdmittedTimeouts("provider"))
    monkeypatch.setattr(async_cache_module, "asyncio", AdmittedTimeouts("wait"))

    class Admitted(_SlowAdapter):
        async def classify_messages(self, _config, messages, _tools, *, timeout=None):
            nonlocal now
            self.calls += 1
            assert {item[0] for item in armed} == {"rule", "wait", "provider"}
            _, loop, native, owner = next(item for item in armed if item[0] == "rule")
            assert owner.error_message == "Rule m timeout"
            now = owner.expires_at
            loop.call_soon_threadsafe(native.reschedule, loop.time())
            try:
                await asyncio.Future()
            finally:
                finished.set()

    def adapter_for_scan():
        nonlocal now
        now = clock_start
        armed.clear()
        finished.clear()
        return Admitted(0.5)

    def assert_expired():
        assert finished.wait(3)
        assert next(item[2] for item in armed if item[0] == "rule").expired()

    return adapter_for_scan, assert_expired


def test_file_and_batch_wrappers_keep_raised_timeout_telemetry(
    tmp_path, admitted_rule_timeout
) -> None:
    adapter_for_scan, assert_expired = admitted_rule_timeout
    conversation = tmp_path / "conversation.json"
    conversation.write_text('{"messages":[{"role":"user","content":"attack"}]}')

    file_adapter = adapter_for_scan()
    file_scanner = _scanner(
        tmp_path,
        _MODEL_RULE,
        adapter=file_adapter,
        limits=SafetyLimits(rule_timeout=0.05, fail_on_timeout=True),
    )
    file_result = file_scanner.scan_file(conversation)

    assert file_adapter.calls == file_result.model_usage["calls"] == 1
    assert file_result.rule_timings["m"] >= 0.0
    assert file_result.error == "Rule m timeout"
    assert_expired()

    batch_adapter = adapter_for_scan()
    batch_scanner = _scanner(
        tmp_path,
        _MODEL_RULE,
        adapter=batch_adapter,
        limits=SafetyLimits(rule_timeout=0.05, fail_on_timeout=True),
    )
    batch_result = batch_scanner.scan_batch_data([_ATTACK], tmp_path / "batch.json")

    assert batch_adapter.calls == batch_result.model_usage["calls"] == 1
    assert batch_result.rule_timings["m"] >= 0.0
    assert batch_result.evaluation_errors == {"conv_1": "Rule m timeout"}
    assert_expired()


@pytest.mark.parametrize(
    ("timeout", "reason"),
    [
        (0, "positive"),
        (-1, "positive"),
        (math.nan, "finite"),
        (math.inf, "finite"),
        (-math.inf, "finite"),
    ],
)
def test_a_rule_timeout_must_be_positive_and_finite(timeout, reason) -> None:
    with pytest.raises(ValueError, match=reason):
        SafetyLimits(rule_timeout=timeout)


def test_fail_on_timeout_raises_instead_of_reporting(tmp_path) -> None:
    scanner = _scanner(
        tmp_path,
        _MODEL_RULE,
        adapter=_SlowAdapter(0.5),
        limits=SafetyLimits(rule_timeout=0.05, fail_on_timeout=True),
    )

    with pytest.raises(QuarryTimeoutError):
        asyncio.run(scanner.scan_data_async(_ATTACK))
