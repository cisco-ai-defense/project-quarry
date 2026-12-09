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

"""Shared execution policy for direct model API calls."""

from __future__ import annotations

import asyncio
from asyncio import sleep as _sleep
from collections.abc import Awaitable, Callable, Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic
from typing import TypeVar

from quarry.async_runtime import call_host
from quarry.integrations.rate_limiter import LLMRateLimiter
from quarry.integrations.request_limits import owned_request_limit
from quarry.safety.timer import (
    QuarryTimeoutError,
    clamp_to_evaluation_deadline,
    current_evaluation_deadline,
)
from quarry.telemetry import ModelOperation, ModelUsageLedger
from quarry.types.exceptions import LLMError

T = TypeVar("T")


@dataclass(frozen=True)
class ModelPreparationFailure:
    """Carry an unsent payload failure outside provider retry/error normalization."""

    error: Exception


RETRYABLE_ERROR_CODES = frozenset(
    {
        "connection",
        "provider_unavailable",
        "rate_limit",
        "timeout",
    }
)

# How a retryable failure reads in the timeout that ends its retries.
_RETRIED_FAILURES = {
    "connection": "connection error",
    "provider_unavailable": "provider unavailable",
    "rate_limit": "rate limited",
    "timeout": "provider timeout",
}


@dataclass(slots=True)
class ModelRetryHistory:
    """Completed provider failures for one logical call."""

    failed_attempts: int = 0
    last_failure: str | None = None

    def record(self, code: str) -> None:
        self.failed_attempts += 1
        self.last_failure = code


class _ModelUsageTimeout(LLMError):
    """A logical-call deadline, not a provider attempt that should be retried."""


class ModelCallBudget:
    """Limit and account for provider attempts per public model alias."""

    def __init__(
        self,
        max_calls_per_alias: int | None,
        telemetry: ModelUsageLedger | None = None,
    ):
        if max_calls_per_alias is not None and (
            isinstance(max_calls_per_alias, bool)
            or not isinstance(max_calls_per_alias, int)
            or max_calls_per_alias < 1
        ):
            raise ValueError("max_calls_per_alias must be a positive integer")
        self.max_calls_per_alias = max_calls_per_alias
        self.calls_by_alias: dict[str, int] = {}
        self.telemetry = telemetry

    def check(self, alias: str) -> None:
        """Fail when ``alias`` has no attempt left, without reserving one."""

        if (
            self.max_calls_per_alias is not None
            and self.calls_by_alias.get(alias, 0) >= self.max_calls_per_alias
        ):
            raise owned_request_limit(
                LLMError(
                    f"Inference model '{alias}' reached its model-call limit "
                    f"(max_model_calls={self.max_calls_per_alias})",
                    {
                        "code": "model_call_limit",
                        "model": alias,
                        "max_model_calls": self.max_calls_per_alias,
                    },
                )
            )

    def consume(self, alias: str, operation: ModelOperation = "complete") -> None:
        """Reserve one provider attempt or fail before the adapter is called."""

        self.check(alias)
        self.calls_by_alias[alias] = self.calls_by_alias.get(alias, 0) + 1
        if self.telemetry is not None:
            self.telemetry.record(alias, operation)


_current_model_call_budget = ContextVar[ModelCallBudget | None](
    "quarry_model_call_budget", default=None
)


@contextmanager
def model_call_budget(
    max_calls_per_alias: int | None,
    telemetry: ModelUsageLedger | None = None,
) -> Generator[ModelCallBudget, None, None]:
    """Install one task-local cost and telemetry scope inherited by child tasks."""

    budget = ModelCallBudget(max_calls_per_alias, telemetry)
    token = _current_model_call_budget.set(budget)
    try:
        yield budget
    finally:
        _current_model_call_budget.reset(token)


def track_model_call() -> AbstractContextManager[None]:
    """Track pending attempts in the scan that owns the provider request."""
    budget = _current_model_call_budget.get()
    if budget is None or budget.telemetry is None:
        return nullcontext()
    return budget.telemetry.track_call()


class ModelUsage:
    """Rate-limit and retry one logical model call within its time budget."""

    def __init__(self, rate_limiter: LLMRateLimiter | None = None):
        self.rate_limiter = rate_limiter

    async def run(
        self,
        model: str,
        operation: Callable[[float | None], Awaitable[T]],
        *,
        budget_alias: str | None = None,
        operation_name: ModelOperation = "complete",
        timeout: float | None = None,
        retry_history: ModelRetryHistory | None = None,
        attempt_factory: Callable[[], Callable[[float | None], Awaitable[T]]] | None = None,
    ) -> T | ModelPreparationFailure:
        """Run sequential attempts until success, a final error, or timeout.

        The caller timeout and active rule deadline form one logical-call
        budget. Limiter queueing, provider attempts, and retry backoff all
        consume that budget. Without either limit, the call runs once.
        """

        history = retry_history if retry_history is not None else ModelRetryHistory()
        try:
            effective_timeout = clamp_to_evaluation_deadline(timeout)
        except QuarryTimeoutError as exc:
            owned_request_limit(exc)
            raise
        if effective_timeout is None:
            return await self._attempt(
                model,
                operation,
                deadline=None,
                budget_alias=budget_alias,
                operation_name=operation_name,
                retry_history=history,
                attempt_factory=attempt_factory,
            )

        active_evaluation = current_evaluation_deadline()
        deadline = monotonic() + effective_timeout
        evaluation_timeout_message = None
        if active_evaluation is not None and active_evaluation.expires_at <= deadline:
            deadline = active_evaluation.expires_at
            evaluation_timeout_message = active_evaluation.error_message
        # Public errors name the configured alias, not the provider model.
        name = budget_alias or model

        while True:
            remaining = self._remaining(
                deadline,
                name,
                evaluation_timeout_message,
                history.last_failure,
                history.failed_attempts,
            )
            attempt_timeout = asyncio.timeout(remaining)
            try:
                async with attempt_timeout:
                    result = await self._attempt(
                        model,
                        operation,
                        deadline=deadline,
                        budget_alias=budget_alias,
                        operation_name=operation_name,
                        evaluation_timeout_message=evaluation_timeout_message,
                        retry_history=history,
                        attempt_factory=attempt_factory,
                    )
                    if isinstance(result, ModelPreparationFailure):
                        return result
                    # Host callbacks may finish without yielding to the timeout task.
                    # Include adapter work and limiter cleanup before accepting success.
                    self._remaining(
                        deadline,
                        name,
                        evaluation_timeout_message,
                        history.last_failure,
                        history.failed_attempts,
                    )
                    return result
            except TimeoutError as exc:
                # Preserve the scanner's error type when this inner timer is
                # enforcing the same rule deadline.
                if attempt_timeout.expired():
                    raise self._budget_error(
                        name,
                        evaluation_timeout_message,
                        history.last_failure,
                        history.failed_attempts,
                    ) from exc
                raise
            except _ModelUsageTimeout:
                raise
            except LLMError as exc:
                code = exc.details.get("code")
                if code not in RETRYABLE_ERROR_CODES:
                    raise

                assert isinstance(code, str)
                history.record(code)
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise self._budget_error(
                        name,
                        evaluation_timeout_message,
                        history.last_failure,
                        history.failed_attempts,
                    ) from exc
                delay = min(0.25 * (2 ** min(history.failed_attempts - 1, 3)), 2.0)
                if delay >= remaining:
                    raise self._budget_error(
                        name,
                        evaluation_timeout_message,
                        history.last_failure,
                        history.failed_attempts,
                    ) from exc
                await _sleep(delay)

    async def _attempt(
        self,
        model: str,
        operation: Callable[[float | None], Awaitable[T]],
        *,
        deadline: float | None,
        budget_alias: str | None,
        operation_name: ModelOperation = "complete",
        evaluation_timeout_message: str | None = None,
        retry_history: ModelRetryHistory | None = None,
        attempt_factory: Callable[[], Callable[[float | None], Awaitable[T]]] | None = None,
    ) -> T | ModelPreparationFailure:
        """Acquire one limiter ticket and invoke one physical attempt."""

        async def invoke() -> T | ModelPreparationFailure:
            remaining = None
            if deadline is not None:
                history = retry_history if retry_history is not None else ModelRetryHistory()
                remaining = self._remaining(
                    deadline,
                    budget_alias or model,
                    evaluation_timeout_message,
                    history.last_failure,
                    history.failed_attempts,
                )
            budget = _current_model_call_budget.get()
            if budget is not None:
                budget.check(budget_alias or model)
            attempt = operation
            if attempt_factory is not None:
                try:
                    attempt = attempt_factory()
                except Exception as error:
                    return ModelPreparationFailure(error)
                # A synchronous payload factory can use the budget without yielding to
                # the timeout task. Check again before charging or starting the adapter.
                if deadline is not None:
                    history = retry_history if retry_history is not None else ModelRetryHistory()
                    remaining = self._remaining(
                        deadline,
                        budget_alias or model,
                        evaluation_timeout_message,
                        history.last_failure,
                        history.failed_attempts,
                    )
            if budget is not None:
                budget.consume(budget_alias or model, operation_name)
            return await attempt(remaining)

        async def limited_attempt() -> T | ModelPreparationFailure:
            if self.rate_limiter is None:
                return await invoke()
            budget = _current_model_call_budget.get()
            if budget is not None:
                budget.check(budget_alias or model)
            async with self.rate_limiter.limit(model):
                return await invoke()

        return await call_host(limited_attempt)

    @staticmethod
    def _remaining(
        deadline: float,
        model: str,
        evaluation_timeout_message: str | None,
        last_failure: str | None = None,
        failed_attempts: int = 0,
    ) -> float:
        """Return positive budget remaining or raise the logical timeout."""

        remaining = deadline - monotonic()
        if remaining > 0:
            return remaining
        raise ModelUsage._budget_error(
            model, evaluation_timeout_message, last_failure, failed_attempts
        )

    @staticmethod
    def _budget_error(
        model: str,
        evaluation_timeout_message: str | None,
        last_failure: str | None = None,
        failed_attempts: int = 0,
    ) -> Exception:
        """Preserve rule-deadline ownership or return a model-call timeout."""

        if evaluation_timeout_message is not None:
            return owned_request_limit(QuarryTimeoutError(evaluation_timeout_message))
        return owned_request_limit(ModelUsage._timeout_error(model, last_failure, failed_attempts))

    @staticmethod
    def _timeout_error(
        model: str, last_failure: str | None = None, failed_attempts: int = 0
    ) -> LLMError:
        """Build the structured timeout shared by direct model integrations.

        When retries consume the deadline, the message names only the most recent completed
        failure. Earlier attempts may have failed differently, and an attempt still running
        when the deadline passes has no recorded reason.
        """

        if last_failure is not None:
            attempts = "attempt" if failed_attempts == 1 else "attempts"
            return _ModelUsageTimeout(
                f"Inference model '{model}' ran out of time after {failed_attempts} failed "
                f"{attempts}; last recorded failure: "
                f"{_RETRIED_FAILURES.get(last_failure, last_failure)}",
                {"code": "timeout", "model": model, "last_failure": last_failure},
            )
        return _ModelUsageTimeout(
            f"Inference model '{model}' timed out",
            {"code": "timeout", "model": model},
        )
