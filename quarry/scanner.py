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

"""Scanner engine."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from itertools import islice
from pathlib import Path
from time import monotonic
from types import MappingProxyType
from typing import Any, NamedTuple, NoReturn

import orjson

from quarry.async_runtime import call_host_sync, run_engine, run_sync
from quarry.cache.async_cache import (
    cache_retention,
    current_scan,
    result_cache,
    retain_scan,
    scan_scope,
)
from quarry.cache.keys import input_key, object_identity
from quarry.cache.regex_cache import regex_cache
from quarry.config import QuarryConfig
from quarry.core.logging import get_app_logger
from quarry.dsl.composition import label_called_rule_artifact, link_public_rule_calls
from quarry.dsl.functions import (
    capability_tags,
    intent_baseline,
    llm_chunk_reduce,
    llm_complete,
    llm_input_tokens,
    llm_score,
    model_scan,
    model_score,
    off_topic,
    topic_drift,
    unrequested_action,
)
from quarry.dsl.parser import DSLParser
from quarry.engine.atoms import Cost
from quarry.engine.compiler import compile_rule
from quarry.engine.contracts import CompiledRuleArtifact, ScanRecord
from quarry.engine.decision import artifact_parts, reads_all
from quarry.engine.events import EvaluationInput, build_evaluation_input
from quarry.engine.executor import evaluate_async
from quarry.engine.extension_surfaces import EVENT_SURFACES, INPUT_TEXTS, STATIC_SURFACES
from quarry.engine.flow_requirements import (
    clock_feeds_settled,
    cross_source_flow_has_candidates,
    flows_settled,
)
from quarry.engine.local_work import (
    current_local_work,
    ensure_local_work_authoritative,
    local_work_scope,
    measured_local_work,
)
from quarry.engine.matchers import MISSING, truth
from quarry.engine.matchers import compare as _compare
from quarry.engine.oracle import Grounded
from quarry.engine.pattern_checks import PatternCheck, required_pattern_checks
from quarry.engine.witness import (
    MAX_JUDGE_REASONS,
    DeferredValueEvidence,
    ModelResultEvidence,
    build_evidence,
)
from quarry.input_registry import InputRegistry, MissingInputState
from quarry.inputs import InputAdapter, load_input_adapters
from quarry.integrations.collection import evaluate_collect_plan
from quarry.integrations.model_expression import (
    ModelExpressionTrace,
    build_model_result_evidence,
    evaluate_model_expression,
    evaluate_scoped_model_expression,
    scoped_model_expression,
)
from quarry.integrations.model_head_plan import (
    capture_head_plan,
    head_event,
    head_frame,
    legacy_head_input,
    resume_head_plan,
)
from quarry.integrations.model_usage import model_call_budget
from quarry.integrations.rate_limiter import LLMRateLimiter
from quarry.integrations.resources import (
    ResourceManager,
    ResourcePreparationError,
    requirements_from_artifact,
)
from quarry.integrations.rule_scope import _rule_scope
from quarry.language.runtime import (
    rejected_call_guidance,
    suggest_function_names,
    surface_names,
    token_spellings,
)
from quarry.rule_versioning import check_rule_compatibility
from quarry.safety.limits import SafetyLimits, json_size
from quarry.safety.local_match_work import LocalMatchWorkError, LocalMatchWorkSession
from quarry.safety.local_work_reporting import aggregate_local_match_work
from quarry.safety.regex_backend import RE2_REGEX, Re2RegexBackend
from quarry.safety.timer import (
    QuarryTimeoutError,
    current_evaluation_deadline,
    evaluation_deadline,
    evidence_deadline,
    raise_if_evaluation_expired,
    remaining_evaluation_time,
    scan_deadline,
)
from quarry.safety.validator import (
    RuleValidator,
    Severity,
    _validate_json_tree,
    validate_conversation,
    validate_conversation_top_level,
)
from quarry.telemetry import ModelUsageLedger, add_durations, elapsed_seconds, merge_model_usage
from quarry.types.candidates import CandidateLimitError
from quarry.types.context import ScanContext, preflight_conversation_total_size
from quarry.types.dsl import FunctionCall, ModelCall, walk_condition_nodes
from quarry.types.exceptions import (
    CandidateInvalidOutputError,
    CandidatePartialReadError,
    CandidateProviderError,
    ConfigurationError,
    ConversationValidationError,
    EvaluationError,
    EvaluationTimeoutError,
    ExternalSpanInvalidOutputError,
    ExternalSpanPartialReadError,
    ExternalSpanProviderError,
    InvalidInputError,
    LLMError,
    LocalTokenizerInvalidOutputError,
    LocalTokenizerLimitError,
    LocalTokenizerUnavailableError,
    ModelError,
    ResourceError,
    RuleCompatibilityError,
    RuleLoadError,
    RuleValidationError,
)
from quarry.types.external_spans import ExternalSpanLimitError
from quarry.types.failures import ScanFailureCategory, _category_from_metadata
from quarry.types.messages import (
    Message,
    Messages,
    ToolCall,
    ToolCallTypeRegistry,
    UnreadableMessage,
)
from quarry.types.origins import SourceText
from quarry.types.parameters import ParameterValue
from quarry.types.rules import DSLRule, ExplainLevel, ScanResult
from quarry.types.text_resources import TextRef

from .integrations.read_operations import model_field_input
from .integrations.read_results import (
    collect_read_reports,
    record_result_scope,
    record_scan_scope,
    transfer_result_scope,
)
from .integrations.read_usage import (
    grounding_read_observer,
    new_read_scope,
    read_usage_scope,
    resume_read_usage,
    retain_read_usage,
)

logger = get_app_logger()


class _DeferredEvidence:
    """One-shot evidence work with an explicitly releasable scan-response lease."""

    def __init__(
        self,
        finish: Callable[[ScanResult], Awaitable[ScanResult]],
        close: Callable[[], None],
    ) -> None:
        self._finish: Callable[[ScanResult], Awaitable[ScanResult]] | None = finish
        self._close: Callable[[], None] | None = close

    def close(self) -> None:
        self._finish = None
        close, self._close = self._close, None
        if close is not None:
            close()

    async def __call__(self, result: ScanResult) -> ScanResult:
        finish, self._finish = self._finish, None
        if finish is None:
            raise RuntimeError("Deferred evidence has already finished or been closed")
        try:
            finished = await finish(result)
            transfer_result_scope(result, finished)
            return finished
        finally:
            self.close()
            del finish, self


def _value_event_origin(event) -> dict[str, Any]:
    """Bounded coordinate metadata for one child witness, without reading guarded text."""
    source = event.source
    origin: dict[str, Any] = {
        "position": event.position,
        "kind": event.kind.value,
        "message_index": source.message_index,
    }
    if isinstance(source, ToolCall):
        origin["call_index"] = source._call_index
        return origin
    if isinstance(source, UnreadableMessage):
        origin["opaque"] = True
        return origin
    if not isinstance(source, Message):
        return origin
    ranges = []
    parts = []
    unmapped = False
    truncated = False
    for segment in source._provenance_steps():
        if segment is None:
            continue
        unmapped |= not segment.sources
        for ref in segment.sources:
            item = ref.to_dict()
            if item not in ranges:
                ranges.append(item)
            if len(ranges) == 32:
                truncated = True
                break
        for ref in segment.parts:
            item = ref.to_dict()
            if item not in parts:
                parts.append(item)
            if len(parts) == 32:
                truncated = True
                break
        if truncated:
            break
    origin.update(
        source_ranges=ranges,
        source_parts=parts,
        source_unmapped=True if unmapped else None if truncated else False,
        truncated=truncated,
    )
    return origin


def _failure_category(error: Exception) -> ScanFailureCategory:
    """Classify a caught exception by trusted Python type, never by its text or details."""
    error_type = type(error)
    if issubclass(error_type, QuarryTimeoutError | TimeoutError | EvaluationTimeoutError):
        return ScanFailureCategory.TIMEOUT
    if issubclass(error_type, ConversationValidationError | InvalidInputError):
        return ScanFailureCategory.INVALID_INPUT
    if issubclass(error_type, ExternalSpanPartialReadError | CandidatePartialReadError):
        return ScanFailureCategory.MODEL_PARTIAL_READ
    if issubclass(
        error_type,
        ExternalSpanInvalidOutputError
        | LocalTokenizerInvalidOutputError
        | CandidateInvalidOutputError,
    ):
        return ScanFailureCategory.MODEL_INVALID_OUTPUT
    if issubclass(
        error_type,
        ExternalSpanProviderError | LocalTokenizerUnavailableError | CandidateProviderError,
    ):
        return ScanFailureCategory.MODEL_PROVIDER
    if issubclass(
        error_type,
        ExternalSpanLimitError
        | CandidateLimitError
        | LocalMatchWorkError
        | LocalTokenizerLimitError,
    ):
        return ScanFailureCategory.EVALUATION_LIMIT
    if issubclass(error_type, LLMError | ModelError):
        return ScanFailureCategory.MODEL
    if issubclass(error_type, ResourceError | ResourcePreparationError):
        return ScanFailureCategory.RESOURCE
    if issubclass(error_type, EvaluationError):
        return ScanFailureCategory.EVALUATION
    return ScanFailureCategory.UNKNOWN


def _raised_timeout_result(
    error: Exception,
    *,
    file_path: Path | None,
    scan_time: float,
) -> ScanResult | None:
    """Project safe partial telemetry from a raised scan timeout into wrapper semantics."""

    if not isinstance(error, QuarryTimeoutError) or error.scan_result is None:
        return None
    partial = error.scan_result
    return ScanResult(
        file_path=file_path,
        rule_matches=[],
        scan_time=scan_time,
        error=str(error),
        error_category=ScanFailureCategory.TIMEOUT,
        rule_timings=dict(sorted((partial.rule_timings or {}).items())) or None,
        model_usage=merge_model_usage([partial.model_usage]),
        local_match_work=partial.local_match_work,
    )


def _timeline_key(item: Any) -> tuple[str, int | str]:
    return (
        ("tool_call_id", item.id)
        if isinstance(item, ToolCall)
        else ("message_index", item.message_index)
    )


def _project_chunk_timeline(
    positions: Mapping[tuple[str, int | str], int],
    extensions: tuple[tuple[int, Any], ...],
    chunk: list[tuple[int, Any]],
) -> list[tuple[int, Any]] | None:
    """Keep the supplied order when a selected messages value is an ordered transcript view."""
    selected: list[tuple[int, Any]] = []
    previous = -1
    for _, item in chunk:
        position = positions.get(_timeline_key(item))
        if position is None or position <= previous:
            return None
        selected.append((position, item))
        previous = position
    ordered = sorted((*selected, *extensions), key=lambda entry: entry[0])
    return list(enumerate(item for _, item in ordered))


def _required_surfaces(artifact: CompiledRuleArtifact) -> set[str]:
    """Selectors whose presence or absence can affect a compiled verdict."""
    return set(artifact.read_surfaces)


@dataclass(frozen=True, slots=True)
class _InitialGeneration:
    """A fully prepared rule generation awaiting atomic publication .

    Loading builds this in full — parse, validate, link, resource-prepare, and DFA-compile —
    before any of it is published onto the scanner. A failure anywhere raises and the scanner
    keeps NO partial state, so a half-loaded ruleset can never be scanned against."""

    rules: dict[str, DSLRule]
    sources: dict[str, str]
    resource_manager: ResourceManager
    resource_requirements: dict[str, set[Any]]
    compiled_rules: dict[str, Any]


def _formula_note(artifact) -> str | None:
    """A short human hint about the matched shape, drawn from the compiled artifact's
    notes (e.g. ``"bounded flow within:1"``, ``"has static (boot-step) atoms"``). Returns
    the most specific flow/capture note if present, else the first note, else None."""
    notes = getattr(artifact, "notes", ()) or ()
    if not notes:
        return None
    for kw in ("flow", "capture"):
        for n in notes:
            if kw in n:
                return n
    return notes[0]


def _shape_note(artifact) -> str | None:
    """Return a flow or capture note for a rule that did not match."""
    for kw in ("flow", "capture"):
        for note in getattr(artifact, "notes", ()) or ():
            if kw in note:
                return note
    return None


class _UnknownFunctionGuidance(NamedTuple):
    """One answer to an unknown call: the message clause and its structured form."""

    hint: str
    details: dict[str, Any]


def _unknown_function_guidance(name: str) -> _UnknownFunctionGuidance:
    """Answer an unknown call from the catalog, preferring exactness over similarity.

    The catalog records the mistakes callers actually make (``messages()`` for the
    ``messages`` surface, ``first(x)`` for ``x[0]``), so a listed name is answered outright
    rather than guessed at. Returning an empty answer is deliberate: when nothing credible
    is known, a wrong suggestion costs the author more than no suggestion.

    A record is keyed by the rejected call name alone, so it is offered as an example to
    follow and never as the literal text to substitute: ``first(tool_calls)`` is the
    documented form, and an author who wrote ``first(messages)`` must end up with
    ``messages[0]``, not with the ``tool_calls[0]`` the table happens to spell. Handing over
    the pattern keeps the author's own collection and arguments intact, and it needs nothing
    per function, so a record added later is explained on the day it is written down."""
    rejections: list[dict[str, str]] = []
    for record in rejected_call_guidance(name):
        # An absent replacement key reads as "documented as rejected, with nothing to copy".
        rejection = {"documented_form": record["source_form"]}
        if record["replacement"] is not None:
            rejection["documented_replacement"] = record["replacement"]
        rejections.append(rejection)

    if rejections:
        examples = [item for item in rejections if "documented_replacement" in item]
        if examples:
            shown = "; ".join(
                f"'{item['documented_form']}' -> '{item['documented_replacement']}'"
                for item in examples
            )
            hint = (
                f". Quarry rejects that spelling. Documented example: {shown}. Apply that "
                "pattern to what this rule wrote, keeping its own operands; the example is "
                "not literal replacement text"
            )
        else:
            forms = " or ".join(f"'{item['documented_form']}'" for item in rejections)
            hint = (
                f". Quarry rejects {forms} by design and offers no direct replacement; "
                "see the language reference for the supported way to express this"
            )
        return _UnknownFunctionGuidance(hint, {"rejected_spellings": rejections})

    if name in token_spellings():
        return _UnknownFunctionGuidance(
            f". '{name}' is an operator keyword, not a function; use it without parentheses",
            {"operator_keyword": name},
        )

    suggestions = suggest_function_names(name)
    if suggestions:
        return _UnknownFunctionGuidance(
            ". Did you mean " + " or ".join(f"'{item}'" for item in suggestions) + "?",
            {"suggestions": list(suggestions)},
        )
    return _UnknownFunctionGuidance("", {})


class DSLScanner:
    """Main scanner for analyzing LLM conversations."""

    def __init__(
        self,
        config: QuarryConfig,
        recursive: bool = False,
        verbose: bool = False,
        limits: SafetyLimits | None = None,
        batch_mode: bool = False,
        model_inference_backend=None,
        tool_call_types: ToolCallTypeRegistry | None = None,
        llm_rate_limiter: LLMRateLimiter | None = None,
        _allow_parameters: bool = False,
        input_adapters: Mapping[str, InputAdapter] | None = None,
        _entry_rule: str | None = None,
        model_adapters: Mapping[str, Any] | None = None,
        pattern_checks: Mapping[str, PatternCheck] | None = None,
    ):
        """
        Initialize scanner with config.

        Args:
            config: QuarryConfig instance with rule paths and resources
            recursive: Recursively scan directories
            verbose: Enable verbose output
            limits: Safety limits configuration (overrides config if provided)
            batch_mode: Process JSON files as arrays of conversations
            tool_call_types: Optional mapping of tool call types for input normalization.
            model_inference_backend: Optional separately constructed model backend.
            llm_rate_limiter: Optional limiter shared across scanner instances.
            input_adapters: Named converters for native input formats.
            model_adapters: Trusted host model adapters, registered without loading modules.
            pattern_checks: Trusted synchronous predicates selected by literal pattern names.
        """
        self._initialize_execution(
            config,
            recursive=recursive,
            verbose=verbose,
            limits=limits,
            batch_mode=batch_mode,
            model_inference_backend=model_inference_backend,
            tool_call_types=tool_call_types,
            llm_rate_limiter=llm_rate_limiter,
            allow_parameters=_allow_parameters,
            model_adapters=model_adapters,
            pattern_checks=pattern_checks,
        )
        self.parser = DSLParser()
        self.input_adapters, declarations = load_input_adapters(
            self.config.adapters, self.config.inputs, input_adapters
        )
        self.input_registry = InputRegistry(declarations)
        self.validator = RuleValidator(self.input_registry.event_surfaces)

        if not self.config.quarry_rules_paths and not self.config.quarry_rule_texts:
            raise ConfigurationError(
                "Config must specify at least one Quarry rule path or rule text",
                {"paths": [], "rule_texts": []},
            )

        # build the ENTIRE generation (parse → validate → link → resource-prepare →
        # DFA-compile) before publishing any of it. A failure anywhere raises with the scanner
        # holding no partial state — a half-loaded ruleset can never be scanned against.
        self._publish_generation(self._build_initial_generation(entry_rule=_entry_rule))

    def _initialize_execution(
        self,
        config: QuarryConfig,
        *,
        recursive: bool,
        verbose: bool,
        limits: SafetyLimits | None,
        batch_mode: bool,
        model_inference_backend,
        tool_call_types: ToolCallTypeRegistry | None,
        llm_rate_limiter: LLMRateLimiter | None,
        allow_parameters: bool,
        model_adapters: Mapping[str, Any] | None = None,
        pattern_checks: Mapping[str, PatternCheck] | None = None,
    ) -> None:
        """Initialize state shared by source compilation and compiled-policy loading."""

        self.recursive = recursive
        self.pattern_backend = (
            RE2_REGEX if pattern_checks is None else Re2RegexBackend(pattern_checks=pattern_checks)
        )
        self.verbose = verbose
        self.batch_mode = batch_mode
        validated_call_types = Messages.validate_tool_call_types(tool_call_types)
        self.tool_call_types: ToolCallTypeRegistry = MappingProxyType(validated_call_types)
        if model_inference_backend is not None and model_adapters is not None:
            raise ValueError("model_adapters and model_inference_backend are mutually exclusive")
        self.model_adapters = (
            None if model_adapters is None else MappingProxyType(dict(model_adapters))
        )
        self.model_inference_backend = model_inference_backend
        self._allow_parameters = allow_parameters
        self.llm_rate_limiter = llm_rate_limiter
        # Version 1 assigns a separate timeout to rules that call external services.
        self._external_rule_cache: dict[str, bool] = {}

        self.config = config
        self.limits = limits or self.config.get_safety_limits()

    def _publish_generation(self, generation: _InitialGeneration) -> None:
        """Publish one fully prepared generation after every preparation step succeeds."""

        self.loaded_rules = generation.rules
        self._rule_sources = generation.sources
        self.resource_manager = generation.resource_manager
        self.resource_requirements = generation.resource_requirements
        self.compiled_rules = generation.compiled_rules

        if self.verbose and self.loaded_rules:
            logger.info(
                f"[STATUS] Loaded {len(self.loaded_rules)} rules: {list[str](self.loaded_rules.keys())}"
            )

    @classmethod
    def _from_compiled_policy(
        cls,
        config: QuarryConfig,
        *,
        rule: DSLRule,
        artifact: CompiledRuleArtifact,
        resource_requirements: dict[str, set[Any]],
        model_inference_backend=None,
        llm_rate_limiter: LLMRateLimiter | None = None,
        input_adapters: Mapping[str, InputAdapter] | None = None,
        pattern_checks: Mapping[str, PatternCheck] | None = None,
    ) -> "DSLScanner":
        """Build an execution-only scanner without constructing a parser or compiler."""

        scanner = cls.__new__(cls)
        scanner._initialize_execution(
            config,
            recursive=False,
            verbose=False,
            limits=None,
            batch_mode=False,
            model_inference_backend=model_inference_backend,
            tool_call_types=None,
            llm_rate_limiter=llm_rate_limiter,
            allow_parameters=True,
            pattern_checks=pattern_checks,
        )
        scanner.input_adapters, declarations = load_input_adapters(
            config.adapters, config.inputs, input_adapters
        )
        scanner.input_registry = InputRegistry(declarations)
        scanner._require_pattern_checks(
            required_pattern_checks(artifact), rule.name, "compiled-policy"
        )
        if config.local_match_work is not None:
            config.local_match_work.validate_rules((rule.name,))
        resource_manager = ResourceManager(
            config,
            model_inference_backend=model_inference_backend,
            llm_rate_limiter=llm_rate_limiter,
        )
        requirements = {name: set(values) for name, values in resource_requirements.items()}
        resource_manager.requires_model_inference = bool(requirements.get("llm_models"))
        resource_manager.load_required_resources(requirements)
        scanner._publish_generation(
            _InitialGeneration(
                rules={rule.name: rule},
                sources={rule.name: "compiled-policy"},
                resource_manager=resource_manager,
                resource_requirements=requirements,
                compiled_rules={rule.name: artifact},
            )
        )
        return scanner

    def _build_initial_generation(self, *, entry_rule: str | None = None) -> _InitialGeneration:
        """Build and prepare a complete rule generation before publishing it ."""
        rule_files = self._discover_rule_files() if self.config.quarry_rules_paths else []
        parsed_rules = [
            (rule, str(path)) for path in rule_files for rule in self._parse_rule_file(path)
        ]

        for i, rule_text in enumerate(self.config.quarry_rule_texts):
            source = f"inline:{i}"
            parsed_rules.extend((rule, source) for rule in self._parse_rule_text(rule_text, source))

        for rule, source in parsed_rules:
            self.input_registry.rewrite_rule(rule)
            if entry_rule is None:
                self._require_rule_pattern_checks(rule, source)

        # Reject a duplicate rule name across files up front: silently overwriting would make
        # which rule "wins" depend on load order (fail closed for deterministic loading).
        discovered_sources: dict[str, str] = {}
        for rule, source in parsed_rules:
            first_source = discovered_sources.get(rule.name)
            if first_source is not None:
                raise RuleValidationError(
                    f"Duplicate rule name '{rule.name}' in {source}; "
                    f"already defined in {first_source}",
                    {
                        "rule_name": rule.name,
                        "first_source": first_source,
                        "duplicate_source": source,
                        "error_type": "duplicate_rule_name",
                    },
                )
            discovered_sources[rule.name] = source

        compatibility_issues = [
            issue
            for rule, source in parsed_rules
            if (issue := check_rule_compatibility(rule, source=source)) is not None
        ]
        if compatibility_issues:
            # Every explicit requirement is checked before provider/resource construction
            # and before an execution profile can exclude a rule. One bad declaration makes
            # the candidate generation inadmissible; no compatible subset is published.
            raise RuleCompatibilityError(
                compatibility_issues[0].running_version,
                compatibility_issues,
            )

        if self.config.local_match_work is not None:
            self.config.local_match_work.validate_rules(
                tuple(rule.name for rule, _ in parsed_rules)
            )

        adapter_kwargs: dict[str, Any] = (
            {"model_adapters": self.model_adapters} if self.model_adapters is not None else {}
        )
        resource_manager = ResourceManager(
            self.config,
            model_inference_backend=self.model_inference_backend,
            llm_rate_limiter=self.llm_rate_limiter,
            **adapter_kwargs,
        )

        rules: dict[str, DSLRule] = {}
        active_sources: dict[str, str] = {}
        for rule, source in parsed_rules:
            rules[rule.name] = rule
            active_sources[rule.name] = source

        rules = link_public_rule_calls(rules, active_sources)
        if entry_rule is not None:
            if entry_rule not in rules:
                raise ValueError(f"No compiled entry rule named {entry_rule!r}")
            # Linking embeds the selected rule’s helpers in its condition.
            rules = {entry_rule: rules[entry_rule]}
            active_sources = {entry_rule: active_sources[entry_rule]}
            self._require_rule_pattern_checks(rules[entry_rule], active_sources[entry_rule])
        for rule in rules.values():
            source = active_sources[rule.name]
            self._validate_rule(rule, source)
            if rule.parameters and not self._allow_parameters:
                raise RuleValidationError(
                    f"Rule '{rule.name}' in {source} declares parameters; "
                    "use compile_policy() to bind them",
                    {
                        "rule_name": rule.name,
                        "source": source,
                        "error_type": "parameterized_rule_requires_policy",
                    },
                )

        self._link_candidate_functions(rules, active_sources)
        resource_requirements = self._prepare_candidate_resources(rules, resource_manager)
        compiled_rules = self._compile_candidate_rules(rules)
        compiled_rules = {
            name: label_called_rule_artifact(artifact, rules[name])
            for name, artifact in compiled_rules.items()
        }
        analyzer = ResourceManager(self.config)
        for name, artifact in compiled_rules.items():
            declared = (
                resource_requirements
                if len(compiled_rules) == 1
                else analyzer.analyze_rules({name: rules[name]})
            )
            compiled_rules[name] = replace(
                artifact,
                declared_resources={
                    key: frozenset(values) for key, values in declared.items() if values
                },
            )
        if entry_rule is not None:
            # Folding can remove authored references before the prepared artifact
            # is validated or serialized. Bind the executable entry's requirements.
            resource_requirements = requirements_from_artifact(compiled_rules[entry_rule])

        return _InitialGeneration(
            rules=rules,
            sources=active_sources,
            resource_manager=resource_manager,
            resource_requirements=resource_requirements,
            compiled_rules=compiled_rules,
        )

    def _discover_rule_files(self) -> list[Path]:
        """Discover configured rule files in stable configured-path order .

        Configured-path order is preserved; within a directory, globs are sorted by POSIX
        path so load order is stable across platforms/filesystems. A configured path that
        does not exist is a hard error (fail closed), not a silent warning that would yield
        a partial ruleset."""
        discovered: list[Path] = []
        for configured_path in self.config.quarry_rules_paths:
            if configured_path.is_file():
                discovered.append(configured_path)
                continue

            if configured_path.is_dir():
                glob_pattern = "**/*.rule" if self.recursive else "*.rule"
                discovered.extend(
                    sorted(
                        (
                            rule_path
                            for rule_path in configured_path.glob(glob_pattern)
                            if rule_path.is_file()
                        ),
                        key=lambda rule_path: rule_path.as_posix(),
                    )
                )
                continue

            raise ConfigurationError(
                f"Configured rule path does not exist: {configured_path}",
                {"path": str(configured_path)},
            )

        if not discovered and not self.config.quarry_rule_texts:
            raise ConfigurationError(
                "No rule files found in configured rule paths",
                {"paths": [str(path) for path in self.config.quarry_rules_paths]},
            )

        return discovered

    def _parse_rule_file(self, path: Path) -> tuple[DSLRule, ...]:
        """Read and parse one rule source without mutating scanner state."""
        try:
            rule_text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise RuleLoadError(str(path), "read", str(exc)) from exc

        rules = self.parser.parse_many(rule_text, source=str(path))
        for rule in rules:
            rule.source_file = path
        return rules

    def _compile_candidate_rules(self, rules: dict[str, DSLRule]) -> dict[str, Any]:
        """Compile every candidate rule to a DFA artifact .

        Runs on the unpublished generation. A rule that cannot be compiled fails
        at load time with located diagnostics; no partial ruleset is published.
        """
        if self.verbose:
            logger.info("[STATUS] Compiling rules to DFA artifacts...")
        compiled: dict[str, Any] = {}
        span_aliases = {
            node.alias
            for rule in rules.values()
            for root in rule.executable_nodes()
            for node in walk_condition_nodes(root)
            if isinstance(node, ModelCall) and node.operation == "spans"
        }
        local_candidate_aliases = self._registered_local_candidate_aliases(span_aliases)
        for name, rule in rules.items():
            event_token = EVENT_SURFACES.set(self.input_registry.event_surfaces)
            static_token = STATIC_SURFACES.set(self.input_registry.state_surfaces)
            texts_token = INPUT_TEXTS.set(self.input_registry.text_fields)
            try:
                result = compile_rule(
                    rule,
                    response_schemas={
                        alias: model.complete.response_schema
                        for alias, model in self.config.models.items()
                        if model.complete is not None
                    },
                    transforms=self.config.transforms,
                    local_candidate_aliases=local_candidate_aliases,
                )
            finally:
                INPUT_TEXTS.reset(texts_token)
                STATIC_SURFACES.reset(static_token)
                EVENT_SURFACES.reset(event_token)
            if not result.ok:
                msgs = "; ".join(d.message for d in result.diagnostics.errors) or "unknown error"
                raise RuleValidationError(
                    f"Rule '{name}' could not be compiled to a DFA artifact: {msgs}"
                )
            compiled[name] = result.artifact
        if self.verbose:
            logger.info(f"[STATUS] Compiled {len(compiled)} rules")
        return compiled

    def _registered_local_candidate_aliases(self, referenced: set[str]) -> frozenset[str]:
        """Attest native registrations without discovering or invoking host capabilities."""
        from quarry.integrations.candidate_providers import registered_local_candidate_aliases

        return registered_local_candidate_aliases(
            self.config, self.model_inference_backend, self.model_adapters, referenced=referenced
        )

    def _parse_rule_text(self, rule_text: str, source: str) -> tuple[DSLRule, ...]:
        """Parse a rule from an inline text string without filesystem access."""

        return self.parser.parse_many(rule_text, source=source)

    def _prepare_candidate_resources(
        self,
        rules: dict[str, DSLRule],
        resource_manager: ResourceManager,
    ) -> dict[str, set[Any]]:
        """Analyze and pre-load resources for an unpublished generation."""
        if self.verbose:
            logger.info("[STATUS] Analyzing rule requirements...")

        requirements = resource_manager.analyze_rules(rules)
        try:
            resource_manager.load_required_resources(requirements)
        except Exception as exc:
            # Scanner construction is atomic, so callers cannot inspect the unpublished
            # resource manager after a load failure. Preserve its completed analysis on
            # the original exception without changing the exception type.
            # Exceptions accept ad hoc attributes at runtime; ty models no such attribute.
            exc.requirements = requirements  # ty: ignore[missing-attribute]
            raise

        if self.verbose:
            logger.info("[STATUS] Resources loaded and ready")
            rule_timeout = (
                f"{self.limits.rule_timeout}s"
                if self.limits.rule_timeout is not None
                else "disabled"
            )
            logger.info(f"[CONFIG] Rule timeout: {rule_timeout}")
        return requirements

    def _link_candidate_functions(
        self,
        rules: dict[str, DSLRule],
        sources: dict[str, str],
    ) -> None:
        """Link every function in an unpublished generation before resource work.

        An unknown function name surfaces as a fail-closed ``RuleValidationError`` (structured
        details) rather than a raw ``ValueError`` escaping from ``FunctionCall.link()``."""
        if self.verbose:
            logger.info("[STATUS] Linking function calls...")

        for rule_name, rule in rules.items():
            for root in rule.executable_nodes():
                for node in walk_condition_nodes(root):
                    if not isinstance(node, FunctionCall):
                        continue
                    try:
                        node.link()
                    except ValueError as exc:
                        source = sources[rule_name]
                        guidance = _unknown_function_guidance(node.name)
                        raise RuleValidationError(
                            f"Rule '{rule_name}' in {source} uses unknown function "
                            f"'{node.name}'{guidance.hint}",
                            {
                                "rule_name": rule_name,
                                "source": source,
                                "function": node.name,
                                "error_type": "unknown_function",
                                **guidance.details,
                            },
                        ) from exc

    def load_rules(self) -> NoReturn:
        """Reject live mutation; callers must replace the scanner atomically .

        Loading is a one-shot, atomic operation performed in ``__init__``. Reloading in place
        would risk publishing a partially-rebuilt generation, so it is refused — construct a
        new ``DSLScanner`` and swap the host reference instead."""
        raise RuntimeError(
            "Live rule reload is unsupported; construct a new DSLScanner "
            "and atomically replace the host reference"
        )

    def _require_rule_pattern_checks(self, rule: DSLRule, source: str) -> None:
        names = {
            name
            for value in (rule.strings or {}).values()
            if isinstance(value, tuple) and len(value) == 2
            for name in getattr(value[1], "checks", ())
        }
        self._require_pattern_checks(names, rule.name, source)

    def _require_pattern_checks(self, names, rule_name: str, source: str) -> None:
        missing = sorted(set(names) - self.pattern_backend.pattern_checks.keys())
        if missing:
            raise RuleValidationError(
                f"Rule '{rule_name}' in {source} requires unavailable pattern checks: "
                + ", ".join(missing),
                {
                    "rule_name": rule_name,
                    "source": source,
                    "error_type": "pattern_check",
                    "checks": missing,
                },
            )

    def _validate_rule(self, rule: DSLRule, source: str) -> None:
        """Validate one candidate rule without registering it (fail closed on fatal errors)."""
        validation_result = self.validator.validate(rule)

        if validation_result.regex_errors:
            error_msgs = [
                f"  {err.variable}: {err.error} (pattern: {err.pattern})"
                for err in validation_result.regex_errors
            ]
            raise RuleValidationError(
                f"Rule '{rule.name}' in {source} has invalid regex pattern(s):\n"
                + "\n".join(error_msgs),
                {
                    "rule_name": rule.name,
                    "source": source,
                    "error_type": "regex",
                    "errors": error_msgs,
                },
            )

        if validation_result.semantic_errors:
            error_msgs = [f"  {err.message}" for err in validation_result.semantic_errors]
            raise RuleValidationError(
                f"Rule '{rule.name}' in {source} has semantic error(s):\n" + "\n".join(error_msgs),
                {
                    "rule_name": rule.name,
                    "source": source,
                    "error_type": "semantic",
                    "errors": error_msgs,
                },
            )

        for warning in validation_result.warnings:
            if warning.severity in (Severity.HIGH, Severity.EXTREME, Severity.MEDIUM):
                logger.warning(
                    f"Rule '{rule.name}' has {warning.severity.value} severity warning: "
                    f"{warning.message}"
                )

    def _make_async_detector(
        self,
        rule_ctx: ScanContext,
        *,
        artifact: CompiledRuleArtifact | None = None,
        explain: bool = False,
        regex_backend=None,
        value_details: bool = False,
    ):
        """Build the async external-atom grounding backend for one rule evaluation.

        The engine's oracle grounds MODEL/LLM/YARA atoms by awaiting
        ``async_detector(spec, text, event) -> bool | Grounded``. This bridge routes each
        external atom to
        the live DSL function (``model_scan`` / ``model_score`` / ``llm_score`` / the
        semantic probers from ``quarry.dsl.functions``), through the rule's ``ScanContext`` so
        the ResourceManager / function cache are reused. It lives here (not in the engine) so
        the engine stays free of any DSL/detector imports.

        ``spec.detector`` selects the backend and ``spec.detector_arg`` carries its first
        argument (model name / judge prompt / YARA signature). For a ``model_score``
        comparison atom the compiler folds the comparator into ``spec.op``/``spec.number``,
        so the score is reduced to the boolean the rule's ``score <op> n`` comparison means.
        """

        async def _probe(func, *args):
            # A prober's result depends on the prober, its arguments and the conversation's
            # intent baseline, so scans that probe the same inputs share it. Model functions
            # need no cache here: the backend caches each provider request by what it sends.
            manager = rule_ctx.resource_manager
            # Each prober instance is its own configuration, so it is named by itself.
            probers = [
                object_identity(prober)
                for prober in (
                    getattr(manager, "topic_prober", None),
                    getattr(manager, "capability_classifier", None),
                )
            ]
            key = input_key("prober", probers, func.__name__, args, intent_baseline(rule_ctx))
            return await result_cache.call(
                key,
                func,
                rule_ctx,
                *args,
                retention=cache_retention("probes", self.config.model_cache),
            )

        def _model_input_selector(spec, text: str | tuple[str, ...] | None = None) -> dict:
            """The atom's folded typed model-input selection, for _select_model_input.

            When the constructed input has dynamic slots (``None`` turns, from
            message("user", call.arguments.command)[.add_message(...)]), fill them with the
            values the oracle grounded for this EVENT atom: a single string for one slot, or a
            tuple of strings — one per slot, in order — for several. The oracle already resolved
            each RAW field value and rejected any non-string (number/bool/array/object/missing)
            before dispatch, so each value is guaranteed a string; an empty string is a valid
            (if empty) content and is preserved. A ``None`` value would mean the oracle never
            ran, so it fails closed."""
            constructed = spec.constructed_input
            none_slots = [
                index for index, (_, content) in enumerate(constructed) if content is None
            ]
            if none_slots:
                values = list(text) if isinstance(text, tuple) else [text] * len(none_slots)
                if len(values) != len(none_slots) or any(value is None for value in values):
                    raise ModelError("dynamic message() content resolved to a missing value")
                filled = dict(zip(none_slots, values, strict=True))
                constructed = tuple(
                    (role, filled[index] if content is None else content)
                    for index, (role, content) in enumerate(constructed)
                )
            return {
                "pipeline": spec.input_pipeline,
                "constructed_input": constructed,
            }

        def frame_input(child, selected: Messages, check: CompiledRuleArtifact) -> EvaluationInput:
            """Project this frame's source-backed messages onto its own required input clock."""
            required = check.read_surfaces & self.input_registry.event_surfaces
            child.extension_event_surfaces = {
                surface: items
                for surface, items in rule_ctx.extension_event_surfaces.items()
                if surface in required
            }
            included = {
                id(item) for items in child.extension_event_surfaces.values() for item in items
            }
            child.extension_event_sequence = tuple(
                item for item in rule_ctx.extension_event_sequence if id(item) in included
            )
            child.ordered_timeline = None
            if required and check.orders_input_items and rule_ctx.ordered_timeline is not None:
                parent_extensions = {id(item) for item in rule_ctx.extension_event_sequence}
                child.extension_event_sequence = tuple(
                    item for _, item in rule_ctx.ordered_timeline if id(item) in included
                )
                if selected.shares_root_with(
                    rule_ctx.conversation.messages
                ) or selected.shares_source_with(rule_ctx.conversation.messages):
                    positions = {
                        _timeline_key(item): position
                        for position, item in rule_ctx.ordered_timeline
                        if id(item) not in parent_extensions
                    }
                    extensions = tuple(
                        (position, item)
                        for position, item in rule_ctx.ordered_timeline
                        if id(item) in included
                    )
                    child.ordered_timeline = _project_chunk_timeline(
                        positions, extensions, child.timeline
                    )
            evaluation_input = build_evaluation_input(child)
            if (
                required
                and child.ordered_timeline is None
                and cross_source_flow_has_candidates(
                    check,
                    evaluation_input,
                    regex_backend or self.pattern_backend,
                    raise_if_evaluation_expired,
                )
            ):
                if rule_ctx.ordered_timeline is None:
                    raise ConversationValidationError(
                        "An explicit timeline is required for before/after across conversation and input items"
                    )
                raise ConversationValidationError(
                    "The input timeline cannot order a derived messages check"
                )
            return evaluation_input

        async def detector(spec, text: str | tuple[str, ...], event=None) -> bool | Grounded:
            name = spec.detector
            arg = spec.detector_arg
            if name == "split":
                if artifact is None or spec.atom_id not in artifact.split_checks:
                    raise ValueError("compiled rule is missing its called-rule check")
                trace = ModelExpressionTrace() if explain else None
                selected = await evaluate_model_expression(
                    spec.model_expression,
                    rule_ctx,
                    event=event,
                    trace=trace,
                    regex_backend=regex_backend,
                )
                if selected is MISSING:
                    selected = rule_ctx.conversation.messages[0:0]
                if not isinstance(selected, Messages):
                    raise TypeError("called rule input must be a Messages value")
                nested_ctx = rule_ctx.for_messages(selected)
                try:
                    nested_ctx.evaluation_warnings = rule_ctx.evaluation_warnings
                    check = artifact.split_checks[spec.atom_id]
                    uses_events = bool(check.read_surfaces & self.input_registry.event_surfaces)
                    nested_ctx.ordered_timeline = None
                    if not uses_events:
                        nested_ctx.extension_event_surfaces = {}
                        nested_ctx.extension_event_sequence = ()
                    elif rule_ctx.ordered_timeline is not None:
                        extension_ids = {id(item) for item in rule_ctx.extension_event_sequence}
                        nested_ctx.extension_event_sequence = tuple(
                            item
                            for _, item in rule_ctx.ordered_timeline
                            if id(item) in extension_ids
                        )
                        if check.orders_input_items and selected.shares_root_with(
                            rule_ctx.conversation.messages
                        ):
                            positions = {
                                _timeline_key(item): position
                                for position, item in rule_ctx.ordered_timeline
                                if id(item) not in extension_ids
                            }
                            extensions = tuple(
                                (position, item)
                                for position, item in rule_ctx.ordered_timeline
                                if id(item) in extension_ids
                            )
                            nested_ctx.ordered_timeline = _project_chunk_timeline(
                                positions, extensions, nested_ctx.timeline
                            )
                    nested_input = build_evaluation_input(nested_ctx)
                    if (
                        uses_events
                        and nested_ctx.ordered_timeline is None
                        and check.flow_requirements
                        and cross_source_flow_has_candidates(
                            check,
                            nested_input,
                            regex_backend or self.pattern_backend,
                            raise_if_evaluation_expired,
                        )
                    ):
                        if rule_ctx.ordered_timeline is None:
                            raise ConversationValidationError(
                                "An explicit timeline is required for before/after across "
                                "conversation and input items"
                            )
                        raise ConversationValidationError(
                            "The input timeline cannot order a derived messages check"
                        )
                    # A called rule has the same model-input preflight as a top-level
                    # rule, against the actual selected conversation.
                    self._reject_out_of_range_dynamic_indexes(check, nested_ctx.conversation)
                    nested_detector = self._make_async_detector(
                        nested_ctx,
                        artifact=check,
                        explain=explain,
                        regex_backend=regex_backend,
                        value_details=value_details,
                    )
                    evidence: list[ModelResultEvidence] = []

                    async def grounded(nested_spec, nested_text, nested_event=None):
                        result = await nested_detector(nested_spec, nested_text, nested_event)
                        if isinstance(result, Grounded) and isinstance(
                            result.evidence, ModelResultEvidence
                        ):
                            evidence.append(result.evidence)
                        return result

                    with head_frame(spec.model_expression):
                        nested = await evaluate_async(
                            check,
                            nested_input,
                            async_detector=grounded,
                            read_observer=grounding_read_observer(),
                            async_collector=self._make_async_collector(
                                nested_ctx, regex_backend=regex_backend
                            ),
                            regex_backend=regex_backend,
                            minimize_witness=False,
                            record_trace=False,
                            time_left=remaining_evaluation_time,
                        )
                    if not explain:
                        return nested.matched
                    measured = evidence[0] if len(evidence) == 1 else None
                    score = None if measured is None else measured.expression_value
                    score = (
                        float(score)
                        if isinstance(score, int | float) and not isinstance(score, bool)
                        else None
                    )
                    if selected.shares_root_with(rule_ctx.conversation.messages):
                        all_pieces = [
                            selected[index : index + 1].span.to_dict()
                            for index in range(len(selected))
                        ]
                        constructed = False
                    else:
                        all_pieces = []
                        constructed = False
                        for ordinal in selected._ordinals:
                            origin = selected._root._origins[ordinal]
                            if origin is None:
                                constructed = True
                                continue
                            item = selected._root._items[ordinal]
                            all_pieces.extend(
                                SourceText(item.content, origin, item.message_index).pieces(
                                    0, len(item.content)
                                )
                            )
                    pieces = all_pieces[:16]
                    chunk = {
                        "ordinal": 0,
                        "context": None,
                        "pieces": pieces,
                        "outcome": nested.matched,
                        "value": score,
                        "refused": any(item.refusals for item in evidence),
                    }
                    if len(all_pieces) > len(pieces):
                        chunk["omitted_pieces"] = len(all_pieces) - len(pieces)
                    if constructed:
                        chunk["constructed"] = True
                    summary = {"chunks": [chunk]}
                    if nested.matched:
                        summary["deciding"] = 0
                    assert trace is not None
                    judge_reasons = list(trace.judge_reasons)
                    omitted_judge_reasons = trace.omitted_judge_reasons
                    call_count = len(trace.calls)
                    for item in evidence:
                        for ordinal, model, reason in item.judge_reasons:
                            if len(judge_reasons) < MAX_JUDGE_REASONS:
                                judge_reasons.append((call_count + ordinal, model, reason))
                            else:
                                omitted_judge_reasons += 1
                        omitted_judge_reasons += item.omitted_judge_reasons
                        call_count += item._call_count
                    return Grounded(
                        nested.matched,
                        ModelResultEvidence.bounded(
                            operation="messages",
                            models=[
                                *(call[0] for call in trace.calls),
                                *(model for item in evidence for model in item.models),
                            ],
                            arguments=[
                                *((f"parameter:{key}", value) for key, value in trace.parameters),
                                *(pair for item in evidence for pair in item.arguments),
                            ],
                            expression_value=score,
                            operator=None if measured is None else measured.operator,
                            threshold=None if measured is None else measured.threshold,
                            matched=nested.matched,
                            source_path=event.source_path if event is not None else None,
                            score_summary=summary,
                            input_span=evidence[-1].input_span if evidence else None,
                            refusals=[refusal for item in evidence for refusal in item.refusals],
                            judge_reasons=judge_reasons,
                            omitted_judge_reasons=omitted_judge_reasons,
                            call_count=call_count,
                        ),
                    )

                finally:
                    nested_ctx.message_value_memo.close()
            if name == "computed_messages":
                if artifact is None or spec.atom_id not in artifact.computed_conditions:
                    raise RuntimeError("computed message condition has no compiled child plan")
                plan = artifact.computed_conditions[spec.atom_id]
                trace = ModelExpressionTrace() if explain else None

                async def run_child(selected, source_lease):
                    child = rule_ctx.for_messages(selected)
                    try:
                        retain_details = value_details and rule_ctx.value_evidence_budget[0] > 0
                        if retain_details:
                            rule_ctx.value_evidence_budget[0] -= 1
                        child_input = frame_input(child, selected, plan.artifact)
                        self._reject_out_of_range_dynamic_indexes(plan.artifact, child.conversation)
                        child_record = ScanRecord() if explain else None
                        warnings = []
                        child_models: list[ModelResultEvidence] = []
                        observed_models = {}
                        child_detector = self._make_async_detector(
                            child,
                            explain=explain,
                            regex_backend=regex_backend,
                            artifact=plan.artifact,
                            value_details=value_details,
                        )

                        async def grounded_child(child_spec, child_text, child_event=None):
                            observed = await child_detector(child_spec, child_text, child_event)
                            if isinstance(observed, Grounded) and isinstance(
                                observed.evidence, ModelResultEvidence
                            ):
                                child_models.append(observed.evidence)
                                observed_models[
                                    (child_spec.atom_id, getattr(child_event, "position", None))
                                ] = observed.evidence
                            return observed

                        with head_frame(plan.source):
                            result = await evaluate_async(
                                plan.artifact,
                                child_input,
                                async_detector=grounded_child,
                                read_observer=grounding_read_observer(),
                                async_collector=self._make_async_collector(
                                    child, regex_backend=regex_backend
                                ),
                                warnings=warnings,
                                regex_backend=regex_backend,
                                minimize_witness=False,
                                record_trace=explain,
                                record=child_record,
                                time_left=remaining_evaluation_time,
                            )
                        rule_ctx.evaluation_warnings.extend(child.evaluation_warnings)
                        rule_ctx.evaluation_warnings.extend(warnings)
                        if not explain:
                            return result.matched
                        assert trace is not None and child_record is not None
                        child_record.entries = [
                            (*entry[:6], observed_models.get((entry[0], entry[1])))
                            if entry[-1] is None
                            else entry
                            for entry in child_record.entries
                        ]
                        judge_reasons = list(trace.judge_reasons)
                        omitted_judge_reasons = trace.omitted_judge_reasons
                        call_count = len(trace.calls)
                        for item in child_models:
                            for ordinal, model, reason in item.judge_reasons:
                                if len(judge_reasons) < MAX_JUDGE_REASONS:
                                    judge_reasons.append((call_count + ordinal, model, reason))
                                else:
                                    omitted_judge_reasons += 1
                            omitted_judge_reasons += item.omitted_judge_reasons
                            call_count += item._call_count
                        summary = ModelResultEvidence.bounded(
                            operation="computed_messages",
                            models=[alias for alias, *_ in trace.calls]
                            + [alias for model in child_models for alias in model.models],
                            arguments=[("messages", len(selected)), *trace.parameters],
                            expression_value=result.matched,
                            operator=None,
                            threshold=None,
                            matched=result.matched,
                            source_path=getattr(event, "source_path", None),
                            judge_reasons=judge_reasons,
                            omitted_judge_reasons=omitted_judge_reasons,
                            call_count=call_count,
                            refusals=[
                                *trace.refusals,
                                *(refusal for item in child_models for refusal in item.refusals),
                            ],
                            # Coordinates must not semantically read content: opaque holders can
                            # be counted or ignored by a body without making the scan invalid.
                            input_span={
                                "message_indices": [
                                    item.message_index for item in islice(selected, 128)
                                ],
                                "omitted_messages": max(0, len(selected) - 128),
                                "constructed": not selected.shares_root_with(
                                    rule_ctx.conversation.messages
                                ),
                            },
                        )
                        summary = replace(
                            summary, omitted_value_details=value_details and not retain_details
                        )
                        evidence_lease = None
                        if retain_details:
                            assert source_lease is not None
                            evidence_lease = rule_ctx.value_evidence_memory.try_retain_snapshot(
                                (
                                    selected,
                                    child_record,
                                    child_input,
                                    result.witness,
                                    result.captured_value,
                                    result.model_results,
                                )
                            )
                            if evidence_lease is None:
                                retain_details = False
                                summary = replace(summary, omitted_value_details=True)
                        if retain_details:
                            input_span = summary.input_span
                            child_matched = result.matched
                            child_witness = result.witness
                            child_captured = result.captured_value
                            child_results = result.model_results

                            def details():
                                evidence = build_evidence(
                                    plan.artifact.rule_name,
                                    child_matched,
                                    child_record,
                                    plan.artifact,
                                    child_input,
                                    trace=child_witness,
                                    captured_value=child_captured,
                                    model_results=child_results,
                                )
                                positions = {step.position for step in evidence.steps}
                                origins = [
                                    _value_event_origin(item)
                                    for item in child_input.events
                                    if item.position in positions
                                ]
                                return {
                                    "matched": child_matched,
                                    "input_span": input_span,
                                    "origins": origins,
                                    "minimized": child_witness.minimized,
                                    "condition": evidence.to_dict(),
                                }

                            assert evidence_lease is not None
                            holder = DeferredValueEvidence(details, release=evidence_lease.close)
                            rule_ctx.deferred_value_evidence.append(holder)
                            summary = replace(summary, value_details=holder)
                        return Grounded(result.matched, summary)
                    finally:
                        child.message_value_memo.close()

                async with scoped_model_expression(
                    plan.source, rule_ctx, event=event, regex_backend=regex_backend, trace=trace
                ) as (selected, source_lease):
                    if not isinstance(selected, Messages):
                        raise TypeError("computed message condition source must be Messages")
                    return await run_child(selected, source_lease)
            if name == "model_expression":
                trace = ModelExpressionTrace() if explain else None
                with head_event(event, rule_ctx):
                    value = truth(
                        await evaluate_scoped_model_expression(
                            spec.model_expression,
                            rule_ctx,
                            event=event,
                            trace=trace,
                            regex_backend=regex_backend,
                        )
                    )
                if trace is None:
                    return value
                return Grounded(
                    value=value,
                    evidence=build_model_result_evidence(
                        trace, matched=value, event=event, expression=spec.model_expression
                    ),
                )
            if name == "model_scan":
                # Forward the compiler-folded threshold + class_index (output index). None
                # threshold lets model_scan apply its own default; class_index defaults to 1.
                field = (
                    spec.value_expr_key.split(":", 1)[1]
                    if spec.value_expr_key.startswith("field:")
                    else "content"
                )
                with (
                    model_field_input(arg, event, field, text, spec.selector),
                    legacy_head_input(event, rule_ctx, field),
                ):
                    return bool(
                        await model_scan(rule_ctx, arg, text, spec.threshold, spec.class_index)
                    )
            if name == "model_score":
                # class_index selects which output the score is read from; the comparator
                # (op/number) is the threshold folded in by the compiler.
                field = (
                    spec.value_expr_key.split(":", 1)[1]
                    if spec.value_expr_key.startswith("field:")
                    else "content"
                )
                with (
                    model_field_input(arg, event, field, text, spec.selector),
                    legacy_head_input(event, rule_ctx, field),
                ):
                    score = await model_score(rule_ctx, arg, text, spec.class_index)
                # A bare model_score atom (no comparator) is truthy on a positive score;
                # a comparison atom carries op/number folded in by the compiler.
                if spec.op and spec.number is not None:
                    return bool(_compare(score, spec.op, spec.number))
                return bool(score)
            if name == "llm_score":
                # Constitution score (0..1). The STATIC anchor `text` is ignored; the function
                # reads the selected conversation from ctx. arg = model id; spec.constitution =
                # the compiler-folded policy (literal text, or a text_ref NAME when
                # constitution_is_ref → wrapped in TextRef and resolved at scan time). The
                # folded typed selector (spec.input_*) chooses the whole conversation (default),
                # a messages/role-view selection or slice, or a constructed conversation.
                # Comparator folded in.
                constitution = (
                    TextRef(spec.constitution) if spec.constitution_is_ref else spec.constitution
                )
                score = await llm_score(
                    rule_ctx, arg, constitution, _model_input_selector(spec, text)
                )
                if spec.op and spec.number is not None:
                    return bool(_compare(score, spec.op, spec.number))
                return bool(score)
            if name == "llm_chunk_reduce":
                # Chunked measurement: split the conversation into token-bounded chunks, measure
                # spec.chunk_scalar on each CONCURRENTLY, reduce with spec.chunk_combine ("max"/
                # "min" for the quantifier forms, "count" for the cardinality form — which
                # additionally applies the folded per-chunk test), then apply the folded outer
                # comparator. The loop lives entirely here, in front of the DFA — the automaton
                # still sees one boolean leaf, exactly as for a plain llm_score atom. Reads
                # ctx.conversation, so the STATIC anchor `text` is ignored.
                constitution = (
                    TextRef(spec.constitution) if spec.constitution_is_ref else spec.constitution
                )
                value = await llm_chunk_reduce(
                    rule_ctx,
                    arg,
                    spec.chunk_scalar,
                    constitution,
                    spec.chunk_max_tokens,
                    spec.chunk_combine,
                    spec.chunk_inner_op,
                    spec.chunk_inner_number,
                    _model_input_selector(spec),
                )
                if spec.op and spec.number is not None:
                    return bool(_compare(value, spec.op, spec.number))
                return bool(value)
            if name == "llm_input_tokens":
                # Input-token count over the folded typed selection (default: whole
                # conversation + tools). arg = model id; comparator folded in by the compiler.
                count = await llm_input_tokens(rule_ctx, arg, _model_input_selector(spec))
                if spec.op and spec.number is not None:
                    return bool(_compare(count, spec.op, spec.number))
                return bool(count)
            if name == "llm_complete":
                # Generate a completion over the folded typed selection, then apply the folded
                # comparison → bool. arg = model id; spec.patterns[0] = the RHS literal;
                # spec.op is "~"/"matches" (regex search on the completion) or "=" (exact
                # equality). Negation (!= / not-match) was folded into the DFA at compile, so
                # only the positive test reaches here.
                text_out = await llm_complete(rule_ctx, arg, _model_input_selector(spec))
                literal = spec.patterns[0] if spec.patterns else ""
                if spec.op in ("~", "matches"):
                    return bool(regex_cache.search(str(literal), str(text_out)))
                return str(text_out) == literal
            if name == "topic_drift":
                # Field-first score prober: arg is unused (intent baseline is read from
                # the conversation inside the function); text is the action's content.
                score = await _probe(topic_drift, text)
                if spec.op and spec.number is not None:
                    return bool(_compare(score, spec.op, spec.number))
                return bool(score)
            if name == "off_topic":
                return bool(await _probe(off_topic, text))
            if name == "capability_tags":
                return bool(await _probe(capability_tags, arg, text))
            if name == "unrequested_action":
                # Field-first boolean: text is the action subject; intent baseline read
                # from the conversation inside the function.
                return bool(await _probe(unrequested_action, text))
            raise ValueError(f"unknown external detector {name!r}")

        return detector

    def _make_async_collector(self, rule_ctx: ScanContext, *, regex_backend=None):
        """Build the exhaustive typed-collection evaluator for one rule."""

        max_items = self.limits.max_comprehension_size if self.limits.enforce_limits else None

        async def collector(plan):
            return await evaluate_collect_plan(
                plan,
                rule_ctx,
                max_items=max_items,
                regex_backend=regex_backend,
            )

        return collector

    @staticmethod
    def _reject_out_of_range_dynamic_indexes(artifact, conversation) -> None:
        """Fail closed if a model input built from an event references an out-of-range index.

        ``message("user", messages[99].content)`` folds ordinal 99 onto an EVENT atom. If no
        event has that ordinal the atom simply never fires — a silent no-match. That is wrong for
        a model-input reference: the requested content does not exist, so raise a typed error
        (→ incomplete rule) BEFORE any provider dispatch rather than scoring it as false. Bound
        comprehension elements (no fixed ordinal) are unaffected.

        Only atoms RETAINED by the executable automata (``artifact.automaton_atoms``: the rule's
        and its closed parts') are checked. Constant folding (``false and MODEL(messages[99])``,
        ``true or MODEL(...)``) removes the model atom from the DFA while it lingers in
        ``atom_specs``; such an eliminated atom never runs, so it must not raise — the rule
        completes with the folded constant result."""

        retained = artifact.automaton_atoms
        specs = getattr(artifact, "atom_specs", {}) or {}
        for atom_id, spec in specs.items():
            if atom_id not in retained:
                continue
            constructed = getattr(spec, "constructed_input", None) or ()
            dynamic = any(content is None for _, content in constructed)
            if not dynamic and getattr(spec, "model_expression", None) is None:
                continue
            ordinal = getattr(spec, "ordinal", None)
            if ordinal is None:
                continue
            surface = spec.selector
            view = getattr(conversation, surface, None)
            size = len(view) if view is not None else 0
            target = ordinal if ordinal >= 0 else size + ordinal
            if not 0 <= target < size:
                raise ModelError(
                    f"dynamic message() content references {surface}[{ordinal}], out of range "
                    f"for a {surface} surface of size {size}; the model input cannot be built"
                )

    def _rule_grounds_external(self, rule_name: str) -> bool:
        """Return whether executable work may invoke an external service."""

        cached = self._external_rule_cache.get(rule_name)
        if cached is not None:
            return cached
        artifact = self.compiled_rules[rule_name]
        specs = getattr(artifact, "atom_specs", {}) or {}
        # A retained tool-quantifier atom executes its body outside the root DFA. Follow
        # derived parts recursively so nested body atoms participate in timeout selection.
        retained = reads_all(artifact.dfa, artifact_parts(artifact))
        collect_plan = getattr(artifact, "collect_plan", None)
        result = any(
            atom_id in retained
            and getattr(spec, "predicate", "") == "external"
            and getattr(spec, "cost", Cost.PURE).requires_external_service
            for atom_id, spec in specs.items()
        ) or bool(collect_plan is not None and getattr(collect_plan, "has_external_work", False))
        self._external_rule_cache[rule_name] = result
        return result

    async def _adapted(
        self,
        key: str,
        native: Any,
        read: frozenset[str],
        data: Mapping[str, Any],
        sections: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Convert only sections selected rules read from one native input."""

        adapter = self.input_adapters[key]
        conversation = surface_names() - {"tools"}
        wanted = frozenset(
            section
            for section in adapter.sections
            if (section == "messages" and read & conversation)
            or (section == "tools" and "tools" in read)
            or section in read
        )
        for section in wanted:
            if section in data or section in sections:
                raise ConversationValidationError(
                    f"{section} is carried directly and by adapter key {key!r}"
                )
        if not wanted:
            return {}
        if self.limits.enforce_limits and (
            json_size(native, self.limits.max_total_size) > self.limits.max_total_size
        ):
            raise ConversationValidationError(f"{key!r} exceeds max_total_size")
        _validate_json_tree(native, key, self.limits.max_nesting_depth)
        converted = await call_host_sync(lambda: adapter.convert(native, wanted))
        unexpected = sorted(set(converted) - wanted)
        if unexpected:
            raise ValueError(f"returned {', '.join(unexpected)}, which it was not asked for")
        unfilled = sorted((wanted & {"messages", "tools"}) - set(converted))
        if unfilled:
            raise ValueError(f"did not return {', '.join(unfilled)}, which it was asked for")
        return dict(converted)

    def _adapter_surfaces(self, key: str) -> frozenset[str]:
        supplied: set[str] = set()
        for section in self.input_adapters[key].sections:
            if section == "messages":
                supplied |= surface_names() - {"tools"}
            else:
                supplied.add(section)
        return frozenset(supplied)

    def scan_data(
        self,
        data: dict[str, Any],
        file_path: Path | None = None,
        enable_explain: ExplainLevel = False,
        rules_subset: set[str] | None = None,
        deadline_seconds: float | None = None,
        *,
        logical_reads: bool = False,
        window_observations: bool = False,
    ) -> ScanResult:
        """Scan a single JSON file with loaded rules (sync wrapper)."""
        if type(logical_reads) is not bool:
            raise ValueError("logical_reads must be a boolean")
        if type(window_observations) is not bool:
            raise ValueError("window_observations must be a boolean")
        return run_sync(
            self.scan_data_async(
                data,
                file_path,
                enable_explain,
                rules_subset,
                deadline_seconds,
                **({"logical_reads": True} if logical_reads else {}),
                **({"window_observations": True} if window_observations else {}),
            )
        )

    async def scan_data_async(
        self,
        data: dict[str, Any],
        file_path: Path | None = None,
        enable_explain: ExplainLevel = False,
        rules_subset: set[str] | None = None,
        deadline_seconds: float | None = None,
        *,
        logical_reads: bool = False,
        window_observations: bool = False,
    ) -> ScanResult:
        """Scan a single JSON file with loaded rules (async).

        ``deadline_seconds`` is an overall wall-clock budget for the whole inspection
        (e.g. derived from an incoming gRPC ``grpc-timeout``). Each rule's effective timeout
        is ``min(per_rule_timeout, remaining_deadline)``; once the deadline is exhausted the
        remaining rules time out immediately rather than starting doomed work.

        ``logical_reads=True`` attaches a bounded scalar input-read snapshot, separate
        from physical usage and verdict completeness. A caller-owned accounting session
        remains live; its report snapshot explicitly retains ``finalized=False``.
        ``window_observations=True`` separately attaches text-free window reply and
        selected-input metadata without extra model or tokenizer work.
        """
        if type(logical_reads) is not bool:
            raise ValueError("logical_reads must be a boolean")
        if type(window_observations) is not bool:
            raise ValueError("window_observations must be a boolean")
        with scan_deadline(deadline_seconds):
            return await run_engine(
                partial(
                    self._scan_data_reported_async,
                    data,
                    file_path,
                    enable_explain,
                    rules_subset,
                    deadline_seconds,
                    logical_reads=logical_reads,
                    window_observations=window_observations,
                )
            )

    async def _scan_data_reported_async(
        self,
        data: dict[str, Any],
        file_path: Path | None,
        enable_explain: ExplainLevel,
        rules_subset: set[str] | None,
        deadline_seconds: float | None,
        *,
        logical_reads: bool,
        window_observations: bool = False,
    ) -> ScanResult:
        if logical_reads or window_observations:
            with collect_read_reports(
                logical_reads=logical_reads, window_observations=window_observations
            ) as reports:
                result = await self._scan_data_with_deadline_async(
                    data, file_path, enable_explain, rules_subset, deadline_seconds
                )
            return reports.attach([result])[0]
        return await self._scan_data_with_deadline_async(
            data, file_path, enable_explain, rules_subset, deadline_seconds
        )

    async def _scan_data_with_deadline_async(
        self,
        data: dict[str, Any],
        file_path: Path | None,
        enable_explain: ExplainLevel,
        rules_subset: set[str] | None,
        deadline_seconds: float | None,
    ) -> ScanResult:
        with scan_deadline(deadline_seconds), scan_scope(cache_policy=self.config.model_cache):
            return await self._scan_data_async(
                data,
                file_path=file_path,
                enable_explain=enable_explain,
                record_traces=False,
                rules_subset=rules_subset,
                parameters=None,
            )

    async def _scan_data_with_parameters_async(
        self,
        data: dict[str, Any],
        parameters: dict[str, ParameterValue],
        *,
        enable_explain: ExplainLevel = False,
        record_traces: bool = False,
        rules_subset: set[str] | None = None,
        decision_paths: bool = False,
        explore: bool = False,
        explore_selector: Callable[[dict[str, Any]], bool] | None = None,
        deferred_evidence: list[_DeferredEvidence] | None = None,
    ) -> ScanResult:
        """Execute parameters already validated by ``CompiledPolicy``."""

        with scan_scope(cache_policy=self.config.model_cache):
            return await self._scan_data_async(
                data,
                file_path=None,
                enable_explain=enable_explain,
                record_traces=record_traces,
                rules_subset=rules_subset,
                parameters=parameters,
                decision_paths=decision_paths,
                explore=explore,
                explore_selector=explore_selector,
                deferred_evidence=deferred_evidence,
            )

    async def _scan_data_async(
        self,
        data: dict[str, Any],
        *,
        file_path: Path | None,
        enable_explain: ExplainLevel,
        record_traces: bool,
        rules_subset: set[str] | None,
        parameters: dict[str, ParameterValue] | None,
        decision_paths: bool = False,
        explore: bool = False,
        explore_selector: Callable[[dict[str, Any]], bool] | None = None,
        deferred_evidence: list[_DeferredEvidence] | None = None,
    ) -> ScanResult:
        """Close rule value ownership on success, failures and cancellation."""
        if current_local_work() is not None:
            # A nested/default scan never spends the caller's selected allowance.
            with local_work_scope(None):
                return await self._scan_data_async(
                    data,
                    file_path=file_path,
                    enable_explain=enable_explain,
                    record_traces=record_traces,
                    rules_subset=rules_subset,
                    parameters=parameters,
                    decision_paths=decision_paths,
                    explore=explore,
                    explore_selector=explore_selector,
                    deferred_evidence=deferred_evidence,
                )
        read_scope = new_read_scope()
        record_scan_scope(read_scope)
        backend = getattr(self.resource_manager, "model_inference_backend", None)
        plan = getattr(backend, "token_head_plan", None)
        selected = rules_subset if rules_subset is not None else self.compiled_rules
        head_scope = (
            plan(self.compiled_rules[name] for name in selected if name in self.compiled_rules)
            if callable(plan)
            else nullcontext()
        )
        # ContextVar tokens belong to this task; only value owners may be transferred
        # to deferred evidence through value_lifetimes.pop_all().
        with (
            head_scope,
            _rule_scope(None),
            read_usage_scope(None, scope=read_scope) if read_scope is not None else nullcontext(),
            ExitStack() as value_lifetimes,
        ):
            work_kwargs: dict[str, Any] = {}
            if self.config.local_match_work is not None:
                work_session = LocalMatchWorkSession(
                    self.config.local_match_work, known_rules=tuple(self.compiled_rules)
                )
                value_lifetimes.callback(work_session.close)
                work_kwargs["local_work"] = work_session
            try:
                result = await self._scan_data_with_values_async(
                    data,
                    read_scope=read_scope,
                    file_path=file_path,
                    enable_explain=enable_explain,
                    record_traces=record_traces,
                    rules_subset=rules_subset,
                    parameters=parameters,
                    decision_paths=decision_paths,
                    explore=explore,
                    explore_selector=explore_selector,
                    deferred_evidence=deferred_evidence,
                    value_lifetimes=value_lifetimes,
                    **work_kwargs,
                )
            except QuarryTimeoutError as error:
                if work_kwargs and error.scan_result is not None:
                    error.scan_result.local_match_work = work_session.snapshot()
                raise
            if work_kwargs:
                result.local_match_work = work_session.snapshot()
        record_result_scope(result, read_scope)
        return result

    async def _scan_data_with_values_async(
        self,
        data: dict[str, Any],
        *,
        value_lifetimes: ExitStack,
        read_scope: int | None,
        file_path: Path | None,
        enable_explain: ExplainLevel,
        record_traces: bool,
        rules_subset: set[str] | None,
        parameters: dict[str, ParameterValue] | None,
        decision_paths: bool = False,
        explore: bool = False,
        explore_selector: Callable[[dict[str, Any]], bool] | None = None,
        deferred_evidence: list | None = None,
        local_work: LocalMatchWorkSession | None = None,
    ) -> ScanResult:
        """Execute one scan inside the caller's installed inspection deadline.

        ``record_traces`` returns each rule's runtime trace in ``ScanResult.rule_traces``.
        ``decision_paths`` returns each decomposed rule's grounded checks, with their model
        evidence, in ``ScanResult.decision_paths``; ``explore`` also grounds the checks each
        path skips.

        The verdicts run first, under the inspection and rule deadlines. The evidence they
        leave for later (support minimization, exploration, explanation) then runs under
        ``SafetyLimits.explore_timeout`` and a model-call budget of its own, so it can never
        change or delay a verdict. With ``deferred_evidence``, a list, the scan returns its
        verdicts and appends ``finish(result) -> result``, which the caller awaits once every
        verdict of its request is final, under its own ``evidence_deadline``.
        """

        start_time = monotonic()
        model_usage = ModelUsageLedger()
        partial_rule_timings: dict[str, float] = {}
        timed_out_rules = []

        def timeout_result(*, timed_out: list[str] | None = None) -> ScanResult:
            """Detach the bounded telemetry available when fail-on-timeout raises."""

            return ScanResult(
                file_path=file_path,
                rule_matches=[],
                scan_time=elapsed_seconds(start_time),
                timed_out_rules=timed_out or None,
                rule_timings=dict(sorted(partial_rule_timings.items())) or None,
                model_usage=model_usage.snapshot(),
            )

        def preparation_timeout_result(error: QuarryTimeoutError) -> ScanResult:
            partial = timeout_result()
            partial.error = f"Input preparation timed out: {error}"
            partial.error_category = ScanFailureCategory.TIMEOUT
            if self.limits.fail_on_timeout:
                raise error.with_scan_result(partial)
            return partial

        selected_names = rules_subset if rules_subset is not None else set(self.compiled_rules)
        parameter_schema = tuple(
            spec
            for name in sorted(selected_names)
            if name in self.compiled_rules
            for spec in self.compiled_rules[name].parameter_schema
        )
        if parameter_schema and parameters is None:
            message = "parameterized rules require CompiledPolicy"
            return ScanResult(
                file_path=file_path,
                rule_matches=[],
                scan_time=elapsed_seconds(start_time),
                error=f"Parameter validation error: {message}",
                validation_error=message,
            )
        bound_parameters = parameters or {}
        total_size_preflight = None
        legacy_chat = not self.input_registry.declarations and not self.input_adapters
        total_size_preflight = None
        if legacy_chat:
            try:
                raw_messages, raw_tools = validate_conversation_top_level(data)
                if self.limits.enforce_limits:
                    total_size_preflight = preflight_conversation_total_size(
                        raw_messages, raw_tools, self.limits.max_total_size
                    )
                validate_conversation(
                    data,
                    parse_arguments=False,
                    max_nesting_depth=self.limits.max_nesting_depth,
                )
            except QuarryTimeoutError as exc:
                return preparation_timeout_result(exc)
            except ConversationValidationError as exc:
                message = str(exc)
                return ScanResult(
                    file_path=file_path,
                    rule_matches=[],
                    scan_time=0.0,
                    error=f"Conversation validation error: {message}",
                    validation_error=message,
                )
            except Exception as exc:
                return ScanResult(
                    file_path=file_path,
                    rule_matches=[],
                    scan_time=0.0,
                    validation_error=f"Conversation validation error: {exc}",
                )
        if rules_subset is not None:
            unknown_rules = sorted(rules_subset - self.loaded_rules.keys())
            if not rules_subset or unknown_rules:
                reason = (
                    "explicit rule subset is empty"
                    if not rules_subset
                    else f"unknown rule(s) selected: {', '.join(unknown_rules)}"
                )
                return ScanResult(
                    file_path=file_path,
                    rule_matches=[],
                    scan_time=elapsed_seconds(start_time),
                    error=f"Rule selection error: {reason}",
                    error_category=ScanFailureCategory.RULE_SELECTION,
                )

        selected_artifacts = [
            self.compiled_rules[name] for name in selected_names if name in self.compiled_rules
        ]
        read = frozenset().union(*(artifact.read_surfaces for artifact in selected_artifacts))
        orders_items = any(artifact.orders_input_items for artifact in selected_artifacts)
        raw_sections: dict[str, Any] = {}
        input_faults: dict[str, str] = {}
        part_faults: dict[str, Exception] = {}
        supplied_namespaces: set[str] = set()
        timeline_entries: list[dict[str, Any]] | None = None
        timeline_fault: str | None = None
        chat_surfaces = surface_names()

        def every_rule_reads(surfaces: frozenset[str]) -> bool:
            return all(artifact.read_surfaces & surfaces for artifact in selected_artifacts)

        try:
            if type(data) is not dict:
                raise ConversationValidationError("A conversation must be an exact built-in object")
            if any(type(key) is not str for key in dict.__iter__(data)):
                raise ConversationValidationError(
                    "Conversation keys must be exact built-in strings"
                )
            carried = {"messages", "tools", "timeline", *self.input_registry.definitions}
            carried |= set(self.input_adapters)
            if not data:
                raise ConversationValidationError(
                    "The conversation carries nothing; it holds any of "
                    + ", ".join(sorted(carried))
                )
            chat = {
                key: value
                for key, value in data.items()
                if key != "timeline"
                and key not in self.input_registry.definitions
                and key not in self.input_adapters
            }
            for key, value in sorted(data.items(), key=lambda item: item[0] in self.input_adapters):
                if key in chat:
                    continue
                if key == "timeline":
                    if orders_items:
                        timeline_entries = value
                elif key in self.input_registry.definitions:
                    supplied_namespaces.add(key)
                    sections_of = [
                        section
                        for section in self.input_registry.declarations
                        if section.startswith(f"{key}.")
                    ]
                    if not any(section in read for section in sections_of):
                        continue
                    if type(value) is not dict:
                        reason = f"{key!r} must be an object of its sections"
                        input_faults.update(dict.fromkeys(sections_of, reason))
                        continue
                    if any(type(section_key) is not str for section_key in dict.__iter__(value)):
                        reason = f"{key!r} section keys must be exact built-in strings"
                        input_faults.update(dict.fromkeys(sections_of, reason))
                        continue
                    for section in read:
                        namespace, _, name = section.partition(".")
                        if namespace == key and name in value:
                            raw_sections[section] = value[name]
                else:
                    try:
                        adapted = await self._adapted(key, value, read, data, raw_sections)
                    except QuarryTimeoutError:
                        raise
                    except Exception as exc:
                        supplied = self._adapter_surfaces(key)
                        if every_rule_reads(supplied):
                            raise ConversationValidationError(
                                f"Input adapter {key!r} failed: {type(exc).__name__}: {exc}"
                            ) from exc
                        part_faults.update(dict.fromkeys(supplied, exc))
                        continue
                    for section, converted in adapted.items():
                        if section in {"messages", "tools"}:
                            chat[section] = converted
                        else:
                            raw_sections[section] = converted

            # Unknown top-level keys are invalid for the scan, even when no selected rule
            # reads the chat. A declared namespace with an unread section remains untouched.
            unknown = sorted(set(chat) - {"messages", "tools"})
            if unknown:
                raise ConversationValidationError(
                    f"Conversation contains unsupported top-level keys: {unknown}"
                )
            conversation_supplied = "messages" in chat
            chat_read = legacy_chat or bool(read & (chat_surfaces - {"tools"}))
            if not chat_read:
                chat.pop("messages", None)
            if "tools" not in read and not legacy_chat:
                chat.pop("tools", None)
            chat.setdefault("messages", [])
            try:
                if not legacy_chat:
                    raw_messages, raw_tools = validate_conversation_top_level(chat)
                    if self.limits.enforce_limits:
                        total_size_preflight = preflight_conversation_total_size(
                            raw_messages, raw_tools, self.limits.max_total_size
                        )
                    validate_conversation(
                        chat,
                        parse_arguments=False,
                        max_nesting_depth=self.limits.max_nesting_depth,
                        allow_empty=(
                            not conversation_supplied
                            or not chat_read
                            or bool(raw_sections)
                            or bool(supplied_namespaces)
                            or bool(input_faults)
                            or bool(part_faults)
                            or any(key in data for key in self.input_adapters)
                        ),
                    )
            except ConversationValidationError as exc:
                if every_rule_reads(chat_surfaces):
                    raise
                part_faults.update(dict.fromkeys(chat_surfaces, exc))
                chat = {"messages": []}
                total_size_preflight = None
        except QuarryTimeoutError as exc:
            return preparation_timeout_result(exc)
        except ConversationValidationError as exc:
            message = str(exc)
            return ScanResult(
                file_path=file_path,
                rule_matches=[],
                scan_time=0.0,
                error=f"Conversation validation error: {message}",
                validation_error=message,
            )

        try:
            context = ScanContext(
                chat["messages"],
                chat.get("tools", []),
                self.limits,
                self.resource_manager,
                tool_call_types=self.tool_call_types,
                parameters=bound_parameters,
                parameter_specs={spec.name: spec for spec in parameter_schema},
                _total_size_preflight=total_size_preflight,
            )
        except QuarryTimeoutError as exc:
            return preparation_timeout_result(exc)
        except ConversationValidationError as exc:
            message = str(exc)
            return ScanResult(
                file_path=file_path,
                rule_matches=[],
                scan_time=elapsed_seconds(start_time),
                error=f"Conversation validation error: {message}",
                validation_error=message,
            )
        except Exception as exc:
            diagnostic = f"{type(exc).__name__}: {exc}"
            return ScanResult(
                file_path=file_path,
                rule_matches=[],
                scan_time=elapsed_seconds(start_time),
                error=f"Conversation preparation failed: {diagnostic}",
                error_category=ScanFailureCategory.PREPARATION,
                evaluation_error_categories={"conversation_preparation": _failure_category(exc)},
                evaluation_errors={"conversation_preparation": diagnostic},
            )

        # Argument JSON is decoded by a rule that reads named arguments. Raw wire types
        # and request-size limits have already been checked above.

        try:
            wanted = {section: value for section, value in raw_sections.items() if section in read}
            prepared = self.input_registry.prepare(
                wanted,
                self.limits,
                {section: reason for section, reason in input_faults.items() if section in read},
            )
            max_timeline_items = self.limits.max_timeline_items
            timeline_item_count = len(context.timeline) + sum(
                len(items) for items in prepared.lists.values()
            )
            if (
                self.limits.enforce_limits
                and max_timeline_items > 0
                and timeline_item_count > max_timeline_items
            ):
                raise ConversationValidationError(
                    f"scan produces {timeline_item_count} timeline items; limit is "
                    f"{max_timeline_items}"
                )
            missing_event_surfaces = {
                section
                for section in self.input_registry.event_surfaces
                if section not in raw_sections and section not in prepared.faults
            }
            context.extension_event_surfaces = dict(prepared.lists)
            context.extension_event_sequence = tuple(
                item for items in prepared.lists.values() for item in items
            )
            context.extension_state_values = dict(prepared.singles)
            context.input_faults = dict(prepared.faults)
            context.missing_extension_states = frozenset(
                section
                for section, value in context.extension_state_values.items()
                if isinstance(value, MissingInputState)
            )
            context.ordered_timeline = None
            if timeline_entries is not None:
                # A failed section already invalidates its readers. Its unusable
                # clock references must not invalidate independent unbounded flows.
                clock_sections = frozenset(wanted) - prepared.faults.keys() - part_faults.keys()
                timeline_entries = self.input_registry.timeline_read(
                    timeline_entries,
                    frozenset(clock_sections),
                    data,
                    chat_read and not bool(part_faults.keys() & (chat_surfaces - {"tools"})),
                )
                try:
                    context.ordered_timeline = self.input_registry.order_timeline(
                        context.timeline, prepared, timeline_entries, self.limits
                    )
                except ConversationValidationError as exc:
                    timeline_fault, timeline_entries = str(exc), None
        except ConversationValidationError as exc:
            message = str(exc)
            return ScanResult(
                file_path=file_path,
                rule_matches=[],
                scan_time=0.0,
                error=f"Input validation error: {message}",
                validation_error=message,
            )
        except QuarryTimeoutError as exc:
            return preparation_timeout_result(exc)
        except Exception as exc:
            diagnostic = type(exc).__name__
            return ScanResult(
                file_path=file_path,
                rule_matches=[],
                scan_time=0.0,
                error=f"Input preparation failed: {diagnostic}",
                error_category=ScanFailureCategory.PREPARATION,
                evaluation_error_categories={"input_preparation": _failure_category(exc)},
                evaluation_errors={"input_preparation": diagnostic},
            )

        if explore_selector is not None:
            explore = explore_selector(data)

        # Inputs exceeding a limit have been refused before any rule runs.

        # Explain/witness is produced by the DFA path (minimize_witness + build_rule_evidence
        # below), not by a ScanContext capture hook — no context.enable_capturing() on the
        # compiled engine.

        shared_input: dict[tuple[bool, bool], EvaluationInput] = {}

        def scan_input(include_extension_events: bool, use_mixed_timeline: bool) -> EvaluationInput:
            # Conversation-only flows retain their canonical clock even when the
            # host supplies unrelated extension events between two messages.
            key = (include_extension_events, use_mixed_timeline)
            if key not in shared_input:
                shared_input[key] = prepare_input(include_extension_events, use_mixed_timeline)
            return shared_input[key]

        @measured_local_work("prepare")
        def prepare_input(
            include_extension_events: bool, use_mixed_timeline: bool
        ) -> EvaluationInput:
            if include_extension_events and use_mixed_timeline:
                source = context
            else:
                source = context.copy()
                source.ordered_timeline = None
                if not include_extension_events:
                    source.extension_event_surfaces = {}
                    source.extension_event_sequence = ()
            return build_evaluation_input(source)

        async def evaluate_rule(rule_name: str, rule) -> dict[str, Any]:
            """Evaluate a single rule with isolated context."""
            rule_owner = local_work.owner_for(rule_name) if local_work is not None else None

            def prepare_rule_context() -> ScanContext:
                prepared = context.copy()
                # Retain cleanup before the accounting call can reject an overshoot.
                value_lifetimes.callback(prepared.close_message_values)
                return prepared

            if rule_owner is None:
                rule_ctx = prepare_rule_context()
            rule_timeout = self.limits.rule_timeout
            if self.config.config_version == 1 and self._rule_grounds_external(rule_name):
                rule_timeout = self.limits.inference_timeout

            if self.verbose:
                logger.debug(f"[EVAL] Evaluating rule: {rule_name}")

            artifact = self.compiled_rules[rule_name]
            tree = artifact.decision_tree
            record = ScanRecord()
            reports_path = decision_paths and tree is not None and tree.decomposed
            path_record = record if reports_path else None
            rule_start = monotonic()
            try:
                # Version 1 preserves its separate external-inference budget. Version 2 uses
                # one optional rule-wide budget for local work, limiter waits, retries, and
                # provider calls. The inspection deadline remains an independent upper bound.
                with (
                    evaluation_deadline(rule_timeout, f"Rule {rule_name} timeout"),
                    read_usage_scope(rule_name, scope=read_scope),
                    local_work_scope(rule_owner) if local_work is not None else nullcontext(),
                ):
                    selectors = artifact.read_surfaces
                    if faulty := sorted(selectors & part_faults.keys()):
                        raise part_faults[faulty[0]]
                    if faulty := sorted(selectors & context.input_faults.keys()):
                        raise ConversationValidationError(
                            "; ".join(context.input_faults[surface] for surface in faulty)
                        )
                    if missing := selectors & context.missing_extension_states:
                        raise ConversationValidationError(
                            "The conversation does not carry " + ", ".join(sorted(missing))
                        )
                    if rule_owner is not None:
                        rule_ctx = rule_owner.call("prepare", prepare_rule_context)
                    if (
                        timeline_fault is not None
                        and artifact.orders_input_items
                        and not flows_settled(
                            artifact,
                            scan_input(True, False),
                            self.pattern_backend,
                            raise_if_evaluation_expired,
                        )
                    ):
                        raise ConversationValidationError(timeline_fault)
                    if (
                        timeline_entries is None
                        and context.extension_event_sequence
                        and cross_source_flow_has_candidates(
                            artifact,
                            scan_input(True, False),
                            self.pattern_backend,
                            raise_if_evaluation_expired,
                        )
                    ):
                        raise ConversationValidationError(
                            "A timeline is required for before/after across the "
                            "conversation and input items"
                        )
                    uses_extension_events = bool(selectors & self.input_registry.event_surfaces)
                    evaluation_input = scan_input(
                        uses_extension_events,
                        uses_extension_events and timeline_entries is not None,
                    )
                    # A bad dynamic index cannot become a silent no-match or reach a provider.
                    self._reject_out_of_range_dynamic_indexes(artifact, rule_ctx.conversation)
                    warnings: list[str] = []
                    regex_backend = self.pattern_backend
                    detector = self._make_async_detector(
                        rule_ctx,
                        artifact=artifact,
                        explain=bool(enable_explain) or reports_path,
                        regex_backend=regex_backend,
                        value_details=bool(enable_explain),
                    )
                    collector = self._make_async_collector(
                        rule_ctx,
                        regex_backend=regex_backend,
                    )
                    active_deadline = current_evaluation_deadline()
                    effective_timeout = remaining_evaluation_time()
                    try:
                        async with asyncio.timeout(effective_timeout):
                            exec_result = await evaluate_async(
                                artifact,
                                evaluation_input,
                                async_detector=detector,
                                read_observer=grounding_read_observer(),
                                async_collector=collector,
                                warnings=warnings,
                                regex_backend=regex_backend,
                                # Witness minimization is O(witness²) DFA replays. Only pay it
                                # when explain evidence will actually be read; otherwise the match
                                # verdict is all we need and minimization is pure wasted work.
                                minimize_witness=bool(enable_explain),
                                time_left=remaining_evaluation_time,
                                # The verdict is decided inside the rule deadline; the
                                # evidence polish runs after it (below) and can only shorten
                                # the witness, never turn the verdict into a timeout.
                                defer_minimization=True,
                                record_trace=record_traces,
                                record=record,
                            )
                    except TimeoutError as e:
                        message = (
                            active_deadline.error_message
                            if active_deadline is not None
                            else f"Rule {rule_name} timeout"
                        )
                        raise QuarryTimeoutError(message) from e
                    ensure_local_work_authoritative()
                rule_elapsed = elapsed_seconds(rule_start)
                rule_ctx.evaluation_warnings.extend(warnings)

                return {
                    "rule_name": rule_name,
                    "matched": exec_result.matched,
                    "exec_result": exec_result,
                    "evaluation_input": evaluation_input,
                    "record": record,
                    "timing": rule_elapsed,
                    "warnings": rule_ctx.evaluation_warnings,
                    "timeout": False,
                    "error": None,
                    "metadata": rule.metadata,
                    "output": exec_result.output,
                    "decision_path": path_record,
                }

            except QuarryTimeoutError:
                logger.warning(
                    f"[TIMEOUT] Rule timed out: name={rule_name!r} timeout={rule_timeout}s"
                )
                if self.limits.fail_on_timeout:
                    logger.error(f"[ERROR] Re-raising rule timeout: name={rule_name!r}")
                    raise
                return {
                    "rule_name": rule_name,
                    "timeout": True,
                    "error": None,
                    "matched": False,
                    "decision_path": path_record,
                    "timing": elapsed_seconds(rule_start),
                }

            except Exception as e:
                logger.error(
                    f"[ERROR] Rule evaluation failed: name={rule_name!r} "
                    f"error_type={type(e).__name__}"
                )
                return {
                    "rule_name": rule_name,
                    "error": e,
                    "timeout": False,
                    "matched": False,
                    "decision_path": path_record,
                    "timing": elapsed_seconds(rule_start),
                }
            finally:
                partial_rule_timings[rule_name] = elapsed_seconds(rule_start)

        # Run rules in parallel (filter by subset if provided). Invalid empty subsets
        # were rejected above; keep the explicit None check so selection is exact.
        rules_to_run = (
            {name: rule for name, rule in self.loaded_rules.items() if name in rules_subset}
            if rules_subset is not None
            else self.loaded_rules
        )
        # An omitted source is unknown, not an observed empty source. Hosts can
        # pass an explicit empty conversation or [] when they have seen no facts.
        skipped_rules: list[str] = []
        selected_rules: dict[str, DSLRule] = {}
        conversation_surfaces = surface_names() - {"tools"}
        for name, rule in rules_to_run.items():
            artifact = self.compiled_rules[name]
            selectors = artifact.read_surfaces
            missing = selectors & missing_event_surfaces
            if (
                missing
                and missing <= artifact.clock_only_surfaces
                and clock_feeds_settled(
                    artifact,
                    missing,
                    scan_input(True, False),
                    self.pattern_backend,
                    raise_if_evaluation_expired,
                )
            ):
                missing = frozenset()
            if (not conversation_supplied and bool(selectors & conversation_surfaces)) or missing:
                skipped_rules.append(name)
            else:
                selected_rules[name] = rule
        rules_to_run = selected_rules
        call_limit = self.limits.max_model_calls if self.limits.enforce_limits else None
        with model_call_budget(call_limit, model_usage):
            tasks = [
                asyncio.create_task(evaluate_rule(name, rule))
                for name, rule in rules_to_run.items()
            ]
            try:
                results = await asyncio.gather(*tasks)
            except BaseException as error:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                if isinstance(error, QuarryTimeoutError):
                    timed_out = [
                        name
                        for (name, _rule), task in zip(rules_to_run.items(), tasks, strict=True)
                        if not task.cancelled() and isinstance(task.exception(), QuarryTimeoutError)
                    ]
                    error.with_scan_result(timeout_result(timed_out=timed_out))
                raise

        matches = []
        outputs = {}
        rule_timings = {}
        evaluation_errors: dict[str, str] = {}
        evaluation_error_categories: dict[str, ScanFailureCategory | str] = {}
        paths = {}
        verdicts = []

        for res in results:
            rule_name = res["rule_name"]
            rule_timings[rule_name] = res["timing"]
            if res["decision_path"] is not None:
                paths[rule_name] = res["decision_path"]

            if res.get("timeout"):
                timed_out_rules.append(rule_name)
                continue

            if res.get("error"):
                # Record the failure instead of silently dropping it (was fail-open): a rule
                # that raised produced no trustworthy verdict, so the scan is incomplete and
                # a guard must be able to fail closed on it.
                evaluation_errors[rule_name] = str(res["error"])
                evaluation_error_categories[rule_name] = _failure_category(res["error"])
                continue

            verdicts.append(res)
            if res.get("warnings"):
                context.evaluation_warnings.extend(res["warnings"])

            if res["matched"]:
                if self.verbose:
                    logger.info(f'[MATCH] Rule matched: name="{rule_name}"')
                matches.append(rule_name)
                if res.get("output") is not None:
                    outputs[rule_name] = res["output"]

        if self.verbose:
            logger.debug(
                f"[EVAL] Completed evaluation of {len(rules_to_run)} rules. Matches: {len(matches)}, Timeouts: {len(timed_out_rules)}"
            )

        async def gather_evidence() -> None:
            """The evidence the verdicts above leave for later, now that they are final: a
            match's minimal support, the values exploration and explanation read. Runs under
            the caller's evidence budget, and a failure leaves the evidence unminimized or
            absent, never a verdict changed."""

            # The full explanation needs every value; support alone needs only the verdict's.
            full = enable_explain is True

            def explores(res) -> bool:
                return res["exec_result"].explore is not None and (
                    full or (explore and res["decision_path"] is not None)
                )

            async def one(res) -> None:
                exec_result = res["exec_result"]
                try:
                    with (
                        read_usage_scope(res["rule_name"], scope=read_scope, phase="evidence"),
                        local_work_scope(local_work.owner_for(res["rule_name"]))
                        if local_work is not None
                        else nullcontext(),
                    ):
                        if exec_result.refine is not None:
                            exec_result = await exec_result.refine(remaining_evaluation_time)
                            res["exec_result"] = exec_result
                        if explores(res):
                            await exec_result.explore(full, remaining_evaluation_time)
                except Exception as error:
                    logger.debug(f'[EVIDENCE] stopped: rule="{res["rule_name"]}" error="{error}"')

            pending = [
                res for res in verdicts if res["exec_result"].refine is not None or explores(res)
            ]
            if pending:
                await asyncio.gather(*(one(res) for res in pending))

        def evidence() -> dict[str, Any]:
            """The outputs read from the evidence: each explained rule's evidence and each
            rule's runtime trace."""
            explanations = []
            rule_traces = {}
            for res in verdicts:
                rule_name = res["rule_name"]
                exec_result = res["exec_result"]
                artifact = self.compiled_rules[rule_name]
                # Non-matches keep their trace too: visualization needs false and skipped checks.
                if record_traces:
                    rule_traces[rule_name] = exec_result.witness
                if not enable_explain or (enable_explain == "support" and not exec_result.matched):
                    continue
                explanations.append(
                    build_evidence(
                        rule_name,
                        exec_result.matched,
                        res["record"],
                        artifact,
                        res["evaluation_input"],
                        trace=exec_result.witness,
                        captured_value=exec_result.captured_value,
                        model_results=exec_result.model_results,
                        formula_note=(
                            _formula_note(artifact)
                            if exec_result.matched
                            else _shape_note(artifact)
                        ),
                        with_atoms=enable_explain is True,
                    )
                )
            return {
                "explanations": explanations or None,
                "rule_traces": rule_traces or None,
            }

        def decision_path_records() -> dict[str, ScanRecord] | None:
            # Explain evidence may include generated text. Public decision records are
            # independently storable and retain only numeric/provenance evidence, including
            # when an explanation and a decision path are requested together.
            records: dict[str, ScanRecord] = {}
            for name, record in paths.items():
                entries = []
                for *fields, observed_evidence in record.entries:
                    if isinstance(observed_evidence, ModelResultEvidence) and (
                        observed_evidence.judge_reasons
                        or observed_evidence.omitted_judge_reasons
                        or observed_evidence.value_details is not None
                    ):
                        observed_evidence = replace(
                            observed_evidence,
                            judge_reasons=(),
                            omitted_judge_reasons=0,
                            value_details=None,
                        )
                    entries.append((*fields, observed_evidence))
                records[name] = replace(record, entries=entries)
            return records or None

        def scan_result(scan_time: float, *, include_evidence: bool = True) -> ScanResult:
            return ScanResult(
                file_path=file_path,
                rule_matches=matches,
                scan_time=scan_time,
                error=None,
                was_truncated=context.was_truncated,
                truncation_info=context.truncation_info if context.was_truncated else None,
                timed_out_rules=timed_out_rules if timed_out_rules else None,
                skipped_rules=skipped_rules or None,
                evaluation_errors=evaluation_errors if evaluation_errors else None,
                evaluation_error_categories=evaluation_error_categories or None,
                rule_timings=rule_timings if rule_timings else None,
                evaluation_warnings=context.evaluation_warnings
                if context.evaluation_warnings
                else None,
                outputs=outputs,
                decision_paths=decision_path_records(),
                model_usage=model_usage.snapshot(),
                **(evidence() if include_evidence else {}),
            )

        if deferred_evidence is not None:
            # The caller runs the evidence once every verdict of its request is final, as
            # part of this scan.
            scan = current_scan()
            read_owner = retain_read_usage()
            continued_head_plan = capture_head_plan()
            if read_owner is not None:
                value_lifetimes.callback(read_owner.close)

            async def finish(result: ScanResult) -> ScanResult:
                evidence_started = monotonic()
                try:
                    with (
                        scan_scope(scan),
                        resume_read_usage(read_owner),
                        resume_head_plan(continued_head_plan),
                        model_call_budget(call_limit, model_usage),
                    ):
                        await gather_evidence()
                except QuarryTimeoutError as error:
                    partial = replace(
                        result,
                        scan_time=add_durations(
                            result.scan_time,
                            elapsed_seconds(evidence_started),
                        ),
                        model_usage=model_usage.snapshot(),
                    )
                    transfer_result_scope(result, partial)
                    error.with_scan_result(partial)
                    raise
                return replace(
                    result,
                    scan_time=add_durations(
                        result.scan_time,
                        elapsed_seconds(evidence_started),
                    ),
                    decision_paths=decision_path_records(),
                    model_usage=model_usage.snapshot(),
                    **evidence(),
                )

            result = scan_result(elapsed_seconds(start_time), include_evidence=False)
            value_lifetimes.callback(retain_scan().close)
            continued_values = value_lifetimes.pop_all()
            owner = _DeferredEvidence(finish, continued_values.close)
            try:
                deferred_evidence.append(owner)
            except BaseException:
                owner.close()
                raise
            return result

        with (
            evidence_deadline(self.limits.explore_timeout),
            model_call_budget(call_limit, model_usage),
        ):
            await gather_evidence()
        return scan_result(elapsed_seconds(start_time))

    def scan_batch_data(
        self,
        conversations: list[dict[str, Any]],
        file_path: Path,
        enable_explain: ExplainLevel = False,
        *,
        logical_reads: bool = False,
        window_observations: bool = False,
    ) -> ScanResult:
        """Scan multiple conversations from a batch file."""
        if type(logical_reads) is not bool:
            raise ValueError("logical_reads must be a boolean")
        if type(window_observations) is not bool:
            raise ValueError("window_observations must be a boolean")
        if not (logical_reads or window_observations):
            return self._scan_batch_data(conversations, file_path, enable_explain)
        with collect_read_reports(
            logical_reads=logical_reads, window_observations=window_observations
        ) as reports:
            result = self._scan_batch_data(conversations, file_path, enable_explain)
        return reports.attach_combined(result)

    def _scan_batch_data(
        self,
        conversations: list[dict[str, Any]],
        file_path: Path,
        enable_explain: ExplainLevel,
    ) -> ScanResult:
        start_time = monotonic()
        all_matches = []
        all_outputs = {}
        all_evidence = []
        model_usage = ModelUsageLedger()
        total_scan_time = 0.0
        errors = []
        aggregated_timings = {}
        # Aggregate every child's completion signals so the batch's completion_state reflects
        # the WORST child: an invalid, truncated, skipped, or erroring conversation must block a
        # "complete" batch, or the batch fails open. Signals are conv-prefixed for provenance.
        agg_evaluation_errors: dict[str, str] = {}
        agg_error_categories: dict[str, ScanFailureCategory | str] = {}
        agg_skipped_rules: list[str] = []
        agg_timed_out_rules: list[str] = []
        agg_evaluation_warnings: list[str] = []
        agg_truncation_info: dict[str, str] = {}
        batch_was_truncated = False
        local_work_report = None

        # Fail closed on an empty batch: there is nothing to authoritatively scan, so a "clean"
        # (exit 0) result would be indistinguishable from a batch that ran and matched nothing.
        # Surface it as INVALID (completion_state == "invalid") instead.
        if not conversations:
            return ScanResult(
                file_path=file_path,
                rule_matches=[],
                scan_time=0.0,
                validation_error="Batch must contain at least one conversation",
                batch_size=0,
            )

        if self.verbose:
            logger.info(
                f"[STATUS] Processing {len(conversations)} conversations from batch file: {file_path}"
            )

        for i, conversation in enumerate(conversations):
            label = f"conv_{i + 1}"
            try:
                # A subclass may override scan_data with only (data, file_path); pass explain
                # only when it is requested so that override keeps working.
                result = (
                    self.scan_data(conversation, file_path, enable_explain)
                    if enable_explain
                    else self.scan_data(conversation, file_path)
                )
                if result.rule_matches:
                    prefixed_matches = [f"{label}:{rule}" for rule in result.rule_matches]
                    all_matches.extend(prefixed_matches)
                all_evidence.extend(
                    replace(evidence, rule_name=f"{label}:{evidence.rule_name}")
                    for evidence in result.explanations or ()
                )
                for rule_name, output in result.outputs.items():
                    all_outputs[f"{label}:{rule_name}"] = output
                total_scan_time += result.scan_time
                model_usage.merge(result.model_usage)
                if result.local_match_work is not None:
                    local_work_report = aggregate_local_match_work(
                        (local_work_report, result.local_match_work)
                    )

                if result.rule_timings:
                    for rule_name, timing in result.rule_timings.items():
                        if rule_name not in aggregated_timings:
                            aggregated_timings[rule_name] = []
                        aggregated_timings[rule_name].append(timing)

                # A child that failed whole-conversation validation never ran: record it so the
                # batch cannot report complete. (The batch itself ran, so it is INCOMPLETE, not
                # INVALID — that state is reserved for a batch that could not run at all.)
                if result.validation_error is not None:
                    agg_evaluation_errors[label] = (
                        f"invalid conversation: {result.validation_error}"
                    )
                    agg_error_categories[label] = ScanFailureCategory.INVALID_INPUT
                if result.evaluation_errors:
                    for rule_name, message in result.evaluation_errors.items():
                        agg_evaluation_errors[f"{label}:{rule_name}"] = message
                        agg_error_categories[f"{label}:{rule_name}"] = (
                            result._evaluation_failure_category(rule_name)
                        )
                if result.was_truncated:
                    batch_was_truncated = True
                    if result.truncation_info:
                        for key, message in result.truncation_info.items():
                            agg_truncation_info[f"{label}:{key}"] = message
                if result.skipped_rules:
                    agg_skipped_rules.extend(f"{label}:{rule}" for rule in result.skipped_rules)
                if result.evaluation_warnings:
                    agg_evaluation_warnings.extend(
                        f"{label}: {warning}" for warning in result.evaluation_warnings
                    )

                if result.error is not None:
                    errors.append(f"Conversation {i + 1}: {result.error}")
                    if result.validation_error is None:
                        agg_evaluation_errors[label] = result.error
                        agg_error_categories[label] = _category_from_metadata(result.error_category)

                if result.timed_out_rules:
                    agg_timed_out_rules.extend(f"{label}:{rule}" for rule in result.timed_out_rules)
                    for rule_name in result.timed_out_rules:
                        errors.append(f"Conversation {i + 1}: Rule {rule_name} timeout")
            except Exception as e:
                errors.append(f"Conversation {i + 1}: {str(e)}")
                partial = _raised_timeout_result(
                    e,
                    file_path=file_path,
                    scan_time=(
                        e.scan_result.scan_time
                        if isinstance(e, QuarryTimeoutError) and e.scan_result is not None
                        else 0.0
                    ),
                )
                if partial is not None:
                    total_scan_time += partial.scan_time
                    model_usage.merge(partial.model_usage)
                    if partial.local_match_work is not None:
                        local_work_report = aggregate_local_match_work(
                            (local_work_report, partial.local_match_work)
                        )
                    for rule_name, timing in (partial.rule_timings or {}).items():
                        aggregated_timings.setdefault(rule_name, []).append(timing)
                # An unexpected per-conversation failure is a non-authoritative result; make sure
                # it also blocks a complete batch even if nothing else set a completion signal.
                agg_evaluation_errors[label] = str(e)
                agg_error_categories[label] = _failure_category(e)

        avg_timings = {}
        for rule_name, timings in aggregated_timings.items():
            avg_timings[rule_name] = sum(timings) / len(timings)

        scan_time = elapsed_seconds(start_time)
        error_msg = "; ".join(errors) if errors else None

        return ScanResult(
            file_path=file_path,
            rule_matches=all_matches,
            scan_time=scan_time,
            outputs=all_outputs,
            error=error_msg,
            was_truncated=batch_was_truncated,
            truncation_info=agg_truncation_info or None,
            timed_out_rules=agg_timed_out_rules or None,
            skipped_rules=agg_skipped_rules or None,
            evaluation_errors=agg_evaluation_errors or None,
            evaluation_error_categories=agg_error_categories or None,
            rule_timings=avg_timings if avg_timings else None,
            evaluation_warnings=agg_evaluation_warnings or None,
            explanations=all_evidence or None,
            model_usage=model_usage.snapshot(),
            batch_size=len(conversations),
            local_match_work=local_work_report,
        )

    def scan_file(
        self,
        json_path: Path,
        enable_explain: ExplainLevel = False,
        *,
        logical_reads: bool = False,
        window_observations: bool = False,
    ) -> ScanResult:
        """Scan a single JSON file with loaded rules."""
        if type(logical_reads) is not bool:
            raise ValueError("logical_reads must be a boolean")
        if type(window_observations) is not bool:
            raise ValueError("window_observations must be a boolean")
        if not (logical_reads or window_observations):
            return self._scan_file(json_path, enable_explain)
        with collect_read_reports(
            logical_reads=logical_reads, window_observations=window_observations
        ) as reports:
            result = self._scan_file(json_path, enable_explain)
        return reports.attach_combined(result)

    def _scan_file(self, json_path: Path, enable_explain: ExplainLevel) -> ScanResult:
        start_time = monotonic()

        if self.verbose:
            logger.info(f"[STATUS] Scanning file: {json_path}")
        try:
            with open(json_path, "rb") as f:
                data = orjson.loads(f.read())

        except Exception as e:
            return ScanResult(
                file_path=json_path,
                rule_matches=[],
                scan_time=elapsed_seconds(start_time),
                error=str(e),
                error_category=ScanFailureCategory.INPUT_READ,
            )

        try:
            if self.batch_mode and isinstance(data, list):
                return self.scan_batch_data(data, json_path, enable_explain)
            return self.scan_data(data, json_path, enable_explain)
        except Exception as e:
            partial = _raised_timeout_result(
                e,
                file_path=json_path,
                scan_time=elapsed_seconds(start_time),
            )
            if partial is not None:
                return partial
            return ScanResult(
                file_path=json_path,
                rule_matches=[],
                scan_time=elapsed_seconds(start_time),
                error=str(e),
                error_category=_failure_category(e),
            )

    def scan_directory(
        self,
        directory: Path,
        enable_explain: ExplainLevel = False,
        *,
        logical_reads: bool = False,
        window_observations: bool = False,
    ) -> list[ScanResult]:
        """Scan all JSON files in a directory."""
        if type(logical_reads) is not bool:
            raise ValueError("logical_reads must be a boolean")
        if type(window_observations) is not bool:
            raise ValueError("window_observations must be a boolean")
        results = []
        pattern = "**/*.json" if self.recursive else "*.json"
        files = sorted(directory.glob(pattern))

        if self.verbose:
            logger.info(f"[STATUS] Scanning {len(files)} files in directory: {directory}")
        else:
            print(f"Scanning {len(files)} files in {directory}", flush=True)

        for i, json_file in enumerate(files, 1):
            if not self.verbose:
                print(f"[{i}/{len(files)}] {json_file.name}", flush=True)
            results.append(
                self.scan_file(
                    json_file,
                    enable_explain,
                    **({"logical_reads": True} if logical_reads else {}),
                    **({"window_observations": True} if window_observations else {}),
                )
                if logical_reads or window_observations
                else self.scan_file(json_file, enable_explain)
            )
        return results
