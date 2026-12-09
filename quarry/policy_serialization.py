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

"""Versioned, data-only serialization for :class:`quarry.policy.CompiledPolicy`.

The host authenticates stored artifacts before passing them to this module. The loader
therefore restores compiler-owned data and checks runtime compatibility; it does not
recompile source or attempt to prove that arbitrary input could have been compiler output.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import orjson

from quarry.config import QuarryConfig
from quarry.engine import temporal as T
from quarry.engine.artifacts import dfa_hash
from quarry.engine.atoms import (
    MAX_MODEL_EXPRESSION_DEPTH,
    MAX_MODEL_EXPRESSION_FANOUT,
    MAX_MODEL_EXPRESSION_NODES,
    AtomDomain,
    AtomSpec,
    Cost,
    ModelExpression,
    StringSemantics,
    is_message_group_expression,
    minimum_model_expression_cost,
    model_expression_requires_model,
    validate_constructed_message_graph,
    validate_model_expression,
    validate_transform_expression_graph,
)
from quarry.engine.captures import CaptureBind, CapturePlan, CaptureTest, ElementPlan
from quarry.engine.collect import CollectPlan
from quarry.engine.contracts import (
    COMPILER_VERSION,
    MAX_COMPUTED_CONDITION_DEPTH,
    MAX_COMPUTED_CONDITIONS,
    MAX_NESTED_RULE_CHECKS,
    MAX_NESTED_RULE_DEPTH,
    ClosedPlan,
    CompiledRuleArtifact,
    ComputedConditionPlan,
    DecisionTree,
    FlowCandidate,
    FlowRequirement,
    ToolQuantifierPlan,
    TreeNode,
)
from quarry.engine.decision import boot_diagram_is_decided
from quarry.engine.pattern_checks import PatternCheck, declared_check_names
from quarry.engine.symbolic_dfa import DFA, DFAState, Guard, GuardLeaf, GuardNode
from quarry.integrations.resources import requirements_from_artifact
from quarry.language.runtime import surface_names
from quarry.policy import CompiledPolicy, _canonical_sha256
from quarry.rule_versioning import check_rule_compatibility
from quarry.scanner import DSLScanner
from quarry.types.adapter_transforms import adapter_transform_reference_parts
from quarry.types.exceptions import RuleCompatibilityError
from quarry.types.parameters import ParameterSpec, validate_parameter_values
from quarry.types.rules import DSLRule
from quarry.types.transforms import MAX_TRANSFORM_CHAIN, ContentTransform

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

FORMAT_KIND = "quarry.compiled-policy"
FORMAT_VERSION = 12
_WIRE_SCHEMAS: list[tuple[type[DataclassInstance], set[str]]] = []
_RESOURCE_REQUIREMENT_KEYS = frozenset(
    {
        "llm_models",
        "llm_score_models",
        "llm_complete_models",
        "llm_token_models",
        "model_classification_models",
        "legacy_model_classification_models",
        "model_span_models",
        "text_resources",
        "model_operations",
        "model_trim_limits",
        "transforms",
    }
)


def _wire_fields(
    dataclass_type: type[DataclassInstance], names: str, *, unserialized: str = ""
) -> set[str]:
    """Pin the internal dataclass shape represented by the current format version.

    ``unserialized`` names fields deliberately left off the wire; they load as defaults.
    """

    expected = set(names.split())
    _WIRE_SCHEMAS.append((dataclass_type, expected | set(unserialized.split())))
    return expected


def _check_wire_schemas() -> None:
    """Stop serialization work when internal shapes outgrow the current format version."""

    for dataclass_type, expected in _WIRE_SCHEMAS:
        if {item.name for item in fields(dataclass_type)} != expected:
            raise RuntimeError(
                f"{dataclass_type.__name__} changed without updating compiled-policy "
                f"format v{FORMAT_VERSION}"
            )


_TOP_LEVEL_KEYS = {
    "kind",
    "format_version",
    "config_version",
    "source_sha256",
    "policy_digest",
    "policy_parameters",
    "text_resources",
    "models",
    "rule",
}
_RULE_KEYS = {"metadata", "artifact"}
_ARTIFACT_KEYS = _wire_fields(
    CompiledRuleArtifact,
    "rule_name dfa dfa_hash compiler_version atom_specs temporal notes "
    "capture_plan parameter_schema collect_plan tool_quantifiers closed_conditions computed_conditions "
    "full_trace_proof decision_tree split_checks flow_requirements declared_resources declared_pattern_checks",
    unserialized="node_atom_ids",
)
_FLOW_REQUIREMENT_FIELDS = _wire_fields(
    FlowRequirement,
    "candidates ambient_surfaces static_formula static_sustained clock_surfaces",
)
_TOOL_QUANTIFIER_FIELDS = _wire_fields(ToolQuantifierPlan, "body kind body_source_nodes")
_CLOSED_PLAN_FIELDS = _wire_fields(ClosedPlan, "dfa")
_COMPUTED_PLAN_FIELDS = _wire_fields(ComputedConditionPlan, "source artifact")
_DECISION_TREE_FIELDS = _wire_fields(DecisionTree, "nodes")
_TREE_NODE_FIELDS = _wire_fields(TreeNode, "atom_id label source_node")
_DFA_KEYS = {
    "formula_name",
    "atoms",
    "initial_state",
    "states",
    "guard_nodes",
    "normal_roots",
    "final_roots",
}
_ATOM_FIELDS = _wire_fields(
    AtomSpec,
    "domain selector value_expr_key predicate patterns string_semantics op number cost "
    "detector detector_arg class_index threshold detector_model constitution "
    "constitution_is_ref chunk_max_tokens chunk_combine chunk_scalar chunk_inner_op "
    "chunk_inner_number evidence_policy parameter_names ordinal no_pair_reachability "
    "slice_start slice_stop is_slice input_pipeline constructed_input "
    "constructed_field_paths model_expression atom_id",
)
_STRING_SEMANTICS_FIELDS = _wire_fields(
    StringSemantics,
    "case_insensitive fullword base64 is_regex decode normalize list_mode checks",
)
_MODEL_EXPRESSION_FIELDS = _wire_fields(ModelExpression, "kind value children")
_CAPTURE_BIND_FIELDS = _wire_fields(
    CaptureBind,
    "surface field patterns is_regex case_insensitive fullword base64 window_start window_stop name checks",
)
_CAPTURE_TEST_FIELDS = _wire_fields(CaptureTest, "surface field case_insensitive")
_CAPTURE_PLAN_FIELDS = _wire_fields(
    CapturePlan,
    "var bind test bind_atom_id ref_atom_id bind_atom_ids ref_atom_ids",
)
_ELEMENT_PLAN_FIELDS = _wire_fields(
    ElementPlan,
    "var surface at_atom_id ref_atom_ids window_start window_stop filter_atom_id filter_name "
    "own_step",
)
_COLLECT_PLAN_FIELDS = _wire_fields(
    CollectPlan,
    "variable item_type source local_predicate model_predicate has_external_work",
)
_PARAMETER_FIELDS = _wire_fields(ParameterSpec, "name type binding")
_wire_fields(DFA, "formula_name atoms states initial_state normal_guards final_guards")
_wire_fields(DFAState, "id key is_accepting is_rejecting")
_wire_fields(GuardNode, "node_id atom hi lo")
_wire_fields(GuardLeaf, "target")


def _fail(message: str) -> ValueError:
    return ValueError(f"invalid compiled policy: {message}")


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise _fail(f"{name} must be an object with string keys")
    return cast(dict[str, Any], value)


def _list(value: object, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise _fail(f"{name} must be an array")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise _fail(f"{name} must be a string")
    return value


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _fail(f"{name} must be an integer")
    return value


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise _fail(f"{name} must be a Boolean")
    return value


def _exact_keys(value: Mapping[str, object], expected: set[str], name: str) -> None:
    missing = sorted(expected - set(value))
    unknown = sorted(set(value) - expected)
    if missing or unknown:
        details = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if unknown:
            details.append("unknown " + ", ".join(unknown))
        raise _fail(
            f"{name} fields do not match format_version {FORMAT_VERSION}: " + "; ".join(details)
        )


def _sha256(value: object, name: str) -> str:
    text = _string(value, name)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise _fail(f"{name} must be a lowercase SHA-256 digest")
    return text


def _json_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {item.name: _json_value(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_json_value(item) for item in sorted(value)]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"compiled policy contains unsupported value {type(value).__name__}")


def _guard_table(dfa: DFA) -> tuple[list[list[Any] | None], list[int], list[int]]:
    nodes: list[list[Any] | None] = []
    references: dict[int, int] = {}

    def encode(guard: Guard) -> int:
        if isinstance(guard, GuardLeaf):
            return -(guard.target + 1)
        identity = id(guard)
        if identity in references:
            return references[identity]
        reference = len(nodes)
        references[identity] = reference
        nodes.append(None)
        nodes[reference] = [guard.atom, encode(guard.hi), encode(guard.lo)]
        return reference

    state_ids = [state.id for state in dfa.states]
    normal = [encode(dfa.normal_guards[state_id]) for state_id in state_ids]
    final = [encode(dfa.final_guards[state_id]) for state_id in state_ids]
    return nodes, normal, final


def _dfa_to_wire(dfa: DFA) -> dict[str, Any]:
    nodes, normal, final = _guard_table(dfa)
    return {
        "formula_name": dfa.formula_name,
        "atoms": list(dfa.atoms),
        "initial_state": dfa.initial_state,
        "states": [
            [state.id, state.key, state.is_accepting, state.is_rejecting] for state in dfa.states
        ],
        "guard_nodes": nodes,
        "normal_roots": normal,
        "final_roots": final,
    }


def _called_rule_path(path: tuple[int, ...], identity: int, count: list[int]) -> tuple[int, ...]:
    # Count each occurrence and track only ancestors, so shared siblings are not cycles.
    if identity in path:
        raise _fail("called-rule artifacts must not form a cycle")
    if len(path) > MAX_NESTED_RULE_DEPTH:
        raise _fail(f"called-rule depth exceeds {MAX_NESTED_RULE_DEPTH}")
    count[0] += 1
    if count[0] > MAX_NESTED_RULE_CHECKS:
        raise _fail(f"called-rule check count exceeds {MAX_NESTED_RULE_CHECKS}")
    return (*path, identity)


def _artifact_to_wire(
    artifact: CompiledRuleArtifact,
    *,
    _path: tuple[int, ...] = (),
    _count: list[int] | None = None,
    _computed_depth: int = 0,
    _computed_count: list[int] | None = None,
) -> dict[str, Any]:
    count = [0] if _count is None else _count
    computed_count = [0] if _computed_count is None else _computed_count
    if _computed_depth > MAX_COMPUTED_CONDITION_DEPTH:
        raise _fail(f"computed message condition depth exceeds {MAX_COMPUTED_CONDITION_DEPTH}")
    path = _called_rule_path(_path, id(artifact), count)
    computed_count[0] += len(artifact.computed_conditions)
    if computed_count[0] > MAX_COMPUTED_CONDITIONS:
        raise _fail(f"computed message condition count exceeds {MAX_COMPUTED_CONDITIONS}")
    return {
        "rule_name": artifact.rule_name,
        "dfa_hash": artifact.dfa_hash,
        "compiler_version": artifact.compiler_version,
        "temporal": artifact.temporal,
        "notes": list(artifact.notes),
        "atom_specs": [
            _json_value(artifact.atom_specs[atom_id]) for atom_id in sorted(artifact.atom_specs)
        ],
        "capture_plan": _capture_to_wire(artifact.capture_plan),
        "parameter_schema": [_json_value(spec) for spec in artifact.parameter_schema],
        "collect_plan": _json_value(artifact.collect_plan),
        "tool_quantifiers": [
            [atom_id, plan.kind, _boolean_formula_to_wire(plan.body), list(plan.body_source_nodes)]
            for atom_id, plan in sorted(artifact.tool_quantifiers.items())
        ],
        "closed_conditions": [
            [atom_id, _dfa_to_wire(plan.dfa)]
            for atom_id, plan in sorted(artifact.closed_conditions.items())
        ],
        "computed_conditions": [
            [
                atom_id,
                _json_value(plan.source),
                _artifact_to_wire(
                    plan.artifact,
                    _path=path,
                    _count=count,
                    _computed_depth=_computed_depth + 1,
                    _computed_count=computed_count,
                ),
            ]
            for atom_id, plan in sorted(artifact.computed_conditions.items())
        ],
        "full_trace_proof": artifact.full_trace_proof,
        "declared_resources": _json_value(artifact.declared_resources),
        "declared_pattern_checks": list(artifact.declared_pattern_checks),
        "decision_tree": _decision_tree_to_wire(artifact.decision_tree),
        "dfa": _dfa_to_wire(artifact.dfa),
        "split_checks": [
            [
                atom_id,
                _artifact_to_wire(
                    check,
                    _path=path,
                    _count=count,
                    _computed_depth=_computed_depth,
                    _computed_count=computed_count,
                ),
            ]
            for atom_id, check in sorted(artifact.split_checks.items())
        ],
        "flow_requirements": [
            _flow_requirement_to_wire(requirement) for requirement in artifact.flow_requirements
        ],
    }


def _flow_requirement_to_wire(requirement: FlowRequirement) -> dict[str, Any]:
    def optional(formula: T.Formula | None) -> dict[str, Any] | None:
        return None if formula is None else _boolean_formula_to_wire(formula)

    return {
        "candidates": [
            [candidate.surface, optional(candidate.formula)] for candidate in requirement.candidates
        ],
        "ambient_surfaces": list(requirement.ambient_surfaces),
        "static_formula": optional(requirement.static_formula),
        "static_sustained": [
            _boolean_formula_to_wire(formula) for formula in requirement.static_sustained
        ],
        "clock_surfaces": list(requirement.clock_surfaces),
    }


def _flow_requirements_from_wire(raw: object) -> tuple[FlowRequirement, ...]:
    requirements = []
    for index, item in enumerate(_list(raw, "rule.artifact.flow_requirements")):
        name = f"rule.artifact.flow_requirements[{index}]"
        value = _mapping(item, name)
        _exact_keys(value, _FLOW_REQUIREMENT_FIELDS, name)

        def optional(raw_formula: object, where: str) -> T.Formula | None:
            return None if raw_formula is None else _boolean_formula_from_wire(raw_formula, where)

        candidates = []
        for position, candidate in enumerate(_list(value["candidates"], f"{name}.candidates")):
            pair = _list(candidate, f"{name}.candidates[{position}]")
            if len(pair) != 2:
                raise _fail(f"{name}.candidates[{position}] must be [surface, formula]")
            candidates.append(
                FlowCandidate(
                    _string(pair[0], f"{name}.candidates[{position}][0]"),
                    optional(pair[1], f"{name}.candidates[{position}][1]"),
                )
            )
        requirements.append(
            FlowRequirement(
                candidates=tuple(candidates),
                ambient_surfaces=tuple(
                    _string(surface, f"{name}.ambient_surfaces")
                    for surface in _list(value["ambient_surfaces"], f"{name}.ambient_surfaces")
                ),
                static_formula=optional(value["static_formula"], f"{name}.static_formula"),
                static_sustained=tuple(
                    _boolean_formula_from_wire(formula, f"{name}.static_sustained")
                    for formula in _list(value["static_sustained"], f"{name}.static_sustained")
                ),
                clock_surfaces=tuple(
                    _string(surface, f"{name}.clock_surfaces")
                    for surface in _list(value["clock_surfaces"], f"{name}.clock_surfaces")
                ),
            )
        )
    return tuple(requirements)


def _decision_tree_to_wire(tree: DecisionTree | None) -> dict[str, Any] | None:
    if tree is None:
        return None
    return {"nodes": [[node.atom_id, node.label, node.source_node] for node in tree.nodes]}


def _decision_tree_from_wire(raw: object) -> DecisionTree:
    if raw is None:
        # The compiler gives every rule a tree; a policy without one is not its output.
        raise _fail("rule.artifact.decision_tree is required")
    value = _mapping(raw, "rule.artifact.decision_tree")
    _exact_keys(value, {"nodes"}, "rule.artifact.decision_tree")
    nodes = []
    for index, row in enumerate(_list(value["nodes"], "rule.artifact.decision_tree.nodes")):
        name = f"rule.artifact.decision_tree.nodes[{index}]"
        items = _list(row, name)
        if len(items) != 3:
            raise _fail(f"{name} must hold an atom, a label and a source node")
        atom_id, label, source_node = items
        nodes.append(
            TreeNode(
                atom_id=None if atom_id is None else _string(atom_id, f"{name}.atom_id"),
                label=_string(label, f"{name}.label"),
                source_node=(
                    None if source_node is None else _integer(source_node, f"{name}.source_node")
                ),
            )
        )
    if not nodes:
        raise _fail("rule.artifact.decision_tree.nodes must not be empty")
    return DecisionTree(tuple(nodes))


def _check_decision_tree(artifact: CompiledRuleArtifact) -> None:
    """Reject a tree whose checks are not the automaton's, so a walk cannot misread it.

    A decomposed tree's nodes are exactly the root automaton's atoms, each static and read
    at the boot step; any other tree is one node for the whole rule. What a node scores,
    measures and calls is read from its atom, so a file cannot state it differently."""

    tree = artifact.decision_tree
    assert tree is not None
    if not tree.decomposed:
        if len(tree.nodes) != 1:
            raise _fail("an undecomposed decision tree has one whole-rule node")
        return
    atoms = [node.atom_id for node in tree.nodes if node.atom_id is not None]
    if len(atoms) != len(tree.nodes):
        raise _fail("a decomposed decision tree's nodes must each name an atom")
    if artifact.capture_plan is not None or sorted(atoms) != sorted(artifact.dfa.atoms):
        raise _fail("a decomposed decision tree's nodes must be the root automaton's atoms")
    if any(artifact.atom_specs[atom_id].domain is not AtomDomain.STATIC for atom_id in atoms):
        raise _fail("a decomposed decision tree's checks must be static atoms")
    if not boot_diagram_is_decided(artifact.dfa):
        raise _fail("a decomposed decision tree's root must decide the verdict at boot")


def _boolean_formula_to_wire(formula: T.Formula) -> dict[str, Any]:
    match formula:
        case T.TrueConst():
            return {"kind": "true"}
        case T.FalseConst():
            return {"kind": "false"}
        case T.Atom(name):
            return {"kind": "atom", "atom_id": name}
        case T.Not(child):
            return {"kind": "not", "child": _boolean_formula_to_wire(child)}
        case T.And(left, right) | T.Or(left, right) | T.Implies(left, right):
            kind = type(formula).__name__.lower()
            return {
                "kind": kind,
                "left": _boolean_formula_to_wire(left),
                "right": _boolean_formula_to_wire(right),
            }
        case _:
            raise RuntimeError("compiled policy contains a non-Boolean formula")


def serialize_compiled_policy(policy: CompiledPolicy) -> bytes:
    """Serialize compiler output and policy-bound values without runtime state."""

    if any(spec.type == "text" for spec in policy.parameter_schema) or policy._text_resource_hashes:
        raise ValueError(
            "Text parameters and text_ref resources require a private evidence key; "
            "this compiled-policy format cannot serialize them safely"
        )
    _check_wire_schemas()
    scanner = policy._scanner
    artifact = scanner.compiled_rules[policy._rule_name]
    # Bound the artifact graph before traversing it to derive resources.
    artifact_wire = _artifact_to_wire(artifact)
    derived_requirements = requirements_from_artifact(artifact)
    mismatched_requirements = sorted(
        name
        for name in _RESOURCE_REQUIREMENT_KEYS
        if derived_requirements[name] != scanner.resource_requirements.get(name, set())
    )
    if mismatched_requirements:
        raise RuntimeError(
            "compiled artifact does not preserve runtime requirements for: "
            + ", ".join(mismatched_requirements)
        )
    rule = scanner.loaded_rules[policy._rule_name]
    payload = {
        "kind": FORMAT_KIND,
        "format_version": FORMAT_VERSION,
        "config_version": scanner.config.config_version,
        "source_sha256": policy._source_sha256,
        "policy_digest": policy.policy_digest,
        "policy_parameters": dict(policy.policy_parameters),
        "text_resources": dict(policy._text_resource_hashes),
        "models": dict(policy._model_hashes),
        "rule": {
            "metadata": dict(rule.metadata),
            "artifact": artifact_wire,
        },
    }
    if policy._input_hashes:
        payload["inputs"] = dict(policy._input_hashes)
    if policy._adapter_hashes:
        payload["adapters"] = dict(policy._adapter_hashes)
    if policy._omit_legacy_flow_requirements:
        if (
            artifact.flow_requirements
            or artifact.orders_input_items
            or (artifact.read_surfaces - surface_names())
        ):
            raise RuntimeError("cannot omit flow requirements from an input-aware artifact")
        del payload["rule"]["artifact"]["flow_requirements"]
    return orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)


def _model_expression_from_wire(raw: object, name: str) -> ModelExpression | None:
    if raw is None:
        return None

    count = 0

    def load(value_raw: object, path: str, depth: int) -> ModelExpression:
        nonlocal count
        if depth > MAX_MODEL_EXPRESSION_DEPTH:
            raise _fail(
                f"{name} exceeds {MAX_MODEL_EXPRESSION_DEPTH} nested model-expression levels"
            )
        count += 1
        if count > MAX_MODEL_EXPRESSION_NODES:
            raise _fail(f"{name} exceeds {MAX_MODEL_EXPRESSION_NODES} model-expression nodes")
        value = _mapping(value_raw, path)
        _exact_keys(value, _MODEL_EXPRESSION_FIELDS, path)
        raw_children = _list(value["children"], f"{path}.children")
        if len(raw_children) > MAX_MODEL_EXPRESSION_FANOUT:
            raise _fail(
                f"{path}.children exceeds {MAX_MODEL_EXPRESSION_FANOUT} model-expression children"
            )
        scalar = value["value"]
        if scalar is not None and not isinstance(scalar, str | int | float | bool):
            raise _fail(f"{path}.value must be a string, number, Boolean, or null")
        children = tuple(
            load(child, f"{path}.children[{index}]", depth + 1)
            for index, child in enumerate(raw_children)
        )
        return ModelExpression(
            kind=_string(value["kind"], f"{path}.kind"),
            value=scalar,
            children=children,
        )

    expression = load(raw, name, 1)
    try:
        validate_model_expression(expression)
        validate_constructed_message_graph(expression)
        validate_transform_expression_graph(
            expression,
            maximum=MAX_TRANSFORM_CHAIN,
            validate_plan=ContentTransform.from_canonical_json,
            validate_reference=adapter_transform_reference_parts,
        )
    except (TypeError, ValueError) as exc:
        raise _fail(f"{name} is invalid: {exc}") from exc
    return expression


def _required_model_expression(raw: object, name: str) -> ModelExpression:
    expression = _model_expression_from_wire(raw, name)
    if expression is None:
        raise _fail(f"{name} must be a model expression")
    return expression


def _atom_from_wire(raw: object, index: int, local_candidate_aliases=frozenset()) -> AtomSpec:
    name = f"rule.artifact.atom_specs[{index}]"
    value = _mapping(raw, name)
    _exact_keys(value, _ATOM_FIELDS, name)
    semantics = _mapping(value["string_semantics"], f"{name}.string_semantics")
    _exact_keys(semantics, _STRING_SEMANTICS_FIELDS, f"{name}.string_semantics")
    model_expression = _model_expression_from_wire(
        value["model_expression"], f"{name}.model_expression"
    )

    kwargs = dict(value)
    try:
        kwargs["domain"] = AtomDomain(value["domain"])
        kwargs["cost"] = Cost(value["cost"])
        if model_expression is not None:
            minimum_cost = minimum_model_expression_cost(model_expression, local_candidate_aliases)
            if minimum_cost is not Cost.PURE and kwargs["cost"] not in {minimum_cost, Cost.LLM}:
                raise ValueError("atom cost cannot hide work done by its model expression")
        checked_semantics = dict(semantics)
        checked_semantics["checks"] = tuple(
            _list(semantics["checks"], f"{name}.string_semantics.checks")
        )
        kwargs["string_semantics"] = StringSemantics(**checked_semantics)
        for field_name in ("patterns", "parameter_names", "constructed_field_paths"):
            kwargs[field_name] = tuple(_list(value[field_name], f"{name}.{field_name}"))
        if value["input_pipeline"] is not None:
            kwargs["input_pipeline"] = tuple(
                tuple(_list(step, f"{name}.input_pipeline[]"))
                for step in _list(value["input_pipeline"], f"{name}.input_pipeline")
            )
        kwargs["constructed_input"] = tuple(
            tuple(_list(turn, f"{name}.constructed_input[]"))
            for turn in _list(value["constructed_input"], f"{name}.constructed_input")
        )
        kwargs["model_expression"] = model_expression
        if model_expression is not None:
            free = set()
            local_calls = False
            pending = [(model_expression, frozenset())]
            while pending:
                node, bound = pending.pop()
                local_calls |= node.kind in {"call_count", "call_filter", "call_any", "call_all"}
                if node.kind == "binding" and node.value not in bound:
                    free.add(node.value)
                for index, child in enumerate(node.children):
                    local = bound
                    if index and node.kind in {
                        "map",
                        "message_map",
                        "message_select",
                        "split_any",
                        "span_filter",
                        "span_any",
                        "span_all",
                        "call_filter",
                        "call_any",
                        "call_all",
                    }:
                        local = bound | {node.value}
                    pending.append((child, local))
            if local_calls and (
                len(free) > 1 or bool(free) != (kwargs["domain"] is AtomDomain.EVENT)
            ):
                raise ValueError("local call bindings must match the current-event domain")
        return AtomSpec(**kwargs)
    except (TypeError, ValueError) as exc:
        raise _fail(f"{name} is incompatible with format_version {FORMAT_VERSION}") from exc


def _capture_to_wire(plan: object | None) -> dict[str, Any] | None:
    if plan is None:
        return None
    if isinstance(plan, ElementPlan):
        return {
            "kind": "element",
            **_json_value(plan),
            "own_step": _boolean_formula_to_wire(plan.own_step),
        }
    return {"kind": "value", **_json_value(plan)}


def _optional_integer(value: object, name: str) -> int | None:
    return None if value is None else _integer(value, name)


def _capture_from_wire(raw: object) -> CapturePlan | ElementPlan | None:
    if raw is None:
        return None
    value = _mapping(raw, "rule.artifact.capture_plan")
    kind = value.get("kind")
    if kind == "element":
        _exact_keys(value, _ELEMENT_PLAN_FIELDS | {"kind"}, "rule.artifact.capture_plan")
        return ElementPlan(
            var=_string(value["var"], "rule.artifact.capture_plan.var"),
            surface=_string(value["surface"], "rule.artifact.capture_plan.surface"),
            at_atom_id=_string(value["at_atom_id"], "rule.artifact.capture_plan.at_atom_id"),
            ref_atom_ids=frozenset(
                _string(item, "rule.artifact.capture_plan.ref_atom_ids[]")
                for item in _list(value["ref_atom_ids"], "rule.artifact.capture_plan.ref_atom_ids")
            ),
            window_start=_optional_integer(
                value["window_start"], "rule.artifact.capture_plan.window_start"
            ),
            window_stop=_optional_integer(
                value["window_stop"], "rule.artifact.capture_plan.window_stop"
            ),
            filter_atom_id=_string(
                value["filter_atom_id"], "rule.artifact.capture_plan.filter_atom_id"
            ),
            filter_name=_string(value["filter_name"], "rule.artifact.capture_plan.filter_name"),
            own_step=_boolean_formula_from_wire(
                value["own_step"], "rule.artifact.capture_plan.own_step"
            ),
        )
    if kind != "value":
        raise _fail("rule.artifact.capture_plan.kind must be 'value' or 'element'")
    _exact_keys(value, _CAPTURE_PLAN_FIELDS | {"kind"}, "rule.artifact.capture_plan")
    bind = _mapping(value["bind"], "rule.artifact.capture_plan.bind")
    test = _mapping(value["test"], "rule.artifact.capture_plan.test")
    _exact_keys(bind, _CAPTURE_BIND_FIELDS, "rule.artifact.capture_plan.bind")
    _exact_keys(test, _CAPTURE_TEST_FIELDS, "rule.artifact.capture_plan.test")
    return CapturePlan(
        var=_string(value["var"], "rule.artifact.capture_plan.var"),
        bind=CaptureBind(
            surface=_string(bind["surface"], "rule.artifact.capture_plan.bind.surface"),
            field=_string(bind["field"], "rule.artifact.capture_plan.bind.field"),
            patterns=tuple(_list(bind["patterns"], "rule.artifact.capture_plan.bind.patterns")),
            is_regex=_boolean(bind["is_regex"], "rule.artifact.capture_plan.bind.is_regex"),
            case_insensitive=_boolean(
                bind["case_insensitive"], "rule.artifact.capture_plan.bind.case_insensitive"
            ),
            fullword=_boolean(bind["fullword"], "rule.artifact.capture_plan.bind.fullword"),
            base64=_boolean(bind["base64"], "rule.artifact.capture_plan.bind.base64"),
            checks=tuple(_list(bind["checks"], "rule.artifact.capture_plan.bind.checks")),
            window_start=_optional_integer(
                bind["window_start"], "rule.artifact.capture_plan.bind.window_start"
            ),
            window_stop=_optional_integer(
                bind["window_stop"], "rule.artifact.capture_plan.bind.window_stop"
            ),
            name=_string(bind["name"], "rule.artifact.capture_plan.bind.name"),
        ),
        test=CaptureTest(
            surface=_string(test["surface"], "rule.artifact.capture_plan.test.surface"),
            field=_string(test["field"], "rule.artifact.capture_plan.test.field"),
            case_insensitive=_boolean(
                test["case_insensitive"], "rule.artifact.capture_plan.test.case_insensitive"
            ),
        ),
        bind_atom_id=_string(value["bind_atom_id"], "rule.artifact.capture_plan.bind_atom_id"),
        ref_atom_id=_string(value["ref_atom_id"], "rule.artifact.capture_plan.ref_atom_id"),
        bind_atom_ids=frozenset(
            _list(value["bind_atom_ids"], "rule.artifact.capture_plan.bind_atom_ids")
        ),
        ref_atom_ids=frozenset(
            _list(value["ref_atom_ids"], "rule.artifact.capture_plan.ref_atom_ids")
        ),
    )


def _collect_from_wire(raw: object) -> CollectPlan | None:
    if raw is None:
        return None
    value = _mapping(raw, "rule.artifact.collect_plan")
    _exact_keys(value, _COLLECT_PLAN_FIELDS, "rule.artifact.collect_plan")
    source = _required_model_expression(value["source"], "rule.artifact.collect_plan.source")
    local_predicate = _required_model_expression(
        value["local_predicate"], "rule.artifact.collect_plan.local_predicate"
    )
    model_predicate = _model_expression_from_wire(
        value["model_predicate"], "rule.artifact.collect_plan.model_predicate"
    )
    try:
        additional_roots = (
            local_predicate,
            *((model_predicate,) if model_predicate is not None else ()),
        )
        validate_constructed_message_graph(
            source,
            additional_roots=additional_roots,
        )
        validate_transform_expression_graph(
            source,
            maximum=MAX_TRANSFORM_CHAIN,
            validate_plan=ContentTransform.from_canonical_json,
            validate_reference=adapter_transform_reference_parts,
            additional_roots=additional_roots,
        )
    except (TypeError, ValueError) as exc:
        raise _fail(f"rule.artifact.collect_plan is invalid: {exc}") from exc
    if model_expression_requires_model(local_predicate):
        raise _fail("rule.artifact.collect_plan local predicate cannot call a model")
    has_external_work = _boolean(
        value["has_external_work"], "rule.artifact.collect_plan.has_external_work"
    )
    if not has_external_work and any(
        model_expression_requires_model(root) for root in (source, *additional_roots)
    ):
        raise _fail("rule.artifact.collect_plan model work requires has_external_work")
    return CollectPlan(
        variable=_string(value["variable"], "rule.artifact.collect_plan.variable"),
        item_type=_string(value["item_type"], "rule.artifact.collect_plan.item_type"),
        source=source,
        local_predicate=local_predicate,
        model_predicate=model_predicate,
        has_external_work=has_external_work,
    )


def _dfa_from_wire(raw: object, where: str = "rule.artifact.dfa") -> DFA:
    value = _mapping(raw, where)
    _exact_keys(value, _DFA_KEYS, where)
    atoms = [
        _string(atom, "rule.artifact.dfa.atoms[]")
        for atom in _list(value["atoms"], "rule.artifact.dfa.atoms")
    ]
    declared_atoms = set(atoms)
    if len(declared_atoms) != len(atoms):
        raise _fail("rule.artifact.dfa.atoms contains duplicate atom ids")
    states = []
    for index, raw_state in enumerate(_list(value["states"], "rule.artifact.dfa.states")):
        row = _list(raw_state, f"rule.artifact.dfa.states[{index}]")
        if len(row) != 4:
            raise _fail(f"rule.artifact.dfa.states[{index}] must have four values")
        state_id = _integer(row[0], f"rule.artifact.dfa.states[{index}].id")
        if state_id != index:
            raise _fail("DFA state ids must be contiguous and ordered from zero")
        states.append(
            DFAState(
                id=state_id,
                key=_string(row[1], f"rule.artifact.dfa.states[{index}].key"),
                is_accepting=_boolean(row[2], f"rule.artifact.dfa.states[{index}].is_accepting"),
                is_rejecting=_boolean(row[3], f"rule.artifact.dfa.states[{index}].is_rejecting"),
            )
        )
    if not states:
        raise _fail("rule.artifact.dfa.states must not be empty")

    initial_state = _integer(value["initial_state"], "rule.artifact.dfa.initial_state")
    if not 0 <= initial_state < len(states):
        raise _fail("rule.artifact.dfa.initial_state references a missing state")
    node_rows = _list(value["guard_nodes"], "rule.artifact.dfa.guard_nodes")
    normal_roots = _list(value["normal_roots"], "rule.artifact.dfa.normal_roots")
    final_roots = _list(value["final_roots"], "rule.artifact.dfa.final_roots")
    if len(normal_roots) != len(states) or len(final_roots) != len(states):
        raise _fail("DFA guard-root counts must match the state count")

    leaves = [GuardLeaf(target=state.id) for state in states]
    nodes: dict[int, GuardNode] = {}
    visiting: set[int] = set()

    def decode(reference_value: object, name: str) -> Guard:
        reference = _integer(reference_value, name)
        if reference < 0:
            target = -reference - 1
            if not 0 <= target < len(leaves):
                raise _fail(f"{name} targets missing state {target}")
            return leaves[target]
        if not 0 <= reference < len(node_rows):
            raise _fail(f"{name} references missing guard node {reference}")
        if reference in nodes:
            return nodes[reference]
        if reference in visiting:
            raise _fail("DFA guard graph contains a cycle")
        visiting.add(reference)
        row = _list(node_rows[reference], f"rule.artifact.dfa.guard_nodes[{reference}]")
        if len(row) != 3:
            raise _fail(f"rule.artifact.dfa.guard_nodes[{reference}] must have three values")
        atom = _string(row[0], f"rule.artifact.dfa.guard_nodes[{reference}].atom")
        if atom not in declared_atoms:
            raise _fail(
                f"rule.artifact.dfa.guard_nodes[{reference}].atom "
                "must be declared in rule.artifact.dfa.atoms"
            )
        node = GuardNode(
            node_id=reference,
            atom=atom,
            hi=decode(row[1], f"rule.artifact.dfa.guard_nodes[{reference}].hi"),
            lo=decode(row[2], f"rule.artifact.dfa.guard_nodes[{reference}].lo"),
        )
        visiting.remove(reference)
        nodes[reference] = node
        return node

    try:
        normal = {
            index: decode(reference, f"rule.artifact.dfa.normal_roots[{index}]")
            for index, reference in enumerate(normal_roots)
        }
        final = {
            index: decode(reference, f"rule.artifact.dfa.final_roots[{index}]")
            for index, reference in enumerate(final_roots)
        }
    except RecursionError as exc:
        raise _fail("DFA guard graph exceeds the supported nesting depth") from exc
    if len(nodes) != len(node_rows):
        raise _fail("DFA guard table contains unreachable nodes")
    return DFA(
        formula_name=_string(value["formula_name"], "rule.artifact.dfa.formula_name"),
        atoms=atoms,
        states=states,
        initial_state=initial_state,
        normal_guards=normal,
        final_guards=final,
    )


def _parameter_schema_from_wire(raw: object) -> tuple[ParameterSpec, ...]:
    result = []
    for index, item in enumerate(_list(raw, "rule.artifact.parameter_schema")):
        name = f"rule.artifact.parameter_schema[{index}]"
        value = _mapping(item, name)
        _exact_keys(value, _PARAMETER_FIELDS, name)
        parameter_type = _string(value["type"], f"{name}.type")
        binding = _string(value["binding"], f"{name}.binding")
        if parameter_type not in {"number", "text"} or binding not in {"policy", "scan"}:
            raise _fail(f"{name} has an unsupported type or binding")
        result.append(
            ParameterSpec(
                name=_string(value["name"], f"{name}.name"),
                type=parameter_type,  # type: ignore[arg-type]
                binding=binding,  # type: ignore[arg-type]
            )
        )
    if len({spec.name for spec in result}) != len(result):
        raise _fail("parameter schema contains duplicate names")
    return tuple(result)


def _boolean_formula_from_wire(raw: object, name: str) -> T.Formula:
    value = _mapping(raw, name)
    kind = _string(value.get("kind"), f"{name}.kind")
    if kind == "true":
        _exact_keys(value, {"kind"}, name)
        return T.TRUE
    if kind == "false":
        _exact_keys(value, {"kind"}, name)
        return T.FALSE
    if kind == "atom":
        _exact_keys(value, {"kind", "atom_id"}, name)
        return T.Atom(_string(value["atom_id"], f"{name}.atom_id"))
    if kind == "not":
        _exact_keys(value, {"kind", "child"}, name)
        return T.Not(_boolean_formula_from_wire(value["child"], f"{name}.child"))
    if kind in {"and", "or", "implies"}:
        _exact_keys(value, {"kind", "left", "right"}, name)
        left = _boolean_formula_from_wire(value["left"], f"{name}.left")
        right = _boolean_formula_from_wire(value["right"], f"{name}.right")
        return {"and": T.And, "or": T.Or, "implies": T.Implies}[kind](left, right)
    raise _fail(f"{name}.kind {kind!r} is unsupported")


def _tool_quantifiers_from_wire(raw: object) -> dict[str, ToolQuantifierPlan]:
    result: dict[str, ToolQuantifierPlan] = {}
    for index, entry in enumerate(_list(raw, "rule.artifact.tool_quantifiers")):
        name = f"rule.artifact.tool_quantifiers[{index}]"
        row = _list(entry, name)
        if len(row) != 4:
            raise _fail(f"{name} must contain an atom id, kind, Boolean body, and source nodes")
        atom_id = _string(row[0], f"{name}.atom_id")
        if atom_id in result:
            raise _fail(f"{name} duplicates atom id {atom_id!r}")
        kind = _string(row[1], f"{name}.kind")
        if kind not in {"any", "all"}:
            raise _fail(f"{name}.kind must be 'any' or 'all'")
        source_nodes = tuple(
            _integer(source, f"{name}.source_nodes[{source_index}]") if source is not None else None
            for source_index, source in enumerate(_list(row[3], f"{name}.source_nodes"))
        )
        result[atom_id] = ToolQuantifierPlan(
            _boolean_formula_from_wire(row[2], f"{name}.body"),
            "any" if kind == "any" else "all",
            source_nodes,
        )
    return result


def _closed_conditions_from_wire(raw: object) -> dict[str, ClosedPlan]:
    result: dict[str, ClosedPlan] = {}
    for index, entry in enumerate(_list(raw, "rule.artifact.closed_conditions")):
        name = f"rule.artifact.closed_conditions[{index}]"
        row = _list(entry, name)
        if len(row) != 2:
            raise _fail(f"{name} must contain an atom id and an automaton")
        atom_id = _string(row[0], f"{name}.atom_id")
        if atom_id in result:
            raise _fail(f"{name} duplicates atom id {atom_id!r}")
        result[atom_id] = ClosedPlan(_dfa_from_wire(row[1], f"{name}.dfa"))
    return result


def _check_closed_conditions(artifact: CompiledRuleArtifact) -> None:
    """Every closed atom a run reads, in an automaton or a tools body, has the automaton
    that decides it, and no closed part reads its own atom."""
    closed = artifact.closed_conditions
    specs = artifact.atom_specs

    def reads(atoms) -> set[str]:
        """``atoms`` and the atoms of the tools bodies among them."""
        plans = artifact.tool_quantifiers
        return set(atoms).union(*(T.atoms_of(plans[a].body) for a in atoms if a in plans))

    read = reads(artifact.automaton_atoms)
    if set(closed) - read:
        raise _fail("closed condition ids must be read by an automaton")
    if any(specs[atom_id].predicate != "closed" for atom_id in closed):
        raise _fail("closed condition ids must have closed specifications")
    if any(specs[atom_id].predicate == "closed" for atom_id in read - set(closed)):
        raise _fail("closed atoms must have a closed condition")
    done: set[str] = set()

    def visit(atom_id: str, path: tuple[str, ...]) -> None:
        if atom_id in path:
            raise _fail("closed conditions must not read themselves")
        if atom_id in done:
            return
        for inner in reads(closed[atom_id].dfa.atoms) & set(closed):
            visit(inner, (*path, atom_id))
        done.add(atom_id)

    for atom_id in closed:
        visit(atom_id, ())


def _split_checks_from_wire(
    raw: object,
    inputs: frozenset[str],
    path: tuple[int, ...],
    count: list[int],
    computed_depth: int,
    computed_count: list[int],
    local_candidate_aliases=frozenset(),
) -> dict[str, CompiledRuleArtifact]:
    checks: dict[str, CompiledRuleArtifact] = {}
    for index, entry in enumerate(_list(raw, "rule.artifact.split_checks")):
        name = f"rule.artifact.split_checks[{index}]"
        row = _list(entry, name)
        if len(row) != 2:
            raise _fail(f"{name} must contain an atom id and an artifact")
        atom_id = _string(row[0], f"{name}.atom_id")
        if atom_id in checks:
            raise _fail(f"{name} duplicates atom id {atom_id!r}")
        checks[atom_id] = _artifact_from_wire(
            row[1],
            inputs,
            _path=path,
            _count=count,
            _computed_depth=computed_depth,
            _computed_count=computed_count,
            local_candidate_aliases=local_candidate_aliases,
        )
    return checks


def _check_split_checks(artifact: CompiledRuleArtifact) -> None:
    read = set(artifact.automaton_atoms)
    for atom_id in tuple(read):
        if plan := artifact.tool_quantifiers.get(atom_id):
            read.update(T.atoms_of(plan.body))
    splits = {
        atom_id
        for atom_id in read
        if atom_id in artifact.atom_specs and artifact.atom_specs[atom_id].detector == "split"
    }
    if set(artifact.split_checks) != splits:
        raise _fail("split checks must match the split atoms the automata read")
    for atom_id, check in artifact.split_checks.items():
        spec = artifact.atom_specs[atom_id]
        if (
            spec.predicate != "external"
            or spec.detector_arg != "any"
            or spec.model_expression is None
        ):
            raise _fail("a split atom must carry a called-check messages expression")
        minimum_cost = max(
            (child.cost for child in check.atom_specs.values()),
            key=lambda cost: cost.rank,
            default=Cost.PURE,
        )
        if model_expression_requires_model(spec.model_expression):
            minimum_cost = max(minimum_cost, Cost.LLM, key=lambda cost: cost.rank)
        if spec.cost.rank < minimum_cost.rank:
            raise _fail("a split atom cost cannot hide work done by its called check")
        if (
            len(spec.patterns) != 2
            or spec.patterns[1] != check.dfa_hash
            or (check.dfa_hash != dfa_hash(check.dfa, check.compiler_version))
        ):
            raise _fail("a split atom must name the check it carries")


def _declared_resources_from_wire(raw: object) -> dict[str, frozenset]:
    """Declared preparation requirements are metadata, never dispatch instructions."""
    value = _mapping(raw, "declared_resources")
    if set(value) - (_RESOURCE_REQUIREMENT_KEYS | {"functions"}):
        raise _fail("declared_resources contains an unknown resource kind")
    result = {}
    for name, members in value.items():
        checked = []
        for member in _list(members, f"declared_resources.{name}"):
            if name in {"model_operations", "model_trim_limits", "transforms"}:
                row = _list(member, f"declared_resources.{name}[]")
                if len(row) != 2:
                    raise _fail("a declared operation or transform requires two values")
                if name == "transforms":
                    kind = _boolean(row[0], "declared transform kind")
                    reference = _string(row[1], "declared transform reference")
                    adapter_transform_reference_parts(reference, kind)
                    checked.append((kind, reference))
                else:
                    alias = _string(row[0], "declared model alias")
                    operation = _string(row[1], "declared model operation")
                    if operation not in {
                        "score",
                        "complete",
                        "input_tokens",
                        "split",
                        "classify",
                        "spans",
                    }:
                        raise _fail("declared model operation is unsupported")
                    if name == "model_trim_limits" and operation not in {
                        "score",
                        "classify",
                        "complete",
                        "spans",
                    }:
                        raise _fail("declared trim operation is unsupported")
                    checked.append((alias, operation))
            else:
                checked.append(_string(member, f"declared_resources.{name}[]"))
        result[name] = frozenset(checked)
    return result


def _artifact_from_wire(
    raw: object,
    inputs: frozenset[str] = frozenset(),
    *,
    _path: tuple[int, ...] = (),
    _count: list[int] | None = None,
    _computed_depth: int = 0,
    _computed_count: list[int] | None = None,
    local_candidate_aliases=frozenset(),
) -> CompiledRuleArtifact:
    value = _mapping(raw, "rule.artifact")
    # Report incompatible compilers before checking their version-specific fields.
    compiler_version = _string(value.get("compiler_version"), "rule.artifact.compiler_version")
    if compiler_version != COMPILER_VERSION:
        raise _fail(
            f"compiler_version {compiler_version!r} is unsupported; expected {COMPILER_VERSION!r}"
        )
    legacy_flows = "flow_requirements" not in value
    expected = _ARTIFACT_KEYS - {"flow_requirements"} if legacy_flows else _ARTIFACT_KEYS
    _exact_keys(value, expected, "rule.artifact")
    count = [0] if _count is None else _count
    computed_count = [0] if _computed_count is None else _computed_count
    if _computed_depth > MAX_COMPUTED_CONDITION_DEPTH:
        raise _fail(f"computed message condition depth exceeds {MAX_COMPUTED_CONDITION_DEPTH}")
    path = _called_rule_path(_path, id(value), count)
    specs = [
        _atom_from_wire(item, index, local_candidate_aliases)
        for index, item in enumerate(_list(value["atom_specs"], "rule.artifact.atom_specs"))
    ]
    if len({spec.atom_id for spec in specs}) != len(specs):
        raise _fail("rule.artifact.atom_specs contains duplicate atom ids")
    artifact = CompiledRuleArtifact(
        rule_name=_string(value["rule_name"], "rule.artifact.rule_name"),
        dfa=_dfa_from_wire(value["dfa"]),
        dfa_hash=_sha256(value["dfa_hash"], "rule.artifact.dfa_hash"),
        compiler_version=compiler_version,
        atom_specs={spec.atom_id: spec for spec in specs},
        temporal=_boolean(value["temporal"], "rule.artifact.temporal"),
        notes=tuple(_list(value["notes"], "rule.artifact.notes")),
        capture_plan=_capture_from_wire(value["capture_plan"]),
        parameter_schema=_parameter_schema_from_wire(value["parameter_schema"]),
        collect_plan=_collect_from_wire(value["collect_plan"]),
        tool_quantifiers=_tool_quantifiers_from_wire(value["tool_quantifiers"]),
        closed_conditions=_closed_conditions_from_wire(value["closed_conditions"]),
        split_checks=_split_checks_from_wire(
            value["split_checks"],
            inputs,
            path,
            count,
            _computed_depth,
            computed_count,
            local_candidate_aliases,
        ),
        declared_resources=_declared_resources_from_wire(value["declared_resources"]),
        declared_pattern_checks=declared_check_names(
            tuple(_list(value["declared_pattern_checks"], "declared_pattern_checks"))
        ),
        full_trace_proof=_boolean(value["full_trace_proof"], "rule.artifact.full_trace_proof"),
        decision_tree=_decision_tree_from_wire(value["decision_tree"]),
        flow_requirements=_flow_requirements_from_wire(value.get("flow_requirements", [])),
    )
    computed = {}
    computed_rows = _list(value["computed_conditions"], "computed_conditions")
    computed_count[0] += len(computed_rows)
    if computed_count[0] > MAX_COMPUTED_CONDITIONS:
        raise _fail(f"computed message condition count exceeds {MAX_COMPUTED_CONDITIONS}")
    for index, raw_plan in enumerate(computed_rows):
        row = _list(raw_plan, f"computed_conditions[{index}]")
        if len(row) != 3:
            raise _fail("a computed message condition needs an atom id, source and artifact")
        atom_id = _string(row[0], "computed condition atom id")
        if atom_id in computed or atom_id not in artifact.atom_specs:
            raise _fail("computed message condition ids must be unique specification ids")
        computed[atom_id] = ComputedConditionPlan(
            _required_model_expression(row[1], "computed message source"),
            _artifact_from_wire(
                row[2],
                inputs,
                _path=path,
                _count=count,
                _computed_depth=_computed_depth + 1,
                _computed_count=computed_count,
                local_candidate_aliases=local_candidate_aliases,
            ),
        )
    artifact = replace(artifact, computed_conditions=computed)
    expected = {
        atom_id
        for atom_id, spec in artifact.atom_specs.items()
        if spec.detector == "computed_messages"
    }
    if set(computed) != expected:
        raise _fail("computed message specifications need exactly one condition plan")
    for atom_id, plan in computed.items():
        _check_computed_source(artifact, atom_id, plan)
        cost = max(
            (spec.cost.rank for spec in plan.artifact.atom_specs.values()), default=Cost.PURE.rank
        )
        if model_expression_requires_model(plan.source):
            cost = Cost.LLM.rank
        if artifact.atom_specs[atom_id].cost.rank < cost:
            raise _fail("a computed message condition cannot hide its source or child cost")
    if legacy_flows and (
        inputs or artifact.orders_input_items or (artifact.read_surfaces - surface_names())
    ):
        raise _fail(
            "flow_requirements is required for declared-input artifacts; recompile from source"
        )
    missing_specs = sorted(artifact.automaton_atoms - set(artifact.atom_specs))
    if missing_specs:
        raise _fail("DFA atoms lack specifications: " + ", ".join(missing_specs))
    _check_capture_plan(artifact, inputs)
    tool_body_atoms = {
        atom_id for plan in artifact.tool_quantifiers.values() for atom_id in T.atoms_of(plan.body)
    }
    if set(artifact.tool_quantifiers) - artifact.automaton_atoms:
        raise _fail("tool quantifier ids must be DFA atoms")
    if tool_body_atoms - set(artifact.atom_specs):
        raise _fail("tool quantifier body atoms lack specifications")
    if any(
        artifact.atom_specs[atom_id].predicate != "tool_quantifier"
        for atom_id in artifact.tool_quantifiers
    ):
        raise _fail("tool quantifier ids must have tool_quantifier specifications")
    if any(
        artifact.atom_specs[atom_id].domain is not AtomDomain.STATIC for atom_id in tool_body_atoms
    ):
        raise _fail("tool quantifier body atoms must be static")
    _check_closed_conditions(artifact)
    _check_split_checks(artifact)
    _check_decision_tree(artifact)
    return artifact


def _check_computed_source(
    artifact: CompiledRuleArtifact, atom_id: str, plan: ComputedConditionPlan
) -> None:
    """Keep prepared child frames within the source compiler's scope and type contract."""
    parameters = {parameter.name: parameter for parameter in artifact.parameter_schema}
    if any(parameters.get(child.name) != child for child in plan.artifact.parameter_schema):
        raise _fail("computed child parameters must match the parent parameter schema")
    free_bindings = set()
    pending = [(plan.source, frozenset())]
    while pending:
        expression, bound = pending.pop()
        if expression.kind == "parameter" and expression.value not in parameters:
            raise _fail("computed source parameters must be declared by the parent")
        if expression.kind == "binding" and expression.value not in bound:
            free_bindings.add(expression.value)
        for index, child in enumerate(expression.children):
            local = bound
            if index and expression.kind in {
                "map",
                "message_map",
                "message_select",
                "split_any",
                "call_filter",
                "call_any",
                "call_all",
            }:
                local = bound | {expression.value}
            pending.append((child, local))
    spec = artifact.atom_specs[atom_id]
    if len(free_bindings) > 1 or bool(free_bindings) != (spec.domain is AtomDomain.EVENT):
        raise _fail("computed source bindings must match its current-event domain")
    if spec.predicate != "external" or spec.model_expression is not None:
        raise _fail("computed message specifications must use the child-plan detector")
    # Every branch that supplies a frame must produce messages. The wire expression
    # validator separately checks nested maps, transform plans, constructors and arities.
    pending = [plan.source]
    if plan.source.kind == "message_map":
        raise _fail("computed map sources require conversion to Messages")
    while pending:
        expression = pending.pop()
        if expression.kind in {"conditional"}:
            pending.extend(expression.children[1:])
        elif expression.kind == "concat":
            pending.extend(expression.children)
        elif expression.kind in {
            "transform",
            "local_transform",
            "model_transform",
            "slice",
            "message_select",
        }:
            pending.append(expression.children[0])
        elif expression.kind == "field":
            if expression.value not in {
                "system_messages",
                "developer_messages",
                "user_messages",
                "assistant_messages",
                "tool_responses",
            }:
                raise _fail("a computed message source field must select messages")
            pending.append(expression.children[0])
        elif expression.kind == "as_messages":
            child = expression.children[0]
            if child.kind == "index":
                pending.append(child.children[0])
            elif child.kind != "binding":
                raise _fail("a computed message source must convert a message binding or index")
        elif expression.kind == "flatten_messages":
            pending.append(expression.children[0])
        elif expression.kind == "index":
            if not is_message_group_expression(expression.children[0]):
                raise _fail("computed collection indexing requires message-valued map entries")
        elif expression.kind not in {
            "messages",
            "message_view",
            "message",
            "add_message",
            "message_map",
        }:
            raise _fail("a computed message source must produce Messages")


def _check_capture_plan(artifact: CompiledRuleArtifact, inputs: frozenset[str]) -> None:
    """Reject a capture plan that does not describe the artifact's parameterized atoms.

    The executor binds candidates only into the plan's atoms, so a plan naming a missing atom,
    or omitting one, would leave an atom permanently False and a match unreported."""
    plan = artifact.capture_plan
    specs = artifact.atom_specs
    parameterized = {atom_id for atom_id, spec in specs.items() if spec.parameter_names}
    if plan is None:
        if parameterized:
            raise _fail("rule.artifact has parameterized atoms but no capture_plan")
        return
    if not isinstance(plan, (CapturePlan, ElementPlan)):
        raise _fail("rule.artifact.capture_plan has an unknown kind")
    named = plan.all_capture_atom_ids()
    if named != parameterized:
        raise _fail("rule.artifact.capture_plan does not name exactly the parameterized atoms")
    name = "rule.artifact.capture_plan"
    if isinstance(plan, ElementPlan):
        if plan.surface not in surface_names(domain="event") | inputs:
            raise _fail(f"{name}.surface must be an event surface")
        at = specs[plan.at_atom_id]
        if (at.predicate, at.selector, at.parameter_names) != (
            "at_candidate",
            plan.surface,
            (plan.var,),
        ):
            raise _fail(f"{name}.at_atom_id must name the candidate atom of {plan.var!r}")
        for atom_id in plan.ref_atom_ids:
            ref = specs[atom_id]
            joined = ref.predicate in ("contains_any", "contained_in")
            if not joined or not ref.parameter_names[0].startswith(f"{plan.var}."):
                raise _fail(f"{name}.ref_atom_ids must name joins to fields of {plan.var!r}")
        if plan.filter_atom_id or plan.filter_name:
            accessor = specs.get(plan.filter_atom_id)
            if accessor is None or (
                accessor.domain,
                accessor.selector,
                accessor.value_expr_key,
                accessor.predicate,
                accessor.patterns,
                accessor.parameter_names,
            ) != (AtomDomain.EVENT, plan.surface, "field:name", "equals", (plan.filter_name,), ()):
                raise _fail(
                    f"{name}.filter_atom_id must name the test name = {plan.filter_name!r} on "
                    f"{plan.surface!r} events"
                )
        for atom_id in T.atoms_of(plan.own_step):
            spec = specs.get(atom_id)
            if (
                spec is None
                or spec.domain is not AtomDomain.EVENT
                or spec.selector != plan.surface
                or spec.parameter_names
                or spec.cost.rank >= Cost.MODEL.rank
            ):
                raise _fail(
                    f"{name}.own_step must read unparameterized {plan.surface!r} event atoms "
                    "below model cost"
                )
        return
    if not plan.bind_atom_ids or not plan.ref_atom_ids:
        raise _fail(f"{name} must name its bind and reference atoms")
    if any(specs[atom_id].parameter_names != (plan.var,) for atom_id in named):
        raise _fail(f"{name} atoms must be parameterized by {plan.var!r}")


def _string_mapping(raw: object, name: str) -> dict[str, str]:
    value = _mapping(raw, name)
    if not all(isinstance(item, str) for item in value.values()):
        raise _fail(f"{name} values must be strings")
    return value


def _runtime_models(
    required: set[str],
    config: QuarryConfig,
    model_inference_backend,
) -> dict[str, str]:
    configured = (
        model_inference_backend.models if model_inference_backend is not None else config.models
    )
    missing = sorted(required - set(configured))
    if missing:
        raise _fail("runtime configuration is missing models: " + ", ".join(missing))
    return {name: _canonical_sha256(configured[name].identity_dict()) for name in sorted(required)}


def _checked_inputs(value, artifact, config, input_adapters):
    """Check every compiled input and adapter fingerprint against the runtime."""

    from quarry.inputs import adapter_fingerprints, load_input_adapters
    from quarry.types.exceptions import ConfigurationError

    inputs = {
        name: _sha256(digest, f"inputs.{name}")
        for name, digest in _mapping(value.get("inputs", {}), "inputs").items()
    }
    adapters = {
        name: _sha256(digest, f"adapters.{name}")
        for name, digest in _mapping(value.get("adapters", {}), "adapters").items()
    }
    if set(inputs) != {surface for surface in artifact.read_surfaces if "." in surface}:
        raise _fail("input fingerprints do not match the compiled artifact")
    try:
        runtime_adapters, declarations = load_input_adapters(
            config.adapters, config.inputs, input_adapters
        )
    except ConfigurationError as exc:
        raise _fail(f"runtime input configuration: {exc}") from exc
    missing = sorted(set(inputs) - set(declarations))
    if missing:
        raise _fail("runtime configuration is missing inputs: " + ", ".join(missing))
    differing = sorted(
        name
        for name, digest in inputs.items()
        if _canonical_sha256(declarations[name].describe()) != digest
    )
    if differing:
        raise _fail(
            "runtime input declarations differ from the compiled policy for: "
            + ", ".join(differing)
        )
    expected = adapter_fingerprints(runtime_adapters, artifact.read_surfaces)
    differing = sorted(
        key for key in expected.keys() | adapters.keys() if expected.get(key) != adapters.get(key)
    )
    if differing:
        raise _fail("runtime adapters differ from the compiled policy for: " + ", ".join(differing))
    return inputs, adapters


def load_compiled_policy(
    data: bytes | bytearray | memoryview,
    *,
    runtime_config: QuarryConfig | None = None,
    model_inference_backend=None,
    llm_rate_limiter=None,
    input_adapters=None,
    pattern_checks: Mapping[str, PatternCheck] | None = None,
) -> CompiledPolicy:
    """Hydrate one authenticated compiled policy without parsing or compiling source."""

    _check_wire_schemas()
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("compiled policy data must be bytes, bytearray, or memoryview")
    try:
        decoded = orjson.loads(data)
    except orjson.JSONDecodeError as exc:
        raise _fail(f"malformed JSON: {exc}") from exc
    value = _mapping(decoded, "document")
    _exact_keys(value, _TOP_LEVEL_KEYS | ({"inputs", "adapters"} & value.keys()), "document")
    if value["kind"] != FORMAT_KIND:
        raise _fail(f"kind must be {FORMAT_KIND!r}")
    format_version = _integer(value["format_version"], "format_version")
    if format_version != FORMAT_VERSION:
        raise _fail(f"format_version {format_version} is unsupported; expected {FORMAT_VERSION}")
    config_version = _integer(value["config_version"], "config_version")
    if config_version not in {1, 2}:
        raise _fail("config_version must be 1 or 2")

    rule_value = _mapping(value["rule"], "rule")
    _exact_keys(rule_value, _RULE_KEYS, "rule")
    metadata = _string_mapping(rule_value["metadata"], "rule.metadata")
    try:
        recorded_inputs = _mapping(value.get("inputs", {}), "inputs")
        from quarry.integrations.candidate_providers import registered_local_candidate_aliases

        local_candidate_aliases = registered_local_candidate_aliases(
            runtime_config or QuarryConfig(config_version=config_version),
            model_inference_backend,
            referenced=_mapping(value["models"], "models"),
        )
        artifact = _artifact_from_wire(
            rule_value["artifact"],
            frozenset(recorded_inputs),
            local_candidate_aliases=local_candidate_aliases,
        )
        requirements = requirements_from_artifact(artifact)
    except RecursionError as exc:
        raise _fail("compiled artifact exceeds the supported nesting depth") from exc
    if (
        any(spec.type == "text" for spec in artifact.parameter_schema)
        or requirements["text_resources"]
    ):
        raise _fail(
            "serialized text parameters and text_ref resources are unsupported; "
            "compile from source with a private evidence key"
        )
    rule = DSLRule(
        name=artifact.rule_name,
        metadata=metadata,
        condition=None,
        strings={},
        parameters=tuple(artifact.parameter_schema),
    )
    compatibility_issue = check_rule_compatibility(rule, source="compiled-policy")
    if compatibility_issue is not None:
        raise RuleCompatibilityError(
            compatibility_issue.running_version,
            [compatibility_issue],
        )

    source_sha256 = _sha256(value["source_sha256"], "source_sha256")
    policy_digest = _sha256(value["policy_digest"], "policy_digest")
    text_resources = {
        name: _sha256(digest, f"text_resources.{name}")
        for name, digest in _mapping(value["text_resources"], "text_resources").items()
    }
    models = {
        name: _sha256(digest, f"models.{name}")
        for name, digest in _mapping(value["models"], "models").items()
    }
    if set(text_resources) != requirements["text_resources"]:
        raise _fail("text resource fingerprints do not match the compiled artifact")
    if set(models) != requirements["llm_models"]:
        raise _fail("model fingerprints do not match the compiled artifact")

    policy_parameters = validate_parameter_values(
        artifact.parameter_schema,
        _mapping(value["policy_parameters"], "policy_parameters"),
        binding="policy",
    )
    config = (
        QuarryConfig(config_version=config_version)
        if runtime_config is None
        else replace(runtime_config, quarry_rules_paths=(), quarry_rule_texts=())
    )
    if config.config_version != config_version:
        raise _fail(
            f"runtime config_version {config.config_version} does not match {config_version}"
        )
    input_hashes, adapter_hashes = _checked_inputs(value, artifact, config, input_adapters)
    missing_texts = sorted(set(text_resources) - set(config.judge_prompts))
    if missing_texts:
        raise _fail("runtime configuration is missing text resources: " + ", ".join(missing_texts))
    runtime_models = _runtime_models(requirements["llm_models"], config, model_inference_backend)
    mismatched_models = sorted(name for name in models if runtime_models[name] != models[name])
    if mismatched_models:
        raise _fail(
            "runtime model configuration differs from the compiled policy for: "
            + ", ".join(mismatched_models)
        )

    pattern_options: dict[str, Any] = (
        {"pattern_checks": pattern_checks} if pattern_checks is not None else {}
    )
    scanner = DSLScanner._from_compiled_policy(
        config,
        rule=rule,
        artifact=artifact,
        resource_requirements=requirements,
        model_inference_backend=model_inference_backend,
        llm_rate_limiter=llm_rate_limiter,
        input_adapters=input_adapters,
        **pattern_options,
    )
    return CompiledPolicy(
        _rule_name=artifact.rule_name,
        _parameter_schema=tuple(artifact.parameter_schema),
        policy_parameters=MappingProxyType(policy_parameters),
        policy_digest=policy_digest,
        _scanner=scanner,
        _source_sha256=source_sha256,
        _text_resource_hashes=MappingProxyType(text_resources),
        _model_hashes=MappingProxyType(models),
        _input_hashes=MappingProxyType(input_hashes),
        _adapter_hashes=MappingProxyType(adapter_hashes),
        _omit_legacy_flow_requirements="flow_requirements" not in rule_value["artifact"],
    )
