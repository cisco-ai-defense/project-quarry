# Copyright 2025 Cisco Systems, Inc. and its affiliates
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

"""Tests for configuration loading and validation."""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from quarry.config import QuarryConfig
from quarry.safety.limits import SafetyLimits
from quarry.types.exceptions import ConfigurationError

REPO_ROOT = Path(__file__).parents[2]


class TestQuarryConfig:
    def test_config_default_values(self):
        config = QuarryConfig()

        assert config.quarry_rules_paths == ()

        assert config.models == {}
        assert config.safety_limits.rule_timeout == 1.0
        assert config.safety_limits.max_nesting_depth == 100
        with pytest.raises(ValueError, match="max_nesting_depth"):
            SafetyLimits(max_nesting_depth=True)

    def test_version_two_uses_one_rule_wide_timeout(self, tmp_path: Path):
        parsed = QuarryConfig.from_mapping(
            {"config_version": 2, "rules": ["test.rule"], "rule_timeout": 12.5},
            tmp_path,
        )
        assert parsed.safety_limits.rule_timeout == 12.5
        assert parsed.safety_limits.inference_timeout is None

    def test_version_two_model_alias_defaults_and_classify_head(self, tmp_path: Path):
        config = QuarryConfig.from_mapping(
            {
                "config_version": 2,
                "rules": ["test.rule"],
                "models": {
                    "guard": {
                        "model": "provider/guard",
                        "classify": {"class_index": 2},
                    }
                },
            },
            tmp_path,
        )

        assert config.models["guard"].adapter == "litellm"
        assert config.models["guard"].classify is not None
        assert config.models["guard"].classify.class_index == 2

        with pytest.raises(ValueError, match="non-negative integer"):
            QuarryConfig.from_mapping(
                {
                    "config_version": 2,
                    "rules": ["test.rule"],
                    "models": {
                        "guard": {
                            "model": "provider/guard",
                            "classify": {"class_index": True},
                        }
                    },
                },
                tmp_path,
            )

    def test_configuration_detaches_and_freezes_nested_containers(self):
        paths = [Path("rules")]
        models = {}
        prompts = {"policy": "original"}
        rate_limits = {}
        config = QuarryConfig(
            quarry_rules_paths=paths,
            models=models,
            judge_prompts=prompts,
            llm_rate_limits=rate_limits,
        )

        paths.append(Path("other"))
        models["late"] = object()
        prompts["policy"] = "changed"
        rate_limits["late"] = object()

        assert config.quarry_rules_paths == (Path("rules"),)
        assert dict(config.models) == {}
        assert dict(config.judge_prompts) == {"policy": "original"}
        assert dict(config.llm_rate_limits) == {}
        with pytest.raises(FrozenInstanceError):
            config.config_version = 2
        with pytest.raises(TypeError):
            config.models["late"] = object()
        with pytest.raises(FrozenInstanceError):
            config.get_safety_limits().max_model_calls = 1

    def test_yaml_merge_list_uses_the_first_rule_paths(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            """\
config_version: 2
<<:
  - rules: [preferred.rule]
  - rules: [fallback.rule]
""",
            encoding="utf-8",
        )

        config = QuarryConfig.from_yaml(config_path)

        assert config.quarry_rules_paths == (Path("preferred.rule"),)

    def test_yaml_rejects_invalid_nesting_and_rate_limits(self, tmp_path: Path):
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            "rules: [test.rule]\nmax_nesting_depth: true\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="max_nesting_depth"):
            QuarryConfig.from_yaml(config_path)

        config_path.write_text(
            """\
rules: [test.rule]
llm_rate_limits:
  provider:
    max_concurent: 2
""",
            encoding="utf-8",
        )
        with pytest.raises(
            ConfigurationError,
            match="LLM rate limit configuration for 'provider'.*max_concurent",
        ):
            QuarryConfig.from_yaml(config_path)

        config_path.write_text(
            "rules: [test.rule]\nllm_rate_limits: provider\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="llm_rate_limits.*mapping"):
            QuarryConfig.from_yaml(config_path)


@pytest.mark.parametrize(
    "relative_path",
    ["docs/configuration.md", "docs/PLUGIN.md"],
)
def test_public_docs_show_the_result_cache_byte_setting(relative_path: str) -> None:
    text = (REPO_ROOT / relative_path).read_text(encoding="utf-8")

    assert "model_cache:" in text
    assert "max_bytes: 268435456" in text


def test_public_docs_describe_result_cache_accounting_fail_closed() -> None:
    text = " ".join((REPO_ROOT / "docs/configuration.md").read_text(encoding="utf-8").split())

    assert "If retained-size inspection fails, the result is returned but not cached." in text
    assert "This does not detect every concurrent mutation" in text


def test_an_invalid_utf8_text_file_is_named_in_the_error(tmp_path: Path) -> None:
    policy = tmp_path / "policy.md"
    policy.write_bytes(b"policy \xff text")

    with pytest.raises(ValueError) as exc_info:
        QuarryConfig.from_mapping(
            {"texts": {"policy": {"file": "policy.md"}}}, tmp_path, require_rules=False
        )

    assert str(exc_info.value) == f"Text resource 'policy' file unreadable: {policy}"


@pytest.mark.parametrize("document", [["a"], "text", 42, None, ("a",)])
def test_from_mapping_rejects_a_non_mapping_with_valueerror(document, tmp_path):
    with pytest.raises(ValueError, match="must be a mapping"):
        QuarryConfig.from_mapping(document, tmp_path)


def test_model_display_metadata_is_parsed_beside_but_not_into_model_settings(tmp_path):
    described = QuarryConfig.from_mapping(
        {
            "config_version": 2,
            "models": {
                "judge": {
                    "model": "openai/judge",
                    "display_name": "Policy Judge",
                    "description": "Scores policy violations.",
                }
            },
        },
        tmp_path,
        require_rules=False,
    )
    plain = QuarryConfig.from_mapping(
        {
            "config_version": 2,
            "models": {"judge": {"model": "openai/judge"}},
        },
        tmp_path,
        require_rules=False,
    )

    assert described.model_display_names == {"judge": "Policy Judge"}
    assert described.model_descriptions == {"judge": "Scores policy violations."}
    assert described.models == plain.models


def test_model_display_metadata_is_immutable_and_validated_on_replacement(tmp_path):
    config = QuarryConfig.from_mapping(
        {
            "config_version": 2,
            "models": {
                "judge": {
                    "model": "openai/judge",
                    "display_name": "Policy Judge",
                    "description": "Scores policy violations.",
                }
            },
        },
        tmp_path,
        require_rules=False,
    )

    with pytest.raises(TypeError):
        config.model_display_names["judge"] = "changed"  # type: ignore[index]
    with pytest.raises(TypeError):
        config.model_descriptions["judge"] = "changed"  # type: ignore[index]
    with pytest.raises(ConfigurationError, match="non-empty string"):
        QuarryConfig(model_display_names={"judge": 3})  # type: ignore[dict-item]
    with pytest.raises(ConfigurationError, match="non-empty string"):
        QuarryConfig(model_descriptions={"judge": 3})  # type: ignore[dict-item]
    with pytest.raises(ConfigurationError, match="at most 100 characters"):
        replace(config, model_display_names={"judge": "x" * 101})
    with pytest.raises(ConfigurationError, match="non-empty string"):
        replace(config, model_descriptions={"judge": ""})
    with pytest.raises(ConfigurationError, match="at most 500 characters"):
        replace(config, model_descriptions={"judge": "x" * 501})


@pytest.mark.parametrize(
    ("display_name", "error"),
    [
        pytest.param("", "non-empty string", id="empty"),
        pytest.param(" Friendly model", "leading or trailing whitespace", id="leading-space"),
        pytest.param("Friendly model ", "leading or trailing whitespace", id="trailing-space"),
        pytest.param("Friendly\nmodel", "printable characters", id="line-break"),
        pytest.param("x" * 101, "at most 100 characters", id="too-long"),
        pytest.param(3, "non-empty string", id="not-a-string"),
    ],
)
def test_invalid_model_display_names_are_rejected(tmp_path, display_name, error):
    with pytest.raises(ConfigurationError, match=error):
        QuarryConfig.from_mapping(
            {
                "config_version": 2,
                "models": {
                    "judge": {
                        "model": "openai/judge",
                        "display_name": display_name,
                    }
                },
            },
            tmp_path,
            require_rules=False,
        )


@pytest.mark.parametrize(
    ("description", "error"),
    [
        pytest.param("", "description must be a non-empty string", id="empty"),
        pytest.param(3, "description must be a non-empty string", id="not-a-string"),
        pytest.param(
            "x" * 501,
            "description must be at most 500 characters",
            id="too-long",
        ),
    ],
)
def test_invalid_model_descriptions_are_rejected(tmp_path, description, error):
    with pytest.raises(ConfigurationError, match=error):
        QuarryConfig.from_mapping(
            {
                "config_version": 2,
                "models": {
                    "judge": {
                        "model": "openai/judge",
                        "description": description,
                    }
                },
            },
            tmp_path,
            require_rules=False,
        )


def test_model_descriptions_are_parsed_beside_but_not_into_model_settings(tmp_path):
    described = QuarryConfig.from_mapping(
        {
            "config_version": 2,
            "models": {
                "judge": {
                    "model": "openai/judge",
                    "description": "Scores policy violations.",
                }
            },
        },
        tmp_path,
        require_rules=False,
    )
    plain = QuarryConfig.from_mapping(
        {
            "config_version": 2,
            "models": {"judge": {"model": "openai/judge"}},
        },
        tmp_path,
        require_rules=False,
    )

    assert described.model_descriptions == {"judge": "Scores policy violations."}
    assert described.models == plain.models


def test_model_descriptions_are_immutable_and_validated_on_replacement(tmp_path):
    config = QuarryConfig.from_mapping(
        {
            "config_version": 2,
            "models": {
                "judge": {
                    "model": "openai/judge",
                    "description": "Scores policy violations.",
                }
            },
        },
        tmp_path,
        require_rules=False,
    )

    with pytest.raises(TypeError):
        config.model_descriptions["judge"] = "changed"  # type: ignore[index]
    with pytest.raises(ConfigurationError, match="non-empty string"):
        QuarryConfig(model_descriptions={"judge": 3})  # type: ignore[dict-item]
    with pytest.raises(ConfigurationError, match="non-empty string"):
        replace(config, model_descriptions={"judge": ""})
    with pytest.raises(ConfigurationError, match="at most 500 characters"):
        replace(config, model_descriptions={"judge": "x" * 501})
