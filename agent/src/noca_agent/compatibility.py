# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent-only tool adaptations for specific upstream IDs. Never change the routing alias."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from .config import ModelSettings


@dataclass(frozen=True)
class ModelCompatibility:
    coordinate_scale: int | None = None
    flat_actions: bool | None = None
    omit_tool_patterns: bool = False
    constrained_planner_schema: bool = False
    repair_json_arguments: bool = False
    retry_without_patterns: bool = False
    retry_flat_actions: bool = False
    parallel_tool_calls: bool | None = None
    force_tool_calls: bool | None = None
    verify_in_place: bool = False


# Use complete release names. Publishers, gateways and local servers can
# give the same weights different namespaces.
_HUB_NEMOTRON = "nvidia/nvidia/nemotron-3.5-super-vl"
_NEMOTRON = {
    "nemotron-3.5-super-vl",
    "nvidia-nemotron-3.5-super-vl-120b-a12b-bf16",
}
_GEMMA = {"gemma-4-31b-it", "gemma-4-31b-it-nvfp4"}
_QWEN_FLAT = {"qwen4-35b-a3b-nvfp4", "qwen4-35b-a3b", "qwen3.6-35b-a3b"}
_QWEN36 = {"qwen3.6-35b-a3b", "qwen3.6-27b"}


# Some servers reject regexes in the advertised tool schemas for these models.
_PATTERN_LIMITED = {"kimi-k3.1-pro", "deepseek-v4.1-flash-1214", "glm-5.3-flash"}


def _family(name: str) -> str | None:
    """Match a release prefix, never a publisher, hostname or arbitrary substring."""
    if not re.fullmatch(r"[a-z0-9]+(?:[-._][a-z0-9]+)*", name):
        return None
    if re.match(r"qwen-?3(?:\.8(?!\d)|-8(?:[-._]|$))", name):
        return None
    if re.match(r"qwen-?[34](?:[.-]|$)", name):
        return "qwen"
    if re.match(r"(?:nvidia-)?nemotron(?:-|$)", name):
        return "nemotron"
    if match := re.match(r"(deepseek|kimi|glm|gemma)(?:-|[0-9]|$)", name):
        return match[1]
    return None


def compatibility(model: ModelSettings | None) -> ModelCompatibility:
    if model is None:
        return ModelCompatibility()
    upstream = (model.profile_model or model.model).lower()
    provider, separator, identifier = upstream.partition(":")
    if model.profile_model and separator and provider in {"openai", "local", "nvidia", "nvcf", "anthropic"}:
        # The managed router supplies provider_type:upstream_id.
        upstream = identifier
    # Only strip a namespace from plain model IDs. Keep URLs, unknown provider
    # prefixes and variant tags opaque, and distinguish Flash from FlashX.
    name = upstream if any(c in upstream for c in ":?#") else upstream.rsplit("/", 1)[-1]
    family = _family(name)
    nemotron = name in _NEMOTRON
    flat_qwen = name in _QWEN_FLAT
    qwen36 = name in _QWEN36
    known = (nemotron or flat_qwen or name in _GEMMA or name in _PATTERN_LIMITED
             or name == "inkling-2-mini")
    force = model.force_tool_calls
    # The Hub decoder can run to the token cap on forced Chat tool calls.
    # A managed alias hides the hostname. Match only the Hub's full model ID
    # supplied by the router, never the provider type or the alias alone.
    managed_hub = (model.base_url == "http://host.openshell.internal:8090/v1"
                   and model.profile_model is not None and upstream == _HUB_NEMOTRON)
    if (force is None and nemotron and model.api == "chat"
            and (managed_hub or urlsplit(model.base_url).hostname == "inference-api.nvidia.com")):
        force = False
    scale = model.coordinate_scale
    if scale is None and (nemotron or name in _GEMMA or qwen36 or name == "qwen3.5-35b-a3b"):
        scale = 1000
    return ModelCompatibility(
        coordinate_scale=None if scale == "pixels" else scale,
        verify_in_place=qwen36,
        flat_actions=True if flat_qwen and model.flat_actions is None else model.flat_actions,
        omit_tool_patterns=name in _PATTERN_LIMITED if model.omit_tool_patterns is None else model.omit_tool_patterns,
        constrained_planner_schema=(known if model.constrained_planner_schema is None
                                    else model.constrained_planner_schema),
        repair_json_arguments=(family is not None if model.repair_json_arguments is None
                               else model.repair_json_arguments),
        retry_without_patterns=(family in {"qwen", "deepseek", "kimi", "glm"}
                                and name not in _PATTERN_LIMITED and model.omit_tool_patterns is None),
        retry_flat_actions=family == "qwen" and not flat_qwen and model.flat_actions is None,
        force_tool_calls=force,
        parallel_tool_calls=False if nemotron and model.parallel_tool_calls is None else model.parallel_tool_calls,
    )
