# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-model adjustments to how tools are presented, without changing validation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import re

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelHTTPError

from .compatibility import ModelCompatibility
from .tool_schemas import WithoutPatterns


# Only include model families known to need the full workaround, including
# length-limit removal and argument cleanup. Other models can use CompactActionSchema.
_FLAT_ACTION_MODEL_MARKERS = {"gemini"}


def needs_flat_actions(model_name: str) -> bool:
    """Match the selected model name, including aliases that embed the family name."""
    name = model_name.lower()
    return any(marker in name for marker in _FLAT_ACTION_MODEL_MARKERS)


def _merge(forms: list[dict]) -> dict:
    """One property schema accepting what any action variant accepts for it."""
    unique = list({json.dumps(f, sort_keys=True): f for f in forms}.values())
    if len(unique) == 1:
        return unique[0]
    if all(f.get("type") in ("integer", "number") for f in unique):
        merged = {k: v for k, v in unique[0].items() if k not in ("default", "minimum", "maximum")}
        if all("minimum" in f for f in unique):
            merged["minimum"] = min(f["minimum"] for f in unique)
        if all("maximum" in f for f in unique):
            merged["maximum"] = max(f["maximum"] for f in unique)
        return merged
    options = []
    for form in unique:
        for option in form.get("anyOf", [form]):
            if option not in options:
                options.append({k: v for k, v in option.items() if k not in ("title", "default")})
    return {"anyOf": options}


def flatten_actions(schema: dict) -> dict:
    """Present computer_action's actions as one object type keyed by `action`.

    The discriminated union is unchanged for validation, which still applies each
    action's exact fields and limits; only the advertised schema is flattened.
    """
    items = schema.get("properties", {}).get("actions", {}).get("items", {})
    variants = items.get("oneOf") or items.get("anyOf")
    if not variants:
        return schema
    defs = schema.get("$defs", {})
    resolve = lambda s: defs[s["$ref"].rsplit("/", 1)[-1]] if "$ref" in s else s
    kinds, fields, usage = [], {}, []
    for variant in map(resolve, variants):
        names = []
        for name, prop in variant.get("properties", {}).items():
            if name == "action":
                values = prop.get("enum") or ([prop["const"]] if "const" in prop else [])
                kinds += values
                label = "/".join(values)
                continue
            fields.setdefault(name, []).append(prop)
            names.append(name + ("*" if name in variant.get("required", ()) else ""))
        usage.append(f"{label}: {', '.join(names) or 'no fields'}")
    flattened = deepcopy(schema)
    flattened["properties"]["actions"]["items"] = {
        "type": "object",
        "properties": {"action": {"type": "string", "enum": list(dict.fromkeys(kinds))},
                       **{name: _merge(forms) for name, forms in fields.items()}},
        "required": ["action"],
        "description": "One action object. Include only the fields its action uses "
                       "(* = required): " + "; ".join(usage),
    }
    return flattened


# Vertex rejects tool schemas with length limits nested in this one (HTTP 400).
_UNSUPPORTED = {"minLength", "maxLength", "minItems", "maxItems"}


def without_length_limits(schema):
    """Drop length limits from the advertised schema; validation still enforces them."""
    if isinstance(schema, dict):
        return {k: without_length_limits(v) for k, v in schema.items() if k not in _UNSUPPORTED}
    if isinstance(schema, list):
        return [without_length_limits(v) for v in schema]
    return schema


class FlatActionSchema(AbstractCapability):
    async def prepare_tools(self, ctx, tool_defs):
        return [replace(t, parameters_json_schema=without_length_limits(flatten_actions(t.parameters_json_schema)))
                if t.name == "computer_action" else t for t in tool_defs]

    async def before_tool_validate(self, ctx, *, call, tool_def, args):
        if call.tool_name != "computer_action":
            return args
        decoded = json.loads(args) if isinstance(args, str) else args
        if not isinstance(decoded, dict) or not isinstance(decoded.get("actions"), list):
            return args
        actions = []
        for action in decoded["actions"]:
            if isinstance(action, str):
                try:
                    action = json.loads(action)
                except ValueError:
                    pass  # Validation reports it.
            if isinstance(action, dict):
                # Flattened fields a model fills with null are not part of that action.
                action = {k: v for k, v in action.items() if v is not None}
            actions.append(action)
        return {**decoded, "actions": actions}


def _prune_action_definitions(schema: dict) -> dict:
    """Keep only definitions reachable from the flattened tool, including nested targets."""
    defs = schema.get("$defs")
    if not defs:
        return schema
    used = set()
    pending = [v for k, v in schema.items() if k != "$defs"]
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(node)
        elif isinstance(node, dict):
            pending.extend(node.values())
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                key = ref.removeprefix("#/$defs/").split("/", 1)[0].replace("~1", "/").replace("~0", "~")
                if key in defs and key not in used:
                    used.add(key)
                    pending.append(defs[key])
    return {**schema, "$defs": {k: v for k, v in defs.items() if k in used}}


def _compact_action(tool):
    if tool.name != "computer_action":
        return tool
    original = tool.parameters_json_schema
    flat = flatten_actions(original)
    if flat is original:
        return tool
    return replace(tool, parameters_json_schema=_prune_action_definitions(flat))


class CompactActionSchema(AbstractCapability):
    """Flatten the advertised actions only. Preserve bounds and the original validation."""

    async def prepare_tools(self, ctx, tool_defs):
        return [_compact_action(t) for t in tool_defs]


def _provider_message(body) -> str:
    if isinstance(body, dict):
        body = body.get("error", body)
    if isinstance(body, dict):
        # OpenRouter may wrap the upstream error in metadata.raw.
        metadata = body.get("metadata")
        raw = metadata.get("raw") if isinstance(metadata, dict) else None
        if isinstance(raw, str) and len(raw) <= 4096:
            return raw.lower()
        return " ".join(body[k][:1024] for k in ("message", "param", "detail", "code")
                        if isinstance(body.get(k), str)).lower()
    return body[:4096].lower() if isinstance(body, str) else ""


def rejected_schema(error: Exception, compat: ModelCompatibility) -> str | None:
    """Identify explicit provider schema errors. Never log provider text."""
    if not (compat.retry_without_patterns or compat.retry_flat_actions):
        return None
    if not isinstance(error, ModelHTTPError) or error.status_code not in (400, 422):
        return None
    message = _provider_message(error.body)
    if not re.search(r"tool schema|function schema|schema for (?:function|tool)|tools?\[|function\.parameters", message):
        return None
    if not re.search(r"unsupported|not (?:supported|allowed|permitted)|does not support|invalid schema|"
                     r"invalid tool schema|unrecognized keyword|unknown keyword", message):
        return None
    if compat.retry_without_patterns and re.search(r"\b(pattern|regex|regular expression)\b", message):
        return "omit_patterns"
    # Flattening replaces only the union at actions.items. Nested anyOfs can remain.
    if (compat.retry_flat_actions and ("computer_action" in message or "properties.actions" in message)
            and (re.search(r"\b(oneof|discriminator|tagged union)\b", message)
                 or re.search(r"\bactions\.items\.anyof\b", message)
                 or re.search(r"\bcontext=\('properties',\s*'actions',\s*'items'\),\s*"
                              r"'anyof' is not (?:permitted|allowed|supported)\b", message))):
        return "flat_actions"
    return None


def adapt_tool_schemas(params, mode: str):
    """Only replace the advertised definitions. Keep local validators and tool handlers."""
    if mode == "flat_actions":
        return replace(params, function_tools=[_compact_action(t) for t in params.function_tools])

    def omit(tool):
        schema = WithoutPatterns(tool.parameters_json_schema).walk()
        return replace(tool, parameters_json_schema=schema)

    return replace(params, function_tools=[omit(t) for t in params.function_tools],
                   output_tools=[omit(t) for t in params.output_tools])
