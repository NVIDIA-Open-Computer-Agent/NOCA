# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conservative decoding of JSON containers sent as strings by some tool-calling models."""

import json
import math


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key")
    return obj


def _finite(text):
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("Non-finite number")
    return number


def _parse(text):
    try:
        return json.loads(text, object_pairs_hook=_unique_object, parse_float=_finite, parse_constant=_finite)
    except (ValueError, RecursionError):
        return None


def _options(forms, defs):
    """Resolve local Pydantic references and unions. An unknown branch may accept text."""
    pending = list(forms)
    options = []
    for _ in range(128):  # Bound cyclic references and repeated expansion of shared definitions.
        if not pending:
            return options
        form = pending.pop()
        if not isinstance(form, dict):
            return []
        if "$ref" in form:
            ref = form["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/$defs/"):
                return []
            pending.append(defs.get(ref.removeprefix("#/$defs/")))
        elif "anyOf" in form or "oneOf" in form:
            branches = form.get("anyOf", form.get("oneOf"))
            if not isinstance(branches, list) or not branches:
                return []
            pending.extend(branches)
        else:
            kind = form.get("type")
            kinds = [kind] if isinstance(kind, str) else kind
            if not isinstance(kinds, list) or not kinds:
                return []
            options.append((kinds, form))
    return []


def decode_json_strings(args, schema: dict):
    """Return the original arguments unless an entire string encodes an expected container.

    Visit only declared properties and array items. Keys in free-form maps, argument
    contents and malformed fragments never enter the repair log. The SDK still
    validates the resulting arguments before any approval check or tool execution.
    """
    root = _parse(args) if isinstance(args, str) else args
    if not isinstance(root, dict):
        return args, []
    defs = schema.get("$defs", {})
    repaired = []

    def decode(value, forms, path, depth):
        if depth > 24 or not forms:
            return value
        options = _options(forms, defs)
        if not options:
            return value
        if isinstance(value, str):
            expected = {"[": "array", "{": "object"}.get(value.lstrip()[:1])
            if not expected or any("string" in kinds for kinds, _ in options):
                return value
            if not any(expected in kinds for kinds, _ in options):
                return value
            parsed = _parse(value)
            if not isinstance(parsed, (dict, list)):
                return value
            value = parsed
            repaired.append(path)
        if isinstance(value, list):
            arrays = [form for kinds, form in options if "array" in kinds]
            if not arrays or any("prefixItems" in form for form in arrays):
                return value
            items = [form.get("items") for form in arrays]
            return [decode(item, items, f"{path}[{index}]", depth + 1) for index, item in enumerate(value)]
        if isinstance(value, dict):
            objects = [form for kinds, form in options if "object" in kinds]
            result = value.copy()
            for name, item in value.items():
                fields = []
                for obj in objects:
                    if name in obj.get("properties", {}):
                        fields.append(obj["properties"][name])
                    elif obj.get("additionalProperties") is not False or "patternProperties" in obj:
                        break  # An open branch could accept this value unchanged.
                else:
                    if fields:
                        result[name] = decode(item, fields, f"{path}.{name}", depth + 1)
            return result
        return value

    fixed = decode(root, [schema], "$", 0)
    return (fixed if repaired else args), repaired
