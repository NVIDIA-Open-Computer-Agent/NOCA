# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider-neutral policy for the actual MCP method, tool and arguments."""
from __future__ import annotations

import jsonschema

from .mcp_relay_protocol import CALL_META, RelayError, digest, canonical
from mcp_types import CLIENT_INFO_META_KEY, CLIENT_CAPABILITIES_META_KEY, PROTOCOL_VERSION_META_KEY, LOG_LEVEL_META_KEY

PROTOCOL_META = {CLIENT_INFO_META_KEY, CLIENT_CAPABILITIES_META_KEY, PROTOCOL_VERSION_META_KEY, LOG_LEVEL_META_KEY}

DISCOVERY = {"initialize", "server/discover", "ping", "tools/list"}
NOTIFICATIONS = {"notifications/initialized", "notifications/cancelled", "notifications/progress"}


def fingerprint(server):
    value = server.model_dump(mode="json")
    if server.authorization:
        value["authorization"] = server.authorization.get_secret_value()
    return digest(value)


def validate_schema(schema):
    pending = [schema]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            if any(key in item and not str(item[key]).startswith("#")
                   for key in ("$ref", "$dynamicRef", "$recursiveRef")):
                raise RelayError("mcp_relay_schema_unsupported")
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    try:
        validator = jsonschema.validators.validator_for(schema)
        validator.check_schema(schema)
        return validator(schema)
    except jsonschema.exceptions.SchemaError:
        raise RelayError("mcp_relay_schema_unsupported") from None


class AuthorizationGate:
    def __init__(self, store, load_current):
        self.store, self.load_current = store, load_current

    def registration(self, scope, name):
        server = self.load_current().mcp.servers.get(name)
        if not server or scope["servers"].get(name) != fingerprint(server):
            raise RelayError("mcp_relay_scope_changed")
        return server

    def catalog(self, scope, name, tools, metadata=None):
        self.registration(scope, name)
        schemas = {}
        for tool in tools:
            schema = tool.get("inputSchema")
            if not isinstance(tool.get("name"), str) or not isinstance(schema, dict):
                raise RelayError("mcp_relay_schema_unsupported")
            validate_schema(schema)
            schemas[tool["name"]] = schema
        with self.store.connection() as db:
            protocol = {key: value for key, value in (metadata or {}).items() if key in PROTOCOL_META}
            self.store.put(db, "catalog", digest([scope["target"], name, scope["servers"][name]]), {"tools": schemas, "protocol": protocol})

    def catalog_data(self, scope, name):
        self.registration(scope, name)
        with self.store.connection() as db:
            value = self.store.get(db, "catalog", digest([scope["target"], name, scope["servers"][name]]))
        if value is None:
            raise RelayError("mcp_relay_catalog_unavailable")
        return value

    def schemas(self, scope, name):
        return self.catalog_data(scope, name)["tools"]

    def call(self, scope, name, tool, arguments):
        catalog = self.catalog_data(scope, name)
        schema = catalog["tools"].get(tool)
        if schema is None:
            raise RelayError("mcp_relay_catalog_changed")
        try:
            validate_schema(schema).validate(arguments)
        except jsonschema.exceptions.ValidationError:
            raise RelayError("mcp_relay_arguments_invalid") from None
        return {"server": name, "registration": scope["servers"][name], "method": "tools/call",
                "server_tool": tool, "schema": digest([schema, catalog["protocol"]]), "arguments": digest(arguments)}

    def prepare(self, scope_id, scope, request_id, calls):
        if scope["kind"] != "task" or not isinstance(calls, list) or not 1 <= len(calls) <= 64:
            raise RelayError("mcp_relay_access_denied")
        aliases = {}
        for name in scope["servers"]:
            # An optional unavailable server need not have produced a catalog.
            with self.store.connection() as db:
                catalog = self.store.get(db, "catalog", digest([scope["target"], name, scope["servers"][name]])) or {}
                schemas = catalog.get("tools", {})
            for tool in schemas:
                alias = f"mcp_{name}_{tool}"
                if alias in aliases:
                    raise RelayError("mcp_relay_catalog_changed")
                aliases[alias] = (name, tool)
        records = []
        for call in calls:
            if set(call) != {"call_id", "tool", "args", "step_id", "profile"} or call["tool"] not in aliases:
                raise RelayError("mcp_relay_catalog_changed")
            name, tool = aliases[call["tool"]]
            records.append({**call, **self.call(scope, name, tool, call["args"])})
        return self.store.prepare(scope_id, request_id, records)

    def authorize(self, scope_id, scope, name, message):
        self.registration(scope, name)
        method = message.get("method")
        if method in DISCOVERY or method in NOTIFICATIONS:
            return None, None, message
        if method != "tools/call" or scope["kind"] != "task" or "id" not in message:
            raise RelayError("mcp_relay_method_denied")
        params = dict(message.get("params") or {})
        if set(params) - {"name", "arguments", "_meta"}:
            raise RelayError("mcp_relay_method_denied")
        metadata = dict(params.get("_meta") or {})
        context = metadata.pop(CALL_META, None)
        if not isinstance(context, dict) or set(context) != {"call_id"}:
            raise RelayError("mcp_relay_approval_required")
        progress = metadata.pop("progressToken", None)
        if progress is not None and type(progress) not in (str, int):
            raise RelayError("mcp_relay_method_denied")
        if set(metadata) - PROTOCOL_META:
            raise RelayError("mcp_relay_method_denied")
        if canonical(metadata) != canonical(self.catalog_data(scope, name)["protocol"]):
            raise RelayError("mcp_relay_approval_required")
        if metadata:
            params["_meta"] = metadata
        else:
            params.pop("_meta", None)
        actual = self.call(scope, name, params.get("name"), params.get("arguments", {}))
        key, saved = self.store.claim(scope_id, context["call_id"], actual)
        return key, saved, {**message, "params": params}
