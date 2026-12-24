# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only control operations invoked by the trusted CLI over stdio."""
from __future__ import annotations

from .mcp_authorization import fingerprint
from .mcp_authorization_store import AuthorizationStore
from .mcp_relay_protocol import RelayError


def execute(settings, request):
    store = AuthorizationStore(settings.mcp.registry_file)
    operation = request.get("op")
    if operation == "scope":
        target, task = request["target"], request["task"]
        with store.connection() as db:
            relay = store.get(db, "relay", target)
        if not relay:
            raise RelayError("mcp_relay_unavailable")
        selected = request.get("servers") or relay["servers"]
        if any(name not in relay["servers"] or name not in settings.mcp.servers for name in selected):
            raise RelayError("mcp_relay_scope_changed")
        servers = {name: fingerprint(settings.mcp.servers[name]) for name in sorted(selected)}
        return store.scope(target, task, servers, request.get("kind", "task"))
    if operation == "bind":
        return store.bind(request["identity"])
    if operation == "outcome":
        return {"outcome": store.launch_outcome(request["scope"])}
    if operation == "view":
        return {"batch": store.batch(request["target"], request["task"], request["request_id"])}
    if operation == "audit":
        return store.audit(request["target"], request["task"])
    if operation == "decide":
        return store.decide(request["target"], request["task"], request["request_id"],
                            request["decision"], request["calls"])
    if operation == "revoke":
        return store.revoke(request["target"], request["task"])
    raise RelayError("mcp_relay_method_denied")
