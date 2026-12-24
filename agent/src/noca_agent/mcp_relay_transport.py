# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SDK transport inside the protected runtime; signing keys never reach children."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
from uuid import uuid4

import anyio
from fastmcp.client.transports.base import ClientTransport, TransportOptions
from mcp import types
from mcp.shared.message import SessionMessage
from pydantic import TypeAdapter

from .mcp_relay_protocol import MAX_FRAME, VERSION, RelayError, canonical, strict_json, verify

runtime_identity = ContextVar("noca_mcp_runtime_identity", default=None)


def wire_message(message):
    """Keep SDK telemetry out of the authorized server call's metadata."""
    value = message.model_dump(mode="json", by_alias=True, exclude_none=True)
    if value.get("method") == "tools/call":
        metadata = value.get("params", {}).get("_meta", {})
        # Both the MCP dispatcher and FastMCP inject W3C trace context. This
        # belongs to local instrumentation, not the approved server operation.
        metadata.pop("traceparent", None)
        metadata.pop("tracestate", None)
    return value


class RelayConnection:
    def __init__(self, socket_path, identity, server=None):
        self.socket_path, self.identity, self.server = socket_path, identity, server
        self.channel = uuid4().hex
        self.sequence = 0
        self.lock = asyncio.Lock()

    async def __aenter__(self):
        try:
            self.reader, self.writer = await asyncio.wait_for(
                asyncio.open_unix_connection(str(self.socket_path), limit=MAX_FRAME), 10)
            await self.send({"op": "open", "server": self.server})
            response = await asyncio.wait_for(self.receive(), 15)
            if response != {"op": "opened"}:
                raise RelayError("mcp_relay_access_denied")
            return self
        except BaseException:
            if hasattr(self, "writer"):
                self.writer.close()
                await self.writer.wait_closed()
            raise

    async def __aexit__(self, *args):
        self.writer.close()
        await self.writer.wait_closed()

    async def send(self, payload):
        value = canonical({"auth": self.identity.sign(self.channel, payload)}) + b"\n"
        if len(value) > MAX_FRAME:
            raise RelayError("mcp_relay_frame_too_large")
        async with self.lock:
            self.writer.write(value)
            await self.writer.drain()

    async def receive(self):
        line = await self.reader.readline()
        if not line:
            raise RelayError("mcp_relay_unavailable")
        frame = strict_json(line)
        body = verify(frame.get("auth"), self.identity.broker_key)
        if (set(body) != {"version", "scope", "generation", "channel", "sequence", "payload"}
                or body["version"] != VERSION or body["scope"] != self.identity.scope
                or body["generation"] != self.identity.generation or body["channel"] != self.channel
                or body["sequence"] != self.sequence + 1):
            raise RelayError("mcp_relay_access_denied")
        self.sequence = body["sequence"]
        payload = body["payload"]
        if payload.get("op") == "error":
            if payload.get("code") in {"mcp_environment_missing", "mcp_environment_invalid"}:
                from .mcp import MCPEnvironmentError
                raise MCPEnvironmentError(payload["variable"], payload["code"])
            raise RelayError(payload["code"])
        return payload


class RelayTransport(ClientTransport):
    def __init__(self, socket_path, server, identity):
        self.socket_path, self.server, self.identity = socket_path, server, identity
        self.failure = None

    @asynccontextmanager
    async def connect_session(self, *, transport_options=None, **session_kwargs):
        options = transport_options or TransportOptions()
        async with RelayConnection(self.socket_path, self.identity, self.server) as connection:
            incoming_writer, incoming = anyio.create_memory_object_stream(0)
            outgoing, outgoing_reader = anyio.create_memory_object_stream(0)

            async def read():
                async with incoming_writer:
                    try:
                        while True:
                            payload = await connection.receive()
                            if payload.get("op") != "rpc":
                                raise RelayError("mcp_relay_access_denied")
                            value = TypeAdapter(types.JSONRPCMessage).validate_python(payload["message"])
                            await incoming_writer.send(SessionMessage(value))
                    except Exception as error:
                        self.failure = error
                        await incoming_writer.send(error)

            async def write():
                async with outgoing_reader:
                    async for value in outgoing_reader:
                        payload = wire_message(value.message)
                        await connection.send({"op": "rpc", "message": payload})

            async with anyio.create_task_group() as group:
                group.start_soon(read)
                group.start_soon(write)
                try:
                    async with options.session_class(incoming, outgoing, **session_kwargs) as session:
                        yield session
                finally:
                    group.cancel_scope.cancel()


async def control(socket_path, identity, method, *, timeout=20, **arguments):
    async with RelayConnection(socket_path, identity) as connection:
        await connection.send({"op": "control", "method": method, **arguments})
        payload = await asyncio.wait_for(connection.receive(), timeout)
        if payload.get("op") != "control":
            raise RelayError("mcp_relay_access_denied")
        return payload["result"]


def relay_socket(settings):
    return next((server.relay.socket for server in settings.mcp.servers.values() if server.relay), settings.transfer.relay_socket)


async def publish_approvals(settings, request):
    prefixes = tuple(f"mcp_{name}_" for name, server in settings.mcp.servers.items() if server.relay)
    calls = [call for call in request.approvals if call["tool"] == "transfer_artifact" or (prefixes and call["tool"].startswith(prefixes))]
    if not calls:
        return
    identity = runtime_identity.get()
    if identity is None:
        raise RelayError("mcp_relay_access_denied")
    await control(relay_socket(settings), identity, "prepare", request_id=request.request_id, calls=calls)
