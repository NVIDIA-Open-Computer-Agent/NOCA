# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic MCP transport over an authenticated, host-initiated SSH connection.

The host opens upstream SDK transports using its own credentials. The sandbox
only sees protocol messages, a private Unix socket and public server names.
Each client gets its own upstream session; IDs and capabilities pass unchanged.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import json
import os
from pathlib import Path
import shlex
import stat
import sys
import re
from uuid import uuid4
from .mcp_relay_protocol import VERSION, RelayError, sign, strict_json

MAX_FRAME = 16 * 1024 * 1024
MAX_SESSIONS = 32


async def read_frame(reader):
    line = await reader.readline()
    if not line:
        return None
    frame = strict_json(line)
    if not isinstance(frame, dict):
        raise ValueError("Invalid relay frame")
    return frame


class FrameWriter:
    def __init__(self, writer):
        self.writer = writer
        self.lock = asyncio.Lock()

    async def send(self, **frame):
        data = json.dumps(frame, separators=(",", ":")).encode() + b"\n"
        if len(data) > MAX_FRAME:
            raise ValueError("Relay frame exceeds limit")
        async with self.lock:
            self.writer.write(data)
            await self.writer.drain()


async def stdio_streams():
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=MAX_FRAME)
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin.buffer)
    transport, protocol = await loop.connect_write_pipe(asyncio.streams.FlowControlMixin, sys.stdout.buffer)
    return reader, asyncio.StreamWriter(transport, protocol, None, loop)


@asynccontextmanager
async def upstream(settings, name, http_failures):
    """Use the SDK's raw transport streams; the sandbox owns MCP initialization."""
    import httpx2
    from mcp.client.sse import sse_client
    from mcp.client.stdio import StdioServerParameters, stdio_client
    from mcp.client.streamable_http import streamable_http_client
    from .config import ConfigurationError
    from .mcp import _environment, connection_error
    from .credentials import resolve_mcp
    from .mcp_oauth import oauth_provider

    server = settings.mcp.servers[name]

    async def observe_response(response):
        # SDK negotiation can replace HTTP failures with protocol errors. Keep
        # their safe status diagnosis, without retaining response bodies.
        if response.status_code >= 400:
            try:
                response.raise_for_status()
            except httpx2.HTTPStatusError as error:
                http_failures.append(connection_error(name, error))
        else:
            http_failures.clear()

    def http_client_factory(**kwargs):
        return httpx2.AsyncClient(event_hooks={"response": [observe_response]}, **kwargs)

    async with AsyncExitStack() as stack:
        reference_headers, reference_env = await asyncio.to_thread(resolve_mcp, server)
        if server.url:
            headers = {**_environment(server.headers_env), **reference_headers}
            if any("\r" in value or "\n" in value for value in headers.values()):
                raise ConfigurationError("Invalid MCP header environment value")
            if server.authorization is not None:
                headers.setdefault("Authorization", server.authorization.get_secret_value())
            auth = oauth_provider(settings, name, server) if server.oauth else None
            if server.url.endswith("/sse"):
                streams = await stack.enter_async_context(sse_client(
                    server.url, headers=headers, auth=auth, timeout=settings.mcp.timeout_seconds,
                    httpx_client_factory=http_client_factory))
            else:
                client = await stack.enter_async_context(http_client_factory(
                    headers=headers, auth=auth, follow_redirects=True,
                    timeout=httpx2.Timeout(settings.mcp.timeout_seconds)))
                streams = await stack.enter_async_context(streamable_http_client(server.url, http_client=client))
        else:
            # External server stderr may contain secrets. It stays on the host
            # and is not part of the multiplexed protocol or CLI diagnostics.
            errlog = stack.enter_context(open(os.devnull, "w"))
            streams = await stack.enter_async_context(stdio_client(StdioServerParameters(
                command=server.command, args=server.args, cwd=server.cwd,
                env={**_environment(server.env_vars), **reference_env}), errlog=errlog))
        yield streams[:2]


class SignedOutput:
    def __init__(self, outgoing, channel, context, signer):
        self.outgoing, self.channel, self.context, self.signer = outgoing, channel, context, signer
        self.sequence = 0

    async def send(self, payload):
        self.sequence += 1
        body = {"version": VERSION, "scope": self.context["scope"], "generation": self.context["generation"],
                "channel": self.context["channel"], "sequence": self.sequence, "payload": payload}
        await self.outgoing.send(op="message", channel=self.channel, message={"auth": sign(self.signer, body)})


async def host_session(settings, name, incoming, outgoing, gate, scope_id, scope):
    from mcp import types
    from mcp.shared.message import SessionMessage
    from pydantic import TypeAdapter
    from .mcp import MCPEnvironmentError, connection_error
    from .mcp_oauth import auth_error
    from .config import ConfigurationError
    http_failures = []
    pending, dispatched = {}, set()
    catalog = []

    async def send_requests(write):
        while True:
            payload = await incoming.get()
            if payload is None:
                return
            message = payload.get("message", {})
            try:
                if payload.get("op") != "rpc":
                    raise RelayError("mcp_relay_method_denied")
                # Validate RPC shape before consuming an authorization.
                TypeAdapter(types.JSONRPCMessage).validate_python(message)
                key, saved, message = gate.authorize(scope_id, scope, name, message)
                if saved is not None:
                    await outgoing.send({"op": "rpc", "message": {**saved, "id": message["id"]}})
                    continue
                if "id" in message:
                    pending[message["id"]] = (message.get("method"), key, message.get("params", {}))
                if key:
                    dispatched.add(key)
                await write.send(SessionMessage(TypeAdapter(types.JSONRPCMessage).validate_python(message)))
            except RelayError as error:
                gate.store.denial(scope, name, message, error.code)
                if "id" in message:
                    await outgoing.send({"op": "rpc", "message": rpc_error(message["id"], error.code)})

    async def receive_responses(read, write):
        nonlocal catalog
        async for message in read:
            if isinstance(message, Exception):
                raise message
            payload = message.message.model_dump(mode="json", by_alias=True, exclude_none=True)
            if "method" in payload:
                # The protected relay advertises no sampling, elicitation or roots authority.
                if "id" in payload:
                    await write.send(SessionMessage(TypeAdapter(types.JSONRPCMessage).validate_python(
                        rpc_error(payload["id"], "mcp_relay_method_denied"))))
                    continue
                if payload["method"] != "notifications/tools/list_changed":
                    continue
                with gate.store.connection() as db:
                    from .mcp_relay_protocol import digest
                    db.execute("DELETE FROM records WHERE kind='catalog' AND id=?",
                               (digest([scope["target"], name, scope["servers"][name]]),))
            method, key, params = pending.pop(payload.get("id"), (None, None, {}))
            if method == "tools/list" and "result" in payload:
                if not params.get("cursor"):
                    catalog = []
                catalog.extend(payload["result"].get("tools", []))
                gate.catalog(scope, name, catalog, params.get("_meta"))
            if isinstance(message.message, types.JSONRPCError):
                if http_failures:
                    # SDK v2 can turn HTTP failures into wire-level RPC errors.
                    # Preserve their diagnosis and discard transport error bodies.
                    payload = rpc_error(message.message.id, http_failures[-1].code)
                elif message.message.id is None:
                    payload["id"] = None  # Errors without an ID require explicit null.
            if key:
                gate.store.outcome(key, payload)
                dispatched.discard(key)
            await outgoing.send({"op": "rpc", "message": payload})

    try:
        async with upstream(settings, name, http_failures) as (read, write):
            requests = asyncio.create_task(send_requests(write))
            responses = asyncio.create_task(receive_responses(read, write))
            try:
                done, _ = await asyncio.wait((requests, responses), return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
                if responses in done:
                    raise RelayError("mcp_relay_unavailable")
            finally:
                requests.cancel()
                responses.cancel()
                await asyncio.gather(requests, responses, return_exceptions=True)
    except Exception as error:
        if isinstance(error, RelayError):
            failure = {"code": error.code}
        elif isinstance(error, MCPEnvironmentError):
            failure = {"code": error.code, "variable": error.variable}
        elif isinstance(error, ConfigurationError):
            failure = {"code": "mcp_configuration_error"}
        else:
            diagnosis = auth_error(name, error, settings.mcp.servers[name])
            diagnosis = diagnosis or (http_failures[-1] if http_failures else connection_error(name, error))
            failure = {"code": diagnosis.code}
        await outgoing.send({"op": "error", **failure})
    finally:
        for key in dispatched:
            gate.store.outcome(key)


async def host_control_session(incoming, outgoing, gate, scope_id, scope):
    while (payload := await incoming.get()) is not None:
        try:
            if payload.get("op") != "control":
                raise RelayError("mcp_relay_method_denied")
            method = payload.get("method")
            if method == "ready":
                result = {"ready": True}
            elif method == "prepare":
                result = gate.prepare(scope_id, scope, payload["request_id"], payload["calls"])
            elif method == "complete":
                result = gate.store.finish(scope_id, scope["identity"]["generation"], payload["outcome"])
            else:
                raise RelayError("mcp_relay_method_denied")
            await outgoing.send({"op": "control", "result": result})
        except (KeyError, RelayError) as error:
            await outgoing.send({"op": "error", "code": getattr(error, "code", "mcp_relay_access_denied")})


async def host_bridge(settings, names, reader, writer, *, store, on_ready=None, load_current=None):
    """Bounded multiplexing; a broken registration only closes its own session."""
    outgoing = FrameWriter(writer)
    sessions = {}
    from .mcp_authorization import AuthorizationGate
    gate = AuthorizationGate(store, load_current or (lambda: settings))
    try:
        while (frame := await read_frame(reader)) is not None:
            op, channel = frame.get("op"), frame.get("channel")
            if op == "ready":
                if frame.get("version") != VERSION:
                    raise RelayError("mcp_relay_incompatible")
                if on_ready:
                    on_ready()
            elif op == "open":
                signed = None
                try:
                    proof = frame["auth"]
                    context = proof["body"]
                    if not isinstance(context, dict) or any(
                        not isinstance(context.get(field), str)
                        or not re.fullmatch(r"[0-9a-f]{" + str(length) + "}", context[field])
                        for field, length in (("scope", 64), ("generation", 32), ("channel", 32))
                    ):
                        raise RelayError("mcp_relay_access_denied")
                    signed = SignedOutput(outgoing, channel, context, store.signer)
                    body, scope = store.authenticate(proof, peer=frame["peer"])
                    payload = body["payload"]
                    name = payload.get("server")
                    if (payload.get("op") != "open" or channel in sessions or len(sessions) >= MAX_SESSIONS
                            or (name is not None and name not in names)):
                        raise RelayError("mcp_relay_access_denied")
                    current = gate.load_current()
                    if name is not None:
                        gate.registration(scope, name)
                    incoming = asyncio.Queue(maxsize=16)
                    await signed.send({"op": "opened"})
                    coroutine = (host_control_session(incoming, signed, gate, body["scope"], scope)
                                 if name is None else host_session(current, name, incoming, signed, gate, body["scope"], scope))
                    task = asyncio.create_task(coroutine)
                    sessions[channel] = (incoming, task, signed, body)
                except (KeyError, TypeError, RelayError) as error:
                    code = getattr(error, "code", "mcp_relay_access_denied")
                    if signed:
                        try:
                            await signed.send({"op": "error", "code": code})
                        except KeyError:
                            pass
                    await outgoing.send(op="close", channel=channel)
            elif channel in sessions:
                incoming, task, signed, context = sessions[channel]
                if op == "close":
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    sessions.pop(channel, None)
                elif op == "message" and not task.done():
                    try:
                        body, scope = store.authenticate(frame["auth"])
                        if any(body[field] != context[field] for field in ("scope", "generation", "channel")):
                            raise RelayError("mcp_relay_access_denied")
                        incoming.put_nowait(body["payload"])
                    except asyncio.QueueFull:
                        # Backpressure is scoped to one MCP session. A blocked
                        # upstream must not stall the shared SSH dispatcher.
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        await signed.send({"op": "error", "code": "mcp_relay_busy"})
                        await outgoing.send(op="close", channel=channel)
                        sessions.pop(channel, None)
                    except (KeyError, RelayError) as error:
                        await signed.send({"op": "error", "code": getattr(error, "code", "mcp_relay_access_denied")})
    finally:
        for _, task, _, _ in sessions.values():
            task.cancel()
        await asyncio.gather(*(task for _, task, _, _ in sessions.values()), return_exceptions=True)


async def host_relay(settings, ssh_config, ssh_host, socket_path, names, target, instance):
    from .config import load_settings
    from .mcp_authorization_store import AuthorizationStore
    if not names or any(name not in settings.mcp.servers for name in names):
        raise ValueError("Unregistered relay server")
    store = AuthorizationStore(settings.mcp.registry_file)
    epoch = store.relay_start(target, instance, names)
    remote = ["/usr/local/bin/python3", "-I", "-m", "noca_agent.mcp_relay", "listen", "--socket", str(socket_path)]
    for name in names:
        remote.extend(("--server", name))
    try:
        process = await asyncio.create_subprocess_exec(
            "ssh", "-F", str(ssh_config), "-T", "-o", "BatchMode=yes", "-o", "ControlMaster=no",
            "-o", "ControlPath=none", "-o", "ForkAfterAuthentication=no", "-o", "ConnectTimeout=15", ssh_host, shlex.join(remote),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            limit=MAX_FRAME)
    except BaseException:
        store.relay_touch(target, epoch, stop=True)
        raise
    ready = asyncio.Event()
    def on_ready():
        ready.set()
        print(json.dumps({"event": "mcp_relay_ready", "servers": sorted(names), "credentials": "host_local", "protocol": VERSION}), flush=True)
    async def heartbeat():
        while True:
            store.relay_touch(target, epoch)
            await asyncio.sleep(10)
    lease = asyncio.create_task(heartbeat())
    try:
        bridge = asyncio.create_task(host_bridge(settings, frozenset(names), process.stdout, process.stdin,
            store=store, on_ready=on_ready, load_current=lambda: load_settings(
                mcp_registry_file=settings.mcp.registry_file, resolve_credentials=False)))
        startup = asyncio.create_task(ready.wait())
        try:
            done, _ = await asyncio.wait((bridge, startup), timeout=30, return_when=asyncio.FIRST_COMPLETED)
            if not done or not ready.is_set():
                raise RuntimeError("Managed SSH relay did not become ready")
            await bridge
        finally:
            bridge.cancel()
            startup.cancel()
            await asyncio.gather(bridge, startup, return_exceptions=True)
        if await process.wait() != 0:
            raise RuntimeError("Managed SSH relay unavailable")
    finally:
        lease.cancel()
        await asyncio.gather(lease, return_exceptions=True)
        store.relay_touch(target, epoch, stop=True)
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 5)
            except TimeoutError:
                process.kill()
                await process.wait()


@asynccontextmanager
async def private_socket(path, handler):
    """The sandbox socket is owner-only and has one live managed relay owner."""
    import fcntl  # Sandbox helper runs in the Linux agent image on every host OS.
    from .mcp_host import linked_path

    path = Path(path).absolute()
    for parent in reversed((path.parent, *path.parent.parents)):
        if linked_path(parent):
            raise ValueError("Linked relay directory")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.parent.stat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError("Relay directory must be private")
    descriptor = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1:
            raise ValueError("Foreign relay lock")
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists() or path.is_symlink():
            info = path.lstat()
            if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
                raise ValueError("Foreign relay socket")
            path.unlink()  # Lock proves any previous listener has released ownership.
        server = await asyncio.start_unix_server(handler, path=str(path), limit=MAX_FRAME)
        path.chmod(0o600)
        inode = path.stat().st_ino
        try:
            yield server
        finally:
            server.close()
            await server.wait_closed()
            if path.exists() and path.lstat().st_ino == inode:
                path.unlink()
    finally:
        os.close(descriptor)


async def sandbox_listener(socket_path, names):
    import socket
    import struct
    reader, writer = await stdio_streams()
    outgoing = FrameWriter(writer)
    channels, handlers = {}, set()

    async def handle(client_reader, client_writer):
        channel = uuid4().hex
        task = asyncio.current_task()
        handlers.add(task)
        try:
            frame = await asyncio.wait_for(read_frame(client_reader), 10)
            if not frame or set(frame) != {"auth"}:
                await FrameWriter(client_writer).send(error="mcp_relay_access_denied")
                return
            name = frame["auth"].get("body", {}).get("payload", {}).get("server")
            peer_socket = client_writer.get_extra_info("socket")
            pid, uid, _ = struct.unpack("3i", peer_socket.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            if (name is not None and name not in names) or uid != os.getuid() or len(channels) >= MAX_SESSIONS:
                await FrameWriter(client_writer).send(error="mcp_relay_access_denied")
                return
            channels[channel] = FrameWriter(client_writer)
            await outgoing.send(op="open", channel=channel, auth=frame["auth"], peer={"pid": pid, "uid": uid})
            while (message := await read_frame(client_reader)) is not None:
                if set(message) != {"auth"}:
                    break
                await outgoing.send(op="message", channel=channel, auth=message["auth"])
        except (ConnectionError, ValueError, TimeoutError):
            pass
        finally:
            channels.pop(channel, None)
            try:
                await outgoing.send(op="close", channel=channel)
            except (ConnectionError, BrokenPipeError):
                pass
            client_writer.close()
            await client_writer.wait_closed()
            handlers.discard(task)

    async with private_socket(socket_path, handle):
        await outgoing.send(op="ready", version=VERSION)
        try:
            while (frame := await read_frame(reader)) is not None:
                client = channels.get(frame.get("channel"))
                if client is None:
                    continue
                try:
                    if frame.get("op") == "message":
                        await client.send(**frame["message"])
                    elif frame.get("op") == "error":
                        await client.send(error=frame.get("code"), variable=frame.get("variable"))
                    elif frame.get("op") == "close":
                        client.writer.close()
                except ConnectionError:
                    client.writer.close()
        finally:
            for task in handlers:
                task.cancel()
            await asyncio.gather(*handlers, return_exceptions=True)


def rpc_error(request_id, code, variable=None):
    data = {"noca_mcp_code": code}
    if variable:
        data["variable"] = variable
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32000, "message": code, "data": data}}


async def sandbox_connect(socket_path, name):
    reader, writer = await stdio_streams()
    outgoing = FrameWriter(writer)
    # Read initialization first so unavailable relays produce a structured MCP
    # error, instead of leaving initialization waiting on an unexplained EOF.
    initial = await read_frame(reader)
    if initial is None:
        return
    try:
        remote_reader, remote_writer = await asyncio.open_unix_connection(str(socket_path), limit=MAX_FRAME)
    except OSError:
        await outgoing.send(**rpc_error(initial.get("id"), "mcp_relay_unavailable"))
        while (message := await read_frame(reader)) is not None:
            if "id" in message:
                await outgoing.send(**rpc_error(message["id"], "mcp_relay_unavailable"))
        return
    pending = {initial["id"]} if "id" in initial and "method" in initial else set()
    failure = None
    async def requests():
        remote = FrameWriter(remote_writer)
        await remote.send(server=name)
        await remote.send(**initial)
        while (message := await read_frame(reader)) is not None:
            if "id" in message and "method" in message:
                pending.add(message["id"])
            if failure:
                if "id" in message and "method" in message:
                    await outgoing.send(**rpc_error(message["id"], failure["error"], failure.get("variable")))
                    pending.discard(message["id"])
            else:
                await remote.send(**message)

    async def responses():
        nonlocal failure
        while (message := await read_frame(remote_reader)) is not None:
            if isinstance(message.get("error"), str):
                failure = message
                break
            if "id" in message and "method" not in message:
                pending.discard(message["id"])
            await outgoing.send(**message)
        failure = failure or {"error": "mcp_relay_unavailable"}
        for request_id in list(pending):
            await outgoing.send(**rpc_error(request_id, failure["error"], failure.get("variable")))
            pending.discard(request_id)
        # SDK capability probing can fall back to initialize after an error.
        # Keep returning the diagnostic until the client closes stdin.
        await asyncio.Event().wait()

    tasks = (asyncio.create_task(requests()), asyncio.create_task(responses()))
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        remote_writer.close()
        await remote_writer.wait_closed()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("listen", "connect"))
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--server", default=[], action="append")
    args = parser.parse_args()
    try:
        if args.mode == "listen":
            from .mcp_relay_identity import verify_runtime
            verify_runtime()
        asyncio.run(sandbox_listener(args.socket, frozenset(args.server)) if args.mode == "listen"
                    else sandbox_connect(args.socket, args.server[0]))
    except (KeyboardInterrupt, BrokenPipeError):
        return 0
    except Exception as error:
        reason = getattr(error, "code", None) or type(error).__name__
        print(f"mcp_relay_unavailable: {reason}", file=sys.stderr)
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
