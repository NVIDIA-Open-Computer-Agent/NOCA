# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Managed Linux launch: bootstrap public identity directly to the trusted CLI."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import time
import select
import signal

from .mcp_relay_identity import RuntimeIdentity, protect_process, verify_runtime
from .mcp_relay_protocol import RelayError, canonical
from .mcp_relay_transport import control, relay_socket, runtime_identity
from .mcp_runtime_io import RuntimeIO


async def activate(settings, identity):
    deadline = time.monotonic() + 25
    while True:
        try:
            await control(relay_socket(settings), identity, "ready")
            return
        except RelayError as error:
            if error.code != "mcp_relay_not_bound" or time.monotonic() >= deadline:
                raise
            await asyncio.sleep(.1)


async def execute_task(settings, args):
    """The protected entry point uses the same approval policy as `run`."""
    from .executor import needs_approval
    from .orchestrator import run_task, resume_task
    if args.operation == "run":
        return await run_task(
            settings, args.task_id, args.query, "sequential",
            approval_required=lambda tool, arguments: not args.approve_tools and needs_approval(tool, arguments),
            approve_tools=args.approve_tools,
        )
    # Resume restores the saved policy; a new launch flag cannot broaden it.
    return await resume_task(settings, args.task_id)


def launch(settings, args):
    verify_runtime()
    protect_process()
    if relay_socket(settings) is None:
        raise RelayError("mcp_relay_configuration_error")
    log = Path(args.log_file)
    log.parent.mkdir(parents=True, exist_ok=True)
    # Public bootstrap travels on an inherited pipe, never a writable state file.
    reader, writer = os.pipe()
    pid = os.fork()
    if pid:
        os.close(writer)
        try:
            with os.fdopen(reader, "rb") as handle:
                if not select.select([handle], [], [], 10)[0]:
                    raise ValueError
                manifest = json.loads(handle.readline(4096))
            runtime_pid = manifest.get("runtime_pid")
            if (manifest.get("pid") != pid or type(runtime_pid) is not int or runtime_pid <= 0
                    or manifest.get("scope") != args.scope_id):
                raise ValueError
            return {"identity": manifest, "pid": runtime_pid}
        except (ValueError, OSError):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(pid, 0)
            raise RelayError("mcp_relay_launch_failed") from None
    os.close(reader)
    os.setsid()
    descriptor = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    for target in (1, 2):
        os.dup2(descriptor, target)
    os.close(descriptor)
    with open(os.devnull, "rb") as null:
        os.dup2(null.fileno(), 0)
    identity, network = None, None
    outcome = {"ok": False, "status": "interrupted", "error": "mcp_relay_launch_failed"}
    try:
        # Fork before private-key generation. Only the helper becomes
        # inspectable, after it closes the public bootstrap pipe.
        network = RuntimeIO()
        network.install()
        identity = RuntimeIdentity(args.scope_id, args.broker_key, peer_pid=network.pid)
        with os.fdopen(writer, "wb") as handle:
            writer = None  # The context now owns this descriptor, including on error.
            handle.write(canonical(identity.manifest()) + b"\n")
        runtime_identity.set(identity)
        asyncio.run(activate(settings, identity))
        if args.operation == "mcp-check":
            from .mcp import check_server
            data = asyncio.run(check_server(settings, args.server))
            outcome = {"ok": True, "data": data}
        else:
            data = asyncio.run(execute_task(settings, args))
            outcome = {"ok": True, "status": data["status"]}
    except BaseException as error:
        code = getattr(error, "code", "mcp_relay_launch_failed")
        outcome["error"] = code
        print(json.dumps({"event": "mcp_runtime_failed", "code": code}), flush=True)
    finally:
        if writer is not None:
            os.close(writer)
        if identity is not None:
            try:
                asyncio.run(control(relay_socket(settings), identity, "complete", outcome=outcome))
            except Exception:
                pass  # A disconnected broker already blocks subsequent dispatches.
        if network is not None:
            network.close()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if outcome["ok"] else 5)
