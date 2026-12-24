# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded file streaming over the protected host relay; never handles SSH secrets."""
from __future__ import annotations

import asyncio
import base64
import ctypes
import hashlib
import os
from pathlib import Path
import stat

from pydantic_ai import ModelRetry

from .mcp_relay_protocol import RelayError
from .mcp_relay_transport import control, relay_socket, runtime_identity
from .task_command import prepare_workspace

CHUNK = 256 * 1024
MAX_BYTES = 1024 * 1024 * 1024
MAX_ENTRIES = 10000


def safe_relative(value: str) -> bool:
    if not isinstance(value, str) or not value or len(value) > 1024:
        return False
    for part in value.split("/"):
        if (not part or part in (".", "..") or len(part) > 200
                or part.rstrip(" .") != part or part.startswith((".stage-", ".backup-"))
                or any(ord(c) < 32 or c in '\\:*?"<>|' for c in part)):
            return False
        stem = part.split(".", 1)[0].upper()
        if stem in {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}:
            return False
        if len(stem) == 4 and stem[:3] in {"COM", "LPT"} and stem[3].isdigit():
            return False
    return True


def checked_source(source: Path) -> Path:
    source = Path(os.path.abspath(source))
    for p in (source, *source.parents):
        if p.is_symlink():
            raise ModelRetry("Transfer paths must not contain symbolic links")
    return source


def open_regular(p: Path):
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(fd)
        raise ModelRetry("Only regular files without hard links can be transferred")
    return os.fdopen(fd, "rb")


def manifest(source: Path) -> list[dict]:
    entries = []
    total = 0

    def visit(p: Path, relative: str):
        nonlocal total
        if len(entries) >= MAX_ENTRIES or (relative != "." and not safe_relative(relative)):
            raise ModelRetry("Transfer path or entry limit exceeded")
        info = p.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise ModelRetry("Transfers do not follow symbolic links")
        entry = {"path": relative, "directory": stat.S_ISDIR(info.st_mode), "size": 0, "sha256": ""}
        entries.append(entry)
        if entry["directory"]:
            for child in sorted(p.iterdir()):
                visit(child, child.name if relative == "." else relative + "/" + child.name)
        else:
            h = hashlib.sha256()
            with open_regular(p) as f:
                while chunk := f.read(CHUNK):
                    total += len(chunk)
                    if total > MAX_BYTES:
                        raise ModelRetry("Transfer exceeds 1 GiB")
                    entry["size"] += len(chunk)
                    h.update(chunk)
            entry["sha256"] = h.hexdigest()
    visit(checked_source(source), ".")
    validate_manifest(entries)
    return entries


def validate_manifest(entries):
    if not isinstance(entries, list) or not 0 < len(entries) <= MAX_ENTRIES:
        raise ModelRetry("Invalid transfer manifest")
    seen, total = {}, 0
    for i, e in enumerate(entries):
        if not isinstance(e, dict) or set(e) != {"path", "directory", "size", "sha256"}:
            raise ModelRetry("Invalid transfer manifest")
        name = e["path"]
        if not isinstance(name, str) or (i == 0 and name != ".") or (name != "." and not safe_relative(name)):
            raise ModelRetry("Invalid transfer path")
        folded = name.casefold()
        parent = str(Path(name).parent).casefold()
        if folded in seen or (i and not seen.get(parent)):
            raise ModelRetry("Ambiguous transfer path")
        if type(e["directory"]) is not bool or type(e["size"]) is not int or not 0 <= e["size"] <= MAX_BYTES - total:
            raise ModelRetry("Invalid transfer size")
        if e["directory"]:
            if e["size"] or e["sha256"]:
                raise ModelRetry("Invalid directory entry")
        elif (not isinstance(e["sha256"], str) or len(e["sha256"]) != 64
              or any(c not in "0123456789abcdef" for c in e["sha256"])):
            raise ModelRetry("Invalid file checksum")
        total += e["size"]
        seen[folded] = e["directory"]


def summary(result):
    entries = result.get("entries", [])
    return {k: v for k, v in result.items() if k != "entries"} | {
        "files": sum(not e["directory"] for e in entries),
        "directories": sum(e["directory"] for e in entries),
        "bytes": sum(e["size"] for e in entries),
    }


async def rpc(settings, action, **args):
    identity = runtime_identity.get()
    if identity is None:
        raise ModelRetry("Run noca mcp relay <sandbox> to ensure the linked sandbox relay is running, then launch a managed task")
    return await control(relay_socket(settings), identity, "transfer", timeout=660, action=action, **args)


async def status(settings, transfer_id):
    return summary(await rpc(settings, "status", transfer_id=transfer_id))


def rename_no_replace(source: Path, destination: Path):
    # Linux native-agent runtime: unlike rename(), RENAME_NOREPLACE also protects
    # directory destinations from a concurrent creation between check and commit.
    libc = ctypes.CDLL(None, use_errno=True)
    function = getattr(libc, "renameat2", None)
    if function is None:
        raise ModelRetry("Atomic no-overwrite rename is unavailable")
    function.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    if function(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


async def transfer(settings, workspace, call_id, direction, source, destination, overwrite=False, transfer_id=None):
    root = prepare_workspace(workspace)
    if direction not in ("upload", "download"):
        raise ModelRetry("Direction must be upload or download")
    args = dict(direction=direction, source=source, destination=destination,
                overwrite=overwrite, transfer_id=transfer_id)
    entries = []
    if direction == "upload":
        local = checked_source(root / source)
        roots = (await rpc(settings, "sources"))["roots"]
        if not local.is_relative_to(root) and not any(local == Path(p) or local.is_relative_to(Path(p)) for p in roots):
            raise ModelRetry("Upload sources must be registered sandbox uploads or this task's artifacts")
        if not safe_relative(destination):
            raise ModelRetry("Remote destination must be relative to the task transfer folder")
        try:
            entries = manifest(local)
        except FileNotFoundError:
            # No transfer has begun, so this is a correctable input error,
            # not an uncertain remote write requiring reconciliation.
            raise ModelRetry("Upload source or one of its entries does not exist") from None
    else:
        if not safe_relative(source) or not safe_relative(destination):
            raise ModelRetry("Download paths must be relative to their task folders")
        local = checked_source(root / destination)
        if local.exists() and not overwrite:
            raise ModelRetry("Destination exists; choose a new name or explicitly request overwrite approval")

    result = await rpc(settings, "begin", call_id=call_id, args=args, entries=entries)
    transfer_id = result["transfer_id"]
    if result["state"] == "completed":
        return summary(result)
    if result["state"] not in ("receiving", "ready"):
        return summary(result) | {"message": "Inspect this transfer before retrying; publication must not be replayed"}
    entries = result["entries"]
    validate_manifest(entries)
    try:
        if direction == "upload":
            for index, entry in enumerate(entries):
                if entry["directory"]:
                    continue
                file = checked_source(local / entry["path"])
                with open_regular(file) as handle:
                    offset = 0
                    while data := handle.read(CHUNK):
                        await rpc(settings, "chunk", transfer_id=transfer_id, index=index, offset=offset,
                                  data=base64.b64encode(data).decode("ascii"))
                        offset += len(data)
            return summary(await rpc(settings, "finish", transfer_id=transfer_id))

        stage = root / (".stage-" + transfer_id)
        # A pre-existing staging tree requires reconciliation, not silent reuse.
        if stage.exists() or stage.is_symlink():
            raise ModelRetry("Download staging already exists; inspect it before retrying")
        for index, entry in enumerate(entries):
            p = stage / entry["path"]
            if entry["directory"]:
                p.mkdir(mode=0o700)
                continue
            with p.open("xb") as handle:
                offset, checksum = 0, hashlib.sha256()
                while offset < entry["size"]:
                    value = await rpc(settings, "read", transfer_id=transfer_id, index=index, offset=offset)
                    data = base64.b64decode(value["data"], validate=True)
                    if not data or len(data) > CHUNK or offset + len(data) > entry["size"] or value["offset"] != offset + len(data):
                        raise ModelRetry("Invalid download chunk")
                    handle.write(data)
                    checksum.update(data)
                    offset += len(data)
                handle.flush()
                os.fsync(handle.fileno())
            if checksum.hexdigest() != entry["sha256"]:
                raise ModelRetry("Downloaded checksum mismatch")
        local.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        checked_source(local.parent)
        if local.exists():
            if not overwrite:
                raise ModelRetry("Destination exists")
            rename_no_replace(local, root / (".backup-" + transfer_id))
        rename_no_replace(stage, local)
        final = await rpc(settings, "finish", transfer_id=transfer_id)
        return summary(final) | {"destination": str(local)}
    except asyncio.CancelledError:
        raise
    except (RelayError, OSError) as error:
        # Return the ID for explicit status/reconciliation; never automatically
        # resend a publication whose result was lost.
        return {"transfer_id": transfer_id, "state": "interrupted",
                "error": getattr(error, "code", "transfer_io_error"),
                "message": "Inspect transfer_status before retrying; do not assume the destination is unchanged"}
