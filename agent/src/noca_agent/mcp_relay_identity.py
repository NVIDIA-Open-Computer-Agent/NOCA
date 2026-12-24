# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Memory-only runtime identity, protected from same-UID workload processes."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys
from uuid import uuid4

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .mcp_relay_protocol import RelayError, public_key, request


def immutable_path(path):
    path = Path(path).resolve(strict=True)
    for entry in (path, *path.parents):
        info = entry.stat()
        if info.st_uid != 0 or info.st_mode & 0o022:
            raise RelayError("mcp_relay_runtime_unprotected")


def protect_process():
    if sys.platform != "linux":
        raise RelayError("mcp_relay_runtime_unprotected")
    import resource
    library = ctypes.CDLL(None, use_errno=True)
    library.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong,
                             ctypes.c_ulong, ctypes.c_ulong]
    library.prctl.restype = ctypes.c_int
    # Drop core dumps and same-UID ptrace / procfs memory and descriptor access.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if library.prctl(4, 0, 0, 0, 0) != 0 or library.prctl(3, 0, 0, 0, 0) != 0:
        raise RelayError("mcp_relay_runtime_unprotected")
    status = Path("/proc/self/status").read_text()
    for line in status.splitlines():
        if line.startswith(("CapEff:", "CapPrm:")) and int(line.split()[1], 16):
            raise RelayError("mcp_relay_runtime_unprotected")


def verify_runtime():
    """Check immutable code and launch paths without changing process state.

    Call protect_process separately, only in the process that holds the key.
    The forwarding listener must remain inspectable by OpenShell's broker.
    """
    if sys.platform != "linux" or not sys.flags.isolated:
        raise RelayError("mcp_relay_runtime_unprotected")
    immutable_path(sys.executable)
    immutable_path(Path(__file__).parent)
    for directory in sys.path:
        if Path(directory).exists():
            immutable_path(directory)
    # The SSH backend executes a login shell before the requested command.
    # Its home and startup files must not permit same-UID code injection.
    home = Path.home()
    immutable_path(home)
    for name in (".profile", ".bash_profile", ".bash_login", ".bashrc"):
        if (home / name).exists():
            immutable_path(home / name)
    immutable_path("/app/runtime.env")


class RuntimeIdentity:
    def __init__(self, scope, broker_key, *, peer_pid=None):
        self.scope, self.broker_key = scope, broker_key
        self.peer_pid = peer_pid
        self.generation = uuid4().hex
        self._key = Ed25519PrivateKey.generate()

    def manifest(self):
        manifest = {"scope": self.scope, "generation": self.generation,
                    "public_key": public_key(self._key),
                    "pid": self.peer_pid or os.getpid(), "uid": os.getuid()}
        if self.peer_pid is not None:
            manifest["runtime_pid"] = os.getpid()
        return manifest

    def sign(self, channel, payload):
        return request(self._key, self.scope, self.generation, channel, payload)
