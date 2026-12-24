# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Socket address operations for a runtime with PR_SET_DUMPABLE=0.

OpenShell must read sockaddr and DNS buffers in the calling process. Fork this
helper before creating an identity. Only socket descriptors and address data
cross its inherited channel. TLS and relay signing stay in the
protected runtime. The helper has no interface to request a signature.
"""
from __future__ import annotations

import ctypes
import errno
import json
import os
from pathlib import Path
import resource
import signal
import socket
import threading

from .mcp_relay_protocol import RelayError

PACKET_SIZE = 64 * 1024


def _packet(value):
    data = json.dumps(value, separators=(",", ":")).encode()
    if len(data) > PACKET_SIZE:
        raise OSError(errno.EOVERFLOW, "Runtime I/O message too large")
    return data


def _serve(channel):
    while True:
        data, descriptors, flags, _ = socket.recv_fds(
            channel, PACKET_SIZE, 1, socket.MSG_CMSG_CLOEXEC)
        if not data:
            return
        try:
            if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
                raise OSError(errno.EINVAL, "Invalid runtime I/O message")
            request = json.loads(data)
            operation = request["op"]
            if operation == "resolve" and not descriptors:
                result = socket.getaddrinfo(*request["args"])
            elif operation in {"connect", "connect_ex", "bind"} and len(descriptors) == 1:
                descriptor = descriptors.pop()
                with socket.socket(fileno=descriptor) as stream:
                    stream.settimeout(request["timeout"])
                    address = request["address"]
                    if isinstance(address, list):
                        address = tuple(address)
                    result = getattr(stream, operation)(address)
            else:
                raise OSError(errno.EINVAL, "Invalid runtime I/O operation")
            response = {"result": result}
        except (OSError, ValueError, KeyError, TypeError) as error:
            response = {"errno": getattr(error, "errno", None) or errno.EINVAL,
                        "kind": "dns" if isinstance(error, socket.gaierror) else
                                "timeout" if isinstance(error, TimeoutError) else "socket"}
        finally:
            for descriptor in descriptors:
                os.close(descriptor)
        try:
            channel.sendall(_packet(response))
        except OSError:
            return


class RuntimeIO:
    """Fork a protected runtime before creating its key, from one thread.

    This constructor returns only in the runtime child. The calling process
    becomes its inspectable I/O supervisor and propagates the child's status.
    OpenShell inspects executable ancestry for external connections too, so
    the protected process must be a child, never an ancestor, of the helper.
    Treat the helper as an untrusted transport. TLS and signing stay in the
    runtime. No file descriptors other than sockets are sent to the helper.
    """

    def __init__(self):
        if threading.active_count() != 1:
            raise RelayError("mcp_relay_runtime_unprotected")
        self.channel, remote = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.lock = threading.Lock()
        self.original = (socket.socket.connect, socket.socket.connect_ex,
                         socket.socket.bind, socket.getaddrinfo)
        self.pid = os.getpid()
        runtime = os.fork()
        if runtime:
            self.channel.close()
            # Drop bootstrap/log descriptors. No launch pipe or signing key
            # may be available in this inspectable process.
            keep = remote.fileno()
            maximum = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
            if maximum == resource.RLIM_INFINITY:
                maximum = os.sysconf("SC_OPEN_MAX")
            os.closerange(0, keep)
            os.closerange(keep + 1, maximum)
            # The launcher and task stay non-dumpable. Only this separate
            # process, which has never held a signing key, permits inspection.
            library = ctypes.CDLL(None)
            if library.prctl(4, 1, 0, 0, 0) != 0 or library.prctl(3, 0, 0, 0, 0) != 1:
                os.kill(runtime, signal.SIGKILL)
                os.waitpid(runtime, 0)
                os._exit(5)

            def reap_runtime():
                # Also stop during a blocked DNS call when the task dies.
                _, status = os.waitpid(runtime, 0)
                code = os.waitstatus_to_exitcode(status)
                os._exit(code if code >= 0 else 128 - code)

            watcher = threading.Thread(target=reap_runtime, daemon=True)
            watcher.start()
            try:
                _serve(remote)
            except BaseException:
                pass
            finally:
                remote.close()
                watcher.join()
                os._exit(5)
        remote.close()
        # A failed supervisor must not leave a detached signing runtime alive.
        if (ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0
                or os.getppid() != self.pid):
            self.channel.close()
            raise RelayError("mcp_relay_io_unavailable")
        # A dead or stalled helper must fail closed instead of hanging launch.
        self.channel.settimeout(30)

    def request(self, operation, *, stream=None, **arguments):
        data = _packet({"op": operation, **arguments})
        with self.lock:
            try:
                socket.send_fds(self.channel, [data], [] if stream is None else [stream.fileno()])
                data = self.channel.recv(PACKET_SIZE)
                if not data:
                    raise OSError(errno.EPIPE, "Runtime I/O helper unavailable")
                response = json.loads(data)
            except (OSError, ValueError):
                # Do not reuse a channel after a timeout: a late response must
                # never become the response to the next socket operation.
                self.channel.close()
                raise RelayError("mcp_relay_io_unavailable") from None
        if "errno" in response:
            code = response["errno"]
            if response["kind"] == "dns":
                raise socket.gaierror(code, "Name resolution failed")
            if response["kind"] == "timeout":
                raise TimeoutError("Runtime socket operation timed out")
            raise OSError(code, os.strerror(code))
        return response["result"]

    def install(self):
        def operation(name):
            def call(stream, address):
                # File paths are encoded by the helper with the same locale.
                if isinstance(address, (bytes, Path)):
                    address = os.fsdecode(address)
                return self.request(name, stream=stream, address=address, timeout=stream.gettimeout())
            return call

        def resolve(host, port, family=0, type=0, proto=0, flags=0):
            if isinstance(host, bytes):
                host = host.decode("ascii")
            if isinstance(port, bytes):
                port = port.decode("ascii")
            values = self.request("resolve", args=[host, port, family, type, proto, flags])
            return [(family, kind, proto, name, tuple(address))
                    for family, kind, proto, name, address in values]

        socket.socket.connect = operation("connect")
        socket.socket.connect_ex = operation("connect_ex")
        socket.socket.bind = operation("bind")
        socket.getaddrinfo = resolve

    def close(self):
        socket.socket.connect, socket.socket.connect_ex, socket.socket.bind, socket.getaddrinfo = self.original
        self.channel.close()
        # The supervisor reaps this runtime and exits with it. It cannot be
        # waited on here: it is our parent, and must outlive final log writes.
