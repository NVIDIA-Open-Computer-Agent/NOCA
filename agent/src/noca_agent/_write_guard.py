# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Child-process entrypoint: restrict writes before executing any model input.

Linux Landlock restricts file contents and directory mutations. Metadata follows
normal OS permissions. No containers or namespaces created.
This module deliberately depends only on the standard library.
"""
import ctypes
import errno
import json
import os
from pathlib import Path
import platform
import sys


def restrict_writes(root: str) -> None:
    if sys.platform != 'linux' or platform.machine() not in ('x86_64', 'aarch64'):
        raise RuntimeError('Linux AMD64/ARM64 with Landlock ABI 3+ is required')
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    def checked(value, stage):
        if value < 0:
            raise OSError(ctypes.get_errno(), stage)
        return value

    # Syscall numbers are shared by Linux AMD64 and ARM64.
    abi = checked(libc.syscall(444, 0, 0, 1), 'Landlock ABI probe')
    if abi < 3:
        raise RuntimeError('Landlock ABI 3+ is required to restrict truncation')
    # Handle every ABI-3 filesystem mutation; reads and execution remain allowed.
    writes = sum(1 << bit for bit in (1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14))
    ruleset = ctypes.c_uint64(writes)
    fd = checked(libc.syscall(444, ctypes.byref(ruleset), ctypes.sizeof(ruleset), 0), 'Landlock ruleset creation')

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [('allowed_access', ctypes.c_uint64), ('parent_fd', ctypes.c_int32)]

    try:
        # /dev/null is needed by shell redirects and subprocess.DEVNULL;
        # POSIX semaphores and shared memory use /dev/shm (not TMPDIR).
        for path, access, flags in (
            (root, writes, os.O_DIRECTORY),
            ('/dev/null', (1 << 1) | (1 << 14), 0),
            ('/dev/shm', writes, os.O_DIRECTORY),
        ):
            target = os.open(path, os.O_PATH | os.O_NOFOLLOW | flags)
            try:
                rule = PathRule(access, target)
                checked(libc.syscall(445, fd, 1, ctypes.byref(rule), 0), f'Landlock rule for {path}')
            finally:
                os.close(target)
        checked(libc.prctl(38, 1, 0, 0, 0), 'PR_SET_NO_NEW_PRIVS')  # PR_SET_NO_NEW_PRIVS
        checked(libc.syscall(446, fd, 0), 'Landlock restrict_self')
    finally:
        os.close(fd)

    # The trusted OpenShell launcher owns syscall filtering in this mode and
    # prohibits installing another filter. Keep the task Landlock rules above.
    if os.environ.get('OPENSHELL') == 'true':
        return

    # Metadata follows OS permissions, including outside the task. Landlock cannot
    # mediate it by path, and blanket denial breaks ordinary artifact tools.
    # Prevent acquiring writable FDs from other processes or bypassing mediation.
    seccomp = ctypes.CDLL('libseccomp.so.2', use_errno=True)
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    class ArgCompare(ctypes.Structure):
        _fields_ = [('arg', ctypes.c_uint), ('op', ctypes.c_int),
                    ('datum_a', ctypes.c_uint64), ('datum_b', ctypes.c_uint64)]

    seccomp.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                             ctypes.c_int, ctypes.c_uint,
                                             ctypes.POINTER(ArgCompare)]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    context = seccomp.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not context:
        raise RuntimeError('seccomp initialization failed')
    try:
        for name in (
            'io_uring_setup', 'ptrace', 'process_vm_writev', 'pidfd_getfd',
            'recvmsg', 'recvmmsg', 'recvmmsg_time64', 'open_by_handle_at',
            'setsid', 'setpgid',
        ):
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number == -1:  # Absent from this libseccomp version.
                continue
            if seccomp.seccomp_rule_add(context, 0x50000 | errno.EPERM, number, 0) != 0:
                raise RuntimeError('seccomp rule failed')
        # glibc fopen uses FIOCLEX, including when Python opens a script. These
        # commands change descriptor flags only, not the underlying file/device.
        # Deny requests below FIONCLEX or above FIOCLEX (adjacent constants on
        # both supported architectures). SCMP_CMP_LT = 2, SCMP_CMP_GT = 6.
        for comparison in (ArgCompare(1, 2, 0x5450, 0), ArgCompare(1, 6, 0x5451, 0)):
            if seccomp.seccomp_rule_add_array(context, 0x50000 | errno.EPERM,
                    seccomp.seccomp_syscall_resolve_name(b'ioctl'), 1,
                    ctypes.byref(comparison)) != 0:
                raise RuntimeError('seccomp ioctl rule failed')
        if seccomp.seccomp_load(context) != 0:
            raise OSError(ctypes.get_errno(), 'seccomp load failed; OpenShell launches require OPENSHELL=true')
    finally:
        seccomp.seccomp_release(context)


def main():
    root, action, argument = sys.argv[1:]
    try:
        restrict_writes(root)
    except Exception as error:
        print(f'task_write_guard_unavailable: {error}', file=sys.stderr)
        return 125
    if action == 'command':
        os.execv('/bin/bash', ['bash', '--noprofile', '--norc', '-c', argument])
    data = json.load(sys.stdin)
    target = Path(argument)
    if action == 'write':
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(data['content'], encoding='utf-8')
    elif action == 'mkdir':
        target.mkdir(parents=True, exist_ok=True)
    else:
        raise ValueError('unknown write operation')
    print(json.dumps({'path': str(target)}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
