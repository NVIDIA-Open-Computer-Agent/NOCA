# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own and reap one command tree without process-group signals.

Only direct, unreaped children are signalled: their PIDs cannot be reused before
this single-threaded supervisor waits for them. Subreaper adoption brings orphaned
children here, including children that create their own sessions.
"""
import ctypes
import os
from pathlib import Path
import select
import signal
import sys
import time


def children():
    return [int(pid) for pid in Path(f'/proc/self/task/{os.getpid()}/children').read_text().split()]


def reap():
    statuses = {}
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if not pid:
            break
        statuses[pid] = os.waitstatus_to_exitcode(status)
    return statuses


def supervise(control, argv):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), 'PR_SET_CHILD_SUBREAPER failed')
    # Confirm /proc support before executing model input.
    children()
    pid = os.fork()
    if pid == 0:
        os.close(control)
        try:
            os.execv(argv[0], argv)
        except BaseException:
            os._exit(126)
    result = None
    try:
        while result is None:
            result = reap().get(pid)
            if result is not None or select.select([control], [], [], 0.02)[0]:
                break
    finally:
        deadline = time.monotonic() + 3
        while True:
            # Kill parents first; any surviving children are then adopted.
            for child in children():
                try:
                    os.kill(child, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            statuses = reap()
            if result is None:
                result = statuses.get(pid)
            if not children():
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('command descendants did not exit after SIGKILL')
            time.sleep(0.01)
    return 128 - result if result is not None and result < 0 else result or 0


def main():
    try:
        return supervise(int(sys.argv[1]), sys.argv[2:])
    except Exception as error:
        print(f'task_command_supervision_failed: {error}', file=sys.stderr)
        return 125


if __name__ == '__main__':
    sys.exit(main())
