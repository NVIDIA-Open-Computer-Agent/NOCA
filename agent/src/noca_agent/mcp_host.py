# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host OS adapters for browser launch and local OAuth key protection."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import stat
import subprocess
import sys
import webbrowser

from .config import ConfigurationError


def open_browser(authorization_url):
    """Open the host's browser, honoring an explicit BROWSER override."""
    try:
        if sys.platform == 'darwin' and not os.environ.get('BROWSER'):
            return subprocess.run(['/usr/bin/open', authorization_url], stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  timeout=10, check=False).returncode == 0
        return webbrowser.open(authorization_url)
    except (OSError, subprocess.SubprocessError, webbrowser.Error):
        return False


def windows_host():
    return sys.platform == 'win32'


def restrict_permissions(path: Path, mode: int):
    # Windows chmod changes a read-only flag, not user access permissions.
    # DPAPI protects the encryption key there instead.
    if not windows_host():
        path.chmod(mode)


def owner_only_permissions(info):
    return windows_host() or not info.st_mode & 0o077


def linked_path(path: Path):
    """Reject POSIX links and Windows junctions/reparse points."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return (stat.S_ISLNK(info.st_mode)
            or bool(getattr(info, 'st_file_attributes', 0)
                    & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)))


def private_windows_directory(path: Path):
    """Current-user DACL for the host authorization ledger and its children."""
    import csv
    try:
        result = subprocess.run(['whoami', '/user', '/fo', 'csv', '/nh'],
                                capture_output=True, text=True, check=True, timeout=10)
        sid = next(csv.reader(result.stdout.splitlines()))[1]
        if not sid.startswith('S-1-') or any(char not in 'S-0123456789' for char in sid):
            raise ValueError
        # Reset explicit grants, remove inherited grants, then grant only this
        # user. Children inherit this protected directory's current-user DACL.
        for arguments in (['/reset'], ['/inheritance:r', '/grant:r', f'*{sid}:(OI)(CI)F']):
            subprocess.run(['icacls', str(path), *arguments], capture_output=True,
                           check=True, timeout=10)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError, StopIteration):
        raise ConfigurationError('Windows MCP authorization directory protection failed') from None


class _DataBlob(ctypes.Structure):
    _fields_ = [('cbData', ctypes.c_uint32), ('pbData', ctypes.POINTER(ctypes.c_ubyte))]


def _load_windows_crypto():
    crypt32 = ctypes.WinDLL('crypt32', use_last_error=True)
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    for operation in (crypt32.CryptProtectData, crypt32.CryptUnprotectData):
        operation.argtypes = [ctypes.POINTER(_DataBlob), ctypes.c_void_p, ctypes.c_void_p,
                              ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
                              ctypes.POINTER(_DataBlob)]
        operation.restype = ctypes.c_int32
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    return crypt32, kernel32


def _windows_data_protection(value: bytes, *, decrypt: bool):
    """Use current-user DPAPI, without machine-wide access or UI prompts."""
    try:
        crypt32, kernel32 = _load_windows_crypto()
    except (AttributeError, OSError):
        raise ConfigurationError('Windows MCP credential protection is unavailable') from None
    buffer = ctypes.create_string_buffer(value)
    source = _DataBlob(len(value), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    output = _DataBlob()
    operation = crypt32.CryptUnprotectData if decrypt else crypt32.CryptProtectData
    try:
        # CRYPTPROTECT_UI_FORBIDDEN (1); deliberately omit LOCAL_MACHINE (4).
        if not operation(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(output)):
            raise ConfigurationError('Cannot protect or unlock the Windows MCP credential key')
        return ctypes.string_at(output.pbData, output.cbData)
    finally:
        ctypes.memset(buffer, 0, len(buffer))
        if output.pbData:
            ctypes.memset(output.pbData, 0, output.cbData)
            kernel32.LocalFree(ctypes.cast(output.pbData, ctypes.c_void_p))


def protect_key(value: bytes):
    """Protect cache keys with DPAPI or the configured Linux credential store."""
    if windows_host():
        return _windows_data_protection(value, decrypt=False)
    if sys.platform == 'linux':
        from .credentials import protect_key as protect
        return protect(value)
    return value


def unprotect_key(value: bytes):
    """Recover a cache key through the protection adapter for the current host."""
    if windows_host():
        return _windows_data_protection(value, decrypt=True)
    from .credentials import unprotect_key as unprotect
    return unprotect(value)
