# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lite mode: direct, model-free requests to the target services.

Each command is one process; there is no server. A session groups requests.
Its request log is kept in ``state_dir/lite.sqlite3``, separate from task state,
and screenshots are saved under ``state_dir/lite/<session>/screenshots``.
Requests are limited to the routes the target services publish.
"""

from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import time
from uuid import uuid4

import httpx2

from .audit import redact
from .clients import ServiceClients, ServiceError

MAX_RESPONSE_BYTES = 32 * 1024 * 1024
MAX_LOGGED_BODY = 4000
FINAL = ("succeeded", "failed", "interrupted")
# Exit codes: caller input 2, local storage 4, anything else (target services) 5.
INPUT_ERRORS = {"invalid_path", "unknown_route", "invalid_param", "invalid_json", "invalid_status",
                "invalid_request", "missing_service_url", "session_exists", "session_running",
                "no_running_session", "session_not_found"}
STORAGE_ERRORS = {"storage_busy", "storage_error", "storage_unavailable", "unsupported_schema",
                  "artifact_write_failed"}
_ID_SEGMENT = r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}"


class LiteError(Exception):
    def __init__(self, code: str, *, retryable: bool = False):
        super().__init__(code)
        self.code, self.retryable = code, retryable


@dataclass(frozen=True)
class Route:
    name: str
    service: str
    method: str
    path: str
    mutating: bool
    description: str

    @property
    def pattern(self) -> re.Pattern:
        return re.compile("^" + re.sub(r"\\\{[a-z_]+\\\}", _ID_SEGMENT, re.escape(self.path)) + "$")


# Routes served by the target services (Computer Interaction, browser and terminal).
ROUTES = tuple(Route(*row) for row in (
    ("computer.health_live", "computer", "GET", "/health/live", False, "Service liveness"),
    ("computer.health_ready", "computer", "GET", "/health/ready", False, "Service readiness"),
    ("computer.screenshot", "computer", "GET", "/screenshot/", False, "Capture the desktop; returns data.state.header.state_id for actions"),
    ("computer.screen", "computer", "GET", "/screenshot/screen", False, "Screen geometry"),
    ("computer.screenshot_capabilities", "computer", "GET", "/screenshot/capabilities", False, "Screenshot capabilities"),
    ("computer.artifact", "computer", "GET", "/artifacts/{artifact_id}", False, "Download a retained screenshot artifact"),
    ("computer.actions", "computer", "POST", "/actions", True, "Run up to 20 actions against an observed state_id"),
    ("computer.mouse_click", "computer", "POST", "/mouse/click", True, "Click"),
    ("computer.mouse_move", "computer", "POST", "/mouse/moveTo", True, "Move the pointer"),
    ("computer.mouse_drag", "computer", "POST", "/mouse/drag", True, "Drag"),
    ("computer.mouse_scroll", "computer", "POST", "/mouse/scroll", True, "Scroll"),
    ("computer.keyboard_type", "computer", "POST", "/keyboard/type", True, "Type text"),
    ("computer.keyboard_press", "computer", "POST", "/keyboard/keyPress", True, "Press a key"),
    ("computer.keyboard_hotkey", "computer", "POST", "/keyboard/hotkey", True, "Press a key combination"),
    ("computer.keyboard_key_down_up", "computer", "POST", "/keyboard/keyDownUp", True, "Hold and release a key"),
    ("computer.accessibility_action", "computer", "POST", "/accessibility/action", True, "Run a semantic action on an accessibility ref"),
    ("computer.accessibility_roots", "computer", "GET", "/accessibility/roots", False, "List accessibility roots"),
    ("computer.accessibility_windows", "computer", "GET", "/accessibility/windows", False, "List windows"),
    ("computer.accessibility_capabilities", "computer", "GET", "/accessibility/capabilities", False, "Accessibility capabilities"),
    ("computer.accessibility_snapshot", "computer", "POST", "/accessibility/snapshot", False, "Retain an accessibility snapshot"),
    ("computer.accessibility_search", "computer", "POST", "/accessibility/search", False, "Search a retained snapshot"),
    ("computer.accessibility_expand", "computer", "POST", "/accessibility/expand", False, "Expand a snapshot node"),
    ("computer.accessibility_inspect", "computer", "POST", "/accessibility/inspect", False, "Inspect node fields"),
    ("computer.accessibility_read_text", "computer", "POST", "/accessibility/read-text", False, "Read node text"),
    ("computer.accessibility_diagnostics", "computer", "GET", "/accessibility/diagnostics", False, "Accessibility diagnostics"),
    ("computer.input_config", "computer", "GET", "/debug/inputConfig", False, "Input configuration"),
    ("computer.valid_keys", "computer", "GET", "/debug/validKeys", False, "Valid key names"),
    ("browser.health", "browser", "GET", "/health", False, "Service health"),
    ("browser.session_create", "browser", "POST", "/session/initiate", True, "Start a browser session"),
    ("browser.session_cleanup", "browser", "POST", "/session/cleanup", True, "Close a browser session"),
    ("browser.session_list", "browser", "GET", "/session/list", False, "List browser sessions"),
    ("browser.session_count", "browser", "GET", "/session/count", False, "Count browser sessions"),
    ("browser.navigate", "browser", "POST", "/navigation/go_to_url", True, "Open a URL"),
    ("browser.go_back", "browser", "POST", "/navigation/go_back", True, "Go back"),
    ("browser.refresh", "browser", "POST", "/navigation/refresh", True, "Reload the page"),
    ("browser.scroll_to_text", "browser", "POST", "/navigation/scroll_to_text", True, "Scroll to text"),
    ("browser.tab_create", "browser", "POST", "/navigation/create_new_tab", True, "Open a tab"),
    ("browser.tab_switch", "browser", "POST", "/navigation/switch_tab", True, "Switch tab"),
    ("browser.tab_close", "browser", "POST", "/navigation/close_tab", True, "Close a tab"),
    ("browser.click", "browser", "POST", "/interaction/click_element", True, "Click an element"),
    ("browser.input_text", "browser", "POST", "/interaction/input_text", True, "Type into an element"),
    ("browser.scroll", "browser", "POST", "/interaction/scroll", True, "Scroll the page"),
    ("browser.dropdown_options", "browser", "POST", "/interaction/get_dropdown_options", False, "List dropdown options"),
    ("browser.dropdown_select", "browser", "POST", "/interaction/select_dropdown_option", True, "Select a dropdown option"),
    ("browser.copy_element_text", "browser", "POST", "/interaction/copy_element_text", True, "Copy element text"),
    ("browser.paste_text", "browser", "POST", "/interaction/paste_text", True, "Paste text"),
    ("browser.clipboard_get", "browser", "GET", "/interaction/clipboard/{session_id}", False, "Read the browser clipboard"),
    ("browser.clipboard_clear", "browser", "DELETE", "/interaction/clipboard/{session_id}", True, "Clear the browser clipboard"),
    ("browser.page_content", "browser", "POST", "/state/get_page_content", False, "Page content"),
    ("browser.current_state", "browser", "POST", "/state/get_current_state", False, "Page state and interactive elements"),
    ("browser.download_status", "browser", "POST", "/download/get_status", False, "Download status"),
    ("browser.download_progress", "browser", "POST", "/download/get_progress", False, "Download progress"),
    ("browser.download_list", "browser", "POST", "/download/get_all", False, "List downloads"),
    ("terminal.health", "terminal", "GET", "/health", False, "Service health"),
    ("terminal.server_status", "terminal", "GET", "/status", False, "Server and operator status"),
    ("terminal.command_execute", "terminal", "POST", "/command/execute", True, "Run a command and wait"),
    ("terminal.command_execute_async", "terminal", "POST", "/command/execute-async", True, "Start a command"),
    ("terminal.working_directory_get", "terminal", "GET", "/command/working-directory", False, "Current directory"),
    ("terminal.working_directory_set", "terminal", "POST", "/command/working-directory", True, "Change directory"),
    ("terminal.file_read", "terminal", "POST", "/file/read", False, "Read a file"),
    ("terminal.file_write", "terminal", "POST", "/file/write", True, "Write a file"),
    ("terminal.file_exists", "terminal", "POST", "/file/exists", False, "Check a path exists"),
    ("terminal.file_is_directory", "terminal", "POST", "/file/is-directory", False, "Check a path is a directory"),
    ("terminal.operation_list", "terminal", "GET", "/operation/", False, "List operations"),
    ("terminal.operation_status", "terminal", "GET", "/operation/{operation_id}", False, "Operation status"),
    ("terminal.operation_cancel", "terminal", "DELETE", "/operation/{operation_id}", True, "Cancel an operation"),
    ("terminal.operation_output", "terminal", "POST", "/operation/output", False, "Latest terminal output"),
    ("terminal.operation_state", "terminal", "POST", "/operation/state", False, "Terminal operator state"),
    ("terminal.operation_cleanup", "terminal", "POST", "/operation/cleanup", True, "Reset the terminal operator"),
))


def tool_catalog() -> dict:
    return {"version": 2, "tools": [
        {"name": r.name, "service": r.service, "method": r.method, "path": r.path,
         "mutating": r.mutating, "available": True, "description": r.description}
        for r in ROUTES]}


def match_route(service: str, method: str, path: str) -> Route:
    # Only plain paths: queries go through params, and no traversal or encoding tricks.
    if (not path.startswith("/") or "//" in path or any(c in path for c in "?#%\\")
            or any(part in (".", "..") for part in path.split("/"))):
        raise LiteError("invalid_path")
    for route in ROUTES:
        if route.service == service and route.method == method and route.pattern.match(path):
            return route
    raise LiteError("unknown_route")


def parse_params(values: list[str]) -> list[tuple[str, str]]:
    params = []
    for value in values:
        key, sep, item = value.partition("=")
        if not sep or not key:
            raise LiteError("invalid_param")
        params.append((key, item))
    return params


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _logged(value) -> str | None:
    if value is None:
        return None
    text = json.dumps(redact(value), ensure_ascii=False)
    return text if len(text) <= MAX_LOGGED_BODY else text[:MAX_LOGGED_BODY] + "..."


class LiteStore:
    """Lite sessions and their request log, in a database separate from tasks."""

    def __init__(self, state_dir: Path, *, busy_timeout: float = 2):
        self.root = state_dir.resolve()
        self.path = self.root / "lite.sqlite3"
        self.busy_timeout = busy_timeout

    def artifacts(self, session_id: str) -> Path:
        return self.root / "lite" / session_id

    @contextmanager
    def _connection(self, *, create=False):
        db = None
        try:
            if create:
                self.root.mkdir(parents=True, exist_ok=True)
            elif not self.path.is_file():
                raise LiteError("session_not_found")
            uri = self.path.as_uri() + ("?mode=rwc" if create else "?mode=rw")
            db = sqlite3.connect(uri, uri=True, timeout=self.busy_timeout, isolation_level=None)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            if create:
                db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0 and create:
                for statement in (
                    "CREATE TABLE sessions (id TEXT PRIMARY KEY, status TEXT NOT NULL CHECK (status IN ('running','succeeded','failed','interrupted')), started_at TEXT NOT NULL, ended_at TEXT, replaced_by TEXT)",
                    "CREATE UNIQUE INDEX one_running_session ON sessions(status) WHERE status='running'",
                    "CREATE TABLE requests (seq INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL REFERENCES sessions(id), started_at TEXT NOT NULL, duration_ms INTEGER, service TEXT NOT NULL, method TEXT NOT NULL, path TEXT NOT NULL, params TEXT NOT NULL DEFAULT '[]', body TEXT, status_code INTEGER, error TEXT, artifact TEXT)",
                    "CREATE INDEX session_requests ON requests(session_id, seq)",
                    "PRAGMA user_version=1",
                ):
                    db.execute(statement)
            elif version != 1:
                raise LiteError("unsupported_schema")
            yield db
            db.commit()
        except sqlite3.Error as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 255
            if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise LiteError("storage_busy", retryable=True) from None
            raise LiteError("storage_error") from None
        except OSError:
            raise LiteError("storage_unavailable") from None
        finally:
            if db is not None:
                db.close()  # Rolls back incomplete transactions.

    @staticmethod
    def _summary(db, row) -> dict:
        counts = db.execute(
            "SELECT COUNT(*), SUM(CASE WHEN error IS NOT NULL OR COALESCE(status_code, 0) >= 400 THEN 1 ELSE 0 END) "
            "FROM requests WHERE session_id=?", (row["id"],)).fetchone()
        return {"session_id": row["id"], "status": row["status"], "started_at": row["started_at"],
                "ended_at": row["ended_at"], "replaced_by": row["replaced_by"],
                "request_count": counts[0], "error_count": counts[1] or 0}

    @staticmethod
    def _running(db):
        return db.execute("SELECT * FROM sessions WHERE status='running'").fetchone()

    def start(self, session_id: str | None, *, force: bool) -> dict:
        session_id = session_id or uuid4().hex
        with self._connection(create=True) as db:
            if db.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone():
                raise LiteError("session_exists")
            running = self._running(db)
            replaced = None
            if running is not None:
                if not force:
                    raise LiteError("session_running")
                db.execute("UPDATE sessions SET status='interrupted', ended_at=?, replaced_by=? WHERE id=?",
                           (_now(), session_id, running["id"]))
                replaced = self._summary(db, db.execute(
                    "SELECT * FROM sessions WHERE id=?", (running["id"],)).fetchone())
            db.execute("INSERT INTO sessions(id, status, started_at) VALUES(?, 'running', ?)",
                       (session_id, _now()))
            data = self._summary(db, db.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone())
        data["artifacts_dir"] = str(self.artifacts(session_id))
        if replaced is not None:
            data["replaced_session"] = replaced
        return data

    def running(self) -> str:
        with self._connection() as db:
            row = self._running(db)
            if row is None:
                raise LiteError("no_running_session")
            return row["id"]

    def begin_request(self, session_id, service, method, path, params, body) -> int:
        with self._connection() as db:
            row = db.execute("SELECT status FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None or row["status"] != "running":
                raise LiteError("no_running_session")
            return db.execute(
                "INSERT INTO requests(session_id, started_at, service, method, path, params, body) VALUES(?,?,?,?,?,?,?)",
                # One {key: value} per parameter keeps repeats and order, and lets redaction see keys.
                (session_id, _now(), service, method, path,
                 _logged([{key: value} for key, value in params]) or "[]", _logged(body))).lastrowid

    def finish_request(self, seq, *, duration_ms, status_code=None, error=None, artifact=None) -> None:
        with self._connection() as db:
            db.execute("UPDATE requests SET duration_ms=?, status_code=?, error=?, artifact=? WHERE seq=?",
                       (duration_ms, status_code, error, artifact, seq))

    def status(self, session_id: str | None, *, limit: int) -> dict:
        with self._connection() as db:
            row = (db.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone() if session_id
                   else self._running(db) or db.execute(
                       "SELECT * FROM sessions ORDER BY rowid DESC LIMIT 1").fetchone())
            if row is None:
                raise LiteError("session_not_found")
            data = self._summary(db, row)
            data["requests"] = [dict(r) for r in reversed(db.execute(
                "SELECT seq, started_at, duration_ms, service, method, path, status_code, error, artifact "
                "FROM requests WHERE session_id=? ORDER BY seq DESC LIMIT ?", (row["id"], limit)).fetchall())]
        data["artifacts_dir"] = str(self.artifacts(row["id"]))
        return data

    def terminate(self, status: str) -> dict:
        if status not in FINAL:
            raise LiteError("invalid_status")
        with self._connection() as db:
            row = self._running(db)
            if row is None:
                raise LiteError("no_running_session")
            db.execute("UPDATE sessions SET status=?, ended_at=? WHERE id=?", (status, _now(), row["id"]))
            data = self._summary(db, db.execute("SELECT * FROM sessions WHERE id=?", (row["id"],)).fetchone())
        data["artifacts_dir"] = str(self.artifacts(row["id"]))
        return data


def _response_body(response: httpx2.Response, raw: bytes):
    media_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type == "application/json" or media_type.endswith("+json"):
        try:
            return json.loads(raw)
        except ValueError:
            pass
    if media_type.startswith("text/") or media_type in ("application/json", ""):
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            pass
    return {"media_type": media_type or "application/octet-stream",
            "base64": base64.b64encode(raw).decode("ascii")}


async def request(settings, store: LiteStore, *, service: str, method: str, path: str,
                  params: list[tuple[str, str]], body, timeout: float | None,
                  transport: httpx2.AsyncBaseTransport | None = None) -> dict:
    route = match_route(service, method, path)
    base = {"computer": settings.services.computer_use_url, "browser": settings.services.browser_url,
            "terminal": settings.services.terminal_use_url}[service]
    if not base:
        raise LiteError("missing_service_url")
    session_id = store.running()
    seq = store.begin_request(session_id, service, method, path, params, body)
    started = time.monotonic()
    status_code = error = None
    try:
        async with ServiceClients(settings, transport=transport) as clients:
            options = {"timeout": httpx2.Timeout(timeout)} if timeout else {}
            async with clients.http.stream(method, base + path, params=params or None,
                                           json=body, **options) as response:
                status_code = response.status_code
                raw = bytearray()
                async for chunk in response.aiter_bytes():
                    raw.extend(chunk)
                    if len(raw) > MAX_RESPONSE_BYTES:
                        raise LiteError("response_too_large")
                headers = {k: v for k, v in response.headers.items() if k.lower() != "set-cookie"}
                payload = _response_body(response, bytes(raw))
    except LiteError as exc:
        error = exc.code
        raise
    except httpx2.TimeoutException:
        # A timed-out mutating request may still have run on the target.
        error = "service_timeout"
        raise LiteError(error) from None
    except httpx2.HTTPError:
        error = "service_transport_error"
        raise LiteError(error) from None
    finally:
        store.finish_request(seq, duration_ms=round((time.monotonic() - started) * 1000),
                             status_code=status_code, error=error)
    return {"session_id": session_id, "seq": seq, "service": service, "method": method, "path": path,
            "route": route.name, "mutating": route.mutating, "status_code": status_code,
            "headers": headers, "body": payload}


def _find(value, key):
    if isinstance(value, dict):
        if key in value:
            return value[key]
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            found = _find(item, key)
            if found is not None:
                return found
    return None


async def view(settings, store: LiteStore, *, transport: httpx2.AsyncBaseTransport | None = None) -> dict:
    from pydantic_ai import ModelRetry

    if not settings.services.computer_use_url:
        raise LiteError("missing_service_url")
    session_id = store.running()
    seq = store.begin_request(session_id, "computer", "GET", "/screenshot/", [], None)
    started = time.monotonic()
    error = artifact = None
    try:
        async with ServiceClients(settings, transport=transport) as clients:
            result = await clients.interaction.computer("screenshot")
        encoded = _find(result, "screenshot")
        if not isinstance(encoded, str):
            raise LiteError(_find(result, "observation_error") or "screenshot_unavailable")
        image = base64.b64decode(encoded)
        folder = store.artifacts(session_id) / "screenshots"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{seq}.png"
        path.write_bytes(image)
        artifact = str(path)
    except LiteError as exc:
        error = exc.code
        raise
    except ServiceError as exc:
        error = exc.code
        raise LiteError(error) from None
    except ModelRetry as exc:
        # The interaction client reports a rejected screenshot as a model retry;
        # keep the service's own code for the caller.
        match = re.search(r"rejected the request: ([a-z0-9_]+)", str(exc))
        error = match.group(1) if match else "screenshot_rejected"
        raise LiteError(error) from None
    except OSError:
        error = "artifact_write_failed"
        raise LiteError(error) from None
    finally:
        store.finish_request(seq, duration_ms=round((time.monotonic() - started) * 1000),
                             status_code=200 if error is None else None, error=error, artifact=artifact)
    state = result.get("data", {}).get("state", {})
    header = state.get("header", {}) if isinstance(state, dict) else {}
    width, height = (int.from_bytes(image[16:20], "big"), int.from_bytes(image[20:24], "big"))
    return {"session_id": session_id, "seq": seq, "path": artifact, "width": width, "height": height,
            "state_id": header.get("state_id"), "media_type": "image/png", "screenshot": encoded}
