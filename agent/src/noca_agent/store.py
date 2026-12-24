# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local SQLite task state. No model/tool calls or waits inside transactions."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from pydantic import TypeAdapter
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai import RunUsage

from .executor import ExecutionResult, HumanRequest, Observation, StepOutput

_usage_adapter = TypeAdapter(RunUsage)

TERMINAL = {"succeeded", "failed", "stopped"}
ACTIVE = {"planning", "running", "pausing"}
STATES = ACTIVE | TERMINAL | {"paused", "awaiting_input", "interrupted"}
# Same-state progress commits are allowed only for nonterminal tasks. Settlement
# may be committed atomically with pause/input when no active work remains.
TRANSITIONS = {
    "planning": {"running", "pausing", "paused", "awaiting_input", "failed", "stopped", "interrupted"},
    "running": {"planning", "pausing", "paused", "awaiting_input", "succeeded", "failed", "stopped", "interrupted"},
    "pausing": {"paused", "awaiting_input", "stopped", "interrupted"},
    "paused": {"planning", "running", "pausing", "awaiting_input", "failed", "stopped", "interrupted"},
    "awaiting_input": {"planning", "running", "pausing", "paused", "failed", "stopped", "interrupted"},
    "interrupted": {"planning", "running", "awaiting_input", "failed", "stopped"},
}


class StoreError(Exception):
    def __init__(self, code: str, *, retryable: bool = False):
        super().__init__(code)
        self.code, self.retryable = code, retryable


def encode_result(result: ExecutionResult, *, history_dir: Path | None = None) -> str:
    data = asdict(result)
    data["usage"] = _usage_adapter.dump_python(result.usage, mode="json")
    data["history"] = json.loads(ModelMessagesTypeAdapter.dump_json(result.history))
    data["output"] = result.output.model_dump(mode="json") if result.output else None
    if history_dir is not None:

        def save_history(value: str) -> dict:
            try:
                history_dir.mkdir(parents=True, exist_ok=True)
                path = history_dir / (uuid4().hex + ".json")
                path.write_text(value, encoding="utf-8")
            except OSError:
                raise StoreError("artifact_write_failed") from None
            return {"path": str(path)}

        data["history"] = save_history(json.dumps(data["history"]))
        for observation in data["observations"]:
            value = observation["result"]
            if (
                observation["tool"] == "inspect_image"
                and isinstance(value, dict)
                and isinstance(value.get("history"), str)
            ):
                value["history"] = save_history(value["history"])
    return json.dumps(data)


def decode_result(value: str, *, load_history: bool = True) -> ExecutionResult:
    data = json.loads(value)

    def read_history(reference):
        try:
            return Path(reference["path"]).read_text(encoding="utf-8")
        except OSError:
            raise StoreError("missing_history_artifact") from None

    if isinstance(data["history"], dict):
        data["history"] = json.loads(read_history(data["history"])) if load_history else []
    for observation in data["observations"]:
        result = observation["result"]
        if (
            load_history
            and observation["tool"] == "inspect_image"
            and isinstance(result, dict)
            and isinstance(result.get("history"), dict)
        ):
            result["history"] = read_history(result["history"])
    data["history"] = ModelMessagesTypeAdapter.validate_json(json.dumps(data["history"]))
    data["observations"] = [Observation(**item) for item in data["observations"]]
    data["usage"] = _usage_adapter.validate_python(data["usage"])
    if data["output"] is not None:
        data["output"] = StepOutput.model_validate(data["output"])
    if data["human_request"] is not None:
        data["human_request"] = HumanRequest(**data["human_request"])
    return ExecutionResult(**data)


class Store:
    def __init__(self, state_dir: Path, *, create: bool = False, busy_timeout: float = 2):
        if not 0 < busy_timeout <= 60:
            raise ValueError("busy_timeout must be between zero and 60 seconds")
        self.root = state_dir.resolve()
        self.path = self.root / "tasks.sqlite3"
        self.busy_timeout = busy_timeout
        self._owner: tuple[str, str, int] | None = None
        if create:
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                with self._connection(write=True, initialize=True) as db:
                    version = db.execute("PRAGMA user_version").fetchone()[0]
                    if version not in (0, 1):
                        raise StoreError("unsupported_schema")
                    if version == 0:
                        for statement in (
                            "CREATE TABLE tasks (id TEXT PRIMARY KEY, query TEXT NOT NULL, mode TEXT NOT NULL, status TEXT NOT NULL, plan TEXT NOT NULL DEFAULT '[]', used_requests INTEGER NOT NULL DEFAULT 0, revision INTEGER NOT NULL DEFAULT 0, final TEXT, owner TEXT)",
                            "CREATE TABLE steps (task_id TEXT NOT NULL REFERENCES tasks(id), id TEXT NOT NULL, revision INTEGER NOT NULL, result TEXT NOT NULL, PRIMARY KEY(task_id,id,revision))",
                            "CREATE TABLE requests (task_id TEXT NOT NULL REFERENCES tasks(id), id TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', response TEXT, PRIMARY KEY(task_id,id))",
                            "CREATE TABLE events (seq INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL REFERENCES tasks(id), kind TEXT NOT NULL, payload TEXT NOT NULL)",
                            "CREATE INDEX task_events ON events(task_id,seq)",
                            "PRAGMA user_version=1",
                        ):
                            db.execute(statement)
            except OSError:
                raise StoreError("storage_unavailable") from None

    @contextmanager
    def _connection(self, *, write=False, initialize=False):
        db = None
        try:
            if not initialize and not self.path.is_file():
                raise StoreError("task_not_found")
            uri = self.path.as_uri() + (
                "?mode=rwc" if initialize else "?mode=rw" if write else "?mode=ro"
            )
            db = sqlite3.connect(uri, uri=True, timeout=self.busy_timeout, isolation_level=None)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            if initialize:
                db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if not initialize and db.execute("PRAGMA user_version").fetchone()[0] != 1:
                raise StoreError("unsupported_schema")
            yield db
            db.commit()
        except sqlite3.Error as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 255
            if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise StoreError("storage_busy", retryable=True) from None
            raise StoreError("storage_error") from None
        except OSError:
            raise StoreError("storage_unavailable") from None
        except (ValueError, TypeError, KeyError):
            if write:
                raise
            raise StoreError("invalid_stored_data") from None
        finally:
            if db is not None:
                db.close()  # Rolls back incomplete transactions.

    @staticmethod
    def _task(db, task_id):
        row = db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        if row is None:
            raise StoreError("task_not_found")
        return row

    def list_tasks(self):
        try:
            try:
                self.root.stat()
            except FileNotFoundError:
                return []
            if not self.root.is_dir():
                raise StoreError("storage_unavailable")
            try:
                self.path.stat()
            except FileNotFoundError:
                # Launcher task directories/logs can precede store initialization.
                store_files = {"runner.lock", "tasks.sqlite3-wal", "tasks.sqlite3-shm", "tasks.sqlite3-journal"}
                if any(entry.name in store_files and entry.is_file() for entry in self.root.iterdir()):
                    raise StoreError("storage_unavailable")
                return []
            if not self.path.is_file():
                raise StoreError("storage_unavailable")
        except OSError:
            raise StoreError("storage_unavailable") from None
        with self._connection() as db:
            return [dict(row) for row in db.execute(
                "SELECT id AS task_id, query, mode, status, revision FROM tasks ORDER BY rowid DESC"
            )]

    @staticmethod
    def _event(db, task_id, kind, payload):
        db.execute(
            "INSERT INTO events(task_id,kind,payload) VALUES(?,?,?)",
            (task_id, kind, json.dumps(payload)),
        )

    def create_task(self, task_id: str, query: str, mode: str):
        if not task_id.strip() or not query.strip() or mode not in ("sequential", "parallel"):
            raise ValueError("Task ID, query and a supported mode are required")
        with self._connection(write=True) as db:
            if db.execute("SELECT 1 FROM tasks WHERE id=?", (task_id,)).fetchone():
                raise StoreError("task_exists")
            db.execute(
                "INSERT INTO tasks(id,query,mode,status) VALUES(?,?,?,'planning')",
                (task_id, query, mode),
            )
            self._event(db, task_id, "created", {"mode": mode})

    @contextmanager
    def runner(self, task_id: str, *, new_task: tuple[str, str] | None = None,
               resume_revision: int | None = None, control: bool = False, recover: bool = False):
        """Hold one OS lock per state directory; no lease expiry can steal a live runner.

        Acquiring the lock proves former local owners are gone. Their active task
        states become interrupted; external effects still require reconciliation.
        Use a fresh Store in each process. Lock files must never be deleted.
        """
        if self._owner is not None:
            raise StoreError("runner_active", retryable=True)
        try:
            import fcntl
        except ImportError:
            raise StoreError("runner_platform_unsupported") from None
        handle = None
        token = uuid4().hex
        claimed = False
        try:
            try:
                handle = (self.root / "runner.lock").open("a+b")
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise StoreError("runner_active", retryable=True) from None
            except OSError:
                raise StoreError("storage_unavailable") from None
            with self._connection(write=True) as db:
                if new_task is not None:
                    query, mode = new_task
                    if not task_id.strip() or not query.strip() or mode not in ("sequential", "parallel"):
                        raise ValueError("Task ID, query and a supported mode are required")
                    if db.execute("SELECT 1 FROM tasks WHERE id=?", (task_id,)).fetchone():
                        raise StoreError("task_exists")
                    db.execute(
                        "INSERT INTO tasks(id,query,mode,status) VALUES(?,?,?,'planning')",
                        (task_id, query, mode),
                    )
                    self._event(db, task_id, "created", {"mode": mode})
                task = self._task(db, task_id)
                if resume_revision is not None:
                    if task["revision"] != resume_revision:
                        raise StoreError("stale_revision", retryable=True)
                    if task["status"] == "interrupted" and not recover:
                        raise StoreError("recovery_required")
                    if not recover and task["status"] not in ("paused", "awaiting_input"):
                        raise StoreError("invalid_resume_state")
                if task["status"] in TERMINAL:
                    raise StoreError("terminal_task")
                if (
                    db.execute(
                        "SELECT 1 FROM requests WHERE task_id=? AND kind='input' AND status='pending'",
                        (task_id,),
                    ).fetchone()
                    and not control and not recover and not db.execute(
                        "SELECT 1 FROM requests WHERE task_id=? AND kind IN ('stop','replan') AND status='pending'",
                        (task_id,),
                    ).fetchone()
                ):
                    raise StoreError("unanswered_input")
                for old in db.execute(
                    "SELECT id,status FROM tasks WHERE owner IS NOT NULL"
                ).fetchall():
                    if old["status"] in ACTIVE:
                        db.execute(
                            "UPDATE tasks SET status='interrupted',revision=revision+1 WHERE id=?",
                            (old["id"],),
                        )
                        self._event(
                            db,
                            old["id"],
                            "interrupted",
                            {"reason": "runner_lost", "unfinished_outcomes": "unknown"},
                        )
                db.execute("UPDATE tasks SET owner=NULL WHERE owner IS NOT NULL")
                db.execute("UPDATE tasks SET owner=? WHERE id=?", (token, task_id))
                self._event(db, task_id, "runner_acquired", {"pid": os.getpid()})
            self._owner = (task_id, token, os.getpid())
            claimed = True
            yield token
        finally:
            try:
                if claimed and self._owner == (task_id, token, os.getpid()):
                    with self._connection(write=True) as db:
                        task = self._task(db, task_id)
                        if task["owner"] == token:
                            if task["status"] in ACTIVE:
                                db.execute(
                                    "UPDATE tasks SET status='interrupted',revision=revision+1 WHERE id=?",
                                    (task_id,),
                                )
                                self._event(
                                    db,
                                    task_id,
                                    "interrupted",
                                    {"reason": "runner_released", "unfinished_outcomes": "unknown"},
                                )
                            db.execute("UPDATE tasks SET owner=NULL WHERE id=?", (task_id,))
            finally:
                if self._owner == (task_id, token, os.getpid()):
                    self._owner = None
                if handle is not None:
                    handle.close()

    def _owned(self, db, task_id, token):
        task = self._task(db, task_id)
        if self._owner != (task_id, token, os.getpid()) or task["owner"] != token:
            raise StoreError("runner_not_owned")
        if task["status"] in TERMINAL:
            raise StoreError("terminal_task")
        return task

    def record_cleanup(self, task_id: str, token: str, *, error: str | None):
        """Record terminal-task cleanup before releasing execution ownership."""
        with self._connection(write=True) as db:
            task = self._task(db, task_id)
            if self._owner != (task_id, token, os.getpid()) or task["owner"] != token:
                raise StoreError("runner_not_owned")
            self._event(db, task_id, "cleanup", {"error": error})

    def save_progress(
        self,
        task_id: str,
        token: str,
        *,
        expected_revision: int,
        status: str,
        reason: str,
        results: list[ExecutionResult] = (),
        plan: list[dict] | dict | None = None,
        final: dict | None = None,
        applied_requests: list[str] = (),
        consumed_responses: list[str] = (),
        model_requests: int = 0,
        require_no_controls: bool = False,
        started_steps: list[str] = (),
        checkpoint: dict | None = None,
        input_requests: list[dict] = (),
        superseded_requests: list[str] = (),
        account_requests: bool = True,
    ):
        """Atomically save a batch, budget delta, progress and event.

        Store validates lifecycle transitions; orchestrator validates plans and objective completion.
        It supplies only newly attempted model-request usage per execution result.
        Revision checking prevents accidental duplicate accounting/stale updates.
        """
        if status not in STATES or not reason.strip():
            raise ValueError("A supported status and reason are required")
        if type(model_requests) is not int or model_requests < 0:
            raise ValueError("Nonnegative model request usage is required")
        if status == "succeeded" and final is None:
            raise StoreError("missing_final_result")
        if len({r.step_id for r in results}) != len(results) or any(
            r.model_requests < 0 for r in results
        ):
            raise ValueError("Unique step results and nonnegative usage are required")
        charged = model_requests + sum(r.model_requests for r in results) if account_requests else 0
        encoded = [
            (r.step_id, encode_result(r, history_dir=self.root / "history")) for r in results
        ]
        with self._connection(write=True) as db:
            task = self._owned(db, task_id, token)
            if task["revision"] != expected_revision:
                raise StoreError("stale_revision", retryable=True)
            if status != task["status"] and status not in TRANSITIONS[task["status"]]:
                raise StoreError("invalid_transition")
            for result in results:
                # A save may not introduce a reference to a missing artifact. One lost
                # after its result was committed must not block settling, recovering
                # or stopping that result; read_task still reports it and resume refuses.
                if missing := self._missing(result):
                    previous = db.execute(
                        "SELECT result FROM steps WHERE task_id=? AND id=? ORDER BY revision DESC LIMIT 1",
                        (task_id, result.step_id)).fetchone()
                    known = self._artifacts(decode_result(previous[0], load_history=False)) if previous else []
                    if not set(missing) <= set(known):
                        raise StoreError("missing_artifact")
            for request_id in superseded_requests:
                row = db.execute("SELECT * FROM requests WHERE task_id=? AND id=?",
                                 (task_id, request_id)).fetchone()
                if row is None or not (row["kind"] == "input" and row["status"] in ("pending", "answered", "consumed")
                                       or row["kind"] == "pause" and row["status"] == "pending"):
                    raise StoreError("stale_request")
                db.execute("UPDATE requests SET status='superseded' WHERE task_id=? AND id=?",
                           (task_id, request_id))
                self._event(db, task_id, "request_superseded", {"request_id": request_id})
            for request_id, required, target in (
                *((i, "pending", "applied") for i in applied_requests),
                *((i, "answered", "consumed") for i in consumed_responses),
            ):
                row = db.execute(
                    "SELECT * FROM requests WHERE task_id=? AND id=?", (task_id, request_id)
                ).fetchone()
                if (
                    row is None
                    or row["status"] != required
                    or (row["kind"] == "input") != (target == "consumed")
                ):
                    raise StoreError("stale_request")
                required_state = {"pause": "paused", "stop": "stopped"}.get(row["kind"])
                if target == "applied" and required_state is not None and status != required_state:
                    raise StoreError("control_state_mismatch")
                if (
                    row["kind"] == "pause"
                    and db.execute(
                        "SELECT 1 FROM requests WHERE task_id=? AND kind='stop' AND status='pending'",
                        (task_id,),
                    ).fetchone()
                ):
                    raise StoreError("stop_pending")
                db.execute(
                    "UPDATE requests SET status=? WHERE task_id=? AND id=?",
                    (target, task_id, request_id),
                )
                self._event(db, task_id, "request_" + target, {"request_id": request_id})
            if (require_no_controls or status == "failed") and db.execute(
                "SELECT 1 FROM requests WHERE task_id=? AND kind IN ('pause','stop','replan') AND status='pending'",
                (task_id,),
            ).fetchone():
                raise StoreError("control_pending")
            if (
                status in ("planning", "running")
                # Already-running siblings may settle after one requests input.
                # This does not permit resuming or activating another plan.
                and not (status == task["status"] == "running" and results and plan is None)
                and db.execute(
                    "SELECT 1 FROM requests WHERE task_id=? AND kind='input' AND status='pending'",
                    (task_id,),
                ).fetchone()
            ):
                raise StoreError("unanswered_input")
            for result in results:
                if result.human_request is not None:
                    request = result.human_request
                    if not request.request_id.strip() or not request.question.strip():
                        raise ValueError("Request ID and question required")
                    self._request(db, task_id, request.request_id, "input", asdict(request),
                                  advance_revision=False)
            for request in input_requests:
                if not request.get("request_id", "").strip() or not request.get("question", "").strip():
                    raise ValueError("Request ID and question required")
                self._request(db, task_id, request["request_id"], "input", request, advance_revision=False)
            if status == "stopped":
                for request in db.execute(
                    "SELECT id FROM requests WHERE task_id=? AND kind IN ('pause','replan','input') AND status IN ('pending','answered')",
                    (task_id,),
                ).fetchall():
                    db.execute(
                        "UPDATE requests SET status='superseded' WHERE task_id=? AND id=?",
                        (task_id, request["id"]),
                    )
                    self._event(db, task_id, "request_superseded", {"request_id": request["id"]})
            if (
                status == "succeeded"
                and db.execute(
                    "SELECT 1 FROM requests WHERE task_id=? AND status IN ('pending','answered')",
                    (task_id,),
                ).fetchone()
            ):
                raise StoreError("pending_requests")
            for step_id, value in encoded:
                db.execute(
                    "INSERT INTO steps(task_id,id,revision,result) VALUES(?,?,?,?)",
                    (task_id, step_id, expected_revision + 1, value),
                )
            db.execute(
                "UPDATE tasks SET status=?, plan=?, final=?, used_requests=used_requests+?, revision=revision+1 WHERE id=?",
                (
                    status,
                    json.dumps(plan) if plan is not None else task["plan"],
                    json.dumps(final) if final is not None else task["final"],
                    charged,
                    task_id,
                ),
            )
            self._event(
                db,
                task_id,
                "progress",
                {
                    "status": status,
                    "reason": reason,
                    "steps": [r.step_id for r in results],
                    **({"started_steps": list(started_steps)} if started_steps else {}),
                    "revision": expected_revision + 1,
                    "model_requests": charged,
                    **({"plan": plan} if plan is not None else {}),
                    **({"checkpoint": checkpoint} if checkpoint is not None else {}),
                },
            )
        return expected_revision + 1

    def record_audit(self, task_id: str, token: str, payload: dict):
        with self._connection(write=True) as db:
            self._owned(db, task_id, token)
            self._event(db, task_id, "audit", payload)

    def reserve_model_request(self, task_id: str, token: str, limit: int | None, *,
                              step_id: str | None = None, substep_limit: int | None = None,
                              previous_substeps: int = 0):
        """Charge before sending: a killed process cannot lose request accounting."""
        with self._connection(write=True) as db:
            task = self._owned(db, task_id, token)
            if limit is not None and task["used_requests"] >= limit:
                raise StoreError("model_request_budget_exhausted")
            substep = None
            if step_id is not None:
                if not step_id or substep_limit is None or substep_limit < 1 or previous_substeps < 0:
                    raise ValueError("Step ID and positive substep limit required")
                previous = db.execute(
                    "SELECT MAX(json_extract(payload, '$.substep')) FROM events "
                    "WHERE task_id=? AND kind='model_request_started' "
                    "AND json_extract(payload, '$.step_id')=?", (task_id, step_id)).fetchone()[0]
                substep = max(previous or 0, previous_substeps) + 1
                if substep > substep_limit:
                    raise StoreError("substep_budget_exhausted")
            db.execute("UPDATE tasks SET used_requests=used_requests+1, revision=revision+1 WHERE id=?", (task_id,))
            self._event(db, task_id, "model_request_started", {
                "model_requests": 1, "step_id": step_id, "substep": substep})
            return substep

    def queue_control(self, task_id: str, request_id: str, kind: str, payload: dict | None = None):
        if kind not in ("pause", "stop", "replan") or not request_id.strip():
            raise ValueError("Valid control kind and request ID required")
        payload = payload or {}
        with self._connection(write=True) as db:
            task = self._task(db, task_id)
            if task["status"] in TERMINAL:
                if kind == "stop" and task["status"] == "stopped":
                    return {"status": "applied", "task_status": "stopped"}
                raise StoreError("terminal_task")
            if kind == "pause" and task["status"] == "paused":
                return {"status": "applied", "task_status": "paused"}
            if kind == "pause" and task["status"] == "interrupted":
                # Nothing is running, and a pause cannot apply before recovery.
                raise StoreError("recovery_required")
            if kind == "replan" and task["status"] in ("planning", "pausing"):
                raise StoreError("invalid_control_state")
            return self._request(db, task_id, request_id, kind, payload)

    def request_input(self, task_id: str, token: str, request_id: str, payload: dict):
        if not request_id.strip() or not str(payload.get("question", "")).strip():
            raise ValueError("Request ID and question required")
        with self._connection(write=True) as db:
            self._owned(db, task_id, token)
            return self._request(db, task_id, request_id, "input", payload)

    def _request(self, db, task_id, request_id, kind, payload, *, advance_revision=True):
        old = db.execute(
            "SELECT * FROM requests WHERE task_id=? AND id=?", (task_id, request_id)
        ).fetchone()
        if old:
            if old["kind"] != kind or json.loads(old["payload"]) != payload:
                raise StoreError("request_conflict")
            return {**self._request_data(old), "revision": self._task(db, task_id)["revision"]}
        if kind in ("pause", "stop", "replan") and db.execute(
            "SELECT 1 FROM requests WHERE task_id=? AND kind=? AND status='pending'",
            (task_id, kind),
        ).fetchone():
            raise StoreError("control_pending")
        db.execute(
            "INSERT INTO requests(task_id,id,kind,payload) VALUES(?,?,?,?)",
            (task_id, request_id, kind, json.dumps(payload)),
        )
        if advance_revision:
            db.execute("UPDATE tasks SET revision=revision+1 WHERE id=?", (task_id,))
        self._event(db, task_id, "request_queued", {"request_id": request_id, "kind": kind})
        return {
            "id": request_id,
            "kind": kind,
            "payload": payload,
            "status": "pending",
            "response": None,
            "revision": self._task(db, task_id)["revision"],
        }

    def respond(self, task_id: str, request_id: str, response: dict):
        if (
            set(response) not in ({"answer"}, {"decision"})
            or ("decision" in response and response["decision"] not in ("approve", "deny"))
            or ("answer" in response and (not isinstance(response["answer"], str) or not response["answer"].strip()))
        ):
            raise ValueError("One nonblank answer or approve/deny decision is required")
        with self._connection(write=True) as db:
            task = self._task(db, task_id)
            if task["status"] in TERMINAL:
                raise StoreError("terminal_task")
            row = db.execute(
                "SELECT * FROM requests WHERE task_id=? AND id=? AND kind='input'",
                (task_id, request_id),
            ).fetchone()
            if row is None:
                raise StoreError("request_not_found")
            if row["response"] is not None:
                if json.loads(row["response"]) != response:
                    raise StoreError("response_conflict")
                return self._request_data(row)
            if row["status"] != "pending":
                raise StoreError("stale_request")
            approval = bool(json.loads(row["payload"]).get("approvals"))
            if ("decision" in response) != approval:
                raise StoreError("response_type_mismatch")
            db.execute(
                "UPDATE requests SET response=?,status='answered' WHERE task_id=? AND id=?",
                (json.dumps(response), task_id, request_id),
            )
            db.execute("UPDATE tasks SET revision=revision+1 WHERE id=?", (task_id,))
            self._event(db, task_id, "response_recorded", {"request_id": request_id})
            return {**self._request_data(row), "status": "answered", "response": response}

    @staticmethod
    def _request_data(row):
        return {
            "id": row["id"],
            "kind": row["kind"],
            "payload": json.loads(row["payload"]),
            "status": row["status"],
            "response": json.loads(row["response"]) if row["response"] else None,
        }

    @staticmethod
    def _artifacts(result):
        observed = [
            path
            for obs in result.observations
            for path in [*obs.artifacts, *(
                [obs.result["history_artifact"]]
                if obs.tool == "inspect_image" and isinstance(obs.result, dict)
                and isinstance(obs.result.get("history_artifact"), str) else []
            )]
        ]
        return [*observed, *result.archives]

    @classmethod
    def _missing(cls, result):
        return [path for path in cls._artifacts(result) if not Path(path).is_file()]

    def read_task(self, task_id: str):
        with self._connection() as db:
            row = self._task(db, task_id)
            checkpoint = db.execute(
                "SELECT json_extract(payload,'$.checkpoint') FROM events WHERE task_id=? "
                "AND kind='progress' AND json_type(payload,'$.checkpoint')='object' ORDER BY seq DESC LIMIT 1",
                (task_id,),
            ).fetchone()
            results = [
                r[0]
                for r in db.execute(
                    "SELECT s.result FROM steps s WHERE s.task_id=? AND s.revision=(SELECT MAX(p.revision) FROM steps p WHERE p.task_id=s.task_id AND p.id=s.id) ORDER BY s.id",
                    (task_id,),
                )
            ]
            snapshots = [json.loads(value) for value in results]
            decoded = [decode_result(value, load_history=False) for value in results]
            history_paths = []
            for snapshot in snapshots:
                if isinstance(snapshot["history"], dict):
                    history_paths.append(snapshot["history"]["path"])
                for observation in snapshot["observations"]:
                    value = observation["result"]
                    if (
                        observation["tool"] == "inspect_image"
                        and isinstance(value, dict)
                        and isinstance(value.get("history"), dict)
                    ):
                        history_paths.append(value["history"]["path"])
            return {
                "task_id": task_id,
                "query": row["query"],
                "mode": row["mode"],
                "checkpoint": json.loads(checkpoint[0]) if checkpoint else None,
                "status": row["status"],
                "revision": row["revision"],
                "used_requests": row["used_requests"],
                "plan": json.loads(row["plan"]),
                "final": json.loads(row["final"]) if row["final"] else None,
                "steps": snapshots,
                "requests": [
                    self._request_data(r)
                    for r in db.execute(
                        "SELECT * FROM requests WHERE task_id=? ORDER BY rowid", (task_id,)
                    )
                ],
                "missing_artifacts": [p for r in decoded for p in self._missing(r)]
                + [p for p in history_paths if not Path(p).is_file()],
            }

    def events(self, task_id: str, *, after: int = 0, limit: int = 100):
        if after < 0 or not 1 <= limit <= 1000:
            raise ValueError("Invalid event cursor/limit")
        with self._connection() as db:
            self._task(db, task_id)
            return [
                {"seq": r["seq"], "kind": r["kind"], "data": json.loads(r["payload"])}
                for r in db.execute(
                    "SELECT * FROM events WHERE task_id=? AND seq>? ORDER BY seq LIMIT ?",
                    (task_id, after, limit),
                )
            ]

    def step_history(self, task_id: str, step_id: str, *, load_history: bool = True) -> list[ExecutionResult]:
        with self._connection() as db:
            self._task(db, task_id)
            return [
                decode_result(row[0], load_history=load_history)
                for row in db.execute(
                    "SELECT result FROM steps WHERE task_id=? AND id=? ORDER BY revision",
                    (task_id, step_id),
                )
            ]

    def latest_result(self, task_id: str, step_id: str) -> ExecutionResult:
        """Load one step's current result; older revisions' histories are not needed."""
        with self._connection() as db:
            self._task(db, task_id)
            row = db.execute(
                "SELECT result FROM steps WHERE task_id=? AND id=? ORDER BY revision DESC LIMIT 1",
                (task_id, step_id),
            ).fetchone()
        if row is None:
            raise StoreError("unknown_step")
        return decode_result(row[0])
