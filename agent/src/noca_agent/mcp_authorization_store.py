# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-owned, encrypted approvals and outcomes. No sandbox decision is authority."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
import re
import stat
import tempfile
import time
from uuid import uuid4

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .mcp_host import linked_path, owner_only_permissions, protect_key, private_windows_directory, unprotect_key
from .mcp_relay_protocol import RelayError, canonical, digest, public_key, strict_json


class AuthorizationStore:
    def __init__(self, registry):
        """Open a private authorization database and atomically initialize its keys."""
        if registry is None:
            raise RelayError("mcp_relay_configuration_error")
        parent = Path(registry).absolute().parent
        for entry in (parent, *parent.parents):
            if linked_path(entry):
                raise RelayError("mcp_relay_configuration_error")
        self.directory = parent / "relay-control"
        if linked_path(self.directory):
            raise RelayError("mcp_relay_configuration_error")
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name == "nt":
            private_windows_directory(self.directory)
        info = self.directory.stat()
        if not owner_only_permissions(info) or (os.name != "nt" and info.st_uid != os.getuid()):
            raise RelayError("mcp_relay_configuration_error")
        key_path = self.directory / "key"
        if linked_path(key_path):
            raise RelayError("mcp_relay_configuration_error")
        if not key_path.exists():
            fd, temporary = tempfile.mkstemp(dir=self.directory)
            protected = None
            try:
                with os.fdopen(fd, "wb") as handle:
                    protected = protect_key(Fernet.generate_key())
                    handle.write(protected)
                    handle.flush()
                    os.fsync(handle.fileno())
                try:
                    os.link(temporary, key_path)
                except FileExistsError:
                    from .credentials import retire_key
                    retire_key(protected)
            except BaseException:
                if protected is not None:
                    from .credentials import retire_unpublished_key
                    retire_unpublished_key(protected, temporary, key_path)
                raise
            finally:
                os.unlink(temporary)
        self.private_file(key_path)
        self.cipher = Fernet(unprotect_key(key_path.read_bytes()))
        self.path = self.directory / "authorization.sqlite3"
        if linked_path(self.path):
            raise RelayError("mcp_relay_configuration_error")
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        self.private_file(self.path)
        with self.connection() as db:
            # executescript implicitly commits, which would release the lock
            # before first signing-key creation and allow concurrent overwrite.
            db.execute("CREATE TABLE IF NOT EXISTS records(kind TEXT, id TEXT, payload BLOB, PRIMARY KEY(kind,id))")
            db.execute("CREATE TABLE IF NOT EXISTS nonces(scope TEXT, generation TEXT, nonce TEXT, issued REAL, PRIMARY KEY(scope,generation,nonce))")
            if self.get(db, "meta", "signing-key") is None:
                key = Ed25519PrivateKey.generate()
                from .mcp_relay_protocol import encode
                self.put(db, "meta", "signing-key", {"key": encode(key.private_bytes_raw())})
            from .mcp_relay_protocol import decode
            self.signer = Ed25519PrivateKey.from_private_bytes(
                decode(self.get(db, "meta", "signing-key")["key"], 32))

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.execute("PRAGMA secure_delete=ON")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def private_file(path):
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode)
                or not owner_only_permissions(info)
                or (os.name != "nt" and info.st_uid != os.getuid())):
            raise RelayError("mcp_relay_configuration_error")

    def unpack(self, kind, identifier, encrypted):
        from cryptography.fernet import InvalidToken
        try:
            record = strict_json(self.cipher.decrypt(encrypted))
            if record["kind"] != kind or record["id"] != identifier:
                raise ValueError
            return record["value"]
        except (InvalidToken, ValueError, KeyError, TypeError):
            raise RelayError("mcp_relay_store_corrupt") from None

    def get(self, db, kind, identifier):
        row = db.execute("SELECT payload FROM records WHERE kind=? AND id=?", (kind, identifier)).fetchone()
        return self.unpack(kind, identifier, row[0]) if row else None

    def put(self, db, kind, identifier, payload):
        db.execute("INSERT OR REPLACE INTO records VALUES(?,?,?)",
                   (kind, identifier, self.cipher.encrypt(canonical({"kind": kind, "id": identifier, "value": payload}))))

    def rows(self, db, kind):
        return [(identifier, self.unpack(kind, identifier, payload)) for identifier, payload in
                db.execute("SELECT id,payload FROM records WHERE kind=?", (kind,))]

    def relay_start(self, target, instance, servers):
        epoch = uuid4().hex
        with self.connection() as db:
            current = self.get(db, "relay", target)
            if current and current["expires"] > time.time():
                raise RelayError("mcp_relay_busy")
            self.put(db, "relay", target, {"instance": instance, "epoch": epoch,
                     "servers": sorted(servers), "expires": time.time() + 30})
            for identifier, call in self.rows(db, "call"):
                if call["target"] == target and call["state"] == "dispatching":
                    call["state"] = "unknown"
                    self.put(db, "call", identifier, call)
        return epoch

    def relay_touch(self, target, epoch, *, stop=False):
        with self.connection() as db:
            relay = self.get(db, "relay", target)
            if relay and relay["epoch"] == epoch:
                relay["expires"] = 0 if stop else time.time() + 30
                self.put(db, "relay", target, relay)

    def scope(self, target, task, servers, kind="task"):
        if kind not in {"task", "discovery"} or not isinstance(target, str) or not isinstance(task, str):
            raise RelayError("mcp_relay_configuration_error")
        identifier = digest([target, task])
        with self.connection() as db:
            relay = self.get(db, "relay", target)
            if not relay or relay["expires"] < time.time():
                raise RelayError("mcp_relay_unavailable")
            scope = self.get(db, "scope", identifier)
            if scope and (scope["revoked"] or scope["servers"] != servers or scope["instance"] != relay["instance"]):
                raise RelayError("mcp_relay_scope_changed")
            scope = scope or {"target": target, "task": task, "servers": servers, "kind": kind,
                              "instance": relay["instance"], "revoked": False}
            scope.update(epoch=relay["epoch"], expires=time.time() + 4 * 3600, identity=None)
            db.execute("DELETE FROM records WHERE kind='launch' AND id=?", (identifier,))
            self.put(db, "scope", identifier, scope)
        return {"scope": identifier, "broker_key": public_key(self.signer)}

    def bind(self, manifest):
        from .mcp_relay_protocol import decode
        decode(manifest["public_key"], 32)
        if type(manifest["pid"]) is not int or manifest["pid"] <= 0 or type(manifest["uid"]) is not int:
            raise RelayError("mcp_relay_access_denied")
        with self.connection() as db:
            scope = self.active_scope(db, manifest["scope"], bound=False)
            scope["identity"] = manifest
            self.put(db, "scope", manifest["scope"], scope)
        return {"bound": True}

    def active_scope(self, db, identifier, *, bound=True):
        scope = self.get(db, "scope", identifier)
        if not scope or scope["revoked"] or scope["expires"] < time.time():
            raise RelayError("mcp_relay_access_denied")
        relay = self.get(db, "relay", scope["target"])
        if not relay or relay["expires"] < time.time() or relay["epoch"] != scope["epoch"]:
            raise RelayError("mcp_relay_unavailable")
        if bound and not scope["identity"]:
            raise RelayError("mcp_relay_not_bound")
        return scope

    def authenticate(self, proof, *, peer=None):
        from .mcp_relay_protocol import VERSION, verify
        try:
            body = proof["body"]
            if not isinstance(body, dict):
                raise RelayError("mcp_relay_access_denied")
            if set(body) != {"version", "scope", "generation", "channel", "nonce", "issued", "payload"}:
                raise RelayError("mcp_relay_access_denied")
            if body["version"] != VERSION or not isinstance(body["nonce"], str) or len(body["nonce"]) != 32:
                raise RelayError("mcp_relay_access_denied")
            for field, length in (("scope", 64), ("generation", 32), ("channel", 32), ("nonce", 32)):
                if not isinstance(body[field], str) or not re.fullmatch(r"[0-9a-f]{" + str(length) + "}", body[field]):
                    raise RelayError("mcp_relay_access_denied")
            if not isinstance(body["payload"], dict):
                raise RelayError("mcp_relay_access_denied")
            if type(body["issued"]) not in (float, int) or not time.time() - 300 <= body["issued"] <= time.time() + 30:
                raise RelayError("mcp_relay_proof_expired")
            with self.connection() as db:
                scope = self.active_scope(db, body["scope"])
                identity = scope["identity"]
                verify(proof, identity["public_key"])
                if body["generation"] != identity["generation"]:
                    raise RelayError("mcp_relay_access_denied")
                if peer is not None and (peer["pid"] != identity["pid"] or peer["uid"] != identity["uid"]):
                    raise RelayError("mcp_relay_access_denied")
                db.execute("DELETE FROM nonces WHERE issued<?", (time.time() - 600,))
                try:
                    db.execute("INSERT INTO nonces VALUES(?,?,?,?)", (body["scope"], body["generation"], body["nonce"], body["issued"]))
                except sqlite3.IntegrityError:
                    raise RelayError("mcp_relay_replayed") from None
            return body, scope
        except (KeyError, TypeError):
            raise RelayError("mcp_relay_access_denied") from None

    def prepare(self, scope_id, request_id, calls):
        with self.connection() as db:
            scope = self.active_scope(db, scope_id)
            identifier = digest([scope["target"], scope["task"], request_id])
            batch = {"target": scope["target"], "task": scope["task"], "request": request_id, "calls": calls}
            old = self.get(db, "batch", identifier)
            if old and canonical(old) != canonical(batch):
                raise RelayError("mcp_relay_approval_changed")
            self.put(db, "batch", identifier, batch)
            for call in calls:
                key = digest([scope["target"], scope["task"], call["call_id"]])
                record = {**call, "target": scope["target"], "task": scope["task"], "request": request_id,
                          "state": "pending", "expires": time.time() + 4 * 3600}
                old = self.get(db, "call", key)
                if old:
                    if any(canonical(old[field]) != canonical(record[field]) for field in call):
                        raise RelayError("mcp_relay_approval_changed")
                else:
                    self.put(db, "call", key, record)
        return {"request_id": request_id, "call_count": len(calls)}

    def batch(self, target, task, request_id):
        with self.connection() as db:
            return self.get(db, "batch", digest([target, task, request_id]))

    def decide(self, target, task, request_id, decision, presented):
        with self.connection() as db:
            batch = self.get(db, "batch", digest([target, task, request_id]))
            expected = [{k: c[k] for k in ("call_id", "tool", "args", "step_id", "profile")} for c in batch["calls"]] if batch else None
            if not batch or canonical(expected) != canonical(presented):
                raise RelayError("mcp_relay_approval_changed")
            if decision not in {"approve", "deny"}:
                raise RelayError("mcp_relay_access_denied")
            state = "authorized" if decision == "approve" else "denied"
            for call in batch["calls"]:
                key = digest([target, task, call["call_id"]])
                record = self.get(db, "call", key)
                if decision == "approve" and record["expires"] < time.time():
                    raise RelayError("mcp_relay_approval_expired")
                if decision == "approve" and record["state"] in {"completed", "dispatching", "unknown"}:
                    continue  # Idempotent user response cannot re-arm an executed call.
                if record["state"] not in {"pending", state}:
                    raise RelayError("mcp_relay_approval_changed")
                record["state"] = state
                self.put(db, "call", key, record)
        return {"decision": decision, "call_count": len(batch["calls"])}

    def claim(self, scope_id, call_id, actual):
        with self.connection() as db:
            scope = self.active_scope(db, scope_id)
            key = digest([scope["target"], scope["task"], call_id])
            record = self.get(db, "call", key)
            if not record or record["expires"] < time.time() or any(record.get(k) != v for k, v in actual.items()):
                raise RelayError("mcp_relay_approval_required")
            if record["state"] == "completed":
                return key, record["outcome"]
            if record["state"] in {"dispatching", "unknown"}:
                raise RelayError("mcp_relay_outcome_unknown")
            if record["state"] != "authorized":
                raise RelayError("mcp_relay_approval_required")
            record["state"] = "dispatching"
            self.put(db, "call", key, record)
        return key, None

    def outcome(self, identifier, payload=None):
        with self.connection() as db:
            record = self.get(db, "call", identifier)
            if record and record["state"] == "dispatching":
                record["state"] = "completed" if payload is not None else "unknown"
                if payload is not None:
                    record["outcome"] = payload
                self.put(db, "call", identifier, record)

    def revoke(self, target, task):
        with self.connection() as db:
            key = digest([target, task])
            scope = self.get(db, "scope", key)
            if scope:
                scope["revoked"] = True
                self.put(db, "scope", key, scope)
        return {"revoked": True}

    def finish(self, scope_id, generation, outcome):
        with self.connection() as db:
            scope = self.active_scope(db, scope_id)
            if scope["identity"]["generation"] != generation:
                raise RelayError("mcp_relay_access_denied")
            self.put(db, "launch", scope_id, outcome)
            if outcome.get("status") in {"succeeded", "failed", "stopped"} or scope["kind"] == "discovery":
                scope["revoked"] = True
            scope["identity"] = None
            self.put(db, "scope", scope_id, scope)
        return {"recorded": True}

    def launch_outcome(self, scope_id):
        with self.connection() as db:
            return self.get(db, "launch", scope_id)

    def audit(self, target, task):
        with self.connection() as db:
            scope = self.get(db, "scope", digest([target, task]))
            calls = [record for _, record in self.rows(db, "call")
                     if record["target"] == target and record["task"] == task]
            denials = [record for _, record in self.rows(db, "denial")
                       if record["target"] == target and record["task"] == task]
        return {"scope": scope, "calls": calls, "denials": denials}

    def denial(self, scope, name, message, code):
        record = {"target": scope["target"], "task": scope["task"], "server": name,
                  "method": message.get("method"), "code": code, "timestamp": time.time()}
        # Do not retain unapproved arguments or metadata in diagnostics.
        with self.connection() as db:
            self.put(db, "denial", uuid4().hex, record)
