# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authenticated relay envelopes; identifiers never confer authority."""
from __future__ import annotations

import base64
import hashlib
import json
import time
from uuid import uuid4

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

VERSION = 2
MAX_FRAME = 16 * 1024 * 1024
CALL_META = "noca.relay"


class RelayError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def encode(value):
    return base64.b64encode(value).decode("ascii")


def decode(value, length):
    try:
        result = base64.b64decode(value, validate=True)
        if len(result) != length:
            raise ValueError
        return result
    except (ValueError, TypeError):
        raise RelayError("mcp_relay_access_denied") from None


def public_key(key):
    return encode(key.public_key().public_bytes_raw())


def sign(key, body):
    return {"body": body, "signature": encode(key.sign(canonical(body)))}


def verify(proof, key):
    try:
        if not isinstance(proof, dict) or set(proof) != {"body", "signature"}:
            raise ValueError
        body = proof["body"]
        if not isinstance(body, dict):
            raise ValueError
        Ed25519PublicKey.from_public_bytes(decode(key, 32)).verify(
            decode(proof["signature"], 64), canonical(body))
        return body
    except (InvalidSignature, ValueError, TypeError):
        raise RelayError("mcp_relay_access_denied") from None


def request(key, scope, generation, channel, payload):
    return sign(key, {"version": VERSION, "scope": scope, "generation": generation,
                      "channel": channel, "nonce": uuid4().hex, "issued": time.time(),
                      "payload": payload})


def strict_json(data):
    def pairs(items):
        result = {}
        for name, value in items:
            if name in result:
                raise ValueError("Duplicate JSON key")
            result[name] = value
        return result

    def invalid_constant(value):
        raise ValueError("Non-finite JSON number")

    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid_constant)
