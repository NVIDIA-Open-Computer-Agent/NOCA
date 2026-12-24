# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local MCP OAuth; credentials never enter the discovery registry."""
from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import errno
import hashlib
import json
import logging
import os
from pathlib import Path
import secrets
import socket
import stat
import tempfile
import time
from typing import Literal
from urllib.parse import parse_qs, urlsplit

from cryptography.fernet import Fernet, InvalidToken
from fastmcp.client.auth import OAuth
from mcp.client.auth import OAuthFlowError, OAuthRegistrationError, OAuthTokenError
from mcp.client.auth.utils import (build_protected_resource_metadata_discovery_urls,
                                   handle_protected_resource_response, issuers_match)
from mcp.shared.auth import AuthorizationCodeResult, OAuthMetadata, ProtectedResourceMetadata
from pydantic import BaseModel

from .config import ConfigurationError
from .mcp import MCPConnectionError
from .mcp_host import linked_path, open_browser, owner_only_permissions, protect_key, restrict_permissions, unprotect_key


class PrivateOAuthStore:
    """The SDK's storage contract, encrypted with a host-user-protected key.

    Each SDK record is atomic and separate, avoiding lost updates between token,
    expiry and client-info writes. Binding includes URL and public client settings.
    """

    def __init__(self, settings, name, server):
        if settings.mcp.registry_file is None:
            raise ConfigurationError("MCP OAuth requires an explicit local registry")
        try:
            registry_directory = settings.mcp.registry_file.parent.absolute()
            # Check from the root before any descendant can follow a link.
            # Do not resolve first: that would erase links and reparse points.
            for directory in reversed((registry_directory, *registry_directory.parents)):
                if linked_path(directory):
                    raise ConfigurationError("MCP registry directories must not be symbolic links or reparse points")
        except OSError:
            raise ConfigurationError("Cannot inspect MCP registry directories") from None
        oauth = server.oauth.model_dump()
        # Keep existing default-host caches readable after adding this setting.
        if oauth['callback_host'] == '127.0.0.1':
            del oauth['callback_host']
        binding = json.dumps([name, server.url.rstrip('/'), oauth], sort_keys=True).encode()
        self.directory = registry_directory / 'auth' / hashlib.sha256(binding).hexdigest()

    def _path(self, key, collection):
        digest = hashlib.sha256(json.dumps([collection, key]).encode()).hexdigest()
        return self.directory / (digest + '.enc')

    def _private_directory(self):
        for directory in (self.directory.parent, self.directory):
            if linked_path(directory):
                raise ConfigurationError("MCP credential directories must not be symbolic links")
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            restrict_permissions(directory, 0o700)

    def _read(self, path):
        for directory in (self.directory.parent, self.directory):
            if linked_path(directory) or not owner_only_permissions(directory.stat()):
                raise ConfigurationError("MCP credential directories require owner-only permissions")
        if linked_path(path):
            raise ConfigurationError("MCP credential files must not be symbolic links or reparse points")
        descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
        with os.fdopen(descriptor, 'rb') as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or not owner_only_permissions(info):
                raise ConfigurationError("MCP credential files must have owner-only permissions")
            return handle.read()

    def _cipher(self, create=False):
        """Open the cache cipher, atomically creating a protected key if needed."""
        path = self.directory / 'key'
        if create:
            self._private_directory()
            if not path.exists():
                descriptor, temporary = tempfile.mkstemp(dir=self.directory, prefix='.key-')
                protected = None
                try:
                    with os.fdopen(descriptor, 'wb') as handle:
                        protected = protect_key(Fernet.generate_key())
                        handle.write(protected)
                        handle.flush()
                        os.fsync(handle.fileno())
                    try:
                        os.link(temporary, path)
                    except FileExistsError:
                        from .credentials import retire_key
                        retire_key(protected)
                except BaseException:
                    if protected is not None:
                        from .credentials import retire_unpublished_key
                        retire_unpublished_key(protected, temporary, path)
                    raise
                finally:
                    os.unlink(temporary)
        return Fernet(unprotect_key(self._read(path)))

    async def get(self, key, *, collection=None):
        """Decrypt an unexpired record and explain how to reset a retired key."""
        path = self._path(key, collection)
        if not path.exists():
            return None
        try:
            cipher = await asyncio.to_thread(self._cipher)
            payload = json.loads(cipher.decrypt(self._read(path)))
            if payload['expiry'] is not None and payload['expiry'] <= time.time():
                return None
            return payload['value']
        except (OSError, InvalidToken, ValueError, KeyError) as error:
            message = "Cannot read the local MCP credential store"
            if isinstance(error, ConfigurationError) and str(error) == 'credential_missing':
                message += "; retry mcp-login --force to reset saved credentials"
            raise ConfigurationError(message) from None

    async def put(self, key, value, *, collection=None, ttl=None):
        """Atomically encrypt a record and report recovery for a retired key."""
        try:
            cipher = await asyncio.to_thread(self._cipher, create=True)
            payload = json.dumps({'value': dict(value), 'expiry': time.time() + float(ttl) if ttl is not None else None}).encode()
            descriptor, temporary = tempfile.mkstemp(dir=self.directory, prefix='.credential-')
            try:
                with os.fdopen(descriptor, 'wb') as handle:
                    handle.write(cipher.encrypt(payload))
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, self._path(key, collection))
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        except (OSError, ValueError) as error:
            message = "Cannot save the local MCP credential store"
            if isinstance(error, ConfigurationError) and str(error) == 'credential_missing':
                message += "; retry mcp-login --force to reset saved credentials"
            raise ConfigurationError(message) from None

    async def delete(self, key, *, collection=None):
        path = self._path(key, collection)
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError:
            raise ConfigurationError("Cannot clear the local MCP credential store") from None

    def clear(self):
        """Retire the key and remove cache files; interrupted cleanup can be retried."""
        if not self.directory.exists():
            return
        if linked_path(self.directory):
            raise ConfigurationError("MCP credential directories must not be symbolic links")
        try:
            key = self.directory / 'key'
            if key.exists():
                from .credentials import retire_key
                retire_key(self._read(key))
            for path in self.directory.iterdir():
                path.unlink()
            self.directory.rmdir()
        except OSError:
            raise ConfigurationError("Cannot clear the local MCP credential store") from None


class LoopbackCallback:
    def __init__(self):
        self.result = asyncio.get_running_loop().create_future()
        self.state = None

    async def handle(self, reader, writer):
        status, message = 400, 'Invalid OAuth callback.'
        try:
            line = await asyncio.wait_for(reader.readline(), 10)
            method, target, _ = line.decode('ascii').strip().split(' ')
            parsed = urlsplit(target)
            params = parse_qs(parsed.query)
            states = params.get('state', [])
            valid = (method == 'GET' and parsed.path == '/callback' and len(states) == 1
                     and self.state and secrets.compare_digest(states[0], self.state))
            if valid and not self.result.done():
                if params.get('error'):
                    self.result.set_exception(MCPConnectionError('oauth', 'mcp_oauth_denied'))
                    status, message = 200, 'Sign-in was declined. You may close this tab.'
                elif len(params.get('code', [])) == 1:
                    self.result.set_result(AuthorizationCodeResult(code=params['code'][0], state=states[0],
                                                                  iss=params.get('iss', [None])[0]))
                    status, message = 200, 'Sign-in response received. You may close this tab.'
        except (ValueError, UnicodeError, TimeoutError, asyncio.LimitOverrunError):
            pass
        finally:
            body = message.encode()
            writer.write(f'HTTP/1.1 {status} Response\r\nContent-Type: text/plain; charset=utf-8\r\nCache-Control: no-store\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n'.encode() + body)
            try:
                await writer.drain()
            except ConnectionError:
                pass
            writer.close()
            await writer.wait_closed()

    @asynccontextmanager
    async def listen(self, port, host='127.0.0.1'):
        # A localhost redirect can use either address family. Bind them to one
        # port: start_server(host='localhost', port=0) allocates separate ports.
        addresses = ('127.0.0.1', '::1') if host == 'localhost' else (host,)
        unavailable = {errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT, errno.EADDRNOTAVAIL}
        try:
            async with AsyncExitStack() as stack:
                listening = False
                for address in addresses:
                    family = socket.AF_INET6 if ':' in address else socket.AF_INET
                    try:
                        listener = stack.enter_context(socket.socket(family, socket.SOCK_STREAM))
                        # Match asyncio's default reuse behavior without enabling
                        # SO_REUSEADDR on Windows, where it permits shared binds.
                        if os.name == 'posix':
                            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                        listener.bind((address, port))
                    except OSError as error:
                        if host == 'localhost' and error.errno in unavailable:
                            continue
                        raise
                    server = await asyncio.start_server(self.handle, sock=listener, limit=8192)
                    await stack.enter_async_context(server)
                    port = server.sockets[0].getsockname()[1]
                    listening = True
                if not listening:
                    raise OSError('No loopback address is available for the OAuth callback')
                yield port
        finally:
            if not self.result.done():
                self.result.cancel()


METADATA_KEY, METADATA_COLLECTION = 'authorization-server', 'noca-oauth-metadata'
DISCOVERY_KEY = 'discovery-context'


class OAuthDiscovery(BaseModel):
    version: Literal[1] = 1
    authorization_server: OAuthMetadata | None
    protected_resource: ProtectedResourceMetadata | None


def oauth_provider(settings, name, server, *, callback=None, port=None, progress=None, timeout=300):
    # The SDK logs raw OAuth exceptions (which may contain codes or state).
    # NOCA reports safe typed codes instead.
    for logger in ('mcp.client.auth.oauth2', 'mcp.client.auth.utils'):
        logging.getLogger(logger).setLevel(logging.CRITICAL + 1)
    store = PrivateOAuthStore(settings, name, server)

    class HostOAuth(OAuth):
        async def _handle_token_response(self, response):
            await super()._handle_token_response(response)
            # Endpoint and resource belong to the same discovery. Save them atomically:
            # a restart must refresh for the resource granted at login, including parents
            # such as origin/ rather than the transport URL origin/mcp.
            await self._save_discovery(OAuthDiscovery(
                authorization_server=self.context.oauth_metadata,
                protected_resource=self.context.protected_resource_metadata))

        async def _save_discovery(self, discovery):
            await store.put(DISCOVERY_KEY, discovery.model_dump(mode='json'), collection=METADATA_COLLECTION)

        async def _validate_discovery(self, discovery):
            if discovery.protected_resource is not None:
                await self._validate_resource_match(discovery.protected_resource)
                if discovery.authorization_server is not None:
                    issuer = self._select_authorization_server(
                        [str(url) for url in discovery.protected_resource.authorization_servers])
                    if not issuers_match(str(discovery.authorization_server.issuer), issuer):
                        raise MCPConnectionError(name, 'mcp_auth_required')

        async def _load_discovery(self):
            saved = await store.get(DISCOVERY_KEY, collection=METADATA_COLLECTION)
            if saved is not None:
                try:
                    discovery = OAuthDiscovery.model_validate(saved)
                except ValueError:
                    raise MCPConnectionError(name, 'mcp_auth_required') from None
                await self._validate_discovery(discovery)
                return discovery
            legacy = await store.get(METADATA_KEY, collection=METADATA_COLLECTION)
            if legacy is None:
                return None
            try:
                authorization_server = OAuthMetadata.model_validate(legacy)
            except ValueError:
                raise MCPConnectionError(name, 'mcp_auth_required') from None
            # Old caches contain only endpoints. Rediscover public resource metadata
            # without sending a token or opening a browser; never guess a token's audience.
            async with self.httpx_client_factory(timeout=10, follow_redirects=True) as client:
                for url in build_protected_resource_metadata_discovery_urls(None, server.url):
                    response = await client.get(url)
                    if response.status_code >= 500 or response.status_code == 429:
                        raise MCPConnectionError(name, 'mcp_oauth_failed')
                    resource = await handle_protected_resource_response(response)
                    if resource is not None:
                        discovery = OAuthDiscovery(authorization_server=authorization_server,
                                                   protected_resource=resource)
                        await self._validate_discovery(discovery)
                        await self._save_discovery(discovery)
                        return discovery
            raise MCPConnectionError(name, 'mcp_auth_required')

        async def _perform_authorization(self):
            # The SDK selects advertised scopes during discovery. Preserve an
            # explicit user selection before building the browser request.
            if server.oauth.scopes:
                self.context.client_metadata.scope = ' '.join(server.oauth.scopes)
            return await super()._perform_authorization()

        async def redirect_handler(self, authorization_url):
            if callback is None:
                raise MCPConnectionError(name, 'mcp_auth_required')
            query = parse_qs(urlsplit(authorization_url).query)
            callback.state = query['state'][0]
            if progress:
                progress({'event': 'mcp_oauth_authorize', 'authorization_url': authorization_url})
            # SSO authorization pages need the browser's session. Fetching the
            # URL here can reject a valid login or consume a one-time request.
            # A failed automatic open still permits manual navigation to the URL.
            opened = await asyncio.to_thread(open_browser, authorization_url)
            if progress:
                progress({'event': 'mcp_oauth_browser_status', 'opened': bool(opened)})

        async def callback_handler(self):
            if callback is None:
                raise MCPConnectionError(name, 'mcp_auth_required')
            return await asyncio.wait_for(asyncio.shield(callback.result), timeout)

        async def _refresh_token(self):
            if self.context.oauth_metadata is not None:
                return await super()._refresh_token()
            discovery = await self._load_discovery()
            if discovery is None:
                return await super()._refresh_token()
            previous = self.context.oauth_metadata, self.context.protected_resource_metadata
            try:
                self.context.oauth_metadata = discovery.authorization_server
                self.context.protected_resource_metadata = discovery.protected_resource
                return await super()._refresh_token()
            finally:
                # Keep MR !29's discovery behavior: cached refresh metadata must not
                # make a subsequent insufficient_scope challenge skip fresh discovery.
                self.context.oauth_metadata, self.context.protected_resource_metadata = previous

        async def _initialize(self):
            await super()._initialize()
            if callback is None and self.context.current_tokens is None:
                raise MCPConnectionError(name, 'mcp_auth_required')

    return HostOAuth(server.url, client_id=server.oauth.client_id, scopes=server.oauth.scopes,
                     client_name='NOCA', token_storage=store,
                     callback_host=server.oauth.callback_host, callback_port=port or server.oauth.callback_port or 1,
                     callback_timeout=timeout)


def auth_error(name, error, server):
    if isinstance(error, ConfigurationError):
        return error
    pending, seen = [error], set()
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, MCPConnectionError):
            return MCPConnectionError(name, item.code, item.http_status)
        if isinstance(item, OAuthRegistrationError):
            code = 'mcp_oauth_registration_failed' if server.oauth.client_id else 'mcp_oauth_client_id_required'
            return MCPConnectionError(name, code)
        if isinstance(item, OAuthTokenError):
            return MCPConnectionError(name, 'mcp_oauth_token_failed')
        if isinstance(item, OAuthFlowError):
            return MCPConnectionError(name, 'mcp_oauth_failed')
        if isinstance(item, TimeoutError):
            return MCPConnectionError(name, 'mcp_oauth_timeout')
        if isinstance(item, BaseExceptionGroup):
            pending.extend(item.exceptions)
        pending.extend(x for x in (item.__cause__, item.__context__) if x is not None)
    return None


def oauth_server(settings, name):
    server = settings.mcp.servers.get(name)
    if server is None:
        raise MCPConnectionError(name, 'mcp_server_not_registered')
    if server.oauth is None:
        raise MCPConnectionError(name, 'mcp_oauth_not_configured')
    return server


async def login_server(settings, name, *, progress=None, timeout=300, force=False):
    from .mcp import server_toolset
    server = oauth_server(settings, name)
    if force:
        await asyncio.to_thread(PrivateOAuthStore(settings, name, server).clear)
    callback = LoopbackCallback()
    try:
        async with asyncio.timeout(timeout), callback.listen(server.oauth.callback_port, server.oauth.callback_host) as port:
            provider = oauth_provider(settings, name, server, callback=callback, port=port, progress=progress, timeout=timeout)
            source = await asyncio.to_thread(server_toolset, name, server, settings,
                                             auth=provider, init_timeout=timeout + 5)
            async with source:
                tools = await source.list_tools()
            return {'server': name, 'authenticated': True, 'tool_count': len(tools), 'credentials': 'host_local'}
    except Exception as error:
        raise auth_error(name, error, server) or MCPConnectionError(name, 'mcp_oauth_failed') from None


def logout_server(settings, name):
    server = oauth_server(settings, name)
    PrivateOAuthStore(settings, name, server).clear()
    return {'server': name, 'authenticated': False, 'credentials_cleared': True}
