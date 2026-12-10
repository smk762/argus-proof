"""Shared HTTP transport for the HTTP-based generation backends.

ComfyUI, A1111/SD.Next, and the remote/cloud backend all speak HTTP; this is the
tiny injectable surface they share, so each adapter is unit-testable without a
live server (tests pass a fake :class:`Transport`). The default
:class:`UrllibTransport` uses the stdlib, so the HTTP backends need no runtime
dependency, and wraps transport-level failures as :class:`BackendError` so a
caller sees one error type whether the server is down or a request was malformed.
"""

from __future__ import annotations

import base64
import binascii
import http.client
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Protocol

from argus_proof.backends.base import BackendError

# Headers that carry credentials and must not follow a redirect to another origin.
_CREDENTIAL_HEADERS = frozenset({"authorization", "proxy-authorization", "cookie", "x-api-key", "x-api-token"})


def _origin(url: str) -> tuple[str, str, int | None]:
    parts = urllib.parse.urlsplit(url)
    port = parts.port or {"http": 80, "https": 443}.get(parts.scheme)
    return parts.scheme.lower(), (parts.hostname or "").lower(), port


class _SameOriginAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but drop credential headers when the target is another origin.

    The stdlib handler copies every request header (``Authorization`` included)
    onto the redirected request, so one 3xx from a misconfigured or compromised
    endpoint would hand a cloud bearer token to a third-party host.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN201 - stdlib signature
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and _origin(newurl) != _origin(req.full_url):
            for key in list(new.headers):
                if key.lower() in _CREDENTIAL_HEADERS:
                    del new.headers[key]
        return new


def _http_only_opener(*handlers: urllib.request.BaseHandler) -> urllib.request.OpenerDirector:
    """build_opener's handlers minus file:, ftp: and data:, so neither a backend URL nor a redirect opens those."""
    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPHandler(),
        urllib.request.HTTPSHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
        *handlers,
    ):
        opener.add_handler(handler)
    return opener


_OPENER = _http_only_opener(_SameOriginAuthRedirectHandler())


def decode_base64_image(encoded: str, *, context: str) -> bytes:
    """Decode a base64 image (tolerating a ``data:...;base64,`` prefix), or raise
    :class:`BackendError` — the shared decoder for the base64-over-HTTP backends."""
    if "," in encoded and encoded.lstrip().startswith("data:"):
        encoded = encoded.split(",", 1)[1]
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise BackendError(f"{context}: undecodable base64 image: {exc}") from exc


class Transport(Protocol):
    """The small HTTP surface the adapters need, so tests can fake it."""

    def post_json(self, path: str, payload: dict) -> dict: ...
    def get_json(self, path: str) -> dict: ...
    def get_bytes(self, path: str) -> bytes: ...


class UrllibTransport:
    """Default :class:`Transport` over stdlib ``urllib`` — no runtime deps.

    ``headers`` are sent on every request (e.g. an ``Authorization`` bearer token
    for a cloud endpoint); ``label`` names the backend in error messages.
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 30.0,
        headers: dict[str, str] | None = None,
        label: str = "HTTP",
    ) -> None:
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.headers = dict(headers or {})
        self.label = label

    def _open(self, req: urllib.request.Request) -> bytes:
        try:
            with _OPENER.open(req, timeout=self.timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            raise BackendError(f"{self.label} request to {req.full_url} failed: {exc}") from exc

    def _request(
        self, path: str, *, data: bytes | None = None, method: str = "GET", content_type: str | None = None
    ) -> bytes:
        headers = dict(self.headers)
        if content_type:
            headers["Content-Type"] = content_type
        url = self.base + path
        # urlsplit lowercases the scheme; _OPENER has no file:, ftp: or data: handler either, for redirects.
        if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
            raise BackendError(f"{self.label} URL must be http or https, not {url!r}")
        # The path is appended as text, so one carrying '@', '//' or a ':port' could move the request (and its
        # credential headers) to another host. It must land on the base URL's own origin.
        if not path.startswith("/") or _origin(url) != _origin(self.base):
            raise BackendError(f"{self.label} request path {path!r} would leave {self.base!r}")
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        return self._open(req)

    def _loads(self, raw: bytes) -> dict:
        # Some endpoints answer a POST with an empty 200 (ComfyUI's /queue and
        # /interrupt); that's an empty object, not a malformed reply.
        if not raw.strip():
            return {}
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            raise BackendError(f"{self.label} returned a non-JSON response: {exc}") from exc

    def post_json(self, path: str, payload: dict) -> dict:
        raw = self._request(
            path, data=json.dumps(payload).encode("utf-8"), method="POST", content_type="application/json"
        )
        return self._loads(raw)

    def get_json(self, path: str) -> dict:
        return self._loads(self._request(path))

    def get_bytes(self, path: str) -> bytes:
        return self._request(path)
