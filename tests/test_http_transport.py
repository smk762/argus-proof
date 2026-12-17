"""The stdlib HTTP transport: credential headers on redirects, protocol errors as BackendError."""

from __future__ import annotations

import http.client
import io
import urllib.request

import pytest

from argus_proof.backends import http as http_mod
from argus_proof.backends.base import BackendError
from argus_proof.backends.http import UrllibTransport


def _redirect(from_url: str, to_url: str) -> urllib.request.Request:
    req = urllib.request.Request(from_url, headers={"Authorization": "Bearer s3cret", "Accept": "application/json"})
    handler = http_mod._SameOriginAuthRedirectHandler()
    new = handler.redirect_request(req, io.BytesIO(), 302, "Found", {}, to_url)
    assert new is not None
    return new


def test_a_cross_origin_redirect_drops_the_bearer_token() -> None:
    new = _redirect("https://api.example/generate", "https://evil.example/collect")
    assert "Authorization" not in new.headers and "authorization" not in {k.lower() for k in new.headers}
    assert new.get_header("Accept") == "application/json"


@pytest.mark.parametrize("to_url", ["http://api.example/x", "https://api.example:8443/x"])
def test_a_scheme_or_port_change_counts_as_another_origin(to_url: str) -> None:
    new = _redirect("https://api.example/generate", to_url)
    assert "authorization" not in {k.lower() for k in new.headers}


def test_a_same_origin_redirect_keeps_the_bearer_token() -> None:
    new = _redirect("https://api.example/generate", "https://api.example:443/v2/generate")
    assert new.get_header("Authorization") == "Bearer s3cret"


@pytest.mark.parametrize("exc", [http.client.IncompleteRead(b"x", 10), http.client.BadStatusLine("garbage")])
def test_an_http_protocol_error_is_a_backend_error(monkeypatch: pytest.MonkeyPatch, exc: Exception) -> None:
    def boom(req, timeout):  # noqa: ANN001, ANN202
        raise exc

    monkeypatch.setattr(http_mod._OPENER, "open", boom)
    with pytest.raises(BackendError, match="request to http://svc/x failed"):
        UrllibTransport("http://svc").get_bytes("/x")


@pytest.mark.parametrize("base", ["file:///etc", "ftp://svc", "data:text/plain,"])
def test_a_non_http_url_is_refused_before_anything_is_opened(monkeypatch: pytest.MonkeyPatch, base: str) -> None:
    def never(req, timeout):  # noqa: ANN001, ANN202
        raise AssertionError(f"opened {req.full_url}")

    monkeypatch.setattr(http_mod._OPENER, "open", never)
    with pytest.raises(BackendError, match="must be http or https"):
        UrllibTransport(base).get_bytes("/passwd")


@pytest.mark.parametrize("scheme", ["file", "ftp", "data"])
def test_the_opener_has_no_handler_for_other_schemes(scheme: str) -> None:
    # the URL is checked before opening, but a redirect goes through the opener alone
    assert scheme not in http_mod._OPENER.handle_open


def test_an_empty_json_reply_is_an_empty_object_but_garbage_is_still_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # ComfyUI answers POST /queue and /interrupt with an empty 200 (#100).
    transport = UrllibTransport("http://svc")
    monkeypatch.setattr(transport, "_request", lambda *a, **k: b"")
    assert transport.post_json("/interrupt", {}) == {}
    monkeypatch.setattr(transport, "_request", lambda *a, **k: b"<html>")
    with pytest.raises(BackendError, match="non-JSON"):
        transport.post_json("/interrupt", {})


def test_a_live_cross_origin_redirect_does_not_carry_the_bearer_token() -> None:
    """Over real sockets: a 302 to another origin (another port) must not take the Authorization header with it
    (audit pack-argus-proof-29dd2e439e). The stdlib's default redirect handler copies it across."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen: list[str | None] = []

    class Target(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib hook name
            seen.append(self.headers.get("Authorization"))
            body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    target = ThreadingHTTPServer(("127.0.0.1", 0), Target)

    class Redirector(Target):
        def do_GET(self) -> None:  # noqa: N802 - stdlib hook name
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target.server_address[1]}/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()

    origin = ThreadingHTTPServer(("127.0.0.1", 0), Redirector)
    for server in (target, origin):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        transport = UrllibTransport(
            f"http://127.0.0.1:{origin.server_address[1]}", headers={"Authorization": "Bearer s3cret"}, timeout=5
        )
        assert transport.get_json("/start") == {}
    finally:
        for server in (target, origin):
            server.shutdown()
            server.server_close()
    assert seen == [None]


@pytest.mark.parametrize("path", ["@evil.test/x", ".evil.test/x", ":8443/x", "x"])
def test_a_path_that_would_change_the_host_is_refused(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    opened: list[str] = []
    monkeypatch.setattr(http_mod._OPENER, "open", lambda req, **kw: opened.append(req.full_url))
    transport = UrllibTransport("https://api.example", headers={"Authorization": "Bearer s3cret"})
    with pytest.raises(BackendError, match="would leave"):
        transport.get_bytes(path)
    assert opened == []


def test_a_path_under_the_base_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    opened: list[str] = []

    def fake_open(req: urllib.request.Request, **kw: object) -> io.BytesIO:
        opened.append(req.full_url)
        return io.BytesIO(b"{}")

    monkeypatch.setattr(http_mod._OPENER, "open", fake_open)
    transport = UrllibTransport("https://api.example:8443/v1/")
    assert transport.get_json("/view?filename=a@b.png&x=//y") == {}
    assert opened == ["https://api.example:8443/v1/view?filename=a@b.png&x=//y"]


def test_a_supplied_handler_replaces_the_default_of_its_class(monkeypatch: pytest.MonkeyPatch) -> None:
    # audit pack-argus-proof-91a2a5f647: the defaults went in first, so a caller's handler of the same class never ran.
    monkeypatch.setenv("http_proxy", "http://proxy.invalid:3128")
    monkeypatch.setenv("https_proxy", "http://proxy.invalid:3128")
    https = urllib.request.HTTPSHandler()
    opener = http_mod._http_only_opener(urllib.request.ProxyHandler({}), https)
    # ProxyHandler({}) has no *_open methods, so the opener keeps none; the environment's default would show here.
    assert [h for h in opener.handlers if isinstance(h, urllib.request.ProxyHandler)] == []
    assert [h for h in opener.handle_open["https"] if isinstance(h, urllib.request.HTTPSHandler)] == [https]


@pytest.mark.parametrize("body", [b"[]", b'"ok"', b"1", b"null"])
def test_a_json_reply_that_is_not_an_object_is_a_backend_error(monkeypatch: pytest.MonkeyPatch, body: bytes) -> None:
    # audit pack-argus-proof-d9a0de8129: returned as-is, a list or null failed later as a TypeError at a key lookup.
    transport = UrllibTransport("http://svc", label="svc")
    monkeypatch.setattr(transport, "_request", lambda *a, **k: body)
    with pytest.raises(BackendError, match="svc returned JSON .* not an object"):
        transport.get_json("/x")
    with pytest.raises(BackendError, match="not an object"):
        transport.post_json("/x", {})
