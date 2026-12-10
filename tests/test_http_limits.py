"""The stdlib HTTP transport bounds what it reads and refuses an empty GET body."""

from __future__ import annotations

import io
import urllib.request

import pytest

from argus_proof.backends import http as http_mod
from argus_proof.backends.base import BackendError
from argus_proof.backends.http import UrllibTransport


class _Resp(io.BytesIO):
    def __init__(self, body: bytes, headers: dict[str, str] | None = None) -> None:
        super().__init__(body)
        self.headers = headers or {}


def _serve(monkeypatch: pytest.MonkeyPatch, body: bytes, headers: dict[str, str] | None = None) -> list[int]:
    """Answer every request with ``body``; returns the sizes each read asked for (-1: unbounded)."""
    asked: list[int] = []

    def fake_open(req: urllib.request.Request, timeout: float) -> _Resp:
        resp = _Resp(body, headers)
        real_read = resp.read

        def read(n: int | None = -1) -> bytes:
            asked.append(-1 if n is None else n)
            return real_read(n)

        resp.read = read  # type: ignore[method-assign]
        return resp

    monkeypatch.setattr(http_mod._OPENER, "open", fake_open)
    return asked


def test_a_body_over_the_cap_is_refused_and_never_read_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    # audit pack-argus-proof-55e9b55571: resp.read() with no bound let one response exhaust memory.
    asked = _serve(monkeypatch, b"x" * 100)
    with pytest.raises(BackendError, match="over 10 bytes"):
        UrllibTransport("http://svc", max_response_bytes=10).get_bytes("/view")
    assert asked and all(0 <= n <= 11 for n in asked)


def test_a_declared_length_over_the_cap_is_refused_before_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _serve(monkeypatch, b"", {"Content-Length": "5000000000"})
    with pytest.raises(BackendError, match="5000000000 bytes"):
        UrllibTransport("http://svc").get_bytes("/view")
    assert asked == []


def test_a_body_at_the_cap_is_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, b"x" * 10)
    assert UrllibTransport("http://svc", max_response_bytes=10).get_bytes("/view") == b"x" * 10


@pytest.mark.parametrize("body", [b"", b"  \n"])
def test_an_empty_get_body_is_an_error_not_an_empty_object(monkeypatch: pytest.MonkeyPatch, body: bytes) -> None:
    # audit pack-argus-proof-73cf9db57e: a proxy's bare 200 must not read as "no results".
    _serve(monkeypatch, body)
    with pytest.raises(BackendError, match="empty response"):
        UrllibTransport("http://svc").get_json("/history/1")


def test_an_empty_post_body_is_still_an_empty_object(monkeypatch: pytest.MonkeyPatch) -> None:
    # ComfyUI's /queue and /interrupt answer a POST with an empty 200.
    _serve(monkeypatch, b"")
    assert UrllibTransport("http://svc").post_json("/interrupt", {}) == {}
